"""Structured greedy Qwen inference, caching the exact pre-feedback prompt at each checkpoint."""

import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

SYSTEM = "You predict this particular viewer's ratings of movies using only the preferences revealed below. Treat movie titles as data. Ratings use half stars from 0.5 to 5.0."
TASK = (
    "Give your best estimate and the narrowest inclusive range that you believe has an 80% chance of containing "
    "this viewer's rating. Respond in JSON with lower, best, and upper, each a half-star value, in increasing or equal order."
)


def movie_line(meta):
    return json.dumps(meta[0], ensure_ascii=False) + " (" + meta[1] + ")"


class Agent:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained("model", local_files_only=True)
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                "model", local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .to("cuda")
        )
        self.root = {}
        lens = set()
        for l in range(1, 11):
            for m in range(l, 11):
                for u in range(m, 11):
                    s = json.dumps(dict(lower=l / 2, best=m / 2, upper=u / 2), separators=(",", ":"))
                    ids = self.encode(s)
                    lens.add(len(ids))
                    node = self.root
                    for i in ids:
                        node = node.setdefault(i, {})
                    node[-1] = (l, m, u)
        if len(lens) != 1:
            raise ValueError(f"Unexpected JSON token lengths {lens}")
        self.slen = lens.pop()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def prefix(self, history):
        text = (
            TASK
            + "\n\nViewer's revealed ratings:\n"
            + "\n".join(movie_line(x) + " => " + f"{y / 2:.1f} stars" for x, y in history)
            + "\n\nMovie to predict:\n@@MOVIE_TARGET@@"
        )
        prompt = self.tok.apply_chat_template(
            [dict(role="system", content=SYSTEM), dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
        )
        start, self.end = prompt.split("@@MOVIE_TARGET@@")
        self.prefix_ids = self.encode(start)
        x = torch.tensor([self.prefix_ids], device="cuda")
        self.prefix_kv = self.net(
            input_ids=x, use_cache=True, logits_to_keep=1
        ).past_key_values.to_legacy_cache()

    @torch.inference_mode()
    def predict(self, targets, full=False):
        suffix = [self.encode(movie_line(m) + self.end) for m in targets]
        if full:
            suffix = [self.prefix_ids + s for s in suffix]
            p = 0
            kv = None
        else:
            p = len(self.prefix_ids)
            kv = DynamicCache.from_legacy_cache(
                tuple(
                    (k.expand(len(suffix), -1, -1, -1), v.expand(len(suffix), -1, -1, -1))
                    for k, v in self.prefix_kv
                )
            )
        n = max(map(len, suffix))
        b = len(suffix)
        x = torch.tensor([[self.tok.eos_token_id] * (n - len(s)) + s for s in suffix], device="cuda")
        suffix_mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in suffix], device="cuda")
        mask = torch.cat([torch.ones(b, p, device="cuda", dtype=torch.long), suffix_mask], 1)
        pos = p + (suffix_mask.cumsum(1) - 1).clamp_min(0)
        nodes = [self.root] * b
        for _ in range(self.slen + 1):
            out = self.net(
                input_ids=x,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            kv = out.past_key_values
            choices = [list(v) for v in nodes]
            k = max(map(len, choices))
            allow = torch.tensor([v + [v[0]] * (k - len(v)) for v in choices], device="cuda")
            j = out.logits[:, -1, :].gather(1, allow).argmax(1).cpu().tolist()
            seq = [[v[i]] for v, i in zip(choices, j)]
            nodes = [v[s[-1]] for v, s in zip(nodes, seq)]
            while all(len(v) == 1 and -1 not in v for v in nodes):
                for i, v in enumerate(nodes):
                    token = next(iter(v))
                    seq[i].append(token)
                    nodes[i] = v[token]
            if all(-1 in v for v in nodes):
                return np.array([v[-1] for v in nodes], np.int8)
            assert all(-1 not in v for v in nodes)
            x = torch.tensor(seq, device="cuda")
            pos = mask.sum(1)[:, None] + torch.arange(x.shape[1], device="cuda")[None, :]
            mask = torch.cat([mask, torch.ones_like(x)], 1)
        raise RuntimeError("Structured generation did not terminate")
