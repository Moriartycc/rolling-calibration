"""Prepare the 128 by 128 Raabin-WBC image pool from the original, lossless BMP distribution.
Use the names of the JPG files only to recover the original cell types.
Run from the uncompressed archive directory, with the two .rar files alongside it.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


assert (
    sha("GroundTruths_bmpformat.rar")
    == "46af1f13a90cccD27fc87744efad9098fa338586123752bf29f277afefdd1ab2".lower()
)
assert sha("GrTh.rar") == "9955d225e9edaa72af723fe26706ff48831939eb56d34e8a4358613cf2c507b6"
classes = {p.stem: p.parent.name for p in Path("GrTh/Original").glob("*/*.jpg")}
paths = {p.stem: p for s in ["Test", "Train"] for p in Path(s + "_bmp").glob("*.bmp")}
assert len(classes) == len(paths) == 1145 and set(paths) == set(classes)
records = []
for key, f in sorted(paths.items()):
    if classes[key] == "Basophil":
        continue
    group, field, crop = key.split("_")
    g = f.parent.with_name(f.parent.name.replace("_bmp", "_GT_bmp")) / f.name
    assert g.is_file()
    im = Image.open(f).convert("L")
    y = Image.open(g).convert("L")
    assert y.size == im.size == (575, 575)
    vals = set(np.asarray(y).ravel()[::53].tolist())
    assert vals <= {0, 100, 255}, (key, vals)
    x = np.asarray(im.resize((128, 128), Image.Resampling.BILINEAR))
    m = np.asarray(y.resize((128, 128), Image.Resampling.NEAREST))
    assert set(np.unique(m)) == {0, 100, 255}, (key, np.unique(m))
    records.append((key, group + "_" + field, classes[key], x, m))
print(len(records), "paired", flush=True)
# Choose one eligible crop per field without inspecting its mask, by a deterministic hash.
records.sort(key=lambda r: hashlib.sha256(("field20261223" + r[0]).encode()).digest())
chosen = []
fields = set()
hashes = set()
for r in records:
    dig = hashlib.sha256(r[3].tobytes()).hexdigest()
    if r[1] in fields or dig in hashes:
        continue
    chosen.append(r)
    fields.add(r[1])
    hashes.add(dig)
chosen.sort(key=lambda r: r[0])
x = np.stack([r[3] for r in chosen])
m = np.stack([r[4] for r in chosen])
fields = np.asarray([r[1] for r in chosen])
keys = np.asarray([r[0] for r in chosen])
classes = np.asarray([r[2] for r in chosen])
counts = Counter(classes.tolist())
print("unique fields", len(chosen), counts, flush=True)
A = x.reshape(len(x), -1).astype(np.float32)
A -= A.mean(axis=1, keepdims=True)
A /= np.linalg.norm(A, axis=1, keepdims=True)
C = A @ A.T
np.fill_diagonal(C, 0)
print("max corr", C.max(), "pairs above .97", (C > 0.97).sum() // 2)
print(
    "sizes",
    np.quantile((m == 100).sum((1, 2)), [0, 0.5, 1]),
    np.quantile((m != 0).sum((1, 2)), [0, 0.5, 1]),
)
np.savez_compressed("rb-pool.npz", x=x, m=m, keys=keys, fields=fields, classes=classes)
audit = dict(
    cells=len(paths),
    paired=len(records),
    unique=len(chosen),
    fields=len(set(fields)),
    classes=counts,
    max_pixel_correlation=float(C.max()),
    digest=sha("rb-pool.npz"),
)
Path("pool.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print(audit)
