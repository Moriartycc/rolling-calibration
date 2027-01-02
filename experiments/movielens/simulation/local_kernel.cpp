// MovieLens fixed test panel replay. Run on packed inputs only.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <immintrin.h>
#include <string>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include <omp.h>
using namespace std;
using u8 = uint8_t;
using u64 = uint64_t;
constexpr int G = 13, P = 108, Titles = 9597;
constexpr double Hvals[G] = {0., .05, .075, .10, .125, .15, .175, .20, .225, .25, .275, .30};
int binid(double v) {
    double cuts[] = {.8, .85, .9, .95, 1., 1.05, 1.1, 1.15, 1.2};
    return upper_bound(cuts, cuts + 9, v) - cuts;
}
// per order, group, and checkpoint. Same weights apply to both schedules.
struct Result {
    double val[Titles][4];
    double group[2][4][100];
};
thread_local const double *feat;
struct All {
    Result metrics[G];
};
thread_local const int *ix;
inline void collect(Result &res, int j, double x[2][2][100]) {
    auto z = res.val[ix[j]];
    for (int a = 0; a < 2; a++)
        for (int k = 0; k < 2; k++) {
            double sum = 0;
#pragma omp simd reduction(+ : sum)
            for (int t = 0; t < 100; t++)
                sum += x[a][k][t];
            z[2 * a + k] += sum;
            int group = (feat[220 + j] >= 1.);
            for (int t = 0; t < 100; t++)
                res.group[group][2 * a + k][t] += x[a][k][t];
        }
}
struct Vote {
    int ng, nt;
    int gt[200], tie[200];
};
struct Panel {
    Vote q[100][2][10];
    double u[200];
};

using Pred = const u8 *;
int S[221][10], L[221], H[221];
void initialize() {
    int idx = 0;
    for (int a = 1; a <= 10; ++a)
        for (int b = a; b <= 10; ++b)
            for (int c = b; c <= 10; ++c) {
                ++idx;
                L[idx] = a;
                H[idx] = c;
                for (int k = 1; k <= 10; ++k) {
                    int w = max(1, 2 * (k < b ? b - a : c - b));
                    assert(5040 % w == 0);
                    S[idx][k - 1] = 2 * abs(k - b) * (5040 / w);
                }
            }
    assert(idx == 220);
}

void make_panel(const u8 *rec, Panel *panel) {
    const u8 *y = rec;
    double u[220];
    memcpy(u, rec + 320, sizeof u);
    const u8 *p = rec + 2080;
    int idx[200];
    iota(idx, idx + 200, 0);
    sort(idx, idx + 200, [&](int a, int b) { return u[20 + a] < u[20 + b]; });
    for (int i = 0; i < 200; i++)
        panel->u[i] = u[20 + i];
    for (int a = 0; a < 2; a++) {
        int h = a ? 10 : 1;
        const u8 *base = a ? p + 64000 : p;
        int own[200];
        for (int i = 0; i < 200; i++) {
            int c = base[(i / h) * 320 + 20 + i];
            assert(c);
            own[i] = S[c][y[20 + i] - 1];
        }
        for (int j = 0; j < 100; j++) {
            auto row = panel->q[j][a];
            for (int k = 0; k < 10; k++)
                row[k].nt = row[k].ng = 0;
            for (int r = 0; r < 199; r++) {
                const int *v = S[base[(r / h) * 320 + 220 + j]];
                for (int k = 0; k < 10; k++)
                    if (v[k] > own[r])
                        row[k].gt[row[k].ng++] = r;
            }
            for (int l = 0; l < 200; l++) {
                int r = idx[l];
                if (r == 199)
                    continue;
                const int *v = S[base[(r / h) * 320 + 220 + j]];
                for (int k = 0; k < 10; k++)
                    if (v[k] == own[r])
                        row[k].tie[row[k].nt++] = r;
            }
        }
    }
}
struct alignas(64) Workspace {
    double limit[100], w[200][P], dot[260][P], x[100], ans[100], self[100], eff[100];
};
inline void multiply(Workspace &ws, const double *f, int N) {
    // Store w[i][t] only for i in [t, t+99]. Four films by twelve times.
    for (int i = 0; i < 200; i += 4) {
        int start = max(0, ((i - 99) / 12) * 12), stop = min(100, i + 4);
        for (int t = start; t < stop; t += 12) {
            __m256d a[4][3];
            for (int l = 0; l < 4; l++)
                for (int k = 0; k < 3; k++)
                    a[l][k] = _mm256_setzero_pd();
            for (int q = 0; q < N; q++) {
                const double *d = &ws.dot[q][t], *b = f + q * 200 + i;
                __m256d p0 = _mm256_load_pd(d), p1 = _mm256_load_pd(d + 4), p2 = _mm256_load_pd(d + 8);
                for (int l = 0; l < 4; l++) {
                    __m256d r = _mm256_set1_pd(b[l]);
                    a[l][0] = _mm256_fmadd_pd(r, p0, a[l][0]);
                    a[l][1] = _mm256_fmadd_pd(r, p1, a[l][1]);
                    a[l][2] = _mm256_fmadd_pd(r, p2, a[l][2]);
                }
            }
            for (int l = 0; l < 4; l++)
                for (int k = 0; k < 3; k++)
                    _mm256_store_pd(&ws.w[i + l][t + 4 * k], a[l][k]);
        }
        for (int l = 0; l < 4; l++) {
            fill_n(ws.w[i + l] + start, max(0, i + l - 99 - start), 0.);
            fill(ws.w[i + l] + min(100, i + l + 1), ws.w[i + l] + ((stop + 11) / 12) * 12, 0.);
        }
    }
}
inline void assess(Workspace &ws, const Vote &v, const double *u, double *s, double *cov) {
    auto x = ws.x;
    auto ans = ws.ans;
    fill_n(x, 100, 0.);
    for (int i = 0; i < v.ng; i++) {
        auto w = ws.w[v.gt[i]];
#pragma omp simd
        for (int t = 0; t < 100; t++)
            x[t] += w[t];
    }
// Length of the interval of candidate marks that pass the strict threshold.
#pragma omp simd
    for (int t = 0; t < 100; t++)
        ans[t] = x[t] < ws.limit[t] ? 1. : 0.;
    for (int i = 0; i < v.nt; i++) {
        int r = v.tie[i];
        auto w = ws.w[r];
        const double mark = u[r];
#pragma omp simd
        for (int t = 0; t < 100; t++) {
            x[t] += w[t];
            ans[t] = (x[t] >= ws.limit[t]) ? min(ans[t], mark) : ans[t];
        }
    }
    if (cov)
        copy_n(ans, 100, cov);
    for (int t = 0; t < 100; t++)
        s[t] += ans[t];
}
void oneband(const u8 *y, const double *sd, const Panel &panel, Result &res, double h, int d,
             Workspace &ws) {
    fill_n(ws.limit, 100, .8);
    int N = 16 * d;
    assert(N <= 256);
    // Translating all Gaussian centers by the same constant leaves the exact weights unchanged.
    double center[320];
    double maxval = 0;
    for (int i = 0; i < 320; i++) {
        assert(sd[i] >= 0);
        center[i] = sd[320 + i];
        assert(center[i] >= 0);
        maxval = max(maxval, center[i]);
    }
    int bins = int(maxval * d / h) + N + 3;
    vector<double> phi(bins * 200), hist(bins * 100);
    for (int q = 0; q < bins; q++) {
        double *p = phi.data() + q * 200, *m = hist.data() + q * 100;
        double l = 0, r = 0;
        for (int i = 0; i < 200; i++) {
            double z = (q - 8 * d + .5) / double(d) - center[20 + i] / h;
            p[i] = exp(max(-120., -.5 * z * z));
        }
        for (int t = 0; t < 100; t++) {
            m[t] = l;
            l += p[t + 100];
        }
        for (int i = 100; i < 100; i++)
            r += p[i];
        for (int t = 99; t >= 0; t--) {
            r += p[t];
            m[t] += r;
        }
    }
    for (int j = 0; j < 100; j++) {
        double val = sd[j + 220];
        int bin = binid(val);
        val = center[j + 220];
        int q0 = int(val / h * d + .5);
        assert(q0 >= 0 && q0 + N <= bins);
        fill_n(ws.self, 100, 0.);
        double zsum = 0.;
        for (int k = 0; k < N; k++) {
            int q = q0 + k;
            const double *m = hist.data() + q * 100;
            double z = (q - 8 * d + .5) / double(d) - val / h, p = exp(-.5 * z * z),
                   mass = p / (2.5066282746310005024 * d);
            zsum += mass;
#pragma omp simd
            for (int t = 0; t < 100; t++) {
                double qweight = mass / (m[t] + p);
                ws.dot[k][t] = qweight;
                ws.self[t] += qweight * p;
            }
        }
        assert(abs(zsum - 1.) < 1e-12);
        multiply(ws, phi.data() + q0 * 200, N);
        alignas(64) double sum[100] = {}, vals[2][2][100] = {};
        fill_n(ws.eff, 100, 0.);
        for (int i = 0; i < 199; i++) {
            for (int t = max(0, i - 99); t < min(100, i + 1); t++) {
                double w = ws.w[i][t];
                sum[t] += w;
                ws.eff[t] += w * w;
            }
        }
        for (int a = 0; a < 2; a++)
            for (int k = 0; k < 10; k++)
                assess(ws, panel.q[j][a][k], panel.u, vals[a][1],
                       (k + 1 == y[j + 220]) ? vals[a][0] : nullptr);
        for (int t = 0; t < 100; t++) {
            assert(abs(sum[t] + ws.self[t] - 1.) < 1.e-11);
        }
        collect(res, j, vals);
    }
}
// 5 adverse votes per matching historical movie, threshold 4*(m+1).
// Integer counts keep the strict inequality exact even at rank ties.
void uniform_weights(const u8 *y, const double *sd, const Panel &panel, Result &res, int group,
                     Workspace &ws) {
    for (int t = 0; t < 100; t++) {
        int m = 0;
        for (int i = 0; i < 200; i++) {
            bool use = i >= t && i < t + 100 && (group < 0 || (sd[20 + i] >= 1.) == group);
            ws.w[i][t] = use ? 5. : 0.;
            m += use;
        }
        ws.limit[t] = 4. * (m + 1);
    }
    for (int j = 0; j < 100; j++) {
        if (group >= 0 && (sd[220 + j] >= 1.) != group)
            continue;
        int bin = binid(sd[j + 220]);
        alignas(64) double vals[2][2][100] = {};
        for (int a = 0; a < 2; a++)
            for (int k = 0; k < 10; k++)
                assess(ws, panel.q[j][a][k], panel.u, vals[a][1],
                       (k + 1 == y[j + 220]) ? vals[a][0] : nullptr);
        for (int t = 0; t < 100; t++) {
        }
        collect(res, j, vals);
    }
}
int main(int argc, char **argv) {
    assert(argc == 5);
    initialize();
    const int orders = atoi(argv[2]), d = atoi(argv[3]);
    assert(orders >= 1 && orders <= 12500 && d >= 3 && d <= 16);
    double start = omp_get_wtime();
    vector<u8> dat(size_t(orders) * 72480);
    vector<int> ids(orders * 100);
    vector<double> sdev(orders * 640);
    ifstream in(argv[1], ios::binary), f("features.bin", ios::binary),
        i0("title-index.bin", ios::binary);
    in.read((char *)dat.data(), dat.size());
    f.read((char *)sdev.data(), 8 * sdev.size());
    i0.read((char *)ids.data(), 4 * ids.size());
    assert(in && f && i0);
    for (auto n : ids)
        assert(n >= 0 && n < Titles);
    int threads = omp_get_max_threads(), count = 0;
    vector<All> out(threads);
    cerr << orders << " orders, " << threads << " threads, " << G - 2
         << " bandwidths, data loaded after " << omp_get_wtime() - start << " sec" << endl;
#pragma omp parallel
    {
        auto panel = new Panel;
        auto ws = new Workspace{};
        auto &result = out[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (int i = 0; i < orders; i++) {
            auto rec = dat.data() + i * 72480;
            auto sd = sdev.data() + 640 * i;
            ix = ids.data() + 100 * i;
            feat = sd;
            make_panel(rec, panel);
            uniform_weights(rec, sd, *panel, result.metrics[0], -1, *ws);
            for (int a = 0; a < 2; a++)
                uniform_weights(rec, sd, *panel, result.metrics[12], a, *ws);
            for (int j = 1; j < G - 1; j++)
                oneband(rec, sd, *panel, result.metrics[j], Hvals[j], d, *ws);
            int c;
#pragma omp atomic capture
            c = ++count;
            if (c == 50 || c % 500 == 0 || c == orders)
                cerr << c << " orders in " << omp_get_wtime() - start << " seconds" << endl;
        }
        delete panel;
        delete ws;
    }
    for (int j = 1; j < threads; j++)
        for (int b = 0; b < G; b++)
            for (int n = 0; n < Titles; n++)
                for (int k = 0; k < 4; k++)
                    out[0].metrics[b].val[n][k] += out[j].metrics[b].val[n][k];
    for (int j = 1; j < threads; j++)
        for (int b = 0; b < G; b++)
            for (int g = 0; g < 2; g++)
                for (int k = 0; k < 4; k++)
                    for (int t = 0; t < 100; t++)
                        out[0].metrics[b].group[g][k][t] += out[j].metrics[b].group[g][k][t];
    ofstream fout(argv[4], ios::binary);
    fout.write((char *)&out[0], sizeof(All));
    assert(fout.good());
    cerr << "done " << omp_get_wtime() - start << " sec" << endl;
}
