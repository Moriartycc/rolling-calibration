// MovieLens 200 feedback replays. No model calls, no test feedback.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include <chrono>
#include <omp.h>
using namespace std;
using B = uint8_t;
using U = uint64_t;
constexpr int H = 200, P = 100, M = 12, D = 72480, Z = 115;
struct Cell {
    double cov, size;
};
struct Path {
    Cell x[2][H][M];
};
struct Hits {
    B x[2][H][10];
};
int sc[221][10], ni[221], L[221], R[221];
B lt[Z][221], eq[Z][221]; // label counts below and equal to each score
vector<int> grid;
vector<double> f;
double powstep[H];
void init() {
    int code = 0;
    for (int a = 1; a <= 10; a++)
        for (int b = a; b <= 10; b++)
            for (int c = b; c <= 10; c++) {
                code++;
                L[code] = a;
                R[code] = c;
                ni[code] = c - a + 1;
                for (int y = 1; y <= 10; y++) {
                    int w = max(1, 2 * (y < b ? b - a : c - b));
                    assert(5040 % w == 0);
                    sc[code][y - 1] = 2 * abs(y - b) * (5040 / w);
                    grid.push_back(sc[code][y - 1]);
                }
            }
    assert(code == 220);
    sort(grid.begin(), grid.end());
    grid.erase(unique(grid.begin(), grid.end()), grid.end());
    assert(grid.size() + 2 < Z);
    for (int x : grid)
        f.push_back(x / 5040.);
    for (int k = 1; k <= 220; k++)
        for (int y = 0; y < 10; y++) {
            int r = lower_bound(grid.begin(), grid.end(), sc[k][y]) - grid.begin();
            sc[k][y] = r;
        }
}
constexpr int Q = 2461, DEN = 10000000, FIX = 61;
struct Setting {
    int rate;
    double decay;
};
Setting settings[Q];
double steps[H][Q];
void setup() {
    int ix = 0;
    vector<int> rates = {0, 100, 200, 500};
    for (int ten : {10, 100, 1000, 10000})
        for (int a : {100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900})
            rates.push_back(ten * a);
    rates.push_back(DEN);
    assert(rates.size() == FIX && is_sorted(rates.begin(), rates.end()));
    for (int b = 0; b <= 40; b++)
        for (int rate : rates) {
            if (b && !rate)
                continue;
            settings[ix] = {rate, b / 40.};
            for (int t = 0; t < H; t++)
                steps[t][ix] = rate / double(DEN) * pow(t + 1., -b / 40.);
            ix++;
        }
    assert(ix == Q);
}
struct Stats {
    double c = 0, s = 0, dc = 0, ds = 0;
    inline void plus(const Stats &o) {
        c += o.c;
        s += o.s;
        dc += o.dc;
        ds += o.ds;
    }
};
struct Run {
    Stats tot[2][2][Q];
};
void replay(const B *rec, int h, Stats (*tot)[Q]) {
    const B *p = rec + 2080 + (h == 1 ? 0 : 64000);
    const B *y = rec + 20, *truth = rec + 220;
    double u[H], us[H];
    memcpy(u, rec + 320 + 20 * sizeof(double), sizeof u);
    int pos[H], keys[H], order[P + 1];
    iota(pos, pos + H, 0);
    sort(pos, pos + H, [&](int a, int b) { return u[a] < u[b]; });
    for (int i = 0; i < H; i++) {
        int t = pos[i], a = p[(t / h) * 320 + 20 + t];
        assert(a > 0 && a <= 220 && y[t] >= 1 && y[t] <= 10);
        us[i] = u[t];
        assert(us[i] > 0 && us[i] < 1 && (!i || us[i] > us[i - 1]));
        keys[t] = sc[a][y[t] - 1] * 256 + i;
    }
    double a[Q], prevC[Q], prevS[Q];
    int state[FIX];
    fill(a, a + Q, .2);
    fill(state, state + FIX, DEN);
    for (int t = 0; t < H; t++) {
        int m = min(t, P);
        const B *pan = p + (t / h) * 320 + 220;
        int c[Z] = {}, s[Z] = {};
        for (int j = 0; j < 100; j++) {
            int r = pan[j];
            assert(r > 0 && r <= 220 && truth[j] > 0 && truth[j] <= 10);
            ++c[sc[r][truth[j] - 1]];
            for (int k = 0; k < 10; k++)
                ++s[sc[r][k]];
        }
        int nc[Z] = {}, ns[Z] = {};
        for (size_t j = 1; j <= grid.size(); j++) {
            nc[j] = nc[j - 1] + c[j - 1];
            ns[j] = ns[j - 1] + s[j - 1];
        }
        assert(nc[grid.size()] == 100 && ns[grid.size()] == 1000);
        double cov[P + 2], sz[P + 2];
        cov[0] = sz[0] = 0;
        cov[m + 1] = 1.;
        sz[m + 1] = 10.;
        for (int k = 1; k <= m; k++) {
            int g = order[k - 1] / 256;
            double z = us[order[k - 1] % 256];
            cov[k] = (nc[g] + z * c[g]) / 100.;
            sz[k] = (ns[g] + z * s[g]) / 100.;
        }
        int liveRank = lower_bound(order, order + m, keys[t]) - order + 1;
        auto add = [&](int j, int k) {
            double C = cov[k], S = sz[k], dC = t ? abs(C - prevC[j]) : 0,
                   dS = t ? abs(S - prevS[j]) : 0;
            tot[0][j].plus({C, S, dC, dS});
            if (t >= 100)
                tot[1][j].plus({C, S, t > 100 ? dC : 0, t > 100 ? dS : 0});
            prevC[j] = C;
            prevS[j] = S;
        };
        // Exact rationals for fixed steps: alpha = state/(5 DEN).
        for (int j = 0; j < FIX; j++) {
            int k = (!m || state[j] < 0)  ? m + 1
                    : state[j] >= 5 * DEN ? 0
                                          : int(((5LL * DEN - state[j]) * m + 5 * DEN - 1) / (5 * DEN));
            state[j] += settings[j].rate * (liveRank <= k ? 1 : -4);
            add(j, k);
        }
        for (int j = FIX; j < Q; j++) {
            int k = !m ? 1 : clamp((int)ceil((1. - a[j]) * m), 0, m + 1);
            a[j] += steps[t][j] * (liveRank <= k ? .2 : -.8);
            add(j, k);
        }
        if (t + 1 == H)
            break;
        if (m == P) {
            auto q = lower_bound(order, order + m, keys[t - P]);
            assert(q < order + m && *q == keys[t - P]);
            move(q + 1, order + m, q);
            m--;
        }
        auto q = lower_bound(order, order + m, keys[t]);
        move_backward(q, order + m, order + m + 1);
        *q = keys[t];
    }
}
int main(int argc, char **argv) {
    assert(argc == 4);
    init();
    setup();
    int n = atoi(argv[2]);
    assert(1 <= n && n <= 250);
    auto t0 = chrono::steady_clock::now();
    ifstream f1(argv[1], ios::binary);
    assert(f1);
    vector<B> data(50LL * n * D);
    int n1 = n;
    f1.read((char *)data.data(), 50LL * n1 * D);
    assert(f1.good());

    vector<Run> sum(omp_get_max_threads());
    int count = 0;
    cerr << "Grid " << Q << " viewers " << n << " threads " << sum.size() << " read "
         << chrono::duration<double>(chrono::steady_clock::now() - t0).count() << "s" << endl;
#pragma omp parallel for schedule(static)
    for (int v = 0; v < n; v++) {
        auto &st = sum[omp_get_thread_num()];
        for (int r = 0; r < 50; r++)
            for (int s = 0; s < 2; s++)
                replay(data.data() + (v * 50 + r) * D, s == 0 ? 1 : 10, st.tot[s]);
#pragma omp critical
        {
            ++count;
            if (count == 1 || count % 25 == 0 || count == n)
                cerr << "completed " << count << " elapsed "
                     << chrono::duration<double>(chrono::steady_clock::now() - t0).count() << "s"
                     << endl;
        }
    }
    ofstream out(argv[3]);
    assert(out.good());
    out.precision(16);
    out << "refresh,first,last,orders,eta0,decay,coverage,size,change_pp,change_size\n";
    for (int h = 0; h < 2; h++)
        for (int w = 0; w < 2; w++)
            for (int j = 0; j < Q; j++) {
                int T = 200 - 100 * w, L = n * 50;
                Stats A;
                for (auto &z : sum)
                    A.plus(z.tot[h][w][j]);
                out << (h ? 10 : 1) << "," << 1 + w * 100 << ",200," << L << ","
                    << settings[j].rate / double(DEN) << "," << settings[j].decay << ","
                    << A.c / (T * L) << "," << A.s / (T * L) << "," << A.dc * 100 / ((T - 1) * L) << ","
                    << A.ds / ((T - 1) * L) << "\n";
            }
}
