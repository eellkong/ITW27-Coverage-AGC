// pareto_grid.cpp — coverage-triggered (CT) and assignment-aware (AA) engine.
//
// Solves, exactly, the two protocols of the paper:
//   * CT: stop at the first completion count j with |C(S_j)| >= b.
//   * AA: Bellman recursion for min_lambda lambda*E[e] + (1-lambda)*E[tau].
//
// Model (defaults match the published Figure 1 setting; every value is
// overridable from the command line):
//   M = K workers/blocks (M == K required), assignment A (M x K) with row
//   sums d and column sums r, rho, mu, minimum coverage b_min.
//   For the paper's cyclic setting: M = K = 12, d = r = 4, rho = mu = 1,
//   b_min = 4.
//
//   State s = set of completed workers (bitmask, M bits).
//   C(s) = union of blocks covered by completed workers, cov(s) = |C(s)|.
//   Worker completion order is a uniform random permutation (i.i.d.
//   exponential worker times); the waiting-time increment after j completions
//   is 1/(mu*(M-j)), and rho enters exactly once.
//
//   Assignment-aware stopping: for lambda in [0,1] the Bellman recursion
//       V(s) = 0                                    if cov(s) == K
//       V(s) = (1-lam)*w(s) + avg_m V(s|m)          if cov(s) <  b_min
//       V(s) = min( lam*e(s),
//                   (1-lam)*w(s) + avg_m V(s|m) )   otherwise
//   with w(s) = 1/(mu*(M-|s|)), e(s) = 1/cov(s) - 1/K, and avg over the
//   M-|s| remaining workers (uniform).  The canonical optimal policy uses the
//   deterministic tie-break "prefer stop at equality".
//   NOTE e(s) uses the realized coverage cov(s), never 1/b: the terminal
//   overshoot above b is retained, per the paper's Lemma on the optimal
//   aggregation coefficients.
//
// Modes
//   coverage      : exact DP for every integer b = b_min..K
//   gridpoints    : uniform-lambda-grid sweep, deduplicated operating points
//   vertices      : exact enumeration of all supported deterministic vertices
//                   by affine-breakpoint divide-and-conquer (no lambda grid)
//   vertices-json : as `vertices`, emitted as a JSON fragment for validation
//   mc            : Monte-Carlo cross-check of a policy at a given lambda
//   normalize     : probability-normalization audit of the stopping policy
//   dumpstop      : dump the canonical stopping set at a given lambda
//   dumpcov       : dump the coverage table cov(s)
#include <bits/stdc++.h>
using namespace std;
using ld = long double;

static int M = 12, K = 12;
static int D_LOAD = 4;
static int R_LOAD = -1;                 // column sums; -1 => equal to D_LOAD
static unsigned FULLM = (1u << M) - 1u;
static int N = 1 << M;

// checked freopen: fail loudly instead of silently losing output
static inline void open_out(const std::string& path) {
    if (path.empty()) return;
    if (!freopen(path.c_str(), "w", stdout)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(4);
    }
}

static int g_bmin = 4;
static ld g_rho = 1.0L, g_mu = 1.0L;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Engine {
    vector<unsigned> wmask;            // worker -> block mask
    vector<unsigned> covmask;          // state -> block mask
    vector<unsigned char> cov;         // state -> |C(s)|
    vector<unsigned char> pcount;      // state -> |s|
    vector<vector<int>> layers;        // popcount -> states
    vector<ld> V, E, D;
    vector<unsigned char> stop;
    ld last_oracle_seconds = 0;

    // ---- construction -----------------------------------------------------
    void init(const vector<unsigned>& masks) {
        wmask = masks;
        covmask.assign(N, 0);
        cov.assign(N, 0);
        pcount.assign(N, 0);
        for (int s = 1; s < N; ++s) {
            int lb = __builtin_ctz((unsigned)s);
            int p = s & (s - 1);
            covmask[s] = covmask[p] | wmask[lb];
            cov[s] = (unsigned char)__builtin_popcount(covmask[s]);
            pcount[s] = (unsigned char)(pcount[p] + 1);
        }
        layers.assign(M + 1, {});
        for (int s = 0; s < N; ++s) layers[pcount[s]].push_back(s);
        V.assign(N, 0); E.assign(N, 0); D.assign(N, 0); stop.assign(N, 0);
    }

    // ---- the Bellman recursion at fixed lambda ----------------------------
    // tie: true -> prefer "stop" at equality (canonical rule)
    void solve(ld lam, bool tie_prefer_stop = true) {
        for (int j = M; j >= 0; --j) {
            const int rem = M - j;
            const ld inv = (rem > 0) ? 1.0L / (ld)rem : 0.0L;
            const ld w = (rem > 0) ? 1.0L / (g_mu * (ld)rem) : 0.0L;
            for (int idx = 0; idx < (int)layers[j].size(); ++idx) {
                const unsigned s = (unsigned)layers[j][idx];
                if (cov[s] == K) { V[s] = 0; E[s] = 0; D[s] = 0; stop[s] = 1; continue; }
                ld sumV = 0, sumE = 0, sumD = 0;
                unsigned rembits = FULLM & ~s;
                while (rembits) {
                    int m = __builtin_ctz(rembits);
                    rembits &= rembits - 1;
                    unsigned t = s | (1u << m);
                    sumV += V[t]; sumE += E[t]; sumD += D[t];
                }
                const ld contV = (1.0L - lam) * w + sumV * inv;
                bool st = false;
                if (cov[s] >= g_bmin) {
                    const ld e = 1.0L / (ld)cov[s] - 1.0L / (ld)K;
                    const ld stV = lam * e;
                    if (tie_prefer_stop ? (stV <= contV) : (stV < contV)) st = true;
                }
                if (st) {
                    E[s] = 1.0L / (ld)cov[s] - 1.0L / (ld)K;
                    D[s] = 0; V[s] = lam * E[s];
                } else {
                    E[s] = sumE * inv; D[s] = w + sumD * inv; V[s] = contV;
                }
                stop[s] = (unsigned char)st;
            }
        }
    }

    // ---- coverage-triggered protocol (fixed integer threshold) ------------
    // stop at the first state with cov(s) >= b (full coverage always terminal)
    void solve_coverage(int b) {
        for (int j = M; j >= 0; --j) {
            const int rem = M - j;
            const ld inv = (rem > 0) ? 1.0L / (ld)rem : 0.0L;
            const ld w = (rem > 0) ? 1.0L / (g_mu * (ld)rem) : 0.0L;
            for (int idx = 0; idx < (int)layers[j].size(); ++idx) {
                const unsigned s = (unsigned)layers[j][idx];
                if (cov[s] >= b) {
                    E[s] = 1.0L / (ld)cov[s] - 1.0L / (ld)K; D[s] = 0; stop[s] = 1;
                } else {
                    ld sumE = 0, sumD = 0;
                    unsigned rembits = FULLM & ~s;
                    while (rembits) {
                        int m = __builtin_ctz(rembits); rembits &= rembits - 1;
                        unsigned t = s | (1u << m); sumE += E[t]; sumD += D[t];
                    }
                    E[s] = sumE * inv; D[s] = w + sumD * inv; stop[s] = 0;
                }
            }
        }
    }

    ld total_delay() const { return g_rho + D[0]; }

    uint64_t policy_hash() const {
        uint64_t h = 0;
        for (int s = 0; s < N; ++s) if (stop[s]) h ^= splitmix64((uint64_t)s + 1);
        return h;
    }
    int count_stop_states() const {
        int c = 0; for (int s = 0; s < N; ++s) c += stop[s]; return c;
    }
    // expected number of completed workers at stopping time (exact)
    ld expected_workers() const {
        vector<ld> P(N, 0); P[0] = 1.0L; ld tot = 0;
        for (int j = 0; j <= M; ++j) {
            const int rem = M - j;
            for (int idx = 0; idx < (int)layers[j].size(); ++idx) {
                unsigned s = (unsigned)layers[j][idx];
                if (stop[s]) { tot += P[s] * (ld)j; continue; }
                if (rem == 0) continue;
                ld share = P[s] / (ld)rem;
                unsigned rembits = FULLM & ~s;
                while (rembits) {
                    int m = __builtin_ctz(rembits); rembits &= rembits - 1;
                    P[s | (1u << m)] += share;
                }
            }
        }
        return tot;
    }
    // probability-normalization audit: total stopping mass and worst
    // single-state branch-probability sum error
    pair<ld, ld> normalization_audit() const {
        vector<ld> P(N, 0); P[0] = 1.0L; ld mass = 0; ld worst = 0;
        for (int j = 0; j <= M; ++j) {
            const int rem = M - j;
            for (int idx = 0; idx < (int)layers[j].size(); ++idx) {
                unsigned s = (unsigned)layers[j][idx];
                if (stop[s]) { mass += P[s]; continue; }
                if (rem == 0) continue;
                ld share = P[s] / (ld)rem;
                ld ssum = 0;
                unsigned rembits = FULLM & ~s;
                while (rembits) {
                    int m = __builtin_ctz(rembits); rembits &= rembits - 1;
                    P[s | (1u << m)] += share; ssum += share;
                }
                worst = max(worst, fabsl(ssum - P[s]));
            }
        }
        return {mass, worst};
    }
};

// solve and return (E0, D0, policy hash), where D0 excludes rho
struct Sol { ld E, D; uint64_t pol; };

int main(int argc, char** argv) {
    string mode = "gridpoints";
    string assign_csv;
    string out;
    ld lam = -1;
    int reps = 100000, seed = 12345;
    double bmin_d = 4.0;
    int scanL = 0;
    bool no_tie = false;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto next = [&]() { return string(argv[++i]); };
        if (a == "--mode") mode = next();
        else if (a == "--assign-csv") assign_csv = next();
        else if (a == "--out") out = next();
        else if (a == "--lam") lam = strtold(argv[++i], nullptr);
        else if (a == "--reps") reps = atoi(argv[++i]);
        else if (a == "--seed") seed = atoi(argv[++i]);
        else if (a == "--bmin") bmin_d = atof(argv[++i]);
        else if (a == "--M") M = atoi(argv[++i]);
        else if (a == "--K") K = atoi(argv[++i]);
        else if (a == "--d") D_LOAD = atoi(argv[++i]);
        else if (a == "--r") R_LOAD = atoi(argv[++i]);
        else if (a == "--rho") g_rho = strtold(argv[++i], nullptr);
        else if (a == "--mu") g_mu = strtold(argv[++i], nullptr);
        else if (a == "--scanL") scanL = atoi(argv[++i]);
        else if (a == "--no-tie-prefer-stop") no_tie = true;
        else if (a == "--verbose") verbose = true;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (M < 2 || M > 24) { fprintf(stderr, "M out of supported range (2..24)\n"); return 2; }
    if (K != M) { fprintf(stderr, "this engine uses M == K\n"); return 2; }
    if (D_LOAD < 1 || D_LOAD > K) { fprintf(stderr, "bad d\n"); return 2; }
    if (R_LOAD < 0) R_LOAD = D_LOAD;
    if (R_LOAD < 1 || R_LOAD > M) { fprintf(stderr, "bad r\n"); return 2; }
    if (!(g_mu > 0)) { fprintf(stderr, "mu must be positive\n"); return 2; }
    if (g_rho < 0) { fprintf(stderr, "rho must be non-negative\n"); return 2; }
    N = 1 << M;
    FULLM = (1u << M) - 1u;
    if (bmin_d < 0) bmin_d = (double)D_LOAD;
    g_bmin = (int)llround(bmin_d);

    // ---------------- assignment ----------------
    // The assignment matrix is ALWAYS read from --assign-csv.  The consecutive
    // cyclic closed form is additionally reconstructed and compared, so a
    // corrupted or substituted matrix can never pass unnoticed.
    if (assign_csv.empty()) {
        fprintf(stderr, "need --assign-csv (the frozen assignment matrix)\n"); return 2;
    }
    vector<unsigned> masks(M, 0);
    {
        ifstream f(assign_csv);
        if (!f) { fprintf(stderr, "cannot open %s\n", assign_csv.c_str()); return 2; }
        string line; int row = 0;
        while (getline(f, line) && row < M) {
            if (line.empty()) continue;
            stringstream ss(line); string cell; int col = 0;
            while (getline(ss, cell, ',') && col < K) {
                int v = atoi(cell.c_str());
                if (v) masks[row] |= 1u << col;
                ++col;
            }
            ++row;
        }
        if (row != M) { fprintf(stderr, "assignment file has %d rows, expected %d\n", row, M); return 2; }
    }

    // structural checks on the assignment
    {
        vector<int> rowsum(M, 0), colsum(K, 0);
        for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k)
            if (masks[m] >> k & 1) { rowsum[m]++; colsum[k]++; }
        for (int m = 0; m < M; ++m) if (rowsum[m] != D_LOAD) { fprintf(stderr, "row %d sum %d != d=%d\n", m, rowsum[m], D_LOAD); return 3; }
        for (int k = 0; k < K; ++k) if (colsum[k] != R_LOAD) { fprintf(stderr, "col %d sum %d != r=%d\n", k, colsum[k], R_LOAD); return 3; }
    }

    // the loaded matrix must be the consecutive cyclic assignment
    // (worker m covers blocks {m, ..., m+d-1} mod K); report loudly otherwise.
    {
        vector<unsigned> cyc(M, 0);
        for (int m = 0; m < M; ++m)
            for (int z = 0; z < D_LOAD; ++z) cyc[m] |= 1u << ((m + z) % K);
        if (cyc != masks)
            fprintf(stderr, "WARNING: %s is NOT the consecutive cyclic assignment; "
                            "continuing with the file as given.\n", assign_csv.c_str());
        else if (verbose)
            fprintf(stderr, "assignment matches the consecutive cyclic closed form\n");
    }

    Engine eng; eng.init(masks);

    auto now = []() { return chrono::steady_clock::now(); };

    // ---------------- modes ----------------
    if (mode == "coverage") {
        open_out(out);
        printf("b,expected_delay,expected_error,expected_workers\n");
        cout << setprecision(17);
        for (int b = g_bmin; b <= K; ++b) {
            eng.solve_coverage(b);
            printf("%d,%.17g,%.17g,%.17g\n", b, (double)eng.total_delay(),
                   (double)eng.E[0], (double)eng.expected_workers());
        }
        return 0;
    }

    if (mode == "vertices" || mode == "vertices-json") {
        auto oracle = [&](ld x) -> Sol {
            auto t0 = now();
            eng.solve(x, !no_tie);
            Sol s; s.E = eng.E[0]; s.D = eng.D[0]; s.pol = eng.policy_hash();
            if (verbose) fprintf(stderr, "oracle lam=%.21Lg E=%.21Lg D=%.21Lg pol=%016llx %.3fs\n",
                                 x, s.E, s.D, (unsigned long long)s.pol,
                                 chrono::duration<double>(now() - t0).count());
            return s;
        };
        vector<Sol> verts;
        auto add = [&](const Sol& s) {
            for (auto& v : verts) if (v.E == s.E && v.D == s.D) return false;
            verts.push_back(s); return true;
        };
        Sol sa = oracle(0.0L), sb = oracle(1.0L);
        add(sa); add(sb);
        struct Item { ld a, b; Sol s1, s2; };
        vector<Item> stk;
        stk.push_back({0.0L, 1.0L, sa, sb});
        long long calls = 2;
        long long stack_guard = 0;
        while (!stk.empty()) {
            if (++stack_guard > 2000000LL) { fprintf(stderr, "STACK GUARD TRIPPED\n"); break; }
            Item it = stk.back(); stk.pop_back();
            if (it.s1.E == it.s2.E && it.s1.D == it.s2.D) continue;   // same line
            ld num = it.s2.D - it.s1.D;
            ld den = (it.s1.E - it.s2.E) + (it.s2.D - it.s1.D);
            if (den <= 0.0L) continue;                                // defensive
            ld x = num / den;
            // If the crossing point of the two endpoint-optimal lines lies at or
            // outside an endpoint, then that endpoint line is optimal at both
            // ends of the interval: every other line is >= it on [a,b] (all
            // lines are affine), so the envelope on [a,b] is that single line.
            if (x >= it.b) continue;   // envelope = s1's line on [a,b]
            if (x <= it.a) continue;   // envelope = s2's line on [a,b]
            Sol sm = oracle(x); ++calls;
            if (sm.E == it.s1.E && sm.D == it.s1.D) {
                stk.push_back({x, it.b, sm, it.s2});
            } else if (sm.E == it.s2.E && sm.D == it.s2.D) {
                stk.push_back({it.a, x, it.s1, sm});
            } else {
                add(sm);
                stk.push_back({it.a, x, it.s1, sm});
                stk.push_back({x, it.b, sm, it.s2});
            }
        }
        sort(verts.begin(), verts.end(), [](const Sol& a, const Sol& b) { return a.E > b.E; });
        // lambda intervals from consecutive crossings (E decreasing, D increasing)
        vector<ld> bound(verts.size() + 1);
        bound[0] = 0.0L; bound.back() = 1.0L;
        for (size_t i = 0; i + 1 < verts.size(); ++i) {
            ld num = verts[i + 1].D - verts[i].D;
            ld den = (verts[i].E - verts[i + 1].E) + (verts[i + 1].D - verts[i].D);
            bound[i + 1] = (fabsl(den) < 1e-300L) ? (bound[i] + 1.0L) / 2.0L : num / den;
        }
        if (mode == "vertices-json") {
            if (out.empty()) { fprintf(stderr, "vertices-json needs --out\n"); return 2; }
            FILE* f = fopen(out.c_str(), "w");
            if (!f) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 2; }
            fprintf(f, "{\n");
            fprintf(f, "  \"mode\": \"exact affine-breakpoint enumeration\",\n");
            fprintf(f, "  \"note\": \"audit reference; the published construction is the "
                       "uniform-lambda grid\",\n");
            fprintf(f, "  \"setting\": {\"M\": %d, \"K\": %d, \"d\": %d, \"r\": %d, "
                       "\"rho\": %.17Lg, \"mu\": %.17Lg, \"b_min\": %d},\n",
                    M, K, D_LOAD, R_LOAD, g_rho, g_mu, g_bmin);
            fprintf(f, "  \"n_supported_vertices\": %zu,\n", verts.size());
            fprintf(f, "  \"vertices\": [\n");
            for (size_t i = 0; i < verts.size(); ++i)
                fprintf(f, "    [%.17Lg, %.17Lg]%s\n", g_rho + verts[i].D, verts[i].E,
                        i + 1 < verts.size() ? "," : "");
            fprintf(f, "  ],\n");
            fprintf(f, "  \"lambda_intervals\": [\n");
            for (size_t i = 0; i < verts.size(); ++i)
                fprintf(f, "    [%.17Lg, %.17Lg]%s\n", bound[i], bound[i + 1],
                        i + 1 < verts.size() ? "," : "");
            fprintf(f, "  ]\n}\n");
            fclose(f);
            fprintf(stderr, "mode=vertices-json n_oracle_calls=%lld n_vertices=%zu -> %s\n",
                    calls, verts.size(), out.c_str());
            return 0;
        }
        open_out(out);
        printf("vertex_index,expected_error,expected_delay,lambda_lo,lambda_hi,representative_lambda,stop_state_count,certified,policy_hash\n");
        cout << setprecision(21);
        for (size_t i = 0; i < verts.size(); ++i) {
            ld mid = (bound[i] + bound[i + 1]) / 2.0L;
            // certificate: the canonical optimal line at the interval midpoint
            // must be exactly this vertex
            eng.solve(mid, !no_tie); ++calls;
            int ok = (eng.E[0] == verts[i].E && eng.D[0] == verts[i].D) ? 1 : 0;
            printf("%zu,%.21Lg,%.21Lg,%.21Lg,%.21Lg,%.21Lg,%d,%d,%016llx\n",
                   i, verts[i].E, g_rho + verts[i].D, bound[i], bound[i + 1], mid,
                   eng.count_stop_states(), ok, (unsigned long long)verts[i].pol);
        }
        fprintf(stderr, "mode=vertices n_oracle_calls=%lld n_vertices=%zu\n", calls, verts.size());
        return 0;
    }

    if (mode == "gridpoints") {
        int L = scanL > 0 ? scanL : 1000;
        struct Pt { ld E, D, lam; };
        vector<Pt> pts;
        unordered_set<uint64_t> seen;
        seen.reserve(4096);
        long long calls = 0;
        for (int q = 1; q < L; ++q) {
            ld x = (ld)q / (ld)L;                      // uniform grid in (0,1)
            eng.solve(x, !no_tie);                     // weighted Bellman problem
            ld E0 = eng.E[0], D0 = eng.D[0];           // returned protocol values
            uint64_t h = 1469598103934665603ULL;
            const unsigned char* pe = (const unsigned char*)&E0;
            const unsigned char* pd = (const unsigned char*)&D0;
            for (size_t i = 0; i < sizeof(ld); ++i) { h ^= pe[i]; h *= 1099511628211ULL; }
            for (size_t i = 0; i < sizeof(ld); ++i) { h ^= pd[i]; h *= 1099511628211ULL; }
            ++calls;
            if (seen.insert(h).second) pts.push_back({E0, D0, x});
        }
        sort(pts.begin(), pts.end(),
             [](const Pt& a, const Pt& b) { return a.E > b.E; });
        open_out(out);
        printf("expected_error,expected_delay,representative_lambda\n");
        cout << setprecision(21);
        for (auto& p : pts) printf("%.21Lg,%.21Lg,%.21Lg\n", p.E, g_rho + p.D, p.lam);
        fprintf(stderr, "mode=gridpoints L=%d n_sampled=%d n_distinct=%zu calls=%lld\n",
                L, L - 1, pts.size(), calls);
        return 0;
    }

    if (mode == "mc") {
        if (lam < 0) { fprintf(stderr, "need --lam\n"); return 2; }
        eng.solve(lam, !no_tie);
        ld dpE = eng.E[0], dpD = g_rho + eng.D[0];
        // simulate
        mt19937_64 rng(seed);
        vector<int> perm(M);
        iota(perm.begin(), perm.end(), 0);
        ld sumT = 0, sumErr = 0, sumW = 0;
        for (int r = 0; r < reps; ++r) {
            shuffle(perm.begin(), perm.end(), rng);
            unsigned s = 0; ld t = 0;
            int used = 0;
            for (int i = 0; i < M; ++i) {
                int w = perm[i];
                t += 1.0L / (g_mu * (ld)(M - i));
                s |= 1u << w; ++used;
                if (eng.stop[s]) break;
            }
            unsigned cm = 0;
            while (s) { int m = __builtin_ctz(s); s &= s - 1; cm |= masks[m]; }
            int c = __builtin_popcount(cm);
            sumT += g_rho + t; sumErr += 1.0L / (ld)c - 1.0L / (ld)K; sumW += used;
        }
        printf("lam=%.17Lg dp_delay=%.17Lg mc_delay=%.17Lg dp_error=%.17Lg mc_error=%.17Lg "
               "dp_workers=%.17Lg mc_workers=%.17Lg reps=%d\n",
               lam, dpD, sumT / reps, dpE, sumErr / reps, eng.expected_workers(), sumW / reps, reps);
        return 0;
    }

    if (mode == "dumpstop") {
        if (lam < 0) { fprintf(stderr, "need --lam\n"); return 2; }
        eng.solve(lam, !no_tie);
        if (out.empty()) { fprintf(stderr, "need --out\n"); return 2; }
        FILE* f = fopen(out.c_str(), "wb");
        fwrite(eng.stop.data(), 1, N, f);
        fclose(f);
        fprintf(stderr, "dumped stop set lam=%Lg E=%.21Lg D=%.21Lg stop_states=%d\n",
                lam, eng.E[0], g_rho + eng.D[0], eng.count_stop_states());
        return 0;
    }

    if (mode == "dumpcov") {
        if (out.empty()) { fprintf(stderr, "need --out\n"); return 2; }
        FILE* f = fopen(out.c_str(), "wb");
        fwrite(eng.cov.data(), 1, N, f);
        fclose(f);
        fprintf(stderr, "dumped coverage table\n");
        return 0;
    }

    if (mode == "normalize") {
        eng.solve(lam >= 0 ? lam : 0.5L, !no_tie);
        auto res = eng.normalization_audit();
        printf("lam=%.17Lg stopping_mass=%.21Lg mass_error=%.6Le worst_branch_sum_error=%.6Le\n",
               lam >= 0 ? lam : 0.5L, res.first, fabsl(res.first - 1.0L), res.second);
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
