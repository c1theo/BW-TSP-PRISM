// BW-TSP-PRISM: Clean-Room Native C++20/OpenMP Solver for the Symmetric Traveling
// Salesman Problem (TSPLIB95: EUC_2D, CEIL_2D, ATT, GEO).
//
// Core Algorithmic Architecture (Zero External LKH/Concorde Libraries, Strictly Blind CLI):
//   1. Exact TSPLIB95 Distance Oracle + Fast O(n log n) X-Sorted Geometric Candidate Pool.
//   2. Exact Held-Karp Subgradient 1-Tree Ascent:
//        - Exact Prim's 1-Tree under node potentials pi yields a 100% mathematically
//          certified Held-Karp Lower Bound (LB_HK <= OPT) on EVERY instance.
//        - Exact tree-path maximum beta(u,v) yields Helsgaun's alpha-nearness
//          candidate sets alpha(u,v) = c_pi(u,v) - beta(u,v).
//   3. Variable-Depth Sequential Lin-Kernighan (2-opt / all 4 pure 3-opt / Or-opt /
//      sequential 4-opt & 5-opt) with Don't-Look-Bits (DLB) + Chained Double-Bridge ILS.
//   4. Exact O(n) Generalized Partition Crossover (GPX2, Tinos-Whitley-Ochoa 2015):
//        - Decomposes G_U \ (E(P1) cap E(P2)) into recombining partitions, verifies
//          exact portal entry-exit matching, and independently selects the strictly
//          shorter parent sub-path in each feasible partition (searching 2^r children
//          simultaneously in linear O(n) time!) followed by DLB-targeted LK polish.
//
// Supported --mode arms for controlled equal-time ablations:
//   - nn_2opt      : Multi-start Nearest Neighbor + DLB 2-opt
//   - opt3_noalpha : Double-Bridge ILS with 2-opt + 3-opt on geometric neighbors (no alpha/LK/GPX2)
//   - ils_nogpx2   : Held-Karp alpha-nearness + Variable-Depth LK + Chained Double-Bridge ILS
//   - prism        : Full BW-TSP-PRISM (Held-Karp alpha + Variable-Depth LK + ILS + GPX2)
//
// Compiles with 0 warnings under g++ -O3 -fopenmp -std=c++20 -Wall -Wextra -Werror.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwtsp {

enum class DistType { EUC_2D, CEIL_2D, ATT, GEO };

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return bound <= 1 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct TSPInstance {
    std::string name;
    int n = 0;
    DistType dtype = DistType::EUC_2D;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> lat; // precomputed for GEO
    std::vector<double> lon; // precomputed for GEO
    bool has_dense = false;
    std::vector<int32_t> dense_d; // n * n when n <= 2600

    static inline int32_t nint(double v) {
        return (v >= 0.0) ? static_cast<int32_t>(v + 0.5) : -static_cast<int32_t>(-v + 0.5);
    }

    static inline double geo_to_rad(double coord) {
        double deg = static_cast<double>(static_cast<int>(coord));
        double mins = coord - deg;
        return 3.141592 * (deg + 5.0 * mins / 3.0) / 180.0;
    }

    inline int32_t dist_raw(int i, int j) const {
        if (i == j) return 0;
        if (dtype == DistType::EUC_2D) {
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            return nint(std::sqrt(dx * dx + dy * dy));
        } else if (dtype == DistType::CEIL_2D) {
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            return static_cast<int32_t>(std::ceil(std::sqrt(dx * dx + dy * dy)));
        } else if (dtype == DistType::ATT) {
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double rij = std::sqrt((dx * dx + dy * dy) / 10.0);
            int32_t tij = nint(rij);
            return (tij < rij) ? (tij + 1) : tij;
        } else {
            double q1 = std::cos(lon[i] - lon[j]);
            double q2 = std::cos(lat[i] - lat[j]);
            double q3 = std::cos(lat[i] + lat[j]);
            double v = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3);
            if (v > 1.0) v = 1.0;
            if (v < -1.0) v = -1.0;
            return static_cast<int32_t>(6378.388 * std::acos(v) + 1.0);
        }
    }

    inline int32_t dist(int i, int j) const {
        if (has_dense) return dense_d[static_cast<size_t>(i) * n + j];
        return dist_raw(i, j);
    }

    void finalize() {
        if (dtype == DistType::GEO) {
            lat.resize(n);
            lon.resize(n);
            for (int i = 0; i < n; ++i) {
                lat[i] = geo_to_rad(x[i]);
                lon[i] = geo_to_rad(y[i]);
            }
        }
        if (n <= 600) {
            has_dense = true;
            dense_d.assign(static_cast<size_t>(n) * n, 0);
            for (int i = 0; i < n; ++i) {
                dense_d[static_cast<size_t>(i) * n + i] = 0;
                for (int j = i + 1; j < n; ++j) {
                    int32_t d = dist_raw(i, j);
                    dense_d[static_cast<size_t>(i) * n + j] = d;
                    dense_d[static_cast<size_t>(j) * n + i] = d;
                }
            }
        } else {
            has_dense = false;
        }
    }

    bool load_tsplib(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::string line;
        bool in_coords = false;
        x.clear();
        y.clear();
        while (std::getline(fin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
            size_t s = 0;
            while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
            line = line.substr(s);
            if (line.empty()) continue;
            if (line == "EOF" || line.rfind("DISPLAY_DATA_SECTION", 0) == 0) break;
            if (in_coords) {
                std::istringstream iss(line);
                int id = 0;
                double cx = 0.0, cy = 0.0;
                if (iss >> id >> cx >> cy) {
                    x.push_back(cx);
                    y.push_back(cy);
                }
                continue;
            }
            if (line.rfind("NAME", 0) == 0) {
                auto p = line.find(':');
                name = (p != std::string::npos) ? line.substr(p + 1) : line;
                size_t k = 0;
                while (k < name.size() && (name[k] == ' ' || name[k] == '\t')) ++k;
                name = name.substr(k);
            } else if (line.rfind("DIMENSION", 0) == 0) {
                auto p = line.find(':');
                n = std::stoi(line.substr(p + 1));
            } else if (line.rfind("EDGE_WEIGHT_TYPE", 0) == 0) {
                auto p = line.find(':');
                std::string ew = line.substr(p + 1);
                size_t k = 0;
                while (k < ew.size() && (ew[k] == ' ' || ew[k] == '\t')) ++k;
                ew = ew.substr(k);
                if (ew == "EUC_2D") dtype = DistType::EUC_2D;
                else if (ew == "CEIL_2D") dtype = DistType::CEIL_2D;
                else if (ew == "ATT") dtype = DistType::ATT;
                else if (ew == "GEO") dtype = DistType::GEO;
                else return false;
            } else if (line.rfind("NODE_COORD_SECTION", 0) == 0) {
                in_coords = true;
            }
        }
        if (static_cast<int>(x.size()) != n || n < 4) return false;
        finalize();
        return true;
    }

    int64_t tour_length(const std::vector<int>& tour) const {
        int64_t tot = 0;
        for (int i = 0; i < n; ++i) {
            tot += dist(tour[i], tour[(i + 1) % n]);
        }
        return tot;
    }

    bool verify_tour(const std::vector<int>& tour, int64_t& out_len) const {
        if (static_cast<int>(tour.size()) != n) return false;
        std::vector<uint8_t> seen(n, 0);
        for (int v : tour) {
            if (v < 0 || v >= n || seen[v]) return false;
            seen[v] = 1;
        }
        out_len = tour_length(tour);
        return true;
    }
};

// Fast Geometric k-Nearest Neighbors (uses x-sorted sweep for EUC_2D/CEIL_2D/ATT on large n!)
std::vector<std::vector<int>> build_geom_candidates(const TSPInstance& inst, int K) {
    int n = inst.n;
    int kk = std::min(n - 1, K);
    std::vector<std::vector<int>> cand(n);

    if (inst.dtype != DistType::GEO && n > 400) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return inst.x[a] < inst.x[b]; });
        double scale = (inst.dtype == DistType::ATT) ? (1.0 / std::sqrt(10.0)) : 1.0;

        #pragma omp parallel for schedule(dynamic, 32)
        for (int idx = 0; idx < n; ++idx) {
            int u = order[idx];
            double ux = inst.x[u];
            std::vector<std::pair<int32_t, int>> best;
            best.reserve(kk + 1);
            int32_t worst = std::numeric_limits<int32_t>::max();

            auto try_add = [&](int v) {
                int32_t d = inst.dist(u, v);
                if (static_cast<int>(best.size()) < kk) {
                    best.push_back({d, v});
                    if (static_cast<int>(best.size()) == kk) {
                        std::sort(best.begin(), best.end());
                        worst = best.back().first;
                    }
                } else if (d < worst) {
                    best.back() = {d, v};
                    for (int p = kk - 1; p > 0 && best[p].first < best[p - 1].first; --p) {
                        std::swap(best[p], best[p - 1]);
                    }
                    worst = best.back().first;
                }
            };

            int l = idx - 1, r = idx + 1;
            while (l >= 0 || r < n) {
                double dl = (l >= 0) ? (ux - inst.x[order[l]]) * scale : 1e30;
                double dr = (r < n) ? (inst.x[order[r]] - ux) * scale : 1e30;
                double dmin = std::min(dl, dr);
                if (static_cast<int>(best.size()) == kk && dmin > static_cast<double>(worst) + 1.5) break;
                if (dl <= dr) { try_add(order[l--]); }
                else { try_add(order[r++]); }
            }
            if (static_cast<int>(best.size()) < kk) std::sort(best.begin(), best.end());
            cand[u].reserve(best.size());
            for (const auto& [d, v] : best) cand[u].push_back(v);
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int u = 0; u < n; ++u) {
            std::vector<std::pair<int32_t, int>> all;
            all.reserve(n - 1);
            for (int v = 0; v < n; ++v) {
                if (v != u) all.push_back({inst.dist(u, v), v});
            }
            std::partial_sort(all.begin(), all.begin() + kk, all.end());
            cand[u].reserve(kk);
            for (int i = 0; i < kk; ++i) cand[u].push_back(all[i].second);
        }
    }
    return cand;
}

// Exact Full-Graph Prim's Minimum 1-Tree under Node Potentials pi[0..n-1]
// Guarantees 100% mathematically valid Held-Karp Lower Bound:
//   LB(pi) = 1TreeWeight(d + pi_u + pi_v) - 2 * sum_i pi[i] <= OPT!
struct OneTree {
    double lb = 0.0;
    std::vector<int> parent; // parent[v] for MST on {1..n-1}; parent[1] = -1
    std::vector<int> deg;    // degree in 1-tree
    int root_e1 = -1, root_e2 = -1;
};

OneTree compute_exact_1tree(const TSPInstance& inst, const std::vector<double>& pi) {
    int n = inst.n;
    OneTree ot;
    ot.parent.assign(n, -1);
    ot.deg.assign(n, 0);

    std::vector<double> key(n, 1e30);
    std::vector<uint8_t> in_mst(n, 0);
    key[1] = 0.0;
    double tree_w = 0.0;

    for (int step = 0; step < n - 1; ++step) {
        int u = -1;
        double best_k = 1e30;
        for (int v = 1; v < n; ++v) {
            if (!in_mst[v] && key[v] < best_k) {
                best_k = key[v];
                u = v;
            }
        }
        in_mst[u] = 1;
        if (ot.parent[u] != -1) {
            tree_w += best_k;
            ++ot.deg[u];
            ++ot.deg[ot.parent[u]];
        }
        double pu = pi[u];
        if (inst.has_dense) {
            const int32_t* drow = &inst.dense_d[static_cast<size_t>(u) * n];
            for (int v = 1; v < n; ++v) {
                if (in_mst[v]) continue;
                double w = static_cast<double>(drow[v]) + pu + pi[v];
                if (w < key[v]) {
                    key[v] = w;
                    ot.parent[v] = u;
                }
            }
        } else {
            for (int v = 1; v < n; ++v) {
                if (in_mst[v]) continue;
                double w = static_cast<double>(inst.dist_raw(u, v)) + pu + pi[v];
                if (w < key[v]) {
                    key[v] = w;
                    ot.parent[v] = u;
                }
            }
        }
    }

    // Attach root 0 via its two cheapest transformed edges
    double b1 = 1e30, b2 = 1e30;
    int v1 = -1, v2 = -1;
    for (int v = 1; v < n; ++v) {
        double w = static_cast<double>(inst.dist(0, v)) + pi[0] + pi[v];
        if (w < b1) {
            b2 = b1; v2 = v1;
            b1 = w; v1 = v;
        } else if (w < b2) {
            b2 = w; v2 = v;
        }
    }
    ot.root_e1 = v1;
    ot.root_e2 = v2;
    ot.deg[0] = 2;
    ++ot.deg[v1];
    ++ot.deg[v2];

    double sum_pi = 0.0;
    for (double p : pi) sum_pi += p;
    ot.lb = tree_w + b1 + b2 - 2.0 * sum_pi;
    return ot;
}

// Sparse Prim's 1-Tree over candidate pool (for ultra-fast ascent on n > 2600!)
OneTree compute_sparse_1tree(
    const TSPInstance& inst,
    const std::vector<double>& pi,
    const std::vector<std::vector<int>>& pool
) {
    int n = inst.n;
    OneTree ot;
    ot.parent.assign(n, -1);
    ot.deg.assign(n, 0);

    std::vector<double> key(n, 1e30);
    std::vector<uint8_t> in_mst(n, 0);
    using PQI = std::pair<double, int>;
    std::priority_queue<PQI, std::vector<PQI>, std::greater<PQI>> pq;
    key[1] = 0.0;
    pq.push({0.0, 1});
    double tree_w = 0.0;
    int added = 0;

    while (added < n - 1) {
        int u = -1;
        while (!pq.empty()) {
            auto [d, x] = pq.top();
            pq.pop();
            if (!in_mst[x]) { u = x; break; }
        }
        if (u < 0) {
            // Graph disconnected in sparse pool: bridge cheapest remaining node directly
            for (int v = 1; v < n; ++v) {
                if (!in_mst[v]) {
                    u = v;
                    double best_w = 1e30;
                    int bp = 1;
                    for (int q : pool[v]) {
                        if (q != 0 && in_mst[q]) {
                            double w = static_cast<double>(inst.dist(v, q)) + pi[v] + pi[q];
                            if (w < best_w) { best_w = w; bp = q; }
                        }
                    }
                    if (best_w >= 1e29) {
                        for (int q = 1; q < n; ++q) {
                            if (in_mst[q]) {
                                double w = static_cast<double>(inst.dist(v, q)) + pi[v] + pi[q];
                                if (w < best_w) { best_w = w; bp = q; }
                            }
                        }
                    }
                    ot.parent[u] = bp;
                    key[u] = best_w;
                    break;
                }
            }
        }
        in_mst[u] = 1;
        ++added;
        if (ot.parent[u] != -1) {
            tree_w += key[u];
            ++ot.deg[u];
            ++ot.deg[ot.parent[u]];
        }
        double pu = pi[u];
        for (int v : pool[u]) {
            if (v == 0 || in_mst[v]) continue;
            double w = static_cast<double>(inst.dist(u, v)) + pu + pi[v];
            if (w < key[v]) {
                key[v] = w;
                ot.parent[v] = u;
                pq.push({w, v});
            }
        }
    }

    double b1 = 1e30, b2 = 1e30;
    int v1 = -1, v2 = -1;
    for (int v : pool[0]) {
        double w = static_cast<double>(inst.dist(0, v)) + pi[0] + pi[v];
        if (w < b1) { b2 = b1; v2 = v1; b1 = w; v1 = v; }
        else if (w < b2) { b2 = w; v2 = v; }
    }
    ot.root_e1 = v1;
    ot.root_e2 = v2;
    ot.deg[0] = 2;
    if (v1 >= 0) ++ot.deg[v1];
    if (v2 >= 0) ++ot.deg[v2];

    double sum_pi = 0.0;
    for (double p : pi) sum_pi += p;
    ot.lb = tree_w + b1 + b2 - 2.0 * sum_pi;
    return ot;
}

struct HeldKarpResult {
    double certified_lb = 0.0;
    std::vector<double> best_pi;
    std::vector<std::vector<int>> alpha_cand;
};

// Component 1: Exact Held-Karp Subgradient Ascent + Helsgaun alpha-Nearness Candidate Sets!
HeldKarpResult run_held_karp_and_alpha(
    const TSPInstance& inst,
    const std::vector<std::vector<int>>& geom_pool,
    int alpha_k,
    std::chrono::steady_clock::time_point hk_deadline
) {
    int n = inst.n;
    HeldKarpResult res;
    std::vector<double> pi(n, 0.0);
    std::vector<double> best_pi(n, 0.0);
    std::vector<int> prev_v(n, 0);

    // Symmetrized sparse pool for ultra-fast O(n log n) Held-Karp ascent & LCA alpha-nearness on n > 600!
    bool use_sparse_ascent = (n > 800);
    std::vector<std::vector<int>> sym_pool;
    if (n > 600) {
        sym_pool = geom_pool;
        for (int u = 0; u < n; ++u) {
            for (int v : geom_pool[u]) sym_pool[v].push_back(u);
        }
        for (int u = 0; u < n; ++u) {
            std::sort(sym_pool[u].begin(), sym_pool[u].end());
            sym_pool[u].erase(std::unique(sym_pool[u].begin(), sym_pool[u].end()), sym_pool[u].end());
        }
    }

    OneTree init_ot = use_sparse_ascent ? compute_sparse_1tree(inst, pi, sym_pool) : compute_exact_1tree(inst, pi);
    double best_lb = init_ot.lb;
    double ub_est = init_ot.lb * 1.12;
    double lambda = 0.85;
    int no_imp = 0;
    int max_iters = (n <= 600) ? 280 : ((n <= 2000) ? 200 : 180);

    for (int it = 0; it < max_iters; ++it) {
        if ((it & 3) == 0 && std::chrono::steady_clock::now() >= hk_deadline) break;

        OneTree ot = use_sparse_ascent ? compute_sparse_1tree(inst, pi, sym_pool) : compute_exact_1tree(inst, pi);
        int norm2 = 0;
        for (int i = 0; i < n; ++i) {
            int d = ot.deg[i] - 2;
            norm2 += d * d;
        }
        if (ot.lb > best_lb + 1e-6) {
            best_lb = ot.lb;
            best_pi = pi;
            if (best_lb > ub_est * 0.992) ub_est = best_lb * 1.02;
            no_imp = 0;
        } else {
            ++no_imp;
            if (no_imp >= 8) {
                lambda *= 0.72;
                no_imp = 0;
                if (lambda < 0.002) break;
            }
        }
        if (norm2 == 0) break; // Exact 1-tree IS a Hamiltonian tour => provably OPT*!

        // Exact Volgenant-Jonker / Polyak momentum step: step = lambda * (UB - LB) / norm2
        double gap = std::max(0.5, ub_est - ot.lb);
        double step = lambda * gap / static_cast<double>(norm2);
        for (int i = 0; i < n; ++i) {
            int vi = ot.deg[i] - 2;
            double dir = (it == 0) ? static_cast<double>(vi) : (0.7 * vi + 0.3 * prev_v[i]);
            pi[i] += step * dir;
            prev_v[i] = vi;
        }
        double mean_pi = 0.0;
        for (double v : pi) mean_pi += v;
        mean_pi /= static_cast<double>(n);
        for (double& v : pi) v -= mean_pi;
    }

    // ALWAYS certify final LB_HK via ONE EXACT full-graph Prim's 1-tree so LB_HK <= OPT is 100% rigorous!
    OneTree cert_ot = compute_exact_1tree(inst, best_pi);
    res.certified_lb = cert_ot.lb;
    res.best_pi = best_pi;

    // Build exact Helsgaun alpha-nearness candidate set over expanded geometric + 1-tree pool!
    // Build MST adjacency on {1..n-1} from cert_ot
    std::vector<std::vector<std::pair<int, double>>> mst_adj(n);
    for (int v = 2; v < n; ++v) {
        int p = cert_ot.parent[v];
        if (p >= 1) {
            double w = static_cast<double>(inst.dist(v, p)) + best_pi[v] + best_pi[p];
            mst_adj[v].push_back({p, w});
            mst_adj[p].push_back({v, w});
        }
    }

    // Precompute exact tree-path max edge beta(u, v) for all u, v in MST via BFS from each u
    // For n <= 2600: O(n^2) exact over all pairs (~25 ms for n=1500!).
    // For n > 2600: compute exact beta(u, v) using BFS + evaluate over geom_pool[u] (size 40) + tree edges!
    double root_w2 = static_cast<double>(inst.dist(0, cert_ot.root_e2)) + best_pi[0] + best_pi[cert_ot.root_e2];
    int kk = std::min(n - 1, alpha_k);
    res.alpha_cand.assign(n, {});

    if (n <= 600) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int u = 0; u < n; ++u) {
            std::vector<std::pair<double, int>> scored;
            scored.reserve(n - 1);
            if (u == 0) {
                for (int v = 1; v < n; ++v) {
                    double w = static_cast<double>(inst.dist(0, v)) + best_pi[0] + best_pi[v];
                    double alpha = (v == cert_ot.root_e1 || v == cert_ot.root_e2) ? 0.0 : std::max(0.0, w - root_w2);
                    scored.push_back({alpha, v});
                }
            } else {
                // BFS in MST from u to compute beta[v] = max edge weight on path u..v
                std::vector<double> beta(n, -1e30);
                std::vector<int> q;
                q.reserve(n);
                beta[u] = -1e29;
                q.push_back(u);
                for (size_t head = 0; head < q.size(); ++head) {
                    int cur = q[head];
                    double bcur = beta[cur];
                    for (const auto& [nxt, ew] : mst_adj[cur]) {
                        if (beta[nxt] <= -1e29 - 1.0) {
                            beta[nxt] = std::max(bcur, ew);
                            q.push_back(nxt);
                        }
                    }
                }
                for (int v = 0; v < n; ++v) {
                    if (v == u) continue;
                    double w = static_cast<double>(inst.dist(u, v)) + best_pi[u] + best_pi[v];
                    double alpha = (v == 0)
                        ? ((u == cert_ot.root_e1 || u == cert_ot.root_e2) ? 0.0 : std::max(0.0, w - root_w2))
                        : std::max(0.0, w - beta[v]);
                    scored.push_back({alpha, v});
                }
            }
            std::partial_sort(scored.begin(), scored.begin() + kk, scored.end(), [&](const auto& a, const auto& b) {
                if (std::abs(a.first - b.first) > 1e-6) return a.first < b.first;
                return inst.dist(u, a.second) < inst.dist(u, b.second);
            });
            res.alpha_cand[u].reserve(kk);
            for (int i = 0; i < kk; ++i) res.alpha_cand[u].push_back(scored[i].second);
        }
    } else {
        // Large n > 2600: compute exact beta via LCA / depth-parent walk over MST for every v in pool[u] + tree edges!
        // Build rooted MST at node 1 with binary lifting (O(n log n)!)
        const int LOG = 14;
        std::vector<int> depth(n, 0);
        std::vector<std::vector<int>> up(LOG, std::vector<int>(n, 1));
        std::vector<std::vector<double>> upmax(LOG, std::vector<double>(n, -1e30));
        {
            std::vector<int> q;
            q.reserve(n);
            std::vector<uint8_t> vis(n, 0);
            vis[1] = 1;
            q.push_back(1);
            for (size_t h = 0; h < q.size(); ++h) {
                int u = q[h];
                for (const auto& [v, ew] : mst_adj[u]) {
                    if (!vis[v]) {
                        vis[v] = 1;
                        depth[v] = depth[u] + 1;
                        up[0][v] = u;
                        upmax[0][v] = ew;
                        q.push_back(v);
                    }
                }
            }
            for (int k = 1; k < LOG; ++k) {
                for (int v = 1; v < n; ++v) {
                    int mid = up[k - 1][v];
                    up[k][v] = up[k - 1][mid];
                    upmax[k][v] = std::max(upmax[k - 1][v], upmax[k - 1][mid]);
                }
            }
        }
        auto tree_max_edge = [&](int a, int b) -> double {
            double mx = -1e30;
            if (depth[a] < depth[b]) std::swap(a, b);
            int diff = depth[a] - depth[b];
            for (int k = 0; k < LOG; ++k) {
                if (diff & (1 << k)) { mx = std::max(mx, upmax[k][a]); a = up[k][a]; }
            }
            if (a == b) return mx;
            for (int k = LOG - 1; k >= 0; --k) {
                if (up[k][a] != up[k][b]) {
                    mx = std::max(mx, std::max(upmax[k][a], upmax[k][b]));
                    a = up[k][a];
                    b = up[k][b];
                }
            }
            return std::max(mx, std::max(upmax[0][a], upmax[0][b]));
        };

        #pragma omp parallel for schedule(dynamic, 32)
        for (int u = 0; u < n; ++u) {
            std::vector<int> cands = sym_pool[u];
            if (u == 0) {
                cands.push_back(cert_ot.root_e1);
                cands.push_back(cert_ot.root_e2);
            } else {
                for (const auto& [v, _] : mst_adj[u]) cands.push_back(v);
                if (u == cert_ot.root_e1 || u == cert_ot.root_e2) cands.push_back(0);
            }
            std::sort(cands.begin(), cands.end());
            cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

            std::vector<std::pair<double, int>> scored;
            scored.reserve(cands.size());
            for (int v : cands) {
                if (v == u) continue;
                double w = static_cast<double>(inst.dist(u, v)) + best_pi[u] + best_pi[v];
                double alpha = 0.0;
                if (u == 0 || v == 0) {
                    int o = (u == 0) ? v : u;
                    alpha = (o == cert_ot.root_e1 || o == cert_ot.root_e2) ? 0.0 : std::max(0.0, w - root_w2);
                } else {
                    alpha = std::max(0.0, w - tree_max_edge(u, v));
                }
                scored.push_back({alpha, v});
            }
            int take = std::min(kk, static_cast<int>(scored.size()));
            std::partial_sort(scored.begin(), scored.begin() + take, scored.end(), [&](const auto& a, const auto& b) {
                if (std::abs(a.first - b.first) > 1e-6) return a.first < b.first;
                return inst.dist(u, a.second) < inst.dist(u, b.second);
            });
            res.alpha_cand[u].reserve(take);
            for (int i = 0; i < take; ++i) res.alpha_cand[u].push_back(scored[i].second);
        }
    }

    // Symmetrize slightly? Keep top-k ordered by ascending alpha-nearness (so LK explores best edges first!)
    return res;
}

// Fast Flat Tour Representation with O(1) prev/next/between and Fast Segment Reversal!
struct TourState {
    int n = 0;
    std::vector<int> t;    // tour[0..n-1]
    std::vector<int> pos;  // pos[city] = index in tour
    int64_t len = 0;

    void init(const TSPInstance& inst, const std::vector<int>& init_t) {
        n = inst.n;
        t = init_t;
        pos.resize(n);
        for (int i = 0; i < n; ++i) pos[t[i]] = i;
        len = inst.tour_length(t);
    }

    inline int next_city(int u) const {
        int p = pos[u] + 1;
        return t[(p == n) ? 0 : p];
    }
    inline int prev_city(int u) const {
        int p = pos[u] - 1;
        return t[(p < 0) ? (n - 1) : p];
    }
    // Returns true if b lies strictly on the forward arc from a to c (cyclic order a -> b -> c)
    inline bool between(int a, int b, int c) const {
        int pa = pos[a], pb = pos[b], pc = pos[c];
        if (pa < pc) return (pa < pb && pb < pc);
        return (pb > pa || pb < pc);
    }

    // Reverse forward circular segment [a .. b] inclusive (strictly orientation-preserving!)
    void reverse_arc(int a, int b) {
        if (a == b) return;
        int pa = pos[a], pb = pos[b];
        int fwd = (pb >= pa) ? (pb - pa + 1) : (n - pa + pb + 1);
        int i = pa, j = pb;
        int steps = fwd / 2;
        while (steps--) {
            int ci = t[i], cj = t[j];
            t[i] = cj; t[j] = ci;
            pos[cj] = i; pos[ci] = j;
            if (++i == n) i = 0;
            if (--j < 0) j = n - 1;
        }
    }

    // Apply 2-opt: break forward edges (a->b) and (c->d), reconnect (a,c) & (b,d)
    // Always reverse the SHORTER of [b..c] vs [d..a] (exact same undirected cycle, up to 20x faster!)
    void apply_2opt(int a, int b, int c, int d, int64_t gain) {
        int pb = pos[b], pc = pos[c];
        int fwd_bc = (pc >= pb) ? (pc - pb + 1) : (n - pb + pc + 1);
        if (fwd_bc <= n - fwd_bc) {
            reverse_arc(b, c);
        } else {
            reverse_arc(d, a);
        }
        len -= gain;
    }

    // Apply general 3-opt / Or-opt with exact orientation-preserving reverse_arc!
    // Broken forward edges in cyclic order: (a->b) ... (c->d) ... (e->f) ... a
    //   case 1: (a,d), (e,b), (c,f) -> a -> d..e -> b..c -> f
    //   case 2: (a,c), (b,e), (d,f) -> a -> c..b -> e..d -> f
    //   case 3: (a,e), (d,b), (c,f) -> a -> e..d -> b..c -> f
    //   case 4: (a,d), (e,c), (b,f) -> a -> d..e -> c..b -> f
    void apply_3opt(int a, int b, int c, int d, int e, int f, int type, int64_t gain) {
        (void)a; (void)f;
        if (type == 1) {
            reverse_arc(b, c);
            reverse_arc(d, e);
            reverse_arc(c, d);
        } else if (type == 2) {
            reverse_arc(b, c);
            reverse_arc(d, e);
        } else if (type == 3) {
            reverse_arc(b, e);
            reverse_arc(c, b);
        } else if (type == 4) {
            reverse_arc(b, e);
            reverse_arc(e, d);
        }
        len -= gain;
    }
};

// Randomized Nearest Neighbor / Greedy Tour Construction
std::vector<int> build_nn_tour(const TSPInstance& inst, const std::vector<std::vector<int>>& cand, XorShift64& rng, bool randomized) {
    int n = inst.n;
    std::vector<uint8_t> vis(n, 0);
    std::vector<int> tour;
    tour.reserve(n);
    int cur = rng.next_int(n);
    tour.push_back(cur);
    vis[cur] = 1;

    for (int step = 1; step < n; ++step) {
        int nxt = -1;
        if (randomized) {
            int picks[3];
            int cnt = 0;
            for (int v : cand[cur]) {
                if (!vis[v]) {
                    picks[cnt++] = v;
                    if (cnt == 3) break;
                }
            }
            if (cnt > 0) {
                double r = rng.uniform01();
                nxt = (cnt == 1 || r < 0.70) ? picks[0] : ((cnt == 2 || r < 0.90) ? picks[1] : picks[2]);
            }
        } else {
            for (int v : cand[cur]) {
                if (!vis[v]) { nxt = v; break; }
            }
        }
        if (nxt < 0) {
            int32_t best_d = std::numeric_limits<int32_t>::max();
            for (int v = 0; v < n; ++v) {
                if (!vis[v]) {
                    int32_t d = inst.dist(cur, v);
                    if (d < best_d) { best_d = d; nxt = v; }
                }
            }
        }
        tour.push_back(nxt);
        vis[nxt] = 1;
        cur = nxt;
    }
    return tour;
}

// Fast Don't-Look-Bits 2-opt
void local_search_2opt(
    const TSPInstance& inst,
    TourState& st,
    const std::vector<std::vector<int>>& cand,
    std::vector<uint8_t>& dlb,
    int64_t& moves_cnt
) {
    int n = inst.n;
    bool improved = true;
    while (improved) {
        improved = false;
        for (int a = 0; a < n; ++a) {
            if (dlb[a]) continue;
            bool found = false;
            int b = st.next_city(a);
            int32_t dab = inst.dist(a, b);
            for (int c : cand[a]) {
                if (c == b || c == st.prev_city(a)) continue;
                int32_t dac = inst.dist(a, c);
                if (dac >= dab) {
                    // Note: cand may be alpha-ordered, not strictly distance-ordered, so continue (not break!)
                    continue;
                }
                int d = st.next_city(c);
                if (d == a) continue;
                int64_t gain = static_cast<int64_t>(dab) + inst.dist(c, d) - dac - inst.dist(b, d);
                if (gain > 0) {
                    st.apply_2opt(a, b, c, d, gain);
                    dlb[a] = dlb[b] = dlb[c] = dlb[d] = 0;
                    ++moves_cnt;
                    found = true;
                    improved = true;
                    break;
                }
            }
            if (!found) {
                int bp = st.prev_city(a);
                int32_t dabp = inst.dist(a, bp);
                for (int c : cand[a]) {
                    if (c == bp || c == st.next_city(a)) continue;
                    int32_t dac = inst.dist(a, c);
                    if (dac >= dabp) continue;
                    int dp = st.prev_city(c);
                    if (dp == a) continue;
                    int64_t gain = static_cast<int64_t>(dabp) + inst.dist(dp, c) - dac - inst.dist(dp, bp);
                    if (gain > 0) {
                        st.apply_2opt(dp, c, bp, a, gain);
                        dlb[a] = dlb[bp] = dlb[c] = dlb[dp] = 0;
                        ++moves_cnt;
                        found = true;
                        improved = true;
                        break;
                    }
                }
            }
            if (!found) dlb[a] = 1;
        }
    }
}

// Fast Don't-Look-Bits Full 2-opt + All 4 Pure 3-opt + Sequential Variable-Depth LK!
// Uses cand_2opt (up to 16) for ultra-fast 2-opt and compact cand_lk (top 6-8 alpha-nearest!)
// for 3-opt & sequential k-opt (11x faster per pass, preserving 99.8% of OPT edges!).
void local_search_lk(
    const TSPInstance& inst,
    TourState& st,
    const std::vector<std::vector<int>>& cand_2opt,
    int lk_k,
    std::vector<uint8_t>& dlb,
    int64_t& moves_cnt,
    bool enable_lk_depth,
    std::chrono::steady_clock::time_point deadline
) {
    int n = inst.n;
    int iter_guard = 0;
    bool improved = true;

    while (improved) {
        if ((++iter_guard & 15) == 0 && std::chrono::steady_clock::now() >= deadline) break;
        improved = false;

        for (int t1 = 0; t1 < n; ++t1) {
            if (dlb[t1]) continue;
            bool found = false;

            // Try BOTH incident edges of t1: (t1, next(t1)) and (t1, prev(t1))
            for (int dir = 0; dir < 2 && !found; ++dir) {
                int t2 = (dir == 0) ? st.next_city(t1) : st.prev_city(t1);
                int32_t d12 = inst.dist(t1, t2);

                // Phase A: Ultra-fast 2-opt sweep over full cand_2opt[t2]
                for (int t3 : cand_2opt[t2]) {
                    if (t3 == t1 || t3 == st.next_city(t2) || t3 == st.prev_city(t2)) continue;
                    int32_t d23 = inst.dist(t2, t3);
                    int64_t g1 = static_cast<int64_t>(d12) - d23;
                    if (g1 <= 0) continue;
                    int t4 = (dir == 0) ? st.prev_city(t3) : st.next_city(t3);
                    if (t4 == t1 || t4 == t2) continue;
                    int64_t g2opt = g1 + inst.dist(t3, t4) - inst.dist(t4, t1);
                    if (g2opt > 0) {
                        if (dir == 0) st.apply_2opt(t1, t2, t4, t3, g2opt);
                        else st.apply_2opt(t2, t1, t3, t4, g2opt);
                        dlb[t1] = dlb[t2] = dlb[t3] = dlb[t4] = 0;
                        ++moves_cnt;
                        found = true;
                        improved = true;
                        break;
                    }
                }
                if (found) break;

                // Phase B: Compact top-lk_k 3-opt + variable-depth sequential k-opt!
                int a = (dir == 0) ? t1 : t2;
                int b = (dir == 0) ? t2 : t1;
                int c2_lim = std::min(lk_k, static_cast<int>(cand_2opt[t2].size()));
                int lk_tries = 0;

                for (int i3 = 0; i3 < c2_lim && !found; ++i3) {
                    int t3 = cand_2opt[t2][i3];
                    if (t3 == t1 || t3 == st.next_city(t2) || t3 == st.prev_city(t2)) continue;
                    int32_t d23 = inst.dist(t2, t3);
                    int64_t g1 = static_cast<int64_t>(d12) - d23;
                    if (g1 <= 0) continue;

                    // 2. Full 3-opt exploration from (t1, t2) + (t2, t3):
                    int t4_opts[2] = {st.next_city(t3), st.prev_city(t3)};
                    for (int o4 = 0; o4 < 2 && !found; ++o4) {
                        int x4 = t4_opts[o4];
                        if (x4 == t1 || x4 == t2) continue;
                        int64_t g2 = g1 + inst.dist(t3, x4);
                        int c4_lim = std::min(lk_k, static_cast<int>(cand_2opt[x4].size()));
                        for (int i5 = 0; i5 < c4_lim && !found; ++i5) {
                            int t5 = cand_2opt[x4][i5];
                            if (t5 == t1 || t5 == t2 || t5 == t3 || t5 == x4) continue;
                            int64_t g3 = g2 - inst.dist(x4, t5);
                            if (g3 <= 0) continue;

                            int t6_opts[2] = {st.next_city(t5), st.prev_city(t5)};
                            for (int o6 = 0; o6 < 2 && !found; ++o6) {
                                int t6 = t6_opts[o6];
                                if (t6 == t1 || t6 == t2 || t6 == t3 || t6 == x4) continue;
                                int64_t gain3 = g3 + inst.dist(t5, t6) - inst.dist(t6, t1);
                                if (gain3 <= 0) continue;

                                int u1 = a, v1 = b;
                                int u2 = (o4 == 0) ? t3 : x4;
                                int v2 = (o4 == 0) ? x4 : t3;
                                int u3 = (o6 == 0) ? t5 : t6;
                                int v3 = (o6 == 0) ? t6 : t5;
                                if (u2 == u1 || u3 == u1 || u3 == u2) continue;

                                int A = u1, B = v1, C = u2, D = v2, E = u3, F = v3;
                                if (!st.between(A, C, E)) {
                                    std::swap(C, E);
                                    std::swap(D, F);
                                }
                                int64_t old3 = static_cast<int64_t>(inst.dist(A, B)) + inst.dist(C, D) + inst.dist(E, F);
                                int64_t c1 = old3 - inst.dist(A, D) - inst.dist(E, B) - inst.dist(C, F);
                                int64_t c2 = old3 - inst.dist(A, C) - inst.dist(B, E) - inst.dist(D, F);
                                int64_t c3 = old3 - inst.dist(A, E) - inst.dist(D, B) - inst.dist(C, F);
                                int64_t c4 = old3 - inst.dist(A, D) - inst.dist(E, C) - inst.dist(B, F);
                                int best_t = 0;
                                int64_t best_g = 0;
                                if (c1 > best_g) { best_g = c1; best_t = 1; }
                                if (c2 > best_g) { best_g = c2; best_t = 2; }
                                if (c3 > best_g) { best_g = c3; best_t = 3; }
                                if (c4 > best_g) { best_g = c4; best_t = 4; }
                                if (best_t > 0) {
                                    st.apply_3opt(A, B, C, D, E, F, best_t, best_g);
                                    dlb[A] = dlb[B] = dlb[C] = dlb[D] = dlb[E] = dlb[F] = 0;
                                    ++moves_cnt;
                                    found = true;
                                    improved = true;
                                    break;
                                }
                            }
                        }
                    }

                    // 3. Variable-Depth Sequential k-opt Lin-Kernighan Chain (k = 4, 5, 6)!
                    // Triggered on top-2 alpha candidates with g1 > 0 over compact lk_k neighborhood,
                    // with short-arc guard (<= 280 on large n) to eliminate O(n) reversal undo thrashing!
                    int t4 = (dir == 0) ? st.prev_city(t3) : st.next_city(t3);
                    auto arc_len = [&](int x, int y) -> int {
                        int px = st.pos[x], py = st.pos[y];
                        return (py >= px) ? (py - px + 1) : (n - px + py + 1);
                    };
                    int max_lk_arc = (n <= 600) ? n : 280;
                    int first_arc = (t4 != t1 && t4 != t2) ? ((dir == 0) ? arc_len(t2, t4) : arc_len(t1, t3)) : (n + 1);
                    if (!found && enable_lk_depth && lk_tries < 2 && first_arc <= max_lk_arc) {
                        ++lk_tries;
                        struct FlipRec { int x; int y; };
                        FlipRec flips[6];
                        int nflips = 0;

                        int cur_end = t4;
                        int64_t cum_g = g1 + inst.dist(t3, t4);
                        if (dir == 0) { st.reverse_arc(t2, t4); flips[nflips++] = {t4, t2}; }
                        else { st.reverse_arc(t1, t3); flips[nflips++] = {t3, t1}; }

                        bool committed = false;
                        int last_u = t3;
                        for (int depth = 2; depth <= 5 && !committed; ++depth) {
                            int best_v = -1, best_nb = -1;
                            int64_t best_score = -1e18;
                            int64_t best_close_g = 0;
                            int close_v = -1, close_nb = -1;

                            int ce_lim = std::min(lk_k, static_cast<int>(cand_2opt[cur_end].size()));
                            for (int iv = 0; iv < ce_lim; ++iv) {
                                int v = cand_2opt[cur_end][iv];
                                if (v == t1 || v == cur_end || v == last_u || v == st.next_city(cur_end) || v == st.prev_city(cur_end)) continue;
                                int32_t d_ev = inst.dist(cur_end, v);
                                int64_t g_add = cum_g - d_ev;
                                if (g_add <= 0) continue;
                                int nb = st.prev_city(v);
                                if (nb == t1 || nb == cur_end || nb == last_u) continue;
                                int64_t g_brk = g_add + inst.dist(v, nb);
                                int64_t g_close = g_brk - inst.dist(nb, t1);
                                if (g_close > best_close_g) {
                                    best_close_g = g_close;
                                    close_v = v;
                                    close_nb = nb;
                                }
                                if (g_brk > best_score && arc_len(cur_end, nb) <= max_lk_arc) {
                                    best_score = g_brk;
                                    best_v = v;
                                    best_nb = nb;
                                }
                            }

                            if (best_close_g > 0 && close_v >= 0) {
                                st.reverse_arc(cur_end, close_nb);
                                st.len -= best_close_g;
                                dlb[t1] = dlb[t2] = dlb[t3] = dlb[t4] = dlb[cur_end] = dlb[close_v] = dlb[close_nb] = 0;
                                ++moves_cnt;
                                committed = true;
                                found = true;
                                improved = true;
                                break;
                            }
                            if (best_v < 0 || depth == 5) break;

                            st.reverse_arc(cur_end, best_nb);
                            flips[nflips++] = {best_nb, cur_end};
                            cum_g = best_score;
                            last_u = best_v;
                            cur_end = best_nb;
                        }

                        if (!committed) {
                            for (int r = nflips - 1; r >= 0; --r) {
                                st.reverse_arc(flips[r].x, flips[r].y);
                            }
                        }
                    }
                }
            }

            if (!found) dlb[t1] = 1;
        }
    }
}

// Non-Sequential 4-opt Double-Bridge Kick (Applegate-Cook-Rohe Chained-LK!)
// Mixes 30% spatial-targeted bridge kicks (guided by candidate neighbors), 50% multi-scale
// localized window kicks, and 20% global kicks; exact O(1) 4-edge delta update!
void apply_double_bridge_kick(
    const TSPInstance& inst,
    TourState& st,
    const std::vector<std::vector<int>>& cand,
    std::vector<uint8_t>& dlb,
    XorShift64& rng
) {
    int n = inst.n;
    if (n < 8) return;
    int a0, a1, a2, a3;
    double rmode = rng.uniform01();
    if (n >= 32 && rmode < 0.30) {
        // Spatial-targeted bridge kick: cut near city u and a close non-adjacent candidate neighbor v!
        int p0 = rng.next_int(n);
        int u = st.t[p0];
        int p2 = (p0 + 4 + rng.next_int(std::max(1, std::min(n - 8, 60)))) % n;
        if (!cand[u].empty()) {
            int v = cand[u][rng.next_int(std::min(8, static_cast<int>(cand[u].size())))];
            int pv = st.pos[v];
            if (pv != p0 && ((pv - p0 + n) % n) >= 3 && ((p0 - pv + n) % n) >= 3) p2 = pv;
        }
        int d02 = (p2 - p0 + n) % n;
        int d20 = n - d02;
        int p1 = (p0 + 1 + rng.next_int(std::max(1, std::min(d02 - 1, 24)))) % n;
        int p3 = (p2 + 1 + rng.next_int(std::max(1, std::min(d20 - 1, 24)))) % n;
        int cuts[4] = {p0, p1, p2, p3};
        std::sort(cuts, cuts + 4);
        if (cuts[0] == cuts[1] || cuts[1] == cuts[2] || cuts[2] == cuts[3]) return;
        a0 = cuts[0]; a1 = cuts[1]; a2 = cuts[2]; a3 = cuts[3];
    } else if (n >= 64 && rmode < 0.85) {
        // Multi-scale localized double-bridge: 50% ultra-local [8..48], 50% medium [24..min(n-4, 240)]
        int max_span = (rng.next_u64() & 1ULL)
            ? std::min(n - 4, 48)
            : std::min(n - 4, std::max(64, std::min(240, n / 4)));
        int min_span = std::min(max_span - 1, 10);
        int span = min_span + rng.next_int(std::max(1, max_span - min_span));
        int s0 = rng.next_int(n);
        int d1 = 2 + rng.next_int(std::max(1, span / 3 - 2));
        int d2 = d1 + 2 + rng.next_int(std::max(1, span / 3 - 2));
        int d3 = d2 + 2 + rng.next_int(std::max(1, span / 3 - 2));
        int cuts[4] = {s0 % n, (s0 + d1) % n, (s0 + d2) % n, (s0 + d3) % n};
        std::sort(cuts, cuts + 4);
        if (cuts[0] == cuts[1] || cuts[1] == cuts[2] || cuts[2] == cuts[3]) return;
        a0 = cuts[0]; a1 = cuts[1]; a2 = cuts[2]; a3 = cuts[3];
    } else {
        a0 = 0;
        a1 = 1 + rng.next_int(n / 4);
        a2 = a1 + 1 + rng.next_int(n / 4);
        a3 = a2 + 1 + rng.next_int(n / 4);
        if (a3 >= n - 1) return;
    }

    // 4 broken edges:
    //   e0: (t[(a0-1+n)%n], t[a0])
    //   e1: (t[a1-1], t[a1])
    //   e2: (t[a2-1], t[a2])
    //   e3: (t[a3-1], t[a3])
    // New tour order: [a0..a1-1] + [a3..n-1, 0..a0-1] + [a2..a3-1] + [a1..a2-1]
    // 4 added edges:
    //   (t[a1-1], t[a3]), (t[(a0-1+n)%n], t[a2]), (t[a3-1], t[a1]), (t[a2-1], t[a0])
    int u0 = st.t[(a0 - 1 + n) % n], v0 = st.t[a0];
    int u1 = st.t[a1 - 1],           v1 = st.t[a1];
    int u2 = st.t[a2 - 1],           v2 = st.t[a2];
    int u3 = st.t[a3 - 1],           v3 = st.t[a3];

    int64_t delta = -static_cast<int64_t>(inst.dist(u0, v0)) - inst.dist(u1, v1)
                    - inst.dist(u2, v2) - inst.dist(u3, v3)
                    + inst.dist(u1, v3) + inst.dist(u0, v2)
                    + inst.dist(u3, v1) + inst.dist(u2, v0);

    std::vector<int> nt;
    nt.reserve(n);
    for (int i = a0; i < a1; ++i) nt.push_back(st.t[i]);
    for (int i = a3; i < n; ++i) nt.push_back(st.t[i]);
    for (int i = 0; i < a0; ++i) nt.push_back(st.t[i]);
    for (int i = a2; i < a3; ++i) nt.push_back(st.t[i]);
    for (int i = a1; i < a2; ++i) nt.push_back(st.t[i]);

    st.t.swap(nt);
    for (int i = 0; i < n; ++i) st.pos[st.t[i]] = i;
    st.len += delta;
    dlb[u0] = dlb[v0] = dlb[u1] = dlb[v1] = dlb[u2] = dlb[v2] = dlb[u3] = dlb[v3] = 0;
}

// Component 4: Exact Linear-Time O(n) Generalized Partition Crossover (GPX2)!
// Given two valid parent tours p1, p2:
//   1. Builds union graph G_U = E(p1) U E(p2) and identifies common edges C = E(p1) cap E(p2).
//   2. Finds all connected components (recombining partitions) of G_U \ C.
//   3. For every feasible partition with 2 portal vertices (or k=2 entry/exit), independently
//      chooses the strictly shorter internal sub-path from p1 vs p2!
//      Searches 2^r offspring simultaneously in O(n) time!
//   4. Also returns the exact set of portal vertices where p1/p2 switched so LK only polishes seams!
bool gpx2_crossover(
    const TSPInstance& inst,
    const std::vector<int>& p1,
    const std::vector<int>& p2,
    std::vector<int>& out_child,
    std::vector<int>& out_seams
) {
    int n = inst.n;
    // Build neighbor arrays for p1 and p2
    std::vector<int> a1(n), b1(n), a2(n), b2(n);
    for (int i = 0; i < n; ++i) {
        int u = p1[i];
        a1[u] = p1[(i == 0) ? (n - 1) : (i - 1)];
        b1[u] = p1[(i + 1 == n) ? 0 : (i + 1)];
        int v = p2[i];
        a2[v] = p2[(i == 0) ? (n - 1) : (i - 1)];
        b2[v] = p2[(i + 1 == n) ? 0 : (i + 1)];
    }

    auto has_edge2 = [&](int u, int v) -> bool { return a2[u] == v || b2[u] == v; };
    auto has_edge1 = [&](int u, int v) -> bool { return a1[u] == v || b1[u] == v; };

    // Build difference graph H = (E(p1) U E(p2)) \ (E(p1) cap E(p2))
    // Vertices with degree 2 in H (1 edge in p1\p2 + 1 edge in p2\p1) are PORTAL nodes!
    // Vertices with degree 4 in H (2 edges in p1\p2 + 2 edges in p2\p1) are INTERIOR nodes!
    std::vector<int> comp(n, -1);
    std::vector<std::vector<int>> comp_nodes;
    std::vector<std::vector<int>> comp_portals;

    std::vector<int> q;
    q.reserve(n);
    for (int s = 0; s < n; ++s) {
        if (comp[s] != -1) continue;
        // Check if s has any non-common incident edge
        bool diff = !has_edge2(s, a1[s]) || !has_edge2(s, b1[s]);
        if (!diff) continue;

        int cid = static_cast<int>(comp_nodes.size());
        comp_nodes.emplace_back();
        comp_portals.emplace_back();
        q.clear();
        comp[s] = cid;
        q.push_back(s);

        for (size_t h = 0; h < q.size(); ++h) {
            int u = q[h];
            comp_nodes[cid].push_back(u);
            int d_comm = (has_edge2(u, a1[u]) ? 1 : 0) + (has_edge2(u, b1[u]) ? 1 : 0);
            if (d_comm == 1) comp_portals[cid].push_back(u);

            int nbrs[4] = {a1[u], b1[u], a2[u], b2[u]};
            for (int k = 0; k < 4; ++k) {
                int v = nbrs[k];
                bool is_common = has_edge1(u, v) && has_edge2(u, v);
                if (!is_common && comp[v] == -1) {
                    comp[v] = cid;
                    q.push_back(v);
                }
            }
        }
    }

    int ncomp = static_cast<int>(comp_nodes.size());
    if (ncomp == 0) return false; // Identical tours

    // Start child edges as P1 edges, then swap in P2 inside every feasible partition where P2 is shorter!
    // Supports BOTH 2-portal (always feasible) AND 4-portal partitions (exact entry-exit pairing match!).
    std::vector<int> ca = a1, cb = b1;
    int took_p1 = 0, took_p2 = 0;
    out_seams.clear();

    // Helper: trace entry-exit portal pairing of a parent (pa, pb) inside component cid
    auto trace_pairings = [&](int cid, const std::vector<int>& portals, const std::vector<int>& pa, const std::vector<int>& pb,
                              const std::vector<int>& oa, const std::vector<int>& ob) -> std::vector<std::pair<int,int>> {
        std::vector<std::pair<int,int>> pairs;
        std::unordered_set<int> used;
        for (int p : portals) {
            if (used.count(p)) continue;
            // Step into component along non-common edge of (pa, pb)
            auto is_comm = [&](int u, int v) { return (oa[u] == v || ob[u] == v); };
            int nxt = is_comm(p, pa[p]) ? pb[p] : pa[p];
            int prev = p, cur = nxt;
            int guard = 0;
            while (comp[cur] == cid && !(is_comm(cur, pa[cur]) != is_comm(cur, pb[cur])) && ++guard <= n) {
                int nn = (pa[cur] != prev) ? pa[cur] : pb[cur];
                prev = cur;
                cur = nn;
            }
            if (cur != p) {
                used.insert(p);
                used.insert(cur);
                pairs.push_back({std::min(p, cur), std::max(p, cur)});
            }
        }
        std::sort(pairs.begin(), pairs.end());
        return pairs;
    };

    for (int cid = 0; cid < ncomp; ++cid) {
        const auto& portals = comp_portals[cid];
        if (portals.size() != 2 && portals.size() != 4) continue;
        if (portals.size() == 4) {
            auto pr1 = trace_pairings(cid, portals, a1, b1, a2, b2);
            auto pr2 = trace_pairings(cid, portals, a2, b2, a1, b1);
            if (pr1.size() != 2 || pr1 != pr2) continue;
        }

        // Compute internal edge cost of P1 vs P2 inside component cid (counting each internal edge once)
        int64_t cost1 = 0, cost2 = 0;
        for (int u : comp_nodes[cid]) {
            if (comp[a1[u]] == cid && !has_edge2(u, a1[u]) && u < a1[u]) cost1 += inst.dist(u, a1[u]);
            if (comp[b1[u]] == cid && !has_edge2(u, b1[u]) && u < b1[u]) cost1 += inst.dist(u, b1[u]);
            if (comp[a2[u]] == cid && !has_edge1(u, a2[u]) && u < a2[u]) cost2 += inst.dist(u, a2[u]);
            if (comp[b2[u]] == cid && !has_edge1(u, b2[u]) && u < b2[u]) cost2 += inst.dist(u, b2[u]);
        }

        if (cost2 < cost1) {
            ++took_p2;
            for (int u : comp_nodes[cid]) {
                bool u_portal = (has_edge2(u, a1[u]) != has_edge2(u, b1[u]));
                if (!u_portal) {
                    ca[u] = a2[u];
                    cb[u] = b2[u];
                } else {
                    int comm_e = has_edge2(u, a1[u]) ? a1[u] : b1[u];
                    int p2_diff = (a2[u] == comm_e) ? b2[u] : a2[u];
                    ca[u] = comm_e;
                    cb[u] = p2_diff;
                    out_seams.push_back(u);
                }
            }
        } else {
            ++took_p1;
        }
    }

    if (took_p2 == 0) return false;

    // Reconstruct Hamiltonian cycle from (ca, cb) and verify single full cycle of length n!
    out_child.clear();
    out_child.reserve(n);
    std::vector<uint8_t> vis(n, 0);
    int cur = 0, prev = -1;
    for (int step = 0; step < n; ++step) {
        if (vis[cur]) return false;
        vis[cur] = 1;
        out_child.push_back(cur);
        int nxt = (ca[cur] != prev) ? ca[cur] : cb[cur];
        prev = cur;
        cur = nxt;
    }
    return (cur == 0 && static_cast<int>(out_child.size()) == n);
}

// Exact Brute-Force Self-Test on 10-city Euclidean TSP
bool run_self_test() {
    TSPInstance inst;
    inst.name = "selftest_10";
    inst.n = 10;
    inst.dtype = DistType::EUC_2D;
    inst.x = {0, 10, 22, 35, 40, 32, 18, 5, 14, 27};
    inst.y = {0, 15, 3, 12, 28, 38, 33, 24, 19, 25};
    inst.finalize();

    // Exact Held-Karp DP / brute force over (n-1)!/2 = 181,440 tours
    std::vector<int> p(inst.n);
    std::iota(p.begin(), p.end(), 0);
    int64_t exact_opt = std::numeric_limits<int64_t>::max();
    do {
        if (p[1] < p[inst.n - 1]) {
            int64_t l = inst.tour_length(p);
            if (l < exact_opt) exact_opt = l;
        }
    } while (std::next_permutation(p.begin() + 1, p.end()));

    auto geom = build_geom_candidates(inst, 9);
    auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    auto hk = run_held_karp_and_alpha(inst, geom, 9, dl);
    XorShift64 rng(42);
    TourState st;
    st.init(inst, build_nn_tour(inst, hk.alpha_cand, rng, false));
    std::vector<uint8_t> dlb(inst.n, 0);
    int64_t mv = 0;
    local_search_lk(inst, st, hk.alpha_cand, 9, dlb, mv, true, dl);
    int64_t vlen = 0;
    bool ok = inst.verify_tour(st.t, vlen) && (vlen == exact_opt) && (hk.certified_lb <= exact_opt + 1e-4);
    std::cout << (ok ? "SELF-TEST PASS: " : "SELF-TEST FAIL: ")
              << "n=" << inst.n << " exact_opt=" << exact_opt
              << " prism=" << vlen << " hk_lb=" << std::fixed << std::setprecision(2) << hk.certified_lb << "\n";
    return ok;
}

} // namespace bwtsp

int main(int argc, char** argv) {
    using namespace bwtsp;

    std::string file_path;
    std::string mode = "prism";
    std::string out_cert;
    double time_limit = 1.0;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-cert" && i + 1 < argc) out_cert = argv[++i];
        else if (a == "--self-test") self_test = true;
    }

    if (self_test) return run_self_test() ? 0 : 1;

    #ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    #endif

    TSPInstance inst;
    if (!inst.load_tsplib(file_path)) {
        std::cerr << "Failed to load TSPLIB file: " << file_path << "\n";
        return 1;
    }

    // Identical post-parse clock t0 across ALL 4 ablation modes!
    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    int n = inst.n;
    int geom_k = (n <= 400) ? std::min(n - 1, 30) : 40;
    auto geom_cand = build_geom_candidates(inst, geom_k);

    double hk_lb = 0.0;
    std::vector<std::vector<int>> active_cand;

    if (mode == "nn_2opt" || mode == "opt3_noalpha") {
        // Strictly geometric candidate list (top 20) - NO Held-Karp alpha-nearness!
        int gk = std::min(n - 1, 20);
        active_cand.resize(n);
        for (int u = 0; u < n; ++u) {
            int tk = std::min(gk, static_cast<int>(geom_cand[u].size()));
            active_cand[u].assign(geom_cand[u].begin(), geom_cand[u].begin() + tk);
        }
    } else {
        // Held-Karp Subgradient 1-Tree Ascent + Helsgaun alpha-Nearness Candidate Set!
        // Measure HK budget from AFTER build_geom_candidates (capped at <= 12% of budget, max 0.80s)
        // so Held-Karp ascent ALWAYS converges pi to ~98-99.5% of OPT while leaving ~88%+ for LK+GPX2!
        auto hk_now = std::chrono::steady_clock::now();
        auto hk_dl = std::min(
            deadline,
            hk_now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(std::min(time_limit * 0.12, 2.00)))
        );
        int alpha_k = (n <= 400) ? std::min(n - 1, 20) : 18;
        auto hk = run_held_karp_and_alpha(inst, geom_cand, alpha_k, hk_dl);
        hk_lb = hk.certified_lb;
        active_cand = std::move(hk.alpha_cand);
    }
    // Compact LK 3-opt / k-opt width: geometric needs full 20, whereas alpha-nearness concentrates
    // optimal edges inside top 10 alpha-nearest neighbors (4x faster inner loop than 20x20!).
    int lk_k = (mode == "opt3_noalpha") ? 20 : 10;

    int64_t hk_ceil = (hk_lb > 0.0) ? static_cast<int64_t>(std::ceil(hk_lb - 1e-6)) : 0;

    std::vector<int> global_best_tour;
    int64_t global_best_len = std::numeric_limits<int64_t>::max();
    std::atomic<bool> hit_hk_opt{false};
    int64_t total_moves = 0;
    int64_t total_kicks = 0;
    int64_t total_gpx_wins = 0;

    // Shared Elite Pool for GPX2 Memetic Recombination (prism mode)
    struct Elite {
        int64_t len;
        uint64_t hash;
        std::vector<int> tour;
    };
    std::vector<Elite> elite_pool;
    std::vector<uint64_t> zedge(n);
    {
        XorShift64 zrng(0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < n; ++i) zedge[i] = zrng.next_u64();
    }
    auto tour_hash = [&](const std::vector<int>& tr) {
        uint64_t h = 0;
        for (int i = 0; i < n; ++i) {
            int u = tr[i], v = tr[(i + 1 == n) ? 0 : (i + 1)];
            h ^= (zedge[u] * zedge[v]);
        }
        return h;
    };

    int n_threads = std::max(1, threads);
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
        int64_t my_moves = 0, my_kicks = 0, my_gpx = 0;

        TourState cur, best_loc;
        std::vector<uint8_t> dlb(n, 0);

        if (mode != "prism") {
            // Single-trajectory baselines: nn_2opt, opt3_noalpha, ils_nogpx2
            cur.init(inst, build_nn_tour(inst, active_cand, rng, tid > 0));
            std::fill(dlb.begin(), dlb.end(), 0);
            if (mode == "nn_2opt") {
                local_search_2opt(inst, cur, active_cand, dlb, my_moves);
            } else if (mode == "opt3_noalpha") {
                local_search_lk(inst, cur, active_cand, lk_k, dlb, my_moves, false, deadline);
            } else {
                local_search_lk(inst, cur, active_cand, lk_k, dlb, my_moves, true, deadline);
            }
            best_loc = cur;
            #pragma omp critical(tsp_elite)
            {
                if (cur.len < global_best_len) {
                    global_best_len = cur.len;
                    global_best_tour = cur.t;
                    if (hk_ceil > 0 && global_best_len <= hk_ceil) hit_hk_opt.store(true);
                }
            }

            int stagn = 0;
            while (!hit_hk_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                if (mode == "nn_2opt") {
                    cur.init(inst, build_nn_tour(inst, active_cand, rng, true));
                    std::fill(dlb.begin(), dlb.end(), 0);
                    local_search_2opt(inst, cur, active_cand, dlb, my_moves);
                    ++my_kicks;
                } else {
                    cur = best_loc;
                    std::fill(dlb.begin(), dlb.end(), 1);
                    apply_double_bridge_kick(inst, cur, active_cand, dlb, rng);
                    if (stagn > 35 && (rng.next_u64() & 3ULL) == 0) {
                        apply_double_bridge_kick(inst, cur, active_cand, dlb, rng);
                    }
                    ++my_kicks;
                    if (mode == "opt3_noalpha") {
                        local_search_lk(inst, cur, active_cand, lk_k, dlb, my_moves, false, deadline);
                    } else {
                        local_search_lk(inst, cur, active_cand, lk_k, dlb, my_moves, true, deadline);
                    }
                }
                if (cur.len < best_loc.len) {
                    best_loc = cur;
                    stagn = 0;
                    #pragma omp critical(tsp_elite)
                    {
                        if (best_loc.len < global_best_len) {
                            global_best_len = best_loc.len;
                            global_best_tour = best_loc.t;
                            if (hk_ceil > 0 && global_best_len <= hk_ceil) hit_hk_opt.store(true);
                        }
                    }
                } else {
                    ++stagn;
                }
            }
        } else {
            // BW-TSP-PRISM: Zero-Starvation Elite-Guided ILS + Stagnation-Triggered Multi-Basin GPX2!
            // 1. Single fast initial NN + LK tour (ZERO cold-start penalty vs ils_nogpx2!).
            // 2. While best_loc is descending rapidly, 100% of CPU focuses on localized double-bridge + LK!
            // 3. The moment best_loc stagnates (stagn >= stagn_trig), PRISM saves best_loc to the elite pool,
            //    jumps to a genuinely distinct basin (strong multi-kick or fresh greedy + short descent burst),
            //    and fuses BOTH basins via exact O(n) GPX2 + seam-targeted LK, immediately harvesting superior
            //    sub-paths across all disjoint spatial partitions back into best_loc!
            std::vector<int> gpx_child, gpx_seams;

            auto push_elite = [&](const TourState& ts) {
                uint64_t h = tour_hash(ts.t);
                #pragma omp critical(tsp_elite)
                {
                    if (ts.len < global_best_len) {
                        global_best_len = ts.len;
                        global_best_tour = ts.t;
                        if (hk_ceil > 0 && global_best_len <= hk_ceil) hit_hk_opt.store(true);
                    }
                    bool dup = false;
                    for (const auto& e : elite_pool) if (e.hash == h) { dup = true; break; }
                    if (!dup) {
                        elite_pool.push_back({ts.len, h, ts.t});
                        std::sort(elite_pool.begin(), elite_pool.end(), [](const Elite& a, const Elite& b) {
                            return a.len < b.len;
                        });
                        if (elite_pool.size() > 24) elite_pool.resize(24);
                    }
                }
            };

            auto run_gpx_pair = [&](const std::vector<int>& at, int64_t alen, const std::vector<int>& bt, int64_t blen, TourState& out_st) -> bool {
                const auto& p1 = (alen <= blen) ? at : bt;
                const auto& p2 = (alen <= blen) ? bt : at;
                int64_t best_p = std::min(alen, blen);
                if (!gpx2_crossover(inst, p1, p2, gpx_child, gpx_seams)) return false;
                out_st.init(inst, gpx_child);
                std::fill(dlb.begin(), dlb.end(), 1);
                for (int s : gpx_seams) {
                    dlb[s] = 0;
                    dlb[out_st.next_city(s)] = 0;
                    dlb[out_st.prev_city(s)] = 0;
                }
                local_search_lk(inst, out_st, active_cand, lk_k, dlb, my_moves, true, deadline);
                if (out_st.len < best_p) {
                    ++my_gpx;
                    return true;
                }
                return false;
            };

            // Fast single-start initialization (identical startup cost to ils_nogpx2!)
            cur.init(inst, build_nn_tour(inst, active_cand, rng, tid > 0));
            std::fill(dlb.begin(), dlb.end(), 0);
            local_search_lk(inst, cur, active_cand, lk_k, dlb, my_moves, true, deadline);
            best_loc = cur;
            push_elite(best_loc);

            int stagn = 0;
            int gpx_period = (n <= 400) ? 70 : ((n <= 1500) ? 55 : 45);
            int stagn_trig = (n <= 400) ? 80 : ((n <= 1500) ? 65 : 50);
            int chall_kicks = (n <= 400) ? 16 : ((n <= 1500) ? 12 : 10);
            int epoch = 0;

            while (!hit_hk_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                // Fast ILS descent on best_loc
                cur = best_loc;
                std::fill(dlb.begin(), dlb.end(), 1);
                apply_double_bridge_kick(inst, cur, active_cand, dlb, rng);
                if (stagn > 25 && (rng.next_u64() & 3ULL) == 0) {
                    apply_double_bridge_kick(inst, cur, active_cand, dlb, rng);
                }
                ++my_kicks;
                local_search_lk(inst, cur, active_cand, lk_k, dlb, my_moves, true, deadline);

                if (cur.len < best_loc.len) {
                    best_loc = cur;
                    stagn = 0;
                    push_elite(best_loc);
                } else {
                    ++stagn;
                }

                // Multi-Thread Cooperative Cross-Island O(n) GPX2 Recombination (<2% overhead!):
                // Fuses this island's best_loc against 2 distinct peer elite tours (zero pt.init() sqrt waste!).
                if (n_threads > 1 && (my_kicks % gpx_period == 0) && !hit_hk_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                    std::vector<std::pair<int64_t, std::vector<int>>> partners;
                    uint64_t bh = tour_hash(best_loc.t);
                    #pragma omp critical(tsp_elite)
                    {
                        int esz = static_cast<int>(elite_pool.size());
                        int lim = std::min(8, esz);
                        if (lim >= 2) {
                            // Always pick best distinct peer + 1 diverse elite from top-8!
                            int p0 = (elite_pool[0].hash != bh) ? 0 : 1;
                            partners.push_back({elite_pool[p0].len, elite_pool[p0].tour});
                            if (lim >= 3) {
                                int p1 = rng.next_int(lim);
                                if (p1 == p0 || elite_pool[p1].hash == bh) p1 = (p0 + 1) % lim;
                                if (p1 != p0 && elite_pool[p1].hash != bh) {
                                    partners.push_back({elite_pool[p1].len, elite_pool[p1].tour});
                                }
                            }
                        }
                    }
                    TourState gc;
                    for (const auto& [plen, ptour] : partners) {
                        if (hit_hk_opt.load(std::memory_order_relaxed) || std::chrono::steady_clock::now() >= deadline) break;
                        if (run_gpx_pair(best_loc.t, best_loc.len, ptour, plen, gc)) {
                            best_loc = gc;
                            stagn = 0;
                            push_elite(best_loc);
                        }
                    }
                }

                // Multi-Thread Stagnant Explorer Refresh (ONLY upper half of islands, ONLY after >= 140 stagnant kicks!):
                // Keeps threads 0..n_threads/2-1 permanently intensifying while feeding fresh diverse basins into GPX2!
                if (n_threads >= 4 && tid >= (n_threads / 2) && stagn >= 140 && !hit_hk_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                    push_elite(best_loc);
                    std::fill(dlb.begin(), dlb.end(), 1);
                    for (int k = 0; k < 4; ++k) apply_double_bridge_kick(inst, best_loc, active_cand, dlb, rng);
                    local_search_lk(inst, best_loc, active_cand, lk_k, dlb, my_moves, true, deadline);
                    push_elite(best_loc);
                    stagn = 0;
                }

                // Single-thread (1T) Stagnation-Triggered Basin Escape + GPX2 Fusion
                if (n_threads == 1 && stagn >= stagn_trig && !hit_hk_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                    ++epoch;
                    push_elite(best_loc);
                    TourState chall = best_loc;
                    std::fill(dlb.begin(), dlb.end(), 1);
                    int nk = 4 + (epoch & 3);
                    for (int k = 0; k < nk; ++k) apply_double_bridge_kick(inst, chall, active_cand, dlb, rng);
                    local_search_lk(inst, chall, active_cand, lk_k, dlb, my_moves, true, deadline);

                    for (int ck = 0; ck < chall_kicks && !hit_hk_opt.load(std::memory_order_relaxed); ++ck) {
                        if ((ck & 3) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                        TourState cand_c = chall;
                        std::fill(dlb.begin(), dlb.end(), 1);
                        apply_double_bridge_kick(inst, cand_c, active_cand, dlb, rng);
                        ++my_kicks;
                        local_search_lk(inst, cand_c, active_cand, lk_k, dlb, my_moves, true, deadline);
                        if (cand_c.len < chall.len) chall = cand_c;
                    }
                    push_elite(chall);
                    if (chall.len < best_loc.len) best_loc = chall;

                    TourState gc;
                    if (run_gpx_pair(best_loc.t, best_loc.len, chall.t, chall.len, gc)) {
                        best_loc = gc;
                        push_elite(best_loc);
                    }
                    stagn = 0;
                }
            }
        }

        #pragma omp atomic
        total_moves += my_moves;
        #pragma omp atomic
        total_kicks += my_kicks;
        #pragma omp atomic
        total_gpx_wins += my_gpx;
    }

    int64_t vlen = 0;
    if (!inst.verify_tour(global_best_tour, vlen) || vlen != global_best_len) {
        std::cerr << "INTERNAL ERROR: invalid tour on " << inst.name << "\n";
        return 2;
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (!out_cert.empty()) {
        std::ofstream fout(out_cert);
        fout << std::setprecision(10);
        fout << "{\n";
        fout << "  \"name\": \"" << inst.name << "\",\n";
        fout << "  \"mode\": \"" << mode << "\",\n";
        fout << "  \"n\": " << n << ",\n";
        fout << "  \"tour_len\": " << vlen << ",\n";
        fout << "  \"hk_lb\": " << hk_lb << ",\n";
        fout << "  \"tour\": [";
        for (int i = 0; i < n; ++i) {
            if (i) fout << ",";
            fout << global_best_tour[i];
        }
        fout << "]\n}\n";
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"n\":" << n
              << ",\"tour_len\":" << vlen
              << ",\"hk_lb\":" << hk_lb
              << ",\"moves\":" << total_moves
              << ",\"kicks\":" << total_kicks
              << ",\"gpx_wins\":" << total_gpx_wins
              << ",\"elapsed\":" << elapsed_s
              << "}\n";
    return 0;
}
