# BW-TSP-PRISM: Pure C++20 Held-Karp alpha-Nearness, Variable-Depth Lin-Kernighan & Exact GPX2 Partition Crossover Across 50 Official TSPLIB95 Benchmarks

**Author:** Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)  
**Website:** https://bespokeworks.ai | **License:** CC-BY-4.0

100% pure clean-room native C++20/OpenMP solver (zero external LKH or Concorde binaries, strictly blind CLI with zero OPT inputs, zero warnings under `-O3 -fopenmp -std=c++20 -Wall -Wextra -Werror`) evaluated across **50 canonical official TSPLIB95 instances** (`eil51` to `rl5934`, `n = 51..5,934`, `51,450` total cities across `EUC_2D`, `ATT`, and `GEO` distance conventions).

## Headline Verified Results (`250/250` Verified Certificates, `0` Drift)

- **Deep 8-Thread `BW-TSP-PRISM` (`50/50` Persisted Verified `.tsp.json` Certificates in `results/certs_deep/prism/`):**
  - Matches the **exact Concorde global optimum (`0.0000%` gap)** on **`27/50 (54.0%)`** official TSPLIB95 instances (**`0.0000%` median gap!**), places **`38/50 (76.0%)`** within `<= 0.10%`, and achieves an overall mean gap of **`0.0688%`** (`0.4269%` max gap up to `5,934` cities; aggregate `5,019,986 / 5,012,127` = `+0.1568%`).
  - Tier breakdown: Small (`51-318`): **`17/17 (100.0%)` exact OPT (`0.0000%`)**; Med (`400-1002`): **`8/13` exact OPT (`0.0476%`)** incl. `ali535` (GEO) OPT & `rat783` OPT; Large (`1060-1889`): **`2/13` exact OPT (`rl1304`, `fl1400`, `0.0855%`)**; Giant (`2103-5934`): **`0.2443%`** (`d2103 0.0149%`, `u2319 0.0773%`, `pr2392 0.2362%`, `fnl4461 0.3577%`, `rl5934 0.4167%`).
  - Built-in exact full-graph Prim 1-tree Held-Karp lower bounds are mathematically valid (`LB_HK <= OPT`) on **`50/50`** instances (`2.1427%` mean dual gap).
- **Controlled Equal-Time 4-Arm 4T Ablation (`200` Verified Runs, `3.0s` / `6.0s` Giant):**
  - Ranks **`#1` overall (`0.2654%`)** & **`#1` on Giant (`0.6454%`)** vs `ils_nogpx2` (`0.2738%`), `opt3_noalpha` (`0.3113%`), and `nn_2opt` (`4.1650%`), with positive tour-length savings against all 3 baselines (`43W-7T-0L p=2.27e-13` vs `nn_2opt`; `21W-16T-13L +4,113 p=0.1218 NS` vs `opt3_noalpha`; `16W-20T-14L +1,354 p=0.4716 NS` vs `ils_nogpx2`).

## Quick Reproduction

```bash
g++ -O3 -fopenmp -std=c++20 -Wall -Wextra -Werror bw_tsp_prism.cpp -o bw_tsp_prism
./bw_tsp_prism --self-test
python fetch_tsplib.py
pytest -v test_tsp_op16.py
```

![BW-TSP-PRISM Dashboard](results/bw_tsp_prism_dashboard.png)
