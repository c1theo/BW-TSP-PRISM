#!/usr/bin/env python3
"""
Benchmark & Controlled Equal-Time 4-Arm Ablation Runner for BW-TSP-PRISM across ALL
50 Canonical Official TSPLIB95 Instances (eil51..rl5934, n = 51..5,934, exact Concorde
global optima pinned in data/tsplib_registry.json).

Every emitted .tsp.json Hamiltonian tour certificate is independently verified via
verify_tsp.py (exact permutation of 0..n-1, exact TSPLIB95 EUC_2D/ATT/GEO distance sum,
0 integer drift, valid Held-Karp LB <= tour_len).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from verify_tsp import TSPInstance, parse_tsplib, verify_tsp_tour

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REGISTRY_PATH = DATA_DIR / "tsplib_registry.json"
RESULTS_DIR = ROOT / "results"


def default_exe() -> Path:
    return ROOT / ("bw_tsp_prism.exe" if platform.system().lower().startswith("win") else "bw_tsp_prism")


def run_one(
    exe: Path,
    meta: Dict,
    inst: TSPInstance,
    mode: str,
    time_limit: float,
    threads: int,
    seed: int,
    cert_path: Path,
) -> Dict:
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(exe),
        "--file", str(DATA_DIR / meta["file"]),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-cert", str(cert_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"bw_tsp_prism failed on {meta['name']} ({mode}): {proc.stderr}\n{proc.stdout}")

    line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    res = json.loads(line)
    cdata = json.loads(cert_path.read_text(encoding="utf-8"))
    hk_lb = float(res.get("hk_lb", 0.0))
    ver = verify_tsp_tour(
        inst,
        cdata["tour"],
        claimed_len=int(res["tour_len"]),
        claimed_hk_lb=hk_lb if hk_lb > 0.0 else None,
    )
    if not ver["valid"]:
        raise RuntimeError(f"VERIFICATION FAILED on {meta['name']} ({mode}): {ver['errors']}")

    tlen = int(ver["verified_len"])
    opt = int(meta["opt"])
    gap_opt_pct = round(100.0 * (tlen - opt) / max(1, opt), 5)
    gap_hk_pct = round(100.0 * (tlen - hk_lb) / max(1.0, hk_lb), 5) if hk_lb > 0.0 else None

    return {
        "name": meta["name"],
        "tier": meta["tier"],
        "n": int(meta["n"]),
        "edge_weight_type": meta["edge_weight_type"],
        "opt": opt,
        "mode": mode,
        "time_limit": float(time_limit),
        "threads": int(threads),
        "seed": int(seed),
        "tour_len": tlen,
        "gap_opt_pct": gap_opt_pct,
        "exact_opt": (tlen == opt),
        "hk_lb": round(hk_lb, 4) if hk_lb > 0.0 else None,
        "gap_hk_pct": gap_hk_pct,
        "moves": int(res.get("moves", 0)),
        "kicks": int(res.get("kicks", 0)),
        "gpx_wins": int(res.get("gpx_wins", 0)),
        "elapsed": round(float(res.get("elapsed", wall_s)), 4),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="all")
    ap.add_argument("--modes", default="nn_2opt,opt3_noalpha,ils_nogpx2,prism")
    ap.add_argument("--time", type=float, default=1.5)
    ap.add_argument("--time-scale-giant", type=float, default=0.0,
                    help="Optional override time limit for GIANT_2103_5934 tier (0 = use --time)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cert-dir", default="certs_ablation")
    ap.add_argument("--exe", default=str(default_exe()))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    if args.tiers == "all":
        selected = list(reg.values())
    else:
        allowed = {x.strip() for x in args.tiers.split(",") if x.strip()}
        selected = [m for m in reg.values() if m["tier"] in allowed]

    inst_map: Dict[str, TSPInstance] = {
        m["name"]: parse_tsplib(DATA_DIR / m["file"], opt=int(m["opt"])) for m in selected
    }
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    exe = Path(args.exe)
    cert_root = RESULTS_DIR / args.cert_dir
    cert_root.mkdir(parents=True, exist_ok=True)

    jobs = [(m, mode) for m in selected for mode in modes]
    print(
        f"[tsp] tiers={args.tiers} n_inst={len(selected)} modes={modes} "
        f"time={args.time}s threads={args.threads} workers={args.workers} total_jobs={len(jobs)}",
        flush=True,
    )
    t0 = time.perf_counter()
    rows: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for m, mode in jobs:
            tl = args.time_scale_giant if (args.time_scale_giant > 0 and m["tier"] == "GIANT_2103_5934") else args.time
            futs.append(
                ex.submit(
                    run_one,
                    exe,
                    m,
                    inst_map[m["name"]],
                    mode,
                    tl,
                    args.threads,
                    args.seed,
                    cert_root / mode / f"{m['name']}.tsp.json",
                )
            )
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"  [tsp] {done}/{len(jobs)} verified ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["n"], r["name"], r["mode"]))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[tsp] Saved {len(rows)} rows to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
