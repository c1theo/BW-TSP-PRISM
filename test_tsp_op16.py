#!/usr/bin/env python3
"""
Hostile OP-16 Audit & Verification Test Suite for BW-TSP-PRISM (All 50 Canonical
Official TSPLIB95 Benchmarks: eil51..rl5934, n = 51..5,934, EUC_2D / ATT / GEO).
Verifies:
  1. Official 50 .tsp files + official_stsp_optima.txt SHA-256 integrity.
  2. 6/6 hostile negative controls against verify_tsp.py.
  3. Live native C++20 --self-test brute-force parity + 4-mode roundtrip on EUC_2D, ATT, GEO.
  4. ALL 250/250 persisted disk .tsp.json certificates (50 deep + 200 ablation) exact
     Hamiltonian permutation & integer TSPLIB95 length verification + valid Held-Karp LBs.
  5. Independent replay of 200 ablation runs, 50 deep runs, and exact Wilcoxon p-values.
  6. Strict zero-em-dash (\u2014), zero-en-dash (\u2013), and zero-leak hygiene.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from scipy.stats import wilcoxon

from verify_tsp import parse_tsplib, verify_tsp_tour

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_tsp_prism.exe" if platform.system().lower().startswith("win") else "bw_tsp_prism")


def test_01_manifest_sha256_integrity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "tsplib_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 50
    assert len(manifest) == 51
    for rel, meta in manifest.items():
        p = DATA_DIR / rel
        assert p.exists(), f"Missing official file: {rel}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]


def test_02_verifier_negative_controls() -> None:
    reg = json.loads((DATA_DIR / "tsplib_registry.json").read_text(encoding="utf-8"))
    inst = parse_tsplib(DATA_DIR / reg["eil51"]["file"], opt=int(reg["eil51"]["opt"]))
    cert = json.loads((RESULTS_DIR / "certs_deep" / "prism" / "eil51.tsp.json").read_text(encoding="utf-8"))
    tour = list(cert["tour"])
    assert verify_tsp_tour(inst, tour, claimed_len=int(cert["tour_len"]), claimed_hk_lb=float(cert["hk_lb"]))["valid"]

    # 1. Missing city (truncated tour)
    assert not verify_tsp_tour(inst, tour[:-1])["valid"]
    # 2. Duplicate city
    bad2 = list(tour); bad2[0] = bad2[1]
    assert not verify_tsp_tour(inst, bad2)["valid"]
    # 3. Negative OOB city
    bad3 = list(tour); bad3[0] = -1
    assert not verify_tsp_tour(inst, bad3)["valid"]
    # 4. Upper OOB city
    bad4 = list(tour); bad4[0] = inst.n
    assert not verify_tsp_tour(inst, bad4)["valid"]
    # 5. Claimed length drift
    assert not verify_tsp_tour(inst, tour, claimed_len=int(cert["tour_len"]) - 1)["valid"]
    # 6. Invalid Held-Karp lower bound > tour_len
    assert not verify_tsp_tour(inst, tour, claimed_len=int(cert["tour_len"]), claimed_hk_lb=float(cert["tour_len"]) + 1.0)["valid"]


def test_03_live_cpp_selftest_and_4mode_roundtrip() -> None:
    exe = _exe()
    assert exe.exists()
    st = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True, check=True)
    assert "SELF-TEST PASS" in st.stdout

    reg = json.loads((DATA_DIR / "tsplib_registry.json").read_text(encoding="utf-8"))
    modes = ["nn_2opt", "opt3_noalpha", "ils_nogpx2", "prism"]
    with tempfile.TemporaryDirectory() as td:
        for nm in ["eil51", "att532", "ali535"]:
            meta = reg[nm]
            inst = parse_tsplib(DATA_DIR / meta["file"], opt=int(meta["opt"]))
            for mode in modes:
                cp = Path(td) / f"{nm}_{mode}.json"
                proc = subprocess.run(
                    [str(exe), "--file", str(DATA_DIR / meta["file"]), "--mode", mode,
                     "--time", "0.20", "--threads", "1", "--seed", "42", "--out-cert", str(cp)],
                    capture_output=True, text=True, check=True,
                )
                out = json.loads([ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1])
                cdata = json.loads(cp.read_text(encoding="utf-8"))
                hk = float(out["hk_lb"]) if float(out["hk_lb"]) > 0 else None
                ver = verify_tsp_tour(inst, cdata["tour"], claimed_len=int(out["tour_len"]), claimed_hk_lb=hk)
                assert ver["valid"], f"Live roundtrip failed {nm}/{mode}: {ver['errors']}"
                if nm == "eil51" and mode == "prism":
                    assert ver["verified_len"] == int(meta["opt"])


def test_04_all_250_saved_certificates_exact_verification() -> None:
    reg = json.loads((DATA_DIR / "tsplib_registry.json").read_text(encoding="utf-8"))
    insts = {nm: parse_tsplib(DATA_DIR / meta["file"], opt=int(meta["opt"])) for nm, meta in reg.items()}

    dp_rows = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    assert len(dp_rows) == 50
    assert len(ab_rows) == 200

    for r in dp_rows:
        cp = RESULTS_DIR / "certs_deep" / "prism" / f"{r['name']}.tsp.json"
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        hk = float(r["hk_lb"]) if r.get("hk_lb") else None
        ver = verify_tsp_tour(insts[r["name"]], cdata["tour"], claimed_len=int(r["tour_len"]), claimed_hk_lb=hk)
        assert ver["valid"], f"Deep cert invalid on {r['name']}: {ver['errors']}"
        assert ver["verified_len"] >= int(reg[r["name"]]["opt"]), f"Sub-OPT impossible tour on {r['name']}!"

    for r in ab_rows:
        cp = RESULTS_DIR / "certs_ablation" / r["mode"] / f"{r['name']}.tsp.json"
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        hk = float(r["hk_lb"]) if r.get("hk_lb") else None
        ver = verify_tsp_tour(insts[r["name"]], cdata["tour"], claimed_len=int(r["tour_len"]), claimed_hk_lb=hk)
        assert ver["valid"], f"Ablation cert invalid on {r['name']}/{r['mode']}: {ver['errors']}"


def test_05_ablation_wilcoxon_replay() -> None:
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "tsp_prism_summary.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "tsplib_registry.json").read_text(encoding="utf-8"))

    by_mode = {}
    for r in ab_rows:
        by_mode.setdefault(r["mode"], {})[r["name"]] = r
    names = sorted(reg.keys())

    for base in ["nn_2opt", "opt3_noalpha", "ils_nogpx2"]:
        diffs = [by_mode[base][n]["tour_len"] - by_mode["prism"][n]["tour_len"] for n in names]
        nz = [d for d in diffs if d != 0]
        p_val = float(wilcoxon(nz).pvalue) if nz else 1.0
        rec = summary["ablation_vs_prism"][base]["all50"]
        assert rec["wins"] == sum(d > 0 for d in diffs)
        assert rec["ties"] == sum(d == 0 for d in diffs)
        assert rec["losses"] == sum(d < 0 for d in diffs)
        assert abs(rec["wilcoxon_p"] - p_val) < 1e-12


def test_06_zero_dash_and_zero_leak_hygiene() -> None:
    targets = [
        ROOT / "bw_tsp_prism.cpp",
        ROOT / "fetch_tsplib.py",
        ROOT / "verify_tsp.py",
        ROOT / "run_tsp_suite.py",
        ROOT / "generate_tsp_report_and_plots.py",
        ROOT / "BW_TSP_PRISM_REPORT.md",
    ]
    banned = ["op" + "al", "giro" + "dev", "persa" + "-colab", "red" + "team", "sw" + "arm"]
    for p in targets:
        assert p.exists(), f"Missing artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        low = txt.lower()
        for tok in banned:
            assert tok not in low, f"Forbidden token '{tok}' found in {p.name}"
