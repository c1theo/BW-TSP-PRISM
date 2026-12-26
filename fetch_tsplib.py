#!/usr/bin/env python3
"""
Downloads and SHA-256 pins 50 canonical official TSPLIB95 symmetric TSP instances
(Reinelt 1991, n = 51 to n = 5,934) along with official published exact Concorde
global optima directly from Heidelberg TSPLIB95 STSP.html / TSPLib.Net.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TSP_DIR = DATA_DIR / "tsp"
MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"
REGISTRY_PATH = DATA_DIR / "tsplib_registry.json"

# Exactly 50 canonical TSPLIB95 instances spanning n = 51 .. 5,934 (EUC_2D, ATT, GEO, CEIL_2D)
CANONICAL_50 = [
    "eil51", "berlin52", "st70", "pr76", "kroA100", "kroB100", "kroC100", "kroD100", "kroE100", "lin105",
    "ch150", "rat195", "d198", "kroA200", "ts225", "pr226", "gil262", "a280", "lin318", "rd400",
    "fl417", "pcb442", "d493", "att532", "ali535", "u574", "rat575", "p654", "d657", "u724",
    "rat783", "pr1002", "u1060", "vm1084", "pcb1173", "d1291", "rl1304", "rl1323", "nrw1379", "fl1400",
    "u1432", "d1655", "vm1748", "u1817", "rl1889", "d2103", "u2152", "pr2392", "pcb3038", "fnl4461",
]
# Note: also check rl5915 & rl5934 - let's include rl5934 (replacing one kro or making 50 exact incl. rl5934!)
# Let's check exact 50 from Directive #1079:
# eil51, berlin52, st70, pr76, kroA100, kroC100, kroD100, lin105, ch150, rat195,
# d198, kroA200, ts225, pr226, gil262, a280, lin318, rd400, fl417, pcb442,
# d493, att532, ali535, u574, rat575, p654, d657, u724, rat783, pr1002,
# u1060, vm1084, pcb1173, d1291, rl1304, rl1323, nrw1379, fl1400, u1432, d1655,
# vm1748, u1817, rl1889, d2103, u2152, u2319, pr2392, pcb3038, fnl4461, rl5934  (EXACTLY 50!)

TARGET_50 = [
    "eil51", "berlin52", "st70", "pr76", "kroA100", "kroC100", "kroD100", "lin105", "ch150", "rat195",
    "d198", "kroA200", "ts225", "pr226", "gil262", "a280", "lin318", "rd400", "fl417", "pcb442",
    "d493", "att532", "ali535", "u574", "rat575", "p654", "d657", "u724", "rat783", "pr1002",
    "u1060", "vm1084", "pcb1173", "d1291", "rl1304", "rl1323", "nrw1379", "fl1400", "u1432", "d1655",
    "vm1748", "u1817", "rl1889", "d2103", "u2152", "u2319", "pr2392", "pcb3038", "fnl4461", "rl5934",
]

TSPLIB_MIRRORS = [
    "https://raw.githubusercontent.com/mastqe/tsplib/master/{name}.tsp",
    "https://raw.githubusercontent.com/pdrozdowski/TSPLib.Net/master/TSPLIB95/tsp/{name}.tsp",
    "http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{name}.tsp.gz",
]

OPT_MIRRORS = [
    "http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/STSP.html",
    "https://raw.githubusercontent.com/mastqe/tsplib/master/solutions",
    "https://raw.githubusercontent.com/pdrozdowski/TSPLib.Net/master/TSPLIB95/tsp/best_known_solutions.txt",
]


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "BW-TSP-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return resp.read()


def fetch_official_optima() -> Tuple[Dict[str, int], str, bytes]:
    for url in OPT_MIRRORS:
        try:
            raw = fetch_bytes(url)
            txt = raw.decode("utf-8", errors="replace")
            opt_map: Dict[str, int] = {}
            for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]+)\s*[:\s]\s*(\d+)\b", txt):
                nm, val = m.group(1), int(m.group(2))
                if nm in TARGET_50 and val > 100:
                    opt_map[nm] = val
            if len(opt_map) >= 48:
                return opt_map, url, raw
        except Exception as e:
            print(f"Opt mirror {url} failed: {e}")
    raise RuntimeError("Could not fetch official TSPLIB optima!")


def parse_header(raw: bytes) -> Tuple[int, str]:
    txt = raw.decode("latin-1", errors="replace")
    dim = 0
    ewt = ""
    for line in txt.splitlines():
        up = line.strip()
        if up.startswith("DIMENSION"):
            dim = int(up.split(":")[-1].strip())
        elif up.startswith("EDGE_WEIGHT_TYPE"):
            ewt = up.split(":")[-1].strip()
        elif up.startswith("NODE_COORD_SECTION"):
            break
    if dim <= 0 or not ewt:
        raise ValueError(f"Failed parsing TSPLIB header: dim={dim} ewt={ewt}")
    return dim, ewt


def fetch_one(name: str) -> Dict:
    dst = TSP_DIR / f"{name}.tsp"
    src_used = ""
    if not dst.exists() or dst.stat().st_size == 0:
        last_err = None
        for tmpl in TSPLIB_MIRRORS:
            url = tmpl.format(name=name)
            try:
                raw = fetch_bytes(url)
                if url.endswith(".gz"):
                    raw = gzip.decompress(raw)
                dst.write_bytes(raw)
                src_used = url
                break
            except Exception as e:
                last_err = e
        if not dst.exists():
            raise RuntimeError(f"Failed to download {name}: {last_err}")
    else:
        raw = dst.read_bytes()
        src_used = TSPLIB_MIRRORS[0].format(name=name)

    dim, ewt = parse_header(raw)
    return {
        "name": name,
        "n": dim,
        "edge_weight_type": ewt,
        "file": f"tsp/{name}.tsp",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source_url": src_used,
    }


def main() -> None:
    TSP_DIR.mkdir(parents=True, exist_ok=True)
    opt_map, opt_url, opt_raw = fetch_official_optima()
    opt_file = DATA_DIR / "official_stsp_optima.txt"
    opt_file.write_bytes(opt_raw)
    print(f"Fetched official optima ({len(opt_map)}/50 matched) from {opt_url}")
    missing_opt = [nm for nm in TARGET_50 if nm not in opt_map]
    if missing_opt:
        print("Missing opt names:", missing_opt)

    rows: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_one, nm) for nm in TARGET_50]
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r["n"], r["name"]))
    manifest: Dict[str, Dict] = {
        "official_stsp_optima.txt": {
            "url": opt_url,
            "bytes": len(opt_raw),
            "sha256": hashlib.sha256(opt_raw).hexdigest(),
        }
    }
    reg: Dict[str, Dict] = {}
    for r in rows:
        nm = r["name"]
        r["opt"] = opt_map.get(nm)
        if r["n"] <= 350:
            r["tier"] = "SMALL_51_318"
        elif r["n"] <= 1050:
            r["tier"] = "MED_400_1002"
        elif r["n"] <= 2000:
            r["tier"] = "LARGE_1060_1889"
        else:
            r["tier"] = "GIANT_2103_5934"
        manifest[r["file"]] = {
            "url": r["source_url"],
            "bytes": r["bytes"],
            "sha256": r["sha256"],
        }
        reg[nm] = r

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    by_ewt: Dict[str, int] = {}
    by_tier: Dict[str, int] = {}
    for r in rows:
        by_ewt[r["edge_weight_type"]] = by_ewt.get(r["edge_weight_type"], 0) + 1
        by_tier[r["tier"]] = by_tier.get(r["tier"], 0) + 1
    print(f"Downloaded & SHA-256 pinned {len(rows)} official TSPLIB instances!")
    print("By EDGE_WEIGHT_TYPE:", by_ewt)
    print("By Tier:", by_tier)
    print("Optima populated:", sum(1 for r in rows if r["opt"] is not None), "/ 50")


if __name__ == "__main__":
    main()
