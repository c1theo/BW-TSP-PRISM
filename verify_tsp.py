#!/usr/bin/env python3
"""
Independent Zero-Trust Parser & Hamiltonian Tour Certificate Verifier for Official
TSPLIB95 Symmetric TSP Benchmarks (Reinelt 1991).

Implements EXACT TSPLIB95 distance conventions (Section 2 of TSPLIB95 manual):
  - EUC_2D  : int(sqrt(dx^2 + dy^2) + 0.5)   (exact Reinelt nint)
  - CEIL_2D : int(ceil(sqrt(dx^2 + dy^2)))
  - ATT     : rij = sqrt((dx^2 + dy^2) / 10.0); tij = int(rij + 0.5); tij + 1 if tij < rij else tij
  - GEO     : TSPLIB95 exact truncated-degrees rad conversion + RRR = 6378.388,
              int(RRR * acos(0.5 * ((1+q1)*q2 - (1-q1)*q3)) + 1.0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TSPInstance:
    name: str
    n: int
    edge_weight_type: str
    coords: List[Tuple[float, float]]  # 0-indexed length n (TSPLIB node id = idx + 1)
    opt: Optional[int] = None


def nint(x: float) -> int:
    """Exact Reinelt TSPLIB95 nint (round half away from zero for non-negative x: int(x + 0.5))."""
    return int(x + 0.5) if x >= 0.0 else -int(-x + 0.5)


def geo_to_rad(coord: float) -> float:
    deg = float(int(coord))
    mins = coord - deg
    return 3.141592 * (deg + 5.0 * mins / 3.0) / 180.0


def tsplib_dist(inst: TSPInstance, i: int, j: int) -> int:
    if i == j:
        return 0
    x1, y1 = inst.coords[i]
    x2, y2 = inst.coords[j]
    ewt = inst.edge_weight_type
    if ewt == "EUC_2D":
        return nint(math.hypot(x1 - x2, y1 - y2))
    elif ewt == "CEIL_2D":
        return int(math.ceil(math.hypot(x1 - x2, y1 - y2)))
    elif ewt == "ATT":
        xd = x1 - x2
        yd = y1 - y2
        rij = math.sqrt((xd * xd + yd * yd) / 10.0)
        tij = nint(rij)
        return tij + 1 if tij < rij else tij
    elif ewt == "GEO":
        lat1, lon1 = geo_to_rad(x1), geo_to_rad(y1)
        lat2, lon2 = geo_to_rad(x2), geo_to_rad(y2)
        q1 = math.cos(lon1 - lon2)
        q2 = math.cos(lat1 - lat2)
        q3 = math.cos(lat1 + lat2)
        val = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
        val = max(-1.0, min(1.0, val))
        return int(6378.388 * math.acos(val) + 1.0)
    raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE: {ewt}")


def parse_tsplib(path: Path, opt: Optional[int] = None) -> TSPInstance:
    name = path.stem
    n = 0
    ewt = ""
    coords: List[Tuple[float, float]] = []
    in_coords = False
    for raw in path.read_text(encoding="latin-1", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "EOF" or line.startswith("DISPLAY_DATA_SECTION"):
            break
        if in_coords:
            parts = line.split()
            if len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
            continue
        if line.startswith("NAME"):
            name = line.split(":")[-1].strip()
        elif line.startswith("DIMENSION"):
            n = int(line.split(":")[-1].strip())
        elif line.startswith("EDGE_WEIGHT_TYPE"):
            ewt = line.split(":")[-1].strip()
        elif line.startswith("NODE_COORD_SECTION"):
            in_coords = True

    if len(coords) != n:
        raise ValueError(f"Coord count mismatch in {path}: got {len(coords)}, expected {n}")
    return TSPInstance(name=name, n=n, edge_weight_type=ewt, coords=coords, opt=opt)


def verify_tsp_tour(
    inst: TSPInstance,
    tour_0based: List[int],
    claimed_len: Optional[int] = None,
    claimed_hk_lb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Independently verifies a Hamiltonian tour (0-indexed permutation of 0..n-1):
      1. Exact length == n
      2. Exact bijection onto {0, ..., n-1} (zero missing, zero duplicate, zero OOB)
      3. Exact integer tour length sum_{k=0..n-1} d(tour[k], tour[(k+1)%n])
      4. Zero integer drift vs claimed_len
      5. Valid Held-Karp lower bound: hk_lb <= verified_len + 1e-4 (if provided)
    """
    errors: List[str] = []
    n = inst.n
    if len(tour_0based) != n:
        errors.append(f"Tour length {len(tour_0based)} != n={n}")

    seen = [False] * n
    oob = 0
    dups = 0
    for v in tour_0based:
        if not isinstance(v, int) or v < 0 or v >= n:
            oob += 1
        elif seen[v]:
            dups += 1
        else:
            seen[v] = True
    missing = sum(1 for s in seen if not s)
    if oob:
        errors.append(f"Out-of-bounds city count: {oob}")
    if dups:
        errors.append(f"Duplicate city count: {dups}")
    if missing:
        errors.append(f"Missing city count: {missing}")

    total_len = 0
    if not errors:
        for k in range(n):
            total_len += tsplib_dist(inst, tour_0based[k], tour_0based[(k + 1) % n])

    drift = 0
    if claimed_len is not None and not errors:
        drift = total_len - int(claimed_len)
        if drift != 0:
            errors.append(f"Length drift: verified={total_len} vs claimed={claimed_len}")

    if claimed_hk_lb is not None and not errors:
        if float(claimed_hk_lb) > total_len + 1e-3:
            errors.append(f"Invalid Held-Karp LB: {claimed_hk_lb:.4f} > tour_len {total_len}")

    return {
        "valid": len(errors) == 0,
        "verified_len": total_len,
        "n": n,
        "oob": oob,
        "dups": dups,
        "missing": missing,
        "drift": drift,
        "errors": errors,
    }
