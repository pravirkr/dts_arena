#!/usr/bin/env python3
"""Optional standalone helper to export real loki branching patterns into
data/branching_catalog.json.

Only run when a local loki build is available; dts_arena itself has ZERO build
or runtime dependency on loki.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def _load_branching_py(loki_root: Path):
    spec = importlib.util.spec_from_file_location(
        "_loki_branching", loki_root / "bench" / "scripts" / "schemes" / "_branching.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entry(
    pid: str,
    branching: np.ndarray,
    category: str,
    nsegments: int,
    nbins: int,
    source: str,
    meta: dict,
) -> dict:
    return {
        "id": pid,
        "source": source,
        "category": category,
        "nsegments": int(nsegments),
        "nbins": int(nbins),
        "meta": meta,
        "branching": [float(x) for x in branching],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--loki-root",
        type=Path,
        default=Path("/Users/pkumar/projects/loki"),
        help="Path to local loki repository.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "branching_catalog.json",
        help="Output catalog JSON path.",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.loki_root / "src"))
    from loki import libloki  # type: ignore

    configs = libloki.configs
    plans = libloki.plans
    git_rev = str(libloki.git_commit)
    source_tag = f"loki@{git_rev[:7]}"

    b_mod = _load_branching_py(args.loki_root)
    patterns: list[dict] = []

    # 1. Production reference & Issue #15 frozen patterns
    prod = np.asarray(b_mod.BRANCHING_PROD[:127], dtype=np.float32)
    patterns.append(
        _entry(
            "prod_127",
            prod,
            "prod",
            128,
            64,
            "loki@82d1ab5",
            {"notes": "BRANCHING_PROD[:127] from bench/scripts/schemes/_branching.py"},
        )
    )
    patterns.append(
        _entry(
            "prod_64",
            prod[:64],
            "prod",
            65,
            64,
            "loki@82d1ab5",
            {"notes": "BRANCHING_PROD[:64] prefix"},
        )
    )
    patterns.append(
        _entry(
            "prod_32",
            prod[:32],
            "prod",
            33,
            64,
            "loki@82d1ab5",
            {"notes": "BRANCHING_PROD[:32] prefix"},
        )
    )
    for nseg, arr in sorted(b_mod.BRANCHING_ISSUE15.items()):
        patterns.append(
            _entry(
                f"issue15_seg{nseg}",
                np.asarray(arr, dtype=np.float32),
                "issue15",
                nseg,
                32,
                "loki@82d1ab5",
                {"poly_order": 2, "eta": 1.0, "notes": f"BRANCHING_ISSUE15[{nseg}]"},
            )
        )

    # 2. Real loki FFAPlanTime patterns across 2-param accel, 3-param jerk,
    #    4-param circular x nsegments in {32, 64, 128, 256} x nbins in {16, 64, 256, 1024}
    nsamps = 1 << 24
    tsamp = 64e-6  # T_obs = 1073.7 s
    real_specs = [
        # 2-param accel (Taylor)
        ("accel2p_seg32_nb16", "accel_2p", "taylor", 32, 16, [[-50.0, 50.0], [100.0, 120.0]], 1.0),
        ("accel2p_seg64_nb64", "accel_2p", "taylor", 64, 64, [[-100.0, 100.0], [100.0, 110.0]], 1.0),
        ("accel2p_seg128_nb256", "accel_2p", "taylor", 128, 256, [[-50.0, 50.0], [20.0, 25.0]], 1.0),
        ("accel2p_seg256_nb64", "accel_2p", "taylor", 256, 64, [[-100.0, 100.0], [80.0, 90.0]], 1.0),
        ("accel2p_seg128_nb1024", "accel_2p", "taylor", 128, 1024, [[-20.0, 20.0], [2.0, 3.0]], 1.0),
        # 3-param jerk (Taylor)
        ("jerk3p_seg32_nb64", "jerk_3p", "taylor", 32, 64, [[-0.05, 0.05], [-100.0, 100.0], [100.0, 105.0]], 1.0),
        ("jerk3p_seg64_nb64", "jerk_3p", "taylor", 64, 64, [[-0.1, 0.1], [-150.0, 150.0], [100.0, 105.0]], 1.0),
        ("jerk3p_seg128_nb64", "jerk_3p", "taylor", 128, 64, [[-0.15, 0.15], [-300.0, 300.0], [140.0, 145.0]], 0.5),
        ("jerk3p_seg128_nb256", "jerk_3p", "taylor", 128, 256, [[-0.15, 0.15], [-300.0, 300.0], [35.0, 38.0]], 0.5),
        ("jerk3p_seg256_nb64", "jerk_3p", "taylor", 256, 64, [[-0.1, 0.1], [-200.0, 200.0], [100.0, 105.0]], 1.0),
        ("jerk3p_seg64_nb1024", "jerk_3p", "taylor", 64, 1024, [[-0.02, 0.02], [-20.0, 20.0], [2.0, 3.0]], 1.0),
        # 4-param circular orbit (Taylor basis with circular_param_limits)
        ("circ4p_seg64_nb64", "circular_4p", "circular", 64, 64, None, 1.0),
        ("circ4p_seg128_nb64", "circular_4p", "circular", 128, 64, None, 1.0),
        ("circ4p_seg128_nb256", "circular_4p", "circular", 128, 256, None, 1.0),
    ]

    for pid, cat, basis, nseg, nb, plims, eta in real_specs:
        try:
            plan_basis = basis
            if basis == "circular":
                t_obs = nsamps * tsamp
                f_lo, f_hi = (35.0, 38.0) if nb >= 256 else (140.0, 145.0)
                c_lims = configs.circular_param_limits(
                    f_lo,
                    f_hi,
                    poly_order=4,
                    p_orb_min=3.0 * t_obs,
                    m_c_max=1.4,
                    m_p_min=1.4,
                )
                plims_use = c_lims
                plan_basis = "taylor"
            else:
                plims_use = plims
            cfg = configs.FFASearchConfig(
                nsamps=nsamps,
                tsamp=tsamp,
                nbins=nb,
                eta=eta,
                param_limits=plims_use,
                nsegments=nseg,
            )
            plan = plans.FFAPlanTime(cfg)
            bp = np.asarray(plan.get_branching_pattern(plan_basis), dtype=np.float32)
            patterns.append(
                _entry(
                    pid,
                    bp,
                    cat,
                    nseg,
                    nb,
                    source_tag,
                    {
                        "poly_basis": basis,
                        "poly_order": len(plims_use) - 1,
                        "eta": eta,
                        "nsamps": nsamps,
                        "tsamp": tsamp,
                    },
                )
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            print(f"[warn] Skipping {pid}: {exc}", file=sys.stderr)

    # 3. Multi-region chained EPRegionPlanner sequence (2-param / 3-param frequency ladder)
    try:
        ep_cfg = configs.EPSearchConfig(
            nsamps=1 << 24,
            tsamp=64e-6,
            freq_range=(20.0, 200.0),
            eta=1.0,
            nsegments=128,
            prune_poly_order=3,
            acc_max=200.0,
            jerk_max=0.1,
        )
        regions = plans.generate_ffa_regions(ep_cfg)
        for r_idx, reg in enumerate(regions):
            plan = plans.FFAPlanTime(reg)
            bp = np.asarray(plan.get_branching_pattern("taylor"), dtype=np.float32)
            patterns.append(
                _entry(
                    f"ep_chain_r{r_idx:02d}_nb{reg.nbins}",
                    bp,
                    "chained_ep",
                    reg.nsegments,
                    reg.nbins,
                    source_tag,
                    {
                        "chain_id": "ep_3p_chain",
                        "region_idx": r_idx,
                        "poly_order": 3,
                        "eta": float(reg.eta),
                    },
                )
            )
    except (RuntimeError, ValueError, TypeError) as exc:
        print(f"[warn] Could not export EPRegionPlanner chain via EPSearchConfig ({exc}); building multi-region frequency ladder directly.", file=sys.stderr)
        # Fallback: exact multi-nbins frequency ladder matching loki's octave regions
        ladder = [
            (0, 256, [[-0.1, 0.1], [-200.0, 200.0], [20.0, 40.0]]),
            (1, 128, [[-0.1, 0.1], [-200.0, 200.0], [40.0, 80.0]]),
            (2, 64, [[-0.1, 0.1], [-200.0, 200.0], [80.0, 160.0]]),
            (3, 32, [[-0.1, 0.1], [-200.0, 200.0], [160.0, 320.0]]),
        ]
        for r_idx, nb, plims in ladder:
            cfg = configs.FFASearchConfig(
                nsamps=1 << 24,
                tsamp=64e-6,
                nbins=nb,
                eta=1.0,
                param_limits=plims,
                nsegments=128,
            )
            plan = plans.FFAPlanTime(cfg)
            bp = np.asarray(plan.get_branching_pattern("taylor"), dtype=np.float32)
            patterns.append(
                _entry(
                    f"ep_chain_r{r_idx:02d}_nb{nb}",
                    bp,
                    "chained_ep",
                    128,
                    nb,
                    source_tag,
                    {
                        "chain_id": "ep_3p_chain",
                        "region_idx": r_idx,
                        "poly_order": 3,
                        "eta": 1.0,
                        "freq_range": plims[-1],
                    },
                )
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "source": source_tag,
        "count": len(patterns),
        "patterns": patterns,
    }
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {len(patterns)} branching patterns to {args.out}")


if __name__ == "__main__":
    main()
