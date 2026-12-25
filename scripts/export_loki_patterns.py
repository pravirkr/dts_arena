#!/usr/bin/env python3
"""Export branching patterns of a local loki build to data/branching_catalog.json.

dts_arena itself has no build or runtime dependency on loki. ``poly_order`` is
the number of search parameters, frequency included: 2 for acceleration, 3 for
jerk, 4 for circular orbits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import _loki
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


CHAIN_NSAMPS = 1 << 23
CHAIN_TSAMP = 64e-6


def _plan_ep_chain(libloki: Any) -> list[Any]:
    """Chunks of loki's EP region planner, by increasing frequency."""
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=CHAIN_NSAMPS,
        tsamp=CHAIN_TSAMP,
        nbins=32,
        eta=1.0,
        param_limits=[[-0.1, 0.1], [-200.0, 200.0], [20.0, 320.0]],
        ducy_max=0.3,
        wtsp=1.5,
        use_fourier=False,
        nthreads=4,
        region_growth_factor=2.0,
        nsegments=128,
        prune_poly_order=3,
    )
    planner = libloki.prune.EPRegionPlannerTime(
        cfg, min_pd=0.1, poly_basis="taylor", ref_ducy=0.1, n_runs=1, n_workers=1
    )
    return sorted(planner.chunk_cfgs, key=lambda c: c.nominal_f_start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--loki-root",
        type=Path,
        default=_loki.default_root(),
        help="Path to local loki repository.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "branching_catalog.json",
        help="Output catalog JSON path.",
    )
    args = parser.parse_args()

    libloki = _loki.load(args.loki_root)
    configs = libloki.configs
    plans = libloki.plans
    git_rev = str(libloki.git_commit)
    source_tag = f"loki@{git_rev[:7]}"

    b_mod = _load_branching_py(args.loki_root)
    patterns: list[dict] = []

    # 1. Frozen reference patterns of the benchmark scripts
    prod = np.asarray(b_mod.BRANCHING_PROD[:127], dtype=np.float32)
    patterns.append(
        _entry(
            "prod_127",
            prod,
            "prod",
            128,
            64,
            source_tag,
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
            source_tag,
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
            source_tag,
            {"notes": "BRANCHING_PROD[:32] prefix"},
        )
    )
    for nseg, arr in sorted(b_mod.BRANCHING_SHORT.items()):
        patterns.append(
            _entry(
                f"issue15_seg{nseg}",
                np.asarray(arr, dtype=np.float32),
                "issue15",
                nseg,
                32,
                source_tag,
                {"poly_order": 2, "eta": 1.0, "notes": f"BRANCHING_SHORT[{nseg}]"},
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
                        "poly_order": len(plims_use),
                        "eta": eta,
                        "nsamps": nsamps,
                        "tsamp": tsamp,
                    },
                )
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise SystemExit(f"Cannot export {pid}: {exc}") from exc

    # 3. The regions of one planned EP search over 20-320 Hz, slowest first.
    # Bin width and phase tolerance are the same in every region, so nbins and
    # eta double with the period.
    for r_idx, chunk in enumerate(_plan_ep_chain(libloki)):
        patterns.append(
            _entry(
                f"ep_chain_r{r_idx:02d}_nb{chunk.cfg.nbins}",
                np.asarray(chunk.branching_pattern, dtype=np.float32),
                "chained_ep",
                chunk.nsegments,
                chunk.cfg.nbins,
                source_tag,
                {
                    "chain_id": "ep_3p_chain",
                    "region_idx": r_idx,
                    "poly_basis": "taylor",
                    "poly_order": 3,
                    "eta": float(chunk.cfg.eta),
                    "nsamps": CHAIN_NSAMPS,
                    "tsamp": CHAIN_TSAMP,
                    "freq_range": [
                        float(chunk.nominal_f_start),
                        float(chunk.nominal_f_end),
                    ],
                },
            )
        )
    chain = [p["branching"] for p in patterns if p["category"] == "chained_ep"]
    if len(chain) != 4 or any(a == b for i, a in enumerate(chain) for b in chain[:i]):
        raise RuntimeError(f"Expected 4 distinct EP chain regions, got {len(chain)}")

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
