#!/usr/bin/env python3
"""Benchmark matrix of dts_arena: solvers, score modes, other domains, loki parity.

  A  every solver on production, short, chained and adversarial trees
  B  score modes on seven pulse shapes (CUDA descent, prod_127)
  C  gaussian_1d against its exact optimum, and the additive CW 2F statistic
  D  scripts/verify_against_loki.py on the CPU and on CUDA

Every schedule is graded on fresh trials, at its own Pd and again after a common
shift to Pd = min_pd. All arms of one seed share the grading trials.

Jobs run in three stages: CUDA timings one at a time, CPU timings on 4 threads
each, then the untimed rest side by side on one thread each. A finished job is
kept in <outdir>/jobs and is not repeated, so an interrupted run continues where
it stopped. The summary goes to <outdir>/bench_summary.json and its tables to
<outdir>/tables.md; --update-docs copies the tables into a Markdown file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import _loki
import numpy as np

sys.path.insert(0, str(_loki.DTS_ROOT / "python"))

import dts
from dts import arena, branching, ep_wallclock, morphologies

MIN_PD = 0.10
SEED0 = 7139
EVAL_SEED = 0xBE7C0000
HEURISTICS = ("bound", "trials", "constant_load")
FAST_SOLVERS = ("descent", "descent_free", "dp1d", "markov", "determine", *HEURISTICS)
GRID_SOLVERS = ("shared", "robust", "improved", "improved_cal")
SOLVERS = (*FAST_SOLVERS, *GRID_SOLVERS, "legacy")
SCORERS = (
    "boxcar_glrt",
    "double_boxcar_glrt",
    "boxcar_wlse_oup4",
    "oup4-0.78",
    "tuned-0.78",
    "boxcar_wlse_ush6",
)
# CW arms: (label, requested trials, probability bins) of the grid DP.
CW_GRID = (
    ("improved 1024/30", 1024, 30),
    ("improved 4096/40", 4096, 40),
    ("improved 4096/44", 4096, 44),
    ("improved 16384/40", 16384, 40),
)


@dataclass(frozen=True)
class Mode:
    """Size of a run."""

    name: str
    seeds: int
    n_h0: int
    n_h1: int
    n_shape: int  # signal trials per pulse shape
    timing_seeds: int  # seeds of the exclusive timings


MODES = {
    "quick": Mode("quick", 2, 1 << 16, 1 << 16, 1 << 14, 1),
    "full": Mode("full", 8, 1 << 19, 1 << 18, 1 << 17, 2),
}


@dataclass
class Job:
    kind: str
    params: dict[str, Any]
    seeds: list[int]
    stage: str = "pool"  # "cuda", "cpu" or "pool"
    gb: float = 1.0  # expected resident memory
    cost: float = 1.0  # rough seconds, for the order and the estimate
    ident: str = field(default="", init=False)

    def __post_init__(self) -> None:
        tag = json.dumps([self.kind, self.params, self.seeds, self.stage], sort_keys=True)
        self.ident = f"{self.kind}_{hashlib.sha256(tag.encode()).hexdigest()[:16]}"


# ---------------------------------------------------------------------------
# Work of one job
# ---------------------------------------------------------------------------


def tree(name: str) -> np.ndarray:
    synthetic: dict[str, Callable[[], np.ndarray]] = {
        "early_burst_127": branching.early_burst,
        "late_burst_127": branching.late_burst,
        "cw_89_stage": branching.cw_89_stage,
    }
    return synthetic[name]() if name in synthetic else branching.get_pattern(name)


def make_engine(
    pattern: str,
    nbins: int,
    snr_final: float,
    exec_mode: str,
    nthreads: int = 1,
    arm: str = "boxcar_glrt",
    seed: int = SEED0,
    **kw: Any,
) -> dts.BankEngine:
    spec = arena.SCORE_ARMS[arm]
    prob = dts.ThresholdProblem()
    prob.branching_pattern = tree(pattern)
    prob.nbins = nbins
    prob.snr_final = snr_final
    prob.min_pd = MIN_PD
    prob.ref_ducy = 0.10
    prob.ducy_max = 0.3
    prob.wtsp = 1.5
    prob.w_terminal = 1.0
    prob.seed = seed
    for key, value in kw.items():
        setattr(prob, key, value)
    prob.score_mode = spec.score_mode
    prob.wlse_tau_scale = spec.tau_scale
    if spec.weights is not None:
        prob.wlse_priors = morphologies.load_wlse_weights(
            nbins,
            snr_final,
            spec.weights,
            widths=list(dts.generate_box_widths(nbins, prob.ducy_max, prob.wtsp)),
        )
    cfg = dts.BankConfig()
    cfg.exec = exec_mode
    cfg.nthreads = nthreads
    return dts.BankEngine(prob, cfg)


def judge_exec() -> str:
    return "cuda" if dts.cuda_available() else "cpu"


def grade(judge: dts.BankEngine, res: dict[str, Any], seed: int, mode: Mode) -> dict[str, Any]:
    """Fresh C and Pd of a solver result, as solved and shifted to MIN_PD."""
    thr = np.asarray(res["thresholds"], dtype=np.float32)
    row: dict[str, Any] = {
        "seed": seed,
        "status": "ok" if thr.size else "no_path",
        "solve_ms": float(res["telemetry"]["solve_ms"]),
    }
    if not thr.size:
        return row
    base = EVAL_SEED + 16 * (seed - SEED0)
    raw = judge.evaluate(thr, n_h0=mode.n_h0, n_h1=mode.n_h1, seed=base)
    pin = judge.pin_to_target(thr, MIN_PD, cal_trials=mode.n_h1, seed=base + 1)
    eq = judge.evaluate(pin, n_h0=mode.n_h0, n_h1=mode.n_h1, seed=base)
    return row | {
        "claimed_c": float(res["claimed_c"]),
        "claimed_pd": float(res["claimed_pd"]),
        "real_c": float(raw["real_c"]),
        "real_pd": float(raw["real_pd"]),
        "real_pd_se": float(raw["real_pd_se"]),
        "peak_n": float(raw["peak_n"]),
        "eq_c": float(eq["real_c"]),
        "eq_pd": float(eq["real_pd"]),
    }


def solve(name: str, engine: dts.BankEngine, nthreads: int, quick: bool) -> dict[str, Any]:
    if name == "descent_free":
        name = "descent"  # the policy is part of the engine's problem
    if name == "dp1d" and engine.problem.score_mode != "gaussian_1d":
        cfg = dts.Dp1DConfig()
        cfg.transfer_to_max = True
        return dts.solve_dp1d(engine, cfg)
    return arena.run_single_solver(name, engine, nthreads=nthreads, quick=quick)


def run_solver(p: dict[str, Any], seeds: list[int], mode: Mode) -> Iterable[dict[str, Any]]:
    """Suites A and C (gaussian_1d): one solver at one point."""
    at = (p["pattern"], p["nbins"], p["snr_final"])
    policy = "free" if p["solver"] == "descent_free" else "pin"
    judge = make_engine(*at, judge_exec(), arm=p["arm"])
    for seed in seeds:
        eng = make_engine(
            *at, p["exec"], p["nthreads"], arm=p["arm"], seed=seed, pd_policy=policy
        )
        res = solve(p["solver"], eng, p["nthreads"], mode.name == "quick")
        yield grade(judge, res, seed, mode)


def run_cw(p: dict[str, Any], seeds: list[int], mode: Mode) -> Iterable[dict[str, Any]]:
    """Suite C, the additive CW 2F statistic."""
    at = ("cw_89_stage", 64, p["snr_final"])
    judge = make_engine(*at, judge_exec(), arm="cw_2f")
    for seed in seeds:
        eng = make_engine(*at, "cpu", 1, arm="cw_2f", seed=seed)
        if p["solver"].startswith("improved"):
            cfg = dts.GridConfig()
            cfg.ntrials = p["ntrials"]
            cfg.nprobs = p["nprobs"]
            res = dts.solve_improved(eng, cfg, False)
        else:
            res = solve(p["solver"], eng, 1, False)
        yield grade(judge, res, seed, mode)


def run_scorers(p: dict[str, Any], seeds: list[int], mode: Mode) -> Iterable[dict[str, Any]]:
    """Suite B: all score modes in one regime, relative to boxcar_glrt.

    With red noise, the schedules are designed for white noise and then shifted
    until they detect every shape as often in red noise as boxcar_glrt does in
    white noise.
    """
    nbins, snr = p["nbins"], p["snr_final"]
    kw = {k: p[k] for k in ("wtsp", "ref_ducy", "ducy_max")}
    shapes = morphologies.standard_7_morphologies(nbins, snr)
    for seed in seeds:
        base = EVAL_SEED + 16 * (seed - SEED0)
        ref: dict[str, Any] = {}
        for arm in SCORERS:
            eng = make_engine("prod_127", nbins, snr, "cuda", arm=arm, seed=seed, **kw)
            res = solve("descent", eng, 1, mode.name == "quick")
            thr = eng.pin_to_target(
                np.asarray(res["thresholds"], np.float32),
                MIN_PD,
                cal_trials=mode.n_h1,
                seed=base + 1,
            )
            ev = eng.evaluate(thr, n_h0=mode.n_h0, n_h1=mode.n_h1, seed=base)
            c = float(ev["real_c"])
            if not ref:
                ref = {
                    "c": c,
                    "pds": morphologies.shape_pds(eng, thr, shapes, mode.n_shape),
                    "scored": ev["stage_scored"],
                }
            row: dict[str, Any] = {"seed": seed, "arm": arm, "nwidths": len(eng.widths())}
            trial: dts.BankEngine = eng
            if p["alpha"] > 0.0:
                presets = morphologies.red_noise_presets(nbins, p["ducy_max"], p["wtsp"])
                alpha, q = next(v for v in presets.values() if v[0] == p["alpha"])
                trial = make_engine(
                    "prod_127",
                    nbins,
                    snr,
                    "cuda",
                    arm=arm,
                    seed=seed,
                    red_noise_alpha=alpha,
                    red_noise_q=q,
                    **kw,
                )
            match = morphologies.compute_call7_and_binder(
                trial,
                thr,
                ref["pds"],
                shapes,
                n_h0=mode.n_h0,
                n_h1=mode.n_shape,
                ref_c=ref["c"],
                noise_seed=base,
            )
            pds = match["unshifted_pds"]
            row |= {
                "c": c,
                "c_ratio": c / ref["c"],
                "call7_ratio": match["call7_over_c0"],
                "binder": match["binder"],
                "shape_pds": {s.name: float(x) for s, x in zip(shapes, pds, strict=True)},
            }
            if p["alpha"] == 0.0:
                worst, idx = morphologies.max_l_ratio(c, pds, ref["c"], ref["pds"])
                row |= {"max_l_ratio": worst, "max_l_shape": shapes[idx].name}
                try:
                    ep = ep_wallclock.predict_ep_wallclock_ratio(
                        ev["stage_scored"],
                        ref["scored"],
                        nbins=nbins,
                        nwidths=row["nwidths"],
                        cand_score_mode=arena.SCORE_ARMS[arm].score_mode,
                    )
                    row |= {
                        "ep_gpu": ep.gpu_total_rel_vs_ref,
                        "ep_cpu": ep.cpu_total_rel_vs_ref,
                    }
                except ValueError:  # no EP kernel timing for this score mode
                    row |= {"ep_gpu": None, "ep_cpu": None}
            yield row


KINDS = {"solver": run_solver, "cw": run_cw, "scorers": run_scorers}


def job_main(job: Job, mode: Mode, path: Path, stamp: str, cores: list[int]) -> None:
    if cores:
        os.sched_setaffinity(0, cores)
    if job.params.get("nthreads", 1) == 1:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
    rows = list(KINDS[job.kind](job.params, job.seeds, mode))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    out = asdict(job) | {"stamp": stamp, "rss_gb": rss, "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, default=float))
    tmp.replace(path)


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------


def suite_a_points(mode: Mode) -> list[tuple[str, int, float]]:
    if mode.name == "quick":
        return [
            ("prod_127", 64, 10.0),
            ("issue15_seg16", 32, 8.1),
            ("late_burst_127", 64, 6.0),
        ]
    points = [("prod_127", nb, snr) for nb in (64, 256, 1024) for snr in (7.5, 10.0)]
    points += [
        (f"issue15_seg{n}", nb, snr) for n in (8, 16, 32) for nb in (32, 64) for snr in (8.1, 10.0)
    ]
    points += [(r["id"], int(r["nbins"]), 10.0) for r in branching.get_chained_sequence()]
    points += [(f"{k}_burst_127", 64, snr) for k in ("early", "late") for snr in (6.0, 10.0)]
    return points


def grid_memory(solver: str, nbins: int) -> float:
    """Resident GB of a grid DP on a long tree: it stores the folds of every cell."""
    per_bin = {"improved": 0.045, "improved_cal": 0.045, "legacy": 0.33}.get(solver, 0.015)
    return 1.0 + per_bin * nbins


def suite_a(mode: Mode) -> list[Job]:
    seeds = [SEED0 + i for i in range(mode.seeds)]
    n = mode.timing_seeds
    cuda, cpu = {"exec": "cuda", "nthreads": 1}, {"exec": "cpu", "nthreads": 4}
    jobs = []
    for pattern, nbins, snr in suite_a_points(mode):
        long = len(tree(pattern)) > 64
        size = len(tree(pattern)) * nbins / 8128.0
        for solver in SOLVERS:
            p = {
                "suite": "A",
                "pattern": pattern,
                "nbins": nbins,
                "snr_final": snr,
                "solver": solver,
                "arm": "boxcar_glrt",
            }
            if solver in FAST_SOLVERS:
                jobs.append(Job("solver", p | cuda, seeds[:n], "cuda", 2.0, 3 * n * size))
                jobs.append(Job("solver", p | cpu, seeds[:n], "cpu", 4.0, 6 * n * size))
                jobs.append(Job("solver", p | cuda, seeds[n:], "pool", 2.0, 18 * size))
                continue
            # The grid DPs run on the host with either engine. Where their folds
            # take tens of GB, one seed on the CPU engine has to do.
            if (solver == "legacy" and nbins > 64) or (nbins > 256 and snr != 10.0):
                continue
            heavy = nbins > 256 or (solver == "legacy" and long and mode.name == "full")
            gb = grid_memory(solver, nbins) if long else 4.0
            cost = size * {"legacy": 1000.0, "robust": 70.0, "shared": 35.0}.get(solver, 58.0)
            if mode.name == "quick":
                gb, cost = 2.0, 0.03 * cost
            jobs.append(Job("solver", p | cpu, seeds[:1], "cpu", gb, 0.45 * cost))
            if not heavy:
                jobs += [Job("solver", p | cuda, [seed], "pool", gb, cost) for seed in seeds]
    return [j for j in jobs if j.seeds]


def suite_b_regimes(mode: Mode) -> list[dict[str, Any]]:
    base = {"snr_final": 10.0, "wtsp": 1.5, "ref_ducy": 0.10, "ducy_max": 0.3, "alpha": 0.0}
    if mode.name == "quick":
        return [base | {"nbins": 64}, base | {"nbins": 64, "alpha": 1.0}]
    out = [
        base | {"nbins": nb, "snr_final": snr, "wtsp": w}
        for w in (1.5, 1.2)
        for nb in (64, 256)
        for snr in (10.0, 7.5)
    ]
    extra: list[dict[str, float]] = [{"ref_ducy": 0.02}, {"ducy_max": 0.2}, {"ducy_max": 0.8}]
    extra += [{"alpha": 1.0}, {"alpha": 2.0}]
    return out + [base | {"nbins": nb} | x for x in extra for nb in (64, 256)]


def suite_b(mode: Mode) -> list[Job]:
    return [
        Job("scorers", {"suite": "B"} | r, [SEED0 + i], "pool", 3.0, 0.2 * r["nbins"])
        for r in suite_b_regimes(mode)
        for i in range(mode.seeds)
    ]


def suite_c(mode: Mode) -> list[Job]:
    seeds = [SEED0 + i for i in range(mode.seeds)]
    points = [("prod_127", 10.0), ("prod_127", 7.5), ("issue15_seg32", 8.1)]
    points += [(f"{k}_burst_127", snr) for k in ("early", "late") for snr in (6.0, 10.0)]
    snrs = (10.0, 7.5)
    if mode.name == "quick":
        points, snrs = [("late_burst_127", 6.0)], (10.0,)
    jobs = [
        Job(
            "solver",
            {
                "suite": "C",
                "pattern": pattern,
                "nbins": 64,
                "snr_final": snr,
                "solver": solver,
                "arm": "gaussian_1d",
                "exec": "cpu",
                "nthreads": 1,
            },
            seeds,
            "pool",
            2.0,
            30.0,
        )
        for pattern, snr in points
        for solver in ("descent", "dp1d")
    ]
    grid = CW_GRID[:2] if mode.name == "quick" else CW_GRID
    for snr in snrs:
        for label, nt, nprobs in grid:
            p = {"suite": "C", "snr_final": snr, "solver": label, "ntrials": nt, "nprobs": nprobs}
            jobs += [Job("cw", p, [s], "pool", 2.0, 0.006 * nt) for s in seeds]
        for solver in ("shared", "descent"):
            p = {"suite": "C", "snr_final": snr, "solver": solver}
            jobs += [Job("cw", p, [s], "pool", 2.0, 20.0) for s in seeds]
    return jobs


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


def run_stage(
    jobs: list[Job],
    slots: list[list[int]],
    mode: Mode,
    outdir: Path,
    stamp_for: Any,
    max_gb: float,
    max_gpu_jobs: int | None = None,
) -> int:
    """Run jobs on the core sets in ``slots``, within ``max_gb``. Returns the
    number of failures."""
    ctx = mp.get_context("spawn")
    todo = sorted(jobs, key=lambda j: -j.cost)
    free = list(slots)
    active: list[tuple[Any, Job, list[int]]] = []
    done = failed = 0
    t0 = time.monotonic()

    def uses_gpu(job: Job) -> bool:
        return job.kind == "scorers" or job.params.get("exec") == "cuda"

    while todo or active:
        used = sum(j.gb for _, j, _ in active)
        gpu_active = sum(1 for _, j, _ in active if uses_gpu(j))
        for job in list(todo):
            if not free:
                break
            if used + job.gb > max_gb and active:
                continue
            if max_gpu_jobs is not None and uses_gpu(job) and gpu_active >= max_gpu_jobs:
                continue
            cores = free.pop()
            path = outdir / "jobs" / f"{job.ident}.json"
            proc = ctx.Process(
                target=job_main, args=(job, mode, path, stamp_for(job), cores)
            )
            proc.start()
            todo.remove(job)
            active.append((proc, job, cores))
            used += job.gb
            if uses_gpu(job):
                gpu_active += 1
        time.sleep(0.05)
        for item in [a for a in active if not a[0].is_alive()]:
            proc, job, cores = item
            proc.join()
            active.remove(item)
            free.append(cores)
            done += 1
            if proc.exitcode != 0:
                failed += 1
                print(f"  FAILED ({proc.exitcode}): {job.params} {job.seeds}", flush=True)
            if done % 25 == 0 or not (todo or active):
                print(f"  {done}/{len(jobs)} jobs, {time.monotonic() - t0:.0f} s", flush=True)
    return failed


def core_sets(spec: str | None, njobs: int) -> tuple[list[list[int]], list[list[int]]]:
    """(one core per job, 4 cores per CPU timing); empty sets leave jobs unpinned."""
    if spec is None:
        return [[] for _ in range(njobs)], [[] for _ in range(max(njobs // 4, 1))]
    cores: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cores += range(int(lo), int(hi or lo) + 1)
    if len(cores) < 4:
        raise SystemExit("--cores needs at least 4 cores")
    return [[c] for c in cores[:njobs]], [cores[i : i + 4] for i in range(0, len(cores) - 3, 4)]


def load_rows(
    jobs: list[Job], outdir: Path, stamp_for: Any
) -> list[tuple[Job, dict[str, Any]]]:
    out = []
    for job in jobs:
        path = outdir / "jobs" / f"{job.ident}.json"
        if path.exists():
            data = json.loads(path.read_text())
            if data["stamp"] == stamp_for(job):
                out.append((job, data))
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def gmean(x: Iterable[float]) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(list(x), dtype=np.float64)))))


def rel_se(x: Iterable[float]) -> float | None:
    """Relative standard error of a geometric mean."""
    v = np.log(np.asarray(list(x), dtype=np.float64))
    return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None


def grade_columns(rows: list[dict[str, Any]], ref: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Statistics of one arm over its seeds; ratios are paired by seed."""
    ok = [r for r in rows if r["status"] == "ok"]
    out: dict[str, Any] = {"nseeds": len(rows), "no_path": len(rows) - len(ok)}
    if not ok:
        return out
    c = np.array([r["real_c"] for r in ok])
    pairs = [(r, ref[r["seed"]]) for r in ok if r["seed"] in ref]
    ratio = [a["eq_c"] / b["eq_c"] for a, b in pairs]
    cost = [a["real_c"] / a["real_pd"] / (b["real_c"] / b["real_pd"]) for a, b in pairs]
    pd = [r["real_pd"] for r in ok]
    return out | {
        "real_c": gmean(c),
        "real_c_cv": float(c.std(ddof=1) / c.mean()) if c.size > 1 else None,
        "real_pd_min": min(pd),
        "real_pd_max": max(pd),
        "pd_bias": float(np.mean([r["claimed_pd"] / r["real_pd"] - 1.0 for r in ok])),
        "misses": sum(r["real_pd"] < MIN_PD - 2.0 * r["real_pd_se"] for r in ok),
        "eq_c": gmean(r["eq_c"] for r in ok),
        "c_over_descent": gmean(ratio) if ratio else None,
        "c_over_descent_se": rel_se(ratio) if ratio else None,
        "cost_over_descent": gmean(cost) if cost else None,
        "peak_n": gmean(max(r["peak_n"], 1e-12) for r in ok),
    }


def known_profile_bound(pattern: str, nbins: int, snr_final: float) -> float:
    """Exact optimum when pulse shape and phase are known: a lower bound on C of
    every schedule."""
    eng = make_engine(pattern, nbins, snr_final, "cpu")
    scalar = make_engine(pattern, nbins, snr_final / eng.profile_s0(), "cpu", arm="gaussian_1d")
    return float(dts.solve_dp1d(scalar, dts.Dp1DConfig())["claimed_c"])


def summarize_a(done: list[tuple[Job, dict[str, Any]]], mode: Mode) -> dict[str, Any]:
    by: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = {}
    for job, data in done:
        p = job.params
        key = (p["pattern"], p["nbins"], p["snr_final"], p["solver"])
        by.setdefault(key, {}).setdefault(job.stage, []).extend(data["rows"])
    rows, bounds, parity = [], [], []
    for point in suite_a_points(mode):
        bounds.append(
            dict(zip(("pattern", "nbins", "snr_final"), point, strict=True))
            | {"c_known_profile": known_profile_bound(*point)}
        )
        ref_arm = by.get((*point, "descent"), {})
        ref = {r["seed"]: r for s in ("cuda", "pool") for r in ref_arm.get(s, [])}
        for solver in SOLVERS:
            arm = by.get((*point, solver), {})
            cuda = arm.get("cuda", []) + arm.get("pool", [])
            cpu = arm.get("cpu", [])
            if not (cuda or cpu):
                continue
            # The grid DPs run on the host: their one-thread time is taken from
            # the jobs that run side by side.
            timed = arm.get("cuda") or cuda
            rows.append(
                dict(zip(("pattern", "nbins", "snr_final"), point, strict=True))
                | {"solver": solver}
                | grade_columns(cuda or cpu, ref)
                | {
                    "cpu_ms": float(np.median([r["solve_ms"] for r in cpu])) if cpu else None,
                    "cuda_ms": float(np.median([r["solve_ms"] for r in timed])) if timed else None,
                    "cuda_ms_exclusive": bool(arm.get("cuda")),
                }
            )
            seeds = {r["seed"]: r for r in cuda if r["status"] == "ok"}
            parity += [
                {
                    "solver": solver,
                    "c": abs(r["eq_c"] / seeds[r["seed"]]["eq_c"] - 1.0),
                    "pd": abs(r["real_pd"] - seeds[r["seed"]]["real_pd"]),
                }
                for r in cpu
                if r["status"] == "ok" and r["seed"] in seeds
            ]
    backends = [
        {
            "solver": s,
            "pairs": len(x),
            "max_rel_c": max(r["c"] for r in x),
            "max_abs_pd": max(r["pd"] for r in x),
        }
        for s in SOLVERS
        if (x := [r for r in parity if r["solver"] == s])
    ]
    return {"rows": rows, "bounds": bounds, "cpu_vs_cuda": backends}


def summarize_b(done: list[tuple[Job, dict[str, Any]]], mode: Mode) -> dict[str, Any]:
    out = []
    for regime in suite_b_regimes(mode):
        rows = [
            r
            for job, data in done
            if {k: job.params[k] for k in regime} == regime
            for r in data["rows"]
        ]
        base = {r["seed"]: r for r in rows if r["arm"] == SCORERS[0]}
        for arm in SCORERS:
            mine = [r for r in rows if r["arm"] == arm]
            if not mine:
                continue
            c7 = [r["call7_ratio"] for r in mine]
            binder, hits = Counter(r["binder"] for r in mine).most_common(1)[0]
            row = regime | {
                "arm": arm,
                "nwidths": mine[0]["nwidths"],
                "nseeds": len(mine),
                "c": gmean(r["c"] for r in mine),
                "c_ratio": gmean(r["c_ratio"] for r in mine),
                "c_ratio_se": rel_se(r["c_ratio"] for r in mine),
                "call7_ratio": gmean(c7),
                "call7_ratio_se": rel_se(c7),
                "binder": binder,
                "binder_seeds": hits,
                "shape_pds": {
                    s: float(np.mean([r["shape_pds"][s] for r in mine]))
                    for s in mine[0]["shape_pds"]
                },
            }
            if regime["alpha"] > 0.0:
                row["call7_over_red_glrt"] = gmean(
                    r["call7_ratio"] / base[r["seed"]]["call7_ratio"] for r in mine
                )
            else:
                row["max_l_ratio"] = gmean(r["max_l_ratio"] for r in mine)
                for k in ("ep_gpu", "ep_cpu"):
                    row[k] = None if mine[0][k] is None else gmean(r[k] for r in mine)
            out.append(row)
    return {"rows": out}


def summarize_c(done: list[tuple[Job, dict[str, Any]]]) -> dict[str, Any]:
    scalar: dict[tuple[str, float], dict[str, list[dict[str, Any]]]] = {}
    cw: dict[float, dict[str, list[dict[str, Any]]]] = {}
    ms: dict[tuple[float, str], list[float]] = {}
    for job, data in done:
        p = job.params
        group = (
            scalar.setdefault((p["pattern"], p["snr_final"]), {})
            if job.kind == "solver"
            else cw.setdefault(p["snr_final"], {})
        )
        group.setdefault(p["solver"], []).extend(data["rows"])
    g_rows = []
    for (pattern, snr), arms in scalar.items():
        exact = arms["dp1d"][0]["claimed_c"]
        row: dict[str, Any] = {"pattern": pattern, "snr_final": snr, "c_exact": exact}
        for solver, rows in arms.items():
            ratio = [r["eq_c"] / exact for r in rows]
            row |= {
                f"{solver}_ratio": gmean(ratio),
                f"{solver}_ratio_se": rel_se(ratio),
                f"{solver}_pd_min": min(r["real_pd"] for r in rows),
                f"{solver}_pd_max": max(r["real_pd"] for r in rows),
            }
        paired = {r["seed"]: r["eq_c"] for r in arms["dp1d"]}
        ratio = [r["eq_c"] / paired[r["seed"]] for r in arms["descent"]]
        row |= {"paired_ratio": gmean(ratio), "paired_ratio_se": rel_se(ratio)}
        g_rows.append(row)
    cw_rows = []
    for snr, arms in cw.items():
        ref = {r["seed"]: r for r in arms.get("descent", [])}
        for solver, rows in arms.items():
            ms[snr, solver] = [r["solve_ms"] for r in rows]
            nprobs = next((n for label, _, n in CW_GRID if label == solver), None)
            edge = None
            if nprobs is not None:
                probs = np.geomspace(dts.GridConfig().prob_min, 1.0, nprobs)
                edge = float(probs[probs >= MIN_PD - 1e-9][0] / MIN_PD - 1.0)
            cw_rows.append(
                {"snr_final": snr, "solver": solver}
                | grade_columns(rows, ref)
                | {"bin_edge_margin": edge, "cpu1_ms": float(np.median(ms[snr, solver]))}
            )
    return {"gaussian_1d": g_rows, "cw_2f": cw_rows}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def num(x: float | None, spec: str = ".3f") -> str:
    return "–" if x is None else format(x, spec)


def big(x: float | None) -> str:
    if x is None:
        return "–"
    return f"{x:.3g}" if x < 0.1 else f"{x:.2f}" if x < 1000 else f"{x:,.0f}"


def msec(x: float | None) -> str:
    return "–" if x is None else f"{x:.1f}" if x < 10 else f"{x:,.0f}"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:+.1f}%"


def pm(x: float | None, se: float | None, *, is_ref: bool = False) -> str:
    if x is None:
        return "–"
    if is_ref:
        return "1"
    return f"{x:.3f}" if se is None else f"{x:.3f} ± {x * se:.3f}"


TEXT_COLUMNS = ("Item", "Value", "Pattern", "Solver", "Regime", "Score mode", "Backend", "Case")
TEXT_COLUMNS += ("RNG", "Schedules", "Binder (seeds)")


def table(head: list[str], rows: Iterable[list[str]]) -> str:
    align = [":--" if h in TEXT_COLUMNS else "--:" for h in head]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, align, *rows])


SOLVER_NAMES = {
    "descent": "`descent` pin",
    "descent_free": "`descent` free",
    "determine": "`determine_scheme`",
    "dp1d": "`dp1d` transferred",
    "improved_cal": "`improved` + calibrate",
}


def solver_name(s: str) -> str:
    return SOLVER_NAMES.get(s, f"`{s}`")


def table_a(rows: list[dict[str, Any]]) -> str:
    head = ["Pattern", "Bins", "S/N", "Solver", "Seeds", "Real C", "CV", "Real Pd"]
    head += ["Pd bias", "C/C_descent", "L/L_descent", "max n_s", "CPU ms", "CUDA ms"]
    out = []
    for r in rows:
        at = [f"`{r['pattern']}`", str(r["nbins"]), num(r["snr_final"], ".1f")]
        at += [solver_name(r["solver"]), str(r["nseeds"])]
        ms = [msec(r["cpu_ms"]), msec(r["cuda_ms"])]
        if "real_c" not in r:
            out.append([*at, "no path", *["–"] * 6, *ms])
            continue
        if r["no_path"]:
            at[-1] += f" ({r['no_path']} no path)"
        out.append(
            [
                *at,
                big(r["real_c"]),
                "–" if r["real_c_cv"] is None else f"{100 * r['real_c_cv']:.1f}%",
                f"{r['real_pd_min']:.3f}–{r['real_pd_max']:.3f}",
                pct(r["pd_bias"]),
                pm(
                    r["c_over_descent"],
                    r["c_over_descent_se"],
                    is_ref=(r["solver"] == "descent"),
                ),
                num(r["cost_over_descent"]),
                big(r["peak_n"]),
                *ms,
            ]
        )
    return table(head, out)


def regime_name(r: dict[str, Any]) -> list[str]:
    note = f"wtsp {r['wtsp']}"
    if r["ref_ducy"] != 0.10:
        note += f", ref_ducy {r['ref_ducy']}"
    if r["ducy_max"] != 0.3:
        note += f", ducy_max {r['ducy_max']}"
    return [str(r["nbins"]), num(r["snr_final"], ".1f"), note, str(r["nwidths"])]


def make_tables(s: dict[str, Any]) -> dict[str, str]:
    t: dict[str, str] = {}
    prov = s["provenance"]
    t["provenance"] = table(
        ["Item", "Value"], [[k.replace("_", " "), str(v)] for k, v in prov.items()]
    )
    suites = s["suites"]
    if "A" in suites:
        a = suites["A"]
        groups = {
            "A-prod": lambda n: n.startswith("prod"),
            "A-short": lambda n: n.startswith("issue15"),
            "A-chain": lambda n: n.startswith("ep_chain"),
            "A-burst": lambda n: "burst" in n,
        }
        for name, want in groups.items():
            rows = [r for r in a["rows"] if want(r["pattern"])]
            if rows:
                t[name] = table_a(rows)
        c_eq = {
            (r["pattern"], r["nbins"], r["snr_final"]): r.get("eq_c")
            for r in a["rows"]
            if r["solver"] == "descent"
        }
        t["A-bounds"] = table(
            ["Pattern", "Bins", "S/N", "Known-profile bound", "`descent` C at Pd 0.1", "Ratio"],
            [
                [
                    f"`{b['pattern']}`",
                    str(b["nbins"]),
                    num(b["snr_final"], ".1f"),
                    big(b["c_known_profile"]),
                    big(c),
                    num(c / b["c_known_profile"], ".2f"),
                ]
                for b in a["bounds"]
                if (c := c_eq.get((b["pattern"], b["nbins"], b["snr_final"])))
            ],
        )
        t["A-backends"] = table(
            ["Solver", "Pairs", "Largest C difference", "Largest Pd difference"],
            [
                [
                    solver_name(r["solver"]),
                    str(r["pairs"]),
                    f"{100 * r['max_rel_c']:.2f}%",
                    f"{r['max_abs_pd']:.4f}",
                ]
                for r in a["cpu_vs_cuda"]
            ],
        )
    if "B" in suites:
        rows = suites["B"]["rows"]
        white = [r for r in rows if r["alpha"] == 0.0]
        red = [r for r in rows if r["alpha"] > 0.0]
        head = ["Bins", "S/N", "Regime", "K", "Score mode"]
        t["B-work"] = table(
            [*head, "C/C0", "Call7/C0", "Binder (seeds)", "maxL/L0", "EP GPU", "EP CPU"],
            [
                [
                    *regime_name(r),
                    f"`{r['arm']}`",
                    pm(r["c_ratio"], r["c_ratio_se"], is_ref=(r["arm"] == "boxcar_glrt")),
                    pm(
                        r["call7_ratio"],
                        r["call7_ratio_se"],
                        is_ref=(r["arm"] == "boxcar_glrt"),
                    ),
                    f"{r['binder']} ({r['binder_seeds']}/{r['nseeds']})",
                    num(r["max_l_ratio"]),
                    num(r["ep_gpu"]),
                    num(r["ep_cpu"]),
                ]
                for r in white
            ],
        )
        if white:
            shapes = list(white[0]["shape_pds"])
            t["B-shapes"] = table(
                [*head, *shapes],
                [
                    [
                        *regime_name(r),
                        f"`{r['arm']}`",
                        *(f"{r['shape_pds'][k]:.3f}" for k in shapes),
                    ]
                    for r in white
                ],
            )
        if red:
            t["B-red"] = table(
                ["Bins", "S/N", "alpha", "Score mode", "ref10 Pd before the shift"]
                + ["Call7 / white GLRT", "Call7 / red GLRT", "Binder (seeds)"],
                [
                    [
                        str(r["nbins"]),
                        num(r["snr_final"], ".1f"),
                        num(r["alpha"], ".0f"),
                        f"`{r['arm']}`",
                        num(r["shape_pds"]["ref10"]),
                        big(r["call7_ratio"]),
                        num(r["call7_over_red_glrt"]),
                        f"{r['binder']} ({r['binder_seeds']}/{r['nseeds']})",
                    ]
                    for r in red
                ],
            )
    if "C" in suites:
        t["C-gaussian"] = table(
            ["Pattern", "S/N", "Exact C*", "`dp1d` C/C*", "`descent` C/C*"]
            + ["`descent` / `dp1d`, same trials", "`descent` Pd"],
            [
                [
                    f"`{r['pattern']}`",
                    num(r["snr_final"], ".1f"),
                    big(r["c_exact"]),
                    pm(r["dp1d_ratio"], r["dp1d_ratio_se"]),
                    pm(r["descent_ratio"], r["descent_ratio_se"]),
                    pm(r["paired_ratio"], r["paired_ratio_se"]),
                    f"{r['descent_pd_min']:.3f}–{r['descent_pd_max']:.3f}",
                ]
                for r in suites["C"]["gaussian_1d"]
            ],
        )
        t["C-cw"] = table(
            ["S/N", "Solver", "Bin edge above 0.1", "Real C", "Real Pd", "Pd bias"]
            + ["Misses", "C/C_descent", "CPU ms (1 thread)"],
            [
                [
                    num(r["snr_final"], ".1f"),
                    f"`{r['solver']}`",
                    "–" if r["bin_edge_margin"] is None else f"{100 * r['bin_edge_margin']:+.2f}%",
                    big(r["real_c"]),
                    f"{r['real_pd_min']:.3f}–{r['real_pd_max']:.3f}",
                    pct(r["pd_bias"]),
                    f"{r['misses']}/{r['nseeds']}",
                    pm(
                        r["c_over_descent"],
                        r["c_over_descent_se"],
                        is_ref=(r["solver"] == "descent"),
                    ),
                    msec(r["cpu1_ms"]),
                ]
                for r in suites["C"]["cw_2f"]
            ],
        )
    if "D" in suites:
        rows = suites["D"]["rows"]
        cases = [r for r in rows if r["check"] == "descent"]
        t["D-descent"] = table(
            ["Backend", "Case", "RNG", "Seeds", "C arena", "C loki", "Pd arena", "Pd loki"]
            + ["C/Pd ratio", "ms arena", "ms loki", "Schedules"],
            [
                [
                    r["exec"].upper(),
                    r["case"],
                    f"`{r['rng']}`",
                    str(r["nseeds"]),
                    big(r["c"]),
                    big(r["c_loki"]),
                    num(r["pd"], ".4f"),
                    num(r["pd_loki"], ".4f"),
                    num(r["cost_ratio"]),
                    msec(r["solve_ms"]),
                    msec(r["solve_ms_loki"]),
                    "identical" if r["max_threshold_diff"] == 0.0 else "own random numbers",
                ]
                for r in cases
            ],
        )
        ev = [r for r in rows if r["check"] == "evaluate"]
        t["D-evaluate"] = table(
            ["Backend", "Bins", "S/N", "Score mode", "C arena", "C loki", "Pd arena", "Pd loki"],
            [
                [
                    r["exec"].upper(),
                    str(r["nbins"]),
                    num(r["snr_final"], ".1f"),
                    f"`{r['score_mode']}`",
                    big(r["c"]),
                    big(r["c_loki"]),
                    num(r["pd"], ".4f"),
                    num(r["pd_loki"], ".4f"),
                ]
                for r in ev
            ],
        )
        t["D-scores"] = table(
            ["Backend", "Bins", "Boxcar GLRT", "Double boxcar", "Simulated scores, 4 modes"],
            [
                [
                    r["exec"].upper(),
                    str(r["nbins"]),
                    f"{r['max_diff_glrt']:.1e}",
                    f"{r['max_diff_double']:.1e}",
                    f"{r['max_diff_simulated']:.1e}",
                ]
                for r in rows
                if r["check"] == "scores"
            ],
        )
    return t


def update_docs(path: Path, tables: dict[str, str]) -> None:
    """Replace the blocks between <!-- bench:NAME --> and <!-- /bench -->."""

    def fill(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in tables:
            raise SystemExit(f"{path.name} wants table '{name}', which this run does not have")
        return f"<!-- bench:{name} -->\n{tables[name]}\n<!-- /bench -->"

    text = path.read_text(encoding="utf-8")
    new = re.sub(r"<!-- bench:([\w-]+) -->\n.*?<!-- /bench -->", fill, text, flags=re.DOTALL)
    path.write_text(new, encoding="utf-8")


# ---------------------------------------------------------------------------


def _output(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _version(cmd: list[str], pattern: str) -> str:
    m = re.search(pattern, _output(cmd))
    return m.group(1) if m else "unknown"


def provenance(mode: Mode) -> dict[str, Any]:
    root = str(_loki.DTS_ROOT)
    cpu = platform.processor() or platform.machine()
    cxx_raw = _output([os.environ.get("CXX", "g++"), "--version"]).splitlines()
    cxx_line = cxx_raw[0] if cxx_raw else "unknown"
    m_ver = re.search(r"(\d+\.\d+\.\d+)", cxx_line)
    if "clang" in cxx_line.lower():
        compiler = f"Clang {m_ver.group(1)}" if m_ver else "Clang"
    else:
        compiler = f"GCC {m_ver.group(1)}" if m_ver else cxx_line
    info = Path("/proc/cpuinfo")
    if info.exists():
        m = re.search(r"model name\s*:\s*(.+)", info.read_text())
        cpu = m.group(1) if m else cpu
    dirty = _output(
        ["git", "-C", root, "status", "--porcelain", "--", "src", "include", "python", "scripts", "data"]
    )
    # nvidia-smi lists every device: take the visible one.
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    query = ["nvidia-smi", "-i", gpu_id, "--format=csv,noheader"]
    return {
        "mode": f"--{mode.name}",
        "date": date.today().isoformat(),
        "GPU": _output([*query, "--query-gpu=name"]) or "none",
        "driver": _output([*query, "--query-gpu=driver_version"]) or "none",
        "CUDA": _version(["nvcc", "--version"], r"V([\d.]+)"),
        "CPU": cpu,
        "compiler": compiler,
        "dts_arena_commit": _output(["git", "-C", root, "rev-parse", "--short", "HEAD"])
        + (" (modified)" if dirty else ""),
        "seeds": mode.seeds,
        "fresh_trials": f"{mode.n_h0} noise, {mode.n_h1} signal",
    }


def parity_file(outdir: Path, exec_mode: str, stamp: str) -> Path:
    return outdir / f"parity_{exec_mode}_{stamp}.json"


def run_suite_d(args: argparse.Namespace, outdir: Path, stamp: str, quick: bool) -> int:
    script = Path(__file__).with_name("verify_against_loki.py")
    failed = 0
    for exec_mode in ("cpu", "cuda") if dts.cuda_available() else ("cpu",):
        out = parity_file(outdir, exec_mode, stamp)
        if out.exists():
            continue
        cmd = [sys.executable, str(script), "--exec", exec_mode, "--nthreads", "4"]
        cmd += ["--loki-root", str(args.loki_root), "--json", str(out)]
        if quick:
            cmd += ["--checks", "scores"]
        with (outdir / f"parity_{exec_mode}.log").open("w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        print(f"  parity on {exec_mode}: {'passed' if code == 0 else f'FAILED, see {log.name}'}")
        failed += code != 0
    return failed


def _file_hash(paths: Iterable[Path], extra: bytes = b"") -> str:
    h = hashlib.sha256(extra)
    for p in sorted(paths):
        if p.exists():
            h.update(p.name.encode())
            h.update(b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def make_stamp_fn(mode: Mode) -> tuple[Any, str]:
    """Build per-job cache stamps covering both `_dts` and Python/data inputs."""
    root = _loki.DTS_ROOT
    library = Path(sys.modules["dts._dts"].__file__ or "")
    py_dir = root / "python" / "dts"
    data_files = [
        root / "data" / "branching_catalog.json",
        root / "data" / "wlse_weights.json",
    ]
    common = [library, Path(__file__), py_dir / "branching.py", *data_files]
    mode_bytes = repr(mode).encode()

    cache: dict[tuple[str, str], str] = {}

    def stamp_for(job: Job) -> str:
        solver = str(job.params.get("solver", ""))
        key = (job.kind, solver)
        if key not in cache:
            deps = list(common)
            if job.kind == "scorers":
                deps += [
                    py_dir / "arena.py",
                    py_dir / "morphologies.py",
                    py_dir / "ep_wallclock.py",
                ]
            elif solver == "markov":
                deps.append(py_dir / "markov.py")
            elif solver in ("bound", "trials", "constant_load"):
                deps.append(py_dir / "heuristics.py")
            cache[key] = _file_hash(deps, mode_bytes)
        return cache[key]

    suite_d_stamp = _file_hash(
        [library, Path(__file__).with_name("verify_against_loki.py"), Path(__file__).with_name("_loki.py")],
        mode_bytes,
    )
    return stamp_for, suite_d_stamp


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true", help="2 seeds on a few points (default)")
    size.add_argument("--full", action="store_true", help="8 seeds on the whole matrix")
    parser.add_argument("--suites", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    parser.add_argument("--outdir", type=Path, help="default: results/<mode>")
    parser.add_argument("--jobs", type=int, default=8, help="processes of the untimed stage")
    parser.add_argument(
        "--gpu-jobs",
        type=int,
        default=1,
        help="concurrent GPU jobs in the untimed stage (default: 1)",
    )
    parser.add_argument("--cores", help="cores to pin to, such as 0-7")
    parser.add_argument("--max-gb", type=float, default=48.0, help="memory of all jobs together")
    parser.add_argument("--loki-root", type=Path, default=_loki.default_root())
    parser.add_argument("--dry-run", action="store_true", help="only estimate the run time")
    parser.add_argument("--report-only", action="store_true", help="summarize finished jobs")
    parser.add_argument("--update-docs", type=Path, help="Markdown file with bench: blocks")
    parser.add_argument(
        "--plots",
        type=Path,
        help="directory in which to write comparison figures via plot_benchmarks.py",
    )
    args = parser.parse_args()

    mode = MODES["full" if args.full else "quick"]
    outdir = args.outdir or _loki.DTS_ROOT / "results" / mode.name
    (outdir / "jobs").mkdir(parents=True, exist_ok=True)
    if not dts.cuda_available() and not args.report_only:
        raise SystemExit("The benchmark matrix needs a CUDA build")

    # Results of another build, Python/data revision, or run size are not reused.
    stamp_for, suite_d_stamp = make_stamp_fn(mode)
    builders = {"A": suite_a, "B": suite_b, "C": suite_c}
    jobs = {s: builders[s](mode) for s in args.suites if s in builders}

    failed = 0
    if not args.report_only:
        done = {j.ident for s in jobs for j, _ in load_rows(jobs[s], outdir, stamp_for)}
        todo = [j for s in jobs for j in jobs[s] if j.ident not in done]
        single, quad = core_sets(args.cores, args.jobs)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        t0 = time.monotonic()
        stages = (("cuda", single[:1], 1), ("cpu", quad, None), ("pool", single, args.gpu_jobs))
        total = sum(
            max(
                sum(j.cost for j in batch) / len(slots),
                sum(j.cost * j.gb for j in batch) / args.max_gb,
            )
            for stage, slots, _ in stages
            if (batch := [j for j in todo if j.stage == stage])
        )
        print(
            f"{len(todo)} jobs to run, {len(done)} finished before; "
            f"roughly {total / 60:.0f} min, plus the loki comparison",
            flush=True,
        )
        if args.dry_run:
            return 0
        for stage, slots, gpu_cap in stages:
            batch = [j for j in todo if j.stage == stage]
            print(f"stage {stage}: {len(batch)} jobs", flush=True)
            failed += run_stage(batch, slots, mode, outdir, stamp_for, args.max_gb, gpu_cap)
        if "D" in args.suites:
            failed += run_suite_d(args, outdir, suite_d_stamp, mode.name == "quick")
        print(f"finished in {(time.monotonic() - t0) / 60:.1f} min, {failed} failed", flush=True)

    summary: dict[str, Any] = {"provenance": provenance(mode), "suites": {}}
    finished = {s: load_rows(jobs[s], outdir, stamp_for) for s in jobs}
    missing = sum(len(jobs[s]) - len(finished[s]) for s in jobs)
    if missing:
        print(f"{missing} jobs have no result: the summary is partial")
    if finished.get("A"):
        summary["suites"]["A"] = summarize_a(finished["A"], mode)
    if finished.get("B"):
        summary["suites"]["B"] = summarize_b(finished["B"], mode)
    if finished.get("C"):
        summary["suites"]["C"] = summarize_c(finished["C"])
    parity = [p for e in ("cpu", "cuda") if (p := parity_file(outdir, e, suite_d_stamp)).exists()]
    if "D" in args.suites and parity:
        data = [json.loads(p.read_text()) for p in parity]
        summary["provenance"]["loki_commit"] = data[0]["loki_commit"]
        summary["suites"]["D"] = {"rows": [r for d in data for r in d["rows"]]}
    summary_path = outdir / "bench_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1))
    tables = make_tables(summary)
    text = "\n\n".join(f"## {name}\n\n{body}" for name, body in tables.items())
    (outdir / "tables.md").write_text(text + "\n", encoding="utf-8")
    print(f"wrote {summary_path} and tables.md")
    if args.update_docs is not None:
        update_docs(args.update_docs, tables)
    if args.plots is not None:
        plot_script = Path(__file__).with_name("plot_benchmarks.py")
        subprocess.run(
            [sys.executable, str(plot_script), "--summary", str(summary_path), "--outdir", str(args.plots)],
            check=True,
        )
    return 1 if failed or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
