# Benchmarks

Every comparator below is plotted directly from [data/bench_summary.json](../data/bench_summary.json) via [`scripts/plot_benchmarks.py`](../scripts/plot_benchmarks.py). The raw JSON carries every metric, seed spread, standard error, and parity row; running [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py) also writes full Markdown tables to `results/<mode>/tables.md`.

See [methods.md](methods.md) for the solvers, score modes, and evaluator, and [findings.md](findings.md) for the conclusions drawn from these runs.

## Setup

<!-- bench:provenance -->
| Item | Value |
| :-- | :-- |
| mode | --full |
| date | 2026-12-26 |
| GPU | NVIDIA RTX 6000 Ada Generation |
| driver | 550.54.14 |
| CUDA | 12.4.131 |
| CPU | AMD EPYC 9654 96-Core Processor |
| compiler | GCC 12.4.0 |
| dts arena commit | 73ecfd7 |
| seeds | 8 |
| fresh trials | 524288 noise, 262144 signal |
| loki commit | caf1fc5 |
<!-- /bench -->

Unless noted otherwise, the target is Pd 0.1 at the listed design S/N, every schedule is graded on the fresh trials above, and ratios compare schedules after a common shift to Pd 0.1 so a solver gains nothing by missing the target. A solve counts as missing the target when its delivered fresh-bank Pd falls more than two Monte Carlo standard errors below 0.1 (`< 0.0988` at 262,144 signal trials).

## Solvers

All pulsar runs use `boxcar_glrt`. CPU times are 4-thread solves; CUDA times are 1 host thread on an uncontended GPU for fast solvers, and pooled on the GPU for host-bound grid searches. Slow solvers use a reduced matrix (`legacy` up to 64 bins, 1 seed on long trees; grid searches at 1024 bins 1 seed at S/N 10 because `improved` takes ~47 GB there).

![Production 127-stage solver comparison](figures/solvers_prod_127.png)

![Solver comparison across adversarial, chained, and short patterns](figures/solvers_patterns.png)

- **`descent` hits the target in every solve and sits on the Pareto knee.** On `prod_127` it solves in 0.3–1.4 s on GPU; at equal Pd the grid searches cost 9–69% more (`shared` and `robust` are unbiased at 25–49% higher cost and 8–22× the CPU time).
- **Winner's curse drives `improved` and `legacy`.** On `prod_127`, `improved` claims Pd 17–26% too high and misses the target in 29/33 solves; `legacy` bias is 29–34%. Post-hoc `calibrate` removes the bias but finds no feasible path in 27/33 solves.
- **Simple rules pay heavily when branching varies.** `constant_load` is the strongest rule, yet still costs ~2× `descent` on `prod_127`, 1.2–1.4× on chained regions, 2.4–2.5× on short trees, and 21–43× on `late_burst_127`. `trials` and `bound` cost 2.6–13.8× on `prod_127` (with delivered Pd 0.20–0.49 under the boxcar maximum); `determine_scheme` costs 43–280×.
- **Yardsticks and bounds:** Transferred `dp1d` solves in 28–121 ms on GPU and stays within 2.5% of `descent` up to 256 bins (degrading to 2.04× at 1024 bins). In the recorded run, `markov` beat `descent` in 101/112 long-pattern solves (median 2.3% overall, 2.4% converged) while 3/112 diverged (1.4×, 1.6×, 3456×; tail-support filtering and monotonic restarts in `dts.markov` fix that failure mode). The known-profile 1D bound sits within 7% on short trees, ~2× on chained regions, and 160–1,100× below `descent` on `prod_127`.
- **Short trees and backend parity:** Below 32 stages, all search solvers collapse onto the `1 + B_0` floor (within 5% at equal Pd). CPU and CUDA `BankEngine` runs agree across all solvers (identical on `descent`, `dp1d`, and `markov` under `keyed_lut`; see `suites.A.cpu_vs_cuda` in the JSON).

## Score modes

All arms run `descent` (`pin`, Pd 0.1) on `prod_127` across 14 white-noise regimes (`N = 64, 256`; `S/N = 7.5, 10`; `wtsp = 1.5, 1.2`; narrow/wide duty-cycle sweeps) and 4 red-noise regimes. **EP GPU** and **EP CPU** are predicted search wall-clock ratios from the `dts.ep_wallclock` model, not measured end-to-end EP runs.

![Score modes, 7-morphology Call7, EP wall-clock model, and red noise](figures/scorers_wlse.png)

- **`tuned-0.78` is the only arm that wins on both `C/C0` and 7-shape `Call7` in every white-noise regime** (`C/C0` 0.68–0.86, `Call7/C0` 0.81–0.925), with `oup4-0.78` close behind.
- **`ush6` illustrates why design-pulse `C/C0` alone misleads.** It lowers `C/C0` at 256 bins (0.69–0.85) but starves the one-bin pulse (`del1`), making `Call7/C0 > 1` in 10/14 regimes (up to 1.22).
- **`double_boxcar_glrt` trades white-noise cost for double-peaked sensitivity.** It raises `C/C0` by 19–67% (and `Call7/C0` to 1.50–1.84) while lifting symmetric double-pulse (`dblS`) detection by 1.7–2.6×.
- **Wall-clock model takeback favors `N ≥ 256`.** Under the `dts.ep_wallclock` model, per-node `exp` cost takes back 7–9% of the WLSE node reduction at 64 bins vs. 2–3% at 256 bins.

### Residual red noise

Adding unwhitened power-law red noise (`α = 1` or `2`, panel d above) inflates `Call7` by 46–131× at `α = 1` and 1.7–4.5 × 10^5× at `α = 2`, while all score modes remain within a factor of 1.8 of each other. Whitening dominates scorer choice by orders of magnitude.

## Other domains and parity with loki

![Gaussian 1D, continuous waves 2F, and loki parity](figures/domains_and_parity.png)

- **Gaussian 1D vs. exact optimum:** On the 1D random walk where `dp1d` computes the exact global optimum `C*`, `descent` sits within 0.6% on short and late-burst trees, 3.2% on `prod_127` at S/N 10, and 8.2% at S/N 7.5.

### Continuous waves, 2F

On the 89-stage additive `2F` search (`cw_89_stage`), raising `improved` from 1,024 to 16,384 trials cuts winner's-curse Pd bias from 14–21% down to ~2% at 21× the solve time, while still costing 3–16% more than `descent` at equal Pd (and `shared` costs 16–45% more). Moving the geometric probability grid from 40 to 44 bins shifts the bin edge above 0.1 from +7.8% down to +0.35%, increasing target misses from 5/8 to 7/8 at S/N 7.5.

### Parity with loki

Verified against `loki` commit `caf1fc5` on both CPU and CUDA (full per-case rows in `suites.D.rows` of [data/bench_summary.json](../data/bench_summary.json)):

- **Scorers:** Exact match on CPU; max difference within `1.6e-5` on CUDA across `boxcar_glrt`, `double_boxcar_glrt`, `boxcar_wlse_oup4`, and `boxcar_wlse_ush6`.
- **Solved `descent` schedules:** Bit-identical schedules on CPU at 1.00× `loki` solve time (geometric mean across 6 cases). On CUDA, `philox` matches `loki` solve time at 1.02× (max 1.32×) with `C/Pd` within 1.4%; `keyed_lut` (CPU-identical draws) stays within 3.5% in `C/Pd` at 1.0–1.97× `loki` solve time.

## Reproduce

Needs a CUDA build for the full matrix, plus a local `loki` build for Suite D:

```bash
python3 scripts/run_benchmarks.py --quick
python3 scripts/run_benchmarks.py --full --dry-run
python3 scripts/run_benchmarks.py --full --plots docs/figures
python3 scripts/plot_benchmarks.py   # regenerate figures from data/bench_summary.json
```

All raw numbers and per-check parity rows are stored in [data/bench_summary.json](../data/bench_summary.json).
