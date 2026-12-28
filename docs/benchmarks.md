# Benchmarks

Every comparator below is plotted directly from [data/bench_summary.json](../data/bench_summary.json) via [`scripts/plot_benchmarks.py`](../scripts/plot_benchmarks.py). The raw JSON carries every metric, seed spread, standard error, and parity row; running [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py) also writes full Markdown tables to `results/<mode>/tables.md`.

See [methods.md](methods.md) for the solvers, score modes, and evaluator, and [findings.md](findings.md) for the conclusions drawn from these runs.

## Setup

<!-- bench:provenance -->
| Item | Value |
| :-- | :-- |
| mode | --full |
| date | 2026-12-27 |
| GPU | NVIDIA RTX 6000 Ada Generation |
| driver | 550.54.14 |
| CUDA | 12.4.131 |
| CPU | AMD EPYC 9654 96-Core Processor |
| compiler | GCC 12.4.0 |
| dts arena commit | 4128c4d |
| seeds | 8 |
| fresh trials | 524288 noise, 262144 signal |
| loki commit | caf1fc5 |
<!-- /bench -->

The `markov` rows of Suite A and the `loki` parity rows were refreshed at this commit; all other rows come from the full run at `73ecfd7`. Every `descent` row was solved with the paired audit, which is now off by default: without it and with GPU buffers reused within a solve, the schedules cost the same within 0.1% on average and take 12–31% less time on `prod_127` at S/N 10.

Unless noted otherwise, the target is Pd 0.1 at the listed design S/N, every schedule is graded on the fresh trials above, and ratios compare schedules after a common shift to Pd 0.1 so a solver gains nothing by missing the target. A solve counts as missing the target when its delivered fresh-bank Pd falls more than two Monte Carlo standard errors below 0.1 (`< 0.0988` at 262,144 signal trials).

## Solvers

All pulsar runs use `boxcar_glrt`. CPU times are 4-thread solves; CUDA times are 1 host thread on an uncontended GPU for fast solvers, and pooled on the GPU for host-bound grid searches. Slow solvers use a reduced matrix (`legacy` up to 64 bins, 1 seed on long trees; grid searches at 1024 bins 1 seed at S/N 10 because `improved` takes ~47 GB there).

![Production 127-stage solver comparison](figures/solvers_prod_127.png)

![Solver comparison across adversarial, chained, and short patterns](figures/solvers_patterns.png)

- **`descent` hits the target in every solve and sits on the Pareto knee.** On `prod_127` it solves in 0.3–1.4 s on GPU; at equal Pd the grid searches cost 9–69% more (`shared` and `robust` are unbiased at 25–49% higher cost and 8–22× the CPU time).
- **Winner's curse drives `improved` and `legacy`.** On `prod_127`, `improved` claims Pd 17–26% too high and misses the target in 29/33 solves; `legacy` bias is 29–34%. Post-hoc `calibrate` removes the bias but finds no feasible path in 27/33 solves.
- **Simple rules pay heavily when branching varies.** `constant_load` is the strongest rule, yet still costs ~2× `descent` on `prod_127`, 1.2–1.4× on chained regions, 2.4–2.5× on short trees, and 21–43× on `late_burst_127`. `trials` and `bound` cost 2.6–13.8× on `prod_127` (with delivered Pd 0.20–0.49 under the boxcar maximum); `determine_scheme` costs 43–280×.
- **Yardsticks and bounds:** Transferred `dp1d` solves long patterns in 25–121 ms on GPU and costs 1.00–1.41× `descent` on `prod_127` up to 256 bins, degrading to 2.04× at 1024 bins. `markov` beats `descent` at equal Pd in 107/112 long-pattern solves (median 1.8%) and never costs more than 1.04×; it has no guard on Pd, so 46 of all 208 solves miss the target, against none for `descent`. The known-profile 1D bound sits within 7% on short trees, ~2× on chained regions, and 160–1,100× below `descent` on `prod_127`.
- **Short trees and backend parity:** Below 32 stages, all search solvers collapse onto the `1 + B_0` floor (within 5% at equal Pd). CPU and CUDA solves of the same seed agree within 5% in equal-Pd `C` and 0.0013 in Pd for every solver (see `suites.A.cpu_vs_cuda` in the JSON).

### Schedule anatomy, legacy DP paths, and cost–detection frontier

To see how schedules act stage by stage and across target `P_d` values (plotted from [data/frontier_summary.json](../data/frontier_summary.json) on `prod_127`, 64 bins, S/N 10, `2^19` noise and `2^18` signal trials, fresh and shared by all schedules):

![Legacy Viterbi-DP path space](figures/legacy_dp_paths.png)

![Fresh-bank schedule anatomy across rules, legacy improved, and descent](figures/schedule_anatomy.png)

![Fresh-bank cost-detection Pareto frontier](figures/cost_frontier.png)

- **Legacy DP search space (`legacy_dp_paths.png`):** Shows the 452 complete paths explored by the legacy Viterbi DP (`improved`) inside its beam around the Trials-Aware guess path and its discrete probability grid.
- **Stage-by-stage anatomy (`schedule_anatomy.png`):** On shared fresh trials, `descent` stays loose through early branching and tightens once branching subsides, hitting `P_d = 0.5, 0.3, 0.1` cleanly while `improved` (target `0.1`) drops to `0.094` and the simple rules score 7–32× as many noise nodes as `descent` at `0.1`, in part because they also detect more.
- **Cost–detection Pareto frontier (`cost_frontier.png`):** Sweeping target `P_d` from `0.03` to `0.85` separates true performance from winner's curse: `improved`'s fresh-bank frontier shifts up and left of its claimed DP curve and lies 7–92% above `descent` at equal `P_d`. Transferred `dp1d` costs 9–15% more than `descent` up to `P_d = 0.2` and ties with it (within about 3%) from `0.3` on. `descent free` stays at its `min_pd` floor because `C` rises steeply with `P_d` on a 127-stage tree.

## Optimality diagnostics and compute–sensitivity Pareto

Run on `prod_127`, 64 bins, S/N 10 (`2^18` fresh noise and signal trials, 8 seeds for the convergence study and one for the other two) and plotted from [data/diagnostics_summary.json](../data/diagnostics_summary.json); the solver-efficiency figure uses all of Suite A.

![Convergence of descent over its passes and with signal-bank size](figures/descent_convergence.png)

- **Most of the gain comes from the start.** The analytical start is already within 11% of the final schedule, against 7.5× for a flat start; the three passes take off the rest.
- **The default signal bank is close to saturation here.** Cost falls by 9% from `nsignal = 2^12` to the default `2^15`. Larger banks change it by no more than 1–2%, about the seed noise. On `gaussian_1d` the default ends 2.5% above the exact optimum.

![Stage-wise marginal price of detection and its imbalance](figures/kkt_optimality.png)

- **`descent` equalises the price of detection.** At an optimum, `-dC/dP_d` is the same in every stage block. It varies by 0.04 dex (interquartile range) for `descent`, 0.09–0.10 for `dp1d` and `markov`, 0.2 for `improved`, 0.5 for `constant_load`, and 9 for `bound`, whose late cuts lose signal and save nothing.

![Solve time against equal-Pd cost, and cost per pattern family](figures/solver_efficiency_pareto.png)

- **Only `dp1d` and two simple rules solve faster than `descent`, and all cost more.** Over the long patterns, `dp1d` is about 9× faster on GPU at 1.25× the cost. `bound` and `trials` are closed-form rules and cost about 5×. Means cover the regimes each solver ran: `legacy` only up to 64 bins, grid searches one regime fewer.

![Detection probability at fixed compute, and compute against minimum detectable S/N](figures/sensitivity_pareto.png)

- **`tuned-0.78` is the most sensitive arm at every budget,** lowering the S/N detected half of the time (`S/N_50`) by 0.1–0.4 relative to `boxcar_glrt`.
- **The advantage of `descent` holds near its design S/N.** At `C = 10^4` it detects 11% of S/N 10 pulsars, against 8% for `constant_load` and `trials` and 4% for `bound`. Its `S/N_50` is the lowest of the `boxcar_glrt` schedules from `C = 5 × 10^4` up. At smaller budgets `S/N_50` moves to 13–16, far from the design value: `trials` and `bound` come within 0.1 of `descent` there and overtake it at `C = 500`.
- **The unpruned search is the floor.** It reaches `S/N_50 = 8.1` with about `10^15` nodes; `descent` reaches 9.3 with `5 × 10^6`.

## Score modes

All arms run `descent` (`pin`, Pd 0.1) on `prod_127` across 14 white-noise regimes (`N = 64, 256`; `S/N = 7.5, 10`; `wtsp = 1.5, 1.2`; `ducy_max = 0.2, 0.8`; and narrow reference `ref_ducy = 0.02`) and 4 red-noise regimes. In the `ref_ducy = 0.02` regime every rule's schedule is redesigned for the narrow reference pulse (with `tuned-0.78` weights unchanged), whereas evaluating the `ref_ducy = 0.10` schedule on a 0.02 pulse is the `nar02` shape of the main rows. **EP GPU** and **EP CPU** are predicted search wall-clock ratios from the `dts.ep_wallclock` model, not measured end-to-end EP runs.

![Score modes, 7-morphology Call7, EP wall-clock model, and red noise](figures/scorers_wlse.png)

- **`tuned-0.78` is the only arm that wins on both `C/C0` and 7-shape `Call7` in every white-noise regime** (`C/C0` 0.68–0.86, `Call7/C0` 0.81–0.925), with `oup4-0.78` close behind.
- **`ush6` illustrates why design-pulse `C/C0` alone misleads.** It lowers `C/C0` at 256 bins (0.69–0.85) but starves the one-bin pulse (`del1`), making `Call7/C0 > 1` in 10/14 regimes (up to 1.22).
- **`double_boxcar_glrt` trades white-noise cost for double-peaked sensitivity.** It raises `C/C0` by 19–67% (and `Call7/C0` to 1.50–1.84) while lifting symmetric double-pulse (`dblS`) detection by 1.7–2.6×.
- **Wall-clock model takeback favors `N ≥ 256`.** Under the `dts.ep_wallclock` model, per-node `exp` cost takes back 7–9% of the WLSE node reduction at 64 bins vs. 2–3% at 256 bins.

### Residual red noise

Adding unwhitened power-law red noise (`α = 1` or `2`, panel d above) inflates `Call7` by 46–131× at `α = 1` and 1.7–4.5 × 10^5× at `α = 2`, while all score modes remain within a factor of 1.8 of each other. Whitening dominates scorer choice by orders of magnitude.

## Gaussian 1D and parity with loki

![Gaussian 1D exact optimum and loki parity](figures/domains_and_parity.png)

- **Gaussian 1D vs. exact optimum:** On the 1D random walk where `dp1d` computes the exact global optimum `C*`, `descent` sits within 0.6% on short trees, late bursts, and early bursts at S/N 10, 3.2% on `prod_127` at S/N 10, and about 8% at the low S/N of `prod_127` (7.5) and early bursts (6).

### Parity with loki

Verified against `loki` commit `caf1fc5` on both CPU and CUDA (full per-case rows in `suites.D.rows` of [data/bench_summary.json](../data/bench_summary.json)):

- **Scorers:** Simulated scores match exactly on CPU; every score difference on either backend stays within `1.6e-5` across `boxcar_glrt`, `double_boxcar_glrt`, `boxcar_wlse_oup4`, and `boxcar_wlse_ush6`.
- **Solved `descent` schedules:** Bit-identical schedules on CPU at 0.99× `loki` solve time (geometric mean across 6 cases). On CUDA, `philox` matches `loki` solve time at 1.02× (max 1.30×) with `C/Pd` within 1.4%; `keyed_lut` (CPU-identical draws) stays within 3.5% in `C/Pd` at 1.0–1.87× `loki` solve time.

## Reproduce

Needs a CUDA build for the full matrix, plus a local `loki` build for Suite D:

```bash
python3 scripts/run_benchmarks.py --quick
python3 scripts/run_benchmarks.py --full --dry-run
python3 scripts/run_benchmarks.py --full --plots docs/figures
python3 scripts/plot_benchmarks.py   # regenerate suite figures from data/bench_summary.json
python3 scripts/plot_trajectories.py # regenerate anatomy/frontier figures from data/frontier_summary.json
python3 scripts/plot_diagnostics.py  # regenerate diagnostic figures from data/diagnostics_summary.json
python3 scripts/plot_trajectories.py --compute --exec cuda   # recompute data/frontier_summary.json first
python3 scripts/plot_diagnostics.py --compute --exec cuda    # then data/diagnostics_summary.json, which uses it
```

All raw numbers and per-check parity rows are stored in [data/bench_summary.json](../data/bench_summary.json), [data/frontier_summary.json](../data/frontier_summary.json), and [data/diagnostics_summary.json](../data/diagnostics_summary.json).
