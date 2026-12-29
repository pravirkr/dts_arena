# Methods

What a dynamic threshold scheme (DTS) optimises, the solvers in this repository,
how their schedules are graded, and what makes a result here transfer to
[loki](https://github.com/pravirkr/loki). Measured results are in
[benchmarks.md](benchmarks.md), settled conclusions in [findings.md](findings.md).

- [The problem](#the-problem)
- [Score modes](#score-modes)
- [Solvers and yardsticks](#solvers-and-yardsticks)
- [Fresh-bank evaluation](#fresh-bank-evaluation)
- [Branching patterns](#branching-patterns)
- [Transfer to loki](#transfer-to-loki)
- [References](#references)

## The problem

A hierarchical pruning search folds M + 1 segments one after the other. At stage
s = 0 ... M-1 every surviving node is split into B_s children on average, each
child adds one segment to its fold, and the child is kept if its score exceeds
the threshold γ_s. A schedule is the vector γ_0 ... γ_{M-1}.

With n_s the expected number of noise nodes that survive stage s, per starting
node (n_{-1} = 1), the expected work is

$$C(\gamma) = 1 + \sum_{s=0}^{M-1} B_s\, n_{s-1} + w_{\text{term}}\, n_{M-1}.$$

The sum counts the nodes that are scored. `w_terminal` (1 by default) charges
the nodes left at the end. The root and the B_0 nodes of the first stage are
scored whatever the schedule; γ_0 saves work from stage 1 on.

The detection probability Pd(γ) is the probability that a signal of the design
S/N `snr_final` passes every stage. Two policies are supported:

| `pd_policy` | Objective |
| :-- | :-- |
| `pin` (default) | minimise C at Pd = `min_pd` |
| `free` | minimise L = C / Pd subject to Pd ≥ `min_pd` |

Neither C nor Pd has a closed form for the scores in use. The score is a maximum
over many correlated templates, and the fold accumulates from stage to stage, so
both are Monte Carlo estimates.

`ThresholdProblem` (`include/dts/problem.hpp`) holds the whole problem: the
branching pattern, S/N, target Pd and policy, the pulse and width bank, the
score mode, optional red noise and the seed.

## Score modes

| `score_mode` | Score of a fold |
| :-- | :-- |
| `boxcar_glrt` | largest centred circular boxcar S/N over all phases and widths |
| `double_boxcar_glrt` | the same, or a pair of equal-width boxcars if that scores higher after a penalty |
| `boxcar_wlse_oup4` | the maximum over phase per width, then a weighted log-sum-exp over widths |
| `boxcar_wlse_ush6` | the same with another width prior |
| `gaussian_1d` | one Gaussian random walk, a single known template |
| `fstat` | √(2F) of a coherent continuous-wave search: the length of a Gaussian random walk in four dimensions |

The width-marginalised score (WLSE) keeps the boxcar scan and replaces only the
last reduction. With M_w the best S/N of width w and M_max the best of all,

$$S_s = M_{\max} + \frac{1}{\tau_s} \log \sum_w \pi_w\, e^{\tau_s (M_w - M_{\max})},
\qquad \tau_s = \max\!\left(0.5,\ \kappa\, \mathrm{SNR}_{\text{final}} \sqrt{\tfrac{s+2}{M+1}}\right).$$

κ is `wlse_tau_scale` (1 by default) and the weights π_w sum to one. Correlations
between widths set the priors: with ρ the correlation of two nested circular
boxcars, `oup4` uses the row sums of the inverse of the matrix ρ⁴, and `ush6` the
inverse row sums of ρ⁶. `wlse_priors` replaces them. The arm `tuned-0.78` uses
column `C` of `data/wlse_weights.json` with κ = 0.78.

Those tuned weights were fitted separately per `(N, S/N)` on `N ∈ {64, 256}`,
`S/N ∈ {7.5, 10}`, and `wtsp = 1.5` across the seven pulse shapes below. Widths
were grouped into four blocks (lower edges 1, 2, 3, 8 bins at `N = 64`; 1, 2, 6,
29 at `N = 256`) and updated three times multiplicatively (8,192 fresh signal
trials per shape per update), moving weight toward the binding shape. For other
width banks, `dts.morphologies.load_wlse_weights` interpolates the frozen weights
in log-odds duty cycle. The 8-seed audit uses independent Monte Carlo
realisations, but the `(N, S/N, wtsp = 1.5)` regimes are in-sample on the shapes
and width grid; only other width banks (`wtsp = 1.2`, `ducy_max = 0.2` or `0.8`),
narrow reference pulses (`ref_ducy = 0.02`), and other trees are out-of-sample.

Power-law noise left in the segments is modelled by `red_noise_alpha` and
`red_noise_q`: the power at harmonic k is 1 + q k^(-α).

## Solvers and yardsticks

All solvers take a `BankEngine`, which simulates and scores folds on the CPU or
on CUDA, and return a schedule with their own estimate of C and Pd.

| Solver | Method | Runs on |
| :-- | :-- | :-- |
| `legacy` | grid DP, one simulation per transition | host |
| `improved` | grid DP, one simulation per parent cell | host |
| `shared` | grid DP, Pd counted on shared signal trials, then repair on fresh samples | host, sampling on the engine |
| `robust` | `shared` twice, a shortlist and block moves | host, sampling on the engine |
| `determine_scheme` | prescribed survival probability per stage | host |
| `bound`, `trials` | closed-form rules | Python |
| `constant_load` | prescribed noise survival per stage | Python, sampling on the engine |
| `descent` | block moves of a whole schedule on fixed samples | host, sampling on the engine |
| `dp1d` | exact backward recursion for one known template | host |
| `dp_fstat` | exact backward recursion for `fstat` | host |
| `markov` | fixed point of the optimality condition of a Markov chain in the score | Python, sampling on the engine |

### Grid searches: `legacy`, `improved`, `shared`, `robust`

These searches run forward over cells (stage, threshold, bin of cumulative Pd)
and keep one path per cell, the cheapest.

- **`legacy`** simulates every transition between two cells on its own.
- **`improved`** simulates once per parent cell and reuses the trials for every
  threshold. `calibrate` measures the ten cheapest final paths again on
  independent trials and returns the best of those that still reach `min_pd`.
- **`shared`** counts the Pd of every path on one bank of signal trials, so that
  no path gains from its own lucky trials. A pilot simulation guides the beam. The
  chosen path is then shifted to the target on a fresh bank and tightened.
- **`robust`** runs the `shared` search a second time around the first result,
  compares four final paths on common noise and tries block moves of ±2 grid
  steps.

Two separate defects make the forward recursion inexact.

1. **Winner's curse.** A cell keeps the candidate whose estimate came out best,
   which favours lucky estimates. The Pd that such a search reports is too high.
   More trials, or counting on shared trials, reduce this.
2. **Lost survivor state.** Backward induction gives optimal boundaries for
   group-sequential tests with futility stopping (Eales & Jennison 1992; Jennison
   & Turnbull 2000) because the running statistic is a sufficient state there. A
   cell (stage, threshold, Pd bin) is not one. Two paths into the same cell leave
   different score distributions among the surviving noise and signal, the later
   stages depend on them, and the cell does not record them. More trials do not
   restore what the cell leaves out.

### `determine_scheme`

Walks forward and sets each threshold to the quantile of the surviving signal
scores that gives a prescribed survival probability. The benchmarks use the same
probability at every stage, `min_pd`^(1/M). It shows what a schedule costs that
ignores the branching pattern.

### Simple rules: `bound`, `trials`, `constant_load`

Baselines without an optimiser, in `dts.heuristics`.

- **`bound`** follows the noise-free signal, whose S/N² grows in proportion to time:
  $\gamma_s = \mathrm{SNR}_{\text{final}} \sqrt{(s+2)/(M+1)}$.
- **`trials`** takes the lower of that bound and the normal quantile
  1 - 1/N_s, with N_s = B_0 ... B_s the nodes of the unpruned tree.
- **`constant_load`** keeps every node over the first stages. After them it cuts the
  noise to a fraction 1/B_s at each stage, which holds the number of nodes constant.
  The thresholds are quantiles of simulated noise scores. It opens the fewest stages
  that reach `min_pd`.

`bound` and `trials` do not know the target Pd and take the one they get. All three
are compared with the solvers after the common shift to `min_pd`, like every other
schedule.

### `descent`

The production solver of loki. It improves one whole schedule on two fixed
samples:

- a **signal bank**, the unpruned scores of 2^15 signal trials at every stage, on
  which Pd of any schedule is a count;
- a **noise genealogy**, one noise simulation pruned at a reference schedule a
  margin below the current one, which keeps every trial's score and parent. C of
  any schedule above the reference is a count along the ancestry.

The changes of C and Pd for moving one block of consecutive thresholds by a step
are therefore exact on the samples, and a multiplier λ, the cost paid per unit of
Pd, selects the moves. Under `pin`, λ is bisected to hold Pd; under `free`, it
follows C / Pd (Dinkelbach). The genealogy is rebuilt around the new schedule
over a few levels with shrinking margin and step. The start is the cheapest of a
flat profile, a smooth one and the transferred `dp1d` solution.

The result is pinned on a fresh bank of 2^17 signal trials to `min_pd` plus two
standard errors, then measured on fresh trials (`report`, on by default; it does
not change the schedule). With `audit`, off by default, cold solves also compare it
with one challenger on independent noise, pruned at the union of both schedules,
and accept the challenger only if the paired cost difference is significant. The
variance of that difference counts pairs of trials with distinct ancestors (Lee &
Whiteley 2018).

### `dp1d`

For a single known template the score is a Gaussian random walk, its likelihood
ratio is a sufficient state, and backward induction is exact. The recursion
propagates the distribution of the continuation cost and gives C(λ) and Pd(λ) for
every price λ in about a millisecond. It serves three purposes:

- the **exact optimum** of `gaussian_1d`, against which `descent` is tested;
- a **lower bound** for pulsar scores: when the pulse shape and phase are known,
  no schedule on the same folds can cost less at equal Pd;
- a **transferred schedule**: with `transfer_to_max` the recursion's thresholds
  are mapped to the maximum over templates through an effective template count
  and pinned on signal trials.

### `dp_fstat`

Searches for continuous gravitational waves score a template by the F-statistic.
Under coherent accumulation across segments that each see the same mix of the two
polarisations, the sum over n segments is a random walk x in four dimensions with a
drift of unknown direction, and its score is √(2F) = |x| / √n (distinct from
semi-coherent stacking of per-segment 2F values, which grows in degrees of freedom).
`snr_final`² is the 2F of the signal without noise, so that the mean of 2F after the
last segment is `snr_final`² + 4.

Two properties make backward induction exact for all schedules that cut on this
score. In noise the length is a Markov chain with a known transition density, a
noncentral χ² with 4 degrees of freedom. And the likelihood ratio of a signal, for
any direction, depends on the last length only:

$$\Lambda(u) = \frac{2 I_1(\rho u)}{\rho u}\, e^{-\rho^2 / 2}, \qquad \rho = \mathrm{SNR}_{\text{final}}.$$

With a price λ for a detected signal, the worth of a noise node of score u, in nodes
to score, is known from the last stage backwards:

$$W_{M-1}(u) = \frac{\lambda\, \Lambda(u)}{\prod_s B_s} - w_{\text{term}}, \qquad
W_{s-1}(u) = B_s \left( \mathrm{E}\left[ \max(W_s, 0) \mid u \right] - 1 \right).$$

The threshold of a stage is the zero of W_s, which rises with u. A forward pass over
the same cells gives C and Pd of the schedule, and λ is varied until Pd = `min_pd`, or
until λ = C / Pd under the `free` policy. No trials are drawn, so there is no winner's
curse and no guard on Pd.

### `markov`

Treats the score as a one-dimensional Markov chain, under noise and under signal,
and iterates the first-order optimality condition

$$\lambda\, f^1_s(\gamma_s)\, P_s = N_s\, f^0_s(\gamma_s)\, V_s$$

to a fixed point. N_s f⁰_s is the density of noise nodes at the threshold, f¹_s
that of the signal, V_s the expected later cost of a surviving noise node and P_s
the probability that a surviving signal passes the later stages. The true score is
not Markov, so the result is a yardstick and not a bound. See
[findings.md](findings.md#the-maximum-score-is-not-a-markov-chain).

## Fresh-bank evaluation

No estimate that was used to choose a schedule is unbiased for it. Every schedule
is therefore graded by the same evaluator, which knows only the thresholds and
simulates new trials: 2^19 for noise and 2^18 for signal in the full benchmark.

| Quantity | Meaning |
| :-- | :-- |
| real C, real Pd | cost and detection probability of the schedule as delivered |
| Pd bias | claimed Pd / real Pd - 1, the winner's curse |
| C / C_descent, C/C0 | cost ratio after a common shift of each schedule to Pd = `min_pd`, in units of the signal standard deviation per stage |
| L / L_descent | ratio of C / Pd as delivered, without a shift |
| max n_s | largest surviving noise population, which sets the memory of a search |
| `Call7`/C0 | cost ratio once all seven pulse shapes are detected at least as often as by the reference |
| binder | the shape that sets that shift |
| maxL/L0 | worst ratio of C / Pd over the seven shapes, at Pd = `min_pd` on the design pulse |

The seven shapes (`standard_7_morphologies` in `src/core/evaluator.cpp`) are
bin-integrated wrapped Gaussians `ref10` (FWTM 0.10 of a period), `nar02`
(0.02), `wid28` (0.28), and `wid45` (0.45); the single-bin impulse `del1`;
`dblS` (two equal-amplitude Gaussians, FWTM 0.08, separation 0.50 turns); and
`dblA` (two Gaussians, FWTM 0.06 and 0.10, separation 0.25 turns, amplitude
ratio 0.7). Each is scaled to the same noise-free final boxcar S/N. A score mode
can lower C on the design pulse by giving up other shapes, which `Call7` exposes.

The arms of one seed share all grading trials. A small change of a threshold
still reshuffles the resampled noise, so a ratio keeps some scatter; the summary
JSON and figures give its standard error over the seeds.

`dts.ep_wallclock` turns the nodes scored per stage into a predicted ratio of
search wall-clock. It uses GPU kernel times per node, measured as linear functions
of the number of widths K, and the share of scoring in the total time. Score modes
without a kernel measurement get no prediction.

## Branching patterns

Two layers of patterns are available:

1. **Catalog.** `data/branching_catalog.json` holds 25 frozen patterns exported
   from loki: a 127-stage production pattern and its prefixes, short trees of 4 to
   32 segments, and acceleration, jerk and circular-orbit searches at 16 to 1024
   bins, including four regions of one chained search plan.
   `scripts/export_loki_patterns.py` regenerates it.
2. **Synthetic.** `dts.branching` generates trees that stress a solver:
   `early_burst` and `late_burst` (large splits at the start or in the last
   quarter), `reversed_burst`, `heavy_tail`, `uniform_geometric` and `all_ones`.

## Transfer to loki

dts_arena neither builds against loki nor imports it. A result transfers because
both implement the same model, which `scripts/verify_against_loki.py` checks
against a local loki build on the CPU and on CUDA:

| Component | Contract |
| :-- | :-- |
| Width bank, pulse profile, amplitude | equal widths, profiles within 1e-6 |
| Scores of the same folds | within 2e-5 in S/N, for all four pulsar score modes |
| Random numbers | the keyed generator of loki's CPU engine: simulated scores agree trial by trial |
| C and Pd of a fixed schedule | agree within Monte Carlo errors at 64, 256 and 1024 bins |
| `descent` on the CPU | bit-identical thresholds, with `audit` on as in loki |
| `descent` on CUDA | equal C / Pd over ten seeds |
| Solve time | within a factor 1.35 of loki, geometric mean over the cases |

On CUDA the default generator `keyed_lut` repeats the random numbers of the CPU.
`philox`, the generator family of loki's GPU engine, is the one to use for timing
comparisons. The CUDA scorers follow loki's kernels: specialised versions that
keep the fold in registers up to 128 bins, and a shared-memory version up to 1024.

An idea tested here is ready for loki when it

1. lowers C at equal Pd on the fresh bank, over several seeds and patterns;
2. holds `Call7` and maxL/L0, if it changes the score;
3. does not raise max n_s beyond what a search can store;
4. keeps its gain after the wall-clock model;
5. leaves `verify_against_loki.py` passing.

## References

- Eales, J. D. & Jennison, C. (1992), "An improved method for deriving optimal
  one-sided group sequential tests", Biometrika 79, 13-24.
- Jennison, C. & Turnbull, B. W. (2000), "Group Sequential Methods with
  Applications to Clinical Trials", Chapman & Hall/CRC.
- Lee, A. & Whiteley, N. (2018), "Variance estimation in the particle filter",
  Biometrika 105, 609-625, [doi:10.1093/biomet/asy028](https://doi.org/10.1093/biomet/asy028).
