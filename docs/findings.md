# Findings

What is settled about dynamic threshold schemes, which ideas are closed, and what
is worth trying next. Definitions are in [methods.md](methods.md). Numbers of the
current benchmark are in [benchmarks.md](benchmarks.md); the numbers on this page
come from earlier studies of the same model, unless a link says otherwise.

- [Theory](#theory)
- [What limits the descent](#what-limits-the-descent)
- [Score statistics](#score-statistics)
- [Do not retry](#do-not-retry)
- [Open directions](#open-directions)

## Theory

### One known template has an exact solution

For a single known template the likelihood ratio is a sufficient state and
backward induction gives the global optimum of C at fixed Pd. With the true pulse
profile as the template, this is a valid lower bound for every schedule on the
same folds. For a maximum over templates it can be very loose, because it knows
the phase and the shape: `descent` is within 7% of it on short trees, a factor of 2
above it on chained regions and more than 100 times above it on the 127-stage
production pattern ([benchmark](benchmarks.md#solvers)).
Bounds that reveal the phase only at a late stage are tighter, and still leave a factor
of several.

No tight and computable lower bound for the maximum score is known. A schedule
can be shown to beat another one, not to be optimal.

The coherent continuous-wave F-statistic (`fstat`) is a second domain with an
exact solution: rotational invariance in four dimensions keeps the norm √(2F)
Markov in noise and makes the path likelihood ratio depend only on the final
score, so backward induction (`dp_fstat`) is globally optimal without Monte Carlo
trials.

### The maximum score is not a Markov chain

Take the maximum of two independent random walks. Its next value depends on both
walks, but the maximum hides the runner-up, and earlier thresholds change the
distribution of what is hidden. The pair of a signal projection and a noise
maximum is not Markov either. Any recursion on the last score alone is an
approximation.

### Forward grid searches fail for a structural reason

A cell (stage, threshold, Pd bin) does not record the score distribution of its
survivors, so keeping the best path per cell is not a valid dynamic programme.
Larger trial counts remove the bias of Pd, as in `shared` and `robust`, without
fixing the lost survivor state: in the [benchmark](benchmarks.md#solvers),
unbiased grid searches still cost 25–49% more than `descent` on `prod_127`.

The placement of the Pd bins matters as well. A search that reports the first bin
edge at or above the target adds an accidental margin. For geometric bins from
0.05 to 1 the edge lies 7.8% above 0.1 with 40 bins, 3.0% with 30 and 0.35% with
44, so a comparison of pass rates across bin counts can measure bin placement
rather than solver quality.

### The coupled Markov fixed point is a yardstick

At an optimum every threshold satisfies λ f¹ P = N f⁰ V: the price of a lost
signal equals the later cost of the noise that passes. Solving this condition for
all stages at once, with the score treated as a Markov chain (`dts.markov`), gives
a useful yardstick rather than a production solver:

- the score of a template-bank maximum is not Markov, so transition kernels fit
  to one-stage scores approximate the true noise genealogy;
- estimating the chains and iterating the fixed point takes 4.5–5.3 s on GPU for
  `prod_127`, against 0.3–1.4 s for `descent`;
- the fixed point is not unique, and sparse tails of the densities can create
  spurious crossings. `dts.markov` ignores cells without support and keeps the best
  round, and none of the 112 long-pattern solves of the
  [benchmark](benchmarks.md#solvers) costs more than 1.04 times `descent`;
- it pins Pd without a guard, so 46 of 208 solves miss the target by more than two
  standard errors. `descent` misses none.

It does show what is left to gain. In the benchmark it is cheaper than `descent` at
equal Pd in 107 of 112 long-pattern solves (median 1.8%), with the same number of
signal trials.

### Simple rules are not a substitute for a solver

Following the expected growth of the signal, with or without a cap from the number of
trials, does not weigh the cost of a branching stage against the signal lost there.
Holding the number of nodes constant is the best of the three rules on the production
and chained patterns, and still costs about twice as much as `descent` on the former
at equal Pd. Where the branching comes in bursts, all three cost 3 to 43 times as much
([benchmark](benchmarks.md#solvers)).

### Paired comparisons need the genealogy

Noise trials that descend from the same ancestor are correlated. The variance of
a cost difference between two schedules is estimated without bias from pairs of
trials with distinct ancestors, extended to costs charged at every stage. Pruning
the reference at the union of the two schedules keeps both on the same noise.

## What limits the descent

- **The signal bank is the main gap.** The thresholds adapt to the 2^15 signal
  trials they are optimised on. Doubling the bank is worth an estimated 1 to 3.5%
  of C for cold solves and about 2% for chained ones. Larger noise samples gain
  about 0.5%.
- **The pin guard costs 3.3 to 6.8% of C.** A schedule is pinned at `min_pd` plus
  two standard errors, so that the delivered Pd reaches the target in about 98% of
  the solves. At Pd 0.1, C rises with the second to fourth power of Pd, which
  turns the guard of 1.7% in Pd into that cost.
- **Headroom below averaged `descent` is under 3%.** High-precision gold-standard
  schedules (`2^20` noise / `2^19` signal, 8 fresh replicates) beat the 4-solve
  average by 1.9% on `prod_127` (64 bins), 2.9% at 256 bins, 3.1% on
  `ep_chain_r02`, and 0.3% on `late_burst_127`. Diverse starts converge to a
  single convex basin, and unconstrained continuation models on the full fold add
  no measurable gain beyond the single-stage score.
- **C is not memory.** The descent minimises the total work. On one plan the peak
  population rose by 34% while C fell.
- **Short trees have little to gain.** Below about 32 stages at moderate S/N, C is
  close to the 1 + B_0 floor that any schedule pays, and most solvers tie at
  equal Pd.

## Score statistics

- **Width marginalisation helps, within limits.** The widths of a bank are
  strongly correlated: 10 widths at 64 bins act like about 1.9 independent ones,
  14 widths at 256 bins like about 2.3. At most 1 to 4% is left above the tuned
  weights at τ scale 0.78.
- **A cost ratio on the design pulse is not enough.** `ush6` has a lower C/C0 than
  `oup4` in most regimes and pays for it with narrow pulses: at equal detection of
  all shapes (`Call7`) it usually costs more than the plain maximum. See the
  [benchmark](benchmarks.md#score-modes).
- **Node counts are not wall-clock.** Under `-use_fast_math`, `expf` is already
  lowered to hardware SFU instructions (`MUFU.EX2`); the remaining 0.43 to
  0.46 ns per node on a GPU is about 11% of the kernel time at 64 bins (cancelling
  a quarter to more than half of the node gain) and about 3.5% at 256 bins. The
  first stages, where nearly every node survives, dilute the gain further.
- **Bright signals reverse the gain.** When a strong source fills the candidate
  storage, a width-marginalised score widens its halo and can keep more nodes than
  the plain maximum.
- **Residual red noise costs far more than any choice of score**, a factor of 46 or
  more [in the benchmark](benchmarks.md#residual-red-noise). It has to be removed
  before the search.

`boxcar_glrt` is therefore the default. The width-marginalised scores are options
for whitened data at 256 bins or more.

## Do not retry

| Idea | Why it is closed |
| :-- | :-- |
| Full log-sum-exp over phase and width | keeps 0.60 to 0.70 times the nodes, at 1.8 times the CPU cost per node |
| The same in the first 32 stages only | the cost per node it can afford is 0.83 to 1.03 times that of the tuned width score |
| Phase persistence between stages (bonus, lock, blend) | work 0.98 to 1.03; loses double-peaked pulses. The best phase of a noise fold rarely moves after stage 25 |
| Sequential tests or pruning on the score's trajectory | the cumulative fold is a sufficient statistic for a signal of constant phase: its history adds nothing |
| Surrogates without an exponential, max(0, 1 + x/p)^p with p = 2 or 4 | 6 to 11% worse than the tuned score over widths; over phase and width the one-bin pulse costs up to 1.75 times the work |
| Skipping exponentials with arguments below -10 | shifts the score by up to 4.5e-3, against 1.2e-5 for the hardware exponential |
| More tuning of width weights or temperature | at most 1 to 4% left |
| Subtracting the noise mean per width | equals multiplying each weight by exp(-τ μ), which starves narrow pulses |
| Uniform width weights | starves the one-bin pulse: 2.3 to 2.6 times the work at equal detection of all shapes |
| Margin between the two best phases | has the wrong sign as a test of signal against noise |
| Boxcar combined with harmonic power | by Parseval's theorem the small-τ limit of the log-sum-exp over phase and width; harmonic power alone was over 100 times worse |
| More trials for the forward grid searches | removes the bias, not the lost survivor state |
| Coupled Markov fixed point in production | see [above](#the-coupled-markov-fixed-point-is-a-yardstick) |
| Exchange moves on the optimisation samples | selects noise: 1.06 to 1.59 times the cost when graded on fresh trials with two rounds |
| Explicit hardware exponential (`wlse_sfu_exp`) | `-use_fast_math` already lowers `expf` to hardware `MUFU.EX2` SFU instructions; zero additional speedup |
| Randomised pruning (mixing two schedules) | the measured C(Pd) curve is convex everywhere; mixtures are strictly worse than their midpoint |
| Non-Markov continuation value or second scalar state (runner-up, width, `N_eff`) | dual bounds and unconstrained fold models show ~0% non-Markov gain; 2D state rules regress 1.12 to 19.8 times at equal Pd |
| Approximate 2D phase×width LSE, flat-top trapezoids, or extra τ(s) annealing | under equal 7-shape detection (`Call7`), minimax priors collapse 2D LSE to `tuned-0.78 WLSE` (0.99 to 1.04x); trapezoids gain only 6–8% and regress 10.7% on `box10`; `tuned-0.78` already anneals τ(s) |
| Open-loop population cap in the threshold solver | overshoots target peak population by 1.5 to 2.2x, inflates `Call7` by 1.5 to 2.5x, and loses by 25 to 38% to closed-loop exact top-K trimming or lossless seed slicing |
| Arbitrary stage skipping (`B_s ≤ 1.01`) or multi-stage (`L=4`) fusion in Fourier `(E, V)` EP | arbitrary skip subsets lose on 7/9 trees; production Fourier `(E, V)` EP is ALU/IFFT-bound (8–20% HBM bandwidth), so `L=4` removes zero IFFTs while overflowing registers. Only structural unbranched (`b_max(s) == 1`) fast paths help |
| Non-contiguous segment orders or `diverging_pairs` in moving-grid searches | non-contiguous orders blow up `B_s` by 10^7 to 10^9x; `diverging_pairs` preserves `B_s` but its monotonic lever arm collapses moving-grid aggressive-tiling containment (27%→2% accel, 14%→0.1% jerk, 5.4%→0% circular) |
| Joint K-run union threshold solver at default `min_pd = 0.10` (`U ≈ 0.64`) | single-run `descent` already places 72.5 to 93.9% of signal losses in the first 8 stages (`Neff ≈ 14.6/16`), leaving only 1.03 to 1.17x on middle-out schedules; at `U = 0.90`, scalar-shifting `descent(min_pd = 0.05–0.10)` captures the full 1.73x middle-out gain with no new solver |
| Sibling top-k / family evidence, best-first stack search, coarser-tree trade-offs, or Cauchy–Schwarz cone pruning | sibling pruning hurts off-grid mismatch recovery; best-first adds no gain at fixed Pd; coarser trees explode `Call7` (2.3 to 18.4x); cone pruning skips only 0.2 to 3.2% of nodes |
| Unscaled FP16 folds, diagonal `(E, V)` harmonic pre-whitening, raw-count early aborts, or greedy single-child eclipse latches | raw `V` overflows FP16 at stage 0 (`V[0] > 65504`); harmonic filtering breaks diagonal `(E, V)` covariance; raw survivor-count circuit breakers falsely abort 62 to 100% of bright pulsars via genealogical cascades; greedy eclipse latches collapse to 5–15% (jerk) and <3% (`n ≥ 4`) under real 3–5D branching |

## Open directions

Ordered by expected value for the effort. Each has a test that would settle it.

1. **Early-exit order-statistic pin (`OS-Pin`) at `2^19` trials.** The common
   shift is an order statistic of per-trial margins; terminating trials once their
   running minimum falls below a pilot lower bracket gives bit-exact shifts 4 to
   5.8x faster than full-bank pinning, halves the `+2 SE` guard (saving 1.7 to
   3.4% of live search work), and makes bank sizes independent of device VRAM.
   Auto-bypass when `target_pd > 0.35`. Test: bit-exact shift parity and
   fresh-bank Pd coverage across `NB = 16..1024`.
2. **High-completeness (`U = 0.80–0.90`) multi-run shifting.** When targeting high
   union completeness on middle-out schedules, design `descent` at
   `min_pd = 0.05–0.10` (keeping losses front-loaded in independent early stages)
   and shift the schedule down rather than designing at `min_pd = 0.30–0.35`
   (1.73x lower cost on `prod_127`). Test: equal-U cost on held-out branching
   patterns at `S/N = 7.5` and `10`.
3. **Fast deterministic single-run solver (`ou_bcjr`).** A log-time OU physics
   approximation matches or beats 4-solve averaged `descent` on single-run white
   patterns in 17 to 39 ms on CPU and cuts worst-case regret on spiky trees.
   Deferred until parity covers `kDoubleBoxcarGlrt`, `double_profile`,
   `pd_policy = "free"`, KKT floor constraints, `ducy_max > 0.5`, and
   non-power-of-two `nbins`.
4. **Larger signal bank at few bins.** `descent.nsignal` = 2^16 for up to 64 bins,
   where most of the search work lies. Test: C at equal Pd over at least 16 seeds
   on the production and chained patterns, against the added solve time.
5. **External survey-level allocation (`A4`).** Jointly choosing `(K, S/N, U)`
   across search tiers via concave-hull water-filling (with a mandatory per-region
   Pd floor) yields large discovery gains per GPU-hour at the survey orchestrator
   level outside the single-tree solver. Test: population injection study across
   held-out S/N distributions and misspecification.
