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

### The maximum score is not a Markov chain

Take the maximum of two independent random walks. Its next value depends on both
walks, but the maximum hides the runner-up, and earlier thresholds change the
distribution of what is hidden. The pair of a signal projection and a noise
maximum is not Markov either. Any recursion on the last score alone is an
approximation.

### Forward grid searches fail for a structural reason

A cell (stage, threshold, Pd bin) does not record the score distribution of its
survivors, so keeping the best path per cell is not a valid dynamic programme. A
larger simulation removes the bias of Pd and leaves this defect. With 16 times
more trials per cell, the Pd of the `improved` search became unbiased, yet its
schedule on a 127-stage pattern went from 1.50 to 1.87 times the cost of the
descent.

The placement of the Pd bins matters as well. A search that reports the first bin
edge at or above the target adds an accidental margin. For geometric bins from
0.05 to 1 the edge lies 7.8% above 0.1 with 40 bins, 3.0% with 30 and 0.35% with
44. A comparison of pass rates between bin counts measures this margin, not the
quality of the search. The [CW table](benchmarks.md#continuous-waves-2f)
separates the two.

### The coupled Markov fixed point is a yardstick

At an optimum every threshold satisfies λ f¹ P = N f⁰ V: the price of a lost
signal equals the later cost of the noise that passes. Solving this condition for
all stages at once, with the score treated as a Markov chain, gives good
schedules and no production solver:

- on a fine grid of 1500 scores per stage, the transition kernels of a 127-stage
  pattern take 2.3 GB;
- the approximation misprices single blocks of thresholds by -20% to +18%
  against an exact count on a noise genealogy;
- the fixed point is not unique, and sparse tail density in the 64-bin
  implementation can trigger spurious crossings (3 of 112 long-pattern solves
  in the recorded [benchmark](benchmarks.md#solvers) diverged by 1.4× to 3,456×;
  tail-support filtering and monotonic round restarts in `dts.markov` fix that
  failure mode).

It does show what is left to gain. In the recorded benchmark it is cheaper than
`descent` at equal Pd in 101 of 112 long-pattern solves (median 2.3% over all
112, 2.4% over the 109 that converged), with the same number of signal trials.
An earlier study with a larger budget for both found a difference of 0.1 to 0.8%.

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
- **Node counts are not wall-clock.** The exact exponential adds about 0.43 to
  0.46 ns per node on a GPU. At 64 bins this is about 11% of the kernel time per
  node, which cancels a quarter to more than half of the gain in most regimes; at
  256 bins it is about 3.5%. The first stages, where nearly every node survives,
  dilute the gain further.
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

## Open directions

Ordered by expected value for the effort. Each has a test that would settle it.

1. **Markov fixed point as a start for `descent`.** It is often a few percent cheaper
   and sometimes far off, which the comparison on independent noise would catch.
   Test: C at equal Pd over at least 16 seeds, and the worst seed.
2. **Larger signal bank at few bins.** `descent.nsignal` = 2^16 for up to 64 bins,
   where most of the search work lies. Test: C at equal Pd over at least 16 seeds
   on the production and chained patterns, against the added solve time.
3. **Larger pin bank.** 2^19 trials halve the standard error and with it the cost
   of the guard, at the same protection of Pd. Test: spread of the delivered Pd and
   mean C over seeds.
4. **Early exit in the pin.** The common shift is an order statistic of the
   trials' margins. Trials that already failed by more than any plausible shift
   need no further stages, which would pay for the larger pin bank. Test:
   identical shift, lower solve time.
5. **Descent under a population limit.** Minimise C subject to a limit on max n_s,
   or price the peak in the objective. Test: the trade-off curve between C and
   max n_s on the chained patterns.
6. **Skipped stages.** Where B_s ≤ 1.01 for consecutive stages, two segments could
   be added before scoring once. Such stage pairs hold about 40% of the nodes in
   two real searches. The model needs a stage without a threshold and its own cost.
   Test: C and Pd of a schedule with skipped stages against the full one.
7. **Hardware exponential at 64 bins.** `wlse_sfu_exp` changes the score by at most
   1.2e-5 and its time per node is only estimated so far. Test: measured kernel
   time against the exact exponential and `boxcar_glrt`.
