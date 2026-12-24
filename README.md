# dts_arena

Standalone **CPU + CUDA** C++20/Python benchmark arena for Dynamic Threshold Scheme (DTS) research, kernel optimization, and cross-domain benchmarking. Zero build or runtime dependency on `loki`.

## Features

- **1:1 Arena-to-Loki Transfer Core:**
  - `DTS_HD` keyed `PCG32` + sign-bit half-normal LUT (`2^17 + 1`) + exact IEEE-rounded AS241 tail branch (symmetric out to `6.34σ`, exact CPU == CUDA bit-parity via `PCG32::advance`), domain-separated `derive_seed`, and `double` subtree accumulation.
  - Strictly 1-profile homoscedastic pulsar scorers (`boxcar_glrt`, `boxcar_wlse_oup4`, `boxcar_wlse_ush6`, pluggable `wlse_priors` / `wlse_tau_scale`, CUDA opt-in SFU `__expf` test arm) + non-pulsar domains (`gaussian_1d`, additive CW `2F` noncentral $\chi^2_4$) + residual power-law red noise ($\alpha = 1, 2$).
  - Lean CUDA specializations: 6 reachable `RegScorer` instantiations (`<32,16>`, `<64,16/32>`, `<128,16/32/64>`), `GenericScorer::run_warp` up to `nbins = 1024`, CUB compaction, `CudaSetDeviceGuard`, `free_on_device`, and `0 B` PTXAS local/stack spills.
- **All Solvers Sharing One CPU+CUDA BankEngine:**
  - `descent` (CPU + CUDA: wide first pin, analytical/smooth/flat starts, Dinkelbach `free` policy, 2-bit union paired audit with Lee–Whiteley variance),
  - `shared`, `robust`, `improved` (+ `calibrate`), `legacy`, `determine_scheme`,
  - Exact 1D backward distributional DP (`dp1d`) + marginal Gaussian lower bound + Python coupled Markov fixed-point yardstick (`dts.markov`).
- **Universal Fresh-Bank Evaluator & EP Wall-Clock Model:**
  - Solver-agnostic `FreshBankEvaluator` (`2^19` H0 / `2^18` H1), 7-morphology `Call7` / binder / `maxL/L0`, `dts.ep_wallclock` (Probe 4 GPU `ns/leaf` + CPU SIMD boxcar share), frozen 25-pattern `data/branching_catalog.json`, and `dts.branching` synthetic generators.

## Build & Test (Mac CPU)

```bash
nice -n 15 cmake --preset release
nice -n 15 cmake --build --preset release -j 2
OMP_NUM_THREADS=2 nice -n 15 ctest --preset release -j 2 --output-on-failure
PYTHONPATH=python OMP_NUM_THREADS=2 nice -n 15 pytest -n 1 tests/python
```

## Parity Gate vs Local `loki`

```bash
python3 scripts/verify_against_loki.py --exec cpu --nthreads 2 --check-descent
```

## Phase 5 — HPC CUDA Certification Checklist

```bash
cmake --preset cuda
cmake --build --preset cuda -j 8
ctest --preset cuda -j 4 --output-on-failure

# 1. Verify 0 B PTXAS local/stack spills:
cuobjdump --dump-resource-usage build-cuda/libdts_core.a | grep -E "Function|lmem|stack"

# 2. Verify 4/4 compute-sanitizer tools clean:
for tool in memcheck racecheck initcheck synccheck; do
  compute-sanitizer --tool "$tool" build-cuda/dts_tests "[cuda]"
done

# 3. Verify GPU parity against loki:
python3 scripts/verify_against_loki.py --exec cuda --nthreads 4 --check-descent
```

## Arena CLI

```bash
PYTHONPATH=python python3 -m dts.arena --pattern prod_127 --solvers descent shared improved --nbins 64 --snr-final 10.0 --outdir results/prod64
```
