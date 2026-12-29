# dts_arena

Standalone **CPU + CUDA** C++20/Python benchmark arena for Dynamic Threshold Scheme (DTS) research, kernel optimization, and cross-domain benchmarking. Zero build or runtime dependency on `loki`.

## Documentation

- [Methods](docs/methods.md): the problem, the solvers and yardsticks, the fresh-bank evaluator, the branching patterns and the transfer contract with `loki`.
- [Benchmarks](docs/benchmarks.md): measured results of all solvers and score modes, and how to reproduce them.
- [Findings](docs/findings.md): settled results, closed ideas and open directions.

## Features

- **1:1 Arena-to-Loki Transfer Core:**
  - `DTS_HD` keyed `PCG32` + sign-bit half-normal LUT (`2^17 + 1`) + exact IEEE-rounded AS241 tail branch (symmetric out to `6.34σ`, exact CPU == CUDA bit-parity via `PCG32::advance`), domain-separated `derive_seed`, and `double` subtree accumulation.
  - Strictly 1-profile homoscedastic pulsar scorers (`boxcar_glrt`, `double_boxcar_glrt`, `boxcar_wlse_oup4`, `boxcar_wlse_ush6`, pluggable `wlse_priors` / `wlse_tau_scale`, CUDA opt-in SFU `__expf` test arm) + exact 1D Gaussian walk (`gaussian_1d`) + coherent √(2F) of a continuous wave (`fstat`) + residual power-law red noise ($\alpha = 1, 2$).
  - Lean CUDA specializations: 6 reachable `RegScorer` instantiations (`<32,16>`, `<64,16/32>`, `<128,16/32/64>`), `GenericScorer::run_warp` up to `nbins = 1024`, CUB compaction, `CudaSetDeviceGuard`, `free_on_device`, and `0 B` PTXAS local/stack spills.
- **All Solvers Sharing One CPU+CUDA BankEngine:**
  - `descent` (CPU + CUDA: wide first pin, analytical/smooth/flat starts, Dinkelbach `free` policy, optional 2-bit union paired audit with Lee–Whiteley variance),
  - `shared`, `robust`, `improved` (+ `calibrate`), `legacy`, `determine_scheme`,
  - rule-based baselines `bound`, `trials`, `constant_load` (`dts.heuristics`),
  - Exact backward DP of `fstat` (`dp_fstat`),
  - Exact 1D backward distributional DP (`dp1d`) + marginal Gaussian lower bound + Python coupled Markov fixed-point yardstick (`dts.markov`).
- **Universal Fresh-Bank Evaluator & EP Wall-Clock Model:**
  - Solver-agnostic `FreshBankEvaluator` (`2^19` H0 / `2^18` H1), 7-morphology `Call7` / binder / `maxL/L0`, `dts.ep_wallclock` (measured GPU `ns/leaf` + CPU SIMD boxcar share), frozen 25-pattern `data/branching_catalog.json`, and `dts.branching` synthetic generators.

## Prerequisites

- CMake 3.25 or newer for `--preset` (3.22+ otherwise), Ninja and a C++20 compiler. OpenMP is optional.
- Python 3.11 or newer with `pybind11`, `numpy` and `matplotlib`, plus `pytest` and `pytest-xdist` for the Python tests.
- Catch2 v3 for the C++ tests. CMake stops if it is missing; `-DDTS_BUILD_TESTS=OFF` builds without them.
- For the GPU backend, a CUDA toolkit with `nvcc`, cuRAND and Thrust (tested with 12.4). Without `nvcc` the build is CPU-only.

If Catch2 is not in a standard location, pass its prefix: `cmake --preset release -DCMAKE_PREFIX_PATH=/path/to/catch2`.

## Build & Test (Mac CPU)

```bash
nice -n 15 cmake --preset release
nice -n 15 cmake --build --preset release -j 2
OMP_NUM_THREADS=2 nice -n 15 ctest --preset release -j 2 --output-on-failure
PYTHONPATH=python OMP_NUM_THREADS=2 nice -n 15 pytest -n 1 tests/python
```

## Parity Gate vs Local `loki`

Needs a built `loki`: `$LOKI_ROOT`, `--loki-root`, or a checkout next to this repository. Without options it runs all checks on the CPU and on CUDA.

```bash
python3 scripts/verify_against_loki.py --exec cpu --nthreads 2
```

## HPC CUDA Certification Checklist

```bash
cmake --preset release
cmake --build --preset release -j 8
OMP_NUM_THREADS=1 ctest --preset release -j 4 --output-on-failure

# 1. Verify 0 B PTXAS local/stack spills:
cuobjdump --dump-resource-usage build/libdts_core.a | grep -E "Function|lmem|stack"

# 2. Verify 4/4 compute-sanitizer tools clean:
for tool in memcheck racecheck initcheck synccheck; do
  compute-sanitizer --tool "$tool" build/dts_tests "[cuda]"
done

# 3. Verify GPU parity against loki:
python3 scripts/verify_against_loki.py --exec cuda --nthreads 4
```

## Benchmark Matrix

Full numerical outputs live in [data/bench_summary.json](data/bench_summary.json) and are plotted into `docs/figures/` for [docs/benchmarks.md](docs/benchmarks.md). Running the matrix needs a CUDA build (and a built `loki` for the parity suite):

```bash
python3 scripts/run_benchmarks.py --quick           # about a minute
python3 scripts/run_benchmarks.py --full --dry-run  # estimates the run time
python3 scripts/run_benchmarks.py --full --plots docs/figures
python3 scripts/plot_benchmarks.py                  # replot suite figures from data/bench_summary.json
python3 scripts/plot_trajectories.py                # replot anatomy/frontier figures from data/frontier_summary.json
python3 scripts/plot_diagnostics.py                 # replot diagnostic figures from data/diagnostics_summary.json
```

## Arena CLI

```bash
PYTHONPATH=python python3 -m dts.arena --pattern prod_127 --solvers descent shared improved --nbins 64 --snr-final 10.0 --outdir results/prod64
```

Compare score modes at equal detection of seven pulse shapes. The first mode is the reference:

```bash
PYTHONPATH=python python3 -m dts.arena --pattern prod_127 --solvers descent --score-modes boxcar_glrt boxcar_wlse_oup4 tuned-0.78 --exec cuda
```
