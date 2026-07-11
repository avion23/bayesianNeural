# CMA performance audit

## Profile and correctness findings

The bounded end-to-end profile used system Python 3.12, CPU, the canonical
Binance BTC/USDT Parquet tail, 30,000 rows, four generations, population four,
two walk-forward folds, five candidate epochs, one seed, and seed 2304. The
final held-out period remained excluded from candidate evaluation.

```text
python3.12 scripts/cma_optimize.py \
  --assets data/processed/btc_training.parquet \
  --exchange binance --symbol BTC_USDT --max-rows 30000 \
  --generations 4 --population 4 --n-folds 2 --candidate-epochs 5 \
  --held-out-frac 0.1 --device cpu --seed 2304 --profile
```

That pre-integration profile identified analytical Student-t CDF construction
as 1.426 seconds of avoidable training work. The density path now skips that
unused CDF while prediction and validation retain it. A fresh integrated
profile is reported below. Validation remains at every epoch because reducing
its frequency changes early stopping and best epoch selection, and therefore
would not preserve the objective.

The audit found a correctness bug: sequential candidates reset the parent
NumPy RNG while worker candidates reset only child RNGs. Consequently, CMA
asked different candidates after generation one for `n_workers=1` and
`n_workers=2`. Candidate execution now saves and restores parent NumPy and
PyTorch RNG state. The complete 16-evaluation objective trace is identical:

```text
ae478f6ad4effd04b2f24ec956ce761a0ac3b49fa81ae7cc5d1168a667d73aa6
```

## Measured scheduling

| CPU workers | Search wall time | Generations 2-4 | Steady candidates/s | Default-budget projection |
|---:|---:|---:|---:|---:|
| 1 | 4.145 s | 2.682 s | 4.474 | 447.57 s |
| 2 | 4.237 s | 1.390 s | 8.636 | 233.69 s |

Two spawned workers are 1.93x faster after the first-generation startup cost.
The four-generation total is 2.2% slower because the 2.10-second spawn cost is
not amortized. The default-budget figures extrapolate measured steady-state
throughput to 50 generations by 40 candidates and add measured startup; they
are projections, not completed default-budget runs, and exclude final held-out
retraining. Under this bounded workload the projected speedup is 1.92x.

A separate two-candidate cache probe held horizon, window, target, and batch
shape fixed while changing learning rate. Prepared-fold lookup fell from
0.012512 seconds to 0.0000026 seconds, with the same tensors and deterministic
candidate seeding. This is a fold-preparation microbenchmark, not an end-to-end
4,800x training claim; the observed CMA sample had no rounded preprocessing-key
collisions.

The scheduler now also:

- forces one numerical thread per candidate process to prevent BLAS/PyTorch
  oversubscription;
- permits process workers only on CPU, avoiding independent CUDA/MPS processes
  contending for one accelerator;
- caches at most one immutable prepared-fold set keyed by every preprocessing
  input and reuses exact duplicate candidate results;
- schedules duplicate candidates once per generation;
- retains completed worker results and recomputes only missing candidates after
  a process-pool failure;
- serializes and restores parent NumPy and PyTorch RNG states so a resumed CMA
  run continues the same candidate sequence;
- reports candidate, fold-building, coverage, generation, and serialization
  timings plus an objective-trace SHA-256 and measured default-budget scaling.

`--profile` writes `cma_profile.prof` and `cma_profile.json` in the run
directory. For multiple workers, cProfile covers parent orchestration and the
JSON performance report contains child candidate durations.

On Apple Silicon, `--device auto` selects CPU because the measured bounded
20,000- and 150,000-row epochs were faster there than on MPS. MPS remains
available through an explicit `--device mps` request.

## Integrated end-to-end profile

The final integrated pipeline was run from process startup through bounded
Parquet loading, four CMA candidates, two folds, three epochs, state output,
best-config held-out retraining, and profile serialization. Both sizes used the
same seed and objective; these are complete bounded executions, not isolated
training-step microbenchmarks.

| Selected rows | External wall | CMA search | cProfile total | Train steps | Objective hash |
|---:|---:|---:|---:|---:|---|
| 20,000 | 1.74 s | 0.823 s | 0.948 s | 0.277 s / 63 | `bf4a3926c4f695598de27806dda91905ed0dd3a776963ef4aa1e371b8b9bab39` |
| 150,000 | 2.90 s | 1.686 s | 2.136 s | 1.221 s / 319 | `262ee98d22f6acb061b7288ee66562bfdb2163ca91e7d5b0546900b1628f4414` |

The 150,000-row profile attributes 0.539 seconds to PFP training forward,
0.466 seconds to backward, 0.168 seconds to nine fold constructions, and 0.116
seconds to 22 validations. The training CDF no longer appears as a hotspot.
Profiled search projections are recorded by the tool but should not be treated
as unprofiled runtime forecasts because cProfile adds instrumentation overhead.

A separate two-worker spawn run at 20,000 rows produced the same objective
trace hash, `bf4a3926c4f695598de27806dda91905ed0dd3a776963ef4aa1e371b8b9bab39`,
and the same held-out metrics as one worker. Its one-generation search took
2.381 seconds versus 0.823 profiled seconds for one worker, so process startup
is not worthwhile for this tiny budget; the multi-generation steady-state
measurements above are the appropriate basis for worker scaling.

## Apple Silicon worker scaling

The host reports 16 physical and logical CPUs. A 150,000-row, two-generation,
population-16 run with two folds and ten epochs measured 28.43, 18.85, 13.91,
and 13.65 seconds at one, two, four, and eight workers. Eight workers were
2.08x faster end to end than one; improvement beyond four workers was only
1.9%, consistent with memory-bandwidth saturation. All runs produced objective
trace hash `47ea319fce4c7248d2e0ae994127f1971ac78583d96af0247cb9043563bd8e08`.

Twelve workers were also tested on a smaller 30,000-row workload and were
slower than four because process spawn and memory pressure dominated. Automatic
selection therefore uses one worker below one million selected-row epoch-fold
work units. Larger searches use half the available CPUs, capped at eight and
at the population size. Explicit `--n-workers 12` remains supported. The public API
and CLI now default to `auto`; each candidate process remains single-threaded,
so probabilistic computation and the CMA objective are unchanged.

A fresh single-worker cProfile of the bounded 150,000-row reference run recorded
3.765 seconds total and 1.310 seconds in 319 training steps. This confirms that
candidate training, rather than Parquet input, is the remaining serial hotspot;
process-level candidate scheduling is the accuracy-preserving parallel boundary.

## Apple core and intra-op scaling

The development machine has 16 physical/logical cores: 12 performance cores
and four efficiency cores (`hw.perflevel0.logicalcpu=12`,
`hw.perflevel1.logicalcpu=4`). More cores do not imply that one small BNN
candidate should use all of them. A 150,000-row analytical PFP step benchmark
with batch size 2,048 measured 5.34, 4.64, 4.08, 5.92, 8.12, and 6.86 ms at
1, 2, 4, 8, 12, and 16 intra-op threads respectively. Four threads were 1.31x
faster than one; 12 threads were 1.52x slower. The matrices are too small to
amortize broad intra-op scheduling.

Candidate-process scaling was measured end to end on 30,000 rows, 3
generations, population 16, two folds, and three epochs. Wall times at 1, 2, 4,
8, 12, and 16 workers were 6.49, 6.77, 7.85, 11.45, 11.39, and 11.98 seconds.
All produced objective hash
`291a7a2cee07ceaf8df18a00af5326f9e35a0ede7f3ab14ed3dd3b257b1077e6`.
For this bounded job, macOS spawn and per-process imports dominate, so one
worker is correct. Parallel workers benefit only longer candidate workloads
where startup is amortized; the scheduler intentionally keeps one numerical
thread per worker to avoid oversubscription and preserve cross-worker results.

A cProfile run of 714 training steps attributed 1.823 seconds to backward,
1.621 seconds to analytical PFP forward, and 0.734 seconds to the separate
per-parameter finite-gradient scan. Gradient clipping already computes the
global norm, so clipped training now requests PyTorch's non-finite check in
that same operation instead of scanning every gradient twice. Unclipped
training retains the parameter-naming diagnostic. The bounded CMA wall time
was 6.49 seconds before and 6.16 seconds after in one run while retaining the
exact objective hash. This small single-run difference is not evidence of a
stable wall-clock improvement; the change removes duplicated validation work.

`scripts/benchmark_pfp.py` accepts `--cpu-threads`, `--batch-sizes`, and
`--profile` so the topology conclusion can be reproduced without changing the
training configuration.
