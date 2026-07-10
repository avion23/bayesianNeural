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
