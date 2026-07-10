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

`cProfile` recorded 4.485 seconds in the sequential parent process. Training
steps consumed 2.786 seconds cumulatively. Analytical Student-t CDF evaluation,
primarily `_betainc_lentz`, consumed 1.426 seconds. Validation evaluation used
0.502 seconds across 152 calls. Fold preparation used 0.194 seconds. State
serialization used 0.0023 seconds across four generations. Validation remains
at every epoch because reducing its frequency changes early stopping and best
epoch selection, and therefore would not preserve the objective.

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
- caches at most two immutable prepared-fold sets keyed by every preprocessing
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
