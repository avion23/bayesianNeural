# Data pipeline performance audit

Benchmark command (system Python 3.12, no virtual environment):

```bash
/opt/homebrew/bin/python3.12 scripts/benchmark_data_pipeline.py \
  --data data/processed/btc_training.parquet \
  --rows 20000 150000 \
  --output docs/audits/data_pipeline_performance.json
```

Dataset SHA-256:
`7b5cd4a7bcb233184159e2457b390e9bf8e4a54b6621c80a91b1096bf34e2cd0`.
The JSON contains wall time, current RSS before/after, process peak RSS, and the
12 highest cumulative-time cProfile entries for every stage. RSS deltas are
resident allocator observations in a sequential worker, not isolated maximum
allocation claims.

## Measured hotspots and changes

The original bounded ingestion eagerly decoded all 3,953,512 rows before
selecting a tail. At 20,000 rows this took 0.025927 s and increased resident RSS
by 411.328 MiB. Lazy Parquet tail pushdown took 0.002000 s and 0.250 MiB: 12.96x
faster. At 150,000 rows it was 3.59x faster.

cProfile identified repeated OHLCV log-return calculation and NumPy percentile
partitioning as the main preprocessing costs. Fusing train-stat fitting with
transformation removes the duplicate return pass while preserving train-only
statistics and byte-identical features/targets. Speedups were 1.18x at 20,000
rows and 1.16x at 150,000 rows; the 150,000-row retained RSS delta fell from
18.000 MiB to 6.906 MiB.

Gap masking used convolution with cost proportional to both row count and
`lookback + horizon`. An equivalent prefix sum makes it linear in rows. The
measured speedup was 5.80x at 150,000 rows; a 200,000-row, 3,500-span regression
test guards against reintroducing the convolution.

Window construction forced a full float32 copy and a second copy for an all-true
gap mask. Returning the existing stride view until the tensor loader's required
contiguous materialization removed a 61.781 MiB intermediate at 150,000 rows and
was 19.04x faster. Output equality is tested exactly.

Repeated setup of an identical CMA candidate now reuses one process-local fold
cache. The cache key includes every preprocessing parameter, batch size, fold
count, and DataFrame identity, and is cleared when worker data changes. A single
entry bounds retained memory. The repeated setup speedup was 132.33x at 20,000
rows and 665.58x at 150,000 rows. New candidate configurations still rebuild
folds, so no optimization-state or chronology is shared between different
candidates.

Loader iteration was 0.001150 s at 20,000 rows and 0.007829 s at 150,000 rows.
It was not a leading setup hotspot and its deterministic shuffle semantics were
left unchanged.
