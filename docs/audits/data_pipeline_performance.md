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
selecting a tail. At 20,000 rows this took 0.024230 s and increased resident RSS
by 411.484 MiB. Bounded Parquet loading, including a streaming single-market
check before applying the tail, took 0.013611 s and 18.156 MiB: 1.78x faster.
At 150,000 rows it was 1.54x faster. The market check is required so a tail
cannot silently hide an unfiltered second exchange, symbol, or timeframe.

cProfile identified repeated OHLCV log-return calculation and NumPy percentile
partitioning as the main preprocessing costs. Fusing train-stat fitting with
transformation removes the duplicate return pass while preserving train-only
statistics and byte-identical features/targets. Speedups were 1.26x at 20,000
rows and 1.11x at 150,000 rows; the 150,000-row retained RSS delta fell from
16.484 MiB to 3.453 MiB.

Gap masking used convolution with cost proportional to both row count and
`lookback + horizon`. An equivalent prefix sum makes it linear in rows. The
measured speedup was 6.58x at 150,000 rows; a 200,000-row, 3,500-span regression
test guards against reintroducing the convolution.

Window construction forced a full float32 copy and a second copy for an all-true
gap mask. Returning the existing stride view until the tensor loader's required
contiguous materialization removed a 61.781 MiB intermediate at 150,000 rows and
was 21.41x faster. Output equality and view lifetime are tested exactly.

Repeated setup of an identical CMA preprocessing configuration now reuses one process-local fold
cache. The cache key includes every preprocessing parameter, batch size, fold
count, and DataFrame identity, and is cleared when worker data changes. A single
entry bounds retained memory. The repeated setup speedup was 104.37x at 20,000
rows and 731.56x at 150,000 rows. New candidate configurations still rebuild
folds, so no optimization-state or chronology is shared between different
candidates.

Loader iteration was 0.001147 s at 20,000 rows and 0.007502 s at 150,000 rows.
It was not a leading setup hotspot and its deterministic shuffle semantics were
left unchanged.
