# Deterministic first-layer PFP profile

The first Bayesian layer receives observed features, so its input variance is
exactly zero. The general diagonal-Gaussian formula evaluated the resulting
zero matrix product on every batch. The specialized path removes only that
term; posterior weight and bias variance are unchanged.

On an Apple M4 Max with four PyTorch threads, batch size 2,048 and shape
`[2048, 30, 6] -> 128`, ten 200-iteration layer measurements were:

| path | mean per call | median per call |
|---|---:|---:|
| general zero-variance input | 0.439 ms | 0.444 ms |
| deterministic specialization | 0.309 ms | 0.309 ms |

This is a 29.6% reduction for the first-layer moment calculation. Ten complete
500-step training measurements were noisy: median step time changed from
3.746 ms to 3.646 ms (2.7%); the means were 3.750 ms and 3.777 ms, respectively.
Therefore no statistically robust end-to-end speedup is claimed. A cProfile
run of 200 steps reduced aggregate probabilistic-layer cumulative time from
0.224 s to 0.215 s. Exact output and gradient equality is covered by a test.

Physical-core discovery is also cached because CPU topology is immutable for a
process. It does not change thread-selection semantics.
