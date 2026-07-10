# Analytical PFP performance audit

System Python 3.12, PyTorch 2.12.1, Apple Silicon CPU and MPS. Model: 30 x 6 input, one 128-unit NPN hidden layer, two-output Bayesian head, Student-t density, Adam, finite-gradient diagnostics and gradient clipping. Timings synchronize MPS and exclude two warm-up steps.

## Profile finding

The training path constructed `P(up)` even though Student-t NLL consumes only location, scale, and degrees of freedom. The deterministic Student-t CDF uses an iterative incomplete-beta calculation. The pre-change torch profile for a 512-row CPU step contained 820 multiplies, 550 adds, 257 divides, 217 `where` calls, and 857 `_to_copy` calls. CDF results had no path to the density loss, so all of this graph construction was redundant.

`forward_pfp_train` now requests the same return-distribution moments without probabilities. Prediction/evaluation still calculates the same analytical CDF once. Horizon factors are non-persistent device-following buffers rather than newly allocated scalar tensors. Density values and gradients have exact parity tests; a guard test fails if the training path invokes the CDF.

## Median-style warmed wall samples

These are eight-step arithmetic means from the same process before and after; short runs are intentionally bounded, so interpret small differences cautiously.

| Device | Threads | Batch | Before ms | After ms | Speedup |
|---|---:|---:|---:|---:|---:|
| CPU | 1 | 128 | 4.648 | 2.249 | 2.07x |
| CPU | 1 | 512 | 4.530 | 1.969 | 2.30x |
| CPU | 1 | 2048 | 8.317 | 5.154 | 1.61x |
| CPU | 4 | 128 | 3.586 | 1.344 | 2.67x |
| CPU | 4 | 512 | 5.206 | 2.607 | 2.00x |
| CPU | 4 | 2048 | 7.232 | 3.797 | 1.90x |
| MPS | 1 | 128 | 17.896 | 7.975 | 2.24x |
| MPS | 1 | 512 | 17.666 | 6.070 | 2.91x |
| MPS | 1 | 2048 | 17.821 | 7.831 | 2.28x |

After optimization, cProfile over 100 CPU steps attributed 0.246/0.492 seconds to backward, 0.191 seconds cumulative to PFP forward, 0.028 seconds to Adam, 0.012 seconds to KL, 0.010 seconds to clipping, and 0.009 seconds to the named finite-gradient scan. These checks were retained because they provide required fail-fast diagnostics.

Actual complete synthetic epochs at batch 512, including host-to-device batches, took:

| Device | Rows | Epoch seconds |
|---|---:|---:|
| CPU, 1 thread | 20,000 | 0.1003 |
| CPU, 1 thread | 150,000 | 0.5694 |
| MPS | 20,000 | 0.4583 |
| MPS | 150,000 | 1.6182 |

For this small network CPU is faster than MPS because launch and transfer overhead dominates. Four CPU threads help batch 128 but hurt batch 512, so one thread and batch 512 is the bounded-data default. No compilation was retained: the dynamic Student-t special functions and diagnostic behavior make correctness risk larger than the unmeasured potential gain.
