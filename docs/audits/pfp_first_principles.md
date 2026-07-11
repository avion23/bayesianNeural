# PFP from first principles

## What the forward pass computes

Every posterior weight and bias is an independent Gaussian. The network keeps
only a mean and variance for each activation, so a batch is represented by two
dense PyTorch tensors rather than samples. For a linear layer

\[
y_j=\sum_i w_{ji}x_i+b_j,
\]

independence of the current layer's weights from its inputs gives

\[
E[y_j]=\sum_i E[w_{ji}]E[x_i]+E[b_j]
\]

and, when input coordinates are also treated as independent,

\[
Var(y_j)=\sum_i\{Var(x_i)(Var(w_{ji})+E[w_{ji}]^2)
+E[x_i]^2Var(w_{ji})\}+Var(b_j).
\]

`VariationalLayer.forward_probabilistic` implements these sums as dense
`torch.nn.functional.linear` calls. This local calculation is exact under the
stated factorization. The deterministic first layer has `Var(x)=0`; its new
specialization removes the corresponding zero matrix multiplication without
changing values, gradients, or uncertainty.

The activation is
`v(x) = r - q exp(-tau*x^2/2)`. `npn_moments` analytically integrates its first
two moments for a scalar Gaussian. Those two scalar integrals are exact. The
next layer nevertheless receives independent Gaussian marginals: the actual
bounded, non-Gaussian activations are Gaussianized and all cross-unit
covariances are discarded. Thus a multilayer forward is diagonal Gaussian
assumed-density filtering (ADF), not exact Bayesian inference.

The final location-head variance is treated as Gaussian epistemic variance.
Aleatoric Student-t variance is added to it, and the result is converted back
to Student-t scale by `scale^2 = variance*(nu-2)/nu`. A Gaussian convolved with
a Student-t is not Student-t, so this final distribution is explicit moment
matching. Uncertainty in the scale-head output itself is not included.

## Covariance limitation

Shared uncertain inputs induce output covariance even with factorized weights:
terms `E[w_ji] E[w_jk] Cov(x_i,x_k)` are absent from the diagonal formula.
Later nonlinearities make those omitted terms affect marginal variances too.
As a deterministic reference calculation, 96-point tensor Gauss-Hermite
quadrature for two standard Gaussian inputs with correlation 0.8 gives NPN
activation covariance 0.18218 and marginal variance 0.30940. Diagonal ADF
represents that covariance as zero. This constructed case demonstrates a
potentially material approximation; it does not measure error on the learned
Bitcoin network. Full covariance costs quadratic state and substantially more
matrix work, so it should only replace the diagonal representation after a
deterministic-quadrature ablation shows out-of-sample benefit.

## Relationship to other algorithms

This is closely related to assumed-density filtering, expectation propagation,
moment propagation in natural-parameter networks, the extended/unscented
Kalman family, and interval/static uncertainty propagation. Unlike an EKF it
does not linearize this activation; unlike an unscented transform it uses no
sigma points; unlike Monte Carlo variational inference it draws no samples.

The implementation is array-oriented: PyTorch, not NumPy, owns training tensors,
BLAS matrix multiplications, automatic differentiation, optimizer state, and
device placement. NumPy is used in preprocessing and deterministic reference
tests. Dense batched structure-of-arrays (`mean` and `variance`) is compatible
with data-oriented design, but the complete Python `nn.Module`/dictionary
training system is not a strict data-oriented engine. Runtime is compute and
autograd limited, not a row-by-row Python or disk loop.

## Profile

On the audited Apple Silicon host, ten warmed 50-step runs (batch 2,048, four
intra-op threads) measured 4.379 ms/step before and 4.347 ms/step after the
deterministic-first-layer specialization. The 0.7% mean difference is smaller
than run-to-run noise and is not claimed as a speedup. `cProfile` of the new
path attributed 1.022 s of 2.286 s training-step cumulative time to autograd
backward and 0.935 s to `forward_pfp_train` over 520 steps. The specialization
is retained because it removes provably redundant work and has bitwise output
and gradient equivalence tests, not because this bounded profile proves a
wall-clock gain.
