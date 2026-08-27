# Mathematical contract

## Target

For final observed bar `t` and horizon `H`:

```text
y_t = log(close[t+H] / close[t])
```

The model consumes a causal feature window `x_t` and estimates a conditional distribution for `y_t`.

## Posterior family

The deterministic feature extractor produces `z = phi(x; theta)`. Append one constant coordinate for the bias:

```text
z_bar = [z, 1].
```

The location head uses:

```text
q(w) = Normal(mu, Sigma)
Sigma = L L^T.
```

Conditional on `z_bar`:

```text
m = E[f]   = z_bar^T mu
v = Var[f] = z_bar^T Sigma z_bar
            = ||z_bar^T L||^2.
```

These two moments are exact under the declared final-layer posterior.

For prior

```text
p(w) = Normal(0, sigma_p^2 I),
```

the analytical KL is:

```text
KL[q || p] = 1/2 [
    (tr(Sigma) + mu^T mu) / sigma_p^2
    - d
    + d log(sigma_p^2)
    - log det(Sigma)
].
```

Because `Sigma = L L^T`:

```text
log det(Sigma) = 2 sum_i log(L_ii).
```

## Observation model

The deterministic scale head produces positive Student-t scale `s(x)`:

```text
s = minimum_scale + softplus(raw_scale).
```

The likelihood is:

```text
y | f, x ~ StudentT(nu, location=f, scale=s(x)),  nu > 2.
```

Its conditional variance is:

```text
Var[y | f, x] = s^2 * nu / (nu - 2).
```

The implementation keeps `nu` fixed by configuration. This avoids weak scale/shape identification and keeps the likelihood contract stable.

## Sampling-free variational bound

The Student-t negative log likelihood contains:

```text
(nu+1)/2 * log(1 + (y-f)^2 / (nu s^2)).
```

For `f ~ Normal(m,v)`, concavity of `log(1+u)` gives:

```text
E log(1 + U) <= log(1 + E[U]).
```

Since:

```text
E[(y-f)^2] = (y-m)^2 + v,
```

an upper bound on expected negative log likelihood is:

```text
U(y;m,v,s,nu) =
    lgamma(nu/2) - lgamma((nu+1)/2)
  + 1/2 log(nu*pi)
  + log(s)
  + (nu+1)/2 * log(
        1 + ((y-m)^2 + v) / (nu*s^2)
    ).
```

The optimizer minimizes:

```text
J = mean(U) + beta * KL[q||p] / N.
```

When `v=0`, `U` equals ordinary Student-t NLL. The test suite verifies the bound against deterministic Gauss-Hermite quadrature.

## Predictive approximation

A Gaussian latent location convolved with Student-t observation noise is not generally Student-t. The code reports a moment-matched Student-t:

```text
aleatoric_variance = s^2 * nu/(nu-2)
epistemic_variance = v
total_variance      = aleatoric_variance + epistemic_variance
predictive_scale^2  = total_variance * (nu-2)/nu.
```

This approximation preserves location and variance. It does not claim to preserve every tail property of the exact convolution.

## Positive-return event

For a Student-t distribution with location `m` and scale `a`:

```text
P(Y > 0) = F_nu(m / a),
```

where `F_nu` is the standard Student-t CDF. Target normalization is scale-only, so this is the same event in normalized and raw return units.

## Calibration

After checkpoint selection, validation CRPS fits one positive multiplier `c`:

```text
calibrated_predictive_scale = c * predictive_scale.
```

The multiplier changes reported total uncertainty. It does not identify a new aleatoric/epistemic decomposition, so component standard deviations remain explicitly labeled uncalibrated.

## Exact versus approximate

| Quantity | Status |
|---|---|
| Final-layer Gaussian location moments | Exact under `q(w)` |
| Gaussian KL | Exact |
| Student-t expected-NLL expression | Deterministic Jensen bound |
| Feature extractor parameters | Point estimate |
| Weight posterior | Dense Gaussian variational approximation |
| Predictive Gaussian/Student-t convolution | Moment-matched Student-t |
| Post-hoc scale | Validation-fitted calibration approximation |

The implementation is therefore Bayesian and sampling-free, but not an exact nonlinear-network posterior.
