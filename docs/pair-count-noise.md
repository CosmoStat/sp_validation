# Pair-count shape noise

The shape noise of ξ±'s analytic covariance comes from the weighted pair counts of the catalogue itself, measured by `sp_validation.pair_counts` on the θ grid of each covariance.
It reads only positions, weights and bin labels, so the counts depend on no shape, blind or cosmology.
OneCovariance's own estimate, A n² π(θ₂² − θ₁²) pairs of galaxies uniform over the survey area, misses mask holes and the spatial pattern of the weights.
The sample-variance, mixed, non-Gaussian and super-sample terms are OneCovariance's either way.

`covariance.shape_noise: analytic` in a workflow config keeps the uniform estimate.
Covariance file names don't say which one they used: changing the setting reruns `covariance_ini` and what follows.

## The noise term

For two bins with per-component dispersions s₁ and s₂, and pairs counted once,

- W = Σ wᵢwⱼ and Q = Σ (wᵢwⱼ)²;
- the shape-noise variance of ξ₊ or ξ₋ is 2 s₁² s₂² Q/W², zero between ξ₊ and ξ₋ and between different pairs of bins.

OneCovariance computes s₁² s₂² (δ₁δ₂ + δ₁δ₂) · 2/N from a tabulated count N.
Both products of Kronecker deltas survive for a bin with itself, and one does for two different bins, so the count that gives the variance above is

- **N = 2 W²/Q for a bin with itself**,
- **N = W²/Q for two bins**.

These are the `effective` counts of the JSON file; W, Q and the raw count are beside them.
`test_pair_counts.py` runs OneCovariance's table reader and noise term on them, with the signal terms set to zero, and recovers 2 s₁² s₂² Q/W² for every pair of bins.

The survey record's `sigma_e` is the per-component s; the total dispersion is √2 s.

## The θ grid

OneCovariance uses a table as it is when its θ are the centres of the covariance's bins, and otherwise sums counts until they match, which is wrong for effective counts.
So the file carries the geometric bin centres, not mean separations, and each grid is counted separately.
