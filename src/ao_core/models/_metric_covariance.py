"""Propagate pupil phase covariance through PSF metric responses."""

from functools import partial
from itertools import chain

import numpy as np

from ._all_order import (
    SOBOL_POWER,
    SOBOL_REPLICATES,
    SOBOL_SEED,
    RemainderQuadrature,
    quadratic_covariance,
    quadratic_response,
)


def pupil_metric_lags(indices, pupil_lags, kernels, coherence, *, device):
    """Evaluate metric covariance from streamed pupil covariances, starting at zero lag."""
    weights = coherence[None] * kernels
    zero = next(pupil_lags)
    first, second = quadratic_response(weights)
    if device == "mps":
        from ._metal_covariance import MpsQuadraticCovariance

        quadratic = MpsQuadraticCovariance(first, second)
    else:
        quadratic = partial(quadratic_covariance, first=first, second=second)
    del first, second

    model_weights = weights[None]
    metal_sobol = None
    reuse_draws = len(indices) > 1
    quadrature = RemainderQuadrature(zero[None], model_weights)
    values = []
    for frame, covariance in zip(indices, chain((zero,), pupil_lags), strict=True):
        base = quadratic(covariance)
        lag_covariances = covariance[None]
        if metal_sobol is not None:
            remainders, coarse = metal_sobol(lag_covariances)
            if not (np.isfinite(remainders).all() and np.isfinite(coarse).all()):
                metal_sobol = None
        if metal_sobol is None:
            remainders, coarse = quadrature.evaluate(
                lag_covariances,
                model_weights,
                SOBOL_POWER,
                SOBOL_REPLICATES,
                SOBOL_SEED,
                workers=4,
                reuse_draws=reuse_draws,
            )
        if (
            frame == 0
            and reuse_draws
            and device == "mps"
            and (draws := quadrature.metal_indices) is not None
        ):
            from ._metal_covariance import MpsRemainderQuadrature

            metal_sobol = MpsRemainderQuadrature(draws, weights, quadrature.proposal, 1)
        estimate = base + remainders.mean(axis=0)[0]
        if frame == 0 and (
            np.any(estimate <= 0) or np.any(base + coarse.mean(axis=0)[0] <= 0)
        ):
            raise ValueError("Nonpositive instantaneous metric variance")
        values.append(estimate)
    return np.asarray(values).T
