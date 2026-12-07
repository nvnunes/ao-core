"""Propagate pupil phase covariance through PSF metric responses."""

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
from ._dispatch import dispatch


def _prepare_cpu_remainder(quadrature, weights, reuse_draws):
    model_weights = weights[None]

    def evaluate(frame, covariance):
        return quadrature.evaluate(
            covariance[None],
            model_weights,
            SOBOL_POWER,
            SOBOL_REPLICATES,
            SOBOL_SEED,
            workers=4,
            reuse_draws=reuse_draws,
        )

    return evaluate


def _prepare_cpu_metric_covariance(
    first, second, quadrature, weights, reuse_draws, *, precision
):
    dtype = np.dtype(precision)
    first = first.astype(dtype, copy=False)
    second = second.astype(dtype, copy=False)

    def contract(covariance):
        return quadratic_covariance(covariance.astype(dtype, copy=False), first, second)

    return contract, _prepare_cpu_remainder(quadrature, weights, reuse_draws)


def _prepare_mps_metric_covariance(first, second, quadrature, weights, reuse_draws):
    from ._metal_covariance import MpsQuadraticCovariance, MpsRemainderQuadrature

    evaluate_cpu = _prepare_cpu_remainder(quadrature, weights, reuse_draws)
    evaluate_metal = None

    def evaluate(frame, covariance):
        nonlocal evaluate_metal
        if evaluate_metal is not None:
            fine, coarse = evaluate_metal(covariance[None])
            if np.isfinite(fine).all() and np.isfinite(coarse).all():
                return fine, coarse
            evaluate_metal = None

        fine, coarse = evaluate_cpu(frame, covariance)
        # The CPU zero-lag evaluation prepares the draws reused on Metal.
        if frame == 0 and reuse_draws and (draws := quadrature.metal_indices) is not None:
            evaluate_metal = MpsRemainderQuadrature.prepare(
                draws, weights, quadrature.proposal, 1,
            )
        return fine, coarse

    return MpsQuadraticCovariance(first, second), evaluate


def pupil_metric_lags(indices, pupil_lags, kernels, coherence, *, device):
    """Evaluate metric covariance from streamed pupil covariances, starting at zero lag."""
    weights = coherence[None] * kernels
    zero = next(pupil_lags)
    first, second = quadratic_response(weights)
    precision = "float32" if device == "mps" else zero.dtype.name
    methods = {
        ("cpu", "float32"): _prepare_cpu_metric_covariance,
        ("cpu", "float64"): _prepare_cpu_metric_covariance,
        ("mps", "float32"): _prepare_mps_metric_covariance,
    }
    quadrature = RemainderQuadrature(zero[None], weights[None])
    quadratic, remainder = dispatch(
        device, precision, methods, first, second, quadrature, weights, len(indices) > 1,
    )
    del first, second

    values = []
    for frame, covariance in zip(indices, chain((zero,), pupil_lags), strict=True):
        base = quadratic(covariance)
        remainders, coarse = remainder(frame, covariance)
        estimate = base + remainders.mean(axis=0)[0]
        if frame == 0 and (
            np.any(estimate <= 0) or np.any(base + coarse.mean(axis=0)[0] <= 0)
        ):
            raise ValueError("Nonpositive instantaneous metric variance")
        values.append(estimate)
    return np.asarray(values).T
