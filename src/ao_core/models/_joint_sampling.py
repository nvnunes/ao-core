"""Sampling uncertainty on the convolved mean with matched HO and LO responses."""

from itertools import chain
from types import MappingProxyType
from typing import Literal

import numpy as np
from astropy import units as u

from ao_core.dispatch import Precision

from ._exposure import atmospheric_lags, sampled_lag_indices, whole_frame_counts
from ._full_psf import FullPsfUncertainty
from ._metric_covariance import pupil_metric_lags
from ._pupil_sampling import PupilSampling
from ._reference_psf import MeanPsf, mean_psf_metrics, mean_psf_tilt_hessian
from ._units import _quantity
from .control import integrator_noise_lags, reconstructed_noise_covariance
from .metrics import metric_covariance, phase_responses
from .pupil import ARCSEC
from .uncertainty import UncertaintyMetricPrediction

_METRIC_UNITS = {"sr": u.one, "ee100": u.one, "fwhm_mas": u.mas}


class SamplingUncertaintyModel:
    """Predict metric variances from the mean PSF and prepared HO and LO inputs."""

    def __init__(
        self,
        *,
        model: Literal["reduced", "full"],
        backend: str,
        precision: Precision,
    ):
        self._model = model
        self._backend = backend
        self._dtype = np.dtype(precision)

    def predict(
        self,
        request,
        psfs,
        *,
        positions,
        metadata,
        full_flux,
        lo_response,
        noiseless,
        exposures,
        prepared,
        fields,
        noise_lags,
    ) -> FullPsfUncertainty:
        """Use the convolved images and solved LO state for every exposure.

        Reduced also uses the modal optics and fields from HO preparation.
        """
        telescope = request.config.telescope
        if telescope is None or telescope.diameter is None:
            raise ValueError("Sampling uncertainty requires a telescope diameter")
        if not u.isclose(metadata.tel_diameter, telescope.diameter, rtol=1e-6):
            raise ValueError("Science PSF telescope diameter differs from the sampling configuration")
        if self._model == "reduced":
            return reduced_uncertainty(
                request,
                psfs,
                pixel_scale=metadata.pixel_scale,
                full_flux=full_flux,
                prepared=prepared,
                fields=fields,
                lo_response=lo_response,
                noiseless=noiseless,
                dtype=self._dtype,
                exposures=exposures,
                noise_lags=noise_lags,
            )
        return full_uncertainty(
            request.config,
            request.exposures,
            psfs,
            positions=positions,
            pixel_scale=metadata.pixel_scale,
            full_flux=full_flux,
            lo_response=lo_response,
            noiseless=noiseless,
            dtype=self._dtype,
            exposures=exposures,
            backend=self._backend,
            prepared=prepared,
            fields=fields,
            noise_lags=noise_lags,
        )


def _covariance_root(covariance, *, inverse=False):
    eig, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    if inverse:
        if eig.min() <= 0:
            raise ValueError("Matched LO covariance requires two resolved tilt axes")
        scales = 1 / np.sqrt(eig)
    else:
        if eig.min() < -1e-8:
            raise ValueError("Noiseless LO covariance must be positive semidefinite")
        scales = np.sqrt(np.maximum(eig, 0))
    return (vectors * scales) @ vectors.T


def _modal_lags(response, weights, frequencies, dt, frames, period):
    """Sum cross spectra at matched frequencies and recover native-frame lags."""
    bins = np.rint(frequencies * period).astype(int)
    count = round(period / dt)
    if np.max(abs(bins)) >= count / 2:
        raise ValueError("Atmospheric modes exceed the native Nyquist frequency")
    positive = np.where(bins[None] < 0, response.conj(), response)
    bins = abs(bins)
    indices = bins.argsort(kind="stable")
    bins = bins[indices]
    positive, weights = positive[:, indices], weights[indices]
    groups, starts = np.unique(bins, return_index=True)
    spectrum = np.zeros(
        (groups[-1] + 1, len(response), len(response)), dtype=response.dtype
    )
    for bin_id, first, last in zip(
        groups, starts, np.r_[starts[1:], len(bins)], strict=True
    ):
        block = positive[:, first:last]
        spectrum[bin_id] = ((block * weights[first:last]) @ block.conj().T) / 2
    spectrum[0] = 2 * spectrum[0].real
    return atmospheric_lags(spectrum, count, frames)


def _modal_response(prepared, field, lo_response, wave):
    context = prepared.correction
    modes = context.nmodes
    residual = np.empty((modes, len(context.frequencies)), dtype=complex)
    for layer in context.layer_slices:
        phase = np.exp(
            2j * np.pi * (context.spatial[layer] @ (field.position * ARCSEC))
        )
        if prepared.directional:
            high = context.field_correction(field.reconstructors, layer, 1)[0]
        else:
            high = context.common[:, layer]
        residual[2:, layer] = (context.original[2:] * phase - high) * context.scale
    residual[:2] = _lo_response(context, lo_response, field.position)
    # Convert angular tilt in mas into the first two optical phase coefficients.
    pupil = prepared.optics.pupil
    positions = pupil.coordinates - pupil.coordinates.mean(axis=0)
    slopes = pupil.basis[:2].T - pupil.basis[:2].mean(axis=1)
    ramps = np.linalg.lstsq(positions, slopes, rcond=None)[0]
    angle = ramps * wave / (2 * np.pi * ARCSEC / 1000)
    return residual, np.linalg.inv(angle)


def _lo_response(context, response, position):
    return np.concatenate(
        [
            response.layer(i, context.frequencies[layer], position)
            for i, layer in enumerate(context.layer_slices)
        ],
        axis=1,
    )


def _match_tilt(response, weights, target, *, to_phase=None):
    raw = ((response * weights) @ response.conj().T).real
    scale = _covariance_root(target)
    if to_phase is not None:
        scale = to_phase @ scale
    return (scale @ _covariance_root(raw, inverse=True)) @ response


def _image_response(optics, image, pixel, wave, *, full_flux):
    if full_flux != 1.0:
        image = image / full_flux
    reference = MeanPsf(image=image, pixel_scale=pixel)
    optical_pixel = (
        wave / (optics.size * optics.support / (optics.native_side - 1))
    ) / (ARCSEC / 1000)
    scale = reference.pixel_scale.value / optical_pixel
    normalization = scale**2 / (optics.size**2 * optics.flux)
    means, gradients = mean_psf_metrics(
        reference, optics.diffraction_norm * normalization
    )
    centre = np.arange(len(image)) - (len(image) - 1) / 2
    frequency = (
        2
        * np.pi
        * (np.arange(1 - optics.native_side, optics.native_side))
        / optics.size
    )
    waves = np.exp(-1j * centre[:, None] * frequency * scale)
    native = np.array(
        [(waves.T @ gradient @ waves) * normalization for gradient in gradients]
    )
    return (
        means,
        optics.transfer.responses(native).reshape(len(gradients), -1),
        (reference, gradients),
    )


def _metric_lags(prepared, field, image, pixel, lags, wave, dtype, *, full_flux):
    optics = prepared.optics
    means, kernels, (reference, gradients) = _image_response(
        optics, image, pixel, wave, full_flux=full_flux
    )
    var = lags[0, :2, :2]
    ramps = np.linalg.lstsq(
        optics.pupil.coordinates - optics.pupil.coordinates.mean(axis=0),
        optics.pupil.basis[:2].T - optics.pupil.basis[:2].mean(1),
        rcond=None,
    )[0]
    offsets, pairs = optics.pupil_offsets
    tilt = offsets @ ramps
    variance = ((tilt @ var) * tilt).sum(axis=-1)
    coherence = field.coherence * np.exp(-0.5 * variance[pairs])
    basis = optics.pupil.basis.copy()
    if optics.tilt is not None:
        basis[2:] -= (basis[2:] @ optics.tilt) @ optics.tilt.T
    first, second, tails = phase_responses(
        basis,
        lags[0],
        kernels,
        coherence,
        tail_order=6,
        lag_indices=optics.flat_lag.reshape(coherence.shape),
    )
    second[:, :2, :2] = mean_psf_tilt_hessian(reference, gradients, optics.pupil, wave)
    # Keep spectral preparation and optical normalization in float64.
    projection, higher = tails
    covariance = metric_covariance(
        lags.astype(dtype, copy=False),
        first.astype(dtype, copy=False),
        second.astype(dtype, copy=False),
        (projection.astype(dtype, copy=False), higher),
    )
    return means, covariance


def _exposure_noise(lo, frames):
    counts, dt = frames
    control = lo.control
    weights = control.reconstructor.value
    measured = reconstructed_noise_covariance(weights, lo.variances.to_value(u.mas**2))
    noise = integrator_noise_lags(
        control.feedback,
        measured,
        control.controller.gain,
        control.controller.delay,
        int(counts.max()),
    )
    return counts, dt, noise


def _window_variances(curve, counts, indices=None):
    variances = []
    for count in counts:
        window = 1 - np.arange(count) / count
        window[0] = 0.5
        if indices is None:
            samples = curve[:, :count]
        else:
            knots = sampled_lag_indices(count)
            selected = curve[:, np.searchsorted(indices, knots)]
            samples = np.array(
                [np.interp(np.arange(count), knots, row) for row in selected]
            )
        variances.append((2 / count) * (samples @ window))
    return variances


def reduced_uncertainty(
    request,
    psfs,
    *,
    pixel_scale,
    full_flux,
    prepared,
    fields,
    lo_response,
    noiseless,
    dtype,
    exposures,
    noise_lags,
):
    """Contract covariance of the modal HO and solved LO responses."""
    config = request.config
    frame_counts, dt = exposures
    noise = noise_lags
    frames = int(frame_counts.max())
    noise = noise[:frames]
    wind = config.atmosphere.wind_speeds.to_value(u.m / u.s)
    positive = wind[wind > 0]
    minimum = (
        0
        if not len(positive)
        else 4 * config.telescope.diameter.to_value(u.m) / positive.min()
    )
    period = int(np.ceil(max(2 * frames, minimum / dt))) * dt
    context = prepared.correction
    wave = config.science_sources.wavelengths[0].to_value(u.m)
    pixel = pixel_scale / u.pix
    means = []
    variances = []
    for i, (image, field) in enumerate(zip(psfs, fields, strict=True)):
        response, phase = _modal_response(prepared, field, lo_response, wave)
        target = noiseless[i].to_value(u.mas**2)
        response[:2] = _match_tilt(
            response[:2], context.weights, target, to_phase=phase
        )
        lags = _modal_lags(
            response, context.weights, context.frequencies, dt, frames, period
        )
        lags[:, :2, :2] += phase @ noise @ phase.T
        mean, lag_curve = _metric_lags(
            prepared, field, image, pixel, lags, wave, dtype, full_flux=full_flux
        )
        means.append(mean)
        variances.append(_window_variances(lag_curve, frame_counts))
    return _result(request.exposures, means, variances)


def _result(durations, means, variances):
    means, variances = np.asarray(means), np.asarray(variances).transpose(1, 0, 2)
    if not np.isfinite(variances).all() or np.any(variances < 0):
        raise ValueError("Invalid modeled sampling covariance")
    metrics = {}
    for i, (name, unit) in enumerate(_METRIC_UNITS.items()):
        mean = means[:, i]
        variance = variances[..., i]
        metrics[name] = UncertaintyMetricPrediction(
            _quantity(mean * unit, unit, "mean", 1),
            _quantity(variance * unit**2, unit**2, "variance", 2),
            _quantity(
                np.sqrt(variance * durations.value[:, None]) / mean * u.s**0.5,
                u.s**0.5,
                "coefficient",
                2,
            ),
        )
    return FullPsfUncertainty(metrics=MappingProxyType(metrics))


def full_uncertainty(
    config,
    durations,
    psfs,
    *,
    positions,
    pixel_scale,
    full_flux,
    lo_response,
    noiseless,
    dtype,
    exposures,
    backend,
    prepared,
    fields,
    noise_lags,
):
    """Contract Full metric covariance on the cropped 32 × 32 pupil."""
    frame_counts, _ = exposures
    noise = noise_lags
    indices = np.unique(
        np.concatenate([sampled_lag_indices(count) for count in frame_counts])
    )
    wave = config.science_sources.wavelengths[0].to_value(u.m)
    optics, context = prepared.optics, prepared.correction
    positions = positions.to_value(u.arcsec)
    means, variances = [], []
    for i, (image, position) in enumerate(zip(psfs, positions, strict=True)):
        residual_tilt = None
        if lo_response is not None:
            target = noiseless[i].to_value(u.mas**2)
            angular = _lo_response(context, lo_response, position)
            residual_tilt = _match_tilt(angular, context.weights, target)
        lags = prepared.lags(
            position, residual_tilt, indices, noise, dtype,
            field=fields[i] if fields is not None else None,
        )
        zero = next(lags)
        diagonal = zero.diagonal()
        structure = diagonal[:, None] + diagonal[None, :] - 2 * zero
        # The optical transfer already includes the high-frequency attenuation.
        coherence = optics.static_pairs * np.exp(-0.5 * (structure - optics.high_pairs))
        mean, kernels, _ = _image_response(
            optics, image, pixel_scale / u.pix, wave, full_flux=full_flux
        )
        complex_dtype = np.result_type(dtype, np.complex64)
        values = pupil_metric_lags(
            indices,
            chain((zero,), lags),
            kernels[:, optics.flat_lag]
            .reshape(len(kernels), *zero.shape)
            .astype(complex_dtype),
            coherence.astype(complex_dtype),
            device=backend,
        )
        means.append(mean)
        variances.append(_window_variances(values, frame_counts, indices))
    return _result(durations, means, variances)


def ho_uncertainty(config, prediction, exposures, *, backend):
    """Propagate tilt-removed phase covariance through the supplied HO PSFs."""
    if config.high_order_loop is None or config.high_order_loop.frame_interval is None:
        raise ValueError("HO sampling requires a resolved HO frame time")
    dt = config.high_order_loop.frame_interval.to_value(u.s)
    frames = whole_frame_counts(exposures, dt)
    wave = config.science_sources.wavelengths[0].to_value(u.m)
    prepared = PupilSampling(config, wave, float(exposures.value.max()), dt, int(frames.max()))
    return full_uncertainty(
        config,
        exposures,
        prediction.psfs,
        positions=prediction.positions,
        pixel_scale=prediction.metadata.pixel_scale,
        full_flux=prediction.full_flux,
        lo_response=None,
        noiseless=None,
        # Keep the pupil weights and the exponential in the CPU quadrature in float64.
        dtype=np.dtype(np.float64),
        exposures=(frames, dt),
        backend=backend,
        prepared=prepared,
        fields=None,
        noise_lags=None,
    ).metrics
