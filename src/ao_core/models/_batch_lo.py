"""Prepare each asterism's control and covariance fields once per request."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from astropy import units as u

from .ho import HoPsfModel
from .lo import LoBlurModel, LoBlurRequest
from .lo._analytical import (
    _LoSamplingInputs,
    _prepare_lo_atmosphere_and_pupil,
    prepare_analytical_geometry,
    prepare_residual_coma,
)
from .lo._optics import _COMA_ORDERS
from .lo._supplied import (
    FilteredLoCovariances,
    _fitted_blur_model,
    _fitted_covariance_blocks,
    _guide_lo_query,
    _solve_fitted_control,
)


@dataclass(frozen=True)
class PreparedLo:
    blur: LoBlurModel
    control: object
    terms: object
    residual: object
    breakdown: object
    sensing: object
    sampling: _LoSamplingInputs | None


def prepare_lo(model, settings, inputs, configs, *, breakdown, diagnostics, sampling):
    """Prepare compact field covariances and one control solution per asterism."""
    lo = LoBlurModel(
        model=model.model, backend=model.backend, precision=model.precision, cache=model.cache,
    )
    if inputs.lo is None:
        return _prepare_analytical_lo(
            lo,
            settings,
            inputs.ngs_ho,
            configs,
            breakdown=breakdown,
            diagnostics=diagnostics,
            sampling=sampling,
        )
    return _prepare_fitted_lo(
        lo,
        inputs.lo,
        configs,
        breakdown=breakdown,
        sampling=sampling,
    )


def _prepare_analytical_lo(
    lo, settings, ngs_ho, configs, *, breakdown, diagnostics, sampling
):
    guide_model = None
    if ngs_ho is None and any(
        star.ho_psf is None for config in configs for star in config.ngs
    ):
        guide_model = HoPsfModel(
            model=lo.model, backend=lo.backend, precision=lo.precision, cache=lo.cache,
        )
        guide_model._request_preparation = {}
    geometry = prepare_analytical_geometry(configs[0], settings, lo.cache)
    prepared = []
    for config in configs:
        lo_request = LoBlurRequest(
            config=config,
            settings=settings,
            ngs_ho=ngs_ho,
            sensing_diagnostics=diagnostics,
        )
        state = lo._prepare_analytical(lo_request, geometry=geometry, guide_model=guide_model)
        blur = lo._analytical_blur_model(state)
        blocks = state.covariances.filtered_covariances(
            state.stars,
            config.science_sources.directions.to_value(u.arcsec),
            state.control.scalar_feedback.strengths,
            error_breakdown=breakdown,
        )
        terms, residual, error = blur._field_covariances(
            state.control,
            blocks,
            state.variances,
            state.coma_responses,
        )
        prepared.append(
            PreparedLo(
                blur,
                state.control,
                terms,
                residual,
                error,
                state.sensing_diagnostics,
                state.sampling_inputs() if sampling else None,
            )
        )
    return prepared


def _prepare_fitted_lo(lo, provider, configs, *, breakdown, sampling):
    guides = [
        _guide_lo_query(
            config.low_order_sources.directions, config.low_order_sources.magnitudes
        )
        for config in configs
    ]
    inputs, tables = _lookup_guide_families(provider, guides)
    solved = [
        _solve_fitted_control(provider, guide["ngs_positions"], stars)
        for guide, stars in zip(guides, inputs, strict=True)
    ]
    fields = [config.science_sources.directions for config in configs]
    filtered = _lookup_compatible_fields(provider, guides, fields, solved)
    @cache
    def optical_geometry():
        return _prepare_lo_atmosphere_and_pupil(configs[0])

    coma_models = {}
    prepared = []
    for config, guide, field, stars, normalized, solve, covariance in zip(
        configs,
        guides,
        fields,
        inputs,
        tables,
        solved,
        filtered,
        strict=True,
    ):
        control, guide_covariance = solve
        blocks = _fitted_covariance_blocks(
            provider,
            guide["ngs_positions"],
            field,
            control,
            guide_covariance,
            error_breakdown=breakdown,
            filtered=covariance,
        )
        blur = _fitted_blur_model(
            provider, guide, stars, lo.dtype, normalized=normalized
        )
        terms, residual, error = blur._field_covariances(
            control,
            blocks,
            stars.sensing_variances,
            stars.coma_responses,
        )
        temporal = None
        if sampling:
            controller = control.controller
            rate = controller.frame_rate.to_value(u.Hz)
            frame_rate = controller.dtype.type(
                config.low_order_loop.frame_rate.to_value(u.Hz)
            )
            if rate != frame_rate:
                raise ValueError(
                    "Sampling uncertainty requires the fitted LO controller frame rate"
                )
            if stars.coma_responses.shape[1] > len(_COMA_ORDERS):
                raise ValueError("Sampling uncertainty supports coma orders 3, 5 and 7")
            key = (controller.gain, controller.delay, rate, controller.dtype)
            if key not in coma_models:
                coma_models[key] = prepare_residual_coma(
                    config, controller, optical_geometry, lo.cache,
                )
            temporal = _LoSamplingInputs(
                control=control,
                coma=coma_models[key],
                stars=guide["ngs_positions"].to_value(u.arcsec),
                variances=stars.sensing_variances,
                coma_responses=stars.coma_responses,
            )
        prepared.append(
            PreparedLo(blur, control, terms, residual, error, None, temporal)
        )
    return prepared


def _lookup_guide_families(provider, guides):
    """Query a star in the family of its asterism, even in grouped single-star requests."""
    families = defaultdict(list)
    for index, guide in enumerate(guides):
        families[guide["family"]].append(index)
    inputs = [None] * len(guides)
    tables = [None] * len(guides)
    for family, indices in families.items():
        positions = np.concatenate([guides[i]["ngs_positions"] for i in indices])
        magnitudes = np.concatenate([guides[i]["ngs_magnitudes"] for i in indices])
        query = {
            "family": family,
            "ngs_positions": positions,
            "ngs_magnitudes": magnitudes,
        }
        combined = provider.lookup_lo_inputs(**query)
        count = len(positions)
        if (
            combined.sensing_gains.shape != (count,)
            or combined.sensing_variances.shape != (count,)
            or combined.photons_per_frame.shape != (count,)
            or combined.coma_responses.ndim != 2
            or combined.coma_responses.shape[0] != count
        ):
            raise ValueError(
                "Fitted LO inputs must contain one entry per requested guide star"
            )
        normalized = (
            provider.lookup_normalized_centroid_error(**query)
            if provider.noise_model == "fourier"
            else None
        )
        if normalized is not None and len(normalized) != len(positions):
            raise ValueError(
                "Fitted Fourier tables must align with the requested guide stars"
            )
        cursor = 0
        for i in indices:
            stop = cursor + len(guides[i]["ngs_positions"])
            rows = slice(cursor, stop)
            inputs[i] = replace(
                combined,
                sensing_gains=combined.sensing_gains[rows],
                sensing_variances=combined.sensing_variances[rows],
                coma_responses=combined.coma_responses[rows],
                photons_per_frame=combined.photons_per_frame[rows],
            )
            if normalized is not None:
                tables[i] = normalized[rows]
            cursor = stop
    return inputs, tables


def _lookup_compatible_fields(provider, guides, fields, solved):
    """Share a lookup with the same feedback strengths and split it in field order."""
    groups = defaultdict(list)
    for index, (control, _) in enumerate(solved):
        strengths = control.scalar_feedback.strengths
        groups[tuple(strengths)].append(index)
    result = [None] * len(solved)
    for strength_values, indices in groups.items():
        strengths = np.asarray(
            strength_values, dtype=solved[indices[0]][0].scalar_feedback.strengths.dtype
        )
        guide_positions = np.concatenate(
            [guides[i]["ngs_positions"] for i in indices]
        )
        science_positions = np.concatenate([fields[i] for i in indices])
        blocks = provider.lookup_filtered_lo_covariances(
            feedback_strengths=strengths,
            ngs_positions=guide_positions,
            science_positions=science_positions,
        )
        if len(indices) == 1:
            result[indices[0]] = blocks
            continue
        coma_axes = blocks.filtered_coma.shape[0] // (
            len(guide_positions) * len(strengths)
        )
        star_start = field_start = 0
        for i in indices:
            star_stop = star_start + len(guides[i]["ngs_positions"]) * len(
                strengths
            )
            field_stop = field_start + len(fields[i])
            tilt = slice(2 * star_start, 2 * star_stop)
            coma = slice(coma_axes * star_start, coma_axes * star_stop)
            field = slice(2 * field_start, 2 * field_stop)
            result[i] = FilteredLoCovariances(
                filtered_tilt=blocks.filtered_tilt[tilt, tilt].copy(),
                science_filtered_tilt=blocks.science_filtered_tilt[
                    field, tilt
                ].copy(),
                filtered_coma=blocks.filtered_coma[coma, coma].copy(),
                filtered_tilt_coma=blocks.filtered_tilt_coma[tilt, coma].copy(),
                science_filtered_coma=blocks.science_filtered_coma[
                    field, coma
                ].copy(),
            )
            star_start, field_start = star_stop, field_stop
    return result
