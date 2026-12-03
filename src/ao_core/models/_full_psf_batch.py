"""Request-local scheduling for compatible Full PSF predictions."""

from dataclasses import dataclass, field, fields, replace
from hashlib import sha256
from types import MappingProxyType

import numpy as np
from astropy import units as u

from ._batch_lo import prepare_lo
from ._full_psf import (
    FullPsfOutput,
    FullPsfPrediction,
    FullPsfRequest,
    FullPsfUncertainty,
    _apply_centroid_error_otf,
    _centroid_noise_otf,
)
from ._joint_sampling import SamplingUncertaintyModel, _exposure_noise
from ._pupil_sampling import PupilSampling
from ._units import _quantity
from .config import SourceConfig
from .ho import HoPsfModel, HoPsfPrediction, HoPsfRequest
from .ho._reduced import has_directional_modal_correction
from .lo import GaussianBlurModel, LoBlurModel, LowOrderDistribution
from .lo._temporal import _LoResponse
from .uncertainty import UncertaintyMetricPrediction


@dataclass(frozen=True)
class _FieldPoint:
    coordinates: tuple[float, float]
    # Configured science callbacks can return distinct images for repeated coordinates.
    row: int | None = None


@dataclass
class _Asterism:
    guide: object
    # Distinct coordinates in insertion order and their row in the LO arrays.
    positions: dict = field(default_factory=dict)
    # By science wavelength, the durations requested at each field point.
    requests: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Batch:
    cases: tuple
    groups: list
    case_groups: list
    case_positions: list
    fields_by_wave: dict


@dataclass(frozen=True)
class _FieldPrediction:
    psf: np.ndarray
    ho_psf: np.ndarray | None
    metadata: object
    full_flux: float
    vector_wavelength: bool
    uncertainty: FullPsfUncertainty | None


def predict_batch(
    model, *, config, lo_settings, cases, inputs, requested_outputs,
    include_uncertainty, preserve_science_rows, max_buffer_bytes=None,
):
    """Plan and check the entire request before predicting it in caller order."""
    if config.tilt_removal != "pupil_fit":
        raise ValueError("Full PSF prediction requires pupil-fit HO tilt removal")
    frame_counts, dt = _batch_frames(model, config, cases, include_uncertainty)
    grid = None
    if include_uncertainty and model.model == "full":
        duration = max(frame_counts)
        grid = duration, dt, frame_counts[duration]

    batch = _schedule_cases(
        cases, fitted=inputs.lo is not None, preserve_science_rows=preserve_science_rows
    )
    image_shape = None
    if max_buffer_bytes is not None:
        from ._batch_memory import BatchBufferPlan

        buffers = BatchBufferPlan(
            model, config, lo_settings, inputs, requested_outputs, frame_counts, grid, dt
        )
        required = buffers.peak_bytes(batch)
        if required > max_buffer_bytes:
            raise MemoryError(
                f"Batch requires an estimated {required} buffer bytes, "
                f"above max_buffer_bytes={max_buffer_bytes}"
            )
        image_shape = buffers.image_shape

    return _execute_batch(
        model, config, lo_settings, batch, inputs, requested_outputs,
        include_uncertainty, frame_counts, dt, grid, image_shape,
    )


def _execute_batch(
    model, config, lo_settings, batch, inputs, requested_outputs,
    include_uncertainty, frame_counts, dt, grid, image_shape,
):
    cases, groups = batch.cases, batch.groups
    configs = [
        _case_config(config, group.guide, tuple(group.positions)) for group in groups
    ]
    keep_diagnostics = FullPsfOutput.LO_DIAGNOSTICS in requested_outputs
    keep_distribution = (
        FullPsfOutput.DISPLACEMENT in requested_outputs or keep_diagnostics
    )
    keep_science = FullPsfOutput.SCIENCE_HO in requested_outputs
    lo_fields = prepare_lo(
        model,
        lo_settings,
        inputs,
        configs,
        breakdown=FullPsfOutput.ERROR_BREAKDOWN in requested_outputs,
        diagnostics=keep_diagnostics,
        sampling=include_uncertainty,
    )
    retained = (
        [_displacement(lo) for lo in lo_fields]
        if keep_distribution
        else [None] * len(groups)
    )
    noise_lags = (
        _batch_noise_lags(groups, lo_fields, frame_counts, dt) if include_uncertainty else None
    )
    case_results = [{} for _ in cases]
    atmospheric_lags = None
    for wave, all_positions in batch.fields_by_wave.items():
        wave_config = _science_config(config, [point.coordinates for point in all_positions], wave)
        pupil = None
        if grid is not None:
            if model.cache is None:
                pupil = PupilSampling(wave_config, wave, *grid, atmospheric_lags=atmospheric_lags)
            else:
                prepared = model.cache.get_or_compute(
                    PupilSampling.preparation_key, PupilSampling.prepare, wave_config, wave, *grid,
                    policy="ram_and_disk",
                )
                pupil = prepared.for_request(atmospheric_lags)
                del prepared
            atmospheric_lags = pupil.atmospheric_lags
        by_asterism = _predict_wavelength(
            model,
            wave_config,
            wave,
            all_positions,
            groups,
            lo_fields,
            retained,
            inputs.science_ho,
            keep_science,
            frame_counts,
            dt,
            noise_lags,
            pupil,
            image_shape,
        )
        for index, (case, group_index) in enumerate(
            zip(cases, batch.case_groups, strict=True)
        ):
            if wave in case.wavelengths.value:
                case_results[index][wave] = _assemble_case(
                    case,
                    batch.case_positions[index],
                    groups[group_index],
                    lo_fields[group_index],
                    retained[group_index],
                    by_asterism[group_index],
                    requested_outputs,
                    wave,
                    include_uncertainty,
                )
        del by_asterism, pupil
    return tuple(
        tuple(result[wave] for wave in case.wavelengths.value)
        for case, result in zip(cases, case_results, strict=True)
    )


def _batch_frames(model, config, cases, include_uncertainty):
    if not include_uncertainty:
        return {}, None
    if config.detector_origin != "geometric":
        raise ValueError("Sampling uncertainty requires a geometrically centred PSF")
    if any(case.exposures is None for case in cases):
        raise ValueError("Sampling uncertainty requires exposures for each case")
    duration = np.unique(
        np.concatenate([case.exposures.value for case in cases])
    )
    counts, dt = model._exposure_frames(config, duration * u.s)
    if model.model == "full":
        has_directional_modal_correction(config)
    return dict(zip(duration, counts, strict=True)), dt


def _schedule_cases(cases, *, fitted, preserve_science_rows):
    groups = []
    guide_index = {}
    case_groups = []
    case_positions = []
    for case in cases:
        guide = case.asterism
        if fitted != isinstance(guide, SourceConfig):
            raise ValueError(
                "Fitted LO requires asterisms with directions and magnitudes"
            )
        if fitted:
            key = tuple(
                zip(
                    map(tuple, guide.directions.value),
                    guide.magnitudes.value,
                    strict=True,
                )
            )
        else:
            key = tuple(
                (
                    tuple(star.position.value),
                    star.flux.value,
                    None
                    if star.ho_psf is None
                    else (
                        star.ho_pixel_scale.value,
                        star.ho_psf.shape,
                        sha256(star.ho_psf).digest(),
                    ),
                )
                for star in guide
            )
        if key not in guide_index:
            guide_index[key] = len(groups)
            groups.append(_Asterism(guide))
        index = guide_index[key]
        group = groups[index]
        case_groups.append(index)
        positions = tuple(
            _FieldPoint(tuple(position), row if preserve_science_rows else None)
            for row, position in enumerate(case.science_positions.value)
        )
        case_positions.append(positions)
        for position in positions:
            group.positions.setdefault(position.coordinates, len(group.positions))
            for wave in case.wavelengths.value:
                positions = group.requests.setdefault(wave, {})
                durations = positions.setdefault(position, {})
                if case.exposures is not None:
                    durations.update(dict.fromkeys(case.exposures.value))
    fields_by_wave = {}
    for group in groups:
        for wave, positions in group.requests.items():
            fields_by_wave.setdefault(wave, {}).update(dict.fromkeys(positions))
    return _Batch(
        cases, groups, case_groups, case_positions,
        {wave: tuple(positions) for wave, positions in fields_by_wave.items()},
    )


def _case_config(config, guide, positions):
    config = _science_config(config, positions, None)
    if isinstance(guide, SourceConfig):
        sources = replace(
            config.low_order_sources or SourceConfig(),
            directions=guide.directions,
            magnitudes=guide.magnitudes,
            zenith=None,
            azimuth=None,
        )
        return replace(config, low_order_sources=sources, ngs=())
    return replace(config, ngs=guide)


def _science_config(config, positions, wave):
    sources = config.science_sources or SourceConfig()
    science = replace(
        sources,
        directions=np.asarray(positions) * u.arcsec,
        wavelengths=sources.wavelengths if wave is None else [wave] * u.m,
        zenith=None,
        azimuth=None,
        magnitudes=None,
    )
    return replace(config, science_sources=science)


def _batch_noise_lags(groups, lo_fields, frame_counts, dt):
    return [
        _exposure_noise(
            lo.sampling,
            (
                np.array(
                    [
                        max(
                            frame_counts[time]
                            for points in group.requests.values()
                            for durations in points.values()
                            for time in durations
                        )
                    ]
                ),
                dt,
            ),
        )[-1]
        for group, lo in zip(groups, lo_fields, strict=True)
    ]


def _predict_wavelength(
    model,
    config,
    wave,
    all_positions,
    groups,
    lo_fields,
    retained,
    source,
    keep_science,
    frame_counts,
    dt,
    noise_lags,
    pupil,
    image_shape,
):
    ho = HoPsfModel(model=model.model, backend=model.backend, precision=model.precision, cache=model.cache)
    sampling = (
        SamplingUncertaintyModel(
            model=model.model,
            backend=model.backend,
            precision=model.precision,
        )
        if frame_counts
        else None
    )
    reduced = sampling is not None and model.model == "reduced"
    render_science = reduced and source is None
    prepared = pupil
    blurs = {}
    if render_science:
        side, period, metadata = ho._science_layout(config)
        prepared = ho._prepare_reduced(config, period, wave, side)
        full_flux = prepared.full_flux
        science_positions = config.science_sources.directions
        vector_wavelength = False
        asterisms_at_point = {position: [] for position in all_positions}
        for index, group in enumerate(groups):
            for position in group.requests.get(wave, {}):
                asterisms_at_point[position].append(index)
    else:
        ho_request = HoPsfRequest(config=config)
        image = ho._predict(ho_request, provider=source)
        if image_shape is not None and (
            any(
                actual > bound
                for actual, bound in zip(image.psfs.shape[-2:], image_shape, strict=True)
            )
            or image.psfs.dtype.itemsize > np.dtype(np.float64).itemsize
        ):
            raise ValueError("Science HO images exceed their declared buffer layout")
        science_positions = image.positions
        full_flux = image.full_flux
        vector_wavelength = bool(image.metadata.wavelength.ndim)
        if reduced:
            prepared = ho._prepare_reduced(config, None, wave, None)
        blurred = _blur_asterisms(
            model, image, all_positions, wave, groups, lo_fields, retained
        )
    del ho

    results = [{} for _ in groups]
    lo_responses = {}
    remaining = (
        [len(group.requests.get(wave, ())) for group in groups]
        if sampling is not None
        else []
    )
    dtype = np.dtype(model.precision)
    for row, position in enumerate(all_positions):
        response = None
        science_position = science_positions[row : row + 1]
        if reduced:
            response = prepared.field(
                science_position[0].to_value(u.arcsec), backend=model.backend, dtype=dtype
            )
        elif pupil is not None:
            response = pupil.field(np.asarray(position.coordinates))
        if render_science:
            science_psf = prepared.render(response, side)
            indices = asterisms_at_point[position]
        else:
            metadata = image.metadata
            if vector_wavelength:
                metadata = replace(metadata, wavelength=metadata.wavelength[row])
            science_psf = image.psfs[row]
            indices = blurred[position]
        ho_psf = science_psf if keep_science else None
        for index in indices:
            group = groups[index]
            lo = lo_fields[index]
            lo_row = group.positions[position.coordinates]
            if render_science:
                if index not in blurs:
                    blurs[index] = _prepare_science_blur(
                        model, metadata.pixel_scale, science_psf.shape, lo, retained[index]
                    )
                psf = blurs[index](science_psf[None].copy(), [lo_row])[0]
            else:
                psf = blurred[position][index]
            estimate = None
            if sampling is not None:
                if index not in lo_responses:
                    context = prepared.correction
                    lo_responses[index] = _LoResponse(lo.sampling, context.fx, context.fy)
                durations = tuple(group.requests[wave][position])
                counts = np.asarray([frame_counts[time] for time in durations])
                uncertainty_request = FullPsfRequest(
                    config=config,
                    exposures=np.asarray(durations) * u.s,
                )
                estimate = sampling.predict(
                    uncertainty_request,
                    psf[None],
                    positions=science_position,
                    metadata=metadata,
                    full_flux=full_flux,
                    lo_response=lo_responses[index],
                    noiseless=lo.residual.noiseless[lo_row : lo_row + 1],
                    exposures=(counts, dt),
                    prepared=prepared,
                    fields=(response,),
                    noise_lags=noise_lags[index],
                )
                remaining[index] -= 1
                if remaining[index] == 0:
                    del lo_responses[index]
                    if render_science:
                        del blurs[index]
            results[index][position] = _FieldPrediction(
                psf,
                ho_psf,
                metadata,
                full_flux,
                vector_wavelength,
                estimate,
            )
        del response
    return results


def _blur_asterisms(model, image, positions, wave, groups, lo_fields, retained):
    blurred = {position: {} for position in positions}
    for index, group in enumerate(groups):
        requested = group.requests.get(wave, {})
        rows = [row for row, position in enumerate(positions) if position in requested]
        if not rows:
            continue
        science_positions = [positions[row] for row in rows]
        lo_rows = [group.positions[point.coordinates] for point in science_positions]
        psfs = _blur_group(
            model,
            image,
            rows,
            lo_fields[index],
            lo_rows,
            retained[index],
        )
        for position, psf in zip(science_positions, psfs, strict=True):
            blurred[position][index] = psf
    return blurred


def _displacement(lo):
    return lo.blur.displacement_distribution(
        lo.control,
        lo.residual.noiseless,
        lo.residual.command_noise,
    )


def _blur_group(model, image, rows, lo, lo_rows, retained):
    apply_blur = _prepare_science_blur(
        model, image.metadata.pixel_scale, image.psfs.shape[-2:], lo, retained
    )
    return apply_blur(image.psfs[rows], lo_rows)


def _prepare_science_blur(model, pixel_scale, image_shape, lo, retained):
    """Prepare one asterism's blur for writable image rows at this wavelength."""
    distribution = retained if retained is not None else _displacement(lo)
    if isinstance(lo.blur, GaussianBlurModel):
        def blur(psfs, lo_rows):
            return model.apply_blur(
                ho_psfs=psfs,
                pixel_scale=pixel_scale,
                displacement_distribution=_select_distribution(distribution, lo_rows),
            )

        return blur

    height, width = image_shape
    if height != width:
        raise ValueError("Centroid-error rendering requires square PSFs.")
    pixel = _quantity(pixel_scale, u.mas, "pixel_scale", 0)
    otf = _centroid_noise_otf(distribution, pixel, 2 * width)

    def blur(psfs, lo_rows):
        psfs = psfs.astype(lo.blur.dtype, copy=False)
        _apply_centroid_error_otf(psfs, lo.residual.noiseless[lo_rows], pixel, otf)
        return psfs

    return blur


def _select_distribution(distribution, rows):
    if isinstance(distribution, LowOrderDistribution):
        return replace(distribution, covariances=distribution.covariances[rows])
    return replace(
        distribution, noiseless_covariance=distribution.noiseless_covariance[rows]
    )


def _assemble_case(case, positions, group, lo, distribution, data, requested, wave, uncertainty):
    predictions = [data[position] for position in positions]
    first = predictions[0]
    psfs = np.stack([item.psf for item in predictions])
    psfs.setflags(write=False)
    metadata = first.metadata
    if any(
        item.vector_wavelength or item.metadata.wavelength != metadata.wavelength
        for item in predictions
    ):
        metadata = replace(
            metadata,
            wavelength=u.Quantity([item.metadata.wavelength for item in predictions]),
        )
    science = None
    if FullPsfOutput.SCIENCE_HO in requested:
        ho_psfs = np.stack([item.ho_psf for item in predictions])
        ho_psfs.setflags(write=False)
        science = HoPsfPrediction(
            positions=case.science_positions,
            psfs=ho_psfs,
            metadata=metadata,
            full_flux=first.full_flux,
        )
    rows = [group.positions[point.coordinates] for point in positions]
    breakdown = None
    if lo.breakdown is not None:
        breakdown = replace(
            lo.breakdown,
            **{
                item.name: getattr(lo.breakdown, item.name)[rows]
                for item in fields(lo.breakdown)
            },
        )
    selected = (
        None if distribution is None else _select_distribution(distribution, rows)
    )
    diagnostics = None
    if FullPsfOutput.LO_DIAGNOSTICS in requested:
        terms = replace(
            lo.terms,
            science_tilt=lo.terms.science_tilt[rows],
            science_atmospheric_command=lo.terms.science_atmospheric_command[rows],
            science_ho_command=lo.terms.science_ho_command[rows],
        )
        residual = replace(
            lo.residual,
            atmospheric_residual=lo.residual.atmospheric_residual[rows],
            ho_contribution=lo.residual.ho_contribution[rows],
        )
        diagnostics = LoBlurModel.Result(
            terms=terms,
            residual_covariance=residual,
            displacement_distribution=selected,
            error_breakdown=breakdown,
            control=lo.control,
            sensing=lo.sensing,
        )
    return FullPsfPrediction(
        positions=case.science_positions,
        psfs=psfs,
        metadata=metadata,
        full_flux=first.full_flux,
        science_ho=science,
        lo_diagnostics=diagnostics,
        error_breakdown=breakdown,
        lo_covariance=lo.residual.total[rows].astype(lo.blur.dtype)
        if FullPsfOutput.LO_COVARIANCE in requested
        else None,
        displacement_distribution=selected
        if FullPsfOutput.DISPLACEMENT in requested
        else None,
        uncertainty=_assemble_uncertainty(case, positions, group.requests[wave], predictions)
        if uncertainty
        else None,
    )


def _assemble_uncertainty(case, positions, requests, predictions):
    indices = []
    for position in positions:
        durations = {time: i for i, time in enumerate(requests[position])}
        indices.append([durations[time] for time in case.exposures.value])
    metrics = {}
    for name in predictions[0].uncertainty.metrics:
        series = [item.uncertainty.metrics[name] for item in predictions]
        mean = u.Quantity([item.mean[0] for item in series])
        variance = np.stack(
            [
                item.variance[index, 0]
                for item, index in zip(series, indices, strict=True)
            ],
            axis=1,
        )
        coefficient = np.stack(
            [
                item.coefficient[index, 0]
                for item, index in zip(series, indices, strict=True)
            ],
            axis=1,
        )
        metrics[name] = UncertaintyMetricPrediction(
            _quantity(mean, mean.unit, "mean", 1),
            _quantity(variance, variance.unit, "variance", 2),
            _quantity(coefficient, coefficient.unit, "coefficient", 2),
        )
    return FullPsfUncertainty(metrics=MappingProxyType(metrics))
