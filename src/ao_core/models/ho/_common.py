"""Prepare the high-order correction and schedule field batches."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
from astropy import units as u

from ...io.ini import IniSource, read_ini_array
from ..atmosphere import frozen_flow_frequency
from ._atmosphere import (
    AtmosphericPhaseModel,
    PhaseGrid,
    PhaseLayer,
)
from ._components import (
    DelayedResidualController,
    DelayedResidualResponse,
    PhaseFitReconstructor,
    PreparedReconstructor,
    ProjectedPolcController,
    SlopePrior,
    common_fit_target,
)
from ._covariance import _slope_response, sensor_mean_rows
from ._optics import NATIVE_OPTICAL_SIDE
from ._responses import GaussianDm, PreparedDm, PreparedWfs, ShackHartmannWfs

_COMA_PROJECTION_TILE = 4096
_PHASE_COMMAND_BUFFER_BYTES = 256 * 1024**2


def _phase_command_batch_size(points, common_actuators):
    return max(
        1, _PHASE_COMMAND_BUFFER_BYTES // (np.dtype(np.float64).itemsize * points * common_actuators)
    )


@dataclass(frozen=True)
class _PreparedCorrection:
    grid: PhaseGrid
    layers: list[PhaseLayer]
    sensing: PreparedWfs
    common_dm: PreparedDm
    common_rows: np.ndarray
    prior: SlopePrior
    common_control: ProjectedPolcController
    science_dm: PreparedDm | None = None
    science_reconstructor: PreparedReconstructor | None = None
    residual_control: DelayedResidualResponse | None = None

    @property
    def gain(self):
        return 0.0 if self.residual_control is None else self.residual_control.gain


def read_ho_reconstruction_settings(ini_source: IniSource) -> tuple[float, float]:
    """Read the common reconstructor's inversion floor and regularization.

    Validate the finite Shack–Hartmann sensing assumptions. Absent numerical
    settings use a relative floor of 1e-12 and zero estimator regularization.
    """
    parser = ini_source.parser
    section = "sensor_HO"
    wfs_type = parser.get(section, "WfsType", fallback="shack-hartmann").strip()
    if wfs_type.strip("'\"").casefold() != "shack-hartmann":
        raise NotImplementedError(
            f"HO PSF prediction does not support {section}.WfsType={wfs_type}"
        )
    if not parser.getboolean(section, "RemoveMeanSlopes", fallback=True):
        raise NotImplementedError(
            "HO PSF prediction requires sensor_HO.RemoveMeanSlopes"
        )
    if parser.has_option(section, "NoiseVariance") and np.any(
        read_ini_array(
            parser[section], "NoiseVariance", label="sensor_HO.NoiseVariance"
        )
    ):
        raise NotImplementedError(
            "HO PSF prediction currently requires zero injected HO noise"
        )
    regularization_key = "ReconstructionRegularization"
    if not parser.has_option(section, regularization_key):
        regularization_key = "ReconstructionNoiseFraction"
    return (
        parser.getfloat(section, "TomographicRegularizationFloor", fallback=1e-12),
        parser.getfloat(section, regularization_key, fallback=0.0),
    )


def default_common_components():
    """Supply the common-mirror components shared by HO and LO prediction."""
    return (
        ShackHartmannWfs(),
        GaussianDm(),
        PhaseFitReconstructor(),
        ProjectedPolcController(),
    )


def prepare_sensing(config, wfs):
    return wfs.prepare(
        pupil=config.pupil,
        telescope=config.telescope,
        guides=config.high_order_sources,
        lenslets=config.high_order_lenslets,
    )


def prepare_dm(config, stage, index):
    geometry = config.mirror_geometries[index] if config.mirror_geometries else None
    return stage.dm.prepare(
        config=config.mirrors[index], pupil=config.pupil, geometry=geometry
    )


def prepare_correction(
    config,
    period,
    wavelength,
    fft_side,
    components,
    *,
    dtype=np.float64,
    include_inactive_science=False,
):
    """Bind the components to a common atmospheric and sensing geometry."""
    common_stage, science_stage = components.common_stage, components.science_stage
    common_interval = (
        None
        if config.high_order_loop is None
        else config.high_order_loop.frame_interval
    )
    if common_interval is None:
        raise ValueError(
            "The common high-order loop requires gain, frame rate and delay"
        )
    residual_loop = config.residual_high_order_loop
    if science_stage is not None and residual_loop is None:
        raise ValueError(
            "A science DM requires a residual high-order loop configuration"
        )
    residual = None
    if residual_loop is not None:
        control = (
            DelayedResidualController()
            if science_stage is None
            else science_stage.control
        )
        residual = control.prepare(
            loop=residual_loop, common_frame_interval=common_interval
        )
    gain = 0.0 if residual is None else residual.gain
    if gain and science_stage is None:
        raise ValueError("An active residual high-order loop requires a science DM")

    prepared = prepare_common_correction(
        config,
        period,
        wavelength,
        fft_side,
        components.wfs,
        common_stage.dm,
        common_stage.reconstructor,
        common_stage.control,
        inversion_floor=config.inversion_floor,
        estimator_regularization=config.estimator_regularization,
        geometry=config.mirror_geometries[0] if config.mirror_geometries else None,
        dtype=dtype,
        residual=residual,
    )
    science_dm = science_reconstructor = None
    if science_stage is not None and (gain or include_inactive_science):
        science_dm = prepare_dm(config, science_stage, 1)
        science_reconstructor = science_stage.reconstructor.prepare(
            sensing=prepared.sensing, dm=science_dm, prior=prepared.prior
        )
    return replace(
        prepared,
        science_dm=science_dm,
        science_reconstructor=science_reconstructor,
        residual_control=residual,
    )


def prepare_common_correction(
    config,
    period,
    wavelength,
    fft_side,
    wfs,
    dm,
    reconstructor,
    control,
    *,
    inversion_floor,
    estimator_regularization,
    geometry=None,
    dtype=np.float64,
    residual=None,
):
    """Prepare the finite-aperture WFS, reconstructor and common mirror."""
    common_interval = config.high_order_loop.frame_interval
    target = common_fit_target(reconstructor, config.fitting)
    sensing = prepare_sensing(config, wfs)

    common_response = control.prepare(
        loop=config.high_order_loop, common_frame_interval=common_interval
    )
    lenslets = sensing._lenslets
    if period is None:
        period = 4 * config.telescope.diameter.to_value(u.m)
    grid, atmosphere_layers = AtmosphericPhaseModel.prepare(
        config, period, lenslets.pitch, lenslets.count, wavelength, fft_side
    )
    fx = u.Quantity(grid.fx, 1 / u.m, copy=False)
    fy = u.Quantity(grid.fy, 1 / u.m, copy=False)
    layers = []
    for (
        height,
        weight,
        power,
        wind_speed,
        wind_direction,
        frequencies,
    ) in atmosphere_layers:
        temporal = common_response.transfer(frequencies)
        residual_shift = (
            residual.shift(wind_speed, wind_direction)
            if residual is not None and residual.gain
            else None
        )
        slopes = sensing.layer_response(layer_height=height, fx=fx, fy=fy)
        layers.append(
            PhaseLayer(
                height.to_value(u.m),
                slopes.cone_scale,
                weight,
                power,
                slopes.gradient,
                temporal,
                slopes.footprints.to_value(u.m),
                residual_shift,
                wind_speed,
                wind_direction,
            )
        )
    prior = SlopePrior(
        grid,
        layers,
        sensing,
        inversion_floor,
        estimator_regularization,
        dtype,
    )
    common_dm = dm.prepare(
        config=config.mirrors[0], pupil=config.pupil, geometry=geometry
    )
    common = reconstructor.prepare(sensing=sensing, dm=common_dm, prior=prior)
    common_shape = (len(common_dm.actuator_positions), sensing._lenslets.slope_count)
    common_rows = common._common_matrix(target, common_shape)
    return _PreparedCorrection(
        grid, layers, sensing, common_dm, common_rows, prior, control
    )


def project_common_correction(
    config,
    coordinates,
    modes,
    kx,
    ky,
    period,
    *,
    inversion_floor,
    estimator_regularization,
):
    """Project the applied common mirror onto pupil modes on a Fourier grid.

    Coordinates are in metres; columns of modes contain the projection weights
    in the caller's units per incident phase radian. The two frequency arrays
    select points of a regular grid with spacing 1/period.
    """
    wavelength = config.atmosphere.reference_wavelength.to_value(u.m)
    correction = prepare_common_correction(
        config,
        None,
        wavelength,
        NATIVE_OPTICAL_SIDE,
        *default_common_components(),
        inversion_floor=inversion_floor,
        estimator_regularization=estimator_regularization,
    )
    projection = np.zeros(
        (modes.shape[1], len(correction.common_dm.actuator_positions))
    )
    for start in range(0, len(coordinates), _COMA_PROJECTION_TILE):
        part = slice(start, start + _COMA_PROJECTION_TILE)
        phase = correction.common_dm.phase_response(coordinates[part] * u.m)
        projection += modes[part].T @ phase

    lenslets = correction.sensing._lenslets
    weights = correction.common_rows
    means, feedback_rows = sensor_mean_rows(
        lenslets, correction.common_dm.slope_response(correction.sensing), weights
    )
    mode_rows = projection @ weights
    rows = np.concatenate((means.T, feedback_rows, mode_rows))
    feedback = feedback_rows @ means
    mode_means = mode_rows @ means
    channels = means.shape[1]

    i, j = np.rint(kx * period).astype(int), np.rint(ky * period).astype(int)
    half = 1 + max(np.max(np.abs(i)), np.max(np.abs(j)))
    frequencies = np.arange(-half, half) / period
    fx, fy = np.meshgrid(frequencies, frequencies, indexing="ij")
    grid = replace(correction.grid, period=period, fx=fx, fy=fy)
    loop = config.high_order_loop
    control = correction.common_control
    prepared = control.prepare(loop=loop, common_frame_interval=loop.frame_interval)
    result = []
    for layer in correction.layers:
        slope = correction.sensing.layer_response(
            layer_height=layer.height * u.m, fx=fx / u.m, fy=fy / u.m
        )
        transfer = prepared.transfer(
            frozen_flow_frequency(kx, ky, layer.wind_speed, layer.wind_direction)
        )
        slopes = _slope_response(
            rows, grid, replace(layer, gradient=slope.gradient), lenslets
        )
        slopes = slopes[:, i + half, j + half]
        mean_modes, _ = control.sensor_mean_response(
            transfer,
            reduced_feedback=feedback,
            atmospheric_means=slopes[:channels],
            feedback_means=slopes[channels : 2 * channels],
        )
        result.append(transfer * slopes[2 * channels :] + mode_means @ mean_modes)
    return result


@contextmanager
def _field_batches(directions, batch_size, prepare_science):
    """Yield ordered field slices and let the consumer decide when to take the fits."""
    batches = (
        slice(first, first + batch_size)
        for first in range(0, len(directions), batch_size)
    )
    if prepare_science is None:
        yield ((batch, None) for batch in batches)
        return
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ao-science-dm")

    def fit_ahead():
        batch = next(batches)
        pending = executor.submit(prepare_science, directions[batch])
        for next_batch in batches:
            upcoming = executor.submit(prepare_science, directions[next_batch])
            yield batch, pending.result
            batch, pending = next_batch, upcoming
        yield batch, pending.result

    try:
        yield fit_ahead()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
