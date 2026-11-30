"""Prepare the high-order correction and schedule field batches."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from astropy import units as u

from ._atmosphere import (
    AtmosphericPhaseModel,
    PhaseGrid,
    PhaseLayer,
)
from ._components import (
    DelayedResidualController,
    DelayedResidualResponse,
    PreparedReconstructor,
    ProjectedPolcController,
    SlopePrior,
    common_fit_target,
)
from ._responses import PreparedDm, PreparedWfs


@dataclass(frozen=True)
class _PreparedCorrection:
    grid: PhaseGrid
    layers: list[PhaseLayer]
    sensing: PreparedWfs
    common_dm: PreparedDm
    common_rows: np.ndarray
    prior: SlopePrior
    common_control: ProjectedPolcController
    science_dm: PreparedDm | None
    science_reconstructor: PreparedReconstructor | None
    residual_control: DelayedResidualResponse | None

    @property
    def gain(self):
        return 0.0 if self.residual_control is None else self.residual_control.gain


def prepare_sensing(config, components):
    return components.wfs.prepare(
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

    target = common_fit_target(common_stage.reconstructor, config.fitting)
    sensing = prepare_sensing(config, components)

    common_response = common_stage.control.prepare(
        loop=config.high_order_loop, common_frame_interval=common_interval
    )
    lenslets = sensing._lenslets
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
        residual_shift = residual.shift(wind_speed, wind_direction) if gain else None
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
        config.inversion_floor,
        config.estimator_regularization,
        dtype,
    )
    common_dm = prepare_dm(config, common_stage, 0)
    common = common_stage.reconstructor.prepare(
        sensing=sensing, dm=common_dm, prior=prior
    )
    common_shape = (len(common_dm.actuator_positions), sensing._lenslets.slope_count)
    common_rows = common._common_matrix(target, common_shape)
    science_dm = science_reconstructor = None
    if science_stage is not None and (gain or include_inactive_science):
        science_dm = prepare_dm(config, science_stage, 1)
        science_reconstructor = science_stage.reconstructor.prepare(
            sensing=sensing, dm=science_dm, prior=prior
        )
    return _PreparedCorrection(
        grid,
        layers,
        sensing,
        common_dm,
        common_rows,
        prior,
        common_stage.control,
        science_dm,
        science_reconstructor,
        residual,
    )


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
