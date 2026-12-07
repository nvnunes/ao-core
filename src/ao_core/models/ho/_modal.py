"""Modal LGS reconstruction and high-order correction."""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import numpy as np
from astropy import units as u

from ..atmosphere import frozen_flow_frequency, project_atmosphere, von_karman_spectrum
from ..config import Configuration
from ..control import polc_transfer
from ..pupil import CORRECTION_CUTOFF, ModalPupil, quadrature
from ..reconstruction import factor_modal_covariance, modal_covariance_blocks
from ..sensing import lgs_footprint_phase, modal_lgs_response

SETUP_TILE_NODES = 8192


def _required(record, name, *fields):
    if record is None or any(getattr(record, field) is None for field in fields):
        raise ValueError(f"{name} requires {', '.join(fields)}")
    return record


def project_modal_geometry(config):
    """Project the nominal atmosphere and LGS height into observing geometry."""
    atmosphere = _required(
        config.atmosphere, "Atmosphere", "reference_wavelength", "layer_heights"
    )
    atmosphere, airmass = project_atmosphere(atmosphere, config.telescope.zenith_angle)
    sources = _required(config.high_order_sources, "Beacon geometry", "height")
    return replace(
        config,
        atmosphere=atmosphere,
        high_order_sources=replace(sources, height=sources.height * airmass),
    )


def _positive_wavelength(wavelength):
    metres = float(wavelength.to_value(u.m))
    if not np.isfinite(metres) or metres <= 0:
        raise ValueError("Wavelength must be a positive finite scalar")
    return metres


def _frame_delay(value):
    if value is None or value < 1 or value % 1 != 0:
        raise ValueError("The modal controller requires a positive whole-frame delay")
    return int(value)


def _polar_response(pupil, fx, fy, angular):
    """Evaluate modal Fourier responses on polar rings, pairing opposite nodes."""
    if angular % 2:
        return pupil.response(fx, fy)
    half = angular // 2
    first_x = fx.reshape(-1, angular)[:, :half].ravel()
    first_y = fy.reshape(-1, angular)[:, :half].ravel()
    first = pupil.response(first_x, first_y).reshape(len(pupil.basis), -1, half)
    response = np.empty((*first.shape[:2], angular), dtype=first.dtype)
    response[..., :half] = first
    np.conjugate(first, out=response[..., half:])
    return response.reshape(len(pupil.basis), -1)


def _ideal_modal_lgs_factors(
    fx,
    fy,
    layer_height_m,
    beacon_height_m,
    directions_rad,
    *,
    project_pupil,
    uncontracted_modes,
):
    """Return the higher-order modal amplitudes and beacon phases for one layer.

    The spatial frequencies are in inverse metres. The beacon height and
    layer height are in metres in the supplied propagation geometry. The
    factors have shapes (higher-order mode, sample) and (beacon, sample).
    The pupil projector uses the caller's existing Fourier grid convention.
    """
    cone = 1 - layer_height_m / beacon_height_m
    modes = (uncontracted_modes if cone == 1 else project_pupil(cone * fx, cone * fy))[
        2:
    ]
    return modes, lgs_footprint_phase(fx, fy, layer_height_m, directions_rad)


class ModalHoCorrection:
    """Prepare the Reduced model's common and directional modal HO response.

    The atmosphere and LGS beacon height must already be projected into
    the observing geometry. A directional science correction uses the
    common-loop frame cadence and the residual LGS signal delayed by one
    frame. Temporal consumers can retain the same polar grid.
    """

    def __init__(
        self,
        configuration: Configuration,
        pupil: ModalPupil,
        wavelength: u.Quantity,
        radial=40,
        angular=48,
        *,
        angular_offset=0.0,
        instantaneous=False,
        compact=False,
        common_only=False,
    ):
        self.nmodes = len(pupil.basis)
        if self.nmodes < 3:
            raise ValueError("Require two tilt modes and at least one higher mode")
        fx, fy, area = quadrature(radial, angular, CORRECTION_CUTOFF, angular_offset)
        self.instantaneous = instantaneous
        self.compact = compact
        self.common_only = common_only
        factored = instantaneous or compact
        stored_modes = factored or common_only
        self.paired_temporal = compact and angular % 2 == 0
        self.angular_samples = angular
        if factored and angular % 2 == 0:
            self.angular_samples = angular // 2
            fx, fy, area = (
                values.reshape(radial, angular)[:, : self.angular_samples].ravel()
                for values in (fx, fy, area)
            )
            area *= 2

        def response_on_grid(x, y):
            if self.angular_samples != angular:
                return pupil.response(x, y)
            return _polar_response(pupil, x, y, angular)

        original = response_on_grid(fx, fy)
        atmosphere = _required(
            configuration.atmosphere,
            "Atmosphere",
            "reference_wavelength",
            "fried_parameter",
            "outer_scale",
            "layer_heights",
            "layer_weights",
            "wind_speeds",
            "wind_directions",
        )
        fitting = _required(
            configuration.fitting, "Fitting field", "directions", "weights"
        )
        high_order = _required(
            configuration.high_order_sources, "Beacon geometry", "directions", "height"
        )
        ho_loop = _required(
            configuration.high_order_loop,
            "High-order loop",
            "gain",
            "frame_rate",
            "delay_frames",
        )
        fitxy = fitting.directions.to_value(u.rad)
        fitweights = fitting.weights.value
        lgs = high_order.directions.to_value(u.rad)
        n_lgs = len(lgs)
        # Heights already refer to the supplied propagation geometry.
        beacon = float(high_order.height.to_value(u.m))
        if beacon <= 0:
            raise ValueError(
                "Modal laser measurements require a finite positive beacon height"
            )
        self.reference_wavelength_m = float(
            atmosphere.reference_wavelength.to_value(u.m)
        )
        self.scale = self.reference_wavelength_m / _positive_wavelength(wavelength)
        ho_interval = float(ho_loop.frame_interval.to_value(u.s))
        ho_delay = _frame_delay(ho_loop.delay_frames)
        density = von_karman_spectrum(
            fx,
            fy,
            float(atmosphere.fried_parameter.to_value(u.m)),
            float(atmosphere.outer_scale.to_value(u.m)),
        )
        h = self.nmodes - 2
        measurement_rows = n_lgs * h
        common_target = np.zeros((h, measurement_rows))
        covariance = np.zeros((measurement_rows, measurement_rows))
        layers = list(
            zip(
                atmosphere.layer_heights.to_value(u.m),
                atmosphere.layer_weights.value,
                atmosphere.wind_speeds.to_value(u.m / u.s),
                atmosphere.wind_directions.to_value(u.rad),
                strict=True,
            )
        )
        samples = len(fx)
        width = SETUP_TILE_NODES if compact else samples
        tiles = [
            slice(start, min(start + width, samples))
            for start in range(0, samples, width)
        ]
        total = samples * len(layers)
        layer_slices = [
            slice(i * samples, (i + 1) * samples) for i in range(len(layers))
        ]
        if stored_modes:
            # The beacons share the same contracted modal amplitudes.
            # Store the amplitudes and beacon phases once and expand per tile.
            self.lgs_modes = np.empty((h, total), complex)
            self.lgs_phase = np.empty((n_lgs, total), complex)
        else:
            # The temporal path reuses this full adjoint in every spectrum.
            self.weighted_measurement = np.empty((measurement_rows, total), complex)
        self.weights = np.empty(total)
        for selection, (height, fraction, _, _) in zip(
            layer_slices, layers, strict=True
        ):
            weights = self.weights[selection]
            weights[:] = density * fraction * area
            contracted, phase = _ideal_modal_lgs_factors(
                fx,
                fy,
                height,
                beacon,
                lgs,
                project_pupil=response_on_grid,
                uncontracted_modes=original,
            )
            if stored_modes:
                self.lgs_modes[:, selection] = contracted
                self.lgs_phase[:, selection] = phase
            else:
                modal_lgs_response(
                    contracted, phase, out=self.weighted_measurement[:, selection]
                )
            mean_phase = fitweights @ np.exp(
                2j * np.pi * height * (fitxy[:, :1] * fx + fitxy[:, 1:] * fy)
            )
            for tile in tiles:
                columns = slice(
                    selection.start + tile.start, selection.start + tile.stop
                )
                measured = (
                    self.lgs_measurement(columns)
                    if stored_modes
                    else self.weighted_measurement[:, columns]
                )
                measured_covariance, target_covariance = modal_covariance_blocks(
                    measured,
                    original[2:, tile] * mean_phase[tile],
                    weights[tile],
                    real_contraction=True,
                )
                covariance += measured_covariance
                common_target += target_covariance
                del measured
        self.inverse, self.reconstruction_factor = factor_modal_covariance(covariance)
        common_reconstructor = common_target @ self.inverse
        if factored or common_only:
            self.original = original
            if factored:
                self.delay = np.empty(total, complex)
        else:
            self.original = np.tile(original, len(layers))
            self.residual = np.empty_like(self.weighted_measurement)
        self.common = np.empty((h, total), complex)
        self.spatial = np.empty((total, 2))
        wave_nodes = np.column_stack((fx, fy))
        frequencies = np.empty(total)
        for selection, (height, _, speed, direction) in zip(
            layer_slices, layers, strict=True
        ):
            frequency = frequencies[selection]
            frequency[:] = frozen_flow_frequency(fx, fy, speed, direction)
            command = self.common[:, selection]
            for tile in tiles:
                columns = slice(
                    selection.start + tile.start, selection.start + tile.stop
                )
                measured = (
                    self.lgs_measurement(columns)
                    if stored_modes
                    else self.weighted_measurement[:, columns]
                )
                command[:, tile].view(float)[:] = common_reconstructor @ measured.view(
                    float
                )
                del measured
            command *= polc_transfer(
                frequency, float(ho_loop.gain.value), ho_interval, ho_delay
            )
            self.spatial[selection] = height * wave_nodes
            if factored or not common_only:
                z = np.exp(-2j * np.pi * frequency * ho_interval)
                if factored:
                    self.delay[selection] = z
                else:
                    measured = self.weighted_measurement[:, selection]
                    residual = self.residual[:, selection].reshape(n_lgs, h, samples)
                    np.subtract(
                        measured.reshape(n_lgs, h, samples), command[None], out=residual
                    )
                    residual *= z
                    np.conjugate(measured, out=measured)
                    measured *= self.weights[selection]
        self.frequencies = frequencies
        self.frame_interval = ho_interval
        self.layer_heights = tuple(layer[0] for layer in layers)
        self.layer_slices = layer_slices
        self.fx, self.fy = fx, fy

    def at_wavelength(self, wavelength: u.Quantity):
        """Share the fixed AO grid while applying a new science-phase scale."""
        context = copy(self)
        context.scale = self.reference_wavelength_m / _positive_wavelength(wavelength)
        return context

    def lgs_measurement(self, samples):
        """Expand the LGS responses for a tile of the factored grid."""
        modes = self.lgs_modes[:, samples]
        phase = self.lgs_phase[:, samples]
        return modal_lgs_response(modes, phase)

    def factored_residual(self, samples, common):
        """Apply the common correction and controller delay to one LGS tile."""
        residual = self.lgs_measurement(samples)
        residual.reshape(len(self.lgs_phase), self.nmodes - 2, -1)[:] -= common[None]
        residual *= self.delay[samples]
        return residual

    def _source_response(self, phase):
        if self.common_only or self.compact:
            # Factored grids store one copy of the modal responses for all layers.
            rows = phase.reshape(-1, self.original.shape[-1])
            return (self.original[:, None, :] * rows).reshape(self.nmodes, -1)
        return self.original * phase

    def ngs_ho_covariance(self, theta):
        """Return tilt-removed common-DM NGS covariance in science phase rad².

        The guide-star WFS sees the common HO correction, not the science
        direction's additional MOAO correction. The same physical modal basis
        and layer quadrature are retained; no LO command enters this shape.
        """
        if self.instantaneous:
            raise ValueError("Guide-star covariance requires the sensing grid")
        phase = np.exp(2j * np.pi * (self.spatial @ np.asarray(theta)))
        response = self._source_response(phase)
        response[:2] = 0
        response[2:] -= self.common
        return ((response * self.weights) @ response.conj().T).real * self.scale**2

    def direction_terms(self, theta):
        """Return the field phase, uncorrected modal response and HO correction."""
        if self.instantaneous or self.compact:
            raise ValueError("A factored grid requires tiled science restoration")
        phase = np.exp(2j * np.pi * (self.spatial @ theta))
        response = self._source_response(phase)
        if self.common_only:
            return phase, response, self.common
        target = (response[2:] @ self.weighted_measurement.T).real
        reconstructor = target @ self.inverse
        correction = self.common + reconstructor @ self.residual
        return phase, response, correction

    def field_reconstructors(self, directions, rings, angular):
        """Fit directional commands for a bounded batch of angular positions."""
        batch, high_modes = len(directions), self.nmodes - 2
        factored = self.instantaneous or self.compact
        target = np.zeros((batch, high_modes, self.inverse.shape[0]))
        for layer_slice in self.layer_slices:
            offset = layer_slice.start
            for ring in rings:
                nodes = slice(ring.start * angular, ring.stop * angular)
                samples = slice(offset + nodes.start, offset + nodes.stop)
                phase = np.exp(2j * np.pi * (directions @ self.spatial[samples].T))
                if factored:
                    weighted_phase = phase * self.weights[samples]
                    high = weighted_phase[:, None, :] * self.original[None, 2:, nodes]
                    measured = self.lgs_measurement(samples).view(float)
                else:
                    high = phase[:, None, :] * self.original[None, 2:, samples]
                    measured = self.weighted_measurement[:, samples].conj().view(float)
                cross = high.reshape(batch * high_modes, -1).view(float) @ measured.T
                target += cross.reshape(target.shape)
                del high, measured
        return (target @ self.inverse).reshape(batch * high_modes, -1)

    def field_correction(self, reconstructor, samples, batch):
        """Apply the directional fit to one tile of delayed residual slopes."""
        common = self.common[:, samples]
        residual = (
            self.factored_residual(samples, common)
            if self.instantaneous or self.compact
            else self.residual[:, samples]
        )
        high = (
            (reconstructor @ residual.view(float))
            .view(complex)
            .reshape(batch, self.nmodes - 2, -1)
        )
        high += common
        return high
