"""Phase spectra for the finite-cell high-order reconstruction."""

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from scipy import fft

from ..atmosphere import (
    frozen_flow_frequency,
    project_atmosphere,
    von_karman_spectrum,
)
from ._tail import _shell_strips, _tail_lags


@dataclass(frozen=True)
class PhaseGrid:
    period: float
    diameter: float
    lenslet_count: int
    fried: float
    outer_scale: float
    base_side: int
    fx: np.ndarray
    fy: np.ndarray
    kernel_side: int

    @property
    def spacing(self):
        return 1 / self.period


@dataclass(frozen=True)
class PhaseLayer:
    height: float
    cone_scale: float
    weight: float
    power: np.ndarray
    gradient: np.ndarray
    temporal: np.ndarray
    footprints: np.ndarray
    residual_shift: np.ndarray | None = None
    wind_speed: float = 0.0
    wind_direction: float = 0.0


def science_azimuths(sources):
    """Return field azimuths in radians, using zero at the field centre."""
    directions = sources.directions.to_value(u.rad)
    azimuths = np.arctan2(directions[:, 1], directions[:, 0])
    azimuths[np.all(directions == 0, axis=1)] = 0
    return azimuths


class AtmosphericPhaseModel:
    """Uncorrected turbulent phase power and frozen-flow winds for HO prediction."""

    @staticmethod
    def prepare(config, period, pitch, lenslet_count, wavelength, optical_side):
        """Return the phase grid and a one-pass iterator over projected layers.

        Each layer supplies height, normalized weight, phase power per bin,
        wind speed in metres per second, direction in radians, and signed
        frequencies in Hz. The period, lenslet pitch and wavelength are in metres.
        """
        atmosphere, _ = project_atmosphere(
            config.atmosphere, config.telescope.zenith_angle
        )
        diameter = config.telescope.diameter.to_value(u.m)
        if any(
            getattr(atmosphere, name) is None
            for name in (
                "outer_scale",
                "layer_weights",
                "wind_speeds",
                "wind_directions",
            )
        ):
            raise ValueError(
                "HO atmosphere requires an outer scale, layer weights and wind vectors"
            )
        layer_weights = atmosphere.layer_weights.value
        if layer_weights.sum() <= 0:
            raise ValueError("HO atmospheric layer weights must sum to positive power")
        layer_weights = layer_weights / layer_weights.sum()
        fried = atmosphere.fried_parameter.to_value(u.m) * (
            wavelength / atmosphere.reference_wavelength.to_value(u.m)
        ) ** (6 / 5)
        outer_scale = atmosphere.outer_scale.to_value(u.m)
        base, count, kernel_side = AtmosphericPhaseModel.grid_sizes(period, pitch, optical_side)
        modes = (np.arange(count) - count // 2) / period
        fx, fy = np.meshgrid(modes, modes, indexing="ij")
        power = von_karman_spectrum(fx, fy, fried, outer_scale) / period**2
        power[0] = power[:, 0] = 0
        power[count // 2, count // 2] = 0

        grid = PhaseGrid(
            period,
            diameter,
            lenslet_count,
            fried,
            outer_scale,
            base,
            fx,
            fy,
            kernel_side,
        )
        winds = zip(
            atmosphere.layer_heights,
            layer_weights,
            atmosphere.wind_speeds.to_value(u.m / u.s),
            atmosphere.wind_directions.to_value(u.rad),
            strict=True,
        )
        layers = (
            (
                height,
                weight,
                weight * power,
                wind_speed,
                wind_direction,
                frozen_flow_frequency(fx, fy, wind_speed, wind_direction),
            )
            for height, weight, wind_speed, wind_direction in winds
        )
        return grid, layers

    @staticmethod
    def grid_sizes(period, pitch, optical_side):
        """Return the lenslet period, spectral side and covariance FFT side."""
        base = round(period / pitch)
        if (
            base < 2
            or base % 2
            or not np.isclose(base * pitch, period, rtol=1e-10, atol=0)
        ):
            raise ValueError(
                "The Fourier period must contain an even integer number of lenslets"
            )
        count = 7 * base
        kernel_side = 1 << (max(count, 4 * optical_side) - 1).bit_length()
        return base, count, kernel_side

    @staticmethod
    def tail_lags(grid, side):
        """Return the unprojected unresolved lag covariance at an optical sampling."""
        lags, _, _ = _tail_lags(grid, side)
        return lags

    @staticmethod
    def tail(grid, pupil):
        """Return lag, sample/tilt and tilt/tilt moments of unresolved phase."""
        side = pupil.side
        lags, args, white = _tail_lags(grid, side)
        if len(pupil.tilt_fit) == 0:
            return lags, np.zeros_like(pupil.ramps), np.empty((0, 0))
        count = args[0]
        frequencies = (np.arange(count) - count // 2) * grid.spacing
        waves = np.exp(2j * np.pi * frequencies[:, None] * pupil.fit_axis)
        cross = np.zeros((2, side**2), dtype=complex)
        tilt = np.zeros((2, 2))
        for rows, power, indices in _shell_strips(*args):
            kernels = np.asarray(
                [waves[rows] @ fit.T @ waves.T for fit in pupil.tilt_fit]
            )
            for axis, kernel in enumerate(kernels):
                values = (power * kernel.conj()).ravel()
                cross[axis].real += np.bincount(indices, values.real, minlength=side**2)
                cross[axis].imag += np.bincount(indices, values.imag, minlength=side**2)
            tilt += np.einsum(
                "xy,ixy,jxy->ij", power, kernels, kernels.conj(), optimize=True
            ).real
        point_grid = fft.ifft2(cross.reshape(2, side, side)).real * side**2
        point = point_grid[:, pupil.x_index, pupil.y_index]
        coordinates = (pupil.points - pupil.fit_axis[0]) / np.diff(pupil.fit_axis)[0]
        nearest = np.rint(coordinates).astype(int)
        inside = np.all((nearest >= 0) & (nearest < len(pupil.fit_axis)), axis=1)
        coincident = inside & np.all(abs(coordinates - nearest) < 1e-10, axis=1)
        point[:, coincident] += (
            white * pupil.tilt_fit[:, nearest[coincident, 1], nearest[coincident, 0]]
        )
        tilt += white * np.einsum("iyx,jyx->ij", pupil.tilt_fit, pupil.tilt_fit)
        return lags, point, tilt
