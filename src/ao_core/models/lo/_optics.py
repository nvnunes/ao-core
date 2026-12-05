"""Pupil modes and detector calibration for calculated low-order prediction.

All lengths come from the physical sampled pupil. Fourier padding resolves
detector integration; it does not define an additional telescope diameter.
The six coma shapes have unit pupil RMS in order 3/5/7, with x then y axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from astropy import units as u
from scipy.fft import fft2
from scipy.special import eval_jacobi

from ..config import Pupil
from ..optics import SuppliedImageModalResponse

_COMA_ORDERS = (3, 5, 7)
_RADIANS_TO_MAS = u.rad.to(u.mas)


@dataclass(frozen=True, eq=False)
class _PupilModes:
    """Physical pupil coordinates and phase projections in common axis order.

    ``coordinates`` lists illuminated samples as (x,y) metres in column-major
    pupil order. ``tilt`` maps phase radians at the reference wavelength to
    angular tilt in mas. ``coma`` contains unit-RMS OPD shapes as columns.
    """

    amplitude: np.ndarray
    pitch: float
    coordinates: np.ndarray
    illuminated: np.ndarray
    tilt: np.ndarray
    coma: np.ndarray

    @property
    def support(self) -> float:
        """Return the physical width of the supplied array in metres."""
        return len(self.amplitude) * self.pitch


@dataclass(frozen=True, eq=False)
class _OpticalCalibration:
    """Detector geometry and reference centroid scale, independent of the DM.

    ``centroid_scale`` is mas per centroid pixel. ``fine_pixel_scale`` is
    the Fourier-plane sampling in mas, while ``detector_pixel_scale`` is the
    physical detector sampling in mas per pixel. The diffraction calculation
    uses noiseless reference spots before detector thresholding.
    """

    response: SuppliedImageModalResponse
    centroid_scale: float
    fine_pixel_scale: float
    detector_pixel_scale: float

    @cached_property
    def kernels(self):
        """Prepare the modal kernels shared by guide measurements."""
        return self.response.kernel_otfs()


def prepare_pupil_modes(
    pupil: Pupil, diameter: u.Quantity, phase_wavelength: u.Quantity
) -> _PupilModes:
    """Prepare the pupil tilt weights and orthogonal coma modes for LO models.

    Supply a centred, square binary pupil with physical pitch, its telescope
    diameter, and the phase reference wavelength. Both lengths are quantities.
    """
    amplitude = np.array(pupil.amplitude, dtype=float, copy=True)
    if amplitude.shape[0] != amplitude.shape[1] or len(amplitude) % 2:
        raise ValueError("Analytical requires an even square sampled pupil")
    if not np.all((amplitude == 0) | (amplitude == 1)):
        raise ValueError("Analytical requires a binary 0/1 pupil")
    pitch = float(pupil.pitch.to_value(u.m))
    diameter = float(diameter.to_value(u.m))
    wavelength = float(phase_wavelength.to_value(u.m))
    illuminated = np.flatnonzero(amplitude.ravel(order="F") > 0)
    if len(illuminated) < 9:
        raise ValueError("Pupil has too few illuminated samples for coma orders 3/5/7")
    side = len(amplitude)
    coordinates = (
        np.column_stack((illuminated // side, illuminated % side)) - (side - 1) / 2
    ) * pitch
    if not np.allclose(coordinates.mean(axis=0), 0, rtol=0, atol=pitch * 1e-10):
        raise ValueError("Analytical requires a centred pupil")
    low_modes = np.column_stack((np.ones(len(coordinates)), coordinates * 4 / diameter))
    tilt = np.linalg.pinv(low_modes[:, 1:])
    tilt *= wavelength / (2 * np.pi) * 4 / diameter * _RADIANS_TO_MAS

    xy = coordinates / (diameter / 2)
    radius_squared = np.sum(xy**2, axis=1)
    raw_coma = np.column_stack(
        [
            xy[:, axis] * eval_jacobi((order - 1) // 2, 0, 1, 2 * radius_squared - 1)
            for order in _COMA_ORDERS
            for axis in (0, 1)
        ]
    )
    raw_coma -= low_modes @ np.linalg.lstsq(low_modes, raw_coma, rcond=None)[0]
    coma, triangular = np.linalg.qr(raw_coma, mode="reduced")
    if np.min(np.abs(np.diag(triangular))) < 1e-12:
        raise ValueError("Pupil cannot resolve the six retained coma modes")
    coma *= np.sign(np.diag(triangular))[None] * np.sqrt(len(illuminated))
    return _PupilModes(amplitude, pitch, coordinates, illuminated, tilt, coma)


def _detector_sampling(
    pupil: _PupilModes, wavelength: float, detector_pixel: float, detector_side: int
) -> tuple[int, float]:
    """Resolve Fourier sampling and the detector's physical angular extent.

    Retain the diffraction FFT/bin prescription. Reject detector sampling
    without a commensurate grid rather than select another integration recipe.
    Supplied NGS image sampling is independent of this detector calibration.
    """
    if type(detector_side) is not int or detector_side < 1:
        raise ValueError("Analytical requires a positive integer detector window")
    pixels_per_sample = wavelength / pupil.pitch * _RADIANS_TO_MAS / detector_pixel
    if detector_side > pixels_per_sample:
        raise ValueError("Detector window exceeds the pupil-sampling angular field")
    minimum = int(np.ceil(2 * len(pupil.amplitude) / pixels_per_sample))
    minimum += minimum % 2
    for block in range(max(2, minimum), 2 * max(2, minimum) + 1, 2):
        requested = block * pixels_per_sample
        size = int(2 * round(requested / 2))
        if size >= detector_side * block and np.isclose(
            size, requested, rtol=1e-8, atol=0
        ):
            return size, block * detector_side
    raise ValueError(
        "Detector sampling is not supported by the reference FFT/bin calibration"
    )


def _prepare_optical_calibration(
    pupil: _PupilModes,
    sensing_wavelength: u.Quantity,
    detector_pixel_scale: u.Quantity,
    detector_side: int,
) -> _OpticalCalibration:
    """Prepare modal optical kernels and calibrate mas per centroid pixel."""
    wavelength = float(sensing_wavelength.to_value(u.m))
    detector_pixel = float(detector_pixel_scale.to_value(u.mas / u.pix))
    fft_size, field_crop = _detector_sampling(
        pupil, wavelength, detector_pixel, detector_side
    )
    side = len(pupil.amplitude)
    modes = np.zeros((side**2, len(pupil.coma.T)))
    modes[pupil.illuminated] = pupil.coma
    response = SuppliedImageModalResponse(
        pupil.amplitude,
        modes.reshape(side, side, -1, order="F"),
        fft_size=fft_size,
        field_crop=field_crop,
        detector_side=detector_side,
        phase_per_unit_rad=2 * np.pi / wavelength * 1e-9,
    )
    offsets = np.arange(3) * detector_pixel / 4
    x = (np.arange(side) - (side - 1) / 2) * pupil.pitch
    centroid_x = np.tile(
        np.arange(detector_side) - (detector_side - 1) / 2, detector_side
    )
    centroids = []
    for offset in offsets:
        phase = 2 * np.pi / wavelength * offset / _RADIANS_TO_MAS * x[None]
        image = (
            abs(fft2(response.field * np.exp(1j * phase), s=(fft_size, fft_size))) ** 2
        )
        flux = response.bin(image)
        centroids.append(float(flux @ centroid_x / flux.sum()))
    centroid_scale = 1 / np.polyfit(offsets, centroids, 1)[0]
    if not np.isfinite(centroid_scale) or centroid_scale <= 0:
        raise ValueError("Diffraction centroid calibration must have positive response")
    return _OpticalCalibration(
        response,
        float(centroid_scale),
        wavelength / (pupil.pitch * fft_size) * _RADIANS_TO_MAS,
        detector_pixel,
    )
