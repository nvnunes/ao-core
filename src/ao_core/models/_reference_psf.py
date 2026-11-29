"""Image-domain metric and tilt responses for a supplied mean science PSF."""

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from scipy.fft import fft2, fftfreq, ifft2

from ._image_response import ContourOutsideCrop, contour_fwhm, refinement_matrix
from ._units import _quantity
from .pupil import ARCSEC

CONTOUR_REFINEMENT = 16


@dataclass(frozen=True, kw_only=True, eq=False)
class MeanPsf:
    """Geometrically centered, full-flux-normalized mean science PSF.

    Supply a square image with y/x axes and the nominal source at its
    geometric centre. The sum is the fraction of full-plane flux in the crop.
    The crop must contain the half-maximum contour and the 100 mas aperture.
    The angular pixel scale is in mas per pixel or equivalent units.
    """

    image: np.ndarray
    pixel_scale: u.Quantity

    def __post_init__(self):
        image = np.array(self.image, dtype=float, copy=True)
        if (
            image.ndim != 2
            or image.shape[0] != image.shape[1]
            or image.shape[0] < 3
            or not np.isfinite(image).all()
            or np.any(image < -1e-12)
            or not 0 < image.sum() <= 1 + 1e-10
        ):
            raise ValueError(
                "Mean PSF must be square, finite, and full-flux normalized"
            )
        pixel = _quantity(self.pixel_scale, u.mas / u.pix, "pixel_scale", 0)
        if pixel.value <= 0 or pixel.value * (len(image) - 1) <= 100:
            raise ValueError("Mean PSF must cover the centered 100 mas aperture")
        image.setflags(write=False)
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "pixel_scale", pixel)


def _centered_aperture(side, pixel):
    """Integrate the padded Fourier interpolant over a source-centered square."""
    centres = np.arange(side) - (side - 1) / 2
    size = side + 2 * ((side + 1) // 2)
    frequency = fftfreq(size)
    width = 100 / pixel
    integral = (width / size) * np.sinc(width * frequency)
    weights = np.cos(2 * np.pi * centres[:, None] * frequency) @ integral
    return np.outer(weights, weights)


def mean_psf_metrics(reference, diffraction_peak):
    """Measure SR, source-centered EE100 and FWHM, with their image gradients."""
    image = reference.image
    side = len(image)
    pixel = reference.pixel_scale.value
    refine = refinement_matrix(side, CONTOUR_REFINEMENT)
    y, x = np.unravel_index(image.argmax(), image.shape)
    aperture = _centered_aperture(side, pixel)
    for radius in (14, 28, 56, side):
        bounds = [
            slice(
                max(0, c - radius) * CONTOUR_REFINEMENT,
                min(side - 1, c + radius) * CONTOUR_REFINEMENT + 1,
            )
            for c in (y, x)
        ]
        yr, xr = (refine[index] for index in bounds)
        refined = yr @ image @ xr.T
        try:
            width, width_response = contour_fwhm(
                refined, pixel / CONTOUR_REFINEMENT, require_closed=True
            )
        except ContourOutsideCrop:
            continue
        iy, ix = np.unravel_index(refined.argmax(), refined.shape)
        peak_response = np.outer(yr[iy], xr[ix]) / diffraction_peak
        return np.array(
            [refined[iy, ix] / diffraction_peak, np.sum(aperture * image), width]
        ), np.array([peak_response, aperture, yr.T @ width_response @ xr])
    raise ContourOutsideCrop(
        "The supplied mean PSF must contain a closed half-maximum contour"
    )


def mean_psf_tilt_hessian(reference, responses, pupil, wavelength_m):
    """Differentiate translations of the reference image in the two tilt modes."""
    positions = pupil.coordinates - pupil.coordinates.mean(axis=0)
    slopes = pupil.basis[:2].T - pupil.basis[:2].mean(axis=1)
    ramps = np.linalg.lstsq(positions, slopes, rcond=None)[0]
    angular_shift = ramps * (wavelength_m / (2 * np.pi * ARCSEC / 1000))
    side = len(reference.image)
    pad = side // 2
    padded = np.pad(reference.image, pad)
    axis = 2 * np.pi * fftfreq(len(padded), d=reference.pixel_scale.value)
    fy, fx = np.meshgrid(axis, axis, indexing="ij")
    translation = (-1j * np.stack((fx, fy), axis=-1)) @ angular_shift
    otf = fft2(padded)
    hessian = np.empty((len(responses), 2, 2))
    for a, b in ((0, 0), (0, 1), (1, 1)):
        derivative = ifft2(otf * translation[..., a] * translation[..., b]).real
        crop = derivative[pad : pad + side, pad : pad + side]
        hessian[:, a, b] = hessian[:, b, a] = np.einsum("mij,ij->m", responses, crop)
    return hessian
