"""Detector response and reconstruction-design noise from supplied NGS spots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u

from ao_core.stats import compute_psf_stats

from ..config import DetectorConfig
from ..sensing import (
    DirectCentroid,
    PixelSpot,
    centered_measurement_noise,
    sample_centroid_errors,
)
from ._optics import _prepare_optical_calibration, _PupilModes

_CENTROID_NODES = 128


def _displacement_offsets(magnitudes):
    """Expand angular magnitudes into signed axial offsets, retaining zero once."""
    offsets = []
    for radius in magnitudes:
        if radius == 0:
            if not any(x == 0 and y == 0 for x, y in offsets):
                offsets.append([0.0, 0.0])
        else:
            offsets.extend(
                ([radius, 0.0], [-radius, 0.0], [0.0, radius], [0.0, -radius])
            )
    return np.asarray(offsets)


class NgsSensingModel:
    """Calculate detector response and noise for supplied NGS spot images.

    Prepare optical calibration from the LO pupil modes, sensing wavelength
    and detector configuration. The two displacement sets give the offset
    radii in mas for a single star and for a multiple-star asterism.
    """

    @dataclass(frozen=True)
    class Measurement:
        """Response and conditional detector noise for one guide star.

        Gain is dimensionless, variance is in mas² and the three coma responses
        are in mas per nm of pupil-RMS coma. Fractions and mean displacements
        follow the sampled offsets; coordinates follow the detector pixel order.
        """

        photons: float
        gain: float
        variance: float
        coma_response: np.ndarray
        fractions: np.ndarray
        means: np.ndarray
        coordinates: np.ndarray

    def __init__(
        self, pupil: _PupilModes, wavelength: u.Quantity, detector: DetectorConfig,
        one_offsets, multi_offsets,
    ):
        self.optical = _prepare_optical_calibration(
            pupil, wavelength, detector.pixel_scale, int(detector.field_of_view.value)
        )
        self.detector = detector
        self.one_offsets = _displacement_offsets(one_offsets)
        self.multi_offsets = _displacement_offsets(multi_offsets)

    @property
    def centroid_scale(self) -> float:
        """Angular conversion in mas per native centroid pixel."""
        return self.optical.centroid_scale

    @staticmethod
    def spot_metrics(images, pixels):
        """Return per-star FWHM in mas and encircled-energy fractions.

        Supply incident-normalized NGS spot arrays and their pixel scales in
        mas. Measure EE in a circular aperture of diameter twice the FWHM.
        """
        widths, energies = [], []
        for image, pixel in zip(images, pixels, strict=True):
            (width,) = compute_psf_stats(
                image,
                pixel_scale=pixel * u.mas,
                peak_method="gaussian_fit",
                fwhm_summary="geom",
                preprocess=None,
                metrics=("fwhm",),
            )
            width = float(np.asarray(width).item())
            if not np.isfinite(width) or width <= 0:
                raise ValueError("NGS spot must have a measurable positive FWHM")
            (energy,) = compute_psf_stats(
                image,
                pixel_scale=pixel * u.mas,
                peak_method="gaussian_fit",
                ee_apertures=[2 * width] * u.mas,
                ee_geometry="encircled",
                preprocess=None,
                metrics=("ee",),
            )
            widths.append(width)
            energies.append(float(np.asarray(energy).item()))
        return np.asarray(widths), np.asarray(energies)

    def measure(self, images, pixels, photons, *, centroid_tables=None):
        """Return one response per NGS in input order.

        Supply incident-normalized images, image pixels in mas and per-frame
        incident counts. Optionally supply a sequence of prepared quadratures
        aligned with the counts. An empty entry is calculated on demand.
        """
        offsets = self.one_offsets if len(images) == 1 else self.multi_offsets
        if not np.any(offsets):
            raise ValueError("Sensing displacement set must contain a nonzero offset")
        if centroid_tables is None:
            centroid_tables = [None] * len(images)
        return tuple(
            self._measure_spot(image, pixel, count, offsets, table)
            for image, pixel, count, table in zip(
                images, pixels, photons, centroid_tables, strict=True
            )
        )

    def reconstructor_noise_prior(self, photons, widths, energies):
        """Return the centred Gaussian noise prior in mas², in NGS x/y order.

        Supply per-star incident photons, FWHM in mas and encircled-energy
        fractions as returned by `spot_metrics()`.
        """
        optical, detector = self.optical, self.detector
        prior, _ = centered_measurement_noise(
            photons,
            energies,
            widths,
            pixel_mas=detector.pixel_scale.to_value(u.mas / u.pix),
            angular_scale_mas=optical.centroid_scale,
            read_noise=detector.read_noise.to_value(u.electron),
            threshold=detector.threshold.to_value(u.electron),
            detector_pixels=int(detector.field_of_view.to_value(u.pix)),
        )
        return prior

    def sample_noise(self, measurement: NgsSensingModel.Measurement, rng: np.random.Generator, frames: int):
        """Draw angular centroid errors in mas for one measured NGS response."""
        return sample_centroid_errors(
            rng,
            measurement.photons * measurement.fractions,
            measurement.means,
            measurement.coordinates,
            np.eye(2) * self.centroid_scale,
            self.detector.read_noise.to_value(u.electron),
            self.detector.threshold.to_value(u.electron),
            frames,
        )

    def _measure_spot(self, image, pixel, photons, offsets, table):
        optical, detector = self.optical, self.detector
        spot = PixelSpot(
            image,
            pixel * u.mas / u.pix,
            photons * u.photon,
            detector.pixel_scale,
            detector_pixels=optical.response.detector_side,
        )
        if table is None:
            table = self.prepare_centroid_table(photons)
        flux = spot.flux(offsets * u.mas)
        moments = table.calculate(flux)
        gain = float(np.sum(moments["mean"].value * offsets) / np.sum(offsets**2))
        variance = float(
            np.trace(moments["covariance"].value, axis1=-2, axis2=-1).mean() / 2
        )
        fractions = spot.flux([[0.0, 0.0]] * u.mas).value[0] / photons
        derivatives = optical.response.image_derivatives(
            image,
            self._kernels,
            pixel_scale=pixel * u.mas / u.pix,
            optical_pixel_scale=optical.fine_pixel_scale * u.mas / u.pix,
        )
        integrated = np.stack(
            [spot.derivative_flux(d).value[0] / photons for d in derivatives], axis=-1
        )
        zero = table.calculate(photons * fractions[None] * u.photon, jacobian=True)
        response = np.einsum(
            "ja,jm->am", zero["jacobian"].value[0], photons * integrated
        )
        coma_response = np.array(
            [np.trace(response[:, 2 * n : 2 * n + 2]) / 2 for n in range(3)]
        )
        return self.Measurement(
            float(photons),
            gain,
            variance,
            coma_response,
            flux.value / photons,
            moments["mean"].value,
            table.coordinates,
        )

    def prepare_centroid_table(self, photons: float) -> DirectCentroid:
        """Prepare detector quadrature for a supplied incident photon count."""
        return DirectCentroid(
            photons * u.photon,
            np.eye(2) * self.optical.centroid_scale * u.mas / u.pix,
            self.detector.read_noise,
            self.detector.threshold,
            nodes=_CENTROID_NODES,
            bright_quadrature="detected_flux",
            detector_pixels=self.optical.response.detector_side,
        )

    def centroid_table_bytes(self, photons: float) -> int:
        """Return the array bytes required by a prepared quadrature."""
        count_bins = int(np.ceil(photons + 12 * np.sqrt(photons + 1) + 30)) + 1
        # Three conditional moments include one extra count in their backing
        # arrays. The two difference arrays each have count_bins rows.
        moments = (5 * count_bins + 3) * _CENTROID_NODES
        coordinates = 2 * self.optical.response.detector_side**2
        doubles = moments + coordinates + 4 + 2 * _CENTROID_NODES
        return doubles * np.dtype(np.float64).itemsize + count_bins * np.dtype(int).itemsize

    @property
    def _kernels(self):
        """Prepare the fixed optical modal kernels once, independent of NGS sampling."""
        if not hasattr(self, "_modal_kernels"):
            self._modal_kernels = self.optical.response.kernel_otfs()
        return self._modal_kernels
