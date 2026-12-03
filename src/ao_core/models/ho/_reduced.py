"""Standalone high-order prediction with modal sensing and compact optics."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from astropy import units as u

from .._compact_optics import CompactPupilOptics
from .._restored_pupil import FullScienceMean
from ..pupil import make_pupil, optical_pupil
from ._modal import ModalHoCorrection, _required, project_modal_geometry
from ._optics import validate_detector_intensity
from ._static import _original_detector_image, original_map_side


def has_directional_modal_correction(config):
    ho_loop = _required(config.high_order_loop, "High-order loop", "frame_rate")
    loop = config.residual_high_order_loop
    if loop is not None:
        _required(loop, "Modal science loop", "gain")
    directional = loop is not None and loop.gain.value != 0
    if directional and (
        loop.gain.value != 1
        or loop.delay_frames != 1
        or (
            loop.frame_interval is not None
            and loop.frame_interval != ho_loop.frame_interval
        )
    ):
        raise ValueError(
            "Modal science correction requires unit gain and one common-loop frame of delay"
        )
    return directional


def prepare_reduced(config, period, wavelength, image_side):
    """Form a tilt-selectable HO image from the same reduced modal response."""
    if config.static_opd_sampling == "resampled":
        raise ValueError("Reduced HO prediction uses the original static OPD map")
    directional = has_directional_modal_correction(config)
    pupil = config.pupil
    side = (
        None
        if period is None
        else original_map_side(
            period, pupil.pitch.to_value(u.m), len(pupil.amplitude), image_side
        )
    )
    projected = project_modal_geometry(config)
    atmosphere = projected.atmosphere
    settings = config.sampling_uncertainty_model
    radial, angular = (
        settings.reduced_radial_nodes or settings.science_min_radial_nodes,
        settings.reduced_angular_nodes or settings.science_min_angular_nodes,
    )
    diameter = config.telescope.diameter.to_value(u.m)
    inputs = (
        pupil.amplitude,
        pupil.static_opd.to_value(u.nm),
        pupil.span.to_value(u.m),
        diameter,
        wavelength,
    )
    reference_side = settings.reduced_modal_pupil_samples or settings.modal_pupil_samples
    science_side = settings.reduced_science_pupil_samples or settings.science_pupil_samples
    order = settings.reduced_zernike_radial_order or settings.zernike_radial_order
    modal = make_pupil(*inputs, reference_side, order)
    optical = optical_pupil(*inputs, science_side, order, reference_side=reference_side)
    optics = CompactPupilOptics(
        pupil,
        optical,
        atmosphere,
        diameter,
        wavelength,
        science_side,
        remove_science_tilt=config.tilt_removal == "pupil_fit",
    )
    angular_offset = 0.5
    correction = ModalHoCorrection(
        projected,
        modal,
        wavelength * u.m,
        radial,
        angular,
        angular_offset=angular_offset,
        instantaneous=directional,
        compact=directional,
        common_only=not directional,
    )
    mean = FullScienceMean(
        correction,
        SimpleNamespace(pupil=optics.pupil),
        atmosphere,
        np.zeros((2, 2)),
        radial_order=radial,
        angular_order=angular,
        angular_offset=angular_offset,
        pupil_offsets=optics.pupil_offsets,
        ho_only=True,
    )
    return _PreparedReduced(config, side, directional, correction, mean, optics)


@dataclass(frozen=True)
class _ReducedField:
    position: np.ndarray
    reconstructors: np.ndarray | None
    coherence: np.ndarray


@dataclass(frozen=True)
class _PreparedReduced:
    config: object
    side: int | None
    directional: bool
    correction: ModalHoCorrection
    mean: FullScienceMean
    optics: CompactPupilOptics

    def field(self, xy, *, backend, dtype):
        """Evaluate the modal correction at one science field position."""
        mean, optics = self.mean, self.optics
        reconstructors = None
        if self.directional:
            reconstructors = mean.field_reconstructors([xy])
            (structure,), _ = mean.tiled_phase_structures(
                [xy], reconstructors=reconstructors
            )
        else:
            commands, coefficients = mean.components(xy)
            structure = mean._phase_structure(
                commands, (mean.waves @ coefficients.T).real
            )
        coherence = optics._coherence(structure, device=backend, dtype=dtype)
        return _ReducedField(xy, reconstructors, coherence)

    def predict(self, config, image_side, *, backend, precision, retain_fields=False):
        """Render field images and optionally retain their evaluated HO responses."""
        side, optics = self.side, self.optics
        full_flux = side**2 * optics.flux
        dtype = np.dtype(precision)
        images, fields = [], []
        for xy in config.science_sources.directions.to_value(u.arcsec):
            field = self.field(xy, backend=backend, dtype=dtype)
            lags = optics.optical_lags(field.coherence)
            if side == optics.size and config.detector_origin == "fft":
                start = (side - image_side) // 2
                image = np.fft.fftshift(optics.native_image(lags))
                image = (
                    image[start : start + image_side, start : start + image_side]
                    * full_flux
                )
            else:
                image = _original_detector_image(
                    lags, side, image_side, config.detector_origin
                )
            validate_detector_intensity(image, full_flux)
            images.append(image)
            if retain_fields:
                fields.append(field)
        return np.stack(images), full_flux, fields
