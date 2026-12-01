"""Standalone high-order prediction with modal sensing and compact optics."""

from types import SimpleNamespace

import numpy as np
from astropy import units as u

from .._compact_optics import CompactPupilOptics
from .._restored_pupil import FullScienceMean
from ..pupil import make_pupil, optical_pupil
from ._modal import ModalHoCorrection, _required, project_modal_geometry
from ._optics import validate_detector_intensity
from ._static import _original_detector_image, original_map_side


def predict_reduced(config, period, wavelength, image_side, *, backend, precision):
    """Form a tilt-selectable HO image from the same reduced modal response."""
    if config.static_opd_sampling == "resampled":
        raise ValueError("Reduced HO prediction uses the original static OPD map")
    ho_loop = _required(config.high_order_loop, "High-order loop", "frame_rate")
    loop = config.residual_high_order_loop
    if loop is not None:
        _required(loop, "Reduced science loop", "gain")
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
            "Reduced science correction requires unit gain and one common-loop frame of delay"
        )

    pupil = config.pupil
    side = original_map_side(
        period, pupil.pitch.to_value(u.m), len(pupil.amplitude), image_side
    )
    projected = project_modal_geometry(config)
    atmosphere = projected.atmosphere
    settings = config.sampling_uncertainty_model
    radial, angular = (
        settings.science_min_radial_nodes,
        settings.science_min_angular_nodes,
    )
    diameter = config.telescope.diameter.to_value(u.m)
    inputs = (
        pupil.amplitude,
        pupil.static_opd.to_value(u.nm),
        pupil.span.to_value(u.m),
        diameter,
        wavelength,
    )
    reference_side = settings.modal_pupil_samples
    science_side = settings.science_pupil_samples
    order = settings.zernike_radial_order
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
    full_flux = side**2 * optics.flux
    dtype = np.dtype(precision)
    images = []
    for xy in config.science_sources.directions.to_value(u.arcsec):
        if directional:
            (structure,), _ = mean.tiled_phase_structures([xy])
        else:
            commands, coefficients = mean.components(xy)
            structure = mean._phase_structure(
                commands, (mean.waves @ coefficients.T).real
            )
        coherence = optics._coherence(structure, device=backend, dtype=dtype)
        lags = optics.optical_lags(coherence)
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
    return np.stack(images), full_flux
