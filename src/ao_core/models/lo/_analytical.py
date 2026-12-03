"""Assemble analytical inputs for `LoBlurModel`."""

from dataclasses import dataclass, replace

import numpy as np
from astropy import units as u

from ..atmosphere import project_atmosphere
from ..cache import _cache_key
from ..control import FixedGainIntegrator, TipTiltControl
from ..ho._model import _common_optical_inputs, _lookup_ngs_ho
from ._blur import LoBlurModel, LoSensingDiagnostics, LoSensingSettings
from ._covariance import AtmosphericTiltCovarianceModel, ResidualComaCovarianceModel
from ._optics import prepare_pupil_modes
from ._sensing import NgsSensingModel


@dataclass(frozen=True)
class _AnalyticalLoCovariances:
    """Evaluate LO tilt and coma covariance blocks on a shared field.

    Supply atmospheric tilt and common-mirror coma models prepared for the
    same projected atmosphere and LO controller. Positions use x/y arcsec.
    """

    tilt: AtmosphericTiltCovarianceModel
    coma: ResidualComaCovarianceModel

    def reconstructor_covariances(self, stars, noise_prior):
        """Construct the angular reconstructor inputs in interleaved NGS order."""
        if len(stars) == 1:
            return None
        design = self.tilt.joint_tilt(np.vstack(([0.0, 0.0], stars)), [])
        return LoBlurModel.ReconstructorCovariances(
            ngs_covariance=design[2:, 2:] * u.mas**2,
            centre_ngs_covariance=design[:2, 2:] * u.mas**2,
            noise_prior=noise_prior,
        )

    def filtered_covariances(self, stars, science, strengths, *, error_breakdown=False):
        """Evaluate the covariance blocks used at the solved feedback strengths."""
        points = np.vstack((science, stars))
        joint = self.tilt.joint_tilt(points, strengths)
        indices = np.arange(len(joint)).reshape(len(points), 1 + len(strengths), 2)
        science_indices = indices[: len(science), 0]
        filtered_indices = indices[len(science) :, 1:].ravel()
        coma, science_coma, tilt_coma = self.coma.filtered_covariances(
            stars, science, strengths
        )
        blocks = LoBlurModel.CovarianceBlocks(
            science_tilt=joint[
                science_indices[:, :, None], science_indices[:, None, :]
            ],
            filtered_tilt=joint[np.ix_(filtered_indices, filtered_indices)],
            science_filtered_tilt=joint[
                np.ix_(science_indices.ravel(), filtered_indices)
            ],
            filtered_coma=coma,
            filtered_tilt_coma=tilt_coma,
            science_filtered_coma=science_coma,
        )
        if not error_breakdown:
            return blocks
        ngs_indices = indices[len(science) :, 0].ravel()
        return replace(
            blocks,
            unfiltered_tilt=(
                joint[np.ix_(ngs_indices, ngs_indices)],
                joint[science_indices[:, :, None], ngs_indices],
            ),
        )


def _prepare_lo_atmosphere_and_pupil(config):
    if (
        config.pupil is None
        or config.atmosphere is None
        or config.telescope is None
        or config.telescope.diameter is None
    ):
        raise ValueError("LO temporal response requires an atmosphere, pupil and telescope diameter")
    atmosphere, _ = project_atmosphere(config.atmosphere, config.telescope.zenith_angle)
    pupil = prepare_pupil_modes(
        config.pupil,
        config.telescope.diameter,
        config.atmosphere.reference_wavelength,
    )
    return atmosphere, pupil


def _coma_physical_inputs(config):
    return (
        *_common_optical_inputs(config),
        getattr(config.pupil, "amplitude", None), getattr(config.pupil, "pitch", None),
        config.mirrors, config.mirror_geometries,
        config.inversion_floor, config.estimator_regularization,
    )


def _residual_coma_key(config, controller, optical_geometry):
    return _cache_key(
        "sampling-residual-coma", _coma_physical_inputs(config),
        controller.gain, controller.delay, controller.frame_rate, controller.dtype.name,
    )


def _prepare_residual_coma(config, controller, optical_geometry):
    return _residual_coma_model(config, controller, *optical_geometry())


def prepare_residual_coma(config, controller, optical_geometry, cache):
    if cache is None:
        return _prepare_residual_coma(config, controller, optical_geometry)
    return cache.get_or_compute(
        _residual_coma_key, _prepare_residual_coma, config, controller, optical_geometry,
        policy="ram_and_disk",
    )


def _residual_coma_model(config, controller, atmosphere, pupil):
    return ResidualComaCovarianceModel(
        pupil,
        atmosphere,
        config,
        controller,
        ResidualComaCovarianceModel.prepare_response(pupil, config),
        inversion_floor=config.inversion_floor,
        estimator_regularization=config.estimator_regularization,
    )


class _AnalyticalLoGeometry:
    """Prepare the atmosphere, pupil and common correction for `LoBlurModel`."""

    @staticmethod
    def key(config, settings):
        return _cache_key(
            "calculated-lo-geometry", _coma_physical_inputs(config),
            getattr(config.pupil, "static_opd", None),
            getattr(config.low_order_sources, "wavelengths", None),
            config.low_order_detector, config.low_order_loop,
            settings.one_ngs_displacements, settings.multi_ngs_displacements,
        )

    def __init__(self, config, settings):
        if config.atmosphere is None or config.low_order_loop is None:
            raise ValueError(
                "LO prediction requires an atmosphere and a low-order loop"
            )
        sources, detector = config.low_order_sources, config.low_order_detector
        if (
            sources is None
            or sources.wavelengths is None
            or len(sources.wavelengths) != 1
        ):
            raise ValueError("LO prediction requires one guide-star wavelength")
        if (
            detector is None
            or detector.field_of_view is None
            or detector.pixel_scale is None
        ):
            raise ValueError("LO prediction requires a resolved low-order detector")
        loop = config.low_order_loop
        if loop.gain is None or loop.delay_frames is None or loop.frame_rate is None:
            raise ValueError("LO prediction requires gain, frame rate and delay")
        if loop.delay_frames % 1:
            raise ValueError("LO prediction requires an integral loop delay")
        self.controller = FixedGainIntegrator(
            gain=float(loop.gain.value),
            delay=int(loop.delay_frames),
            frame_rate=loop.frame_rate,
            dtype=np.float64,
        )
        atmosphere, pupil = _prepare_lo_atmosphere_and_pupil(config)
        physical_pupil = config.pupil
        self.guide_pupil = (
            physical_pupil if physical_pupil.science_ncpa is None
            else replace(physical_pupil, science_ncpa=None)
        )
        self.covariances = _AnalyticalLoCovariances(
            AtmosphericTiltCovarianceModel(
                atmosphere,
                self.controller,
                AtmosphericTiltCovarianceModel.prepare_response(pupil),
            ),
            _residual_coma_model(config, self.controller, atmosphere, pupil),
        )
        self.guide_wavelength = sources.wavelengths[0]
        self.sensing = NgsSensingModel(
            pupil,
            self.guide_wavelength,
            detector,
            settings.one_ngs_displacements,
            settings.multi_ngs_displacements,
        )



def _prepare_analytical_geometry(config, settings, *, prepare_sensing_kernels):
    result = _AnalyticalLoGeometry(config, settings)
    if prepare_sensing_kernels:
        # Account for these shared buffers before insertion into the RAM cache.
        _ = result.sensing._kernels
    return result


def prepare_analytical_geometry(config, settings, cache):
    if cache is None:
        return _prepare_analytical_geometry(config, settings, prepare_sensing_kernels=False)
    return cache.get_or_compute(
        lambda config, settings, **_: _AnalyticalLoGeometry.key(config, settings),
        _prepare_analytical_geometry, config, settings, prepare_sensing_kernels=True,
        policy="ram_and_disk",
    )


def _guide_solution_key(config, model, backend, precision, geometry, settings, diagnostics, guide_model, ngs_ho):
    return _cache_key(
        "calculated-guide-solution", _AnalyticalLoGeometry.key(config, settings),
        model, backend, precision, config.ngs,
        config.sampling_uncertainty_model if model == "reduced" else None,
        settings.reconstructor_noise_variance_multiplier,
        settings.reconstructor_noise_covariance, diagnostics,
        config.static_opd_sampling, config.tilt_removal, config.air_temperature,
        config.air_pressure, config.relative_humidity, config.ciddor_compressibility,
        None if ngs_ho is None else ngs_ho.cache_identity,
    )


@dataclass(frozen=True)
class _LoSamplingInputs:
    """Solved LO inputs needed to evaluate the temporal covariance."""

    control: TipTiltControl
    coma: ResidualComaCovarianceModel
    stars: np.ndarray
    variances: u.Quantity
    coma_responses: np.ndarray


def _guide_image_pixel_scale(wavelength, pupil, detector):
    """Sample the guide diffraction pattern and detector on an even pupil FFT."""
    angular_field = (wavelength / pupil.pitch).to(
        u.mas, equivalencies=u.dimensionless_angles()
    )
    detector_pixels = (angular_field / (detector.pixel_scale * u.pix)).to_value(u.one)
    # Unit conversion can put an exact integer just above the rounding boundary.
    detector_samples = 2 * int(np.ceil(np.nextafter(detector_pixels, 0)))
    samples = max(4 * len(pupil.amplitude), detector_samples)
    return angular_field / (samples * u.pix)

def _guide_image_sampling(wavelength, pupil, detector):
    pixel = _guide_image_pixel_scale(wavelength, pupil, detector)
    half_field = detector.field_of_view * detector.pixel_scale / 2 + 70 * u.mas
    side = 2 * (int(np.ceil((half_field / pixel).to_value(u.pix))) + 1)
    return pixel, side


def _solve_guides(config, model, backend, precision, geometry, settings, diagnostics, guide_model, ngs_ho):
    from ..ho import HoPsfModel, HoPsfRequest

    if ngs_ho is not None:
        config = _lookup_ngs_ho(config, ngs_ho)
    stars = config.ngs
    if not stars:
        raise ValueError("LO prediction requires at least one resolved NGS")
    supplied = tuple(star.ho_psf is not None for star in stars)
    if any(supplied) and not all(supplied):
        raise ValueError(
            "Supply HO PSFs for all guide stars or leave them all unset"
        )
    positions = u.Quantity([star.position for star in stars]).to_value(u.arcsec)

    sources = config.low_order_sources
    detector = config.low_order_detector
    wave = geometry.guide_wavelength
    if all(supplied):
        images = tuple(star.ho_psf for star in stars)
        pixels = np.array(
            [star.ho_pixel_scale.to_value(u.mas / u.pix) for star in stars]
        )
    else:
        guide_pupil = geometry.guide_pupil
        guide_pixel, side = _guide_image_sampling(wave, guide_pupil, detector)
        guide = replace(
            config,
            pupil=guide_pupil,
            science_sources=replace(
                sources,
                directions=positions * u.arcsec,
                zenith=None,
                azimuth=None,
                magnitudes=None,
            ),
            science_detector=replace(
                detector,
                pixel_scale=guide_pixel,
                field_of_view=side * u.pix,
            ),
            mirrors=config.mirrors[:1],
            mirror_geometries=config.mirror_geometries[:1],
            residual_high_order_loop=None,
            detector_origin="geometric",
        )
        if guide_model is None:
            guide_model = HoPsfModel(model=model, backend=backend, precision=precision)
        spots = guide_model.predict(HoPsfRequest(config=guide))
        images = spots.psfs / spots.full_flux
        pixels = np.full(len(images), guide_pixel.to_value(u.mas / u.pix))
    rate = geometry.controller.frame_rate
    photons = np.array([(star.flux / rate).to_value(u.photon) for star in stars])
    measurements = geometry.sensing.measure(images, pixels, photons)
    prior = settings.reconstructor_noise_covariance
    if diagnostics or (len(images) > 1 and prior is None):
        widths, energies = geometry.sensing.spot_metrics(images, pixels)
    if prior is None:
        values = (
            geometry.sensing.reconstructor_noise_prior(photons, widths, energies)
            if len(images) > 1
            else np.zeros((2, 2))
        )
        prior = (
            values * settings.reconstructor_noise_variance_multiplier
        ) * u.mas**2
    else:
        prior = prior.to(u.mas**2)
        count = 2 * len(images)
        if prior.shape != (count, count):
            raise ValueError(
                "Reconstructor noise covariance shape must match the guide stars"
            )
        LoBlurModel.validate_covariance(
            prior.value, "reconstructor_noise_covariance"
        )
    gains = np.array([m.gain for m in measurements]) * u.one
    if np.any(gains.value <= 0):
        raise ValueError("NGS spots must give positive sensing gains")
    control = LoBlurModel.solve_control(
        reconstructor_covariances=geometry.covariances.reconstructor_covariances(
            positions, prior
        ),
        sensing_gains=gains,
        controller=geometry.controller,
    )
    variances = np.array([m.variance for m in measurements]) * u.mas**2
    coma_responses = np.array([m.coma_response for m in measurements])
    sensing_diagnostics = (
        LoSensingDiagnostics(
            psfs=tuple(images),
            pixel_scale=pixels * u.mas,
            centroid_scale=geometry.sensing.centroid_scale * (u.mas / u.pix),
            photons_per_frame=photons * u.photon,
            gains=gains,
            variances=variances,
            coma_responses=coma_responses * (u.mas / u.nm),
            noise_prior=prior,
            fwhm=widths * u.mas,
            ee=energies * u.one,
        )
        if diagnostics
        else None
    )

    return _GuideSolution(positions, control, measurements, variances, coma_responses, sensing_diagnostics)


@dataclass(frozen=True)
class _GuideSolution:
    stars: np.ndarray
    control: TipTiltControl
    measurements: tuple[NgsSensingModel.Measurement, ...]
    variances: u.Quantity
    coma_responses: np.ndarray
    sensing_diagnostics: LoSensingDiagnostics | None


class _PreparedAnalyticalLo:
    """Pair the guide solution with the shared geometry for this request."""

    def __init__(
        self, config, model, backend, precision, *, geometry=None, settings=None,
        diagnostics=False, guide_model=None, ngs_ho=None, cache=None,
    ):
        if settings is None:
            settings = LoSensingSettings()
        if geometry is None:
            geometry = prepare_analytical_geometry(config, settings, cache)
        source = None if ngs_ho is None else getattr(ngs_ho, "cache_identity", None)
        args = (config, model, backend, precision, geometry, settings, diagnostics, guide_model, ngs_ho)
        if cache is None or diagnostics or (ngs_ho is not None and source is None):
            solution = _solve_guides(*args)
        else:
            solution = cache.get_or_compute(
                _guide_solution_key, _solve_guides, *args, policy="ram_and_disk",
            )
        self.geometry = geometry
        self.settings = settings
        self.covariances = geometry.covariances
        self.sensing = geometry.sensing
        self.stars = solution.stars
        self.control = solution.control
        self.measurements = solution.measurements
        self.variances = solution.variances
        self.coma_responses = solution.coma_responses
        self.sensing_diagnostics = solution.sensing_diagnostics

    def sampling_inputs(self):
        """Keep the loop and coma response without retaining sensing buffers."""
        return _LoSamplingInputs(
            control=self.control,
            coma=self.covariances.coma,
            stars=self.stars,
            variances=self.variances,
            coma_responses=self.coma_responses,
        )

    def sample_noise(self, frames):
        """Generate the same deterministic detector draws for a given observation."""
        for index, measurement in enumerate(self.measurements):
            rng = np.random.default_rng(np.random.SeedSequence([20261024, 0, index]))
            yield self.sensing.sample_noise(measurement, rng, frames)
