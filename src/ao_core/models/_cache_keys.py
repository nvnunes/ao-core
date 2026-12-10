"""Configuration fingerprints and complete keys for prediction caches."""

from dataclasses import InitVar, dataclass, field, replace
from typing import Literal

from astropy import units as u

from ._physical_config import Configuration, _lo_loop_key
from .cache import CacheKey, _cache_key


def _coordinate_key(coordinate):
    rounded = f"{coordinate:.6f}"
    value = float(rounded)
    integer = round(value)
    if integer - 2e-6 <= value <= integer + 2e-6:
        return f"{integer:.6f}"
    return rounded


def _position_key(position):
    return tuple(_coordinate_key(coordinate) for coordinate in position)


def _wavelength_key(wavelength):
    return f"{wavelength:.6e}"


def _analytical_asterism_key(asterism):
    return tuple(
        (*_position_key((x, y)), f"{photon_rate:.2e}")
        for x, y, photon_rate in asterism
    )


@dataclass(frozen=True)
class _ConfigurationKeys:
    ngs_wfs: bytes
    spot_psf_grid: bytes
    _lo_loop: bytes
    ho_imaging: bytes
    science_imaging: bytes
    _full_model_grid: bytes
    _reduced_model_grid: bytes
    ho_control: bytes
    science_control: bytes
    lo_control: bytes
    coma_grid: tuple[float, ...] = ()
    ngs_ho: tuple | None = None
    interpolate_ngs_ho_metrics: str | None = None
    lookup_covariance: str | None = None
    lookup_coma_response: str | None = None
    lookup_sensing: str | None = None
    lookup_reconstructor_noise: str | None = None
    lookup_fourier_centroid_error: str | None = None

    def lo_loop(self, controller=None) -> bytes:
        if controller is None:
            return self._lo_loop
        return _lo_loop_key(controller.gain, controller.delay, controller.frame_rate)

    def model_grid(self, mode: Literal["full", "reduced"]) -> bytes:
        return self._full_model_grid if mode == "full" else self._reduced_model_grid

    @classmethod
    def from_config(cls, config):
        from ._pupil_sampling import _full_sampling_minimum, _full_sampling_pupil
        from .ho._reduced import _reduced_grid_key

        telescope = config.telescope
        telescope_key = _cache_key(
            getattr(telescope, "diameter", None),
            getattr(telescope, "obscuration_ratio", None),
            getattr(telescope, "pupil_resolution", None),
            getattr(config.pupil, "_sampling_cache_key", None),
        )
        atm_key = _cache_key(
            config.atmosphere, getattr(telescope, "zenith_angle", None),
            config.air_temperature, config.air_pressure, config.relative_humidity,
            config.ciddor_compressibility,
        )
        common_geometry = config.mirror_geometries[0] if config.mirror_geometries else None
        common_dm_key = _cache_key(
            config.mirrors[:1], getattr(common_geometry, "_cache_fingerprint", None),
        )
        lgs = config.high_order_sources
        lgs_key = _cache_key(
            getattr(lgs, "height", None),
            getattr(lgs, "directions", None),
            getattr(lgs, "zenith", None),
            getattr(lgs, "azimuth", None),
            getattr(lgs, "magnitudes", None),
            getattr(lgs, "magnitude_zeropoint", None),
        )
        lgs_wfs_key = _cache_key(
            getattr(lgs, "wavelengths", None), config.high_order_lenslets,
        )
        ho_loop_key = _cache_key(config.high_order_loop)
        ho_reconstruction_key = _cache_key(
            config.fitting, config.inversion_floor, config.estimator_regularization,
        )
        lo_loop = config.low_order_loop
        lo_loop_key = _lo_loop_key(
            getattr(lo_loop, "gain", None),
            getattr(lo_loop, "delay_frames", None),
            getattr(lo_loop, "frame_rate", None),
        )
        ho_imaging_key = _cache_key(
            getattr(config.pupil, "_common_opd_cache_key", None),
            config.tilt_removal, config.static_opd_sampling,
        )
        science_dm_key = _cache_key(
            config.mirrors[1:],
            tuple(
                getattr(geometry, "_cache_fingerprint", None)
                for geometry in config.mirror_geometries[1:]
            ),
        )
        science_command = config.residual_high_order_loop
        science_command_key = _cache_key(
            None if science_command is None else (science_command.gain, science_command.delay_frames),
        )
        science_detector = config.science_detector
        science_imaging_key = _cache_key(
            getattr(config.pupil, "_science_ncpa_cache_key", None),
            getattr(science_detector, "pixel_scale", None),
            getattr(science_detector, "field_of_view", None),
            config.detector_origin,
        )
        guide_detector = config.low_order_detector
        ngs_wfs_key = _cache_key(
            getattr(config.low_order_sources, "wavelengths", None),
            getattr(guide_detector, "pixel_scale", None),
            getattr(guide_detector, "field_of_view", None),
            getattr(guide_detector, "read_noise", None),
            getattr(guide_detector, "threshold", None),
        )
        settings = config.sampling_uncertainty_model
        full_model_grid_key = _cache_key(
            _full_sampling_pupil(settings), _full_sampling_minimum(settings),
        )
        reduced_model_grid_key = _cache_key(_reduced_grid_key(settings))

        # Preserve the fingerprints of preparations computed on the original grids.
        optical_grid = (
            () if config.full_optical_grid_size == Configuration.full_optical_grid_size
            else (config.full_optical_grid_size,)
        )
        coma_grid = (
            config.coma_grid_width, config.coma_grid_pitch, config.coma_frequency_cutoff,
        )
        if coma_grid == (
            Configuration.coma_grid_width, Configuration.coma_grid_pitch,
            Configuration.coma_frequency_cutoff,
        ):
            coma_grid = ()
        tilt_grid = (
            () if config.tilt_fft_size == Configuration.tilt_fft_size
            else (config.tilt_fft_size,)
        )
        ho_control_key = _cache_key(
            atm_key, telescope_key, common_dm_key, lgs_key, lgs_wfs_key,
            ho_loop_key, ho_reconstruction_key, *optical_grid,
        )
        science_control_key = _cache_key(science_dm_key, science_command_key)
        return cls(
            ngs_wfs=ngs_wfs_key,
            spot_psf_grid=_cache_key(config.spot_psf_grid),
            _lo_loop=lo_loop_key,
            ho_imaging=ho_imaging_key,
            science_imaging=science_imaging_key,
            _full_model_grid=full_model_grid_key,
            _reduced_model_grid=reduced_model_grid_key,
            ho_control=ho_control_key,
            science_control=science_control_key,
            lo_control=_cache_key(ho_control_key, ngs_wfs_key, lo_loop_key, *coma_grid, *tilt_grid),
            coma_grid=coma_grid,
        )


@dataclass(frozen=True)
class CacheKeys:
    """Bind the configuration, numerical settings and guide-image source for a prediction."""

    keys: _ConfigurationKeys
    ho_mode: Literal["full", "reduced"]
    precision: str
    ngs_ho_lookup: InitVar[object | None] = None
    fitted_lo_lookup: InitVar[object | None] = None
    zenith_angle: float | None = field(init=False, default=None)

    def __post_init__(self, ngs_ho_lookup, fitted_lo_lookup):
        # Preserve existing fingerprints, which include the type of each key input.
        object.__setattr__(self, "precision", str(self.precision))
        if ngs_ho_lookup is not None:
            interpolate_ngs_ho = getattr(ngs_ho_lookup, "cache_identity", None)
            if interpolate_ngs_ho is None:
                raise ValueError("NGS HO lookup requires cache_identity for guide-solution caching")
            ngs_ho = ("interpolated", interpolate_ngs_ho)
        else:
            numerical_keys = (
                (self.precision,) if self.ho_mode == "full"
                else (self.precision, self.keys.model_grid(self.ho_mode))
            )
            ngs_ho = (
                "calculated", self.keys.ho_control, self.keys.ho_imaging,
                self.keys.spot_psf_grid, *numerical_keys,
            )
        lookup_fourier_centroid_error = None
        if getattr(fitted_lo_lookup, "calculation_dtype", None) == self.precision:
            lookup_fourier_centroid_error = getattr(fitted_lo_lookup, "cache_identity", None)
        fourier_lookup = fitted_lo_lookup if lookup_fourier_centroid_error is not None else None
        if fourier_lookup is not None:
            zenith_angle = float(fourier_lookup.zenith.to_value(u.deg))
            object.__setattr__(self, "zenith_angle", zenith_angle)
        keys = replace(
            self.keys,
            ngs_ho=ngs_ho,
            interpolate_ngs_ho_metrics=getattr(fourier_lookup, "ngs_ho_metrics_fingerprint", None),
            lookup_covariance=getattr(fourier_lookup, "covariance_fingerprint", None),
            lookup_coma_response=getattr(fourier_lookup, "coma_response_fingerprint", None),
            lookup_sensing=getattr(fourier_lookup, "sensing_fingerprint", None),
            lookup_reconstructor_noise=getattr(
                fourier_lookup, "reconstructor_noise_fingerprint", None,
            ),
            lookup_fourier_centroid_error=lookup_fourier_centroid_error,
        )
        object.__setattr__(self, "keys", keys)

    def science_optics(self, *, wavelength) -> CacheKey:
        numerical_keys = self.precision if self.ho_mode == "full" else self.keys.model_grid(self.ho_mode)
        return (
            self.keys.ho_control, self.keys.ho_imaging, self.keys.science_control, self.keys.science_imaging,
            _wavelength_key(wavelength), numerical_keys,
        )

    def ngs_optics(self) -> CacheKey:
        numerical_keys = self.precision if self.ho_mode == "full" else self.keys.model_grid(self.ho_mode)
        return (
            self.keys.ho_control, self.keys.ho_imaging, self.keys.ngs_wfs,
            self.keys.spot_psf_grid, numerical_keys,
        )

    def sampling_optics(self, *, wavelength) -> CacheKey:
        numerical_keys = self.keys.model_grid(self.ho_mode)
        return (
            self.keys.ho_control, self.keys.ho_imaging, self.keys.science_control, self.keys.science_imaging,
            _wavelength_key(wavelength), numerical_keys,
        )

    def science_ho_psf(self, *, wavelength, point=None) -> CacheKey:
        axis_keys = (_wavelength_key(wavelength),)
        if point is not None:
            axis_keys += (_position_key(point),)
        numerical_keys = (
            (self.precision,) if self.ho_mode == "full" else (self.precision, self.keys.model_grid(self.ho_mode))
        )
        return (
            self.keys.ho_control, self.keys.ho_imaging, self.keys.science_control, self.keys.science_imaging,
            *axis_keys, *numerical_keys,
        )

    def ngs_ho_psf(self, *, ngs=None) -> CacheKey:
        axis_keys = () if ngs is None else (_position_key(ngs),)
        numerical_keys = (
            (self.precision,) if self.ho_mode == "full" else (self.precision, self.keys.model_grid(self.ho_mode))
        )
        return (
            self.keys.ho_control, self.keys.ho_imaging, self.keys.ngs_wfs, self.keys.spot_psf_grid,
            *axis_keys, *numerical_keys,
        )

    def lo_geometry(self) -> CacheKey:
        return (self.keys.lo_control,)

    def guide_solution(self, *, asterism, ngs_sensing_offsets) -> CacheKey:
        return (
            self.keys.lo_control, self.keys.ngs_ho, _analytical_asterism_key(asterism), ngs_sensing_offsets,
        )

    def field_covariance(self, *, asterism, ngs_sensing_offsets, points) -> CacheKey:
        return (
            self.keys.lo_control, self.keys.ngs_ho, _analytical_asterism_key(asterism), ngs_sensing_offsets,
            tuple(map(_position_key, points)),
        )

    def residual_coma(self, *, controller) -> CacheKey:
        return (self.keys.ho_control, self.keys.lo_loop(controller), *self.keys.coma_grid)

    def fourier_noise_otf(self, *, asterism, padded_side, pixel_scale) -> CacheKey:
        asterism_key = tuple(
            (_position_key(position), f"{magnitude:.2f}")
            for position, magnitude in asterism
        )
        return (
            self.keys.interpolate_ngs_ho_metrics,
            self.keys.lookup_covariance,
            self.keys.lookup_coma_response,
            self.keys.lookup_sensing,
            self.keys.lookup_reconstructor_noise,
            self.keys.lookup_fourier_centroid_error,
            self.zenith_angle,
            asterism_key,
            padded_side,
            pixel_scale,
            self.precision,
        )

    def uncertainty_pupil(self, *, wavelength, max_exposure) -> CacheKey:
        axis_keys = (_wavelength_key(wavelength), max_exposure)
        numerical_keys = self.keys.model_grid(self.ho_mode)
        return (
            self.keys.ho_control, self.keys.ho_imaging, self.keys.science_control, self.keys.science_imaging,
            self.keys.lo_loop(), numerical_keys, *axis_keys,
        )
