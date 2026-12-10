from dataclasses import replace
from weakref import ref

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits

from ao_core.dispatch import Backend, Precision
from ao_core.models._cache_keys import CacheKeys
from ao_core.models.cache import _cache_key
from ao_core.models.config import (
    AtmosphereConfig,
    DeformableMirrorConfig,
    DetectorConfig,
    FittingConfig,
    LensletConfig,
    LoopConfig,
    Pupil,
    SourceConfig,
    TelescopeConfig,
    load_ao_configuration,
)
from ao_core.models.ho import (
    BaseReconstructor,
    DelayedResidualController,
    GaussianDm,
    HoPsfConfiguration,
    HoPsfModel,
    HoPsfRequest,
    MatrixReconstructor,
    PhaseFitReconstructor,
    PreparedReconstructor,
    ProjectedPolcController,
    ShackHartmannWfs,
    _atmosphere,
    _metal,
    _metal_queries,
    _model,
    _optics,
    decode_ho_psf,
)


@pytest.fixture
def config():
    amplitude = np.array([[0.0, 0.2, 0.0], [0.9, 1.0, 0.3], [1.0, 0.5, 0.0]])
    return HoPsfConfiguration(
        telescope=TelescopeConfig(diameter=3 * u.m),
        pupil=Pupil(amplitude=amplitude, pitch=1 * u.m),
        science_sources=SourceConfig(
            directions=[[10, -5], [0, 0], [-3, 7]] * u.arcsec,
            wavelengths=[1.6] * u.um,
        ),
        science_detector=DetectorConfig(
            pixel_scale=1e-7 * u.rad / u.pix,
            field_of_view=16 * u.pix,
        ),
        inversion_floor=1e-6,
        estimator_regularization=0,
        tilt_removal="pupil_fit",
    )


def test_refractivity_configuration(config):
    assert config.air_temperature == 290.65 * u.K
    assert config.air_pressure == 75000 * u.Pa
    assert config.relative_humidity == 10 * u.percent
    assert config.ciddor_compressibility is True
    compatible = replace(
        config,
        air_temperature=15 * u.deg_C,
        air_pressure=1013.25 * u.hPa,
        relative_humidity=0.2 * u.one,
        ciddor_compressibility=False,
    )
    assert compatible.air_temperature == 288.15 * u.K
    assert compatible.air_pressure == 101325 * u.Pa
    assert compatible.relative_humidity == 20 * u.percent
    assert compatible.ciddor_compressibility is False
    with pytest.raises(ValueError, match="relative_humidity"):
        replace(config, relative_humidity=101 * u.percent)


def test_model_precision_selection(monkeypatch):
    default = HoPsfModel()
    assert default.model == "full"
    assert HoPsfModel(model="reduced").model == "reduced"
    with pytest.raises(ValueError, match="model must be"):
        HoPsfModel(model="other")
    assert default.backend == Backend.CPU
    assert HoPsfModel(backend="cpu").backend == Backend.CPU
    assert default.precision is Precision.F64
    assert HoPsfModel(precision="float32").precision is Precision.F32
    assert HoPsfModel(backend=Backend.CPU, precision=Precision.F32).precision == Precision.F32
    with pytest.raises(AttributeError):
        default.backend = Backend.MPS
    with pytest.raises(AttributeError):
        default.precision = "float16"
    with pytest.raises(ValueError, match="backend must be"):
        HoPsfModel(backend=Backend.CUDA)
    with pytest.raises(ValueError, match="precision must be"):
        HoPsfModel(precision="float16")
    with pytest.raises(ValueError, match="requires precision='float32'"):
        HoPsfModel(backend=Backend.MPS, precision=Precision.F64)

    def unavailable():
        raise RuntimeError("Metal execution unavailable")

    monkeypatch.setattr(_model, "require_mps", unavailable)
    with pytest.raises(RuntimeError, match="Metal execution unavailable"):
        HoPsfModel(backend=Backend.MPS)


def test_precision_enum_preserves_science_cache_fingerprint(config):
    enum_keys = CacheKeys(config._cache_keys, "full", Precision.F64)
    string_keys = CacheKeys(config._cache_keys, "full", "float64")

    assert _cache_key(enum_keys.science_optics(wavelength=1.65e-6)) == _cache_key(
        string_keys.science_optics(wavelength=1.65e-6)
    )


@pytest.fixture
def corrected_config(config):
    common_dm = DeformableMirrorConfig(
        actuator_count=5,
        pitch=1 * u.m,
        influence_model="gaussian",
        influence_coupling=0.25 * u.one,
    )
    return replace(
        config,
        telescope=TelescopeConfig(diameter=4 * u.m, zenith_angle=20 * u.deg),
        full_optical_grid_size=32,
        pupil=Pupil(amplitude=np.ones((8, 8)), pitch=0.5 * u.m),
        atmosphere=AtmosphereConfig(
            reference_wavelength=500 * u.nm,
            fried_parameter=0.15 * u.m,
            outer_scale=25 * u.m,
            layer_weights=[1] * u.one,
            layer_heights=[4000] * u.m,
            wind_speeds=[8] * u.m / u.s,
            wind_directions=[35] * u.deg,
        ),
        high_order_sources=SourceConfig(
            directions=[[0, 0]] * u.arcsec,
            height=90 * u.km,
            wavelengths=[589] * u.nm,
        ),
        high_order_lenslets=LensletConfig(pitches=[1] * u.m, counts=(4,)),
        fitting=FittingConfig(directions=[[0, 0]] * u.arcsec, weights=[1] * u.one),
        mirrors=(common_dm, common_dm),
        high_order_loop=LoopConfig(
            gain=0.3 * u.one, frame_rate=500 * u.Hz, delay_frames=2
        ),
        residual_high_order_loop=LoopConfig(gain=1 * u.one, delay_frames=1),
        estimator_regularization=0.1,
    )




@pytest.mark.parametrize(
    ("seed_backend", "read_backend", "precision"),
    [(Backend.CPU, Backend.CPU, Precision.F64), (Backend.CPU, Backend.MPS, Precision.F32), (Backend.MPS, Backend.CPU, Precision.F32)],
)
def test_full_optics_seeded_by_prediction_are_reused_at_another_point(
    corrected_config, tmp_path, monkeypatch, request, seed_backend, read_backend, precision,
):
    from ao_core.models import DiskCache, DiskCachePath

    if Backend.MPS in (seed_backend, read_backend):
        request.getfixturevalue("mps_device")

    persistent = DiskCachePath(path=tmp_path / "persistent", max_disk_bytes=500_000_000, retention="warmup")
    working = DiskCachePath(path=tmp_path / "working", max_disk_bytes=500_000_000, retention="lru")
    seed_config = replace(
        corrected_config,
        science_sources=SourceConfig(directions=[[0, 0]] * u.arcsec, wavelengths=[1.6] * u.um),
    )
    field_config = replace(
        seed_config,
        science_sources=SourceConfig(directions=[[10, -5]] * u.arcsec, wavelengths=[1.6] * u.um),
    )
    seed_request = HoPsfRequest(config=seed_config)
    prediction_request = HoPsfRequest(config=field_config)
    reader = HoPsfModel(backend=read_backend, precision=precision)
    expected = reader.predict(prediction_request)
    seed = DiskCache(paths=(persistent,), max_bytes=0)
    writer = HoPsfModel(backend=seed_backend, precision=precision, cache=seed)
    seeded = writer.predict(seed_request)
    assert len(list(persistent.path.rglob("*.prepared"))) == 2

    def unexpected_preparation(*args, **kwargs):
        raise AssertionError("Fresh cache should load the seeded optics")

    monkeypatch.setattr(HoPsfModel, "_prepare_full", unexpected_preparation)
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    cache = DiskCache(paths=(readonly, working))
    reader = HoPsfModel(backend=read_backend, precision=precision, cache=cache)
    actual = reader.predict(prediction_request)
    assert actual.full_flux == expected.full_flux
    if read_backend == Backend.MPS:
        np.testing.assert_allclose(
            actual.psfs, expected.psfs, rtol=0, atol=1e-8 * expected.full_flux,
        )
    else:
        np.testing.assert_array_equal(actual.psfs, expected.psfs)
    assert cache.disk_size_bytes == 0

    def unexpected_render(*args, **kwargs):
        raise AssertionError("The stored image should be reusable across backends")

    monkeypatch.setattr(HoPsfModel, "_render_images", unexpected_render)
    hit = reader.predict(seed_request)
    np.testing.assert_array_equal(hit.psfs, seeded.psfs)
    assert hit.full_flux == seeded.full_flux


def test_calculated_ho_cache_renders_only_missing_points(corrected_config, monkeypatch, tmp_path):
    from ao_core.models import DiskCache, DiskCachePath
    from ao_core.models.config import NaturalGuideStar

    config = corrected_config
    points = [[10, -5], [0, 0], [-3, 7], [5, 5]] * u.arcsec
    asterism = (NaturalGuideStar(position=[20, 5] * u.arcsec, flux=100 * u.photon / u.s),)

    def request(rows, *, ngs=(), wavelength=1.6):
        sources = SourceConfig(directions=points[rows], wavelengths=[wavelength] * u.um)
        return HoPsfRequest(config=replace(config, science_sources=sources, ngs=ngs))

    first_request = request([0, 1])
    next_request = request([1, 2, 3, 1], ngs=asterism)
    other_wave = request([1], wavelength=1.8)
    reference = HoPsfModel().predict(next_request)

    render = HoPsfModel._render_images
    rendered = []

    def record_render(model, config, *args):
        rendered.append(config.science_sources.directions.to_value(u.arcsec).tolist())
        return render(model, config, *args)

    monkeypatch.setattr(HoPsfModel, "_render_images", record_render)
    persistent = DiskCachePath(path=tmp_path / "warmed", retention="warmup", max_disk_bytes=500_000_000)
    writer = DiskCache(paths=(persistent,), max_bytes=0)
    first = HoPsfModel(cache=writer).predict(first_request)
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    working = DiskCachePath(path=tmp_path / "working", retention="lru", max_disk_bytes=500_000_000)
    cache = DiskCache(paths=(readonly, working))
    result = HoPsfModel(cache=cache).predict(next_request)
    HoPsfModel(cache=cache).predict(other_wave)
    HoPsfModel(cache=cache, precision=Precision.F32).predict(first_request)
    assert rendered == [
        points[[0, 1]].value.tolist(),
        points[[2, 3]].value.tolist(),
        points[[1]].value.tolist(),
        points[[0, 1]].value.tolist(),
    ]
    np.testing.assert_array_equal(result.positions, next_request.config.science_sources.directions)
    np.testing.assert_array_equal(result.psfs[[0, 3]], np.broadcast_to(first.psfs[1], (2, *first.psfs.shape[1:])))
    np.testing.assert_allclose(result.psfs, reference.psfs, rtol=1e-12, atol=1e-12)
    assert result.full_flux == first.full_flux == reference.full_flux
    assert not result.psfs.flags.writeable

    shifted_sources = replace(
        first_request.config.science_sources,
        directions=[[10.000002, -5.000002], [1e-14, -0.000002]] * u.arcsec,
        wavelengths=np.nextafter(first_request.config.science_sources.wavelengths.value, np.inf) * u.m,
    )
    shifted_request = HoPsfRequest(config=replace(config, science_sources=shifted_sources))
    shifted_result = HoPsfModel(cache=cache).predict(shifted_request)
    np.testing.assert_array_equal(shifted_result.psfs, first.psfs)
    np.testing.assert_array_equal(shifted_result.positions, shifted_sources.directions)
    assert len(rendered) == 4

    matched_clock = replace(
        next_request.config.residual_high_order_loop, frame_rate=config.high_order_loop.frame_rate,
    )
    compatible = replace(next_request.config, residual_high_order_loop=matched_clock)
    assert compatible._cache_keys.science_control == next_request.config._cache_keys.science_control
    assert compatible._cache_keys.science_imaging == next_request.config._cache_keys.science_imaging
    repeated = HoPsfModel(cache=cache).predict(HoPsfRequest(config=compatible))
    np.testing.assert_array_equal(repeated.psfs, result.psfs)
    assert len(rendered) == 5
    assert rendered[-1] == points[[2, 3]].value.tolist()
    assert cache.disk_size_bytes == 0

    bad_clock = replace(matched_clock, frame_rate=2 * matched_clock.frame_rate)
    incompatible = replace(next_request.config, residual_high_order_loop=bad_clock)
    with pytest.raises(ValueError, match="common high-order loop frame rate"):
        HoPsfModel(cache=cache).predict(HoPsfRequest(config=incompatible))


def test_science_ho_callback_bypasses_calculated_image_cache(config, monkeypatch):
    from ao_core.models import RamCache

    model = HoPsfModel(cache=RamCache())
    request = HoPsfRequest(config=config)
    calculated = model.predict(request)
    before = model._cache.size_bytes
    calls = []

    def unexpected_render(*args):
        raise AssertionError("Supplied science PSFs bypass calculated rendering")

    monkeypatch.setattr(HoPsfModel, "_render_images", unexpected_render)

    def provider(**kwargs):
        calls.append(kwargs)
        return replace(calculated, psfs=2 * calculated.psfs, full_flux=2 * calculated.full_flux)

    for _ in range(2):
        supplied = model._predict(request, provider=provider)
        np.testing.assert_array_equal(supplied.psfs, 2 * calculated.psfs)
        assert supplied.full_flux == 2 * calculated.full_flux
    assert len(calls) == 2
    assert model._cache.size_bytes == before


def test_full_ho_ignores_azimuth_at_field_centre(corrected_config):
    model = HoPsfModel(model="full")

    def predict(azimuth):
        sources = SourceConfig(
            zenith=[0, 10] * u.arcsec,
            azimuth=[azimuth, 45] * u.deg,
            wavelengths=corrected_config.science_sources.wavelengths,
        )
        configuration = replace(corrected_config, science_sources=sources)
        return model.predict(HoPsfRequest(config=configuration)).psfs

    np.testing.assert_array_equal(predict(0), predict(123))


@pytest.fixture
def calculated_guide_config(corrected_config):
    from ao_core.models.config import NaturalGuideStar
    from ao_core.models.uncertainty import SamplingSettings

    return replace(
        corrected_config,
        detector_origin="geometric",
        pupil=Pupil(amplitude=np.ones((32, 32)), pitch=(4 / 32) * u.m),
        atmosphere=replace(corrected_config.atmosphere, wind_speeds=[40] * u.m / u.s),
        high_order_sources=replace(
            corrected_config.high_order_sources,
            directions=[[-30, 0], [0, -30], [30, 0], [0, 30]] * u.arcsec,
        ),
        low_order_sources=SourceConfig(wavelengths=[710] * u.nm),
        low_order_detector=DetectorConfig(
            pixel_scale=(710e-9 / 8) * u.rad / u.pix,
            field_of_view=5 * u.pix,
            read_noise=0.5 * u.electron,
            threshold=0 * u.electron,
        ),
        low_order_loop=LoopConfig(gain=0.3 * u.one, frame_rate=500 * u.Hz, delay_frames=2),
        ngs=(NaturalGuideStar(position=[6, -8] * u.arcsec, flux=10000 * u.photon / u.s),),
        sampling_uncertainty_model=SamplingSettings(
            zernike_radial_order=5,
            modal_pupil_samples=16,
            science_pupil_samples=16,
            science_min_radial_nodes=24,
            science_min_angular_nodes=32,
        ),
    )



def test_calculated_guide_sampling_is_independent_of_science_optics(calculated_guide_config):
    from ao_core.models.lo import LoBlurModel, LoBlurRequest

    config = calculated_guide_config
    other = replace(
        config,
        science_sources=replace(config.science_sources, wavelengths=None),
        science_detector=None,
    )
    first = LoBlurModel(model="reduced").predict(LoBlurRequest(config=config))
    second = LoBlurModel(model="reduced").predict(LoBlurRequest(config=other))

    np.testing.assert_array_equal(first.control.sensing_gains, second.control.sensing_gains)
    np.testing.assert_array_equal(
        first.displacement_distribution.covariance,
        second.displacement_distribution.covariance,
    )


def test_lo_geometry_reuses_optics_across_guide_measurement_settings(
    calculated_guide_config, monkeypatch, tmp_path,
):
    from ao_core.models import DiskCache, DiskCachePath
    from ao_core.models.lo import (
        LoBlurModel,
        LoBlurRequest,
        LoSensingSettings,
        _analytical,
    )

    config = calculated_guide_config
    settings = LoSensingSettings(noise_model="gaussian")
    request = LoBlurRequest(config=config, settings=settings)
    persistent = DiskCachePath(path=tmp_path / "warmed", retention="warmup", max_disk_bytes=500_000_000)
    seed = DiskCache(paths=(persistent,), max_bytes=0)
    expected = LoBlurModel(model="reduced", precision=Precision.F32, cache=seed).predict(request)
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    cache = DiskCache(paths=(readonly,))
    keys = CacheKeys(config._cache_keys, "reduced", Precision.F32)
    geometry = _analytical.prepare_analytical_geometry(config, cache, keys)

    changed_detector = replace(config.low_order_detector, read_noise=2 * u.electron, threshold=1 * u.electron)
    changed_pupil = replace(config.pupil, static_opd=np.eye(len(config.pupil.amplitude)) * u.nm)
    changed_mirrors = (config.mirrors[0], replace(config.mirrors[1], pitch=0.9 * u.m))
    changed = replace(config, pupil=changed_pupil, mirrors=changed_mirrors)
    changed_keys = CacheKeys(changed._cache_keys, "reduced", Precision.F32)
    assert _analytical.prepare_analytical_geometry(changed, cache, changed_keys) is geometry
    assert config._cache_keys.ho_control == changed._cache_keys.ho_control

    def unexpected_solve(*args):
        raise AssertionError("The selected guide inputs should hit the warmup cache")

    with monkeypatch.context() as patches:
        patches.setattr(_analytical, "_solve_guides", unexpected_solve)
        warm = LoBlurModel(model="reduced", backend=Backend.MPS, precision=Precision.F32, cache=cache).predict(request)
    np.testing.assert_array_equal(warm.residual_covariance.total, expected.residual_covariance.total)

    changed_wfs = replace(config, low_order_detector=changed_detector)
    assert changed_wfs._cache_keys.ngs_wfs != config._cache_keys.ngs_wfs
    assert changed_wfs._cache_keys.lo_control != config._cache_keys.lo_control
    assert changed_wfs._cache_keys.science_control == config._cache_keys.science_control
    assert changed_wfs._cache_keys.science_imaging == config._cache_keys.science_imaging
    changed_request = replace(
        request,
        config=changed_wfs,
        settings=replace(settings, one_ngs_displacements=(0, 10, 20)),
    )
    changed_result = LoBlurModel(model="reduced", precision=Precision.F32, cache=cache).predict(changed_request)
    cold = LoBlurModel(model="reduced", precision=Precision.F32).predict(changed_request)
    np.testing.assert_array_equal(changed_result.residual_covariance.total, cold.residual_covariance.total)
    assert not np.array_equal(expected.residual_covariance.command_noise, cold.residual_covariance.command_noise)


def test_request_axis_precision_in_cache_keys(corrected_config):
    keys = CacheKeys(corrected_config._cache_keys, "full", Precision.F64)
    wavelength = 2.179e-6
    nearby_wavelength = np.nextafter(wavelength, np.inf)
    assert keys.science_optics(wavelength=wavelength) == keys.science_optics(wavelength=nearby_wavelength)
    assert keys.sampling_optics(wavelength=wavelength) == keys.sampling_optics(wavelength=nearby_wavelength)
    assert keys.uncertainty_pupil(wavelength=wavelength, max_exposure=3.0) == keys.uncertainty_pupil(
        wavelength=nearby_wavelength, max_exposure=3.0,
    )
    assert keys.uncertainty_pupil(wavelength=wavelength, max_exposure=3.0) != keys.uncertainty_pupil(
        wavelength=wavelength, max_exposure=np.nextafter(3.0, np.inf),
    )

    point = (12.0, 0.123456)
    nearby_point = (12.0000024, 0.1234564)
    assert keys.ngs_ho_psf(ngs=point) == keys.ngs_ho_psf(ngs=nearby_point)
    assert keys.ngs_ho_psf(ngs=point) != keys.ngs_ho_psf(ngs=(12.000003, 0.123456))
    assert keys.ngs_ho_psf(ngs=(0.0, 0.0)) == keys.ngs_ho_psf(ngs=(1e-14, -2e-6))

    asterism = ((*point, 400.0), (-2.0, 3.0, 521.0))
    nearby_asterism = ((*nearby_point, 400.4), asterism[1])
    settings = {"ngs_sensing_offsets": b"offsets"}
    guide = keys.guide_solution(asterism=asterism, **settings)
    assert guide == keys.guide_solution(asterism=nearby_asterism, **settings)
    assert guide != keys.guide_solution(asterism=asterism[::-1], **settings)
    assert guide != keys.guide_solution(asterism=((*point, 400.6), asterism[1]), **settings)

    points = (point, (1.0, 2.0))
    field = keys.field_covariance(asterism=asterism, points=points, **settings)
    assert field == keys.field_covariance(
        asterism=nearby_asterism, points=(nearby_point, points[1]), **settings,
    )
    assert field != keys.field_covariance(asterism=asterism, points=points[::-1], **settings)

    otf_settings = {"padded_side": 240, "pixel_scale": 11.0}
    otf = keys.fourier_noise_otf(asterism=((point, 13.27),), **otf_settings)
    assert otf == keys.fourier_noise_otf(asterism=((nearby_point, 13.274),), **otf_settings)
    assert otf != keys.fourier_noise_otf(asterism=((point, 13.276),), **otf_settings)


def test_cache_configuration_groups(calculated_guide_config):
    from ao_core.models.ho import MirrorGeometry

    config = calculated_guide_config
    pointing = config.with_updates(zenith_angle=30 * u.deg)
    assert pointing._cache_keys.ho_control != config._cache_keys.ho_control
    assert pointing._cache_keys.ho_imaging == config._cache_keys.ho_imaging
    assert pointing._cache_keys.lo_control != config._cache_keys.lo_control

    sources = replace(
        config.science_sources, directions=[[5, -3]] * u.arcsec, wavelengths=[2.2] * u.um,
    )
    other_field = config._with_prediction_axes(science_sources=sources, ngs=())
    assert other_field._cache_keys is config._cache_keys
    assert other_field._cache_keys.science_control == config._cache_keys.science_control
    assert other_field._cache_keys.science_imaging == config._cache_keys.science_imaging
    assert other_field._cache_keys.ngs_wfs == config._cache_keys.ngs_wfs
    assert other_field._cache_keys.ho_control == config._cache_keys.ho_control
    assert other_field._cache_keys.ho_imaging == config._cache_keys.ho_imaging
    assert other_field._cache_keys.lo_control == config._cache_keys.lo_control

    axes = [-1, 1] * u.m
    mirror = MirrorGeometry(
        actuator_axis=axes, valid_mask=np.ones((2, 2), dtype=bool),
        pupil_x=axes, pupil_y=axes,
    )
    calibrated = replace(config, mirror_geometries=(mirror, None))
    assert calibrated._cache_keys.ho_control != config._cache_keys.ho_control
    assert calibrated._cache_keys.ho_imaging == config._cache_keys.ho_imaging
    assert calibrated._cache_keys.lo_control != config._cache_keys.lo_control


def test_residual_coma_cache_uses_the_fitted_loop(calculated_guide_config, monkeypatch):
    from ao_core.models import RamCache
    from ao_core.models.control import FixedGainIntegrator
    from ao_core.models.lo import _analytical

    config = calculated_guide_config
    loop = config.low_order_loop
    nominal = FixedGainIntegrator(
        gain=float(loop.gain.value), delay=int(loop.delay_frames), frame_rate=loop.frame_rate,
    )
    fitted = replace(nominal, gain=0.375)
    cache = RamCache()
    monkeypatch.setattr(_analytical, "_prepare_residual_coma", lambda config, controller, optical: controller)

    assert config._cache_keys.lo_loop(nominal) == config._cache_keys.lo_loop()

    def prepare(config, controller, precision=Precision.F64):
        keys = CacheKeys(config._cache_keys, "full", precision)
        key = keys.residual_coma(controller=controller)
        return _analytical.prepare_residual_coma(config, controller, None, cache, key)

    assert prepare(config, nominal) is nominal
    assert prepare(config, fitted) is fitted

    revised = replace(config, low_order_loop=replace(loop, gain=0.375 * u.one))
    assert prepare(revised, replace(fitted)) is fitted
    single_precision = replace(fitted, dtype=np.float32)
    assert prepare(config, single_precision, precision=Precision.F32) is fitted


def test_guide_cache_reuses_interpolated_spots_across_ho_models(
    calculated_guide_config, monkeypatch, tmp_path,
):
    from ao_core.models import DiskCache, DiskCachePath
    from ao_core.models.ho import HoPsfPrediction
    from ao_core.models.lo import LoBlurModel, LoBlurRequest, LoSensingSettings
    from ao_core.stats import PsfMetadata

    config = calculated_guide_config
    axis = np.arange(-16, 17)
    image = np.exp(-(axis[:, None] ** 2 + axis ** 2) / (2 * 3 ** 2))
    calls = []

    def lookup(*, wavelength, ngs_positions):
        calls.append(lookup.cache_identity)
        return HoPsfPrediction(
            positions=ngs_positions, psfs=(image / image.sum())[None], full_flux=1.0,
            metadata=PsfMetadata(
                wavelength=wavelength, pixel_scale=9 * u.mas, tel_diameter=config.telescope.diameter,
                tel_pupil=config.pupil.amplitude * u.one,
            ),
        )

    lookup.cache_identity = ("guide_library", 1)
    request = LoBlurRequest(config=config, settings=LoSensingSettings(noise_model="gaussian"), ngs_ho=lookup)
    path = DiskCachePath(path=tmp_path / "warmed", retention="warmup", max_disk_bytes=500_000_000)
    cache = DiskCache(paths=(path,), max_bytes=0)
    first = LoBlurModel(model="reduced", cache=cache).predict(request)
    full = LoBlurModel(model="full", cache=cache)
    second = full.predict(request)
    assert calls == [("guide_library", 1)]
    np.testing.assert_array_equal(first.residual_covariance.total, second.residual_covariance.total)

    explicit = replace(request.settings, reconstructor_noise_covariance=np.eye(2) * u.mas**2)
    assert explicit._ngs_sensing_offsets_key == request.settings._ngs_sensing_offsets_key
    get_or_compute = cache.get_or_compute

    def geometry_only(entry_name, *args, **kwargs):
        assert entry_name == "lo_geometry"
        return get_or_compute(entry_name, *args, **kwargs)

    with monkeypatch.context() as patches:
        patches.setattr(cache, "get_or_compute", geometry_only)
        full.predict(replace(request, settings=explicit))
    assert calls == [("guide_library", 1), ("guide_library", 1)]

    lookup.cache_identity = ("guide_library", 2)
    full.predict(request)
    assert calls == [("guide_library", 1), ("guide_library", 1), ("guide_library", 2)]


def test_guide_solution_cache_requires_ngs_lookup_identity(calculated_guide_config):
    from ao_core.models import FullPsfInputs, FullPsfModel, FullPsfRequest, RamCache
    from ao_core.models.ho import HoPsfPrediction
    from ao_core.models.lo import LoBlurModel, LoBlurRequest
    from ao_core.stats import PsfMetadata

    config = calculated_guide_config
    axis = np.arange(-16, 17)
    image = np.exp(-(axis[:, None] ** 2 + axis ** 2) / (2 * 3 ** 2))

    def lookup(*, wavelength, ngs_positions):
        return HoPsfPrediction(
            positions=ngs_positions,
            psfs=(image / image.sum())[None],
            full_flux=1.0,
            metadata=PsfMetadata(
                wavelength=wavelength, pixel_scale=9 * u.mas, tel_diameter=config.telescope.diameter,
                tel_pupil=config.pupil.amplitude * u.one,
            ),
        )

    request = LoBlurRequest(config=config, ngs_ho=lookup)
    LoBlurModel(model="reduced").predict(request)
    with pytest.raises(ValueError, match="NGS HO lookup requires cache_identity"):
        LoBlurModel(model="reduced", cache=RamCache()).predict(request)
    with pytest.raises(ValueError, match="NGS HO lookup requires cache_identity"):
        FullPsfModel(model="reduced", cache=RamCache()).predict(
            FullPsfRequest(config=config), inputs=FullPsfInputs(ngs_ho=lookup),
        )


def test_modal_cache_keys_use_the_effective_grid_for_each_calculation(calculated_guide_config, tmp_path):
    from ao_core.models import DiskCache, DiskCachePath

    config = calculated_guide_config
    settings = config.sampling_uncertainty_model
    full_change = replace(config, sampling_uncertainty_model=replace(settings, full_zernike_radial_order=7))
    reduced_change = replace(config, sampling_uncertainty_model=replace(settings, reduced_zernike_radial_order=7))
    side, period, metadata = HoPsfModel._science_layout(config)
    wave = metadata.wavelength.to_value(u.m)
    keys32 = CacheKeys(config._cache_keys, "reduced", Precision.F32)
    persistent = DiskCachePath(path=tmp_path / "warmed", retention="warmup", max_disk_bytes=500_000_000)
    seed = HoPsfModel(model="reduced", precision=Precision.F32, cache=DiskCache(paths=(persistent,), max_bytes=0))
    seed._prepare_reduced(config, period, wave, side, keys32)
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    cache = DiskCache(paths=(readonly,))
    cpu32 = HoPsfModel(model="reduced", precision=Precision.F32, cache=cache)
    cpu64 = HoPsfModel(model="reduced", precision=Precision.F64, cache=cache)
    keys64 = CacheKeys(full_change._cache_keys, "reduced", Precision.F64)
    changed_keys = CacheKeys(reduced_change._cache_keys, "reduced", Precision.F32)
    reduced = cpu32._prepare_reduced(config, period, wave, side, keys32)
    assert cpu64._prepare_reduced(full_change, period, wave, side, keys64) is reduced
    assert cpu32._prepare_reduced(reduced_change, period, wave, side, changed_keys) is not reduced
    assert cpu32._prepare_reduced(config, None, wave, None, keys32) is not reduced
    keys = config._cache_keys
    assert reduced_change._cache_keys.model_grid("full") == keys.model_grid("full")
    assert reduced_change._cache_keys.model_grid("reduced") != keys.model_grid("reduced")
    assert full_change._cache_keys.model_grid("full") != keys.model_grid("full")
    assert full_change._cache_keys.model_grid("reduced") == keys.model_grid("reduced")


@pytest.mark.parametrize("use_cache", [False, True])
def test_calculated_lo_requires_a_pupil(calculated_guide_config, use_cache):
    from ao_core.models import RamCache
    from ao_core.models.lo import LoBlurModel, LoBlurRequest

    request = LoBlurRequest(config=replace(calculated_guide_config, pupil=None))
    cache = RamCache() if use_cache else None
    with pytest.raises(ValueError, match="LO temporal response requires an atmosphere, pupil"):
        LoBlurModel(model="reduced", cache=cache).predict(request)


@pytest.mark.parametrize("variant", ["reduced", "full"])
def test_full_psf_reuses_preparation_across_calls(calculated_guide_config, monkeypatch, variant):
    from ao_core.models import FullPsfCase, FullPsfModel, FullPsfRequest, RamCache
    from ao_core.models.lo import LoBlurModel, LoSensingSettings

    config = replace(
        calculated_guide_config,
        science_detector=replace(calculated_guide_config.science_detector, field_of_view=48 * u.pix),
    )
    positions = config.science_sources.directions
    case = FullPsfCase(
        asterism=config.ngs, science_positions=positions[[0]],
        wavelengths=config.science_sources.wavelengths, exposures=[0.002] * u.s,
    )
    settings = LoSensingSettings(noise_model="gaussian")
    request = FullPsfRequest(config=config, cases=(case,), lo_settings=settings)
    actual_solve = LoBlurModel.solve_control
    solves = []

    def solve_control(**kwargs):
        solves.append(None)
        return actual_solve(**kwargs)

    monkeypatch.setattr(LoBlurModel, "solve_control", staticmethod(solve_control))
    reference = FullPsfModel(model=variant).predict(request, include_uncertainty=True)[0][0]
    cache = RamCache()
    cold = FullPsfModel(model=variant, cache=cache).predict(request, include_uncertainty=True)[0][0]
    assert 0 < cache.size_bytes <= cache.max_bytes
    entries = {key[0] for _, key in cache._entries}
    assert "ngs_optics" in entries
    assert entries.isdisjoint({"science_optics", "science_ho_psf", "ngs_ho_psf"})
    before = cache.size_bytes
    # Fresh model and fresh request records share by physical value.
    warm = FullPsfModel(model=variant, cache=cache).predict(
        replace(request, cases=(replace(case),)), include_uncertainty=True,
    )[0][0]
    assert len(solves) == 3
    assert cache.size_bytes == before
    for result in (cold, warm):
        np.testing.assert_array_equal(result.psfs, reference.psfs)
        for name, metric in result.uncertainty.metrics.items():
            expected = reference.uncertainty.metrics[name]
            np.testing.assert_array_equal(metric.mean, expected.mean)
            np.testing.assert_array_equal(metric.variance, expected.variance)
            np.testing.assert_array_equal(metric.coefficient, expected.coefficient)
    changed = replace(case, asterism=(replace(config.ngs[0], flux=config.ngs[0].flux * 1.1),))
    FullPsfModel(model=variant, cache=cache).predict(
        replace(request, cases=(changed,)), include_uncertainty=False,
    )
    assert len(solves) == 4

    if variant == "reduced":
        sampling = config.sampling_uncertainty_model
        changed_config = replace(
            config, sampling_uncertainty_model=replace(
                sampling,
                reduced_radial_nodes=(sampling.reduced_radial_nodes or sampling.science_min_radial_nodes) + 2,
            ),
        )
        changed_request = replace(request, config=changed_config)
        changed = FullPsfModel(model=variant, cache=cache).predict(changed_request)[0][0]
        assert len(solves) == 5
        expected = FullPsfModel(model=variant).predict(changed_request)[0][0]
        np.testing.assert_array_equal(changed.psfs, expected.psfs)


@pytest.mark.parametrize("variant", ["reduced", "full"])
@pytest.mark.parametrize("use_cache", [False, True])
def test_batch_renders_shared_guide_position_once(calculated_guide_config, monkeypatch, variant, use_cache):
    from ao_core.models import (
        FullPsfCase,
        FullPsfModel,
        FullPsfOutput,
        FullPsfRequest,
        RamCache,
    )
    from ao_core.models.lo import LoSensingSettings

    config = replace(
        calculated_guide_config,
        atmosphere=replace(calculated_guide_config.atmosphere, fried_parameter=0.5 * u.m),
        low_order_detector=replace(calculated_guide_config.low_order_detector, field_of_view=25 * u.pix),
        science_detector=replace(calculated_guide_config.science_detector, field_of_view=48 * u.pix),
    )
    shared = config.ngs[0]
    first = replace(shared, position=[0, 0] * u.arcsec)
    second = replace(shared, position=[-6, 8] * u.arcsec)
    brighter = replace(shared, flux=shared.flux * 1.5)
    case = FullPsfCase(
        asterism=(shared, first), science_positions=config.science_sources.directions[[0]],
        wavelengths=config.science_sources.wavelengths,
    )
    cases = (case, replace(case, asterism=(second, brighter)))
    request = FullPsfRequest(
        config=config, cases=cases, lo_settings=LoSensingSettings(noise_model="gaussian"),
    )
    outputs = (FullPsfOutput.LO_DIAGNOSTICS,)
    cache = RamCache() if use_cache else None
    model = FullPsfModel(model=variant, cache=cache)
    references = [
        model.predict(replace(request, cases=(item,)), requested_outputs=outputs)[0][0]
        for item in cases
    ]
    renders = []
    render_images = HoPsfModel._render_images

    def record_guide_images(self, config, *args):
        if self._guide_images:
            renders.append(config.science_sources.directions.to_value(u.arcsec))
        return render_images(self, config, *args)

    monkeypatch.setattr(HoPsfModel, "_render_images", record_guide_images)
    batch = model.predict(request, requested_outputs=outputs)
    assert len(renders) == 1
    np.testing.assert_array_equal(renders[0], [[6, -8], [0, 0], [-6, 8]])
    for (prediction,), reference in zip(batch, references, strict=True):
        np.testing.assert_array_equal(prediction.psfs, reference.psfs)
        assert prediction.full_flux == reference.full_flux
        actual = prediction.lo_diagnostics.sensing
        expected = reference.lo_diagnostics.sensing
        np.testing.assert_array_equal(actual.psfs, expected.psfs)
        np.testing.assert_array_equal(actual.photons_per_frame, expected.photons_per_frame)
        np.testing.assert_array_equal(actual.gains, expected.gains)
        np.testing.assert_array_equal(actual.variances, expected.variances)
    assert batch[0][0].lo_diagnostics.sensing.psfs[0] is batch[1][0].lo_diagnostics.sensing.psfs[1]
    assert batch[0][0].lo_diagnostics.sensing.photons_per_frame[0] != batch[1][0].lo_diagnostics.sensing.photons_per_frame[1]


def test_ngs_prediction_decodes_spot_grid_and_keys_it_separately(tmp_path, config):
    from ao_core.models import RamCache

    ini = tmp_path / "spot.ini"
    ini.write_text(
        "[sensor_LO]\nFieldOfView = 5\nPixelScale = 100\n"
        "SpotPSFSize = 8\nSpotPSFPixelScale = 20\n"
    )
    optics = load_ao_configuration(ini, decode=decode_ho_psf)
    config = replace(
        config,
        low_order_sources=SourceConfig(wavelengths=[700] * u.nm),
        low_order_detector=optics.low_order_detector,
        spot_psf_grid=optics.spot_psf_grid,
    )
    positions = [[0, 0], [10, 0]] * u.arcsec
    model = HoPsfModel(cache=RamCache())
    result = model.predict_ngs(config, positions=positions)
    np.testing.assert_array_equal(result.positions, positions)
    assert result.psfs.shape == (2, 8, 8)
    assert result.metadata.pixel_scale == 20 * u.mas
    assert result.full_flux == 1
    assert config.low_order_detector.field_of_view == 5 * u.pix

    wider = replace(config, spot_psf_grid=replace(config.spot_psf_grid, field_of_view=12 * u.pix))
    other = model.predict_ngs(wider, positions=positions)
    assert other.psfs.shape == (2, 12, 12)
    keys = CacheKeys(config._cache_keys, model.model, model.precision)
    wider_keys = CacheKeys(wider._cache_keys, model.model, model.precision)
    assert keys.ngs_optics() != wider_keys.ngs_optics()
    assert keys.ngs_ho_psf(ngs=(0, 0)) != wider_keys.ngs_ho_psf(ngs=(0, 0))
    assert keys.lo_geometry() == wider_keys.lo_geometry()
    with pytest.raises(ValueError, match="Set both SpotPSFSize and SpotPSFPixelScale"):
        replace(config, spot_psf_grid=DetectorConfig(field_of_view=8 * u.pix))


def test_guide_psfs_reuse_normalized_cache_pixels(corrected_config, monkeypatch, tmp_path):
    from ao_core.models import DiskCache, DiskCachePath

    config = corrected_config
    points = tuple(map(tuple, config.science_sources.directions.to_value(u.arcsec)))
    keys = CacheKeys(config._cache_keys, "full", Precision.F64)
    path = DiskCachePath(path=tmp_path, retention="warmup", max_disk_bytes=1_000_000)
    writer = DiskCache(paths=(path,))
    renders = []

    def render(self, config, *args):
        renders.append(None)
        return np.full((len(points), 3, 3), 0.125), 2.0

    monkeypatch.setattr(HoPsfModel, "_render_images", render)
    warmup = HoPsfModel._for_guides("full", Backend.CPU, Precision.F64, writer)
    seeded, _ = warmup._predict_guide_images(config, keys)
    reader = DiskCache(paths=(replace(path, retention="readonly", max_disk_bytes=None),))
    model = HoPsfModel._for_guides("full", Backend.CPU, Precision.F64, reader)
    loaded, _ = model._predict_guide_images(config, keys)
    for point, expected, image in zip(points, seeded, loaded, strict=True):
        entry = ("warmup_only", ("ngs_ho_psf", *keys.ngs_ho_psf(ngs=point)))
        cached_image, full_flux = reader._get(entry)
        assert image is cached_image
        assert full_flux == 1.0
        assert not image.flags.writeable
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_array_equal(image, np.full((3, 3), 0.0625))
    assert len(renders) == 1


@pytest.mark.parametrize(("variant", "supplied_science"), [("reduced", False), ("reduced", True), ("full", False)])
def test_full_psf_reloads_preparation_from_disk(
    calculated_guide_config, monkeypatch, tmp_path, variant, supplied_science,
):
    from ao_core.models import (
        DiskCache,
        DiskCachePath,
        FullPsfCase,
        FullPsfInputs,
        FullPsfModel,
        FullPsfRequest,
    )
    from ao_core.models._pupil_sampling import PupilSampling
    from ao_core.models.ho import _reduced
    from ao_core.models.lo import LoSensingSettings, _analytical

    base = calculated_guide_config
    config = replace(base, science_detector=replace(base.science_detector, field_of_view=48 * u.pix))
    case = FullPsfCase(
        asterism=config.ngs, science_positions=config.science_sources.directions[[0]],
        wavelengths=config.science_sources.wavelengths, exposures=[0.002] * u.s,
    )
    request = FullPsfRequest(
        config=config, cases=(case,), lo_settings=LoSensingSettings(noise_model="gaussian"),
    )
    ho_config = replace(
        config, science_sources=replace(config.science_sources, directions=case.science_positions),
    )
    if supplied_science:
        image = HoPsfModel(model=variant).predict(HoPsfRequest(config=ho_config))

        def science_lookup(*, wavelength, science_positions):
            assert wavelength == image.metadata.wavelength
            np.testing.assert_array_equal(science_positions, image.positions)
            return image

        inputs = FullPsfInputs(science_ho=science_lookup)
    else:
        inputs = FullPsfInputs()

    persistent = DiskCachePath(path=tmp_path / "warmed", retention="warmup", max_disk_bytes=2_000_000_000)
    first = DiskCache(paths=(persistent,), max_bytes=0)
    result = FullPsfModel(model=variant, cache=first).predict(
        request, inputs=inputs, include_uncertainty=True,
    )[0][0]
    assert first.size_bytes == 0
    assert first.disk_size_bytes > 0

    def unexpected(*args, **kwargs):
        raise AssertionError("A disk hit should skip preparation")

    monkeypatch.setattr(_analytical, "_prepare_analytical_geometry", unexpected)
    monkeypatch.setattr(_analytical, "_solve_guides", unexpected)
    monkeypatch.setattr(_analytical._AnalyticalLoCovariances, "filtered_covariances", unexpected)
    monkeypatch.setattr(HoPsfModel, "_render_images", unexpected)
    if variant == "reduced":
        monkeypatch.setattr(_reduced, "prepare_reduced", unexpected)
        monkeypatch.setattr(_reduced._PreparedReduced, "render", unexpected)
    else:
        monkeypatch.setattr(HoPsfModel, "_prepare_full", unexpected)
        monkeypatch.setattr(PupilSampling, "prepare", unexpected)
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    working = DiskCachePath(path=tmp_path / "working", retention="lru", max_disk_bytes=2_000_000_000)
    reader = DiskCache(paths=(readonly, working))
    warm = FullPsfModel(model=variant, cache=reader).predict(
        request, inputs=inputs, include_uncertainty=True,
    )[0][0]
    np.testing.assert_array_equal(warm.psfs, result.psfs)
    if variant == "reduced" and not supplied_science:
        # The streaming uncertainty path also seeds the ordinary HO image lookup.
        image = HoPsfModel(model="reduced", cache=reader).predict(HoPsfRequest(config=ho_config))
        np.testing.assert_array_equal(image.positions, case.science_positions)
    else:
        name = "sampling_optics" if supplied_science else "uncertainty_pupil"
        policy, = (policy for policy, key in reader._entries if key[0] == name)
        assert policy == "warmup_only"
    if supplied_science:
        longer_case = replace(case, exposures=[0.004] * u.s)
        longer_request = replace(request, cases=(longer_case,))
        longer = FullPsfModel(model=variant, cache=reader).predict(
            longer_request, inputs=inputs, include_uncertainty=True,
        )[0][0]
        np.testing.assert_array_equal(longer.psfs, warm.psfs)
    assert reader.disk_size_bytes == 0
    for name, metric in result.uncertainty.metrics.items():
        np.testing.assert_array_equal(warm.uncertainty.metrics[name].mean, metric.mean)
        np.testing.assert_array_equal(warm.uncertainty.metrics[name].variance, metric.variance)
        np.testing.assert_array_equal(warm.uncertainty.metrics[name].coefficient, metric.coefficient)


def test_analytical_field_covariances_reuse_only_warmed_fields(
    calculated_guide_config, monkeypatch, tmp_path,
):
    from ao_core.models import DiskCache, DiskCachePath
    from ao_core.models.lo import LoBlurModel, LoBlurRequest, _analytical

    config = calculated_guide_config
    request = LoBlurRequest(config=config)
    persistent = DiskCachePath(path=tmp_path / "warmed", retention="warmup", max_disk_bytes=500_000_000)
    seed = DiskCache(paths=(persistent,), max_bytes=0)
    expected = LoBlurModel(model="reduced", cache=seed).predict(request)
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    working = DiskCachePath(path=tmp_path / "working", retention="lru", max_disk_bytes=500_000_000)
    cache = DiskCache(paths=(readonly, working))
    model = LoBlurModel(model="reduced", cache=cache)
    covariance_type = _analytical._AnalyticalLoCovariances
    evaluate = covariance_type.filtered_covariances
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["error_breakdown"])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(covariance_type, "filtered_covariances", record)
    new_wave = replace(config.science_sources, wavelengths=[2.2] * u.um)
    warm = model.predict(replace(request, config=replace(config, science_sources=new_wave)))
    np.testing.assert_array_equal(warm.residual_covariance.total, expected.residual_covariance.total)
    assert not calls
    before = cache.size_bytes

    other_sources = SourceConfig(directions=[[5, -3]] * u.arcsec, wavelengths=new_wave.wavelengths)
    other_field = replace(request, config=replace(config, science_sources=other_sources))
    first = model.predict(other_field)
    second = model.predict(other_field)
    np.testing.assert_array_equal(first.residual_covariance.total, second.residual_covariance.total)
    assert calls == [False, False]

    get_or_compute = cache.get_or_compute

    def without_field_cache(entry_name, *args, **kwargs):
        assert entry_name != "field_covariance"
        return get_or_compute(entry_name, *args, **kwargs)

    with monkeypatch.context() as patches:
        patches.setattr(cache, "get_or_compute", without_field_cache)
        breakdown = model.predict(replace(request, error_breakdown=True))
    assert breakdown.error_breakdown is not None
    np.testing.assert_array_equal(breakdown.residual_covariance.total, expected.residual_covariance.total)
    assert calls == [False, False, True]
    assert cache.size_bytes == before
    assert cache.disk_size_bytes == 0


@pytest.mark.parametrize(
    ("supplied_science", "noise_model"),
    [(False, "gaussian"), (True, "gaussian"), (False, "sampled"), (False, "fourier")],
)
def test_full_psf_batch_reuses_calculated_asterism_and_orders_axes(
    calculated_guide_config, monkeypatch, supplied_science, noise_model,
):
    import weakref

    from ao_core.models import (
        FullPsfCase,
        FullPsfInputs,
        FullPsfModel,
        FullPsfOutput,
        FullPsfRequest,
        _full_psf_batch,
    )
    from ao_core.models.ho import _reduced
    from ao_core.models.lo import LoBlurModel, LoSensingSettings
    from ao_core.models.lo import _blur as lo_blur

    monkeypatch.setattr(lo_blur, "_ONE_NGS_NOISE_FRAMES", 4096)
    monkeypatch.setattr(lo_blur, "_CENTROID_FFT_SIDE", 256)
    lo_settings = LoSensingSettings(
        noise_model=noise_model, fourier_frequency_band=4.5 if noise_model == "fourier" else None,
    )

    config = calculated_guide_config
    positions = config.science_sources.directions
    first = FullPsfCase(
        asterism=config.ngs, science_positions=positions[[1, 0]],
        wavelengths=[1.2, 1.6] * u.um, exposures=[0.004, 0.002] * u.s,
    )
    second = FullPsfCase(
        asterism=config.ngs, science_positions=positions[[2, 0, 0]],
        wavelengths=[1.6, 1.6] * u.um, exposures=[0.002, 0.002] * u.s,
    )
    model = FullPsfModel(model="reduced")
    outputs = (FullPsfOutput.LO_COVARIANCE, FullPsfOutput.SCIENCE_HO)
    original = LoBlurModel.solve_control
    solves = []
    science_lookups = []
    ho = HoPsfModel(model="reduced")

    def science_lookup(*, wavelength, science_positions):
        science_lookups.append((wavelength, science_positions))
        sources = replace(
            config.science_sources,
            directions=science_positions,
            wavelengths=wavelength[None],
        )
        image = ho.predict(HoPsfRequest(config=replace(config, science_sources=sources)))
        row_wavelengths = wavelength * (1 + science_positions[:, 0].to_value(u.arcsec) * 1e-10)
        metadata = replace(image.metadata, wavelength=row_wavelengths)
        return replace(image, metadata=metadata)

    inputs = FullPsfInputs(science_ho=science_lookup if supplied_science else None)

    def solve_control(**kwargs):
        solves.append(kwargs["sensing_gains"])
        return original(**kwargs)

    blur_preparations = []
    prepare_blur = _full_psf_batch._prepare_science_blur

    def record_blur(model, pixel_scale, image_shape, lo, retained, **kwargs):
        blur_preparations.append(image_shape)
        return prepare_blur(model, pixel_scale, image_shape, lo, retained, **kwargs)

    previous_field = None
    fields = []
    field = _reduced._PreparedReduced.field

    def track_field(self, xy, **kwargs):
        nonlocal previous_field
        assert previous_field is None or previous_field() is None
        result = field(self, xy, **kwargs)
        previous_field = weakref.ref(result.coherence)
        fields.append(tuple(xy))
        return result

    lo_responses = []
    prepare_lo_response = _full_psf_batch._LoResponse

    def record_lo_response(*args):
        lo_response = prepare_lo_response(*args)
        lo_responses.append(lo_response)
        return lo_response

    monkeypatch.setattr(_full_psf_batch, "_prepare_science_blur", record_blur)
    monkeypatch.setattr(_reduced._PreparedReduced, "field", track_field)
    monkeypatch.setattr(_full_psf_batch, "_LoResponse", record_lo_response)
    monkeypatch.setattr(LoBlurModel, "solve_control", staticmethod(solve_control))
    results = model.predict(
        FullPsfRequest(config=config, cases=(first, second), lo_settings=lo_settings),
        inputs=inputs, requested_outputs=outputs, include_uncertainty=True,
    )
    assert len(solves) == 1
    assert results[1][0] is results[1][1]
    assert len(blur_preparations) == 2
    assert len(fields) == 6 + (5 if supplied_science else 0)  # guide, science and provider fields
    assert previous_field() is None
    assert len(lo_responses) == 2
    if supplied_science:
        assert len(science_lookups) == 2
        first_wave, first_positions = science_lookups[0]
        second_wave, second_positions = science_lookups[1]
        assert first_wave == first.wavelengths[0]
        assert second_wave == first.wavelengths[1]
        np.testing.assert_array_equal(first_positions, positions[[1, 0]])
        np.testing.assert_array_equal(second_positions, positions[[1, 0, 2]])

    for case, predictions in zip((first, second), results, strict=True):
        for wavelength, actual in zip(case.wavelengths, predictions, strict=True):
            expected = model.predict(
                FullPsfRequest(
                    config=replace(
                        config, science_sources=replace(
                            config.science_sources, directions=case.science_positions,
                            wavelengths=wavelength[None],
                        ),
                    ),
                    exposures=case.exposures,
                    lo_settings=lo_settings,
                ),
                inputs=inputs, requested_outputs=outputs, include_uncertainty=True,
            )
            np.testing.assert_array_equal(actual.positions, case.science_positions)
            np.testing.assert_array_equal(actual.metadata.wavelength, expected.metadata.wavelength)
            assert actual.full_flux == expected.full_flux
            np.testing.assert_allclose(actual.psfs, expected.psfs, atol=1e-6, rtol=1e-10)
            np.testing.assert_allclose(actual.lo_covariance, expected.lo_covariance, atol=1e-10)
            np.testing.assert_array_equal(actual.science_ho.psfs, expected.science_ho.psfs)
            for name, metric in expected.uncertainty.metrics.items():
                computed = actual.uncertainty.metrics[name]
                np.testing.assert_allclose(computed.mean, metric.mean, rtol=1e-10)
                np.testing.assert_allclose(computed.variance, metric.variance, rtol=1e-9)



def test_single_science_lookup_preserves_repeated_rows_and_float32_pixel_scale(
    calculated_guide_config,
):
    from ao_core.models import (
        FullPsfInputs,
        FullPsfModel,
        FullPsfOutput,
        FullPsfRequest,
    )
    from ao_core.models.ho import HoPsfPrediction
    from ao_core.stats import PsfMetadata

    config = calculated_guide_config
    positions = config.science_sources.directions[[0, 1, 2, 0, 1]]
    config = replace(config, science_sources=replace(config.science_sources, directions=positions))
    images = np.zeros((len(positions), 16, 16), dtype=np.float32)
    images[:, 8, 8] = np.arange(1, len(positions) + 1, dtype=np.float32)
    scale = 0.01002 * u.arcsec
    calls = []

    def science_lookup(*, wavelength, science_positions):
        calls.append(science_positions)
        return HoPsfPrediction(
            positions=science_positions,
            psfs=images,
            metadata=PsfMetadata(
                wavelength=wavelength,
                pixel_scale=scale,
                tel_diameter=config.telescope.diameter,
                tel_pupil=config.pupil.amplitude * u.one,
            ),
            full_flux=7.0,
        )

    model = FullPsfModel(model="reduced", precision=Precision.F32)
    result = model.predict(
        FullPsfRequest(config=config),
        inputs=FullPsfInputs(science_ho=science_lookup),
        requested_outputs=(FullPsfOutput.SCIENCE_HO, FullPsfOutput.DISPLACEMENT),
    )
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], positions)
    np.testing.assert_array_equal(result.positions, positions)
    np.testing.assert_array_equal(result.science_ho.psfs, images)
    assert result.full_flux == 7.0
    expected = model.apply_blur(
        ho_psfs=images, pixel_scale=scale,
        displacement_distribution=result.displacement_distribution,
    )
    np.testing.assert_array_equal(result.psfs, expected)


def test_calculated_guide_psf_excludes_science_ncpa(calculated_guide_config):
    from ao_core.models import FullPsfModel, FullPsfOutput, FullPsfRequest

    config = replace(
        calculated_guide_config,
        static_opd_sampling="original_map",
        low_order_detector=replace(
            calculated_guide_config.low_order_detector, field_of_view=11 * u.pix
        ),
    )
    y, x = np.indices(config.pupil.amplitude.shape) - 15.5
    common_opd = (0.2 * (x**2 + y**2)) * u.nm
    science_ncpa = (0.8 * x * y) * u.nm
    common_pupil = replace(config.pupil, static_opd=common_opd)
    with_ncpa = replace(config, pupil=replace(common_pupil, science_ncpa=science_ncpa))
    common = replace(config, pupil=common_pupil)

    model = FullPsfModel(model="reduced")
    outputs = (
        FullPsfOutput.SCIENCE_HO,
        FullPsfOutput.LO_DIAGNOSTICS,
        FullPsfOutput.LO_COVARIANCE,
    )
    original = model.predict(FullPsfRequest(config=common), requested_outputs=outputs)
    perturbed = model.predict(FullPsfRequest(config=with_ncpa), requested_outputs=outputs)
    flat = model.predict(FullPsfRequest(config=config), requested_outputs=outputs)

    assert not np.allclose(original.science_ho.psfs, perturbed.science_ho.psfs)
    for before, after in zip(
        original.lo_diagnostics.sensing.psfs, perturbed.lo_diagnostics.sensing.psfs, strict=True
    ):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(
        original.lo_diagnostics.sensing.gains, perturbed.lo_diagnostics.sensing.gains
    )
    np.testing.assert_array_equal(original.lo_covariance, perturbed.lo_covariance)
    assert not np.allclose(
        original.lo_diagnostics.sensing.psfs[0], flat.lo_diagnostics.sensing.psfs[0]
    )
    assert not np.allclose(original.science_ho.psfs, flat.science_ho.psfs)


@pytest.mark.parametrize(
    "directions", [[[0, 0]], [[-30, 0], [0, -30], [30, 0], [0, 30]]]
)
def test_reduced_prediction_with_and_without_directional_correction(
    corrected_config, directions
):
    from ao_core.models.uncertainty import SamplingSettings

    config = replace(
        corrected_config,
        pupil=Pupil(amplitude=np.ones((24, 24)), pitch=(4 / 24) * u.m),
        high_order_sources=replace(
            corrected_config.high_order_sources, directions=directions * u.arcsec
        ),
        sampling_uncertainty_model=SamplingSettings(
            zernike_radial_order=5,
            modal_pupil_samples=16,
            science_pupil_samples=16,
            science_min_radial_nodes=24,
            science_min_angular_nodes=32,
        ),
    )
    predictor = HoPsfModel(model="reduced")
    directional = predictor.predict(HoPsfRequest(config=config))
    common = predictor.predict(
        HoPsfRequest(
            config=replace(
                config, mirrors=config.mirrors[:1], residual_high_order_loop=None
            )
        )
    )
    for result in (common, directional):
        assert result.psfs.shape == (3, 16, 16)
        assert np.isfinite(result.psfs).all()
        fraction = result.psfs.sum(axis=(-2, -1)) / result.full_flux
        assert np.all((fraction > 0) & (fraction < 1))
    assert not np.allclose(common.psfs, directional.psfs)

    def supply_science(*, wavelength, science_positions):
        assert u.isclose(wavelength, directional.metadata.wavelength)
        np.testing.assert_array_equal(science_positions, directional.positions)
        return directional

    prediction = predictor._predict(
        HoPsfRequest(config=config), provider=supply_science
    )
    assert prediction is directional


@pytest.mark.parametrize(
    "route", ["probe", "float64_preflight", "optical_retry", "float64_failure"]
)
@pytest.mark.parametrize("backend", [Backend.CPU, Backend.MPS])
def test_mixed_precision_corrected_prediction(
    corrected_config, monkeypatch, request, route, backend
):
    if backend == Backend.MPS:
        request.getfixturevalue("mps_device")
    prediction_request = HoPsfRequest(config=corrected_config)
    phase_pairs_need_float64 = _model.phase_pairs_need_float64
    probe_calls = []

    def track_probe(*args, **options):
        probe_calls.append(None)
        if route == "float64_preflight":
            return len(probe_calls) == 1
        if route in ("optical_retry", "float64_failure"):
            return False
        return phase_pairs_need_float64(*args, **options)

    monkeypatch.setattr(_model, "phase_pairs_need_float64", track_probe)
    default = HoPsfModel().predict(prediction_request)
    assert not probe_calls

    cross_calls = []
    field_cross = _model.TwoStageCovariance.field_cross

    def record_cross(cross, dtype):
        cross_calls.append((np.dtype(dtype).name, len(cross)))
        if route == "float64_failure" or (
            route == "optical_retry" and len(cross_calls) == 1
        ):
            cross[0] = np.nan
        return cross

    def track_cross(self, *args, dtype):
        if backend == Backend.MPS:
            assert np.dtype(dtype) == np.float64
        return record_cross(field_cross(self, *args, dtype=dtype), dtype)

    optical_dtypes = []
    coherence_lags = _optics.coherence_lags

    def track_optics(pupil, residual, field):
        optical_dtypes.append(residual.diagonal.dtype.name)
        return coherence_lags(pupil, residual, field)

    monkeypatch.setattr(_model.TwoStageCovariance, "field_cross", track_cross)
    monkeypatch.setattr(_optics, "coherence_lags", track_optics)
    if backend == Backend.MPS:
        integrate = _metal.MpsPupilOptics.coherence_lags
        query_type = _metal_queries.MpsScienceCommandQueries
        contract = query_type.phase_command_cross

        def track_metal_optics(self, *args):
            optical_dtypes.append(Precision.F32)
            return integrate(self, *args)

        def track_metal_cross(self, *args):
            cross = contract(self, *args)
            assert cross.device.type == "mps"
            return record_cross(cross, np.float32)

        monkeypatch.setattr(query_type, "phase_command_cross", track_metal_cross)
        monkeypatch.setattr(_metal.MpsPupilOptics, "coherence_lags", track_metal_optics)
    model = HoPsfModel(backend=backend, precision=Precision.F32)
    first_batch = 2 if backend == Backend.MPS else 3
    if route == "float64_failure":
        with pytest.raises(
            _optics.InvalidCovarianceOptics, match="nonfinite PSF intensity"
        ):
            model.predict(prediction_request)
        assert optical_dtypes == [Precision.F32, Precision.F64]
        assert cross_calls == [(Precision.F32, first_batch), (Precision.F64, 1)]
        return

    mixed = model.predict(prediction_request)
    assert mixed.psfs.dtype == np.float64
    assert mixed.full_flux == default.full_flux
    np.testing.assert_array_equal(mixed.positions, default.positions)
    assert np.isfinite(mixed.psfs).all()
    relative_image_error = (
        np.abs(mixed.psfs - default.psfs).sum(axis=(1, 2)) / default.full_flux
    )
    assert np.all(relative_image_error < 1e-4)
    assert np.all(relative_image_error[1:] > 0)
    assert len(probe_calls) == 3
    expected_dtypes = {
        "probe": [Precision.F32, Precision.F32, Precision.F32],
        "float64_preflight": [Precision.F64, Precision.F32, Precision.F32],
        "optical_retry": [Precision.F32, Precision.F64, Precision.F32, Precision.F32],
    }
    assert optical_dtypes == expected_dtypes[route]
    expected_cross_calls = [(Precision.F32, first_batch)]
    if route != "probe":
        expected_cross_calls.append((Precision.F64, 1))
    if backend == Backend.MPS:
        expected_cross_calls.append((Precision.F32, 1))
    assert cross_calls == expected_cross_calls


@pytest.fixture
def mps_device():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(
        torch.mps, "compile_shader"
    ):
        pytest.skip("Metal shader execution is unavailable")


@pytest.fixture
def ho_components():
    return HoPsfModel.Components(
        wfs=ShackHartmannWfs(),
        common_stage=HoPsfModel.Stage(
            dm=GaussianDm(),
            reconstructor=PhaseFitReconstructor(),
            control=ProjectedPolcController(),
        ),
        science_stage=HoPsfModel.Stage(
            dm=GaussianDm(),
            reconstructor=PhaseFitReconstructor(),
            control=DelayedResidualController(),
        ),
    )


@pytest.mark.parametrize("backend", [Backend.CPU, Backend.MPS])
@pytest.mark.parametrize("two_stage", [False, True])
def test_explicit_ho_components_match_defaults(
    corrected_config, ho_components, request, backend, two_stage
):
    if backend == Backend.MPS:
        request.getfixturevalue("mps_device")
    config = corrected_config
    if not two_stage:
        config = replace(
            config, mirrors=config.mirrors[:1], residual_high_order_loop=None
        )
        ho_components = replace(ho_components, science_stage=None)
    prediction_request = HoPsfRequest(config=config)
    default = HoPsfModel(backend=backend).predict(prediction_request)
    explicit = HoPsfModel(components=ho_components, backend=backend).predict(
        prediction_request
    )
    np.testing.assert_array_equal(explicit.positions, default.positions)
    assert explicit.full_flux == default.full_flux
    scaled_error = (
        abs(explicit.psfs - default.psfs).sum(axis=(1, 2)) / default.full_flux
    )
    # Metal combines pupil pairs with parallel atomic additions.
    assert np.max(scaled_error) <= (2e-7 if backend == Backend.MPS else 0)


@pytest.mark.parametrize("weights", [None, [-1.0]])
def test_invalid_common_fit_target_is_rejected_before_phase(
    corrected_config, monkeypatch, weights
):
    def prepare_atmosphere(*args):
        pytest.fail("Built atmospheric spectra before validating the fit target")

    monkeypatch.setattr(
        _atmosphere.AtmosphericPhaseModel, "prepare", prepare_atmosphere
    )
    fitting = (
        None
        if weights is None
        else replace(corrected_config.fitting, weights=weights * u.one)
    )
    prediction_request = HoPsfRequest(config=replace(corrected_config, fitting=fitting))
    with pytest.raises(ValueError, match="[Mm]irror fitting"):
        HoPsfModel().predict(prediction_request)


def test_supplied_slope_matrix_layout_and_ownership(corrected_config, ho_components):
    model = HoPsfModel(components=ho_components)
    request = HoPsfRequest(config=corrected_config)
    layout = model.command_layout(request, stage="common")
    assert layout.slopes.size == 2 * len(layout.slopes.lenslet_positions)
    with pytest.raises(ValueError, match="actuator-by-slope shape"):
        MatrixReconstructor(matrix=np.zeros(layout.shape[::-1]), layout=layout)
    with pytest.raises(TypeError, match="numerical array with values in metres"):
        MatrixReconstructor(matrix=np.full(layout.shape, 250.0) * u.mm, layout=layout)
    values = np.ones(layout.shape)
    reconstructor = MatrixReconstructor(matrix=values, layout=layout)
    values[0] = 0
    supplied = reconstructor.matrix(corrected_config.fitting.directions)
    assert np.all(supplied == 1)
    assert not supplied.flags.writeable

    reversed_layout = replace(
        layout, actuator_positions=layout.actuator_positions[::-1]
    )
    calibrated = replace(
        ho_components,
        common_stage=replace(
            ho_components.common_stage,
            reconstructor=MatrixReconstructor(matrix=values, layout=reversed_layout),
        ),
    )
    with pytest.raises(ValueError, match="actuator and slope order"):
        HoPsfModel(components=calibrated).predict(request)


@pytest.mark.parametrize("backend", [Backend.CPU, Backend.MPS])
def test_reconstructor_can_reuse_matrix_storage(
    corrected_config, ho_components, request, backend
):
    if backend == Backend.MPS:
        request.getfixturevalue("mps_device")
    prediction_request = HoPsfRequest(config=corrected_config)
    layout = HoPsfModel().command_layout(prediction_request, stage="common")
    rng = np.random.default_rng(94)
    common_rows = rng.normal(scale=0.04, size=layout.shape)
    science_rows = rng.normal(scale=0.04, size=layout.shape)

    class ReusedMatrix(BaseReconstructor, PreparedReconstructor):
        def __init__(self, rows, storage, reuse):
            self.rows = rows
            self.storage = storage
            self.reuse = reuse

        def prepare(self, *, sensing, dm, prior):
            return self

        def matrix(self, directions, *, weights=None):
            scale = 1 + 0.04 * directions.to_value(u.arcsec)[0, 0]
            np.multiply(self.rows, scale, out=self.storage)
            return self.storage if self.reuse else self.storage.copy()

    def predict(reuse):
        storage = np.empty(layout.shape)
        components = replace(
            ho_components,
            common_stage=replace(
                ho_components.common_stage,
                reconstructor=ReusedMatrix(common_rows, storage, reuse),
            ),
            science_stage=replace(
                ho_components.science_stage,
                reconstructor=ReusedMatrix(science_rows, storage, reuse),
            ),
        )
        return HoPsfModel(components=components, backend=backend).predict(
            prediction_request
        )

    reference = predict(False)
    reused = predict(True)
    error = abs(reused.psfs - reference.psfs).sum(axis=(1, 2)) / reference.full_flux
    assert np.max(error) <= (2e-7 if backend == Backend.MPS else 0)


def test_supplied_common_matrix_matches_direct_covariance_and_psf(
    corrected_config, ho_components, monkeypatch, record_property
):
    config = replace(
        corrected_config,
        fitting=None,
        tilt_removal="none",
        detector_origin="geometric",
        telescope=replace(corrected_config.telescope, zenith_angle=0 * u.deg),
        science_sources=replace(
            corrected_config.science_sources, directions=[[0, 0]] * u.arcsec
        ),
        high_order_sources=replace(
            corrected_config.high_order_sources,
            height=0 * u.m,
            wavelengths=corrected_config.science_sources.wavelengths,
        ),
        atmosphere=replace(
            corrected_config.atmosphere,
            layer_heights=[0] * u.m,
            wind_speeds=[12.5] * u.m / u.s,
            wind_directions=[0] * u.deg,
        ),
        residual_high_order_loop=LoopConfig(gain=0.8 * u.one, delay_frames=5),
    )
    period = 16.0
    bins = np.array([[1, 2], [2, -1], [4, 0], [-1, -2], [-2, 1], [-4, 0]])
    power = np.array([0.08, 0.12, 0.06] * 2)

    def spectrum(fx, fy, fried, outer_scale):
        result = np.zeros_like(fx)
        origin = len(fx) // 2
        result[tuple((bins + origin).T)] = power * period**2
        return result

    def no_tail(grid, pupil):
        return (
            np.zeros((pupil.side, pupil.side)),
            np.zeros_like(pupil.ramps),
            np.empty((0, 0)),
        )

    monkeypatch.setattr(_atmosphere, "von_karman_spectrum", spectrum)
    monkeypatch.setattr(_atmosphere.AtmosphericPhaseModel, "tail", no_tail)

    captured = {}
    render = _optics.coherence_lags

    def capture(pupil, residual, *args, **kwargs):
        captured["residual"] = residual
        captured["pupil"] = pupil
        return render(pupil, residual, *args, **kwargs)

    class CaptureScienceFit(PhaseFitReconstructor):
        def prepare(self, *, sensing, dm, prior):
            fit = super().prepare(sensing=sensing, dm=dm, prior=prior)
            captured["science_rows"] = fit.matrix(config.science_sources.directions)
            captured["science_dm"] = dm
            return fit

    monkeypatch.setattr(_optics, "coherence_lags", capture)
    prediction_request = HoPsfRequest(config=config)
    layout = HoPsfModel().command_layout(prediction_request, stage="common")
    positions = layout.actuator_positions.to_value(u.m)
    rounded_positions = np.nextafter(positions, 0.0) * u.m
    calibration_layout = replace(layout, actuator_positions=rounded_positions)
    rows = np.random.default_rng(151).normal(scale=0.05, size=layout.shape)
    components = replace(
        ho_components,
        common_stage=replace(
            ho_components.common_stage,
            reconstructor=MatrixReconstructor(matrix=rows, layout=calibration_layout),
        ),
        science_stage=replace(
            ho_components.science_stage, reconstructor=CaptureScienceFit()
        ),
    )
    prediction = HoPsfModel(components=components).predict(prediction_request)
    science_rows = captured["science_rows"]
    pupil = captured["pupil"]

    # Directly solve the two slope streams on each retained Fourier mode.
    frequencies = bins / period
    cells = layout.slopes.lenslet_positions.to_value(u.m)
    wave = np.exp(2j * np.pi * (cells @ frequencies.T))
    gradients = 2j * np.pi * frequencies.T * np.prod(np.sinc(frequencies), axis=1)
    raw = np.concatenate([wave * gradient for gradient in gradients])
    mean = np.kron(np.eye(2), np.full((len(cells), len(cells)), 1 / len(cells)))
    identity = np.eye(len(raw))
    common_dm = components.common_stage.dm.prepare(
        config=config.mirrors[0], pupil=config.pupil
    )
    sensing = components.wfs.prepare(
        pupil=config.pupil,
        telescope=config.telescope,
        guides=config.high_order_sources,
        lenslets=config.high_order_lenslets,
    )
    feedback = common_dm.slope_response(sensing) @ rows
    seconds_per_frame = 1 / 500
    frame_phase = np.exp(2j * np.pi * frequencies[:, 0] * 12.5 * seconds_per_frame)
    common_transfer = 0.3 * frame_phase**2 / (1 - 0.7 * frame_phase)
    common_slopes = np.column_stack(
        [
            np.linalg.solve(
                identity - transfer * mean @ feedback,
                transfer * (identity - mean) @ mode,
            )
            for transfer, mode in zip(common_transfer, raw.T, strict=True)
        ]
    )
    science_transfer = 0.8 * frame_phase**5
    science_slopes = science_transfer * (
        (identity - mean) @ (raw - feedback @ common_slopes)
    )
    assert (
        np.linalg.norm(science_slopes - science_transfer * ((identity - mean) @ raw))
        > 0.01
    )

    def dm_basis(dm):
        centres = dm.actuator_positions.to_value(u.m)
        separation = pupil.points[:, None, :] - centres
        return 0.25 ** np.sum(separation**2, axis=2)

    residual_modes = (
        np.exp(2j * np.pi * (pupil.points @ frequencies.T))
        - dm_basis(common_dm) @ rows @ common_slopes
        - dm_basis(captured["science_dm"]) @ science_rows @ science_slopes
    )
    covariance = ((residual_modes * power) @ residual_modes.conj().T).real
    residual = captured["residual"]
    covariance_error = 0.0
    for first, block in residual.blocks(rows=8):
        expected = covariance[first : first + len(block), first:]
        covariance_error = max(covariance_error, np.max(abs(block - expected)))
    assert covariance_error < 2e-12

    # Transform the pair-weighted coherence directly at the geometric pixel centres.
    variance = np.diag(covariance)
    coherence = np.exp(covariance - 0.5 * (variance[:, None] + variance))
    coherence *= np.outer(pupil.amplitude, pupil.amplitude)
    pixels = np.arange(16) - 7.5
    x, y = np.meshgrid(pixels, pixels, indexing="xy")
    detector_angles = np.column_stack((x.ravel(), y.ravel())) / period
    detector_wave = np.exp(-2j * np.pi * (detector_angles @ pupil.points.T))
    expected_image = np.sum(
        (detector_wave @ coherence) * detector_wave.conj(), axis=1
    ).real
    expected_image = expected_image.reshape(16, 16)
    image_error = (
        np.abs(prediction.psfs[0] - expected_image).sum() / prediction.full_flux
    )
    record_property("max_abs_covariance_error_rad2", float(covariance_error))
    record_property("psf_l1_error_over_full_flux", float(image_error))
    assert image_error < 2e-12


@pytest.mark.parametrize("backend", [Backend.CPU, Backend.MPS])
def test_corrected_prediction_without_tilt_removal(corrected_config, request, backend):
    if backend == Backend.MPS:
        request.getfixturevalue("mps_device")
    config = replace(corrected_config, tilt_removal="none")
    prediction_request = HoPsfRequest(config=config)
    reference = HoPsfModel().predict(prediction_request)
    prediction = HoPsfModel(backend=backend, precision=Precision.F32).predict(
        prediction_request
    )
    image_error = abs(prediction.psfs - reference.psfs).sum(axis=(1, 2))
    assert prediction.full_flux == reference.full_flux
    assert np.all(image_error / reference.full_flux < 1e-4)


@pytest.mark.parametrize("correction", ["common-only", "science-dm", "zero-gain"])
def test_metal_residual_lags(
    corrected_config, mps_device, monkeypatch, record_property, correction
):
    config = replace(
        corrected_config,
        full_optical_grid_size=64,
        pupil=Pupil(amplitude=np.ones((32, 32)), pitch=0.125 * u.m),
        atmosphere=replace(
            corrected_config.atmosphere,
            layer_weights=[0.6, 0.4] * u.one,
            layer_heights=[4000, 9500] * u.m,
            wind_speeds=[8, 14] * u.m / u.s,
            wind_directions=[35, 75] * u.deg,
        ),
        high_order_sources=replace(
            corrected_config.high_order_sources, directions=[[-5, 4], [7, 9]] * u.arcsec
        ),
        high_order_lenslets=replace(
            corrected_config.high_order_lenslets,
            grid_offsets=[[0.01, -0.02], [0.03, 0.04]] * u.m,
        ),
    )
    mirrors = config.mirrors
    common_config = replace(config, mirrors=mirrors[:1], residual_high_order_loop=None)
    if correction == "common-only":
        config = common_config
    elif correction == "zero-gain":
        config = replace(config, residual_high_order_loop=LoopConfig(gain=0 * u.one))
        # Allow one layer on Metal to exercise eviction and reuse of host planes.
        monkeypatch.setattr(
            _metal_queries.MpsScienceCommandQueries,
            "kernel_cache_bytes",
            2 * 256**2 * 4,
        )
    else:
        # Exercise complex pupil weights and the original-map detector path.
        y, x = np.indices(config.pupil.amplitude.shape) - 15.5
        config = replace(
            config,
            pupil=replace(config.pupil, static_opd=x * y * 0.3 * u.nm),
            static_opd_sampling="original_map",
            detector_origin="geometric",
        )

    covariance_errors = []
    lag_errors = []
    lag_rms_errors = []
    cpu_cross = []
    mps_cross = []
    probe_samples = []
    kernel_preparations = []
    preflight = _model.phase_pairs_need_float64
    integrate = _metal.MpsPupilOptics.coherence_lags
    slope_kernels = _metal_queries.slope_kernels
    kernel_pair = _metal_queries.MpsScienceCommandQueries._kernel_pair
    upload = _metal_queries.MpsScienceCommandQueries._upload

    def track_cross_moments(
        pupil, pairs, source, basis, covariance, cross, *, cross_pairs=None
    ):
        if cross_pairs is None:
            cpu_cross.append(cross.copy())
        else:
            assert len(cross) < len(pupil.points)
            probe_samples.append((pairs, cross_pairs, cross))
        return preflight(
            pupil, pairs, source, basis, covariance, cross, cross_pairs=cross_pairs
        )

    def track_slope_kernels(*args):
        kernel_preparations.append(None)
        return slope_kernels(*args)

    def check_kernel_budget(queries, index):
        cache = queries._device_kernels
        if correction == "zero-gain" and cache and index not in cache:
            evicted = ref(next(iter(cache.values()))[0][0])

            def check_upload(values, dtype):
                assert evicted() is None
                return upload(queries, values, dtype)

            with monkeypatch.context() as scoped:
                scoped.setattr(queries, "_upload", check_upload)
                prepared = kernel_pair(queries, index)
        else:
            prepared = kernel_pair(queries, index)
        resident_bytes = sum(
            phase.numel() * phase.element_size()
            for layer in cache.values()
            for phase, _ in layer
        )
        assert resident_bytes <= queries.kernel_cache_bytes
        return prepared

    def compare_lags(optics, source, command_covariance, source_command):
        assert source_command.device.type == "mps"
        cross = source_command.cpu().numpy()
        pairs, cross_pairs, sampled = probe_samples[-1]
        np.testing.assert_array_equal(sampled[cross_pairs], cross[pairs])
        mps_cross.append(cross)
        residual = _optics.ResidualCovariance(
            optics.pupil,
            source,
            optics.basis.cpu().numpy(),
            command_covariance,
            cross,
            dtype=np.float32,
        )
        metal = _metal._MpsResidualCovariance(
            optics, source, command_covariance, source_command
        )
        scale = np.max(abs(residual.diagonal))
        for (_, block), (_, device_block) in zip(
            residual.blocks(), metal.blocks(), strict=True
        ):
            covariance_errors.append(
                np.max(abs(block - device_block.cpu().numpy())) / scale
            )
        cpu = _optics.coherence_lags(optics.pupil, residual, optics.field)
        mps = integrate(optics, source, command_covariance, source_command)
        center = tuple(size // 2 for size in cpu.shape)
        assert mps[center] == cpu[center]
        np.testing.assert_allclose(
            mps, mps[::-1, ::-1].conj(), rtol=0, atol=1e-14 * cpu[center].real
        )
        lag_errors.append(np.max(abs(mps - cpu)) / cpu[center].real)
        lag_rms_errors.append(np.linalg.norm(mps - cpu) / np.linalg.norm(cpu))
        return mps

    monkeypatch.setattr(_metal.MpsPupilOptics, "coherence_lags", compare_lags)
    monkeypatch.setattr(_model, "phase_pairs_need_float64", track_cross_moments)
    monkeypatch.setattr(_metal_queries, "slope_kernels", track_slope_kernels)
    monkeypatch.setattr(
        _metal_queries.MpsScienceCommandQueries, "_kernel_pair", check_kernel_budget
    )
    model = HoPsfModel(backend=Backend.MPS)
    assert model.precision == Precision.F32
    request = HoPsfRequest(config=config)
    cpu = HoPsfModel(precision=Precision.F32).predict(request)
    device = model.predict(request)
    assert device.full_flux == cpu.full_flux
    assert device.psfs.dtype == np.float64
    assert len(lag_errors) == len(cpu.positions)
    assert len(covariance_errors) > len(lag_errors)
    assert len(kernel_preparations) == (4 if correction == "science-dm" else 2)
    cpu_moments = np.stack(cpu_cross)
    mps_moments = np.stack(mps_cross)
    cross_error = np.max(
        np.linalg.norm(mps_moments - cpu_moments, axis=(1, 2))
        / np.linalg.norm(cpu_moments, axis=(1, 2))
    )
    image_error = np.max(abs(device.psfs - cpu.psfs).sum(axis=(1, 2)) / cpu.full_flux)
    record_property("relative_phase_command_cross_error", float(cross_error))
    record_property("relative_max_covariance_error", float(max(covariance_errors)))
    record_property("max_lag_error_over_zero_lag", float(max(lag_errors)))
    record_property("relative_rms_lag_error", float(max(lag_rms_errors)))
    record_property("image_error_over_full_flux", float(image_error))
    assert max(covariance_errors) < 1e-5
    assert max(lag_errors) < 1e-5
    assert max(lag_rms_errors) < 1e-5
    assert cross_error < 1e-5
    assert image_error < 1e-5
    if correction == "zero-gain":
        common = model.predict(HoPsfRequest(config=common_config))
        np.testing.assert_allclose(device.psfs, common.psfs, rtol=1e-5, atol=1e-5)


def test_metal_weak_coherence_and_invalid_variance(mps_device):
    pupil = _optics.OpticalPupil(np.ones((4, 4)), 4, 4, 4, "none")
    count = len(pupil.x)
    zero_lags = np.zeros((4, 4))
    stationary = (zero_lags.copy(), np.empty((0, count)), np.empty((0, 0)))
    stationary[0][0, 0] = 1e-9
    basis = np.zeros((count, 1))
    covariance = np.zeros((1, 1))
    optics = _metal.MpsPupilOptics(pupil, basis, None)
    cross = optics.to_device(basis)
    static = optics.coherence_lags((zero_lags, *stationary[1:]), covariance, cross)
    residual = _optics.ResidualCovariance(
        pupil, stationary, basis, covariance, basis, dtype=np.float32
    )
    cpu = _optics.coherence_lags(pupil, residual)
    mps = optics.coherence_lags(stationary, covariance, cross)
    assert np.max(abs(cpu - static)) > 1e-9
    np.testing.assert_allclose(mps, cpu, rtol=0, atol=1e-13)

    stationary[0][0, 0] = -1e-3
    with pytest.raises(_optics.InvalidCovarianceOptics, match="negative difference"):
        optics.coherence_lags(stationary, covariance, cross)
    stationary[0][0, 0] = np.nan
    with pytest.raises(_optics.InvalidCovarianceOptics, match="nonfinite difference"):
        optics.coherence_lags(stationary, covariance, cross)


@pytest.mark.parametrize("origin, zero", [("fft", 8), ("geometric", 7.5)])
def test_diffraction_matches_direct_fourier_sum(config, origin, zero):
    config = replace(config, detector_origin=origin)
    model = HoPsfModel()
    prediction = model.predict(HoPsfRequest(config=config))
    amplitude = config.pupil.amplitude
    coordinates = np.arange(len(amplitude)) - (len(amplitude) - 1) / 2
    frequencies = (np.arange(16) - zero) / 16
    transform = np.exp(-2j * np.pi * np.outer(frequencies, coordinates))
    expected = np.abs(transform @ amplitude @ transform.T) ** 2

    assert prediction.psfs.shape == (3, 16, 16)
    np.testing.assert_allclose(prediction.psfs, np.repeat(expected[None], 3, axis=0))
    assert prediction.psfs.dtype == np.float64
    assert not prediction.psfs.flags.writeable
    assert not prediction.positions.flags.writeable
    np.testing.assert_array_equal(
        prediction.positions, config.science_sources.directions
    )
    assert prediction.metadata.wavelength.to_value(u.um) == pytest.approx(1.6)
    assert prediction.metadata.pixel_scale.to_value(u.rad) == pytest.approx(1e-7)
    assert prediction.metadata.tel_diameter == 3 * u.m
    np.testing.assert_array_equal(prediction.metadata.tel_pupil.value, amplitude)
    assert prediction.full_flux == pytest.approx(16**2 * np.sum(amplitude**2))
    np.testing.assert_allclose(
        prediction.psfs.sum(axis=(1, 2)) / prediction.full_flux, 1
    )

    crop_config = replace(
        config,
        science_sources=replace(config.science_sources, directions=[[0, 0]] * u.arcsec),
        science_detector=replace(config.science_detector, field_of_view=8 * u.pix),
    )
    crop = model.predict(HoPsfRequest(config=crop_config))
    assert crop.psfs.shape == (1, 8, 8)
    assert crop.full_flux == prediction.full_flux
    np.testing.assert_array_equal(crop.psfs[0], prediction.psfs[1, 4:12, 4:12])
    fraction = crop.psfs.sum() / crop.full_flux
    assert 0 < fraction < 1
    assert fraction == pytest.approx(expected[4:12, 4:12].sum() / expected.sum())


def test_resampled_grid_preserves_full_flux_across_origins(config):
    config = replace(config, pupil=replace(config.pupil, pitch=1.05 * u.m))
    model = HoPsfModel()
    fft = model.predict(HoPsfRequest(config=config))
    geometric = model.predict(
        HoPsfRequest(config=replace(config, detector_origin="geometric"))
    )
    assert fft.full_flux == geometric.full_flux
    for prediction in (fft, geometric):
        assert prediction.psfs[0].sum() == pytest.approx(prediction.full_flux)


@pytest.mark.parametrize("origin", ["fft", "geometric"])
@pytest.mark.parametrize("sampling", ["resampled", "original_map"])
def test_static_opd_matches_direct_complex_pupil_sum(config, origin, sampling):
    y, x = np.indices((16, 16))
    radius = (x - 7.5) ** 2 + (y - 7.5) ** 2
    amplitude = ((radius < 49) & (radius > 4)) * (0.7 + x / 30)
    phase = 0.5 * np.sin(x / 2) + 0.4 * np.cos(y / 3) + 0.2 * (x - 7.5) / 8
    wavelength = config.science_sources.wavelengths[0]
    period = (1024 if sampling == "resampled" else 64) * u.m
    config = replace(
        config,
        pupil=Pupil(
            amplitude=amplitude,
            pitch=1 * u.m,
            static_opd=wavelength * phase / (2 * np.pi),
        ),
        science_detector=replace(
            config.science_detector,
            pixel_scale=(wavelength / period).to_value(u.one) * u.rad / u.pix,
        ),
        detector_origin=origin,
        static_opd_sampling=sampling,
    )
    ramps = np.stack((x - 7.5, y - 7.5), axis=-1) / 8
    piston_and_ramps = np.concatenate((np.ones((*phase.shape, 1)), ramps), axis=-1)
    tilt = np.linalg.lstsq(
        (piston_and_ramps * amplitude[..., None]).reshape(-1, 3),
        (phase * amplitude).ravel(),
        rcond=None,
    )[0][1:]
    fitted = phase - ramps @ tilt
    if sampling == "resampled":
        native = amplitude[::2, ::2]
        coarse_phase = phase[::2, ::2]
        original_variance = np.average(
            (phase - np.average(phase, weights=amplitude**2)) ** 2, weights=amplitude**2
        )
        coarse_variance = np.average(
            (coarse_phase - np.average(coarse_phase, weights=native**2)) ** 2,
            weights=native**2,
        )
        field = native * np.exp(
            1j * fitted[::2, ::2] * np.sqrt(original_variance / coarse_variance)
        )
        side = 512
    else:
        field = amplitude * np.exp(1j * fitted)
        side = 64

    model = HoPsfModel()
    crop = model.predict(HoPsfRequest(config=config))
    offset = 0.5 if origin == "geometric" else 0.0
    kernel = np.exp(
        -2j * np.pi * np.outer(np.arange(16) - 8 + offset, np.arange(len(field))) / side
    )
    expected = abs(kernel @ field @ kernel.T) ** 2
    np.testing.assert_allclose(crop.psfs[0], expected, rtol=2e-12, atol=2e-12)
    assert crop.full_flux == pytest.approx(side**2 * np.sum(abs(field) ** 2))
    shifted = replace(
        config,
        pupil=replace(config.pupil, static_opd=config.pupil.static_opd + 100 * u.nm),
    )
    shifted_prediction = model.predict(HoPsfRequest(config=shifted))
    assert shifted_prediction.full_flux == crop.full_flux
    np.testing.assert_allclose(
        shifted_prediction.psfs, crop.psfs, rtol=2e-12, atol=2e-12
    )
    if sampling == "original_map":
        full_detector = replace(config.science_detector, field_of_view=side * u.pix)
        full = model.predict(
            HoPsfRequest(config=replace(config, science_detector=full_detector))
        )
        window = slice(side // 2 - 8, side // 2 + 8)
        np.testing.assert_allclose(
            crop.psfs[0], full.psfs[0, window, window], rtol=2e-12, atol=2e-12
        )
        assert full.full_flux == crop.full_flux
        assert full.psfs[0].sum() / full.full_flux == pytest.approx(1)


@pytest.mark.parametrize(
    "regularization_key",
    ["ReconstructionRegularization", "ReconstructionNoiseFraction"],
)
def test_decode_ho_psf(tmp_path, regularization_key):
    ini = tmp_path / "system.ini"
    ini.write_text(
        "[telescope]\nTelescopeDiameter = 8.0\n"
        "[sensor_HO]\nTipTiltRemoval = 'pupil_fit'\n"
        "TomographicRegularizationFloor = 1e-6\n"
        f"{regularization_key} = 0.1\n"
    )
    config = load_ao_configuration(ini, decode=decode_ho_psf)
    assert config.telescope.diameter == 8 * u.m
    assert config.tilt_removal == "pupil_fit"
    assert config.inversion_floor == 1e-6
    assert config.estimator_regularization == 0.1
    assert config.detector_origin == "fft"


def test_prediction_reports_missing_or_unsupported_inputs(config):
    model = HoPsfModel()
    with pytest.raises(ValueError, match="detector_origin"):
        replace(config, detector_origin="invalid")
    with pytest.raises(ValueError, match="resolved pupil"):
        model.predict(HoPsfRequest(config=replace(config, pupil=None)))
    odd_detector = replace(config.science_detector, field_of_view=7 * u.pix)
    with pytest.raises(ValueError, match="even pixel count"):
        model.predict(
            HoPsfRequest(config=replace(config, science_detector=odd_detector))
        )
    with pytest.raises(NotImplementedError, match="one common DM"):
        model.predict(
            HoPsfRequest(config=replace(config, atmosphere=AtmosphereConfig()))
        )
    pupil_with_opd = replace(config.pupil, static_opd=np.arange(9).reshape(3, 3) * u.nm)
    with pytest.raises(ValueError, match="requires static_opd_sampling"):
        model.predict(HoPsfRequest(config=replace(config, pupil=pupil_with_opd)))


def test_decode_science_dm_and_residual_loop(tmp_path):
    ini = tmp_path / "system.ini"
    ini.write_text(
        "[DM]\nNumberActuators = [31]\nDmPitchs = [0.25]\n"
        "[DM_science]\nNumberActuators = [17]\nDmPitchs = [0.5]\n"
        "[RTC]\nSensorFrameRate_HO = 500\n"
        "[RTC_science]\nLoopGain_HO = 1.0\nLoopDelaySteps_HO = 1\n"
    )
    shared = load_ao_configuration(ini)
    configured = load_ao_configuration(ini, decode=decode_ho_psf)
    assert len(shared.mirrors) == 1
    assert [mirror.actuator_count for mirror in configured.mirrors] == [31, 17]
    assert configured.high_order_loop.frame_rate == 500 * u.Hz
    assert configured.residual_high_order_loop.frame_rate is None
    assert configured.residual_high_order_loop.gain == 1 * u.one
    assert configured.residual_high_order_loop.delay_frames == 1


def test_decode_calibrated_ho_optics(tmp_path):
    ini = tmp_path / "system.ini"
    ini.write_text(
        "[telescope]\nTelescopeDiameter = 4.0\nResolution = 4\n"
        "StaticOPDSampling = 'original_map'\n"
        "[sensor_science]\nDetectorOrigin = 'geometric'\n"
        "[atmosphere]\nAirTemperature = 288.15\nAirPressure = 101325\n"
        "RelativeHumidity = 20\nCiddorCompressibility = False\n"
        "[DM]\nNumberActuators = [2]\nSurfaceGeometry = 'common.npz'\n"
        "[DM_science]\nNumberActuators = [2]\nPathInfGeometry = 'science.fits'\n"
    )
    axis = np.array([-1.0, 1.0])
    coordinates = np.arange(6, dtype=float) - 2.5
    valid = np.array([[True, True], [False, True]])
    np.savez(
        tmp_path / "common.npz",
        axis_m=axis,
        valid_actuators=valid,
        pupil_x_m=coordinates,
        pupil_y_m=coordinates,
        pupil_mask=np.ones((6, 6)),
        fit_cutoff=1e-4,
    )
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(axis, name="ACTUATOR_AXIS"),
        fits.ImageHDU(valid.astype(np.uint8), name="VALID_ACTUATORS"),
        fits.ImageHDU(coordinates, name="PUPIL_X"),
        fits.ImageHDU(coordinates, name="PUPIL_Y"),
    ]).writeto(tmp_path / "science.fits")

    config = load_ao_configuration(ini, decode=decode_ho_psf)
    assert config.static_opd_sampling == "original_map"
    assert config.detector_origin == "geometric"
    assert config.air_temperature == 288.15 * u.K
    assert config.air_pressure == 101325 * u.Pa
    assert config.relative_humidity == 20 * u.percent
    assert not config.ciddor_compressibility
    common, science = config.mirror_geometries
    np.testing.assert_array_equal(common.valid_mask, valid)
    assert common.fit_cutoff == 1e-4
    np.testing.assert_array_equal(science.pupil_x.to_value(u.m), coordinates)
    np.testing.assert_array_equal(
        science._tilt_fit_weights(config.pupil), np.pad(config.pupil.amplitude, 1),
    )

    with fits.open(tmp_path / "science.fits", mode="update") as hdus:
        hdus[0].header["REVISION"] = 1
    revised = load_ao_configuration(ini, decode=decode_ho_psf)
    np.testing.assert_array_equal(
        revised.mirror_geometries[1]._tilt_fit_weights(config.pupil),
        science._tilt_fit_weights(config.pupil),
    )
    assert revised._cache_keys.science_control != config._cache_keys.science_control
    assert revised._cache_keys.science_imaging == config._cache_keys.science_imaging

    settings = ini.read_text()
    ini.write_text(settings.replace("Resolution = 4", "Resolution = 4\nObscurationRatio = 0.5"))
    changed_pupil = load_ao_configuration(ini, decode=decode_ho_psf)
    assert changed_pupil._cache_keys.science_control == revised._cache_keys.science_control
    assert changed_pupil._cache_keys.science_imaging == revised._cache_keys.science_imaging
    assert changed_pupil._cache_keys.ho_control != revised._cache_keys.ho_control
    assert not np.array_equal(
        revised.mirror_geometries[1]._tilt_fit_weights(changed_pupil.pupil),
        science._tilt_fit_weights(config.pupil),
    )


@pytest.mark.parametrize("sampling", ["resampled", "original_map"])
def test_uniform_static_opd_leaves_diffraction_unchanged(config, sampling):
    model = HoPsfModel()
    piston = replace(
        config,
        static_opd_sampling=sampling,
        pupil=replace(config.pupil, static_opd=np.full((3, 3), 100) * u.nm),
    )
    reference = model.predict(HoPsfRequest(config=config))
    prediction = model.predict(HoPsfRequest(config=piston))
    assert prediction.full_flux == reference.full_flux
    np.testing.assert_array_equal(prediction.psfs, reference.psfs)


@pytest.mark.parametrize("sampling", ["resampled", "original_map"])
def test_static_opd_ignores_dark_samples_and_illuminated_piston(config, sampling):
    # The resampled path interpolates this 3 × 3 pupil to 96 × 96 samples.
    opd = np.array([[0, 10, 0], [10, 20, -15], [5, 15, 0]]) * u.nm
    config = replace(
        config,
        static_opd_sampling=sampling,
        pupil=replace(config.pupil, static_opd=opd),
    )
    model = HoPsfModel()
    reference = model.predict(HoPsfRequest(config=config))
    lit = config.pupil.amplitude > 0
    for mask, offset in ((lit, 100), (~lit, 100), (~lit, 1e19)):
        pupil = replace(config.pupil, static_opd=opd + (mask * offset) * u.nm)
        changed = model.predict(HoPsfRequest(config=replace(config, pupil=pupil)))
        assert changed.full_flux == reference.full_flux
        np.testing.assert_allclose(changed.psfs, reference.psfs, rtol=2e-12, atol=2e-12)


def test_reject_negative_residual_gain_before_calculating_phase(config):
    config = replace(
        config,
        mirrors=(DeformableMirrorConfig(),),
        atmosphere=AtmosphereConfig(),
        high_order_sources=SourceConfig(
            directions=[[0, 0]] * u.arcsec,
            wavelengths=[589] * u.nm,
            height=0 * u.m,
        ),
        fitting=FittingConfig(directions=[[0, 0]] * u.arcsec, weights=[1] * u.one),
        high_order_loop=LoopConfig(
            gain=0.3 * u.one, frame_rate=500 * u.Hz, delay_frames=2
        ),
        residual_high_order_loop=LoopConfig(gain=-0.3 * u.one),
    )
    with pytest.raises(
        ValueError, match="residual high-order loop requires a nonnegative gain"
    ):
        HoPsfModel().predict(HoPsfRequest(config=config))


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("sensor_HO", "WfsType", "'Pyramid'"),
        ("sensor_HO", "RemoveMeanSlopes", "False"),
        ("sensor_HO", "NoiseVariance", "[0.1]"),
        ("telescope", "extraErrorNm", "100"),
    ],
)
def test_decode_rejects_explicit_unsupported_physics(tmp_path, section, key, value):
    ini = tmp_path / "system.ini"
    ini.write_text(f"[{section}]\n{key} = {value}\n")
    with pytest.raises(
        NotImplementedError,
        match=key if key != "NoiseVariance" else "injected HO noise",
    ):
        load_ao_configuration(ini, decode=decode_ho_psf)


def test_buffer_preflight_accepts_resampled_diffraction(config):
    from unittest.mock import Mock

    from ao_core.models import FullPsfCase, FullPsfInputs, FullPsfModel
    from ao_core.models._batch_memory import BatchBufferPlan
    from ao_core.models._full_psf_batch import _schedule_cases
    from ao_core.models.lo import LoInputProvider, LoSensingSettings

    config = replace(
        config,
        static_opd_sampling="original_map",
        science_detector=replace(config.science_detector, pixel_scale=1.013e-7 * u.rad / u.pix),
    )
    case = FullPsfCase(
        asterism=SourceConfig(directions=[[1, 2]] * u.arcsec, magnitudes=[12] * u.mag),
        science_positions=config.science_sources.directions,
        wavelengths=config.science_sources.wavelengths,
    )
    provider = Mock(spec=LoInputProvider, noise_model="gaussian")
    plan = BatchBufferPlan(
        FullPsfModel(), config, LoSensingSettings(), FullPsfInputs(lo=provider),
        (), {}, None, None,
    )
    batch = _schedule_cases((case,), fitted=True, preserve_science_rows=False)
    peak = plan.peak_bytes(batch)
    prediction = HoPsfModel().predict(HoPsfRequest(config=config))
    assert peak >= np.asarray(prediction.psfs).nbytes


@pytest.mark.parametrize("variant", ["reduced", "full"])
def test_buffer_plan_uses_the_sampled_pupil_mask(calculated_guide_config, variant):
    from ao_core.models import FullPsfInputs, FullPsfModel
    from ao_core.models._batch_memory import BatchBufferPlan
    from ao_core.models._pupil_sampling import PupilSampling
    from ao_core.models.ho._reduced import prepare_reduced
    from ao_core.models.lo import LoSensingSettings

    config = calculated_guide_config
    amplitude = config.pupil.amplitude.copy()
    amplitude[:5] = 0
    amplitude[12:20, 12:20] = 0
    config = replace(config, pupil=replace(config.pupil, amplitude=amplitude))
    wave = config.science_sources.wavelengths[0].to_value(u.m)
    full = variant == "full"
    grid = (0.002, 0.002, 1) if full else None
    plan = BatchBufferPlan(
        FullPsfModel(model=variant), config, LoSensingSettings(), FullPsfInputs(),
        (), {0.002: 1}, grid, 0.002,
    )
    if full:
        optics = PupilSampling(config, wave, *grid).optics
    else:
        optics = prepare_reduced(config, None, wave, None).optics
    _, point_count, _, _ = plan._modal_layout(full=full)
    assert point_count == len(optics.pupil.coordinates) < optics.science_side**2
