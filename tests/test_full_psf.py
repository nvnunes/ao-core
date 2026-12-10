"""Public Full PSF request and optional uncertainty contracts."""

import numpy as np
import pytest
from astropy import units as u

from ao_core.dispatch import Precision
from ao_core.models import FullPsfModel, FullPsfRequest
from ao_core.models.config import LoopConfig, NaturalGuideStar, SourceConfig
from ao_core.models.ho import HoPsfConfiguration, HoPsfModel


@pytest.mark.parametrize("variant", ["reduced", "full"])
@pytest.mark.parametrize("precision", [Precision.F32, Precision.F64])
def test_fractional_exposure_fails_before_preparation(variant, precision, monkeypatch):
    loop = LoopConfig(frame_rate=500 * u.Hz, gain=0.3 * u.one, delay_frames=2)
    config = HoPsfConfiguration(
        inversion_floor=0,
        estimator_regularization=0,
        tilt_removal="pupil_fit",
        detector_origin="geometric",
        high_order_loop=loop,
        low_order_loop=loop,
        science_sources=SourceConfig(directions=[[0, 0]] * u.arcsec, wavelengths=[2.2] * u.um),
        ngs=(NaturalGuideStar(position=[0, 0] * u.arcsec, flux=1e5 * u.photon / u.s),),
    )
    request = FullPsfRequest(config=config, exposures=[0.003] * u.s)
    model = FullPsfModel(model=variant, precision=precision)

    def fail(*args, **kwargs):
        pytest.fail("HO preparation ran for an invalid exposure")

    monkeypatch.setattr(HoPsfModel, "_predict", fail)
    with pytest.raises(ValueError, match="whole native frames"):
        model.predict(request, include_uncertainty=True)


def test_full_psf_request_owns_exposure_vector():
    config = HoPsfConfiguration(
        inversion_floor=0, estimator_regularization=0, tilt_removal="pupil_fit"
    )
    exposures = [3, 0.002] * u.s
    request = FullPsfRequest(config=config, exposures=exposures)
    exposures[0] = 1 * u.s
    np.testing.assert_array_equal(request.exposures.to_value(u.s), [3, 0.002])


@pytest.mark.parametrize(
    "duration, grid",
    [(0.002, (80, 96)), (0.004, (80, 144)), (3, (80, 144)),
     (10, (240, 384)), (20, (320, 384))],
)
def test_full_exposure_grids(duration, grid):
    from ao_core.models.uncertainty import SamplingSettings

    assert SamplingSettings()._science_nodes(duration) == grid


def test_half_plane_corrections_match_direct_lag_sum():
    from ao_core.models._temporal_pupil import half_plane_correction_lags

    rng = np.random.default_rng(7)
    bins = np.array([0, -2, 4, -1, 0, 2])
    indices = np.array([0, 1, 5])
    phase = np.exp(1j * rng.normal(size=len(bins)))
    correction = rng.normal(size=(3, len(bins))) + 1j * rng.normal(size=(3, len(bins)))
    weights = rng.uniform(0.25, 1, size=len(bins))
    waves = np.exp(1j * rng.normal(size=(5, 3)))
    covariance, forward, backward = half_plane_correction_lags(
        phase, correction, weights, bins, indices, 16, waves
    )

    science = waves[:, np.arange(len(bins)) % waves.shape[1]] * phase
    phasors = np.exp(2j * np.pi * indices[:, None] * bins / 16) * weights
    np.testing.assert_allclose(
        covariance,
        ((correction * phasors[:, None]) @ correction.conj().T).real,
        atol=1e-12,
        rtol=1e-12,
    )
    for actual, factor in ((forward, phasors), (backward, phasors.conj())):
        np.testing.assert_allclose(
            actual,
            ((science * factor[:, None]) @ correction.conj().T).real,
            atol=1e-12,
            rtol=1e-12,
        )


def test_reduced_accepts_highest_odd_frequency_bin():
    from ao_core.models._joint_sampling import _modal_lags

    actual = _modal_lags(
        np.ones((1, 1), dtype=complex),
        np.ones(1),
        np.ones(1),
        1 / 3,
        2,
        1,
    )
    np.testing.assert_allclose(actual[:, 0, 0], [1, -0.5], atol=1e-12)


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("uncertainty", [False, True])
def test_configured_observation_uses_batch_scheduler(monkeypatch, fitted, uncertainty):
    from unittest.mock import Mock

    from ao_core.models import FullPsfInputs, FullPsfOutput, _full_psf_batch
    from ao_core.models.lo import LoInputProvider

    positions = [[10, 0], [0, 0], [10, 0]] * u.arcsec
    guide = SourceConfig(directions=[[2, 0]] * u.arcsec, magnitudes=[12] * u.mag)
    wavelengths = [2.2] * u.um
    config = HoPsfConfiguration(
        tilt_removal="pupil_fit",
        inversion_floor=0,
        estimator_regularization=0,
        science_sources=SourceConfig(directions=positions, wavelengths=wavelengths),
        low_order_sources=guide,
        ngs=(NaturalGuideStar(position=[2, 0] * u.arcsec, flux=1e5 * u.photon / u.s),),
    )
    exposures = [3.0, 0.002, 3.0] * u.s
    request = FullPsfRequest(config=config, exposures=exposures)
    inputs = FullPsfInputs(lo=Mock(spec=LoInputProvider) if fitted else None)
    outputs = (FullPsfOutput.SCIENCE_HO,)
    expected = object()
    schedule = Mock(return_value=((expected,),))
    monkeypatch.setattr(_full_psf_batch, "predict_batch", schedule)

    model = FullPsfModel()
    assert model.predict(
        request, inputs=inputs, requested_outputs=outputs, include_uncertainty=uncertainty
    ) is expected
    (case,) = schedule.call_args.kwargs["cases"]
    assert case.asterism is (config.low_order_sources if fitted else config.ngs)
    np.testing.assert_array_equal(case.science_positions, positions)
    np.testing.assert_array_equal(case.wavelengths, wavelengths.to(u.m))
    np.testing.assert_array_equal(case.exposures, exposures)
    schedule.assert_called_once_with(
        model, config=config, lo_settings=request.lo_settings, cases=(case,),
        inputs=inputs, requested_outputs=outputs, include_uncertainty=uncertainty,
        preserve_science_rows=False, max_buffer_bytes=None,
    )

    batch = FullPsfRequest(config=config, cases=(case,))
    assert model.predict(
        batch, inputs=inputs, requested_outputs=outputs, include_uncertainty=uncertainty
    ) == ((expected,),)


@pytest.mark.parametrize("variant", ["full", "reduced"])
@pytest.mark.parametrize("science_supplied", [False, True])
@pytest.mark.parametrize(
    "guide_supplied, fitted_supplied",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_full_psf_selects_science_and_guide_sources_independently(
    monkeypatch,
    variant,
    science_supplied,
    guide_supplied,
    fitted_supplied,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ao_core.models import FullPsfInputs, FullPsfOutput, _batch_lo
    from ao_core.models.ho import HoPsfPrediction
    from ao_core.models.lo import GaussianBlurModel, LoInputProvider
    from ao_core.stats import PsfMetadata

    positions = [[0, 0], [10, 0]] * u.arcsec
    guide_positions = positions[:1]
    science_wave, guide_wave = 2.2 * u.um, 1.65 * u.um
    request = FullPsfRequest(
        config=HoPsfConfiguration(
            tilt_removal="pupil_fit",
            inversion_floor=0,
            estimator_regularization=0,
            science_sources=SourceConfig(
                directions=positions, wavelengths=[2.2] * u.um
            ),
            low_order_sources=SourceConfig(
                directions=guide_positions,
                magnitudes=[14] * u.mag,
                wavelengths=[1.65] * u.um,
            ),
            ngs=(NaturalGuideStar(position=positions[0], flux=1e5 * u.photon / u.s),),
        )
    )
    calls = []

    def image(wave, selected_positions):
        count = len(selected_positions)
        return HoPsfPrediction(
            positions=selected_positions,
            psfs=np.full((count, 8, 8), 1 / 128),
            metadata=PsfMetadata(
                wavelength=np.repeat(wave.value, count) * wave.unit,
                pixel_scale=10 * u.mas,
                tel_diameter=8 * u.m,
                tel_pupil=np.ones((8, 8)) * u.one,
            ),
            full_flux=1.0,
        )

    def science(*, wavelength, science_positions):
        calls.append("science lookup")
        return image(wavelength, science_positions)

    def guide(*, wavelength, ngs_positions):
        calls.append("guide lookup")
        assert u.isclose(wavelength, guide_wave)
        return image(wavelength, ngs_positions)

    def computed_ho(self, request, cache_keys):
        calls.append("computed science")
        return image(science_wave, request.config.science_sources.directions)

    prepared = _batch_lo.PreparedLo(
        blur=GaussianBlurModel(dtype=np.float64),
        control=None,
        terms=None,
        residual=SimpleNamespace(
            noiseless=np.broadcast_to(np.eye(2), (2, 2, 2)) * u.mas**2,
            command_noise=np.zeros((2, 2)) * u.mas**2,
        ),
        breakdown=None,
        sensing=None,
        sampling=None,
    )

    def calculated(lo, settings, ngs_ho, configs, groups, **kwargs):
        if ngs_ho is None:
            calls.append("computed guide")
        else:
            ngs_ho(wavelength=guide_wave, ngs_positions=guide_positions)
        return [prepared]

    def fitted(*args, **kwargs):
        calls.append("precomputed LO")
        return [prepared]

    monkeypatch.setattr(HoPsfModel, "_predict_analytical", computed_ho)
    monkeypatch.setattr(_batch_lo, "_prepare_analytical_lo", calculated)
    monkeypatch.setattr(_batch_lo, "_prepare_fitted_lo", fitted)
    model = FullPsfModel(model=variant)
    result = model.predict(
        request,
        inputs=FullPsfInputs(
            science_ho=science if science_supplied else None,
            ngs_ho=guide if guide_supplied else None,
            lo=Mock(spec=LoInputProvider) if fitted_supplied else None,
        ),
        requested_outputs=(FullPsfOutput.SCIENCE_HO,),
    )
    assert calls == [
        "precomputed LO"
        if fitted_supplied
        else ("guide lookup" if guide_supplied else "computed guide"),
        "science lookup" if science_supplied else "computed science",
    ]
    assert result.science_ho is not None
    np.testing.assert_array_equal(result.metadata.wavelength.to_value(u.um), [2.2, 2.2])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_centroid_otf_matches_stacked_reference_one_image_at_a_time(dtype, monkeypatch):
    from ao_core.models import _full_psf
    from ao_core.models.optics import apply_finite_fov_otfs, image_plane_gaussian_otf

    images = np.zeros((3, 16, 16), dtype=dtype)
    images[np.arange(3), [8, 7, 9], [8, 9, 7]] = 1
    expected = images.copy()
    covariance = u.Quantity(
        [
            [[7.23, 0.13], [0.13, 3.01]],
            [[3.12, -0.34], [-0.34, 7.04]],
            [[0.22, 0], [0, 1.41]],
        ],
        u.mas**2,
        dtype=dtype,
    )
    noise = image_plane_gaussian_otf(
        np.eye(2), (32, 32), dtype=np.float64, mean_shift_pix=[0.2, 0.1]
    )
    pixel = 1.337 * u.mas
    stacked = np.stack([
        image_plane_gaussian_otf(matrix / pixel.value**2, noise.shape, dtype=dtype) * noise
        for matrix in covariance.value.astype(np.float64)
    ])
    apply_finite_fov_otfs(expected, stacked)

    group_sizes = []

    def record_blur(psfs, kernels):
        group_sizes.append((len(psfs), len(kernels)))
        apply_finite_fov_otfs(psfs, kernels)

    monkeypatch.setattr(_full_psf, "apply_finite_fov_otfs", record_blur)
    _full_psf._apply_centroid_error_otf(images, covariance, pixel, noise)

    assert group_sizes == [(1, 1)] * len(images)
    np.testing.assert_array_equal(images, expected)


def test_supplied_lo_rejects_fitted_inputs_missing_a_guide_star():
    from unittest.mock import Mock

    from ao_core.models.control import FixedGainIntegrator
    from ao_core.models.lo import LoInputProvider, LoInputs
    from ao_core.models.lo._supplied import solve_supplied_lo

    provider = Mock(spec=LoInputProvider)
    provider.lookup_lo_inputs.return_value = LoInputs(
        controller=FixedGainIntegrator(gain=0.3, delay=2, frame_rate=500 * u.Hz),
        sensing_gains=[1.0] * u.one,
        sensing_variances=[1.0] * u.mas**2,
        coma_responses=np.ones((1, 3)),
        photons_per_frame=[100.0] * u.photon,
    )
    with pytest.raises(ValueError, match="one entry per requested guide star"):
        solve_supplied_lo(
            provider,
            ngs_positions=[[0, 0], [10, 0]] * u.arcsec,
            ngs_magnitudes=[12, 13] * u.mag,
            science_positions=[[0, 0]] * u.arcsec,
            dtype=np.float64,
        )
    provider.lookup_reconstructor_noise.assert_not_called()


@pytest.mark.parametrize("limit", [200, None])
def test_buffer_preflight_rejects_the_whole_batch(monkeypatch, limit):
    from unittest.mock import Mock

    from ao_core.models import FullPsfCase, FullPsfInputs, _full_psf_batch
    from ao_core.models._batch_memory import BatchBufferPlan
    from ao_core.models.lo import LoInputProvider

    loop = LoopConfig(frame_rate=500 * u.Hz, gain=0.3 * u.one, delay_frames=2)
    config = HoPsfConfiguration(
        tilt_removal="pupil_fit",
        detector_origin="geometric",
        inversion_floor=0,
        estimator_regularization=0,
        high_order_loop=loop,
        low_order_loop=loop,
    )
    guide = SourceConfig(directions=[[2, 0]] * u.arcsec, magnitudes=[12] * u.mag)
    cases = tuple(
        FullPsfCase(
            asterism=guide,
            science_positions=[[position, 0]] * u.arcsec,
            wavelengths=[2.2] * u.um,
            exposures=[time] * u.s,
        )
        for position, time in [(3, 0.002), (0, 0.002), (2, 3.0), (1, 0.004)]
    )
    request = FullPsfRequest(config=config, cases=cases)
    inputs = FullPsfInputs(
        science_ho=Mock(), science_ho_shape=(8, 8), lo=Mock(spec=LoInputProvider)
    )
    schedule = Mock(wraps=_full_psf_batch._schedule_cases)
    execute = Mock(side_effect=lambda model, config, settings, batch, *args: batch.cases)
    monkeypatch.setattr(_full_psf_batch, "_schedule_cases", schedule)
    monkeypatch.setattr(_full_psf_batch, "_execute_batch", execute)
    expected_limit = 4_000_000_000 if limit is None else limit
    peak_bytes = Mock(return_value=expected_limit)
    monkeypatch.setattr(BatchBufferPlan, "peak_bytes", peak_bytes)
    model = FullPsfModel()

    result = model.predict(request, inputs=inputs, include_uncertainty=True, max_buffer_bytes=limit)
    assert result == cases
    assert schedule.call_count == 1
    assert peak_bytes.call_count == 1
    assert execute.call_count == 1
    assert execute.call_args.args[-2] == (3.0, 0.002, 1500)

    schedule.reset_mock()
    peak_bytes.reset_mock()
    execute.reset_mock()
    peak_bytes.return_value = expected_limit + 1
    with pytest.raises(MemoryError, match=rf"{expected_limit + 1} buffer bytes.*{expected_limit}"):
        model.predict(request, inputs=inputs, include_uncertainty=True, max_buffer_bytes=limit)
    assert schedule.call_count == 1
    assert peak_bytes.call_count == 1
    execute.assert_not_called()
    inputs.science_ho.assert_not_called()


def test_budget_counts_one_sampled_history_per_case_and_distinct_wavelength():
    from ao_core.models import FullPsfCase, FullPsfInputs, FullPsfOutput
    from ao_core.models._batch_memory import BatchBufferPlan
    from ao_core.models._full_psf_batch import _schedule_cases
    from ao_core.models.lo import LoSensingSettings, centroid_noise_frames

    config = HoPsfConfiguration(
        tilt_removal="pupil_fit", inversion_floor=0, estimator_regularization=0,
    )
    star = NaturalGuideStar(position=[0, 0] * u.arcsec, flux=1e5 * u.photon / u.s)
    case = FullPsfCase(
        asterism=(star,),
        science_positions=[[0, 0]] * u.arcsec,
        wavelengths=[2.2, 1.6, 2.2] * u.um,
    )
    batch = _schedule_cases((case, case), fitted=False, preserve_science_rows=False)
    budget = BatchBufferPlan(
        FullPsfModel(), config, LoSensingSettings(),
        FullPsfInputs(science_ho=lambda **kwargs: None, science_ho_shape=(8, 8)),
        (FullPsfOutput.DISPLACEMENT,), {}, None, None,
    )
    assert len(batch.groups) == 1
    expected_history = 4 * 2 * centroid_noise_frames(1) * np.dtype(np.float64).itemsize
    assert budget._outputs(batch) >= expected_history
