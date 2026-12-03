"""Public Full PSF request and optional uncertainty contracts."""

import numpy as np
import pytest
from astropy import units as u

from ao_core.models import FullPsfModel, FullPsfRequest
from ao_core.models.config import LoopConfig, TelescopeConfig
from ao_core.models.ho import HoPsfConfiguration, HoPsfModel


@pytest.mark.parametrize("variant", ["reduced", "full"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_fractional_exposure_fails_before_preparation(variant, precision, monkeypatch):
    loop = LoopConfig(frame_rate=500 * u.Hz, gain=0.3 * u.one, delay_frames=2)
    config = HoPsfConfiguration(
        inversion_floor=0,
        estimator_regularization=0,
        tilt_removal="pupil_fit",
        high_order_loop=loop,
        low_order_loop=loop,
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


@pytest.mark.parametrize("variant", ["reduced", "full"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_full_psf_routes_optional_uncertainty(variant, precision, monkeypatch):
    from types import SimpleNamespace
    from weakref import ref

    from ao_core.models import FullPsfPrediction, _full_psf, _joint_sampling
    from ao_core.models.ho import HoPsfModel, HoPsfPrediction
    from ao_core.models.ho._model import _HoOutput
    from ao_core.models.lo import LoBlurModel, LowOrderDistribution
    from ao_core.models.lo._blur import _LoOutput
    from ao_core.stats import PsfMetadata

    loop = LoopConfig(frame_rate=500 * u.Hz, gain=0.3 * u.one, delay_frames=2)
    config = HoPsfConfiguration(
        telescope=TelescopeConfig(diameter=8 * u.m),
        inversion_floor=0,
        estimator_regularization=0,
        tilt_removal="pupil_fit",
        detector_origin="geometric",
        high_order_loop=loop,
        low_order_loop=loop,
    )
    positions = [[10, 0], [0, 0]] * u.arcsec
    metadata = PsfMetadata(
        wavelength=2.2 * u.um,
        pixel_scale=10 * u.mas,
        tel_diameter=8 * u.m,
        tel_pupil=np.ones((8, 8)) * u.one,
    )
    calls = []
    intermediates = []

    def synthesize(self, request, *, requested_outputs=()):
        calls.append(("ho", _HoOutput.REDUCED_FIELDS in requested_outputs))
        images = np.zeros((2, 16, 16))
        images[0, 7, 7] = images[1, 8, 8] = 3.2
        ho = HoPsfPrediction(
            positions=positions, psfs=images, metadata=metadata, full_flux=4.0
        )
        intermediates.extend((ref(self), ref(ho), ref(ho.psfs)))
        return ho, None, ()

    def solve(self, request, *, requested_outputs=()):
        calls.append(("lo", _LoOutput.SAMPLING_INPUTS in requested_outputs))
        distribution = LowOrderDistribution(
            weights=np.ones(1),
            covariances=np.broadcast_to(np.eye(2), (2, 1, 2, 2)) * u.mas**2,
            dtype=precision,
        )
        intermediates.extend((ref(self), ref(distribution)))
        blur = SimpleNamespace(
            displacement_distribution=distribution,
            residual_covariance=SimpleNamespace(noiseless=None),
        )
        return blur, None

    class ObservedPrediction(FullPsfPrediction):
        def __init__(self, **fields):
            calls.append(("result", fields["uncertainty"] is not None))
            super().__init__(**fields)

    def measure(request, psfs, *, full_flux, **kwargs):
        assert full_flux == 4.0
        np.testing.assert_array_equal(psfs, mean.psfs)
        assert all(reference() is None for reference in intermediates)
        calls.append(("uncertainty", variant))
        return _joint_sampling._result(
            request,
            [[0.2, 0.3, 71], [0.3, 0.5, 56]],
            [[[0.01, 0.02, 1], [0.02, 0.04, 9]], [[0.01, 0.02, 4], [0.02, 0.04, 16]]],
        )

    monkeypatch.setattr(HoPsfModel, "_predict_analytical", synthesize)
    monkeypatch.setattr(LoBlurModel, "_predict_analytical", solve)
    monkeypatch.setattr(_joint_sampling, variant + "_uncertainty", measure)
    monkeypatch.setattr(_full_psf, "FullPsfPrediction", ObservedPrediction)
    model = FullPsfModel(model=variant, precision=precision)
    request = FullPsfRequest(config=config, exposures=[3.0, 0.002] * u.s)
    mean = model.predict(request)
    assert mean.uncertainty is None
    assert mean.full_flux == 4.0
    assert np.all(mean.psfs.sum(axis=(-2, -1)) > 1.0)
    assert calls == [("ho", False), ("lo", False), ("result", False)]
    assert all(reference() is None for reference in intermediates)

    calls.clear()
    intermediates.clear()
    result = model.predict(request, include_uncertainty=True)
    assert calls == [
        ("ho", variant == "reduced"),
        ("lo", True),
        ("uncertainty", variant),
        ("result", True),
    ]
    np.testing.assert_array_equal(mean.psfs, result.psfs)
    assert result.full_flux == mean.full_flux
    np.testing.assert_array_equal(result.positions, positions)
    assert result.psfs.dtype == np.dtype(precision)
    assert tuple(result.uncertainty.metrics) == ("sr", "ee100", "fwhm_mas")
    fwhm = result.uncertainty.metrics["fwhm_mas"]
    np.testing.assert_array_equal(fwhm.mean.to_value(u.mas), [71, 56])
    np.testing.assert_array_equal(fwhm.variance.to_value(u.mas**2), [[1, 4], [9, 16]])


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

    from ao_core.models import FullPsfInputs, FullPsfOutput
    from ao_core.models.config import NaturalGuideStar, SourceConfig
    from ao_core.models.ho import HoPsfPrediction
    from ao_core.models.lo import (
        LoBlurModel,
        LoInputProvider,
        LowOrderDistribution,
        _supplied,
    )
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

    def computed_ho(self, request, *, requested_outputs):
        calls.append("computed science")
        prediction = image(science_wave, request.config.science_sources.directions)
        return prediction, None, ()

    blur = SimpleNamespace(
        displacement_distribution=LowOrderDistribution(
            weights=np.ones(1),
            covariances=np.broadcast_to(np.eye(2), (2, 1, 2, 2)) * u.mas**2,
        )
    )

    def calculated(self, request, *, requested_outputs):
        if request.ngs_ho is None:
            calls.append("computed guide")
        else:
            request.ngs_ho(wavelength=guide_wave, ngs_positions=guide_positions)
        return blur, None

    def fitted(*args, **kwargs):
        calls.append("precomputed LO")
        return blur, None

    monkeypatch.setattr(HoPsfModel, "_predict_analytical", computed_ho)
    monkeypatch.setattr(LoBlurModel, "_predict_analytical", calculated)
    monkeypatch.setattr(_supplied, "_solve_supplied_lo", fitted)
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
        "science lookup" if science_supplied else "computed science",
        "precomputed LO"
        if fitted_supplied
        else ("guide lookup" if guide_supplied else "computed guide"),
    ]
    assert result.science_ho is not None
    np.testing.assert_array_equal(result.metadata.wavelength.to_value(u.um), [2.2, 2.2])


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
