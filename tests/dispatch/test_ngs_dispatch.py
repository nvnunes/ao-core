"""Verify retained explicit-grid sensing through its normal preparation path."""

import sys

import numpy as np
import pytest
from astropy import units as u

from ao_core.dispatch import Backend, Precision
from ao_core.models import uncertainty
from ao_core.models._explicit_optics import (
    ExplicitGridSettings,
    LimitedOrderSettings,
    prepare_explicit_optics,
)
from ao_core.models.config import (
    AtmosphereConfig,
    DeformableMirrorConfig,
    DetectorConfig,
    FittingConfig,
    LensletConfig,
    LoopConfig,
    NaturalGuideStar,
    Pupil,
    SourceConfig,
    TelescopeConfig,
)
from ao_core.models.ho import HoPsfConfiguration


@pytest.fixture
def sensing_case():
    loop = LoopConfig(gain=0.3 * u.one, frame_rate=500 * u.Hz, delay_frames=2)
    config = HoPsfConfiguration(
        telescope=TelescopeConfig(diameter=4 * u.m, zenith_angle=20 * u.deg),
        pupil=Pupil(amplitude=np.ones((16, 16)), pitch=0.25 * u.m),
        atmosphere=AtmosphereConfig(
            reference_wavelength=500 * u.nm,
            fried_parameter=0.15 * u.m,
            outer_scale=25 * u.m,
            layer_weights=[1] * u.one,
            layer_heights=[4000] * u.m,
            wind_speeds=[35] * u.m / u.s,
            wind_directions=[40] * u.deg,
        ),
        high_order_sources=SourceConfig(
            directions=[[0, 0]] * u.arcsec, height=90 * u.km, wavelengths=[589] * u.nm,
        ),
        low_order_sources=SourceConfig(wavelengths=[710] * u.nm),
        high_order_lenslets=LensletConfig(pitches=[1] * u.m, counts=(4,)),
        low_order_detector=DetectorConfig(
            pixel_scale=18 * u.mas / u.pix, field_of_view=5 * u.pix,
            read_noise=0.5 * u.electron, threshold=0 * u.electron,
        ),
        fitting=FittingConfig(directions=[[0, 0]] * u.arcsec, weights=[1] * u.one),
        mirrors=(DeformableMirrorConfig(
            actuator_count=5, pitch=1 * u.m, influence_model="gaussian",
            influence_coupling=0.25 * u.one,
        ),),
        high_order_loop=loop,
        low_order_loop=loop,
        ngs=(NaturalGuideStar(position=[6, -8] * u.arcsec, flux=10000 * u.photon / u.s),),
        inversion_floor=1e-6,
        estimator_regularization=0.1,
        tilt_removal="pupil_fit",
    )
    settings = LimitedOrderSettings(grid_settings=ExplicitGridSettings(
        physical_side=16, optical_side=24, sensor_side=24, modal_order=5,
        radial_order=24, angular_order=32, spectral_period_s=2,
        spectral_interval_s=0.002,
    ))

    def run(device):
        optics = prepare_explicit_optics(
            config, 1.6e-6, (0.002,), settings, "limited-order",
            ngs_noise_covariance=None, device=device,
        )
        return optics.prepared.sensing[1:]

    return run


def _assert_sensing_parity(actual, expected):
    for values, reference in zip(actual, expected, strict=True):
        scale = np.max(np.abs(reference))
        np.testing.assert_allclose(values, reference, rtol=0, atol=1e-5 * scale)


def test_ngs_propagation_falls_back_to_cpu_float32(sensing_case, monkeypatch):
    expected = sensing_case(Backend.CPU)
    monkeypatch.setitem(sys.modules, "torch", None)
    calls = []
    prepare = uncertainty._CpuSensorPropagation

    class RecordedPropagation(prepare):
        def __init__(self, pupil, *, precision, derivative_workers):
            assert precision == Precision.F32
            super().__init__(pupil, precision=precision, derivative_workers=derivative_workers)

        def calculate(self, covariance, derivative_modes=()):
            image, derivatives = super().calculate(covariance, derivative_modes)
            assert image.dtype == np.float32
            assert all(derivative.dtype == np.float32 for derivative in derivatives)
            calls.append(len(derivatives))
            return image, derivatives

    monkeypatch.setattr(uncertainty, "_CpuSensorPropagation", RecordedPropagation)
    _assert_sensing_parity(sensing_case(Backend.MPS), expected)
    assert len(calls) == 2 and calls[0] == 0 < calls[1]


@pytest.mark.slow_dispatch
def test_ngs_propagation_uses_mps(sensing_case, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")

    calls = []
    prepare = uncertainty.MpsSensorPropagation

    class RecordedPropagation(prepare):
        def calculate(self, covariance, derivative_modes=()):
            calls.append(self.basis.device.type)
            return super().calculate(covariance, derivative_modes)

    monkeypatch.setattr(uncertainty, "MpsSensorPropagation", RecordedPropagation)
    mps = sensing_case(Backend.MPS)
    assert calls == [Backend.MPS, Backend.MPS]
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    _assert_sensing_parity(mps, sensing_case(Backend.MPS))
