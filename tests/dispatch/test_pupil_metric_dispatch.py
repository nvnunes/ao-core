"""Verify backend selection and numerical agreement for pupil metric covariance."""

from types import SimpleNamespace

import numpy as np
import pytest

from ao_core.dispatch import Backend
from ao_core.models import _metric_covariance


@pytest.fixture
def pupil_metric_case(monkeypatch):
    rng = np.random.default_rng(13)
    modes = rng.normal(size=(6, 4)).astype(np.float32)
    covariance = np.float32(0.04) * (modes @ modes.T)
    diagonal = covariance.diagonal()
    coherence = np.exp(-0.5 * (diagonal[:, None] + diagonal - 2 * covariance))
    kernels = rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))
    kernels = (kernels + kernels.swapaxes(1, 2).conj()).astype(np.complex64)
    monkeypatch.setattr(_metric_covariance, "SOBOL_POWER", 10)

    def run(device):
        return _metric_covariance.pupil_metric_lags(
            [0, 1, 2],
            iter((covariance, np.float32(0.5) * covariance, np.float32(0.25) * covariance)),
            kernels,
            coherence,
            device=device,
        )

    return run


def test_pupil_metric_lags_falls_back_to_cpu_float32(pupil_metric_case, monkeypatch):
    expected = pupil_metric_case(Backend.CPU)

    monkeypatch.setattr("ao_core.dispatch._backend_available", lambda backend: backend != Backend.MPS)
    np.testing.assert_array_equal(pupil_metric_case(Backend.MPS), expected)


@pytest.mark.slow_dispatch
@pytest.mark.parametrize("bad_metal_remainder", [False, True])
def test_pupil_metric_lags_uses_mps(pupil_metric_case, monkeypatch, bad_metal_remainder):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shader execution is unavailable")

    from ao_core.models import _metal_covariance

    quadratic = _metal_covariance.MpsQuadraticCovariance.__call__
    quadratic_devices = []

    def mps_quadratic(self, covariance):
        quadratic_devices.append(self.first.device.type)
        return quadratic(self, covariance)

    remainders = []
    evaluate = _metal_covariance.MpsRemainderQuadrature.__call__

    def evaluate_remainder(self, covariances):
        remainders.append(self.weights.device.type)
        fine, coarse = evaluate(self, covariances)
        if bad_metal_remainder:
            fine = np.full_like(fine, np.nan)
        return fine, coarse

    monkeypatch.setattr(_metal_covariance.MpsQuadraticCovariance, "__call__", mps_quadratic)
    monkeypatch.setattr(_metal_covariance.MpsRemainderQuadrature, "__call__", evaluate_remainder)
    cpu = pupil_metric_case(Backend.CPU)
    mps = pupil_metric_case(Backend.MPS)
    assert quadratic_devices == [Backend.MPS] * 3
    assert remainders == [Backend.MPS] * (1 if bad_metal_remainder else 2)
    np.testing.assert_allclose(mps, cpu, rtol=1e-5, atol=0)


@pytest.mark.slow_dispatch
@pytest.mark.parametrize("layout", [
    SimpleNamespace(thread_execution_width=512, max_threads_per_threadgroup=1024),
    SimpleNamespace(thread_execution_width=32, max_threads_per_threadgroup=16),
    None,
], ids=["unaligned-coarse-net", "threadgroup-too-small", "shader-unavailable"])
def test_incompatible_sobol_layout_keeps_quadratic_on_mps(
    pupil_metric_case, monkeypatch, layout
):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("Metal is unavailable")
    from ao_core.models import _metal_covariance

    expected = pupil_metric_case(Backend.CPU)
    quadrature_lags = []
    quadratic_devices = []
    quadrature = _metric_covariance.RemainderQuadrature.evaluate
    quadratic = _metal_covariance.MpsQuadraticCovariance.__call__

    def cpu_remainder(self, covariances, *args, **kwargs):
        quadrature_lags.append(covariances)
        return quadrature(self, covariances, *args, **kwargs)

    def mps_quadratic(self, covariance):
        quadratic_devices.append(self.first.device.type)
        return quadratic(self, covariance)

    def reject_gpu_remainder(*args, **kwargs):
        pytest.fail("Allocated a Metal Sobol evaluator for an incompatible layout")

    monkeypatch.setattr(_metal_covariance, "_quartet_kernel", lambda: layout)
    monkeypatch.setattr(_metal_covariance.MpsRemainderQuadrature, "__init__", reject_gpu_remainder)
    monkeypatch.setattr(_metal_covariance.MpsQuadraticCovariance, "__call__", mps_quadratic)
    monkeypatch.setattr(_metric_covariance.RemainderQuadrature, "evaluate", cpu_remainder)

    np.testing.assert_allclose(pupil_metric_case(Backend.MPS), expected, rtol=1e-5, atol=0)
    assert quadratic_devices == [Backend.MPS] * 3
    assert len(quadrature_lags) == 3
