"""Verify backend selection and numerical agreement for pupil metric covariance."""

import numpy as np
import pytest

from ao_core.models import _dispatch, _metric_covariance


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
    expected = pupil_metric_case("cpu")

    def unavailable(backend):
        return backend == "cpu"

    monkeypatch.setattr(_dispatch, "_backend_available", unavailable)
    np.testing.assert_array_equal(pupil_metric_case("mps"), expected)


@pytest.mark.slow_dispatch
@pytest.mark.parametrize("bad_metal_remainder", [False, True])
def test_pupil_metric_lags_uses_mps(pupil_metric_case, monkeypatch, bad_metal_remainder):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shader execution is unavailable")

    from ao_core.models import _metal_covariance

    prepare = _metal_covariance.MpsQuadraticCovariance
    devices = []

    def prepare_mps(first, second):
        result = prepare(first, second)
        devices.append(result.first.device.type)
        return result

    remainders = []
    evaluate = _metal_covariance.MpsRemainderQuadrature.__call__

    def evaluate_remainder(self, covariances):
        remainders.append(self.weights.device.type)
        fine, coarse = evaluate(self, covariances)
        if bad_metal_remainder:
            fine = np.full_like(fine, np.nan)
        return fine, coarse

    monkeypatch.setattr(_metal_covariance, "MpsQuadraticCovariance", prepare_mps)
    monkeypatch.setattr(_metal_covariance.MpsRemainderQuadrature, "__call__", evaluate_remainder)
    cpu = pupil_metric_case("cpu")
    mps = pupil_metric_case("mps")
    assert devices == ["mps"]
    assert remainders == ["mps"] * (1 if bad_metal_remainder else 2)
    np.testing.assert_allclose(mps, cpu, rtol=1e-5, atol=0)
