"""Exercise Full HO field selection through the public prediction call."""

from unittest.mock import patch

import numpy as np
import pytest
import test_ho_psf as ho_cases

from ao_core.models import _dispatch
from ao_core.models.ho import HoPsfModel, HoPsfRequest, _model

config = ho_cases.config
corrected_config = ho_cases.corrected_config


def test_requested_mps_field_falls_back_before_device_allocation(corrected_config, monkeypatch):
    request = HoPsfRequest(config=corrected_config)
    expected = HoPsfModel(precision="float32").predict(request)
    # Keep constructor validation separate from operation dispatch.
    monkeypatch.setattr(_model, "require_mps", lambda: None)
    model = HoPsfModel(backend="mps", precision="float32")
    monkeypatch.setattr(_dispatch, "_backend_available", lambda backend: backend == "cpu")
    with patch.object(model, "_mps_workspace", side_effect=AssertionError("allocated on fallback")):
        actual = model.predict(request)
    np.testing.assert_array_equal(actual.psfs, expected.psfs)
    assert actual.full_flux == expected.full_flux


@pytest.mark.slow_dispatch
def test_mps_field_dispatch_runs_queries_contraction_and_coherence(corrected_config, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shaders are unavailable")
    request = HoPsfRequest(config=corrected_config)
    reference = HoPsfModel(precision="float32").predict(request)
    calls = []

    def track(backend, precision, methods, /, *args):
        method = methods[(backend, precision)]
        calls.append(getattr(method, "func", method).__name__)
        return _dispatch.dispatch(backend, precision, methods, *args)

    monkeypatch.setattr(_model, "dispatch", track)
    prediction = HoPsfModel(backend="mps", precision="float32").predict(request)
    assert calls == ["_mps_field_covariances"] + ["_mps_coherence_lags"] * len(prediction.positions)
    assert prediction.full_flux == reference.full_flux
    error = abs(reference.psfs - prediction.psfs).sum(axis=(1, 2)) / reference.full_flux
    assert max(error) < 1e-5
