"""Exercise Full HO field selection through the public prediction call."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import test_ho_psf as ho_cases
from astropy import units as u

from ao_core.models import _dispatch
from ao_core.models.ho import HoPsfModel, HoPsfRequest, _model
from ao_core.models.ho._components import _PreparedPhaseFit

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
@pytest.mark.parametrize("lgs_count", [1, 4, 6])
def test_mps_field_dispatch_runs_queries_contraction_and_coherence(
    corrected_config, monkeypatch, record_property, lgs_count
):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shaders are unavailable")
    if lgs_count > 1:
        angle = np.arange(lgs_count) * (2 * np.pi / lgs_count)
        ring = 30 * np.column_stack((np.cos(angle), np.sin(angle))) * u.arcsec
        guides = replace(corrected_config.high_order_sources, directions=ring)
        corrected_config = replace(corrected_config, high_order_sources=guides)
    request = HoPsfRequest(config=corrected_config)
    reference = HoPsfModel(precision="float32").predict(request)
    calls = []
    errors = []
    bind = _PreparedPhaseFit._bind_directional_fit

    def bind_fit(reconstructor, shape):
        cropped = bind(reconstructor, shape)

        def compare(directions):
            actual = cropped(directions)
            expected = reconstructor._directional_matrices(directions, shape)
            for new, old in zip(actual, expected, strict=True):
                errors.append(np.linalg.norm(new - old) / np.linalg.norm(old))
            return actual

        return compare

    monkeypatch.setattr(_PreparedPhaseFit, "_bind_directional_fit", bind_fit)

    def track(backend, precision, methods, /, *args):
        method = methods[(backend, precision)]
        calls.append(getattr(method, "func", method).__name__)
        return _dispatch.dispatch(backend, precision, methods, *args)

    monkeypatch.setattr(_model, "dispatch", track)
    prediction = HoPsfModel(backend="mps", precision="float32").predict(request)
    assert calls == ["_mps_field_covariances"] + ["_mps_coherence_lags"] * len(prediction.positions)
    assert prediction.full_flux == reference.full_flux
    error = abs(reference.psfs - prediction.psfs).sum(axis=(1, 2)) / reference.full_flux
    assert len(errors) == len(prediction.positions)
    assert max(errors) < 1e-6
    record_property("relative_command_matrix_error", float(max(errors)))
    record_property("image_error_over_full_flux", float(max(error)))
    assert max(error) < 1e-5
