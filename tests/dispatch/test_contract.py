"""Verify method selection, availability, and explicit fallback rules."""

import sys
from types import SimpleNamespace

import pytest

from ao_core.dispatch import Backend, Precision, dispatch, fastest_backend


@pytest.mark.parametrize(
    ("cuda", "mps", "supported", "expected"),
    [
        (True, True, (Backend.CUDA, Backend.MPS, Backend.CPU), Backend.CUDA),
        (False, True, (Backend.CUDA, Backend.MPS, Backend.CPU), Backend.MPS),
        (False, False, (Backend.CUDA, Backend.MPS, Backend.CPU), Backend.CPU),
        (True, True, (Backend.CPU, Backend.MPS), Backend.MPS),
        (True, True, (Backend.CPU, Backend.SIMPLE), Backend.CPU),
        (False, False, (Backend.SIMPLE,), Backend.SIMPLE),
    ],
)
def test_fastest_backend_prefers_available_supported_backends(
    monkeypatch, cuda, mps, supported, expected,
):
    torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        cuda=SimpleNamespace(is_available=lambda: cuda),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert fastest_backend(supported) is expected


def test_fastest_backend_handles_missing_accelerators(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert fastest_backend() == Backend.CPU
    with pytest.raises(ValueError, match="None of the supported backends"):
        fastest_backend((Backend.CUDA, Backend.MPS))


def test_backend_members_keep_string_inputs_compatible(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert fastest_backend(("mps", "cpu")) is Backend.CPU

    assert dispatch(
        "legacy", "mps", "float32",
        {("cpu", "float32"): lambda: 1},
        fallbacks={"mps": "cpu"},
    ) == 1
    assert dispatch(
        "legacy", "simple", "float64",
        {(Backend.CPU, Precision.F64): lambda *, precision: precision},
        fallbacks={("simple", "float64"): (Backend.CPU, Precision.F64)},
    ) is Precision.F64


def test_dispatch_calls_only_the_selected_pair_and_forwards_arguments():
    value, expected_state, result = object(), object(), object()

    def run(argument, *, state, precision):
        assert argument is value
        assert state is expected_state
        assert precision == Precision.F32
        return result

    def fail(*args, **kwargs):
        pytest.fail("Dispatch invoked an unselected method")

    assert dispatch(
        "example", Backend.CPU, Precision.F32,
        {(Backend.CPU, Precision.F64): fail, (Backend.CPU, Precision.F32): run},
        value, state=expected_state,
    ) is result


def test_dispatch_rejects_unknown_backends():
    with pytest.raises(ValueError, match="Unknown dispatch backend 'other'"):
        dispatch("example", "other", Precision.F32, {("other", Precision.F32): dict})


def test_simple_requires_an_explicit_fallback():
    methods = {(Backend.CPU, Precision.F64): lambda: Backend.CPU}
    with pytest.raises(KeyError, match="no available method for simple/float64"):
        dispatch("example", Backend.SIMPLE, Precision.F64, methods)
    assert dispatch("example", Backend.SIMPLE, Precision.F64, methods, fallbacks={Backend.SIMPLE: Backend.CPU}) == Backend.CPU


@pytest.mark.parametrize("accelerator", [Backend.MPS, Backend.CUDA])
@pytest.mark.parametrize(
    ("registered", "available"), [(False, True), (True, False), (True, True)],
)
def test_accelerators_default_to_cpu_at_the_requested_precision(
    monkeypatch, accelerator, registered, available,
):
    # Only the requested accelerator is available in the simulated Torch runtime.
    torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available and accelerator == Backend.MPS)),
        cuda=SimpleNamespace(is_available=lambda: available and accelerator == Backend.CUDA),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    methods = {
        (Backend.CPU, Precision.F32): lambda *, precision: (Backend.CPU, precision),
        (Backend.CPU, Precision.F64): lambda *, precision: (Backend.CPU, precision),
    }
    if registered:
        methods[accelerator, Precision.F32] = lambda: (accelerator, Precision.F32)
    expected = accelerator if registered and available else Backend.CPU
    assert dispatch("example", accelerator, Precision.F32, methods) == (expected, Precision.F32)


def test_accelerator_fallback_requires_a_cpu_method_at_the_requested_precision():
    with pytest.raises(KeyError, match="fallback cpu/float32"):
        dispatch("example", Backend.MPS, Precision.F32, {(Backend.CPU, Precision.F64): dict})


def test_exact_fallback_overrides_backend_rule_and_forwards_selected_precision():
    methods = {
        (Backend.CPU, Precision.F32): lambda *, precision: precision,
        (Backend.CPU, Precision.F64): lambda *, precision: precision,
    }
    assert dispatch(
        "example", Backend.MPS, Precision.F32, methods,
        fallbacks={Backend.MPS: Backend.CPU, (Backend.MPS, Precision.F32): (Backend.CPU, Precision.F64)},
    ) == Precision.F64


@pytest.mark.parametrize("fallbacks", [{Backend.MPS: None}, {Backend.MPS: Backend.CPU, (Backend.MPS, Precision.F32): None}])
def test_none_disables_fallback_but_leaves_the_requested_method_available(monkeypatch, fallbacks):
    methods = {(Backend.CPU, Precision.F32): lambda: Backend.CPU, (Backend.MPS, Precision.F32): lambda: Backend.MPS}
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(KeyError, match="no available method for mps/float32"):
        dispatch("example", Backend.MPS, Precision.F32, methods, fallbacks=fallbacks)
    torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert dispatch("example", Backend.MPS, Precision.F32, methods, fallbacks=fallbacks) == Backend.MPS


def test_dispatch_does_not_chain_fallbacks_or_retry_failed_methods(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(KeyError, match="fallback cuda/float32"):
        dispatch(
            "example", Backend.MPS, Precision.F32,
            {(Backend.CPU, Precision.F32): dict, (Backend.CUDA, Precision.F32): dict},
            fallbacks={Backend.MPS: Backend.CUDA, Backend.CUDA: Backend.CPU},
        )

    def fail():
        raise RuntimeError("calculation failed")

    with pytest.raises(RuntimeError, match="calculation failed"):
        dispatch(
            "example", Backend.SIMPLE, Precision.F64,
            {(Backend.SIMPLE, Precision.F64): fail, (Backend.CPU, Precision.F64): dict},
            fallbacks={Backend.SIMPLE: Backend.CPU},
        )
