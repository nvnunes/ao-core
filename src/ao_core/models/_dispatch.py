"""Select a model operation's backend method at a fixed precision."""

from collections.abc import Callable, Mapping
from inspect import Parameter, signature
from typing import Any, Literal


def _backend_available(backend: str) -> bool:
    if backend != "mps":
        return backend == "cpu"
    try:
        import torch
    except ImportError:
        return False
    return torch.backends.mps.is_available()


def dispatch[Result](
    backend: Literal["cpu", "mps"],
    precision: Literal["float32", "float64"],
    methods: Mapping[tuple[str, str], Callable[..., Result]],
    /,
    *args: Any,
    **kwargs: Any,
) -> Result:
    """Call the requested backend method or use CPU at the same precision.

    Supply a CPU method for the selected precision. The positional precision
    replaces any precision keyword and is forwarded only to a method with an
    explicit keyword-capable parameter of that name. The method receives the
    remaining arguments and its result is returned directly.
    """
    cpu_method = methods.get(("cpu", precision))
    if cpu_method is None:
        raise ValueError(f"Dispatch requires a CPU method for precision={precision!r}")

    method = methods.get((backend, precision))
    if method is None or not _backend_available(backend):
        method = cpu_method

    kwargs.pop("precision", None)
    try:
        parameter = signature(method).parameters.get("precision")
    except (TypeError, ValueError):
        parameter = None
    if parameter is not None and parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    ):
        kwargs["precision"] = precision
    return method(*args, **kwargs)
