"""Select a method by backend and precision and compare numerical summaries."""

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from inspect import Parameter, signature
from math import isfinite
from numbers import Real
from typing import Any, Literal, Protocol, Self

__all__ = [
    "Backend",
    "Equivalence",
    "EquivalenceContext",
    "EquivalenceResult",
    "Precision",
    "compare_arrays",
    "dispatch",
    "equivalence_scope",
    "fastest_backend",
    "format_equivalence_report",
]


class Backend(StrEnum):
    """Backend identifiers used by dispatch and its callers."""

    SIMPLE = "simple"
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class Precision(StrEnum):
    """Standard numerical precision identifiers for dispatch."""

    F64 = "float64"
    F32 = "float32"


type _BackendKey = tuple[str, str]
type _Fallbacks = Mapping[str | _BackendKey, str | _BackendKey | None]
type _Summary = Callable[[Any], Any]
type _Tolerance = float | Sequence[float]
type _ScopePath = tuple[tuple[str, Hashable], ...]
type _RecordKey = tuple[_ScopePath, str, bool, int]


class _Compare(Protocol):
    def __call__(
        self, actual: Any, reference: Any, /, *, rtol: float, atol: float
    ) -> str | None: ...


@dataclass(frozen=True, kw_only=True)
class Equivalence:
    """Describe how to compare a result produced by two methods.

    Each summarize function returns one compact object that survives reuse
    of the method's output buffers. A scalar tolerance applies to every
    summary. A sequence supplies one tolerance per summary. A mapping supplies
    either form by alternate backend and precision pair. A custom compare function returns
    None for equivalent summaries or a description of their difference.

    Use skip to explain why a result is unsuitable for direct comparison.
    Only one of summarize and skip may be supplied.
    """

    summarize: _Summary | tuple[_Summary, ...] | None = None
    rtol: _Tolerance | Mapping[_BackendKey, _Tolerance] = 1e-12
    atol: _Tolerance | Mapping[_BackendKey, _Tolerance] = 0.0
    compare: _Compare | None = None
    skip: str | None = None

    def __post_init__(self) -> None:
        functions = self._functions()
        if any(not callable(function) for function in functions):
            raise TypeError("Each summarize entry must be callable")
        if self.skip is not None and (functions or not self.skip.strip()):
            raise ValueError("Use a nonempty skip reason without summary functions")
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = {key: self._validate_tolerance(name, item) for key, item in value.items()}
            else:
                value = self._validate_tolerance(name, value)
            object.__setattr__(self, name, value)

    def _functions(self) -> tuple[_Summary, ...]:
        if self.summarize is None:
            return ()
        return self.summarize if isinstance(self.summarize, tuple) else (self.summarize,)

    def _validate_tolerance(self, name: str, value: _Tolerance) -> _Tolerance:
        scalar = isinstance(value, Real)
        values = (value,) if scalar else tuple(value)
        if not scalar and len(values) != len(self._functions()):
            raise ValueError(f"{name} must have one value per summary")
        if any(not isfinite(item) or item < 0 for item in values):
            raise ValueError(f"{name} must be finite and nonnegative")
        return value if scalar else values

    def _tolerance(self, name: str, backend: _BackendKey, index: int) -> float:
        value = getattr(self, name)
        if isinstance(value, Mapping):
            value = value[backend]
        return value if isinstance(value, Real) else value[index]


@dataclass(frozen=True)
class _Record:
    backend: _BackendKey
    equivalence: Equivalence | None
    summaries: tuple[Any, ...]
    error: str | None
    requested: _BackendKey | None


@dataclass(frozen=True)
class EquivalenceResult:
    """Outcome for one dispatch invocation or explicit scope result.

    alternate is the pair requested for the alternate run. For dispatches,
    reference_backend and alternate_backend are the pairs that ran, or
    None when the invocation was absent. For scope results, these fields
    carry the requested pairs for the enclosing runs.
    """

    name: str
    scope: _ScopePath
    occurrence: int
    alternate: _BackendKey
    reference_backend: _BackendKey | None
    alternate_backend: _BackendKey | None
    status: Literal["passed", "failed", "error", "covered", "uncovered"]
    detail: str = ""
    _scope_result: bool = field(default=False, repr=False, compare=False)
    _fallback: Literal["eligible", "ineligible"] | None = field(default=None, repr=False, compare=False)

    def __str__(self) -> str:
        path = " / ".join(f"{name}[{key}]" for name, key in self.scope)
        label = f"{self.name}[{self.occurrence}]"
        detail = f" ({self.detail})" if self.detail else ""
        return f"{path + ' / ' if path else ''}{label} [{_format_backend(self.alternate)}] {self.status}{detail}"


class EquivalenceContext:
    """Run an explicit reference and alternate backends through a normal test.

    Iterate runs() inside the context and execute the same request for each
    yielded backend and precision pair. Call check() or report() after consuming the loop.
    The test supplies valid configurations. The context treats them as labels.
    """

    def __init__(self, *, reference: _BackendKey, alternates: Iterable[_BackendKey]) -> None:
        self.reference = reference
        self.alternates = tuple(alternates)
        backends = (reference, *self.alternates)
        if not self.alternates or any(not backend or not precision for backend, precision in backends) or len(set(backends)) != len(backends):
            raise ValueError("Supply a reference and one or more distinct alternate backend and precision pairs")
        self._token: Token[EquivalenceContext | None] | None = None
        self._scope: ContextVar[_ScopePath] = ContextVar("equivalence_scope", default=())
        self._current: _BackendKey | None = None
        self._complete = False
        self._results: tuple[EquivalenceResult, ...] | None = None
        self._records: dict[_BackendKey, dict[_RecordKey, _Record]] = {}
        self._scope_counts: Counter[tuple[_ScopePath, str]] = Counter()
        self._record_counts: Counter[tuple[_ScopePath, str, bool]] = Counter()

    def __enter__(self) -> Self:
        if self._token is not None:
            raise RuntimeError("This EquivalenceContext is already active")
        self._records.clear()
        self._results = None
        self._complete = False
        self._token = _equivalence_context.set(self)
        return self

    def __exit__(self, *exc: object) -> None:
        assert self._token is not None
        _equivalence_context.reset(self._token)
        self._token = None
        self._current = None

    def runs(self) -> Iterator[_BackendKey]:
        """Yield the reference first and then the alternates in supplied order."""
        if self._token is None or self._records:
            raise RuntimeError("Iterate runs() once inside an active EquivalenceContext")
        try:
            for backend in (self.reference, *self.alternates):
                self._scope_counts.clear()
                self._record_counts.clear()
                self._records[backend] = {}
                self._current = backend
                yield backend
            self._complete = True
        finally:
            self._current = None

    def _record(self, name, backend, value, equivalence, *, scope=None, error=None, requested=None) -> None:
        scope_result = scope is not None
        if scope is None:
            scope = self._scope.get()
        site = (scope, name, scope_result)
        occurrence = self._record_counts[site]
        self._record_counts[site] += 1
        functions = equivalence._functions() if equivalence is not None and error is None else ()
        summaries = tuple(function(value) for function in functions)
        self._records[self._current][(*site, occurrence)] = _Record(
            backend, equivalence, summaries, error, requested,
        )

    @property
    def results(self) -> tuple[EquivalenceResult, ...]:
        """Compare the completed runs and return outcomes with scope paths."""
        if not self._complete:
            raise RuntimeError("Finish iterating runs() before comparing")
        if self._results is None:
            self._results = tuple(
                result
                for backend in self.alternates
                for result in self._compare_run(backend)
            )
        return self._results

    def _compare_run(self, backend: _BackendKey) -> Iterator[EquivalenceResult]:
        reference = self._records[self.reference]
        alternate = self._records[backend]
        covered_scopes: dict[_ScopePath, bool] = {}
        outcomes = {}
        for key in dict.fromkeys((*reference, *alternate)):
            scope, _, scope_result, _ = key
            expected, actual = reference.get(key), alternate.get(key)
            outcome = _compare_records(expected, actual, self.reference, backend)
            outcomes[key] = outcome
            if scope_result:
                compared = outcome[0] in ("passed", "failed")
                covered_scopes[scope] = covered_scopes.get(scope, True) and compared

        for key, (status, detail) in outcomes.items():
            scope, name, scope_result, occurrence = key
            expected, actual = reference.get(key), alternate.get(key)
            fallback = None
            if status == "fallback":
                fallback = "eligible"
                status = "uncovered"
            elif actual is not None and actual.requested == backend and actual.backend != backend:
                fallback = "ineligible"
            if status == "uncovered" and not scope_result:
                for length in range(len(scope), 0, -1):
                    if covered_scopes.get(scope[:length]):
                        owner = _format_scope(scope[:length])
                        status, detail = "covered", f"{detail}. Compared within {owner}"
                        break
            yield EquivalenceResult(
                name, scope, occurrence, backend,
                expected.backend if expected is not None else None,
                actual.backend if actual is not None else None,
                status, detail,
                _scope_result=scope_result,
                _fallback=fallback,
            )

    def report(self) -> str:
        """Summarize matches and coverage by dispatch and alternate backend."""
        return format_equivalence_report(self.results)

    def check(
        self,
        *,
        expected_passes: Iterable[str] = (),
        expected_fallbacks: Mapping[tuple[str, _BackendKey], _BackendKey] | None = None,
    ) -> None:
        """Require coverage and check any named comparisons or fallbacks.

        expected_passes requires each named comparison to pass for every
        alternate. An entry in expected_fallbacks replaces a direct pass
        for one (dispatch name, requested alternate pair). Its value is
        the pair that must actually execute. Every declared fallback must
        occur. When a mapping is supplied, undeclared fallbacks fail.
        The results and report retain the original comparison status.
        """
        results = self.results
        required_names = set(expected_passes)
        fallbacks = expected_fallbacks or {}
        pending_passes = {
            (name, alternate)
            for name in required_names
            for alternate in self.alternates
            if (name, alternate) not in fallbacks
        }
        pending_fallbacks = set(fallbacks)
        failures = []
        for item in results:
            key = (item.name, item.alternate)
            if key in fallbacks and not item._scope_result:
                pending_fallbacks.discard(key)
                destination = fallbacks[key]
                if item._fallback != "eligible" or item.alternate_backend != destination:
                    failures.append(f"Expected fallback to {_format_backend(destination)} for {item}")
            elif item.status == "passed":
                pending_passes.discard(key)
            elif expected_fallbacks is not None and item._fallback is not None:
                failures.append(f"Unexpected fallback for {item}")
            elif item.status != "covered" or item.name in required_names:
                failures.append(str(item))

        for name, alternate in sorted(pending_passes):
            failures.append(f"Expected a direct pass for {name} on {_format_backend(alternate)}")
        for name, alternate in sorted(pending_fallbacks):
            destination = fallbacks[name, alternate]
            failures.append(
                f"Expected fallback for {name} on {_format_backend(alternate)} "
                f"to {_format_backend(destination)} but no invocation was recorded"
            )
        if not results or failures:
            raise AssertionError("\n".join((format_equivalence_report(results), *failures)))


_equivalence_context: ContextVar[EquivalenceContext | None] = ContextVar(
    "equivalence_context", default=None,
)


@dataclass(frozen=True)
class _Scope:
    name: str
    path: _ScopePath = ()

    def result(self, value: Any, *, equivalence: Equivalence | None = None) -> None:
        """Describe the result produced by this scope and how to compare it."""
        context = _equivalence_context.get()
        if context is not None and context._current is not None:
            context._record(self.name, context._current, value, equivalence, scope=self.path)


@contextmanager
def equivalence_scope(name: str, *, key: Hashable | None = None) -> Iterator[_Scope]:
    """Name a larger calculation and attach its identity to enclosed dispatches.

    Supply a stable key when sibling scopes can run in different orders.
    Use the yielded scope's result() to declare a numerical result.
    """
    context = _equivalence_context.get()
    if context is None or context._current is None:
        yield _Scope(name)
        return

    parent = context._scope.get()
    if key is None:
        key = context._scope_counts[parent, name]
        context._scope_counts[parent, name] += 1
    path = (*parent, (name, key))
    token = context._scope.set(path)
    try:
        yield _Scope(name, path)
    finally:
        context._scope.reset(token)


def _compare_records(expected, actual, reference, alternate):
    for record in (actual, expected):
        if record is None:
            continue
        if record.equivalence is not None and record.equivalence.skip:
            return "uncovered", record.equivalence.skip
        if record.error is not None:
            return "uncovered", record.error
    if expected is None or actual is None:
        return "uncovered", "Missing reference result" if expected is None else "Missing alternate result"
    if not expected.summaries or not actual.summaries:
        return "uncovered", "No summary declared"
    if expected.backend != reference:
        return "uncovered", f"Reference used {_format_backend(expected.backend)}"
    if actual.backend != alternate:
        status = "fallback" if actual.requested == alternate else "uncovered"
        return status, f"Alternate used {_format_backend(actual.backend)}"
    if len(expected.summaries) != len(actual.summaries):
        return "error", "Summary counts differ"

    spec = actual.equivalence
    compare = spec.compare if spec.compare is not None else compare_arrays
    for index, (value, reference_value) in enumerate(zip(actual.summaries, expected.summaries, strict=True)):
        try:
            difference = compare(
                value, reference_value,
                rtol=spec._tolerance("rtol", alternate, index),
                atol=spec._tolerance("atol", alternate, index),
            )
        except Exception as exc:  # noqa: BLE001 - report errors from a user comparator.
            return "error", f"Summary {index + 1}: {type(exc).__name__}: {exc}"
        if difference is not None:
            return "failed", f"Summary {index + 1}: {difference}"
    return "passed", ""


def _format_backend(key: _BackendKey) -> str:
    return "/".join(key)


def _format_scope(scope: _ScopePath) -> str:
    return " / ".join(f"{name}[{key}]" for name, key in scope)


def format_equivalence_report(results: Iterable[EquivalenceResult]) -> str:
    """Group direct pass counts and enclosing coverage by alternate and dispatch."""
    groups: dict[tuple[_BackendKey, str], Counter[str]] = {}
    for item in results:
        groups.setdefault((item.alternate, item.name), Counter())[item.status] += 1

    lines = []
    multiple_backends = len({backend for backend, _ in groups}) > 1
    for alternate, name in sorted(groups):
        counts = groups[alternate, name]
        compared = counts["passed"] + counts["failed"] + counts["error"]
        fields = []
        if compared:
            fields.append(f"{counts['passed']}/{compared} pass")
        if counts["covered"]:
            fields.append(f"{counts['covered']} covered by outer scope")
        if counts["uncovered"]:
            fields.append(f"{counts['uncovered']} uncovered")
        prefix = f"{_format_backend(alternate)} / " if multiple_backends else ""
        lines.append(f"{prefix}{name}: {', '.join(fields)}")
    return "\n".join(lines) or "No equivalence results"


def compare_arrays(actual: Any, reference: Any, *, rtol: float, atol: float) -> str | None:
    """Compare numeric scalars or arrays, returning a message on disagreement.

    Shapes must match and values must be finite. The error bound is
    atol + rtol * abs(reference) at each element. Integer summaries use
    exact equality when both tolerances are zero.
    """
    import numpy as np

    actual = np.asarray(actual)
    reference = np.asarray(reference)
    if actual.shape != reference.shape:
        return f"Shape differs: {actual.shape} vs {reference.shape}"
    if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        return "Non-finite values in candidate or reference"
    if rtol == 0 and atol == 0 and actual.dtype.kind in "iu" and reference.dtype.kind in "iu":
        # Python integers preserve the full range of signed and unsigned values.
        return None if actual.tolist() == reference.tolist() else "Integer values differ"
    try:
        np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol)
    except AssertionError as exc:
        return str(exc).strip()
    return None


def _invoke(method, precision, args, kwargs):
    try:
        parameter = signature(method).parameters.get("precision")
    except (TypeError, ValueError):
        parameter = None
    if parameter is not None and parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    ):
        return method(*args, precision=precision, **kwargs)
    return method(*args, **kwargs)


def _backend_available(backend: str) -> bool:
    if backend in (Backend.SIMPLE, Backend.CPU):
        return True
    try:
        import torch
    except ImportError:
        return False
    if backend == Backend.MPS:
        return torch.backends.mps.is_available()
    return torch.cuda.is_available()


def fastest_backend(
    supported: Iterable[str] = (Backend.CUDA, Backend.MPS, Backend.CPU),
) -> Backend:
    """Select an available supported backend in order of preference.

    Preference is CUDA, MPS, CPU, then simple. Supply the backends your
    calculation implements as Backend members or their string values.
    Raise ValueError if none of them is available.
    """
    backends = set(supported)
    for backend in (Backend.CUDA, Backend.MPS, Backend.CPU, Backend.SIMPLE):
        if backend in backends and _backend_available(backend):
            return backend
    raise ValueError("None of the supported backends are available.")


def dispatch[Result](
    name: str,
    backend: str,
    precision: str,
    methods: Mapping[_BackendKey, Callable[..., Result]],
    /,
    *args: Any,
    fallbacks: _Fallbacks | None = None,
    equivalence: Equivalence | None = None,
    **kwargs: Any,
) -> Result:
    """Select a method by backend and precision and return its result.

    Prefer Backend and Precision members when selecting or registering
    methods and fallbacks. String values remain valid.

    If the requested pair is unregistered or unavailable, try one fallback.
    An exact pair in fallbacks takes precedence over a backend name. A
    backend-only destination keeps the requested precision. MPS and CUDA
    default to CPU at the requested precision. Set a fallback to None to
    disable it. Raise KeyError if no method can run.

    Methods with a keyword-capable precision parameter receive the selected
    precision. Other arguments pass through unchanged, and exceptions from
    the method propagate.

    During an equivalence run, record the backend and precision that actually
    ran and compute any declared summaries while the result is available.
    """
    if not name:
        raise ValueError("Dispatch requires a nonempty calculation name")
    if backend not in Backend:
        raise ValueError(f"Unknown dispatch backend {backend!r}")

    requested = (backend, precision)
    selected = requested
    if selected not in methods or not _backend_available(backend):
        fallback = Backend.CPU if backend in (Backend.MPS, Backend.CUDA) else None
        if fallbacks is not None:
            fallback = fallbacks.get(selected, fallbacks.get(backend, fallback))
        if fallback is None:
            raise KeyError(f"{name}: no available method for {_format_backend(selected)}")
        selected = (fallback, precision) if isinstance(fallback, str) else fallback
        if selected[0] not in Backend:
            raise ValueError(f"Unknown dispatch fallback backend {selected[0]!r}")
        if selected not in methods or not _backend_available(selected[0]):
            raise KeyError(
                f"{name}: no available method for {backend}/{precision} "
                f"or fallback {_format_backend(selected)}"
            )
    method = methods[selected]

    kwargs.pop("precision", None)
    context = _equivalence_context.get()
    active = context is not None and context._current is not None
    try:
        result = _invoke(method, selected[1], args, kwargs)
    except Exception as exc:
        if active:
            context._record(
                name, selected, None, equivalence, error=f"{type(exc).__name__}: {exc}", requested=requested,
            )
        raise
    if active:
        context._record(name, selected, result, equivalence, requested=requested)
    return result
