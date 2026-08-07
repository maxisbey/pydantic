"""String annotations evaluation: results, exceptions and side effects of `try_eval_type()`/`eval_type()` must be
strictly equivalent to the `typing` module logic, which these tests use as a reference. Complements
`test_annotations_evaluation.py` with more globals layouts (`__builtins__` as a module, a dictionary, a custom
mapping or missing -- code evaluation inserts it), local namespace kinds, name shadowing at each level, keyword and
non-ASCII names, invalid syntax and `|` unions involving metaclasses overriding the operator.
"""

# Quoted annotations and `typing` constructs are used on purpose in this file:
# ruff: noqa: UP007, UP045

from __future__ import annotations as _annotations

import builtins
import enum
import sys
import types
import typing
from typing import Any, ForwardRef, Optional, TypeVar

import pytest

from pydantic import BaseModel
from pydantic._internal._namespace_utils import LazyLocalNamespace
from pydantic._internal._typing_extra import eval_type, try_eval_type

from .test_annotations_evaluation import check_raises_like_reference, reference_eval, structure

T = TypeVar('T')


class Plain:
    pass


class Model(BaseModel):
    x: int = 0


class OrMeta(type):
    def __or__(cls, other: Any) -> Any:
        return Optional[str]


class ROrMeta(type):
    def __ror__(cls, other: Any) -> Any:
        return Optional[int]


class WithOrMeta(metaclass=OrMeta):
    pass


class WithROrMeta(metaclass=ROrMeta):
    pass


class Color(enum.Enum):
    RED = 1


class IntFlagColor(enum.IntFlag):
    RED = 1


class FakeType:
    """Instances pretend to be classes."""

    @property
    def __class__(self) -> type:  # type: ignore
        return type


IntOrStr = int | str

NAMES: dict[str, Any] = {
    'Any': Any,
    'Optional': Optional,
    'T': T,
    'Plain': Plain,
    'Model': Model,
    'WithOrMeta': WithOrMeta,
    'WithROrMeta': WithROrMeta,
    'Color': Color,
    'IntFlagColor': IntFlagColor,
    'IntOrStr': IntOrStr,
    'ListOfInt': list[int],
    'fake_type': FakeType(),
    'three': 3,
    'none': None,
}

ANNOTATIONS = [
    'int',
    'Plain',
    'Model',
    'None',
    'int | None',
    'None | int',
    'Plain | None',
    'Plain|None',
    'Plain  |   None',
    'Plain | None ',
    'int | str | bytes | None',
    'None | Plain | Model',
    'int | int',
    'Plain | Plain | None | None',
    'T',
    'T | None',
    'IntOrStr',
    'IntOrStr | None',
    'ListOfInt | None',
    'Any',
    'Any | None',
    'Optional',
    'Color',
    'Color | None',
    'IntFlagColor | None',
    'WithOrMeta',
    'WithOrMeta | None',
    'int | WithOrMeta',
    'WithROrMeta | None',
    'int | WithROrMeta',
    'fake_type',
    'fake_type | None',
    'three',
    'three | None',
    'none',
    'none | int',
    'print',
    'print | None',
    'True',
    'int | True',
    'False | int',
    '__debug__',
    'int | __debug__',
    'match',
    'int | not',
    'ﬁ',
    'ﬁ | None',
    'µ',
    # Evaluating to strings (nested forward references, evaluated in turn by the `typing` module):
    "'int'",
    "'Plain | None'",
    "Optional['int | Undefined']",
    # Invalid syntax:
    ' int',
    ' int | None',
    '\tint',
    'int |',
    '| int',
    'int || None',
    'int | \n None',
    'in t',
    '',
    # Not resolving:
    'Undefined',
    'Undefined | None',
    'int | Undefined',
    'WithOrMeta | Undefined',
    'Undefined | WithOrMeta',
]


def global_namespaces() -> dict[str, dict[str, Any]]:
    class BuiltinsModuleSubclass(types.ModuleType):
        pass

    fake_builtins_module = BuiltinsModuleSubclass('fake_builtins')
    fake_builtins_module.__dict__.update({'int': int, 'str': str, 'bytes': bytes, 'print': print})

    class Mapping:
        def __getitem__(self, key: str) -> Any:
            if key == 'int':
                return float
            raise KeyError(key)

    return {
        'builtins dict': {**NAMES, '__builtins__': builtins.__dict__},
        'builtins module': {**NAMES, '__builtins__': builtins},
        'builtins module subclass': {**NAMES, '__builtins__': fake_builtins_module},
        'custom builtins dict': {**NAMES, '__builtins__': {'int': complex}},
        'custom builtins mapping': {**NAMES, '__builtins__': Mapping()},
        'no builtins': {**NAMES},
        'shadowed builtin': {**NAMES, 'int': Plain, '__builtins__': builtins.__dict__},
    }


def local_namespaces() -> dict[str, Any]:
    class DictSubclass(dict):  # type: ignore[type-arg]
        def __missing__(self, key: str) -> Any:
            return bool

    return {
        'empty dict': {},
        'shadowing dict': {'Plain': Model, 'int': 'Plain', 'Undefined': float, 'None': int},
        'lazy': LazyLocalNamespace({'Plain': int}, {'Plain': Plain}),
        'dict subclass': DictSubclass(Plain=Model),
    }


@pytest.mark.parametrize('localns_kind', local_namespaces().keys())
@pytest.mark.parametrize('globalns_kind', global_namespaces().keys())
@pytest.mark.parametrize('annotation', ANNOTATIONS)
def test_matches_typing(annotation: str, globalns_kind: str, localns_kind: str) -> None:
    ref_globalns = global_namespaces()[globalns_kind]
    ref_localns = local_namespaces()[localns_kind]
    try:
        expected = reference_eval(annotation, ref_globalns, ref_localns)
    except Exception as e:
        expected_exc = e
    else:
        expected_exc = None

    for lenient in (False, True):
        globalns = global_namespaces()[globalns_kind]
        localns = local_namespaces()[localns_kind]
        for _ in range(2):
            if expected_exc is None:
                if lenient:
                    result, evaluated = try_eval_type(annotation, globalns, localns)
                    assert evaluated
                else:
                    result = eval_type(annotation, globalns, localns)
                assert structure(result) == structure(expected)
            elif lenient and isinstance(expected_exc, NameError):
                result, evaluated = try_eval_type(annotation, globalns, localns)
                assert not evaluated
                assert isinstance(result, ForwardRef) and result.__forward_arg__ == annotation
                if sys.version_info < (3, 14):
                    assert result.__forward_code__ == ForwardRef(annotation).__forward_code__
            else:
                func = try_eval_type if lenient else eval_type
                check_raises_like_reference(expected_exc, annotation, func, globalns, localns)
            # Same side effect as the reference (code evaluation adds a `'__builtins__'` key to the globals if missing):
            assert globalns.keys() == ref_globalns.keys()


def test_union_operator_of_metaclass_used() -> None:
    globalns = {**NAMES, '__builtins__': builtins.__dict__}
    assert eval_type('WithOrMeta | None', globalns, {}) == Optional[str]
    assert eval_type('int | WithROrMeta', globalns, {}) == Optional[int]
    assert typing.get_args(eval_type('Color | None', globalns, {})) == (Color, type(None))
