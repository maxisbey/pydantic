"""`_generate_schema._copy_schema()` (deep copy of core schemas of pure annotations) has a Rust
implementation in `pydantic-core`; the Python implementation is the reference."""

from typing import Any

import pytest

from pydantic._internal import _generate_schema

rust_copy = pytest.importorskip('pydantic_core._pydantic_core')._copy_schema

CONTAINER_TYPES = (dict, list, tuple)


def python_copy(value: Any) -> Any:
    # verbatim copy of the Python implementation (shadowed by the Rust one at import time):
    if type(value) is dict:
        if len(value) == 1:
            return value.copy() if 'type' in value else {k: python_copy(v) for k, v in value.items()}
        return {k: python_copy(v) if type(v) in CONTAINER_TYPES else v for k, v in value.items()}
    elif type(value) is list:
        return [python_copy(v) if type(v) in CONTAINER_TYPES else v for v in value]
    elif type(value) is tuple:
        return tuple([python_copy(v) if type(v) in CONTAINER_TYPES else v for v in value])
    else:
        return value


def assert_same_structure(original: Any, rust: Any, python: Any) -> None:
    assert rust == python
    assert type(rust) is type(python)
    if type(original) in CONTAINER_TYPES:
        # containers are copied (`()` is a singleton though)...
        assert (rust is original) == (python is original) == (original == ())
        if type(original) is dict:
            assert list(rust) == list(python) == list(original)
            for key in original:
                assert_same_structure(original[key], rust[key], python[key])
        else:
            for orig_item, rust_item, python_item in zip(original, rust, python):
                assert_same_structure(orig_item, rust_item, python_item)
    else:
        # ...and everything else is shared:
        assert rust is original
        assert python is original


class DictSubclass(dict):
    pass


LEAF = object()


@pytest.mark.parametrize(
    'value',
    [
        {'type': 'str'},
        {'type': 'default', 'schema': {'type': 'nullable', 'schema': {'type': 'str'}}, 'default': None},
        {'type': 'dict', 'keys_schema': {'type': 'str'}, 'values_schema': {'type': 'any'}, 'strict': False},
        {'type': 'union', 'choices': [{'type': 'int'}, ({'type': 'str'}, 'label')], 'mode': 'smart'},
        {'type': 'literal', 'expected': ['a', 1, True, LEAF]},
        {'metadata': {'a': [1, 2]}},
        [1, {'a': (1, [2, {'type': 'x', 'sub': DictSubclass(type='int')}])}],
        (),
        [],
        {},
        'string',
        1,
        None,
        LEAF,
        DictSubclass(type='str'),
    ],
)
def test_same_as_python_implementation(value: Any) -> None:
    assert_same_structure(value, rust_copy(value), python_copy(value))


def test_used_by_generate_schema() -> None:
    assert _generate_schema._copy_schema is rust_copy


def test_deep_nesting() -> None:
    value: Any = {'type': 'str'}
    for _ in range(200):
        value = {'type': 'nullable', 'schema': value}
    assert rust_copy(value) == value

    for _ in range(2000):
        value = {'type': 'nullable', 'schema': value}
    with pytest.raises(RecursionError):
        rust_copy(value)
