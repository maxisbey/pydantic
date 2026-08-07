"""The definitions inlining step of schema cleaning (`_Definitions.finalize_schema()`) has a Rust port
in `pydantic-core` covering the most common case.

The Python implementation is the reference; these tests assert both give identical results, and that
the Rust implementation declines (returns `None` without mutating anything) in the cases it doesn't cover.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic_core import core_schema as cs

from pydantic import BaseModel, Field
from pydantic._internal import _generate_schema
from pydantic._internal._schema_gather import gather_schemas_for_cleaning

rust_inline = pytest.importorskip('pydantic_core._pydantic_core')._inline_definitions


def python_inline(schema: Any, definitions: dict[str, Any]) -> Any:
    """Reference: run the (pure Python) `finalize_schema()` logic on `schema`."""
    defs = _generate_schema._Definitions()
    defs._definitions = definitions
    original = _generate_schema._inline_definitions
    _generate_schema._inline_definitions = None
    try:
        return defs.finalize_schema(schema)
    finally:
        _generate_schema._inline_definitions = original


def rust_finalize(schema: Any, definitions: dict[str, Any]) -> Any:
    gather_result = gather_schemas_for_cleaning(schema, definitions)
    remaining = rust_inline(
        definitions, gather_result['collected_references'], gather_result['deferred_discriminator_schemas']
    )
    assert remaining is not None
    if remaining:
        schema = cs.definitions_schema(schema=schema, definitions=remaining)
    return schema


def assert_same(schema: Any, definitions: dict[str, Any]) -> Any:
    py_schema, py_definitions = copy.deepcopy((schema, definitions))
    expected = python_inline(py_schema, py_definitions)
    result = rust_finalize(schema, definitions)
    assert result == expected
    return result


def test_single_reference_is_inlined_in_place() -> None:
    def_ref = cs.definition_reference_schema('a')
    definition = cs.int_schema(ref='a')
    schema = cs.list_schema(def_ref)

    result = assert_same(schema, {'a': definition})
    assert result is schema
    # the `'definition-ref'` schema object itself now is the definition:
    assert def_ref == definition
    assert schema['items_schema'] is def_ref


def test_reference_used_twice_is_kept() -> None:
    definition = cs.int_schema(ref='a')
    schema = cs.tuple_schema([cs.definition_reference_schema('a'), cs.definition_reference_schema('a')])

    result = assert_same(schema, {'a': definition})
    assert result['type'] == 'definitions'
    assert result['schema'] is schema
    assert result['definitions'][0] is definition
    assert schema['items_schema'][0] == cs.definition_reference_schema('a')


@pytest.mark.parametrize(
    'def_ref',
    [
        cs.definition_reference_schema('a', serialization=cs.to_string_ser_schema()),
        cs.definition_reference_schema('a', metadata={'some': 'metadata'}),
        cs.definition_reference_schema('a', metadata={'a': 1, 'b': 2}),
    ],
)
def test_reference_with_serialization_or_metadata_is_kept(def_ref: Any) -> None:
    definition = cs.int_schema(ref='a')
    original_def_ref = dict(def_ref)
    result = assert_same(cs.list_schema(def_ref), {'a': definition})
    assert result['type'] == 'definitions'
    assert result['definitions'][0] is definition
    assert def_ref == original_def_ref


@pytest.mark.parametrize('metadata', [{}, None])
def test_reference_with_empty_metadata_is_inlined(metadata: Any) -> None:
    def_ref = cs.definition_reference_schema('a', metadata=metadata)
    def_ref['metadata'] = metadata  # (`None` is dropped by the constructor)
    definition = cs.int_schema(ref='a')
    assert_same(cs.list_schema(def_ref), {'a': definition})
    assert def_ref == definition


def test_mixed_references_keep_order() -> None:
    definitions = {name: cs.int_schema(ref=name) for name in 'abcd'}
    schema = cs.tuple_schema(
        [
            cs.definition_reference_schema('c'),
            cs.definition_reference_schema('a'),
            cs.definition_reference_schema('d'),
            cs.definition_reference_schema('c'),
            cs.definition_reference_schema('b'),
            cs.definition_reference_schema('d'),
        ]
    )
    result = assert_same(schema, definitions)
    assert [d['ref'] for d in result['definitions']] == ['c', 'd']
    assert schema['items_schema'][1] is not definitions['a']
    assert schema['items_schema'][1] == definitions['a']


def unchanged_after_declining(schema: Any, definitions: dict[str, Any], deferred: list[Any] | None = None) -> None:
    before = copy.deepcopy((schema, definitions))
    gather_result = gather_schemas_for_cleaning(schema, definitions)
    remaining = rust_inline(
        definitions,
        gather_result['collected_references'],
        deferred if deferred is not None else gather_result['deferred_discriminator_schemas'],
    )
    assert remaining is None
    assert (schema, definitions) == before


def test_declines_preserve_metadata_case() -> None:
    # handled by the Python implementation (`'preserve_metadata'` inlining behavior):
    def_ref = cs.definition_reference_schema('b', metadata={'pydantic_internal_union_discriminator': 'x'})
    schema = cs.tuple_schema([cs.definition_reference_schema('a'), def_ref])
    unchanged_after_declining(schema, {'a': cs.int_schema(ref='a'), 'b': cs.int_schema(ref='b')})


def test_declines_deferred_discriminators() -> None:
    deferred = cs.union_schema(
        [cs.int_schema(), cs.str_schema()], metadata={'pydantic_internal_union_discriminator': 'x'}
    )
    schema = cs.tuple_schema([cs.definition_reference_schema('a'), deferred])
    unchanged_after_declining(schema, {'a': cs.int_schema(ref='a')})


def test_declines_definition_reference_definitions() -> None:
    # `definitions['alias']` is itself a `'definition-ref'` schema (e.g. chained PEP 695 type aliases):
    definitions = {
        'alias': cs.definition_reference_schema('target', ref='alias'),
        'target': cs.int_schema(ref='target'),
    }
    schema = cs.tuple_schema([cs.definition_reference_schema('other'), cs.definition_reference_schema('alias')])
    definitions['other'] = cs.str_schema(ref='other')
    unchanged_after_declining(schema, definitions)


def test_declines_missing_definition_and_unexpected_arguments() -> None:
    def_ref = cs.definition_reference_schema('a')
    assert rust_inline({}, {'a': def_ref}, []) is None
    assert rust_inline({'a': cs.int_schema()}, {'a': def_ref}, [1]) is None
    assert rust_inline([], {'a': def_ref}, []) is None
    assert rust_inline({'a': cs.int_schema()}, [], []) is None
    assert def_ref == cs.definition_reference_schema('a')
    # not a plain dict definition:
    assert rust_inline({'a': 1}, {'a': def_ref}, []) is None


def build_models() -> list[type[BaseModel]]:
    class Leaf(BaseModel):
        x: int

    class Twice(BaseModel):
        a: Leaf
        b: Leaf

    class Once(BaseModel):
        leaf: Leaf
        twice: Twice

    class Recursive(BaseModel):
        value: int
        children: list[Recursive] = []

    class Holder(BaseModel):
        rec: Recursive
        once: Once | None = None
        u: Leaf | Twice = Field(discriminator=None)

    class Sub(Holder):
        extra: dict[str, Once]

    return [Leaf, Twice, Once, Recursive, Holder, Sub]


def test_model_schemas_identical_with_python_implementation(monkeypatch: pytest.MonkeyPatch) -> None:
    with_rust = [m.__pydantic_core_schema__ for m in build_models()]
    monkeypatch.setattr(_generate_schema, '_inline_definitions', None)
    with_python = [m.__pydantic_core_schema__ for m in build_models()]
    assert len(with_rust) == len(with_python)
    for rust_schema, python_schema in zip(with_rust, with_python):
        # (classes differ between the two runs; compare the structure)
        assert _strip_classes(rust_schema) == _strip_classes(python_schema)


def _strip_classes(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {
            k: (v.__name__ if isinstance(v, type) else _strip_classes(v))
            for k, v in schema.items()
            if k not in {'ref', 'schema_ref', 'cls_repr'}
        } | {k: schema[k].split('.')[-1].split(':')[0] for k in ('ref', 'schema_ref') if k in schema}
    if isinstance(schema, list):
        return [_strip_classes(v) for v in schema]
    if callable(schema) and hasattr(schema, '__qualname__'):
        return schema.__qualname__.split('.')[-1]
    return schema
