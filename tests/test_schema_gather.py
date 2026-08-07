"""The core schema traversal in `_schema_gather` has a Rust port in `pydantic-core`.

The Python implementation is the reference; these tests assert both give identical results.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_core import core_schema as cs

from pydantic._internal import _schema_gather
from pydantic._internal._schema_gather import GatherContext, MissingDefinitionError, traverse_schema

rust_gather = pytest.importorskip('pydantic_core._pydantic_core')._gather_schemas_for_cleaning


def python_gather(
    schema: Any, definitions: dict[str, Any], leaf_schema_ids: Any = frozenset()
) -> tuple[dict[str, Any], list[Any]]:
    ctx = GatherContext(definitions, leaf_schema_ids)
    traverse_schema(schema, ctx)
    return ctx.collected_references, ctx.deferred_discriminator_schemas


def assert_same(
    schema: Any, definitions: dict[str, Any], leaf_schema_ids: Any = frozenset()
) -> tuple[dict[str, Any], list[Any]]:
    rust_result = rust_gather(schema, definitions, leaf_schema_ids)
    assert rust_result is not None
    py_refs, py_deferred = python_gather(schema, definitions, leaf_schema_ids)
    rs_refs, rs_deferred = rust_result
    # order and identity matter: the results are mutated in place during schema cleaning
    assert list(rs_refs) == list(py_refs)
    for ref, value in py_refs.items():
        assert rs_refs[ref] is value
    assert len(rs_deferred) == len(py_deferred)
    for rs_item, py_item in zip(rs_deferred, py_deferred):
        assert rs_item is py_item
    return rs_refs, rs_deferred


def disc(schema: dict[str, Any]) -> dict[str, Any]:
    schema['metadata'] = {'pydantic_internal_union_discriminator': 'kind'}
    return schema


def test_all_schema_kinds() -> None:
    int_schema = cs.int_schema()
    shared = cs.list_schema(cs.definition_reference_schema('shared'))
    definitions = {
        'a': cs.int_schema(ref='a'),
        'b': cs.str_schema(ref='b'),
        'shared': cs.float_schema(ref='shared'),
        'recursive': cs.list_schema(cs.definition_reference_schema('recursive'), ref='recursive'),
        'with_ser': cs.int_schema(ref='with_ser'),
    }
    schema = cs.definitions_schema(
        cs.typed_dict_schema(
            {
                'l': cs.typed_dict_field(cs.list_schema(cs.definition_reference_schema('a'))),
                't': cs.typed_dict_field(cs.tuple_schema([int_schema, cs.definition_reference_schema('b')])),
                'd': cs.typed_dict_field(cs.dict_schema(int_schema, cs.definition_reference_schema('b'))),
                'u': cs.typed_dict_field(cs.union_schema([(int_schema, 'x'), disc(cs.str_schema())])),
                'tu': cs.typed_dict_field(cs.tagged_union_schema({'x': shared, 'y': shared}, 'kind')),
                'ch': cs.typed_dict_field(cs.chain_schema([int_schema, cs.str_schema()])),
                'ls': cs.typed_dict_field(cs.lax_or_strict_schema(cs.int_schema(), cs.str_schema())),
                'jp': cs.typed_dict_field(cs.json_or_python_schema(cs.int_schema(), cs.str_schema())),
                'rec': cs.typed_dict_field(cs.definition_reference_schema('recursive')),
                'mf': cs.typed_dict_field(
                    cs.model_fields_schema(
                        {'x': cs.model_field(cs.int_schema())},
                        computed_fields=[cs.computed_field('c', cs.int_schema())],
                        extras_schema=cs.str_schema(),
                    )
                ),
                'dc': cs.typed_dict_field(
                    cs.dataclass_args_schema(
                        'DC',
                        [cs.dataclass_field('x', cs.int_schema())],
                        computed_fields=[cs.computed_field('c', disc(cs.str_schema()))],
                    )
                ),
                'args': cs.typed_dict_field(
                    cs.arguments_schema(
                        [cs.arguments_parameter('x', cs.int_schema())],
                        var_args_schema=cs.int_schema(),
                        var_kwargs_schema=cs.str_schema(),
                    )
                ),
                'args3': cs.typed_dict_field(cs.arguments_v3_schema([cs.arguments_v3_parameter('x', cs.int_schema())])),
                'call': cs.typed_dict_field(
                    cs.call_schema(cs.arguments_schema([]), lambda: None, return_schema=cs.int_schema())
                ),
                'fb': cs.typed_dict_field(
                    cs.no_info_before_validator_function(
                        lambda v: v, cs.int_schema(), json_schema_input_schema=cs.str_schema()
                    )
                ),
                'fp': cs.typed_dict_field(
                    cs.no_info_plain_validator_function(lambda v: v, json_schema_input_schema=cs.str_schema())
                ),
                'fw': cs.typed_dict_field(
                    cs.no_info_wrap_validator_function(
                        lambda v, h: v, cs.int_schema(), json_schema_input_schema=cs.str_schema()
                    )
                ),
                'ser': cs.typed_dict_field(
                    cs.any_schema(
                        serialization=cs.plain_serializer_function_ser_schema(
                            lambda v: v, return_schema=cs.definition_reference_schema('with_ser')
                        )
                    )
                ),
                'nullable': cs.typed_dict_field(cs.nullable_schema(cs.definition_reference_schema('shared'))),
                'def_ref_ser': cs.typed_dict_field(
                    cs.definition_reference_schema(
                        'a', serialization=cs.plain_serializer_function_ser_schema(lambda v: v)
                    )
                ),
            }
        ),
        [cs.int_schema(ref='unused')],
    )

    refs, deferred = assert_same(schema, definitions)
    assert refs == {
        'a': None,
        'b': None,
        'shared': None,
        'recursive': None,
        'with_ser': definitions_ref(schema, 'with_ser'),
    }
    assert len(deferred) == 2


def definitions_ref(schema: Any, ref: str) -> Any:
    """Find the (single) `'definition-ref'` schema object pointing to `ref`."""
    found: list[Any] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get('type') == 'definition-ref' and obj['schema_ref'] == ref:
                found.append(obj)
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)

    walk(schema)
    assert len(found) == 1
    return found[0]


def test_inlinable_reference_identity() -> None:
    def_ref = cs.definition_reference_schema('a')
    schema = cs.list_schema(def_ref)
    refs, deferred = assert_same(schema, {'a': cs.int_schema(ref='a')})
    assert refs['a'] is def_ref
    assert deferred == []


def test_shared_schema_objects_are_not_inlined() -> None:
    # the same schema object reachable twice: references inside can't be inlined
    inner = cs.list_schema(cs.definition_reference_schema('a'))
    schema = cs.tuple_schema([inner, inner])
    refs, _ = assert_same(schema, {'a': cs.int_schema(ref='a')})
    assert refs == {'a': None}


@pytest.mark.parametrize(
    'schema,definitions',
    [
        (cs.definition_reference_schema('missing'), {}),
        (cs.list_schema(cs.definition_reference_schema('missing')), {'other': cs.int_schema()}),
    ],
)
def test_missing_definition_falls_back(schema: Any, definitions: dict[str, Any]) -> None:
    assert rust_gather(schema, definitions) is None
    with pytest.raises(MissingDefinitionError):
        python_gather(schema, definitions)
    with pytest.raises(MissingDefinitionError):
        _schema_gather.gather_schemas_for_cleaning(schema, definitions)


@pytest.mark.parametrize(
    'schema',
    [
        [],
        {'no_type': True},
        {'type': 123},
        {'type': 'definitions', 'schema': cs.int_schema(), 'definitions': iter([])},
        {'type': 'model-fields', 'fields': []},
        {'type': 'lax-or-strict', 'lax_schema': cs.int_schema()},
    ],
)
def test_unexpected_structures_fall_back(schema: Any) -> None:
    assert rust_gather(schema, {}) is None


def test_gather_result_shape() -> None:
    def_ref = cs.definition_reference_schema('a')
    deferred = disc(cs.str_schema())
    result = _schema_gather.gather_schemas_for_cleaning(
        cs.tuple_schema([def_ref, deferred]), {'a': cs.int_schema(ref='a')}
    )
    assert result['collected_references'] == {'a': def_ref}
    assert result['collected_references']['a'] is def_ref
    assert len(result['deferred_discriminator_schemas']) == 1
    assert result['deferred_discriminator_schemas'][0] is deferred


@pytest.mark.parametrize('container_type', [frozenset, set, list, tuple, lambda ids=(): dict.fromkeys(ids)])
def test_leaf_schema_ids(container_type: Any) -> None:
    # 'leaf' contains a reference to a missing definition and a deferred discriminator,
    # but is not traversed as it is marked as a leaf:
    leaf = cs.list_schema(cs.definition_reference_schema('missing'), metadata=disc({})['metadata'], ref='leaf')
    other = cs.list_schema(cs.definition_reference_schema('b'), ref='other')
    definitions = {'leaf': leaf, 'other': other, 'b': cs.int_schema(ref='b')}
    schema = cs.tuple_schema([cs.definition_reference_schema('leaf'), cs.definition_reference_schema('other')])

    refs, deferred = assert_same(schema, definitions, container_type({id(leaf)}))
    assert list(refs) == ['leaf', 'other', 'b']
    assert deferred == []

    assert rust_gather(schema, definitions) is None
    assert rust_gather(schema, definitions, container_type()) is None
    with pytest.raises(MissingDefinitionError):
        _schema_gather.gather_schemas_for_cleaning(schema, definitions)
    result = _schema_gather.gather_schemas_for_cleaning(schema, definitions, leaf_schema_ids=container_type({id(leaf)}))
    assert list(result['collected_references']) == ['leaf', 'other', 'b']
