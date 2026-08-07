"""The `__pydantic_core_schema__` of a complete class is only skipped during the schema cleaning of later classes
(finalized leaf schema, see `_Definitions._finalized_leaf_schemas`) as long as it was never handed out mutably
through `GetCoreSchemaHandler.resolve_ref_schema()`: arbitrary code may then persist `'definition-ref'` schemas
inside it, which later schema generations must gather like for any other schema.
"""

from typing import Annotated, Any

import pytest
from pydantic_core import core_schema

import pydantic
from pydantic import BaseModel, GetCoreSchemaHandler, PydanticUserError, TypeAdapter
from pydantic._internal import _generate_schema


def test_definition_ref_persisted_into_complete_model_schema_other_model() -> None:
    class Other(BaseModel):
        y: int = 0

    class A(BaseModel):
        x: int = 1

    class AddSer:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            schema = handler(source)
            inner = handler.resolve_ref_schema(schema)
            inner['serialization'] = core_schema.plain_serializer_function_ser_schema(
                lambda v: Other(), return_schema=handler.generate_schema(Other)
            )
            return schema

    class B(BaseModel):
        a: Annotated[A, AddSer]
        o: Other  # `Other` referenced twice: kept as a definition, the reference persists inside A's own schema

    assert B.__pydantic_core_schema__['type'] == 'definitions'
    assert A.__pydantic_core_schema__['serialization']['return_schema']['type'] == 'definition-ref'

    # A later class referencing both builds and works:
    class C1(BaseModel):
        o: Other
        a: A

    assert C1.__pydantic_complete__
    assert C1.__pydantic_core_schema__['type'] == 'definitions'
    assert C1(o={'y': 1}, a={'x': 2}).model_dump() == {'o': {'y': 1}, 'a': {'y': 0}}

    # A later class referencing only A can't resolve `Other`: mocked, error deferred to instantiation.
    class C2(BaseModel):
        a: A

    assert not C2.__pydantic_complete__
    with pytest.raises(PydanticUserError, match='`C2` is not fully defined'):
        C2(a={'x': 1})

    with pytest.raises(PydanticUserError, match='is not fully defined'):
        TypeAdapter(list[A]).validate_python([{'x': 1}])
    ta = TypeAdapter(tuple[A, Other])
    assert ta.core_schema['type'] == 'definitions'
    assert ta.validate_python(({'x': 1}, {'y': 2})) == (A(x=1), Other(y=2))
    ta = TypeAdapter(dict[str, tuple[Other, A]])
    assert ta.validate_python({'k': ({'y': 2}, {'x': 1})}) == {'k': (Other(y=2), A(x=1))}


def test_definition_ref_persisted_into_complete_dataclass_schema() -> None:
    @pydantic.dataclasses.dataclass
    class DA:
        x: int = 1

    class AddSerD:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            schema = handler(source)
            inner = handler.resolve_ref_schema(schema)
            inner['serialization'] = core_schema.wrap_serializer_function_ser_schema(
                lambda v, h: h(v), schema=handler.generate_schema(list[DA])
            )
            return schema

    class BD(BaseModel):
        d: Annotated[DA, AddSerD]

    assert BD.__pydantic_complete__

    class CD(BaseModel):
        d: DA

    assert CD.__pydantic_complete__
    assert CD.__pydantic_core_schema__['type'] == 'definitions'
    assert CD(d=DA(x=2)).d.x == 2


def test_self_definition_ref_persisted_into_complete_model_schema() -> None:
    class A(BaseModel):
        x: int = 1

    class AddSer:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            schema = handler(source)
            inner = handler.resolve_ref_schema(schema)
            inner['serialization'] = core_schema.wrap_serializer_function_ser_schema(
                lambda v, h: v.model_dump() if isinstance(v, A) else h(v), schema=handler.generate_schema(list[A])
            )
            return schema

    class B(BaseModel):
        a: Annotated[A, AddSer]

    assert B.__pydantic_core_schema__['type'] == 'definitions'
    assert 'serialization' in A.__pydantic_core_schema__

    class C(BaseModel):
        a: A

    assert C.__pydantic_complete__
    assert C.__pydantic_core_schema__['type'] == 'definitions'
    assert C(a={'x': 3}).model_dump() == {'a': {'x': 3}}
    ta = TypeAdapter(A)
    assert ta.core_schema['type'] == 'model'
    assert ta.dump_python(A(x=5)) == {'x': 5}


def test_untouched_complete_schemas_are_still_leaves() -> None:
    class Leaf(BaseModel):
        v: int = 0

    class UsesLeaf(BaseModel):
        leaf: Leaf

    gen = _generate_schema.GenerateSchema(_generate_schema.ConfigWrapper(None))  # type: ignore[arg-type]
    gen.generate_schema(Leaf)
    assert id(Leaf.__pydantic_core_schema__) in gen.defs._finalized_leaf_schemas

    class Expose:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return handler.resolve_ref_schema(handler(source))

    class Exposes(BaseModel):
        leaf: Annotated[Leaf, Expose]

    assert Exposes(leaf={'v': 1}).leaf.v == 1
    gen = _generate_schema.GenerateSchema(_generate_schema.ConfigWrapper(None))  # type: ignore[arg-type]
    gen.generate_schema(Leaf)
    assert id(Leaf.__pydantic_core_schema__) not in gen.defs._finalized_leaf_schemas
