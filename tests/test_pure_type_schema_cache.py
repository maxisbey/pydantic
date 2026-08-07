"""Tests for the process-wide cache of core schemas of pure annotations (`_generate_schema._pure_type_key()`)."""

import enum
import warnings
from collections import defaultdict
from typing import Annotated, Any, Literal, Optional, TypeVar

import pytest

from pydantic import BaseModel, ConfigDict, PlainSerializer, Strict, TypeAdapter
from pydantic._internal._config import ConfigWrapper
from pydantic._internal._generate_schema import _NOT_PURE, GenerateSchema, _pure_type_key
from pydantic.warnings import PydanticDeprecatedSince20


def field_schema(model: type[BaseModel], name: str = 'x') -> dict[str, Any]:
    return model.__pydantic_core_schema__['schema']['fields'][name]['schema']


def test_key_preserves_union_and_literal_order() -> None:
    assert _pure_type_key(int | str) != _pure_type_key(str | int)
    assert _pure_type_key(Literal['a', 'b']) != _pure_type_key(Literal['b', 'a'])
    assert _pure_type_key(Literal[1]) != _pure_type_key(Literal[True])
    assert _pure_type_key(dict[str, Any] | None) == _pure_type_key(dict[str, Any] | None)


def test_key_ineligible_types() -> None:
    class Model(BaseModel):
        pass

    class E(enum.Enum):
        a = 1

    assert _pure_type_key(Model) is _NOT_PURE
    assert _pure_type_key(list[Model]) is _NOT_PURE
    assert _pure_type_key(list['Model']) is _NOT_PURE
    assert _pure_type_key(Literal[E.a]) is _NOT_PURE
    assert _pure_type_key(Annotated[int, Strict()]) is _NOT_PURE
    assert _pure_type_key({'type': 'int'}) is _NOT_PURE


def test_union_order() -> None:
    class M1(BaseModel):
        x: int | str

    class M2(BaseModel):
        x: str | int

    assert [c['type'] for c in field_schema(M1)['choices']] == ['int', 'str']
    assert [c['type'] for c in field_schema(M2)['choices']] == ['str', 'int']


def test_literal_int_and_bool() -> None:
    class L1(BaseModel):
        x: Literal[1]

    class L2(BaseModel):
        x: Literal[True]

    assert type(field_schema(L1)['expected'][0]) is int
    assert type(field_schema(L2)['expected'][0]) is bool


def test_json_encoders_apply_to_nested_cached_types() -> None:
    class J1(BaseModel):
        x: list[int]

    with pytest.warns(PydanticDeprecatedSince20):

        class J2(BaseModel):
            model_config = ConfigDict(json_encoders={int: str})
            x: list[int]

    class J3(BaseModel):
        x: list[int]

    assert 'serialization' not in field_schema(J1)['items_schema']
    assert field_schema(J2)['items_schema']['serialization']['type'] == 'function-plain'
    assert 'serialization' not in field_schema(J3)['items_schema']
    assert J2(x=[1]).model_dump_json() == '{"x":["1"]}'
    assert J3(x=[1]).model_dump_json() == '{"x":[1]}'


def test_cached_schemas_are_isolated_from_mutations() -> None:
    class S1(BaseModel):
        x: Annotated[int | None, PlainSerializer(lambda v: 'S', return_type=str)]

    class S2(BaseModel):
        x: int | None

    class S3(BaseModel):
        x: Annotated[int | None, Strict()]

    class S4(BaseModel):
        x: int | None

    assert 'serialization' in field_schema(S1)
    assert 'serialization' not in field_schema(S2)
    assert field_schema(S3)['schema']['strict'] is True
    assert 'strict' not in field_schema(S4)['schema']
    assert field_schema(S2) == field_schema(S4)
    assert field_schema(S2) is not field_schema(S4)
    assert field_schema(S2)['schema'] is not field_schema(S4)['schema']


def test_enum_literal_respects_config() -> None:
    class E(enum.Enum):
        a = 1

    class M1(BaseModel):
        x: Literal[E.a]

    class M2(BaseModel):
        model_config = ConfigDict(use_enum_values=True)
        x: Literal[E.a]

    assert field_schema(M1)['type'] == 'literal'
    assert field_schema(M2)['type'] == 'function-after'


def test_typevar_identity() -> None:
    T = TypeVar('T', bound=int)
    U = TypeVar('U', bound=str)

    class G1(BaseModel):
        x: list[T]  # type: ignore

    class G2(BaseModel):
        x: list[U]  # type: ignore

    assert field_schema(G1)['items_schema']['type'] == 'int'
    assert field_schema(G2)['items_schema']['type'] == 'str'


def test_type_adapters_and_defaultdict() -> None:
    assert TypeAdapter(dict[str, int] | None).validate_python({'a': '1'}) == {'a': 1}
    assert TypeAdapter(dict[str, int] | None).json_schema() == TypeAdapter(Optional[dict[str, int]]).json_schema()  # noqa: UP045
    assert TypeAdapter(defaultdict[str, int]).validate_python({'a': 1})['zz'] == 0
    assert TypeAdapter(defaultdict[str, list[int]]).validate_python({'a': [1]})['zz'] == []


def test_generate_schema_subclass_bypasses_cache() -> None:
    assert GenerateSchema(ConfigWrapper(None)).generate_schema(int | None)['type'] == 'nullable'

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        class MyGenerateSchema(GenerateSchema):
            def _union_schema(self, union_type: Any) -> Any:
                return {'type': 'any'}

    assert MyGenerateSchema(ConfigWrapper(None)).generate_schema(int | None) == {'type': 'any'}
    assert GenerateSchema(ConfigWrapper(None)).generate_schema(int | None)['type'] == 'nullable'
