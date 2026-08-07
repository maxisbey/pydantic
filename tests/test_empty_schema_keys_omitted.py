"""Empty per-field `metadata` dicts and empty `computed_fields` lists are omitted from generated core schemas."""

import dataclasses

from typing_extensions import TypedDict

from pydantic import BaseModel, Field, TypeAdapter, computed_field
from pydantic.dataclasses import dataclass as pydantic_dataclass


class Plain(BaseModel):
    a: int
    b: str = 'x'


class WithExtras(BaseModel):
    a: int = Field(json_schema_extra={'k': 'v'})

    @computed_field
    @property
    def double(self) -> int:
        return self.a * 2


def test_model_field_keys_omitted_when_empty():
    schema = Plain.__pydantic_core_schema__
    assert schema['type'] == 'model'
    fields_schema = schema['schema']
    assert fields_schema['type'] == 'model-fields'
    assert 'computed_fields' not in fields_schema
    for field in fields_schema['fields'].values():
        assert 'metadata' not in field
    assert Plain(a=1).model_dump() == {'a': 1, 'b': 'x'}
    assert Plain.model_json_schema()['required'] == ['a']


def test_model_field_keys_present_when_used():
    fields_schema = WithExtras.__pydantic_core_schema__['schema']
    assert [c['property_name'] for c in fields_schema['computed_fields']] == ['double']
    assert fields_schema['fields']['a']['metadata'] == {'pydantic_js_extra': {'k': 'v'}}
    assert WithExtras(a=2).model_dump() == {'a': 2, 'double': 4}
    assert WithExtras.model_json_schema()['properties']['a']['k'] == 'v'
    assert 'double' in WithExtras.model_json_schema(mode='serialization')['properties']


def test_typed_dict_and_dataclass_keys_omitted_when_empty():
    class TD(TypedDict):
        a: int

    td_schema = TypeAdapter(TD).core_schema
    assert td_schema['type'] == 'typed-dict'
    assert 'computed_fields' not in td_schema
    assert 'metadata' not in td_schema['fields']['a']

    @pydantic_dataclass
    class DC:
        a: int

    dc_schema = DC.__pydantic_core_schema__
    assert dc_schema['type'] == 'dataclass'
    args_schema = dc_schema['schema']
    assert args_schema['type'] == 'dataclass-args'
    assert 'computed_fields' not in args_schema
    assert 'metadata' not in args_schema['fields'][0]
    assert dataclasses.asdict(DC(a=1)) == {'a': 1}

    @dataclasses.dataclass
    class StdDC:
        a: int = 0

    assert TypeAdapter(StdDC).validate_python({'a': 3}).a == 3
