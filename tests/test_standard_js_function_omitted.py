"""The standard `BaseModel.__get_pydantic_json_schema__` isn't attached to the schema metadata of standard models;
overrides (own or inherited), `__modify_schema__` errors and custom metaclasses keep the previous behavior."""

from typing import Any

import pytest

from pydantic import BaseModel, ConfigDict, RootModel, TypeAdapter
from pydantic._internal._model_construction import ModelMetaclass
from pydantic.errors import PydanticUserError
from pydantic.json_schema import GenerateJsonSchema, model_json_schema


class Plain(BaseModel):
    a: int


class Refs(BaseModel):
    p: Plain
    ps: list[Plain]
    maybe: Plain | None = None


class Custom(BaseModel):
    a: int

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        json_schema = handler(core_schema)
        json_schema = handler.resolve_ref_schema(json_schema)
        json_schema['examples'] = [{'a': 1}]
        return json_schema


class InheritsCustom(Custom):
    b: str = 'x'


def _js_functions(cls: type[BaseModel]) -> list[Any]:
    return cls.__pydantic_core_schema__.get('metadata', {}).get('pydantic_js_functions', [])


def test_standard_models_have_no_js_function_metadata():
    assert _js_functions(Plain) == []
    assert _js_functions(Refs) == []
    # nested references don't get it either (`Plain` is used more than once, so it is kept as a definition):
    schema = Refs.__pydantic_core_schema__
    assert schema['type'] == 'definitions'
    for definition in schema['definitions']:
        assert 'metadata' not in definition

    class Once(BaseModel):
        p: Plain

    assert 'metadata' not in Once.__pydantic_core_schema__['schema']['fields']['p']['schema']


def test_json_schema_unchanged():
    assert Plain.model_json_schema() == {
        'properties': {'a': {'title': 'A', 'type': 'integer'}},
        'required': ['a'],
        'title': 'Plain',
        'type': 'object',
    }
    assert Refs.model_json_schema() == {
        '$defs': {
            'Plain': {
                'properties': {'a': {'title': 'A', 'type': 'integer'}},
                'required': ['a'],
                'title': 'Plain',
                'type': 'object',
            }
        },
        'properties': {
            'p': {'$ref': '#/$defs/Plain'},
            'ps': {'items': {'$ref': '#/$defs/Plain'}, 'title': 'Ps', 'type': 'array'},
            'maybe': {'anyOf': [{'$ref': '#/$defs/Plain'}, {'type': 'null'}], 'default': None},
        },
        'required': ['p', 'ps'],
        'title': 'Refs',
        'type': 'object',
    }
    assert TypeAdapter(list[Plain]).json_schema() == {
        '$defs': {
            'Plain': {
                'properties': {'a': {'title': 'A', 'type': 'integer'}},
                'required': ['a'],
                'title': 'Plain',
                'type': 'object',
            }
        },
        'items': {'$ref': '#/$defs/Plain'},
        'type': 'array',
    }

    class R(RootModel[Plain]):
        pass

    assert R.model_json_schema() == {
        '$defs': {
            'Plain': {
                'properties': {'a': {'title': 'A', 'type': 'integer'}},
                'required': ['a'],
                'title': 'Plain',
                'type': 'object',
            }
        },
        '$ref': '#/$defs/Plain',
        'title': 'R',
    }

    class WithExtra(BaseModel):
        model_config = ConfigDict(json_schema_extra={'examples': [{'a': 1}]}, title='T')
        a: int = 1

    assert WithExtra.model_json_schema() == {
        'examples': [{'a': 1}],
        'properties': {'a': {'default': 1, 'title': 'A', 'type': 'integer'}},
        'title': 'T',
        'type': 'object',
    }


def test_overrides_still_attached_and_applied():
    (own,) = _js_functions(Custom)
    assert own.__func__ is Custom.__dict__['__get_pydantic_json_schema__'].__func__
    (inherited,) = _js_functions(InheritsCustom)
    assert inherited.__self__ is InheritsCustom
    assert Custom.model_json_schema()['examples'] == [{'a': 1}]
    assert InheritsCustom.model_json_schema()['examples'] == [{'a': 1}]

    class UsesCustom(BaseModel):
        c: Custom

    assert UsesCustom.model_json_schema()['$defs']['Custom']['examples'] == [{'a': 1}]


def test_custom_metaclass_keeps_previous_behavior():
    class Meta(ModelMetaclass):
        pass

    class WithMeta(BaseModel, metaclass=Meta):
        a: int

    (func,) = _js_functions(WithMeta)
    assert func.__func__ is BaseModel.__dict__['__get_pydantic_json_schema__'].__func__
    assert WithMeta.model_json_schema() == model_json_schema(Plain) | {'title': 'WithMeta'}


def test_modify_schema_still_rejected():
    with pytest.raises(PydanticUserError, match='`__modify_schema__` method is not supported'):

        class Old(BaseModel):
            a: int

            @classmethod
            def __modify_schema__(cls, field_schema):
                pass


def test_custom_generate_json_schema_subclass():
    seen: list[str] = []

    class MyGen(GenerateJsonSchema):
        def model_schema(self, schema):
            seen.append(schema['cls'].__name__)
            return super().model_schema(schema)

    assert Refs.model_json_schema(schema_generator=MyGen)['title'] == 'Refs'
    assert seen == ['Plain', 'Refs']
