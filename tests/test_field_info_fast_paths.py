"""Tests for the `FieldInfo` creation fast paths (`from_annotation()`/`from_annotated_attribute()` templates,
`Field()` assignments), the memoized alias generators and related model construction shortcuts.
"""

import dataclasses
import re
from typing import Annotated, Any, ClassVar, Final, List, Literal, Optional, TypeVar, Union, get_args  # noqa: UP035

import pytest
from typing_inspection.introspection import AnnotationSource

import pydantic.fields as fields_module
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, field_validator
from pydantic.alias_generators import to_camel, to_pascal, to_snake
from pydantic.fields import FieldInfo
from pydantic.warnings import PydanticDeprecatedSince20


def _state(field_info: FieldInfo) -> dict[str, Any]:
    state = {slot: getattr(field_info, slot) for slot in FieldInfo.__slots__}
    # Constraint metadata objects (e.g. `Ge(1)`) compare by value, general metadata by identity:
    state['metadata'] = repr(state['metadata'])
    state['_attributes_set_order'] = list(field_info._attributes_set)
    return state


def _general_path(func, *args):
    """Call `func` with the `FieldInfo` creation fast paths disabled."""
    orig = fields_module._is_simple_type_expression, fields_module._from_simply_annotated_field
    fields_module._is_simple_type_expression = lambda annotation: False
    fields_module._from_simply_annotated_field = lambda annotation, *default: None
    try:
        return func(*args)
    finally:
        fields_module._is_simple_type_expression, fields_module._from_simply_annotated_field = orig


T = TypeVar('T')

ANNOTATIONS = [
    int,
    str,
    Any,
    int | None,
    list[int],
    List[int],  # noqa: UP006
    dict[str, Any] | None,
    Optional[str],  # noqa: UP045
    Union[int, str],  # noqa: UP007
    Literal['a', 'b'],
    T,
    'ForwardReferenced',
    Annotated[int | None, Field(alias='intAlias', description='d')],
    Annotated[Literal['x'], Field(title='t', ge=0)],
    Annotated[int, Field(default=3)],
    Annotated[int, Field(alias='a'), Field(title='t')],
    Annotated[int, 'arbitrary'],
    Final[int],
]


@pytest.mark.parametrize('annotation', ANNOTATIONS, ids=repr)
def test_from_annotation_fast_path_equivalent(annotation: Any) -> None:
    fast = FieldInfo.from_annotation(annotation, _source=AnnotationSource.CLASS)
    general = _general_path(lambda: FieldInfo.from_annotation(annotation, _source=AnnotationSource.CLASS))
    assert _state(fast) == _state(general)
    if fields_module._is_simple_type_expression(annotation):
        assert fast.annotation is annotation
        assert fast._attributes_set == {'annotation': annotation}


DEFAULT_FACTORIES = {
    'none': lambda: None,
    'int': lambda: 1000,
    'str': lambda: 'x',
    'list': lambda: [1, 2],
    'dict': lambda: {'a': 1},
    'field_alias': lambda: Field(alias='_meta', default=None),
    'field_default_factory': lambda: Field(default_factory=list, description='d'),
    'field_empty': lambda: Field(),
    'field_js_extra': lambda: Field(1, title='t', json_schema_extra={'a': 1}),
    'field_constraint': lambda: Field(2, ge=1),
    'field_info_annotation': lambda: FieldInfo(annotation=int, default=2),
    'dataclass_field': lambda: dataclasses.field(default=3),
}


@pytest.mark.parametrize('annotation', ANNOTATIONS, ids=repr)
@pytest.mark.parametrize('make_default', list(DEFAULT_FACTORIES.values()), ids=list(DEFAULT_FACTORIES))
def test_from_annotated_attribute_fast_paths_equivalent(annotation: Any, make_default: Any) -> None:
    default_fast, default_general = make_default(), make_default()
    try:
        general = _general_path(
            lambda: FieldInfo.from_annotated_attribute(annotation, default_general, _source=AnnotationSource.CLASS)
        )
    except Exception as e:
        with pytest.raises(type(e), match=re.escape(str(e))):
            FieldInfo.from_annotated_attribute(annotation, default_fast, _source=AnnotationSource.CLASS)
        return
    fast = FieldInfo.from_annotated_attribute(annotation, default_fast, _source=AnnotationSource.CLASS)
    fast_state, general_state = _state(fast), _state(general)
    if isinstance(default_fast, (FieldInfo, dataclasses.Field)):
        assert fast_state == general_state
    else:
        assert fast.default is default_fast
        assert general.default is default_general
        fast_state.pop('default'), general_state.pop('default')
        fast_state['_attributes_set'].pop('default'), general_state['_attributes_set'].pop('default')
        assert fast_state == general_state
    if fields_module._is_simple_type_expression(annotation):
        assert fast.annotation is annotation


def test_ellipsis_and_qualifiers_use_general_path() -> None:
    required = FieldInfo.from_annotated_attribute(int, ..., _source=AnnotationSource.CLASS)
    assert required.is_required()
    assert 'default' not in required._attributes_set

    final = FieldInfo.from_annotation(Final[int], _source=AnnotationSource.CLASS)  # noqa: UP006
    assert final.frozen is True
    assert 'final' in final._qualifiers

    classvar = FieldInfo.from_annotation(ClassVar[int], _source=AnnotationSource.CLASS)
    assert 'class_var' in classvar._qualifiers

    annotated = FieldInfo.from_annotated_attribute(Annotated[int, Field(gt=1)], 3, _source=AnnotationSource.CLASS)
    assert repr(annotated.metadata) == '[Gt(gt=1)]'
    assert annotated.default == 3

    init_var = FieldInfo.from_annotation(dataclasses.InitVar[int], _source=AnnotationSource.DATACLASS)
    assert 'init_var' in init_var._qualifiers


def test_field_infos_of_models_are_independent() -> None:
    class A(BaseModel):
        v: int | None = None
        w: str

    class B(BaseModel):
        v: int | None = None
        w: str

    assert A.model_fields['v'] is not B.model_fields['v']
    assert A.model_fields['v'].metadata is not B.model_fields['v'].metadata
    assert A.model_fields['v']._attributes_set is not B.model_fields['v']._attributes_set
    A.model_fields['v'].description = 'mutated'
    A.model_fields['w'].metadata.append('x')
    assert B.model_fields['v'].description is None
    assert B.model_fields['w'].metadata == []

    class C(BaseModel):
        v: int | None = None
        w: str

    assert C.model_fields['v'].description is None
    assert C.model_fields['w'].metadata == []


def test_annotation_and_default_objects_preserved() -> None:
    default = 10**6

    class A(BaseModel):
        v: Union[int, str] = 1  # noqa: UP007
        w: Optional[str] = None  # noqa: UP045
        x: int = default

    class B(BaseModel):
        v: Union[str, int] = 1  # noqa: UP007
        w: str | None = None
        x: int = int('1000000')

    assert get_args(A.model_fields['v'].annotation) == (int, str)
    assert get_args(B.model_fields['v'].annotation) == (str, int)
    assert A.model_fields['w'].annotation == Optional[str]  # noqa: UP045
    assert A.model_fields['x'].default is default
    assert A().x is default
    assert B.model_fields['x'].default == default
    assert B.model_fields['x'].default is not default
    assert B().x is B.model_fields['x'].default


def test_field_assignment_fast_path() -> None:
    class Model(BaseModel):
        model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

        meta_data: dict[str, Any] | None = Field(alias='_meta', default=None)
        next_cursor: str | None = Field(default=None, description='cursor')
        count: int = Field(2, ge=1)

    assert Model.model_fields['meta_data'].alias == '_meta'
    assert Model.model_fields['meta_data'].alias_priority == 2
    assert Model.model_fields['next_cursor'].alias == 'nextCursor'
    assert Model.model_fields['next_cursor'].description == 'cursor'
    assert repr(Model.model_fields['count'].metadata) == '[Ge(ge=1)]'
    assert Model.model_validate({'_meta': {'a': 1}, 'nextCursor': 'c', 'count': 3}).model_dump(by_alias=True) == {
        '_meta': {'a': 1},
        'nextCursor': 'c',
        'count': 3,
    }
    # An explicit (non `Field()`) `FieldInfo` with an annotation set is overridden by the actual annotation:
    field_info = FieldInfo.from_annotated_attribute(str, FieldInfo(annotation=int, default='a'))
    assert field_info.annotation is str
    assert list(field_info._attributes_set) == ['annotation', 'default']


def test_annotated_field_shapes() -> None:
    class Model(BaseModel):
        mime_type: Annotated[str | None, Field(alias='mimeType')] = None
        values: Annotated[list[str], Field(max_length=2)]
        kind: Literal['a', 'b'] = 'a'
        prio: Annotated[float | None, Field(alias='costPriority', ge=0.0, le=1.0)] = None
        overridden: Annotated[int, Field(default=3, description='d')] = 4

    fields = Model.model_fields
    assert fields['mime_type'].alias == 'mimeType' and fields['mime_type'].default is None
    assert fields['mime_type'].annotation == str | None
    assert repr(fields['values'].metadata) == '[MaxLen(max_length=2)]' and fields['values'].is_required()
    assert fields['kind'].annotation == Literal['a', 'b']
    assert repr(fields['prio'].metadata) == '[Ge(ge=0.0), Le(le=1.0)]'
    assert fields['overridden'].default == 4 and fields['overridden'].description == 'd'
    assert Model(mimeType='x', values=['1'], costPriority=0.5).model_dump(by_alias=True) == {
        'mimeType': 'x',
        'values': ['1'],
        'kind': 'a',
        'costPriority': 0.5,
        'overridden': 4,
    }
    with pytest.raises(ValidationError):
        Model(values=['1', '2', '3'])


def test_model_fields_mutation_reflected_on_rebuild() -> None:
    class Model(BaseModel):
        a: int = 1
        b: str | None = None

    Model.model_fields['a'].serialization_alias = 'A'
    Model.model_fields['b'].default = 'x'
    Model.model_rebuild(force=True)
    assert Model(a=2).model_dump(by_alias=True) == {'A': 2, 'b': 'x'}


def test_inherited_field_validator_in_subclass() -> None:
    class Parent(BaseModel):
        v: int = 1

    class Child(Parent):
        @field_validator('v')
        @classmethod
        def double(cls, value: int) -> int:
            return value * 2

    assert Parent(v=2).v == 2
    assert Child(v=2).v == 4


def test_generators_docstrings_and_json_schema_extra() -> None:
    def js_extra(schema: dict[str, Any]) -> None:
        schema['x-extra'] = True

    class Model(BaseModel):
        model_config = ConfigDict(
            alias_generator=to_camel,
            field_title_generator=lambda name, info: f'T:{name}',
            use_attribute_docstrings=True,
        )

        some_field: int | None = None
        """Doc of some_field."""
        other_field: str = Field('a', json_schema_extra=js_extra)

    props = Model.model_json_schema()['properties']
    assert props['someField']['title'] == 'T:some_field'
    assert props['someField']['description'] == 'Doc of some_field.'
    assert props['otherField']['x-extra'] is True


def test_memoized_alias_generators() -> None:
    from pydantic import alias_generators

    class MyStr(str):
        def title(self) -> str:  # changes what `to_pascal()` produces
            return 'A_B'

    assert to_camel('snake_case_name') == 'snakeCaseName'
    assert to_camel('snake_case_name') == 'snakeCaseName'
    assert to_pascal('snake_case_name') == 'SnakeCaseName'
    # `str` subclasses aren't memoized (nor served memoized results):
    assert to_pascal(MyStr('snake_case_name')) == 'AB'
    assert to_pascal('snake_case_name') == 'SnakeCaseName'
    pascal_misses = alias_generators._to_pascal.cache_info().misses
    assert to_pascal(MyStr('other_name')) == 'AB'
    # (the cached implementation wasn't involved:)
    assert alias_generators._to_pascal.cache_info().misses == pascal_misses
    assert to_snake(MyStr('someName')) == 'some_name'
    assert to_snake('someName') == 'some_name'
    assert to_snake('someName') == 'some_name'

    for i in range(alias_generators._CACHE_SIZE + 10):
        assert to_camel(f'field_number_{i}') == f'fieldNumber{i}'
    assert alias_generators._is_camel.cache_info().currsize <= alias_generators._CACHE_SIZE
    assert alias_generators._uncapitalize.cache_info().currsize <= alias_generators._CACHE_SIZE
    assert alias_generators._to_pascal.cache_info().currsize <= alias_generators._CACHE_SIZE


def test_memoized_to_camel_keeps_to_pascal_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import alias_generators

    # An already camelCase input is returned as is (the very object):
    already = ''.join(['already', 'Camel'])
    assert to_camel(already) is already
    assert to_camel(''.join(['already', 'Camel'])) is not already
    # `to_camel()` goes through the module-level `to_pascal()`, whatever it currently is, without stale results:
    assert to_camel('foo_bar') == 'fooBar'
    original = alias_generators.to_pascal
    monkeypatch.setattr(alias_generators, 'to_pascal', lambda s: 'X' + original(s))
    assert to_camel('foo_bar') == 'xFooBar'
    assert to_camel('new_name') == 'xNewName'
    monkeypatch.undo()
    assert to_camel('foo_bar') == 'fooBar'
    assert to_camel('new_name') == 'newName'


def test_plain_default_values_and_ignored_types() -> None:
    class Model(BaseModel):
        model_config = ConfigDict(ignored_types=(str,))

        x: str = 'a'
        y: int = 1
        z = 'not a field'

    assert list(Model.model_fields) == ['x', 'y']
    assert Model().x == 'a'
    assert Model.z == 'not a field'

    with pytest.raises(NameError, match='Fields must not use names with leading underscores'):

        class Invalid(BaseModel):
            _x: int = Field(default=1)


def test_json_encoders_config_stack() -> None:
    @dataclasses.dataclass
    class Plain:
        a: int

    @dataclasses.dataclass
    class OwnConfig:
        __pydantic_config__ = ConfigDict(str_max_length=10)
        a: int

    with pytest.warns(PydanticDeprecatedSince20):

        class Outer(BaseModel):
            model_config = ConfigDict(json_encoders={int: lambda v: f'<{v}>'})
            x: int
            p: Plain
            o: OwnConfig
            l: list[int]  # noqa: E741
            y: int

    assert (
        Outer(x=1, p=Plain(2), o=OwnConfig(3), l=[4], y=5).model_dump_json()
        == '{"x":"<1>","p":{"a":"<2>"},"o":{"a":3},"l":["<4>"],"y":"<5>"}'
    )


def test_create_model_with_final_field_info_reuse() -> None:
    class Model(BaseModel):
        a: int | None = Field(default=None, alias='A')

    field_info = Model.model_fields['a']
    field_info.default = 1
    Partial = create_model('Partial', a=(Annotated[int | None, field_info], ...))  # pyright: ignore
    Derived = create_model('Derived', a=(int | None, field_info))
    assert Partial.model_fields['a'].alias == 'A'
    assert Derived.model_fields['a'].default == 1
    assert Derived.model_fields['a'].alias == 'A'


def test_annotated_field_with_non_list_metadata() -> None:
    """A `Field()` whose `metadata` was replaced by another iterable (e.g. a tuple) still merges into the
    final field like the general `_construct()` path does (which extends a fresh list with it).
    """
    from annotated_types import Gt

    from pydantic import TypeAdapter

    fi = Field()
    fi.metadata = (Gt(5),)  # type: ignore[assignment]
    assert fi.metadata == (Gt(5),)

    class Model(BaseModel):
        x: Annotated[int, fi]
        y: Annotated[int, fi] = 10

    assert Model.model_fields['x'].metadata == [Gt(5)]
    assert Model.model_fields['y'].metadata == [Gt(5)]
    with pytest.raises(ValidationError):
        Model(x=1)
    assert Model(x=6).x == 6
    with pytest.raises(ValidationError):
        TypeAdapter(Annotated[int, fi]).validate_python(1)
    # the original object is left untouched:
    assert fi.metadata == (Gt(5),)
