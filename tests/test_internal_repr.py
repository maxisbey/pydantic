# ruff: noqa: UP006, UP007, UP045, F821
"""The `display_as_type()` helper has fast paths for classes and the common generic aliases/unions.

These tests check that they give exactly the same result as the generic logic (kept below as a reference).
"""

import collections.abc
import re
import types
import typing
from typing import (  # noqa: UP035
    Annotated,
    Any,
    Callable,
    ClassVar,
    Dict,
    Final,
    ForwardRef,
    FrozenSet,
    Generic,
    List,
    Literal,
    NamedTuple,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import pytest
import typing_extensions
from typing_extensions import ParamSpec, TypeAliasType, TypedDict, TypeVarTuple, Unpack
from typing_inspection import typing_objects
from typing_inspection.introspection import is_union_origin

from pydantic import BaseModel, Field
from pydantic._internal import _repr, _typing_extra
from pydantic.fields import FieldInfo

T = TypeVar('T')
P = ParamSpec('P')
Ts = TypeVarTuple('Ts')
MyAlias = TypeAliasType('MyAlias', int)


class Model(BaseModel):
    pass


class GenModel(BaseModel, Generic[T]):
    x: T


class Repr(_repr.Representation):
    pass


class NT(NamedTuple):
    a: int


class TD(TypedDict):
    a: int


def a_function():
    pass


_SENTINEL = object()


def reference_display_as_type(obj: Any) -> str:
    """The implementation without any fast path."""
    if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType)):
        return obj.__name__
    elif obj is ...:
        return '...'
    elif isinstance(obj, _repr.Representation):
        return repr(obj)
    elif isinstance(obj, ForwardRef) or typing_objects.is_typealiastype(obj):
        return str(obj)

    if not isinstance(obj, (_typing_extra.typing_base, _typing_extra.WithArgsTypes, type)):
        obj = obj.__class__

    origin = typing_extensions.get_origin(obj)
    if is_union_origin(origin):
        args = ', '.join(map(reference_display_as_type, typing_extensions.get_args(obj)))
        return f'Union[{args}]'
    elif isinstance(obj, _typing_extra.WithArgsTypes):
        if typing_objects.is_literal(origin):
            args = ', '.join(map(repr, typing_extensions.get_args(obj)))
        else:
            args = ', '.join(map(reference_display_as_type, typing_extensions.get_args(obj)))
        qualname = getattr(obj, '__qualname__', _SENTINEL)
        if qualname is _SENTINEL:
            return str(obj).replace('typing.', '').replace('typing_extensions.', '')
        return f'{qualname}[{args}]'
    elif isinstance(obj, type):
        return obj.__qualname__
    else:
        return repr(obj).replace('typing.', '').replace('typing_extensions.', '')


VALUES = [
    int,
    str,
    object,
    type,
    Model,
    GenModel,
    GenModel[int],
    GenModel[T],
    GenModel[Optional[Literal['a']]],
    NT,
    TD,
    Repr,
    Repr(),
    list,
    list[int],
    List[int],
    List,
    Dict[str, int],
    dict[str, 'X'],
    tuple[int, ...],
    Tuple[int, ...],
    Tuple[()],
    tuple[()],
    type[int],
    Type[int],
    frozenset[Literal[1, 2]],
    FrozenSet[int],
    typing.Iterable[int],
    collections.abc.Iterable[int],
    collections.abc.Iterable,
    typing.DefaultDict[str, int],
    typing.OrderedDict,
    typing.Pattern[str],
    typing.Sized,
    Literal['a'],
    Literal['a', 1, None, b'x'],
    Literal[Literal['a', 'b'], 'c'],
    typing_extensions.Literal['q'],
    Union[int, str],
    Union[int, List[str], None],
    Optional[int],
    Optional[List['Y']],
    int | str,
    int | None,
    list['X'] | dict[str, 'Y'],
    dict[int | str, list[Model | None]],
    Union[Model, GenModel[int], Literal['x']],
    Callable,
    Callable[[int, str], bool],
    Callable[..., int],
    Callable[P, int],
    collections.abc.Callable[[int], str],
    collections.abc.Callable[..., str],
    collections.abc.Callable[P, int],
    typing.Concatenate[int, P],
    Callable[typing.Concatenate[int, P], str],
    types.GenericAlias(collections.abc.Callable, (int, str)),
    types.GenericAlias(list, ('a',)),
    typing._GenericAlias(list, (int,)),
    Annotated[int, 1],
    Annotated[int, Field(gt=1)],
    Annotated[list[int], 'x'],
    Annotated[Union[int, str], 1],
    typing_extensions.Annotated[int, 2],
    ClassVar[int],
    ClassVar,
    Final[int],
    Final,
    Any,
    typing.NoReturn,
    typing_extensions.Never,
    typing_extensions.Self,
    typing_extensions.LiteralString,
    typing_extensions.Required[int],
    typing_extensions.NotRequired[int],
    typing_extensions.ReadOnly[int],
    typing_extensions.Unpack[TD],
    T,
    P,
    P.args,
    P.kwargs,
    Ts,
    Unpack[Ts],
    tuple[Unpack[Ts]],
    Tuple[Unpack[Ts]],
    Generic,
    Generic[T],
    Protocol,
    Protocol[T],
    MyAlias,
    List[MyAlias],
    list[MyAlias],
    typing.NewType('N', int),
    ForwardRef('X'),
    ForwardRef('List[int]'),
    List['X'],
    List[ForwardRef('Z')],
    None,
    type(None),
    ...,
    1,
    1.5,
    'string',
    b'bytes',
    [1, 2, 3],
    a_function,
    len,
    lambda: 0,
    Model.model_validate,
    FieldInfo(),
    Field(default=1),
    re.compile('x'),
    object(),
]


def test_display_as_type_matches_reference():
    # (a single test, as some of the values don't have a stable repr to be used as a parametrization id)
    mismatches = [
        (value, actual, expected)
        for value in VALUES
        if (actual := _repr.display_as_type(value)) != (expected := reference_display_as_type(value))
    ]
    assert not mismatches


@pytest.mark.parametrize(
    'value,expected',
    [
        (Literal['a', 1, None, b'x'], "Literal['a', 1, None, b'x']"),
        (Literal[Literal['a', 'b'], 'c'], "Literal['a', 'b', 'c']"),
        (Optional[list['Y']], 'Union[list[str], NoneType]'),
        (Union[int, list[str], None], 'Union[int, list[str], NoneType]'),
        (int | None, 'Union[int, NoneType]'),
        (list['X'] | dict[str, 'Y'], 'Union[list[str], dict[str, str]]'),
        (types.GenericAlias(list, ('a',)), 'list[str]'),
        pytest.param(typing.Iterable[int], 'Iterable[int]', id='typing-iterable'),
        pytest.param(collections.abc.Iterable[int], 'Iterable[int]', id='collections-abc-iterable'),
        (dict[int | str, list[Model | None]], 'dict[Union[int, str], list[Union[Model, NoneType]]]'),
        (Union[Model, GenModel[int], Literal['x']], "Union[Model, GenModel[int], Literal['x']]"),
        (GenModel[T], 'GenModel'),
        (GenModel[Optional[Literal['a']]], "GenModel[Union[Literal['a'], NoneType]]"),
        (frozenset[Literal[1, 2]], 'frozenset[Literal[1, 2]]'),
        (None, 'NoneType'),
        (type(None), 'NoneType'),
        (..., '...'),
        (1, 'int'),
        (Repr(), 'Repr()'),
        (Repr, 'Repr'),
    ],
)
def test_display_as_type_expected(value, expected):
    assert _repr.display_as_type(value) == expected


def test_plain_fields_repr_eq_matches_dataclass_eq():
    """`PlainFieldsRepr.__eq__()` (and the other hand-written record `__eq__()`s) behave exactly like the
    `__eq__()` `@dataclasses.dataclass` generates on the running Python version, pathological values included.
    """
    import dataclasses

    from pydantic._internal._decorators import (
        FieldSerializerDecoratorInfo,
        FieldValidatorDecoratorInfo,
        PydanticDescriptorProxy,
    )
    from pydantic._internal._forward_ref import PydanticRecursiveRef

    class NeverEq:
        def __eq__(self, other):
            return False

        __hash__ = object.__hash__

    class ArrayLike:
        def __eq__(self, other):
            return self

        def __bool__(self):
            raise ValueError('ambiguous')

        __hash__ = object.__hash__

    class EqRaises:
        def __eq__(self, other):
            raise RuntimeError('eq boom')

        __hash__ = object.__hash__

    @dataclasses.dataclass
    class RefMid:
        fields: typing.Any
        return_type: typing.Any
        when_used: typing.Any

    @dataclasses.dataclass
    class RefLast:
        fields: typing.Any
        json_schema_input_type: typing.Any

    def outcome(function):
        try:
            result = function()
        except Exception as e:
            return ('exception', type(e))
        return ('value', result if isinstance(result, bool) else type(result))

    for value in [float('nan'), NeverEq(), ArrayLike(), EqRaises(), int, list[int], List[int], 'abc']:
        a = FieldSerializerDecoratorInfo(
            fields=('x',), mode='plain', return_type=value, when_used='always', check_fields=None
        )
        b = FieldSerializerDecoratorInfo(
            fields=('x',), mode='plain', return_type=value, when_used='always', check_fields=None
        )
        ref_a, ref_b = RefMid(('x',), value, 'always'), RefMid(('x',), value, 'always')
        assert outcome(lambda: a == b) == outcome(lambda: ref_a == ref_b)
        assert outcome(lambda: a == a) == outcome(lambda: ref_a == ref_a)
        assert outcome(lambda: a != b) == outcome(lambda: ref_a != ref_b)

        fv1 = FieldValidatorDecoratorInfo(fields=('x',), mode='after', check_fields=None, json_schema_input_type=value)
        fv2 = FieldValidatorDecoratorInfo(fields=('x',), mode='after', check_fields=None, json_schema_input_type=value)
        ref_1, ref_2 = RefLast(('x',), value), RefLast(('x',), value)
        assert outcome(lambda: fv1 == fv2) == outcome(lambda: ref_1 == ref_2)

        p1, p2 = PydanticDescriptorProxy(value, fv1), PydanticDescriptorProxy(value, fv1)
        ref_p1, ref_p2 = RefMid(value, fv1, None), RefMid(value, fv1, None)
        assert outcome(lambda: p1 == p2) == outcome(lambda: ref_p1 == ref_p2)

        r1, r2 = PydanticRecursiveRef(value), PydanticRecursiveRef(value)  # (off-contract values included)
        ref_r1, ref_r2 = RefLast(('x',), value), RefLast(('x',), value)
        assert outcome(lambda: r1 == r2) == outcome(lambda: ref_r1 == ref_r2)

    assert FieldValidatorDecoratorInfo(
        fields=('x',), mode='after', check_fields=None, json_schema_input_type=int
    ) != FieldValidatorDecoratorInfo(fields=('y',), mode='after', check_fields=None, json_schema_input_type=int)
    assert PydanticRecursiveRef('a') == PydanticRecursiveRef('a')
    assert PydanticRecursiveRef('a') != PydanticRecursiveRef('b')
