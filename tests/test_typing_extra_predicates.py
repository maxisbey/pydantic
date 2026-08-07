"""The annotation predicates of `_typing_extra` have fast paths for the most common inputs (plain classes,
`X | Y` unions, builtin generic aliases and the stock `typing` constructs); their results must match the
plain `typing`-introspection based logic they short-circuit, implemented here as references."""

# Deprecated `typing` constructs are used on purpose in this file:
# ruff: noqa: UP006, UP007, UP035, UP045

import collections.abc
import re
import sys
import types
import typing
from typing import (
    Annotated,
    Any,
    ClassVar,
    Final,
    ForwardRef,
    Generic,
    Literal,
    Optional,
    Protocol,
    TypeVar,
    Union,
    get_origin,
)

import pytest
import typing_extensions
from typing_extensions import ParamSpec
from typing_inspection import typing_objects

from pydantic import BaseModel, Field
from pydantic._internal import _typing_extra

T = TypeVar('T')
P = ParamSpec('P')


class Model(BaseModel):
    x: int = 1


class GenericModel(BaseModel, Generic[T]):
    x: T


class Meta(type):
    pass


class WithMeta(metaclass=Meta):
    pass


class FakeType:
    @property
    def __class__(self):  # type: ignore
        return type


class MyGenericAlias(typing._GenericAlias, _root=True):  # type: ignore
    pass


GENERIC_ALIAS_IS_TYPE = isinstance(list[int], type)
WALKED_ALIAS_TYPES = (types.GenericAlias, typing._GenericAlias, types.UnionType)  # type: ignore


def reference_is_classvar_annotation(tp: Any) -> bool:
    if isinstance(tp, (type, types.UnionType)) or (type(tp) is types.GenericAlias and isinstance(tp.__origin__, type)):
        return False
    origin = get_origin(tp)
    if origin is not None:
        if typing_objects.is_classvar(origin):
            return True
        if typing_objects.is_annotated(origin):
            annotated_type = tp.__origin__
            if typing_objects.is_classvar(annotated_type) or typing_objects.is_classvar(get_origin(annotated_type)):
                return True
        return False
    if typing_objects.is_classvar(tp):
        return True
    str_ann = None
    if isinstance(tp, ForwardRef):
        str_ann = tp.__forward_arg__
    if isinstance(tp, str):
        str_ann = tp
    if str_ann is not None and _typing_extra._classvar_re.match(str_ann):
        return True
    return False


def reference_is_walk_invariant_alias(alias: Any) -> bool:
    if type(alias) is types.UnionType:
        is_literal = False
    elif isinstance(alias, types.GenericAlias):
        if getattr(alias, '__unpacked__', False):
            return False
        is_literal = False
    else:
        is_literal = typing_objects.is_literal(alias.__origin__)
    for arg in alias.__args__:
        if isinstance(arg, type) and not (GENERIC_ALIAS_IS_TYPE and isinstance(arg, types.GenericAlias)):
            continue
        if isinstance(arg, str):
            if is_literal:
                continue
            return False
        if isinstance(arg, ForwardRef) or (
            isinstance(arg, WALKED_ALIAS_TYPES) and not reference_is_walk_invariant_alias(arg)
        ):
            return False
    return True


if sys.version_info >= (3, 14):
    # (on Python 3.14+, the evaluated value is not type checked by `typing`, only walked)

    def reference_is_typing_eval_invariant(value: Any) -> bool:
        if isinstance(value, type):
            return True
        if isinstance(value, WALKED_ALIAS_TYPES):
            return reference_is_walk_invariant_alias(value)
        return not isinstance(value, (str, ForwardRef))

else:

    def reference_is_typing_eval_invariant(value: Any) -> bool:
        if isinstance(value, type):
            if GENERIC_ALIAS_IS_TYPE and isinstance(value, types.GenericAlias):
                return reference_is_walk_invariant_alias(value)
            return value is not Generic and value is not Protocol
        if type(value) is types.UnionType or isinstance(value, types.GenericAlias):
            return reference_is_walk_invariant_alias(value)
        if isinstance(value, typing._GenericAlias):  # type: ignore
            origin = value.__origin__
            return origin is not Generic and origin is not Protocol and reference_is_walk_invariant_alias(value)
        return isinstance(value, (TypeVar, ParamSpec))


VALUES = [
    int,
    str,
    type,
    object,
    Model,
    GenericModel,
    GenericModel[int],
    WithMeta,
    Meta,
    FakeType(),
    FakeType,
    Any,
    None,
    type(None),
    Generic,
    Protocol,
    Generic[T],  # type: ignore[index]
    Protocol[T],  # type: ignore[index]
    T,
    P,
    3,
    'x',
    'ClassVar[int]',
    'typing.ClassVar[int]',
    'Annotated[ClassVar[int], 1]',
    't.Annotated[t.ClassVar[int], 1]',
    'ClassVar',
    'list[ClassVar]',
    ForwardRef('ClassVar[int]'),
    ForwardRef('int'),
    int | None,
    int | str,
    Model | None,
    WithMeta | None,
    list[int],
    list['Model'],
    list[ForwardRef('Model')],
    dict[str, Model | None],
    dict[str, list['Model']] | None,
    tuple[()],
    tuple[int, ...],
    list[int],
    list['Model'],
    dict[str, Any],
    tuple[()],
    Optional[int],
    Optional['Model'],
    Union[int, str, None],
    Union[int, 'Model'],
    Literal['a', 'b'],
    Literal[1, True, None],
    Literal['a'] | None,
    Optional[Literal['a']],
    Annotated[int, 1],
    Annotated[int | None, Field(alias='a')],
    Annotated['Model', 1],
    Annotated[list['Model'], 1],
    Annotated[ClassVar[int], 1],
    Annotated[Final[int], 1],
    ClassVar,
    ClassVar[int],
    ClassVar['Model'],
    typing_extensions.ClassVar[int],
    Final,
    Final[int],
    typing.Callable,
    typing.Callable[..., Any],
    typing.Callable[[int, str], 'Model'],
    typing.Callable[P, int],
    collections.abc.Callable[[int], str],
    collections.abc.Callable[['Model'], str],
    typing.Iterable[int],
    collections.abc.Iterable['Model'],
    type[int],
    type['Model'],
    type[int],
    MyGenericAlias(list, (int,)),
    MyGenericAlias(ClassVar, (int,)),
    MyGenericAlias(Literal, ('a',)),
    types.GenericAlias(ClassVar, (int,)),
    typing._GenericAlias(Annotated, (ClassVar[int],)),  # type: ignore
]
if sys.version_info >= (3, 11):
    VALUES.append(eval('tuple[*tuple[int, ...]]'))  # noqa: S307
    VALUES.append(typing.Unpack[tuple[int, ...]])
if sys.version_info >= (3, 12):
    ns: dict[str, Any] = {}
    exec('type Alias = list[int]\ntype GenericAlias_[T] = list[T]', ns)  # noqa: S102
    VALUES.extend([ns['Alias'], ns['GenericAlias_'], ns['GenericAlias_'][int]])


def _id_of(value: Any) -> str:
    """A parametrization ID without any object address (these must be the same across `pytest-xdist` workers)."""
    return re.sub(r' at 0x[0-9a-fA-F]+', '', repr(value))


@pytest.mark.parametrize('value', VALUES, ids=[f'{i}:{_id_of(v)}' for i, v in enumerate(VALUES)])
def test_is_classvar_annotation(value: Any) -> None:
    assert _typing_extra.is_classvar_annotation(value) is reference_is_classvar_annotation(value)


@pytest.mark.parametrize('value', VALUES, ids=[f'{i}:{_id_of(v)}' for i, v in enumerate(VALUES)])
def test_is_typing_eval_invariant(value: Any) -> None:
    if not hasattr(_typing_extra, '_is_typing_eval_invariant'):
        pytest.skip('Only defined when the fast string annotations evaluation is available')
    assert _typing_extra._is_typing_eval_invariant(value) is reference_is_typing_eval_invariant(value)


WALKED_VALUES = [v for v in VALUES if isinstance(v, WALKED_ALIAS_TYPES)]


@pytest.mark.parametrize('value', WALKED_VALUES, ids=[f'{i}:{_id_of(v)}' for i, v in enumerate(WALKED_VALUES)])
def test_is_walk_invariant_alias(value: Any) -> None:
    if not hasattr(_typing_extra, '_is_walk_invariant_alias'):
        pytest.skip('Only defined when the fast string annotations evaluation is available')
    assert _typing_extra._is_walk_invariant_alias(value) is reference_is_walk_invariant_alias(value)
