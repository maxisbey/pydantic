"""`pydantic-core`'s `_copy_slots_object()` (used by `FieldInfo._copy()` on CPython) must be equivalent to copying
every `__slots__` member by hand onto a new (non initialized) instance."""

import gc
import sys
from typing import Annotated, Any

import pytest

from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo

_copy_slots_object = pytest.importorskip('pydantic_core._pydantic_core')._copy_slots_object  # pyright: ignore[reportPrivateUsage]
if not hasattr(sys.modules['pydantic_core._pydantic_core'], '_copy_slots_object'):
    pytest.skip('CPython only helper', allow_module_level=True)


def reference_copy(obj: Any) -> Any:
    cls = type(obj)
    copied = cls.__new__(cls)
    for klass in cls.__mro__:
        for name in getattr(klass, '__slots__', ()):
            setattr(copied, name, getattr(obj, name))
    return copied


def all_slots(cls: type) -> list[str]:
    return [name for klass in cls.__mro__ for name in getattr(klass, '__slots__', ())]


class SubFieldInfo(FieldInfo):
    __slots__ = ('extra', 'other')


class SlotsOnly:
    __slots__ = ('a', 'b')


class SlotsChild(SlotsOnly):
    __slots__ = ('c',)


def make_instances() -> list[Any]:
    class Model(BaseModel):
        f: Annotated[int, Field(gt=1, description='d')] = 3

    sub = SubFieldInfo(default=1, alias='x')
    sub.extra = ['e']
    sub.other = None
    plain = SlotsChild()
    plain.a, plain.b, plain.c = 1, [2], 'c'
    return [
        Field(),
        Field(default=3, alias='a', title='t', examples=[1], json_schema_extra={'k': 'v'}, frozen=True),
        Field(default_factory=list, validation_alias='v', serialization_alias='s', deprecated='nope', repr=False),
        FieldInfo.from_annotation(int),
        FieldInfo.from_annotation(Annotated[int, Field(lt=10), 'meta']),
        FieldInfo.from_annotated_attribute(str, 'default'),
        Model.model_fields['f'],
        sub,
        plain,
    ]


_INSTANCES = make_instances()


@pytest.mark.parametrize('obj', _INSTANCES, ids=[f'{i}:{type(v).__name__}' for i, v in enumerate(_INSTANCES)])
def test_matches_reference(obj: Any) -> None:
    copied = _copy_slots_object(obj)
    expected = reference_copy(obj)
    assert type(copied) is type(obj)
    assert copied is not obj
    for name in all_slots(type(obj)):
        assert getattr(copied, name) is getattr(expected, name) is getattr(obj, name)
    assert gc.is_tracked(copied) == gc.is_tracked(expected)


def test_refcounts() -> None:
    value = object()
    obj = SlotsChild()
    obj.a, obj.b, obj.c = value, value, 'c'
    before = sys.getrefcount(value)
    copies = [_copy_slots_object(obj) for _ in range(10)]
    assert sys.getrefcount(value) == before + 20
    del copies
    assert sys.getrefcount(value) == before


def test_unset_member() -> None:
    obj = SlotsChild()
    obj.a = 1
    with pytest.raises(AttributeError, match="'SlotsChild' object has no attribute '[bc]'"):
        _copy_slots_object(obj)
    raw = FieldInfo.__new__(FieldInfo)
    with pytest.raises(AttributeError):
        _copy_slots_object(raw)
    with pytest.raises(AttributeError):
        reference_copy(raw)


class WithDict(SlotsOnly):
    pass


class WithNew(SlotsOnly):
    __slots__ = ()

    def __new__(cls) -> 'WithNew':
        return super().__new__(cls)


@pytest.mark.parametrize(
    'obj', [1, 'x', object(), [], WithDict(), Exception(), FieldInfo], ids=lambda v: type(v).__name__
)
def test_rejected(obj: Any) -> None:
    with pytest.raises(TypeError, match='only made of __slots__'):
        _copy_slots_object(obj)


def test_python_new_is_fine() -> None:
    # (a Python-level `__new__()` doesn't change the allocation)
    obj = WithNew()
    obj.a, obj.b = 1, 2
    copied = _copy_slots_object(obj)
    assert type(copied) is WithNew and (copied.a, copied.b) == (1, 2)


def test_field_info_copy_uses_it() -> None:
    fi = Field(default=3, alias='a', description='d')
    fi.metadata.append('m')
    copied = fi._copy()
    assert type(copied) is FieldInfo
    for name in all_slots(FieldInfo):
        if name in ('metadata', '_attributes_set', '_qualifiers'):
            assert getattr(copied, name) == getattr(fi, name)
            if not isinstance(getattr(fi, name), frozenset):
                assert getattr(copied, name) is not getattr(fi, name)
        else:
            assert getattr(copied, name) is getattr(fi, name)
