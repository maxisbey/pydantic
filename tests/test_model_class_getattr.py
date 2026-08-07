"""The `getattr()`/`hasattr()` equivalents used for model classes must behave exactly like the builtins."""

from typing import ClassVar

import pytest

from pydantic import BaseModel, PrivateAttr
from pydantic._internal._fields import getattr_from_model_class, hasattr_on_model_class


class _RaisingDescriptor:
    def __get__(self, obj, tp=None):
        raise AttributeError('not available')


class Parent(BaseModel):
    with_default: int = 1
    without_default: int
    class_var: ClassVar[int] = 3
    raising: ClassVar[_RaisingDescriptor] = _RaisingDescriptor()
    _private: int = PrivateAttr(default=4)
    _implicit_private: int = 5

    def method(self) -> None:
        pass


class Child(Parent):
    other: str


_SENTINEL = object()

_NAMES = [
    'with_default',
    'without_default',
    'other',
    'class_var',
    'raising',
    '_private',
    '_implicit_private',
    'method',
    'model_config',
    'model_dump',
    '__doc__',
    '__parameters__',
    '__modify_schema__',
    '__pydantic_generic_metadata__',
    '__private_attributes__',
    '__pydantic_fields__',
    'nonexistent',
]


@pytest.mark.parametrize('cls', [BaseModel, Parent, Child])
@pytest.mark.parametrize('name', _NAMES)
def test_model_class_getattr_equivalence(cls: type[BaseModel], name: str) -> None:
    expected = getattr(cls, name, _SENTINEL)
    actual = getattr_from_model_class(cls, name, _SENTINEL)
    assert actual is expected or actual == expected
    assert hasattr_on_model_class(cls, name) is hasattr(cls, name)


def test_model_class_getattr_private_attributes() -> None:
    assert getattr_from_model_class(Parent, '_private', None) is Parent.__private_attributes__['_private']
    assert (
        getattr_from_model_class(Child, '_implicit_private', None) is Child.__private_attributes__['_implicit_private']
    )
    assert hasattr_on_model_class(Child, '_private')
    assert not hasattr_on_model_class(Child, '_missing')


def test_model_class_getattr_non_attribute_errors_propagate() -> None:
    class _Exploding:
        def __get__(self, obj, tp=None):
            raise RuntimeError('boom')

    class Model(BaseModel):
        exploding: ClassVar[_Exploding] = _Exploding()

    with pytest.raises(RuntimeError):
        getattr(Model, 'exploding', None)
    with pytest.raises(RuntimeError):
        getattr_from_model_class(Model, 'exploding', None)
    with pytest.raises(RuntimeError):
        hasattr_on_model_class(Model, 'exploding')
