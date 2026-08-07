"""The `getattr()`/`hasattr()` equivalents used for model classes have a native implementation (from
`pydantic-core`, on CPython) and a pure Python one: both must behave exactly like the builtins for
classes using the stock `ModelMetaclass`, and like `type.__getattribute__()` plus the private attributes
fallback in general (descriptors of all kinds on the class, its bases and the metaclass included).
"""

import sys
import types
from typing import Any, ClassVar

import pytest

from pydantic import BaseModel, ConfigDict, PrivateAttr
from pydantic._internal import _fields
from pydantic._internal._model_construction import ModelMetaclass

IMPLEMENTATIONS: dict[str, tuple[Any, Any]] = {
    'python': (_fields._getattr_from_model_class, _fields._hasattr_on_model_class),
}
if _fields.getattr_from_model_class is not _fields._getattr_from_model_class:
    IMPLEMENTATIONS['native'] = (_fields.getattr_from_model_class, _fields.hasattr_on_model_class)

_SENTINEL = object()
calls: list[Any] = []


class NonDataDescriptor:
    def __get__(self, obj: Any, tp: Any = None) -> Any:
        calls.append(('non-data', obj, tp))
        return ('non-data', obj, tp)


class DataDescriptor:
    def __get__(self, obj: Any, tp: Any = None) -> Any:
        calls.append(('data', obj, tp))
        return ('data', obj, tp)

    def __set__(self, obj: Any, value: Any) -> None:
        raise AttributeError('read-only')


class RaisingAttributeError:
    def __get__(self, obj: Any, tp: Any = None) -> Any:
        raise AttributeError('not available')


class RaisingAttributeErrorSubclass:
    class Error(AttributeError):
        pass

    def __get__(self, obj: Any, tp: Any = None) -> Any:
        raise self.Error('not available')


class RaisingOther:
    def __get__(self, obj: Any, tp: Any = None) -> Any:
        raise LookupError('boom')


class SetOnlyDescriptor:
    """A data descriptor without `__get__()`: returned as-is."""

    def __set__(self, obj: Any, value: Any) -> None:
        pass


class Meta(ModelMetaclass):
    meta_plain = 'meta plain'
    meta_non_data = NonDataDescriptor()
    meta_data = DataDescriptor()
    meta_set_only = SetOnlyDescriptor()
    shadowed_by_class = NonDataDescriptor()
    data_shadowing_class = DataDescriptor()
    meta_raising = RaisingAttributeError()

    @property
    def meta_property(cls) -> str:
        return f'property of {cls.__name__}'

    @property
    def meta_property_raising(cls) -> str:
        raise AttributeError('nope')

    def meta_method(cls) -> str:
        return 'meta method'


class Parent(BaseModel):
    model_config = ConfigDict(
        ignored_types=(
            NonDataDescriptor,
            DataDescriptor,
            RaisingAttributeError,
            RaisingAttributeErrorSubclass,
            RaisingOther,
            SetOnlyDescriptor,
        )
    )

    with_default: int = 1
    without_default: int
    class_var: ClassVar[int] = 3
    non_data = NonDataDescriptor()
    data = DataDescriptor()
    set_only = SetOnlyDescriptor()
    raising: ClassVar[RaisingAttributeError] = RaisingAttributeError()
    raising_subclass: ClassVar[RaisingAttributeErrorSubclass] = RaisingAttributeErrorSubclass()
    _private: int = PrivateAttr(default=4)
    _implicit_private: int = 5
    __dunder_private__: ClassVar[int] = 6

    def method(self) -> None:
        pass

    @classmethod
    def class_method(cls) -> str:
        return cls.__name__

    @staticmethod
    def static_method() -> str:
        return 'static'

    @property
    def prop(self) -> int:
        return 1


class Child(Parent):
    other: str
    _child_private: str = PrivateAttr(default='c')


class WithMeta(BaseModel, metaclass=Meta):
    model_config = ConfigDict(ignored_types=(NonDataDescriptor, DataDescriptor))

    x: int = 1
    shadowed_by_class: ClassVar[str] = 'class value'
    data_shadowing_class: ClassVar[str] = 'class value (hidden by the metaclass data descriptor)'
    _private: int = PrivateAttr(default=1)


class ChildWithMeta(WithMeta):
    pass


NAMES = [
    'with_default',
    'without_default',
    'other',
    'x',
    'class_var',
    'non_data',
    'data',
    'set_only',
    'raising',
    'raising_subclass',
    '_private',
    '_implicit_private',
    '_child_private',
    '__dunder_private__',
    'method',
    'class_method',
    'static_method',
    'prop',
    'model_config',
    'model_fields',
    'model_computed_fields',
    'model_dump',
    'model_validate',
    '__init__',
    '__doc__',
    '__name__',
    '__qualname__',
    '__module__',
    '__dict__',
    '__mro__',
    '__bases__',
    '__class__',
    '__parameters__',
    '__modify_schema__',
    '__get_pydantic_core_schema__',
    '__pydantic_generic_metadata__',
    '__private_attributes__',
    '__pydantic_fields__',
    '__pydantic_decorators__',
    '__pydantic_validator__',
    '__signature__',
    '__abstractmethods__',
    '__slots__',
    '__weakref__',
    '__subclasshook__',
    '__instancecheck__',
    'register',
    'mro',
    'meta_plain',
    'meta_non_data',
    'meta_data',
    'meta_set_only',
    'meta_property',
    'meta_property_raising',
    'meta_method',
    'meta_raising',
    'shadowed_by_class',
    'data_shadowing_class',
    'nonexistent',
    '',
    'with space',
]

CLASSES = [BaseModel, Parent, Child, WithMeta, ChildWithMeta]


def normalize(value: Any) -> Any:
    # Bound methods and mapping proxies are created on each access:
    if isinstance(value, types.MethodType):
        return ('method', value.__func__, value.__self__)
    if isinstance(value, types.MappingProxyType):
        return ('mappingproxy', dict(value))
    return value


@pytest.mark.parametrize('impl', IMPLEMENTATIONS.keys())
@pytest.mark.parametrize('cls', CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize('name', NAMES)
def test_equivalent_to_builtins(impl: str, cls: type[Any], name: str) -> None:
    getattr_impl, hasattr_impl = IMPLEMENTATIONS[impl]

    calls.clear()
    try:
        expected: Any = ('value', normalize(getattr(cls, name, _SENTINEL)))
    except Exception as e:
        expected = ('raises', type(e), str(e))
    expected_calls = list(calls)

    calls.clear()
    try:
        actual: Any = ('value', normalize(getattr_impl(cls, name, _SENTINEL)))
    except Exception as e:
        actual = ('raises', type(e), str(e))
    assert actual == expected
    assert calls == expected_calls

    calls.clear()
    try:
        expected_has: Any = hasattr(cls, name)
    except Exception as e:
        expected_has = ('raises', type(e), str(e))
    try:
        actual_has: Any = hasattr_impl(cls, name)
    except Exception as e:
        actual_has = ('raises', type(e), str(e))
    assert actual_has == expected_has
    assert calls == expected_calls * 2


@pytest.mark.parametrize('impl', IMPLEMENTATIONS.keys())
def test_private_attributes_fallback(impl: str) -> None:
    getattr_impl, hasattr_impl = IMPLEMENTATIONS[impl]
    assert getattr_impl(Parent, '_private', None) is Parent.__private_attributes__['_private']
    assert getattr_impl(Child, '_implicit_private', None) is Child.__private_attributes__['_implicit_private']
    assert getattr_impl(Child, '_child_private', None) is Child.__private_attributes__['_child_private']
    assert getattr_impl(Parent, '_child_private', _SENTINEL) is _SENTINEL
    assert hasattr_impl(Child, '_private') and not hasattr_impl(Child, '_missing')
    # A descriptor raising `AttributeError` falls back to the private attributes too (like `__getattr__()` is called):
    assert getattr_impl(WithMeta, 'meta_property_raising', _SENTINEL) is _SENTINEL

    class Model(BaseModel):
        _p: int = PrivateAttr(default=1)

    type.__setattr__(Model, '__private_attributes__', {})
    assert getattr_impl(Model, '_p', _SENTINEL) is _SENTINEL is getattr(Model, '_p', _SENTINEL)
    type.__delattr__(Model, '__private_attributes__')  # inherited from `BaseModel` then, through the MRO only
    assert getattr_impl(Model, '_p', _SENTINEL) is _SENTINEL is getattr(Model, '_p', _SENTINEL)


@pytest.mark.parametrize('impl', IMPLEMENTATIONS.keys())
def test_errors(impl: str) -> None:
    getattr_impl, hasattr_impl = IMPLEMENTATIONS[impl]

    class Model(BaseModel):
        model_config = ConfigDict(ignored_types=(RaisingOther,))
        exploding = RaisingOther()

    for call in (
        lambda: getattr(Model, 'exploding', None),
        lambda: getattr_impl(Model, 'exploding', None),
        lambda: hasattr_impl(Model, 'exploding'),
    ):
        with pytest.raises(LookupError, match='boom'):
            call()

    with pytest.raises(TypeError) as exc_info:
        getattr_impl(Model, 1, None)
    with pytest.raises(TypeError, match=str(exc_info.value)):
        type.__getattribute__(Model, 1)  # type: ignore
    with pytest.raises(TypeError) as exc_info:
        hasattr_impl(Model(), 'x')
    with pytest.raises(TypeError, match=str(exc_info.value).replace('(', r'\(').replace(')', r'\)')):
        type.__getattribute__(Model(), 'x')  # type: ignore


def test_native_implementation_used() -> None:
    if sys.implementation.name == 'cpython':
        assert 'native' in IMPLEMENTATIONS
        assert _fields.getattr_from_model_class.__module__ == 'pydantic_core._pydantic_core'
