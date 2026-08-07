"""Both implementations (`pydantic-core`'s, used on CPython, and the pure Python one) of the `getattr()`/`hasattr()`
equivalents used for model classes must behave exactly like the builtins (and like each other)."""

from typing import Any, ClassVar

import pytest

from pydantic import BaseModel, ConfigDict, PrivateAttr
from pydantic._internal import _fields

_IMPLEMENTATIONS: list[tuple[Any, Any]] = [(_fields._getattr_from_model_class, _fields._hasattr_on_model_class)]
if _fields.getattr_from_model_class is not _fields._getattr_from_model_class:
    _IMPLEMENTATIONS.append((_fields.getattr_from_model_class, _fields.hasattr_on_model_class))


class _ClassRaisingDescriptor:
    """Raises on class access only (like some ORM descriptors)."""

    def __get__(self, obj, tp=None):
        if obj is None:
            raise AttributeError('class access')
        return 1


class _NonDataDescriptor:
    def __get__(self, obj, tp=None):
        return ('got', tp)


class Parent(BaseModel):
    model_config = ConfigDict(frozen=False)

    with_default: int = 1
    without_default: int
    class_var: ClassVar[int] = 3
    class_raising: ClassVar[Any] = _ClassRaisingDescriptor()
    non_data: ClassVar[Any] = _NonDataDescriptor()
    _private: int = PrivateAttr(default=4)
    _implicit_private: int = 5

    def method(self) -> None:
        pass

    @classmethod
    def class_method(cls) -> str:
        return cls.__name__

    @staticmethod
    def static_method() -> int:
        return 1

    @property
    def prop(self) -> int:
        return 1


class Child(Parent):
    other: str
    _child_private: str = PrivateAttr(default='c')


class WithSamePrivateAndRaising(Parent):
    """A raising descriptor and a private attribute of the same name: the private attribute is the fallback."""

    _shadowed: int = PrivateAttr(default=1)


WithSamePrivateAndRaising.__private_attributes__['class_raising'] = WithSamePrivateAndRaising.__private_attributes__[
    '_shadowed'
]


_SENTINEL = object()

_NAMES = [
    'with_default',
    'without_default',
    'other',
    'class_var',
    'class_raising',
    'non_data',
    '_private',
    '_implicit_private',
    '_child_private',
    '_shadowed',
    '_missing_private',
    'method',
    'class_method',
    'static_method',
    'prop',
    'model_config',
    'model_fields',
    'model_computed_fields',
    'model_dump',
    'model_validate',
    # From the metaclasses (`ModelMetaclass`, `ABCMeta`, `type`), data descriptors or not:
    'mro',
    'register',
    '__name__',
    '__qualname__',
    '__doc__',
    '__module__',
    '__dict__',
    '__mro__',
    '__bases__',
    '__abstractmethods__',
    '__instancecheck__',
    '__pydantic_fields_complete__',
    '__fields__',
    '_abc_impl',
    '_collect_bases_data',
    # Pydantic class attributes:
    '__parameters__',
    '__modify_schema__',
    '__get_pydantic_core_schema__',
    '__pydantic_generic_metadata__',
    '__private_attributes__',
    '__pydantic_fields__',
    '__pydantic_decorators__',
    '__pydantic_complete__',
    '__pydantic_core_schema__',
    '__signature__',
    '__slots__',
    '__class_vars__',
    '__init__',
    '__hash__',
    'nonexistent',
    '',
    'with space',
]


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
@pytest.mark.parametrize('cls', [BaseModel, Parent, Child, WithSamePrivateAndRaising])
@pytest.mark.parametrize('name', _NAMES)
def test_equivalence_with_builtins(impl_index: int, cls: type[BaseModel], name: str) -> None:
    getattr_impl, hasattr_impl = _IMPLEMENTATIONS[impl_index]
    with pytest.warns() if name == '__fields__' else _noop():
        expected = getattr(cls, name, _SENTINEL)
        expected_has = hasattr(cls, name)
        actual = getattr_impl(cls, name, _SENTINEL)
        has = hasattr_impl(cls, name)
    if name == '__dict__':
        assert dict(actual) == dict(expected)
    else:
        assert actual is expected or actual == expected
    assert has is expected_has
    assert has is (actual is not _SENTINEL)


class _noop:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_private_attribute_fallback(impl_index: int) -> None:
    getattr_impl, hasattr_impl = _IMPLEMENTATIONS[impl_index]
    assert getattr_impl(Parent, '_private', None) is Parent.__private_attributes__['_private']
    assert getattr_impl(Child, '_implicit_private', None) is Child.__private_attributes__['_implicit_private']
    # A descriptor raising AttributeError falls back to the private attributes too:
    assert (
        getattr_impl(WithSamePrivateAndRaising, 'class_raising', None)
        is WithSamePrivateAndRaising.__private_attributes__['_shadowed']
    )
    assert hasattr_impl(Child, '_private')
    assert not hasattr_impl(Child, '_missing')
    assert getattr_impl(Child, '_missing', 42) == 42


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_non_attribute_errors_propagate(impl_index: int) -> None:
    getattr_impl, hasattr_impl = _IMPLEMENTATIONS[impl_index]

    class _Exploding:
        def __get__(self, obj, tp=None):
            raise RuntimeError('boom')

    class Model(BaseModel):
        exploding: ClassVar[Any] = _Exploding()

    with pytest.raises(RuntimeError):
        getattr(Model, 'exploding', None)
    with pytest.raises(RuntimeError):
        getattr_impl(Model, 'exploding', None)
    with pytest.raises(RuntimeError):
        hasattr_impl(Model, 'exploding')


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_non_string_name(impl_index: int) -> None:
    getattr_impl, hasattr_impl = _IMPLEMENTATIONS[impl_index]
    with pytest.raises(TypeError):
        getattr_impl(Parent, 1, None)
    with pytest.raises(TypeError):
        hasattr_impl(Parent, 1)


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_unusual_private_attributes_container(impl_index: int) -> None:
    getattr_impl, hasattr_impl = _IMPLEMENTATIONS[impl_index]

    class Model(BaseModel):
        _p: int = PrivateAttr(default=1)

    private_attributes = Model.__dict__['__private_attributes__']
    try:
        # Not a dict anymore, but supports `in` and item access:
        class _Container:
            def __init__(self, data):
                self.data = data

            def __bool__(self):
                return bool(self.data)

            def __contains__(self, key):
                return key in self.data

            def __getitem__(self, key):
                return self.data[key]

        type.__setattr__(Model, '__private_attributes__', _Container({'_z': 'zed'}))
        assert getattr(Model, '_z') == 'zed'
        assert getattr_impl(Model, '_z', None) == 'zed'
        assert hasattr_impl(Model, '_z')
        assert getattr_impl(Model, '_p', None) is None
        # An empty (falsy) container is not looked into:
        type.__setattr__(Model, '__private_attributes__', _Container({}))
        assert getattr_impl(Model, '_z', 'default') == 'default'
        assert not hasattr(Model, '_z')
        assert not hasattr_impl(Model, '_z')
    finally:
        type.__setattr__(Model, '__private_attributes__', private_attributes)


def test_wrong_number_of_arguments() -> None:
    for getattr_impl, hasattr_impl in _IMPLEMENTATIONS:
        with pytest.raises(TypeError):
            getattr_impl(Parent, 'a')  # pyright: ignore[reportCallIssue]
        with pytest.raises(TypeError):
            hasattr_impl(Parent)  # pyright: ignore[reportCallIssue]
