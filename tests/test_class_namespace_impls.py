"""Both implementations (`pydantic-core`'s, used on CPython, and the pure Python one) of the class namespace
read helpers of `_class_namespace` must behave exactly like the plain Python expressions they stand for."""

import abc
import enum
from typing import Any, ClassVar, Generic, TypeVar

import pytest

from pydantic import BaseModel, computed_field, field_serializer, field_validator, model_validator
from pydantic._internal import _class_namespace
from pydantic._internal._decorators import _NOT_DESCRIPTOR_PROXY_TYPES, PydanticDescriptorProxy

T = TypeVar('T')

_IMPLEMENTATIONS = [
    (
        _class_namespace._type_own_dict_get,
        _class_namespace._type_own_namespace_instances,
        _class_namespace._type_lookup,
    )
]
if _class_namespace.type_own_dict_get is not _class_namespace._type_own_dict_get:
    _IMPLEMENTATIONS.append(
        (
            _class_namespace.type_own_dict_get,
            _class_namespace.type_own_namespace_instances,
            _class_namespace.type_lookup,
        )
    )


class Model(BaseModel):
    x: int = 1
    y: ClassVar[str] = 'y'

    @field_validator('x')
    @classmethod
    def val_x(cls, v: int) -> int:
        return v

    @model_validator(mode='after')
    def val_model(self) -> 'Model':
        return self

    @field_serializer('x')
    def ser_x(self, v: int) -> int:
        return v

    @computed_field
    @property
    def double(self) -> int:
        return 2 * self.x

    def method(self) -> None:
        pass


class SubModel(Model):
    z: str = 'z'


class GenericModel(BaseModel, Generic[T]):
    value: T


class WithDunderProxy(BaseModel):
    """A decorator proxy under a dunder name."""


# (a decorator applied outside of the class body isn't replaced by the collected function)
WithDunderProxy.__odd__ = field_validator('whatever')(lambda v: v)  # type: ignore[attr-defined]


_FAKE_NAMESPACE = {'from_property': PydanticDescriptorProxy(len, None), 'other': 1}  # type: ignore[arg-type]


class DictPropertyMeta(type):
    @property
    def __dict__(cls) -> Any:  # type: ignore[override]
        return _FAKE_NAMESPACE


class WithDictProperty(metaclass=DictPropertyMeta):
    real = 2


_OTHER_FAKE_NAMESPACE = {'from_getattribute': 3}


class GetattributeMeta(type):
    def __getattribute__(cls, name: str) -> Any:
        if name == '__dict__':
            return _OTHER_FAKE_NAMESPACE
        return type.__getattribute__(cls, name)


class WithGetattributeMeta(metaclass=GetattributeMeta):
    real = 2


class GetattrMeta(type):
    def __getattr__(cls, name: str) -> Any:
        return f'missing:{name}'


class WithGetattrMeta(metaclass=GetattrMeta):
    real = 2


class SlottedMeta(type):
    pass


class WithSlottedMeta(metaclass=SlottedMeta):
    real = 2


class AnABC(abc.ABC):
    @abc.abstractmethod
    def f(self) -> None: ...


class Color(enum.Enum):
    RED = 1


class FakeClassAttribute:
    """Instances pretend to be `PydanticDescriptorProxy` instances."""

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return PydanticDescriptorProxy


class WithFake:
    fake = FakeClassAttribute()
    real_proxy = PydanticDescriptorProxy(len, None)  # type: ignore[arg-type]
    integer = 3


CLASSES = [
    Model,
    SubModel,
    GenericModel,
    GenericModel[int],
    BaseModel,
    WithDunderProxy,
    WithDictProperty,
    WithGetattributeMeta,
    WithGetattrMeta,
    WithSlottedMeta,
    AnABC,
    Color,
    WithFake,
    Generic,
    object,
    int,
    type,
    abc.ABCMeta,
]

NAMES = [
    '__annotations__',
    '__pydantic_decorators__',
    '__pydantic_fields__',
    '__pydantic_core_schema__',
    '__get_pydantic_core_schema__',
    '__dict__',
    '__module__',
    '__mro__',
    'x',
    'val_x',
    'double',
    'method',
    'real',
    'from_property',
    'from_getattribute',
    'other',
    'fake',
    'RED',
    'f',
    '__init_subclass__',
    'missing',
]

_SENTINEL = object()
_TYPE_DICT_DESCRIPTOR = type.__dict__['__dict__']


@pytest.mark.parametrize('impls', _IMPLEMENTATIONS, ids=['python', 'native'][: len(_IMPLEMENTATIONS)])
@pytest.mark.parametrize('cls', CLASSES, ids=lambda c: getattr(c, '__name__', repr(c)))
@pytest.mark.parametrize('name', NAMES)
def test_own_dict_get_and_lookup(impls: Any, cls: Any, name: str) -> None:
    own_dict_get, _, lookup = impls

    try:
        expected = cls.__dict__.get(name, _SENTINEL)
    except Exception as e:
        with pytest.raises(type(e)):
            own_dict_get(cls, name, _SENTINEL)
    else:
        assert own_dict_get(cls, name, _SENTINEL) is expected

    # (the genuine namespaces, irrespective of what the metaclass makes of the `__dict__` attribute)
    expected = _SENTINEL
    for base in cls.__mro__:
        if name in (namespace := _TYPE_DICT_DESCRIPTOR.__get__(base, type(base))):
            expected = namespace[name]
            break
    assert lookup(cls, name, _SENTINEL) is expected


@pytest.mark.parametrize('impls', _IMPLEMENTATIONS, ids=['python', 'native'][: len(_IMPLEMENTATIONS)])
@pytest.mark.parametrize('cls', CLASSES, ids=lambda c: getattr(c, '__name__', repr(c)))
@pytest.mark.parametrize(
    'class_or_tuple,skipped',
    [
        (PydanticDescriptorProxy, _NOT_DESCRIPTOR_PROXY_TYPES),
        (PydanticDescriptorProxy, set()),
        ((int, str), frozenset({dict, tuple})),
        (property, _NOT_DESCRIPTOR_PROXY_TYPES),
        (object, set()),
    ],
    ids=['proxy-skipping', 'proxy', 'int-str', 'property', 'object'],
)
def test_own_namespace_instances(impls: Any, cls: Any, class_or_tuple: Any, skipped: Any) -> None:
    _, namespace_instances, _ = impls
    try:
        expected = [(k, v) for k, v in vars(cls).items() if type(v) not in skipped and isinstance(v, class_or_tuple)]
    except Exception as e:
        with pytest.raises(type(e)):
            namespace_instances(cls, class_or_tuple, skipped)
        return
    result = namespace_instances(cls, class_or_tuple, skipped)
    assert [k for k, _ in result] == [k for k, _ in expected]
    assert all(v is w for (_, v), (_, w) in zip(result, expected))


@pytest.mark.parametrize('impls', _IMPLEMENTATIONS, ids=['python', 'native'][: len(_IMPLEMENTATIONS)])
def test_errors(impls: Any) -> None:
    own_dict_get, namespace_instances, lookup = impls
    with pytest.raises(AttributeError):
        own_dict_get(1, 'x', None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        own_dict_get(Model, [], None)  # type: ignore[arg-type]
    with pytest.raises((AttributeError, TypeError)):
        lookup(1, 'x', None)  # type: ignore[arg-type]
    with pytest.raises((AttributeError, TypeError)):
        namespace_instances(1, int, set())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        namespace_instances(Model, 1, set())


def test_decorators_were_collected() -> None:
    decorators = Model.__pydantic_decorators__
    assert list(decorators.field_validators) == ['val_x']
    assert list(decorators.model_validators) == ['val_model']
    assert list(decorators.field_serializers) == ['ser_x']
    assert list(decorators.computed_fields) == ['double']
    assert list(SubModel.__pydantic_decorators__.field_validators) == ['val_x']
    assert Model(x=2).double == 4
