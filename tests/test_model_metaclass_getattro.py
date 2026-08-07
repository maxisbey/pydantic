"""Attribute access on model classes: `ModelMetaclass.__getattr__()` (the private attributes fallback) is a plain
Python method; on CPython, `pydantic-core` additionally installs an equivalent C-level attribute access slot on the
exact `ModelMetaclass` type object. Whatever the implementation, metaclasses deriving from `ModelMetaclass` (with
their own `__getattr__()`/`__getattribute__()`, combined with other metaclasses, ...) and runtime replacements of
`ModelMetaclass.__getattr__` must behave exactly as with the Python method alone.
"""

import re
import traceback
from abc import ABCMeta
from typing import Any

import pytest
from pydantic_core import _pydantic_core

from pydantic import BaseModel, ConfigDict, PrivateAttr
from pydantic._internal._model_construction import ModelMetaclass
from pydantic.fields import ModelPrivateAttr

install = getattr(_pydantic_core, '_install_model_metaclass_getattro', None)


def test_metaclass_shape() -> None:
    assert ModelMetaclass.__mro__ == (ModelMetaclass, ABCMeta, type, object)
    assert '__getattr__' in ModelMetaclass.__dict__
    assert '__getattribute__' not in ModelMetaclass.__dict__
    assert ModelMetaclass.__getattribute__ is type.__getattribute__
    assert type(BaseModel) is ModelMetaclass
    getattr_function = ModelMetaclass.__dict__['__getattr__']
    assert callable(getattr_function)
    assert getattr_function.__qualname__ == 'ModelMetaclass.__getattr__'


class Plain(BaseModel):
    x: int = 1
    _p: int = PrivateAttr(default=5)


def test_plain_model_class_attributes() -> None:
    assert Plain.model_fields['x'].default == 1
    assert isinstance(Plain._p, ModelPrivateAttr)
    assert Plain._p.default == 5
    assert Plain.__private_attributes__['_p'] is Plain._p
    with pytest.raises(AttributeError) as exc_info:
        Plain.nope
    assert exc_info.value.args == ('nope',)
    assert exc_info.value.name == 'nope'
    assert exc_info.value.obj is Plain
    assert getattr(Plain, 'nope', 'default') == 'default'
    assert not hasattr(Plain, 'nope')
    with pytest.raises(TypeError):
        getattr(Plain, 1)  # type: ignore[call-overload]
    # the Python method, called explicitly:
    assert ModelMetaclass.__getattr__(Plain, '_p') is Plain._p
    with pytest.raises(AttributeError) as exc_info:
        ModelMetaclass.__getattr__(Plain, 'nope')
    assert exc_info.value.args == ('nope',)
    # type(Plain).__getattribute__ is type's: no private attributes fallback there
    with pytest.raises(AttributeError, match="type object 'Plain' has no attribute '_p'"):
        type(Plain).__getattribute__(Plain, '_p')


def test_sub_metaclass_getattr_delegating_to_super() -> None:
    class Meta(ModelMetaclass):
        def __getattr__(cls, item: str) -> Any:
            if item == 'magic':
                return 42
            return super().__getattr__(item)  # type: ignore[misc]

    class Model(BaseModel, metaclass=Meta):
        _priv: int = PrivateAttr(default=7)
        x: int = 1

    assert Model.magic == 42
    assert isinstance(Model._priv, ModelPrivateAttr)
    with pytest.raises(AttributeError) as exc_info:
        Model.does_not_exist
    assert exc_info.value.args == ('does_not_exist',)
    assert exc_info.value.name == 'does_not_exist'
    assert exc_info.value.obj is Model
    assert ''.join(traceback.format_exception_only(AttributeError, exc_info.value)).startswith(
        'AttributeError: does_not_exist'
    )
    assert not hasattr(Model, 'does_not_exist')
    assert getattr(Model, 'nope', 'dflt') == 'dflt'
    # explicit unbound call (pyodmongo style):
    with pytest.raises(AttributeError) as exc_info:
        ModelMetaclass.__getattr__(Model, 'missing')
    assert exc_info.value.args == ('missing',)


def test_sub_metaclass_getattr_replaces_the_fallback() -> None:
    calls: list[str] = []

    class Meta(ModelMetaclass):
        def __getattr__(cls, item: str) -> Any:
            calls.append(item)
            if item.startswith('_') and not item.startswith('__'):
                return f'hooked:{item}'
            raise AttributeError(f'custom-missing:{item}')

    class Model(BaseModel, metaclass=Meta):
        _secret: int = PrivateAttr(default=0)

    calls.clear()
    # In Python, the first `__getattr__()` of the metaclass MRO wins: private attributes go to the hook too.
    assert Model._secret == 'hooked:_secret'
    assert Model._other == 'hooked:_other'
    with pytest.raises(AttributeError, match='custom-missing:zzz'):
        Model.zzz
    assert calls == ['_secret', '_other', 'zzz']


def test_getattr_mixin_after_model_metaclass_is_shadowed() -> None:
    """A co-metaclass `__getattr__()` placed after `ModelMetaclass` in the MRO is never consulted
    (`ModelMetaclass.__getattr__()` comes first and raises), so class creation and misses are unaffected by it.
    """

    class FallbackMeta(type):
        def __getattr__(cls, name: str) -> Any:
            return f'fallback:{name}'

    class RegistryMeta(type):
        registry: dict[str, Any] = {}

        def __getattr__(cls, name: str) -> Any:
            return RegistryMeta.registry[name]  # KeyError for unknown names

    for other in (FallbackMeta, RegistryMeta):

        class Meta(ModelMetaclass, other):  # type: ignore[misc, valid-type]
            pass

        class Model(BaseModel, metaclass=Meta):
            _priv: int = PrivateAttr(default=7)
            x: int = 1

        class Sub(Model):
            y: str = 'a'

        assert isinstance(Model._priv, ModelPrivateAttr)
        with pytest.raises(AttributeError) as exc_info:
            Model.nope
        assert exc_info.value.args == ('nope',)
        assert Model(x=2).x == 2
        assert Sub.model_fields.keys() == {'x', 'y'}

    # The other way around, the co-metaclass `__getattr__()` comes first:
    class Meta2(FallbackMeta, ModelMetaclass):
        pass

    with pytest.raises(AttributeError, match="'str' object has no attribute"):

        class Model2(BaseModel, metaclass=Meta2):
            x: int = 1


def test_getattribute_mixin_after_model_metaclass_runs() -> None:
    log: list[str] = []

    class LoggingMeta(type):
        def __getattribute__(cls, name: str) -> Any:
            if not name.startswith('__'):
                log.append(name)
            return super().__getattribute__(name)

    class MetaAfter(ModelMetaclass, LoggingMeta):
        pass

    class MetaBefore(LoggingMeta, ModelMetaclass):
        pass

    for meta in (MetaAfter, MetaBefore):

        class Model(BaseModel, metaclass=meta):  # type: ignore[misc]
            _priv: int = PrivateAttr(default=7)
            x: int = 1

        log.clear()
        assert list(Model.model_fields) == ['x']
        assert isinstance(Model._priv, ModelPrivateAttr)
        with pytest.raises(AttributeError) as exc_info:
            Model.nope
        assert exc_info.value.args == ('nope',)
        assert log == ['model_fields', '_priv', 'nope']


def test_hookless_sub_metaclass() -> None:
    class Meta(ModelMetaclass):
        def __setattr__(cls, name: str, value: Any) -> None:
            super().__setattr__(name, value)

    class Model(BaseModel, metaclass=Meta):
        model_config = ConfigDict(title='T')
        _priv: int = PrivateAttr(default=7)
        x: int = 1

    assert Model.model_config['title'] == 'T'
    assert isinstance(Model._priv, ModelPrivateAttr)
    with pytest.raises(AttributeError) as exc_info:
        Model.nope
    assert exc_info.value.args == ('nope',)
    assert exc_info.value.obj is Model
    assert Model(x=3).model_dump() == {'x': 3}


def test_replacing_model_metaclass_getattr_at_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Assigning `ModelMetaclass.__getattr__` is honoured for existing and new model classes (on CPython, the
    interpreter recomputes the attribute access slot of the metaclass and its subclasses), and so is restoring it.
    """
    seen: list[str] = []
    original = ModelMetaclass.__dict__['__getattr__']

    def patched(self: type, item: str) -> Any:
        seen.append(item)
        if item == 'answer':
            return 42
        return original(self, item)

    monkeypatch.setattr(ModelMetaclass, '__getattr__', patched)
    assert Plain.answer == 42
    assert isinstance(Plain._p, ModelPrivateAttr)
    with pytest.raises(AttributeError) as exc_info:
        Plain.other
    assert exc_info.value.args == ('other',)

    class New(BaseModel):
        y: int = 0

    assert New.answer == 42
    assert New().y == 0
    assert seen[:3] == ['answer', '_p', 'other']
    assert Plain.model_fields['x'].default == 1  # (present attributes don't involve `__getattr__()`)

    monkeypatch.undo()
    with pytest.raises(AttributeError) as exc_info:
        Plain.answer
    assert exc_info.value.args == ('answer',)
    with pytest.raises(AttributeError):
        New.answer
    assert isinstance(Plain._p, ModelPrivateAttr)
    if install is not None:
        # the C-level slot can be installed again (idempotent), with the same behaviour:
        install(ModelMetaclass)
        install(ModelMetaclass)
        assert isinstance(Plain._p, ModelPrivateAttr)
        with pytest.raises(AttributeError) as exc_info:
            Plain.answer
        assert exc_info.value.args == ('answer',)


@pytest.mark.skipif(install is None, reason='pydantic-core helper only available on CPython')
def test_install_helper_preconditions() -> None:
    assert install is not None
    message = re.escape('_install_model_metaclass_getattro() expects a heap type deriving from `type`')
    with pytest.raises(TypeError, match=message):
        install(1)
    with pytest.raises(TypeError, match=message):
        install(int)  # not a metaclass
    with pytest.raises(TypeError, match=message):
        install(ABCMeta)  # no `__getattr__()`

    class WithGetattribute(type):
        def __getattribute__(cls, name: str) -> Any:
            return super().__getattribute__(name)

        def __getattr__(cls, name: str) -> Any:
            raise AttributeError(name)

    with pytest.raises(TypeError, match=message):
        install(WithGetattribute)

    class InheritedGetattribute(WithGetattribute):
        def __getattr__(cls, name: str) -> Any:
            raise AttributeError(name)

    with pytest.raises(TypeError, match=message):
        install(InheritedGetattribute)

    class NotAFunction(type):
        __getattr__ = staticmethod(lambda name: name)

    with pytest.raises(TypeError, match=message):
        install(NotAFunction)

    # A standalone metaclass of the right shape gets the same semantics as its Python method:
    class Standalone(type):
        def __getattr__(cls, item: str) -> Any:
            private_attributes = cls.__dict__.get('__private_attributes__')
            if private_attributes and item in private_attributes:
                return private_attributes[item]
            raise AttributeError(item)

    class C(metaclass=Standalone):
        __private_attributes__ = {'_a': 'private a'}
        b = 2

    install(Standalone)
    assert C._a == 'private a'
    assert C.b == 2
    with pytest.raises(AttributeError) as exc_info:
        C.zz
    assert exc_info.value.args == ('zz',)
    assert exc_info.value.obj is C

    class SubStandalone(Standalone):
        def __getattr__(cls, item: str) -> Any:
            return f'sub:{item}'

    class D(C, metaclass=SubStandalone):
        pass

    assert D.zz == 'sub:zz'
    assert D._a == 'sub:_a'
