"""Attribute assignment on model instances: `BaseModel.__setattr__()`/`__delattr__()` are plain Python methods; on
CPython, `pydantic-core` additionally sets an equivalent C-level attribute assignment slot on the model classes
resolving these methods to `BaseModel`'s (when their validator is built; `_install_model_setattro()` does it for a
given class). Whatever the implementation, subclasses overriding these methods (directly, through mixins, or by
assigning them on a class later on), replaced handlers and unusual instance states must behave exactly as with the
Python methods alone.
"""

import functools
import sys
import sysconfig
import warnings
from collections.abc import Mapping
from typing import Any, ClassVar

import pytest
from pydantic_core import _pydantic_core

import pydantic.main as pydantic_main
from pydantic import BaseModel, ConfigDict, PrivateAttr, RootModel, ValidationError, create_model

install = getattr(_pydantic_core, '_install_model_setattro', None)
register = getattr(_pydantic_core, '_register_model_setattr', None)
# The slot is only set on CPython 3.13+ (`object.__setattr__()` refuses instances of classes with a custom C slot
# before), non free-threaded:
SLOT = install is not None and sys.version_info >= (3, 13) and not sysconfig.get_config_var('Py_GIL_DISABLED')


def installed(cls: type[Any]) -> bool:
    """Whether the class has the C slot (always False without the CPython helpers)."""
    return install(cls) if install is not None else False


class Model(BaseModel):
    a: int = 1
    b: str = 'x'
    cv: ClassVar[int] = 5
    _p: int = PrivateAttr(default=0)

    @property
    def prop(self) -> int:
        return self.a * 10

    @prop.setter
    def prop(self, value: int) -> None:
        self.a = value // 10

    @functools.cached_property
    def cached(self) -> int:
        return self.a + 100


def state(m: BaseModel) -> tuple[Any, ...]:
    return dict(m.__dict__), sorted(m.model_fields_set), m.__pydantic_extra__, m.__pydantic_private__


def test_shape() -> None:
    assert type(BaseModel.__dict__['__setattr__']).__name__ == 'function'
    assert type(BaseModel.__dict__['__delattr__']).__name__ == 'function'
    if install is not None:
        assert install(Model) is SLOT
        assert install(BaseModel) is SLOT
        assert install(int) is False
        with pytest.raises(TypeError):
            install(3)
    # `object.__setattr__()` keeps working on instances (Pydantic relies on it):
    m = Model()
    object.__setattr__(m, 'a', 99)
    assert m.a == 99 and m.model_fields_set == set()
    assert Model.model_construct(a=3).a == 3


def test_field_private_property_cached_property() -> None:
    m = Model()
    m.a = 2
    assert state(m) == ({'a': 2, 'b': 'x'}, ['a'], None, {'_p': 0})
    # the memoized handler is the shared model fields one:
    assert Model.__pydantic_setattr_handlers__['a'] is pydantic_main._SIMPLE_SETATTR_HANDLERS['model_field']
    m._p = 7
    assert m.__pydantic_private__ == {'_p': 7}
    m._q = 8  # not a declared private attribute: stored in `__dict__` directly, never memoized
    assert m.__dict__['_q'] == 8 and '_q' not in Model.__pydantic_setattr_handlers__
    m.prop = 50
    assert m.a == 5
    assert m.cached == 105
    m.cached = -1
    assert m.cached == -1 and 'cached' in m.__dict__
    del m.cached
    assert 'cached' not in m.__dict__ and m.cached == 105
    assert sorted(Model.__pydantic_setattr_handlers__) == ['_p', 'a', 'cached', 'prop']


def test_errors() -> None:
    m = Model()
    with pytest.raises(ValueError, match='"Model" object has no field "zzz"'):
        m.zzz = 1
    with pytest.raises(AttributeError, match="'cv' is a ClassVar of `Model`"):
        m.cv = 1
    with pytest.raises(TypeError, match='attribute name must be string'):
        setattr(m, 1, 2)  # type: ignore[call-overload]

    class BadHashStr(str):
        __hash__ = None  # type: ignore[assignment]

    with pytest.raises(TypeError, match='unhashable type'):
        setattr(m, BadHashStr('a'), 3)

    class SubStr(str):
        pass

    setattr(m, SubStr('a'), 11)
    assert m.a == 11


def test_deletion() -> None:
    m = Model()
    m.b = 'y'
    del m.b
    assert 'b' not in m.__dict__
    with pytest.raises(AttributeError, match="'Model' object has no attribute 'b'"):
        m.b
    with pytest.raises(AttributeError, match='b'):  # (`object.__delattr__()`'s message: just the name up to 3.10)
        del m.b
    with pytest.raises(AttributeError, match="'Model' object has no attribute 'nope'"):
        del m.nope
    m._p = 1
    del m._p
    assert m.__pydantic_private__ == {}
    with pytest.raises(AttributeError) as exc_info:
        del m._p
    assert isinstance(exc_info.value.__cause__, KeyError)


def test_frozen_validate_assignment_extra() -> None:
    class Frozen(BaseModel):
        model_config = ConfigDict(frozen=True)
        a: int = 1

    class Assign(BaseModel):
        model_config = ConfigDict(validate_assignment=True)
        a: int = 1

    class Extra(BaseModel):
        model_config = ConfigDict(extra='allow')
        a: int = 1

        def method(self) -> None:
            pass

    assert installed(Frozen) == installed(Assign) == installed(Extra) == SLOT
    f = Frozen()
    with pytest.raises(ValidationError, match='Instance is frozen'):
        f.a = 2
    with pytest.raises(ValidationError, match='Instance is frozen'):
        del f.a
    v = Assign()
    v.a = '5'  # type: ignore[assignment]
    assert v.a == 5
    with pytest.raises(ValidationError, match='Input should be a valid integer'):
        v.a = 'x'  # type: ignore[assignment]
    e = Extra(x=1)  # type: ignore[call-arg]
    e.y = 2  # type: ignore[attr-defined]
    e.x = 3  # type: ignore[attr-defined]
    e.a = 4
    assert state(e) == ({'a': 4}, ['a', 'x', 'y'], {'x': 3, 'y': 2}, None)
    e.method = 5  # type: ignore[method-assign, assignment]
    assert e.__dict__['method'] == 5 and 'method' not in e.__pydantic_extra__  # type: ignore[operator]
    del e.x  # type: ignore[attr-defined]
    assert e.__pydantic_extra__ == {'y': 2}


def test_overrides_and_mixins() -> None:
    calls: list[tuple[str, str]] = []

    class Own(Model):
        def __setattr__(self, name: str, value: Any) -> None:
            calls.append(('own-set', name))
            super().__setattr__(name, value)

        def __delattr__(self, name: str) -> None:
            calls.append(('own-del', name))
            super().__delattr__(name)

    class OwnSub(Own):
        c: int = 3

    class MixinFirst:
        def __setattr__(self, name: str, value: Any) -> None:
            calls.append(('mixin-set', name))
            super().__setattr__(name, value)

    class First(MixinFirst, Model):
        pass

    class MixinLast:
        def __setattr__(self, name: str, value: Any) -> None:
            calls.append(('never', name))
            super().__setattr__(name, value)

    class Last(Model, MixinLast):
        pass

    assert not installed(Own) and not installed(OwnSub) and not installed(First)
    assert installed(Last) == SLOT
    for cls, expected in (
        (Own, [('own-set', 'a'), ('own-set', 'a'), ('own-del', 'a')]),
        (OwnSub, [('own-set', 'a'), ('own-set', 'a'), ('own-del', 'a')]),
        (First, [('mixin-set', 'a'), ('mixin-set', 'a')]),
        (Last, []),
    ):
        instance = cls()
        calls.clear()
        instance.a = 4
        instance.a = 5
        del instance.a
        assert calls == expected
        assert 'a' not in instance.__dict__ and instance.model_fields_set == {'a'}


def test_methods_assigned_on_classes_later() -> None:
    calls: list[tuple[str, str]] = []

    class Later(Model):
        pass

    class LaterSub(Later):
        pass

    later, later_sub = Later(), LaterSub()
    assert installed(Later) == installed(LaterSub) == SLOT
    later.a = 2
    Later.__setattr__ = lambda self, name, value: calls.append(('later', name))  # type: ignore[method-assign, misc]
    assert not installed(Later) and not installed(LaterSub)
    later.a = 3
    later_sub.a = 3
    assert calls == [('later', 'a'), ('later', 'a')] and later.a == 2 and later_sub.a == 1
    del Later.__setattr__
    later.a = 4
    later_sub.a = 4
    assert later.a == later_sub.a == 4
    Later.__delattr__ = lambda self, name: calls.append(('later-del', name))  # type: ignore[method-assign, misc]
    del later.a
    del later_sub.zz  # type: ignore[attr-defined]
    assert calls[-2:] == [('later-del', 'a'), ('later-del', 'zz')] and later.a == 4
    del Later.__delattr__
    del later.a
    assert 'a' not in later.__dict__

    original = BaseModel.__setattr__
    fresh = Model()
    try:
        BaseModel.__setattr__ = lambda self, name, value: calls.append(('global', name))  # type: ignore[method-assign, misc]
        calls.clear()
        fresh.a = 9
        later_sub.a = 9
        assert calls == [('global', 'a'), ('global', 'a')] and fresh.a == 1
    finally:
        BaseModel.__setattr__ = original  # type: ignore[method-assign]
    fresh.a = 21
    assert fresh.a == 21

    class AfterRestore(BaseModel):
        a: int = 0

    instance = AfterRestore()
    instance.a = 1
    assert state(instance) == ({'a': 1}, ['a'], None, None)


def test_subclasses_created_after_method_changes() -> None:
    """Classes created while a base (temporarily) overrides the methods, deep hierarchies, and multiple model bases:
    the slot must reflect what the methods resolve to when each class is created and after each change."""
    calls: list[tuple[str, str]] = []

    class Base(Model):
        pass

    class Deep(Base):
        pass

    class Deeper(Deep):
        pass

    class OtherModel(BaseModel):
        z: int = 0

    class TwoModelBases(Deeper, OtherModel):
        pass

    class PlainMixin:
        pass

    class MixinFirstPlain(PlainMixin, Deeper):
        pass

    for cls in (Base, Deep, Deeper, TwoModelBases, MixinFirstPlain):
        assert installed(cls) == SLOT, cls

    Base.__setattr__ = lambda self, name, value: calls.append(('base', name))  # type: ignore[method-assign, misc]
    try:

        class WhileOverridden(Deeper):
            pass

        class WhileOverriddenTwoBases(OtherModel, Deeper):
            pass

        assert not installed(Deeper) and not installed(WhileOverridden) and not installed(WhileOverriddenTwoBases)
        instance = WhileOverridden()
        instance.a = 3
        other = WhileOverriddenTwoBases()
        other.a = 4
        assert calls == [('base', 'a'), ('base', 'a')] and instance.a == other.a == 1
    finally:
        del Base.__setattr__

    # (the classes created meanwhile resolve the methods to `BaseModel`'s again: CPython recomputed their slot to
    # its generic one, which the helper may replace again; new subclasses get the slot at creation)
    class AfterRestore(WhileOverridden):
        pass

    for cls in (Deeper, WhileOverridden, WhileOverriddenTwoBases, AfterRestore):
        assert installed(cls) == SLOT, cls
    calls.clear()
    instance = AfterRestore()
    instance.a = 5
    assert calls == [] and instance.a == 5 and instance.model_fields_set == {'a'}

    class OwnDel(Deeper):
        def __delattr__(self, name: str) -> None:
            calls.append(('own-del', name))

    class OwnDelSub(OwnDel, OtherModel):
        pass

    assert not installed(OwnDel) and not installed(OwnDelSub)
    sub = OwnDelSub()
    del sub.a
    assert calls == [('own-del', 'a')] and sub.a == 1


def test_replaced_handlers() -> None:
    calls: list[Any] = []

    class Handlers(BaseModel):
        a: int = 0
        b: int = 0

    h = Handlers()
    h.a = 1
    original = pydantic_main._SIMPLE_SETATTR_HANDLERS['model_field']
    try:
        # a replaced module-level handler is used for names memoized from now on only:
        pydantic_main._SIMPLE_SETATTR_HANDLERS['model_field'] = lambda model, name, value: calls.append(
            ('patched', name)
        )  # type: ignore[index]
        h.a = 2
        h.b = 2
        assert calls == [('patched', 'b')] and h.a == 2 and h.b == 0
    finally:
        pydantic_main._SIMPLE_SETATTR_HANDLERS['model_field'] = original  # type: ignore[index]
        Handlers.__pydantic_setattr_handlers__.clear()

    class DictSubclass(dict):  # type: ignore[type-arg]
        def get(self, key: Any, default: Any = None) -> Any:
            calls.append(('dict-get', key))
            return super().get(key, default)

    h.a = 1
    Handlers.__pydantic_setattr_handlers__ = DictSubclass(Handlers.__pydantic_setattr_handlers__)  # type: ignore[assignment]
    calls.clear()
    h.a = 3
    assert calls == [('dict-get', 'a')] and h.a == 3

    class MappingHandlers(Mapping):  # type: ignore[type-arg]
        def __init__(self) -> None:
            self.data: dict[str, Any] = {}

        def __getitem__(self, key: str) -> Any:
            return self.data[key]

        def __iter__(self) -> Any:
            return iter(self.data)

        def __len__(self) -> int:
            return len(self.data)

        def get(self, key: str, default: Any = None) -> Any:
            calls.append(('mapping-get', key))
            return self.data.get(key, default)

        def __setitem__(self, key: str, value: Any) -> None:
            calls.append(('mapping-set', key))
            self.data[key] = value

    Handlers.__pydantic_setattr_handlers__ = MappingHandlers()  # type: ignore[assignment]
    calls.clear()
    h.a = 4
    h.a = 5
    assert calls == [('mapping-get', 'a'), ('mapping-set', 'a'), ('mapping-get', 'a')] and h.a == 5

    Handlers.__pydantic_setattr_handlers__ = {'a': None}  # type: ignore[dict-item]
    h.a = 6
    assert h.a == 6 and Handlers.__pydantic_setattr_handlers__['a'] is original

    Handlers.__pydantic_setattr_handlers__ = {'a': lambda model, name, value: calls.append(('custom', value))}
    h.a = 7
    assert calls[-1] == ('custom', 7) and h.a == 6

    Handlers.__pydantic_setattr_handlers__ = {'a': 42}  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="'int' object is not callable"):
        h.a = 8

    Handlers.__pydantic_setattr_handlers__ = {}
    h.__dict__['__pydantic_setattr_handlers__'] = {'a': lambda model, name, value: calls.append(('shadow', value))}
    h.a = 9
    assert calls[-1] == ('shadow', 9)
    del h.__dict__['__pydantic_setattr_handlers__']

    del Handlers.__pydantic_setattr_handlers__
    with pytest.raises(AttributeError, match="'Handlers' object has no attribute '__pydantic_setattr_handlers__'"):
        h.a = 10
    Handlers.__pydantic_setattr_handlers__ = {}


def test_setattr_handler_override_and_odd_instance_states() -> None:
    calls: list[Any] = []

    class Override(BaseModel):
        a: int = 0

        def _setattr_handler(self, name: str, value: Any) -> Any:
            calls.append(name)
            return None if name == 'skip' else super()._setattr_handler(name, value)  # type: ignore[misc]

    o = Override()
    o.a = 1
    o.a = 2
    o.skip = 3  # type: ignore[attr-defined]
    assert calls == ['a', 'skip'] and o.a == 2 and not hasattr(o, 'skip')

    class SetSubclass(set):  # type: ignore[type-arg]
        def add(self, item: Any) -> None:
            calls.append(('add', item))
            super().add(item)

    plain = Model()
    plain.a = 1
    object.__setattr__(plain, '__pydantic_fields_set__', SetSubclass())
    plain.a = 2
    assert calls[-1] == ('add', 'a') and plain.model_fields_set == {'a'}
    object.__setattr__(plain, '__pydantic_fields_set__', frozenset())
    with pytest.raises(AttributeError, match="'frozenset' object has no attribute 'add'"):
        plain.a = 3

    half = Model.__new__(Model)
    with pytest.raises(AttributeError, match="object has no attribute '__pydantic_fields_set__'"):
        half.a = 1

    class DictProperty(BaseModel):
        a: int = 0

        @property
        def __dict__(self):  # type: ignore[override]
            return {'a': -1}

    with pytest.raises(AttributeError):
        DictProperty.model_construct().a = 1

    class Loud(BaseModel):
        a: int = 0
        log: ClassVar[list[str]] = []

        def __getattribute__(self, name: str) -> Any:
            if name in ('__pydantic_setattr_handlers__', '__dict__', '__pydantic_fields_set__', '_setattr_handler'):
                Loud.log.append(name)
            return object.__getattribute__(self, name)

    loud = Loud()
    Loud.log.clear()
    loud.a = 1  # first assignment: handler resolved through `_setattr_handler()`, then memoized
    loud.a = 2  # memoized
    assert Loud.log == [
        '__pydantic_setattr_handlers__',
        '_setattr_handler',
        '__dict__',
        '__pydantic_fields_set__',
        '__pydantic_setattr_handlers__',
        '__pydantic_setattr_handlers__',
        '__dict__',
        '__pydantic_fields_set__',
    ]


def test_root_generic_dynamic_models() -> None:
    class Root(RootModel[list[int]]):
        pass

    r = Root([1])
    r.root = [2]
    assert r.model_dump() == [2]
    with pytest.raises(ValueError, match='"Root" object has no field "other"'):
        r.other = 1  # type: ignore[attr-defined]

    Dynamic = create_model('Dynamic', x=(int, 0))
    d = Dynamic()
    d.x = 5
    assert state(d) == ({'x': 5}, ['x'], None, None)

    Plain = type('Plain', (Model,), {'__annotations__': {'z': int}, 'z': 0})
    assert installed(Plain) == installed(Dynamic) == SLOT
    p = Plain()
    p.z = 5
    p.a = 6
    assert state(p) == ({'a': 6, 'b': 'x', 'z': 5}, ['a', 'z'], None, {'_p': 0})

    m = Model()
    m.__class__ = create_model('Model2', __base__=Model)
    m.a = 5
    assert type(m).__name__ == 'Model2' and m.a == 5


@pytest.mark.skipif(register is None, reason='CPython helper')
def test_register_argument_checks() -> None:
    handler = pydantic_main._SIMPLE_SETATTR_HANDLERS['model_field']
    with pytest.raises(TypeError):
        register(int, handler)
    with pytest.raises(TypeError):
        register(Model, handler)  # no `__setattr__` in its own namespace
    with pytest.raises(TypeError):
        register(BaseModel, 3)
    with pytest.raises(TypeError):
        register(BaseModel)


class _DelattrKey(str):
    """A class namespace key comparing equal to `'__delattr__'`, running `action` (once armed) when compared with it --
    which happens during lookups of that name in the MRO."""

    armed = False
    action: ClassVar[Any] = None

    def __hash__(self) -> int:
        return hash('__delattr__')

    def __eq__(self, other: object) -> bool:
        cls = type(self)
        if cls.armed and str.__eq__(other, '__delattr__'):  # type: ignore[arg-type]
            cls.armed = False
            cls.action()
        return str.__eq__(self, other)  # type: ignore[arg-type]


def test_class_modified_during_install_lookups() -> None:
    """A `__setattr__()` assigned to the class by code running in the middle of the lookups deciding about the slot is
    in effect like any other."""
    fired: list[Any] = []
    holder: dict[str, Any] = {}

    def custom_setattr(self: Any, name: str, value: Any) -> None:
        fired.append(('custom __setattr__', name, value))
        object.__setattr__(self, name, value)

    def action() -> None:
        holder['cls'].__setattr__ = custom_setattr

    _DelattrKey.action = staticmethod(action)

    class Parent(BaseModel):
        a: int = 0

        @classmethod
        def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
            holder['cls'] = cls
            cls.touch = 1  # type: ignore[attr-defined]
            _DelattrKey.armed = True

    ns = {
        '__module__': __name__,
        '__qualname__': 'Child',
        '__annotations__': {'b': int},
        'b': 1,
        _DelattrKey('zzz'): lambda self: None,
    }
    Child = type(Parent)('Child', (Parent,), ns)
    _DelattrKey.armed = False
    if '__setattr__' not in Child.__dict__:
        # (the lookups didn't compare keys: nothing ran)
        Child.__setattr__ = custom_setattr
    assert Child.__dict__['__setattr__'] is custom_setattr
    c = Child()
    fired.clear()
    c.a = 5
    assert fired == [('custom __setattr__', 'a', 5)] and c.a == 5


def _traced_handler(model: BaseModel, name: str, val: Any) -> None:
    # (same globals as the original: those of `pydantic.main`)
    warnings.warn(f'traced handler: {name}')
    model.__dict__[name] = val
    model.__pydantic_fields_set__.add(name)


def _traced_setattr(self: BaseModel, name: str, value: Any) -> None:
    warnings.warn(f'traced __setattr__: {name}')
    _object_setattr(self, name, value)  # type: ignore[name-defined] # noqa: F821


def test_functions_code_replaced() -> None:
    """Code reloaders replace the `__code__` of functions in place: what runs then is the new code, for the memoized
    handler as for `__setattr__()` itself."""

    class Fresh(Model):
        pass

    def messages(caught: list[warnings.WarningMessage]) -> list[str]:
        return [str(w.message) for w in caught]

    handler = pydantic_main._model_field_setattr_handler
    original = handler.__code__
    m = Fresh()
    m.a = 2
    try:
        handler.__code__ = _traced_handler.__code__
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m.a = 3
            m.b = 'y'
            m.b = 'z'
        assert (m.a, m.b) == (3, 'z')
        # (`__setattr__()` handles the first assignment of a name for the class through what `_setattr_handler()`
        # returns, and may inline the memoized handler for the next ones: at least the former runs the function)
        assert 'traced handler: b' in messages(caught) and set(messages(caught)) <= {
            'traced handler: a',
            'traced handler: b',
        }
        if SLOT and installed(Fresh):
            assert messages(caught) == ['traced handler: a', 'traced handler: b', 'traced handler: b']
    finally:
        handler.__code__ = original
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        m.a = 4
    assert m.a == 4 and messages(caught) == []
    original = BaseModel.__setattr__.__code__
    try:
        BaseModel.__setattr__.__code__ = _traced_setattr.__code__
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m.a = 5
        assert m.a == 5 and messages(caught) == ['traced __setattr__: a']
    finally:
        BaseModel.__setattr__.__code__ = original
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        m.a = 6
    assert m.a == 6 and messages(caught) == [] and m.model_fields_set == {'a', 'b'}
