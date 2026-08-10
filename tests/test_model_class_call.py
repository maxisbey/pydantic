"""Instantiation of model classes: on CPython 3.12+, `pydantic-core` gives model classes a vectorcall function doing what
`type.__call__()` does for them. Whatever the implementation, everything observable about calling a model class -- which
`__init__` runs, modified classes -- must be what the plain Python definitions give.
"""

import gc
import sys

import pytest
from pydantic_core import SchemaValidator, core_schema

from pydantic import BaseModel, ConfigDict


class _NamespaceKey(str):
    """A class namespace key comparing equal to `name`, running `action` (once armed) when compared with it -- which
    happens during lookups of `name` in the MRO."""

    armed = False
    action = None

    def __new__(cls, value, name):
        self = super().__new__(cls, value)
        self.name = name
        return self

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        cls = type(self)
        if cls.armed and str.__eq__(other, self.name):
            cls.armed = False
            cls.action()
        return str.__eq__(self, other)


def _make_child(parent: type[BaseModel], key: str) -> type[BaseModel]:
    ns = {
        '__module__': __name__,
        '__qualname__': 'Child',
        '__annotations__': {'b': int},
        'b': 1,
        key: lambda self: None,
    }
    return type(parent)('Child', (parent,), ns)


def test_class_modified_during_init_lookup() -> None:
    """The `__init__` that runs is the one in the MRO when the class is called, even if the class gets modified by code
    running in the middle of the interpreter's own lookups."""
    fired = []

    class Parent(BaseModel):
        a: int = 0

    def evil_init(self, **kwargs):
        fired.append(('evil_init', kwargs))
        BaseModel.__init__(self, **kwargs)

    class K(_NamespaceKey):
        pass

    def action():
        fired.append('patch')
        Parent.__init__ = evil_init

    K.action = staticmethod(action)
    Child = _make_child(Parent, K('zzz_not_a_field', '__pydantic_validator__'))
    assert Child(a=1, b=2).a == 1
    Child.some_class_attr = 1
    K.armed = True
    Child(a=1, b=2)
    patched_during_first = fired == ['patch'] or fired == ['patch', ('evil_init', {'a': 1, 'b': 2})]
    assert patched_during_first, fired
    fired.clear()
    # from now on `evil_init` is `Child`'s `__init__`
    Child(a=1, b=2)
    assert fired == [('evil_init', {'a': 1, 'b': 2})]
    fired.clear()
    Parent(a=5)
    assert fired == [('evil_init', {'a': 5})]


def test_validator_replaced_during_lookup() -> None:
    """The class-level validator getting replaced (and the previous one freed) by code running in the middle of the
    lookups preceding an instantiation: no stale object gets used."""

    class Parent(BaseModel):
        a: int = 0

    replacement = SchemaValidator(
        core_schema.model_schema(
            Parent,
            core_schema.model_fields_schema(
                {'a': core_schema.model_field(core_schema.with_default_schema(core_schema.int_schema(), default=12345))}
            ),
        )
    )

    class K(_NamespaceKey):
        pass

    def action():
        Child.__pydantic_validator__ = replacement
        gc.collect()

    K.action = staticmethod(action)
    Child = _make_child(Parent, K('zzz', '__getattribute__'))
    assert Child(a=1, b=2).__dict__ == {'a': 1, 'b': 2}
    Child.some_class_attr = 1
    K.armed = True
    first, second = Child(b=2), Child(b=3)
    assert not K.armed
    assert Child.__pydantic_validator__ is replacement
    assert 'a' in first.__dict__ and first.__dict__ == second.__dict__


def test_invalid_keyword_names_plain_classes() -> None:
    """Classes given as `cls` of a hand-written model schema that couldn't be initialized like models anyway (no Python
    `__init__`) are called exactly as before."""

    class Plain:
        pass

    class WithDel:
        def __del__(self):
            pass

    for cls in (Plain, WithDel):
        SchemaValidator(core_schema.model_schema(cls, core_schema.model_fields_schema({})))
    gc.collect()
    with pytest.raises(TypeError, match=r'Plain\(\) takes no arguments'):
        Plain(**{1: 2})  # type: ignore[misc]
    with pytest.raises(TypeError, match=r'WithDel\(\) takes no arguments'):
        WithDel(**{1: 2})  # type: ignore[misc]

    class M(BaseModel):
        model_config = ConfigDict(extra='allow')

    with pytest.raises(TypeError, match='keywords must be strings'):
        M(**{1: 2})  # type: ignore[misc]


def test_subclass_init_assigned_from_within_a_base_namespace_lookup() -> None:
    """A key in a *base* namespace, met while `__init__` is looked up along the MRO of the subclass being called, that
    assigns `__init__` on that subclass: the lookup in progress may still find the previous function (so may the
    interpreter's, whose type attribute cache can even serve it for a while on some versions), but nothing stale
    outlives that -- once the interpreter itself sees the assigned function, calling the class runs it."""
    fired = []

    def evil_init(self, **kwargs):
        fired.append(('evil_init', kwargs))
        kwargs['a'] = -1
        BaseModel.__init__(self, **kwargs)

    class K(_NamespaceKey):
        pass

    def action():
        fired.append('patch')
        Child.__init__ = evil_init

    K.action = staticmethod(action)
    Parent = type(BaseModel)(
        'Parent',
        (BaseModel,),
        {'__module__': __name__, '__annotations__': {'a': int}, 'a': 0, K('zzz', '__init__'): lambda self: None},
    )

    class Child(Parent):
        b: int = 0

    assert Child(a=1, b=2).model_dump() == {'a': 1, 'b': 2} and fired == []
    Child.some_class_attr = 1
    K.armed = True
    first = Child(a=1, b=2)
    assert not K.armed and fired[0] == 'patch'
    assert (first.a, fired[1:]) in ((1, []), (-1, [('evil_init', {'a': -1, 'b': 2})]))
    # (the interpreter's type attribute cache emptied)
    getattr(sys, '_clear_internal_caches', sys._clear_type_cache)()
    fired.clear()
    assert Child(a=1, b=2).a == -1 and fired == [('evil_init', {'a': -1, 'b': 2})]
    fired.clear()
    Child.other_class_attr = 2
    assert Child(a=3, b=4).a == -1 and fired == [('evil_init', {'a': -1, 'b': 4})]
    assert Parent(a=5).a == 5
