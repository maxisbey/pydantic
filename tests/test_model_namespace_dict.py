"""The class namespace mapping returned by `ModelMetaclass.__prepare__()` has a native implementation
(from `pydantic-core`, on CPython) and a pure Python one; both must behave the same."""

import gc
import sys
import warnings
import weakref

import pytest

from pydantic import BaseModel, field_validator
from pydantic._internal import _model_construction
from pydantic._internal._decorators import PydanticDescriptorProxy

python_impl = _model_construction._PythonModelNamespaceDict
implementations = [python_impl]
if _model_construction._ModelNamespaceDict is not python_impl:
    implementations.append(_model_construction._ModelNamespaceDict)


@pytest.fixture(params=implementations, ids=lambda impl: impl.__module__)
def impl(request, monkeypatch):
    monkeypatch.setattr(
        _model_construction.ModelMetaclass, '__prepare__', classmethod(lambda cls, *a, **kw: request.param())
    )
    return request.param


def make_proxy(decorator_repr: str = '@field_validator') -> PydanticDescriptorProxy:
    class Info:
        pass

    info = Info()
    info.decorator_repr = decorator_repr
    return PydanticDescriptorProxy(wrapped=classmethod(lambda cls, v: v), decorator_info=info)


def test_used_by_prepare():
    if sys.implementation.name == 'cpython':
        assert _model_construction._ModelNamespaceDict.__module__ == 'pydantic_core._pydantic_core'
    ns = _model_construction.ModelMetaclass.__prepare__('M', (BaseModel,))
    assert type(ns) is _model_construction._ModelNamespaceDict
    assert isinstance(ns, dict) and len(ns) == 0


def test_dict_behavior(impl):
    ns = impl()
    assert isinstance(ns, dict) and dict(ns) == {}
    ns['a'] = 1
    ns['b'] = 2
    ns['a'] = 3
    del ns['b']
    assert dict(ns) == {'a': 3}
    with pytest.raises(KeyError):
        del ns['b']
    with pytest.raises(TypeError):
        ns[[]] = 1
    assert impl(x=1) == {'x': 1}
    assert impl({'y': 2}) == {'y': 2}
    assert impl([('z', 3)]) == {'z': 3}
    assert gc.is_tracked(ns)
    assert weakref.ref(ns)() is ns
    ns.some_attribute = 1
    assert ns.__dict__ == {'some_attribute': 1}

    class Sub(impl):  # type: ignore[misc,valid-type]
        def __setitem__(self, k, v):
            super().__setitem__(k, (v,))

    sub = Sub(a=0)
    sub['b'] = 1
    assert sub == {'a': 0, 'b': (1,)}


def test_items_released(impl):
    class Value:
        pass

    value = Value()
    ref = weakref.ref(value)
    ns = impl()
    ns['v'] = value
    ns['self'] = ns
    del value, ns
    gc.collect()
    assert ref() is None


def test_override_warning(impl):
    ns = impl()
    proxy = make_proxy('@my_decorator')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ns['f'] = proxy
        ns['f'] = proxy  # same object: fine
        ns['g'] = 0
        ns['g'] = make_proxy()  # previous value not a proxy: fine

    with pytest.warns(UserWarning, match='^`f` overrides an existing Pydantic `@my_decorator` decorator$') as record:
        ns['f'] = 1
    assert ns['f'] == 1
    assert record[0].filename == __file__

    dict.__setitem__(ns, 'f', proxy)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(UserWarning):
            ns['f'] = 2
    # The warning turned into an error propagated before the item was set:
    assert ns['f'] is proxy


def test_override_warning_in_class_body(impl):
    with pytest.warns(
        UserWarning, match='`val_x` overrides an existing Pydantic `@field_validator` decorator'
    ) as record:

        class Model(BaseModel):
            x: int

            @field_validator('x')
            @classmethod
            def val_x(cls, v: int) -> int:
                return v + 1

            def val_x(self) -> None:  # noqa: F811  # <override line marker>
                pass

    with open(__file__, encoding='utf8') as f:
        override_line = next(
            number for number, line in enumerate(f, start=1) if line.rstrip().endswith('# <override line marker>')
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert record[0].lineno == override_line
    assert Model(x=1).x == 1
