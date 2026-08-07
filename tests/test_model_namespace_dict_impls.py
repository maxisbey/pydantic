"""The namespace of model class bodies (`ModelMetaclass.__prepare__()`) is a `dict` warning when a Pydantic
decorator gets overridden; `pydantic-core` implements it on CPython, the pure Python version being the fallback.
Both must behave the same."""

import warnings
from typing import Any

import pytest

from pydantic import BaseModel, computed_field, field_serializer, field_validator
from pydantic._internal import _model_construction
from pydantic._internal._model_construction import ModelMetaclass, _ModelNamespaceDict, _PythonModelNamespaceDict

_IMPLEMENTATIONS: list[type[dict]] = [_PythonModelNamespaceDict]
if _ModelNamespaceDict is not _PythonModelNamespaceDict:
    _IMPLEMENTATIONS.append(_ModelNamespaceDict)


def test_prepare_returns_namespace_dict() -> None:
    namespace = ModelMetaclass.__prepare__('Model', (BaseModel,))
    assert type(namespace) is _ModelNamespaceDict
    assert isinstance(namespace, dict)
    assert namespace == {}


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_dict_behavior(impl_index: int) -> None:
    cls = _IMPLEMENTATIONS[impl_index]
    d: Any = cls()
    d['a'] = 1
    d['a'] = 2
    d['b'] = None
    d['b'] = 3  # (falsy existing value)
    assert d == {'a': 2, 'b': 3}
    del d['a']
    assert d == {'b': 3}
    with pytest.raises(KeyError):
        del d['missing']
    assert d.get('missing') is None
    assert list(d.items()) == [('b', 3)]
    assert dict(d) == {'b': 3}
    d.update({'c': 4})
    assert d.pop('c') == 4
    assert cls({'x': 1}, y=2) == {'x': 1, 'y': 2}


def _model_source(metaclass_expr: str) -> str:
    return f"""
class Model(BaseModel{metaclass_expr}):
    x: int = 1

    @field_validator('x')
    @classmethod
    def val_x(cls, v):
        return v

    @property
    def prop(self):
        return 1

    @prop.setter
    def prop(self, value):  # rebinding a non Pydantic name doesn't warn
        pass

    def val_x(self):  # line 18: overrides the validator
        pass
"""


def _make_metaclass(namespace_cls: type[dict]) -> type:
    class Meta(ModelMetaclass):
        @classmethod
        def __prepare__(cls, *args: Any, **kwargs: Any) -> dict:
            return namespace_cls()

    return Meta


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_override_warning(impl_index: int) -> None:
    meta = _make_metaclass(_IMPLEMENTATIONS[impl_index])
    globalns = {'BaseModel': BaseModel, 'field_validator': field_validator, 'Meta': meta}
    code = compile(_model_source(', metaclass=Meta'), '<namespace test>', 'exec')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        exec(code, globalns)
    assert [(str(w.message), w.category, w.filename, w.lineno) for w in caught] == [
        ('`val_x` overrides an existing Pydantic `@field_validator` decorator', UserWarning, '<namespace test>', 18)
    ]


def test_override_warning_default_metaclass() -> None:
    globalns = {'BaseModel': BaseModel, 'field_validator': field_validator}
    code = compile(_model_source(''), '<namespace test>', 'exec')
    with pytest.warns(UserWarning, match='`val_x` overrides an existing Pydantic `@field_validator` decorator') as w:
        exec(code, globalns)
    assert (w[0].filename, w[0].lineno) == ('<namespace test>', 18)


@pytest.mark.parametrize('impl_index', range(len(_IMPLEMENTATIONS)))
def test_no_warning_when_rebinding_to_the_same_object(impl_index: int) -> None:
    meta = _make_metaclass(_IMPLEMENTATIONS[impl_index])

    with warnings.catch_warnings():
        warnings.simplefilter('error')

        class Model(BaseModel, metaclass=meta):
            x: int = 1

            @field_serializer('x')
            def ser_x(self, v):
                return v

            ser_x = ser_x  # noqa: PLW0127

            @computed_field
            @property
            def double(self) -> int:
                return 2 * self.x

    assert Model(x=2).model_dump() == {'x': 2, 'double': 4}


def test_fallback_class_is_used_consistently() -> None:
    # Whatever the implementation, the metaclass uses `_ModelNamespaceDict`:
    assert _model_construction.ModelMetaclass.__prepare__('M', ()).__class__ is _ModelNamespaceDict
