"""The plain name (`'X'`) and optional name (`'X | None'`) annotation strings are evaluated without compiling code:
the results, errors and side effects must match a code evaluation exactly."""

import builtins
import enum
import sys
import typing
from typing import TypeVar

import pytest

from pydantic import BaseModel
from pydantic._internal import _typing_extra
from pydantic._internal._typing_extra import eval_type, try_eval_type

from .test_annotations_evaluation import reference_eval, structure

T = TypeVar('T')


class Model(BaseModel):
    x: int = 1


class Color(enum.Enum):
    RED = 1


class OrMeta(type):
    calls = 0

    def __or__(cls, other):
        OrMeta.calls += 1
        return 'or-result'


class WithOrMeta(metaclass=OrMeta):
    pass


@pytest.mark.parametrize(
    'annotation',
    [
        'int',
        'Model',
        'Color',
        'T',
        'missing',
        'int | None',
        'Model | None',
        'Color | None',
        'T | None',
        'WithOrMeta',
        'WithOrMeta | None',
        'three',
        'three | None',
        'none',
        'none | None',
        'match',
        'type',
        '_',
        '__debug__',
        'None',
        'True',
        'ﬁ',
        'µ | None',
        'int  | None',
        'int |None',
    ],
)
@pytest.mark.parametrize('builtins_kind', ['module', 'dict', 'missing', 'custom'])
def test_matches_code_evaluation(annotation, builtins_kind):
    def make_globalns():
        ns = {'Model': Model, 'Color': Color, 'T': T, 'WithOrMeta': WithOrMeta, 'three': 3, 'none': None, 'ﬁ': 1}
        if builtins_kind == 'module':
            ns['__builtins__'] = builtins
        elif builtins_kind == 'dict':
            ns['__builtins__'] = builtins.__dict__
        elif builtins_kind == 'custom':
            ns['__builtins__'] = {'int': float}
        return ns

    ref_globalns = make_globalns()
    OrMeta.calls = 0
    try:
        expected = reference_eval(annotation, ref_globalns, {})
    except Exception as e:
        expected = e
    expected_calls = OrMeta.calls

    for lenient in (True, False):
        globalns = make_globalns()
        OrMeta.calls = 0
        try:
            if lenient:
                result, evaluated = try_eval_type(annotation, globalns, {})
            else:
                result, evaluated = eval_type(annotation, globalns, {}), True
        except Exception as e:
            assert isinstance(expected, Exception)
            assert type(e) is type(expected)
            if isinstance(e, NameError):
                assert str(e) == str(expected) and e.name == expected.name
        else:
            if isinstance(expected, NameError):
                assert lenient and not evaluated and isinstance(result, typing.ForwardRef)
            else:
                assert not isinstance(expected, Exception)
                assert evaluated
                assert structure(result) == structure(expected)
        assert OrMeta.calls == expected_calls
        # Same side effect as a code evaluation (which adds the builtins to the globals if missing):
        assert globalns.keys() == ref_globalns.keys()


def test_shadowing_order():
    globalns = {'__builtins__': builtins, 'int': str}
    assert try_eval_type('int', globalns, {}) == (str, True)
    assert try_eval_type('int', globalns, {'int': bytes}) == (bytes, True)
    assert try_eval_type('int | None', globalns, {'int': bytes}) == (bytes | None, True)
    assert try_eval_type('float', globalns, {'int': bytes}) == (float, True)


@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason='`typing` evaluates forward references without code evaluation on 3.14+.'
)
def test_non_dict_namespaces_use_code_evaluation():
    class Locals(dict):
        def __missing__(self, key):
            return complex

    assert try_eval_type('whatever', {'__builtins__': builtins}, Locals()) == (complex, True)
    assert try_eval_type('whatever | None', {'__builtins__': builtins}, Locals()) == (complex | None, True)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason='The code objects cache is specific to older versions.')
def test_plain_names_are_not_compiled():
    _typing_extra._forward_ref_codes.clear()
    globalns = {'__builtins__': builtins, 'Model': Model}
    assert try_eval_type('Model', globalns, {}) == (Model, True)
    assert try_eval_type('Model | None', globalns, {}) == (Model | None, True)
    assert try_eval_type('str', globalns, {}) == (str, True)
    assert 'Model' not in _typing_extra._forward_ref_codes
    assert 'Model | None' not in _typing_extra._forward_ref_codes
    assert 'str' not in _typing_extra._forward_ref_codes
    # Undefined names, keywords and other expressions go through the (cached) code evaluation:
    assert try_eval_type('Undefined', globalns, {})[1] is False
    assert 'Undefined' in _typing_extra._forward_ref_codes
    assert try_eval_type('None', globalns, {}) == (type(None), True)
    assert 'None' in _typing_extra._forward_ref_codes
    assert try_eval_type('dict[str, Model]', globalns, {}) == (dict[str, Model], True)
    assert 'dict[str, Model]' in _typing_extra._forward_ref_codes
