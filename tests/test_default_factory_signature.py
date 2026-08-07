"""`takes_validated_data_argument()` memoizes its answer for immutable types only (their signature can't change)."""

import collections
import functools

import pytest

from pydantic import BaseModel, Field
from pydantic._internal import _fields
from pydantic._internal._fields import takes_validated_data_argument


@pytest.mark.parametrize(
    'factory',
    [list, dict, set, frozenset, tuple, str, int, float, bytes, object, collections.deque, collections.OrderedDict],
)
def test_immutable_types_memoized(factory):
    _fields._immutable_types_taking_validated_data.pop(factory, None)
    assert takes_validated_data_argument(factory) is False
    assert _fields._immutable_types_taking_validated_data[factory] is False
    # Second call is served from the memo and gives the same answer:
    assert takes_validated_data_argument(factory) is False


def test_mutable_callables_not_memoized():
    class Factory:
        def __init__(self) -> None:
            pass

    def no_arg():
        return 1

    def one_arg(data):
        return data['a']

    for f in (Factory, no_arg, one_arg, lambda: 1, lambda d: d, functools.partial(dict, a=1)):
        before = dict(_fields._immutable_types_taking_validated_data)
        takes_validated_data_argument(f)
        assert _fields._immutable_types_taking_validated_data == before

    assert takes_validated_data_argument(no_arg) is False
    assert takes_validated_data_argument(one_arg) is True
    assert takes_validated_data_argument(Factory) is False

    # A (mutable) class whose signature changes afterwards is re-inspected:
    class Changing:
        def __init__(self) -> None:
            pass

    assert takes_validated_data_argument(Changing) is False
    Changing.__init__ = lambda self, data: None
    assert takes_validated_data_argument(Changing) is True


def test_memo_is_bounded():
    memo = _fields._immutable_types_taking_validated_data
    memo.clear()
    memo.update({type(f'T{i}', (), {}): False for i in range(256)})
    assert takes_validated_data_argument(list) is False
    assert memo == {list: False}


def test_builtin_default_factories_in_model():
    class Model(BaseModel):
        a: list[int] = Field(default_factory=list)
        b: dict[str, int] = Field(default_factory=dict)
        c: int = Field(default_factory=lambda data: len(data['a']) + len(data['b']))

    assert Model(a=[1, 2], b={'x': 1}).c == 3
    assert Model().model_dump() == {'a': [], 'b': {}, 'c': 0}
    assert Model.model_fields['a'].default_factory_takes_validated_data is False
    assert Model.model_fields['c'].default_factory_takes_validated_data is True
