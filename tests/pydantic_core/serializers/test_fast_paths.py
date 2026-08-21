"""Behaviour pinned down around the serializer's fast paths (field matching by identity, JSON-mode dict keys,
copy-and-patch dicts, union choice gating): the shortcuts must be indistinguishable
from the general routes they stand in for."""

from __future__ import annotations

import dataclasses
import warnings
from collections import OrderedDict
from typing import Any

import pytest
from pydantic_core import PydanticSerializationError, SchemaSerializer, core_schema


class Model:
    __slots__ = '__dict__', '__pydantic_extra__', '__pydantic_fields_set__', '__pydantic_private__'

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def model_serializer(cls, fields: dict[str, Any], **kwargs) -> SchemaSerializer:
    return SchemaSerializer(
        core_schema.model_schema(
            cls,
            core_schema.model_fields_schema({k: core_schema.model_field(v) for k, v in fields.items()}),
            **kwargs,
        )
    )


class A(Model):
    pass


A_FIELDS = {
    'a': core_schema.int_schema(),
    'b': core_schema.with_default_schema(core_schema.nullable_schema(core_schema.str_schema()), default=None),
    'c': core_schema.with_default_schema(core_schema.str_schema(), default='c'),
}


def test_fields_out_of_schema_order_and_foreign_keys():
    s = model_serializer(A, A_FIELDS)
    # keys in schema order, being the same objects as the schema's
    assert s.to_python(A(a=1, b='x', c='y')) == {'a': 1, 'b': 'x', 'c': 'y'}
    # reordered instance dict: output follows the instance dict
    m = A(c='y', a=1, b=None)
    assert list(s.to_python(m)) == ['c', 'a', 'b']
    assert list(s.to_python(m, exclude_none=True)) == ['c', 'a']
    assert s.to_json(m) == b'{"c":"y","a":1,"b":null}'
    # equal but distinct (non-interned) key objects
    m = A()
    m.__dict__[''.join(['a', ''])] = 2
    m.__dict__['bb'[:1]] = 'x'
    m.__dict__[str(b'c', 'ascii')] = 'z'
    assert s.to_python(m) == {'a': 2, 'b': 'x', 'c': 'z'}
    # unknown keys are dropped, a missing one is fine outside of strict union checks
    m = A(a=1, zzz=2)
    assert s.to_python(m) == {'a': 1}
    # a non-str key is still an error
    m = A(a=1)
    m.__dict__[5] = 'five'
    with pytest.raises(TypeError, match="'int' object"):
        s.to_python(m)


def test_repeated_field_name_last_definition_wins():
    s = SchemaSerializer(
        core_schema.model_schema(
            A,
            core_schema.model_fields_schema(
                OrderedDict(
                    [
                        ('a', core_schema.model_field(core_schema.int_schema(), serialization_alias='first')),
                        ('b', core_schema.model_field(core_schema.int_schema())),
                    ]
                )
            ),
        )
    )
    assert s.to_python(A(a=1, b=2), by_alias=True) == {'first': 1, 'b': 2}


def test_dict_json_keys_passthrough_and_fallbacks():
    s = SchemaSerializer(core_schema.dict_schema(core_schema.str_schema(), core_schema.any_schema()))
    any_s = SchemaSerializer(core_schema.any_schema())

    class MyStr(str):
        pass

    d = {'plain': 1, MyStr('sub'): 2, 'sur\ud800': 3, 4: 4}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = s.to_python(d, mode='json')
    assert out == {'plain': 1, 'sub': 2, 'sur���': 3, '4': 4}
    assert [type(k) for k in out] == [str, str, str, str]
    # inference raises on a lone surrogate key rather than replacing it
    with pytest.raises(UnicodeEncodeError):
        any_s.to_python({'sur\ud800': 3}, mode='json')
    assert any_s.to_python({'a': {'b': [1, {'c': None}]}}, mode='json') == {'a': {'b': [1, {'c': None}]}}


def test_dict_copy_and_patch_equivalence():
    any_s = SchemaSerializer(core_schema.any_schema())
    typed = SchemaSerializer(core_schema.dict_schema(core_schema.str_schema(), core_schema.any_schema()))
    inner = {'y': 2.5, 'z': [1, (2, 3)]}
    d = {'a': 1, 'b': inner, 3: 'int key', 'c': b'bytes', ('t', 1): {'u': None}}
    expected_json = {'a': 1, 'b': {'y': 2.5, 'z': [1, [2, 3]]}, '3': 'int key', 'c': 'bytes', 't,1': {'u': None}}
    for ser in (any_s, typed):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = ser.to_python(d, mode='json')
        assert out == expected_json
        assert list(out) == list(expected_json)
        # containers are new, in either mode
        assert out['b'] is not inner and out['b']['z'] is not inner['z']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out_py = ser.to_python(d)
        assert out_py == d and out_py is not d and out_py['b'] is not inner
    # an empty dict comes back as a new one too
    e = {}
    assert any_s.to_python(e) == {} and any_s.to_python(e) is not e

    # dict subclasses go entry by entry over their raw entries, whatever they override
    class Hiding(dict):
        def keys(self):
            return []

        def __iter__(self):
            return iter([])

        def copy(self):
            return {}

    h = Hiding(k=1, j={'n': Hiding(m=2)})
    assert any_s.to_python(h, mode='json') == {'k': 1, 'j': {'n': {'m': 2}}}
    assert type(any_s.to_python(h)) is dict
    # filtering still applies (and takes the general route)
    assert typed.to_python({'a': 1, 'b': 2}, exclude={'a'}) == {'b': 2}
    assert any_s.to_python({'a': {'x': 1, 'y': 2}}, mode='json', exclude={'a': {'x'}}) == {'a': {'y': 2}}


def test_dict_copy_and_patch_key_with_changed_hash():
    """A key whose hash changed while in the dict (in breach of the protocol) can't have its value patched in a copy,
    where it sits under its old hash: the output is built entry by entry then, one entry per key as ever."""

    class Tag:
        def __init__(self, name):
            self.name = name

        def __hash__(self):
            return hash(self.name)

        def __eq__(self, other):
            return isinstance(other, Tag) and other.name == self.name

    any_s = SchemaSerializer(core_schema.any_schema())
    typed = SchemaSerializer(core_schema.dict_schema(core_schema.any_schema(), core_schema.any_schema()))
    for i in range(20):
        first, t = Tag(f'first{i}'), Tag(f'draft{i}')
        d = {first: (1, 2), 'x': 0, t: ['v1'], 'other': {'y': 1}}
        first.name, t.name = f'begun{i}', f'final{i}'
        for out in (any_s.to_python(d), typed.to_python(d)):
            assert len(out) == 4
            assert list(out) == [first, 'x', t, 'other']
            assert list(out.values()) == [(1, 2), 0, ['v1'], {'y': 1}]
            assert out[t] == ['v1'] and out[t] is not list(d.values())[2]


def test_inferred_float_json():
    any_s = SchemaSerializer(core_schema.any_schema())
    null_s = SchemaSerializer(core_schema.any_schema(), core_schema.CoreConfig(ser_json_inf_nan='null'))

    class MyFloat(float):
        pass

    const_s = SchemaSerializer(core_schema.any_schema(), core_schema.CoreConfig(ser_json_inf_nan='constants'))

    out = const_s.to_python([1.5, MyFloat(2.5), float('inf')], mode='json')
    assert out == [1.5, 2.5, float('inf')] and [type(v) for v in out] == [float, float, float]
    for ser in (any_s, null_s):  # ('null' being the default)
        assert ser.to_python([1.5, MyFloat(2.5), float('nan'), float('-inf')], mode='json') == [1.5, 2.5, None, None]


def test_deep_nesting_depth_limit_unchanged():
    any_s = SchemaSerializer(core_schema.any_schema())
    deep = 'leaf'
    for _ in range(254):
        deep = {'k': deep}
    # 254 nested dicts around a leaf serialize...
    assert isinstance(any_s.to_python(deep, mode='json'), dict)
    # ... one more does not, in JSON mode
    with pytest.raises(ValueError, match=r'Circular reference detected \(depth exceeded\)'):
        any_s.to_python({'k': deep}, mode='json')
    with pytest.raises(PydanticSerializationError, match='depth exceeded'):
        any_s.to_json({'k': deep})
    # python mode hands values back as they are at the limit
    assert isinstance(any_s.to_python({'k': deep}), dict)


class B(Model):
    pass


class C(Model):
    pass


@dataclasses.dataclass
class DC:
    x: int = 1


def test_union_gated_choices_errors_and_order():
    a_s = core_schema.model_schema(
        A, core_schema.model_fields_schema({'a': core_schema.model_field(core_schema.int_schema())})
    )
    b_s = core_schema.model_schema(
        B, core_schema.model_fields_schema({'b': core_schema.model_field(core_schema.int_schema())})
    )
    dc_s = core_schema.dataclass_schema(
        DC, core_schema.dataclass_args_schema('DC', [core_schema.dataclass_field('x', core_schema.int_schema())]), ['x']
    )
    s = SchemaSerializer(core_schema.union_schema([a_s, core_schema.int_schema(), dc_s, b_s]))
    assert s.to_python(B(b=2)) == {'b': 2}
    assert s.to_python(A(a=1)) == {'a': 1}
    assert s.to_python(DC(x=3)) == {'x': 3}
    assert s.to_python(7) == 7
    # None goes to inference through the first model choice, silently
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert s.to_python(None) is None

    # a subclass instance is only accepted by the lax second pass
    class SubB(B):
        pass

    assert s.to_python(SubB(b=5)) == {'b': 5}
    # nothing accepts a str: all four choices report, in schema order
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert s.to_python('nope') == 'nope'
    (warning,) = caught
    lines = str(warning.message).splitlines()[1:]
    assert [line.strip().split(' - ')[0] for line in lines] == [
        'PydanticSerializationUnexpectedValue(Expected `A`',
        'PydanticSerializationUnexpectedValue(Expected `int`',
        'PydanticSerializationUnexpectedValue(Expected `DC`',
        'PydanticSerializationUnexpectedValue(Expected `B`',
    ]
    # nested union: the combined error lists every choice in order too
    outer = SchemaSerializer(
        core_schema.union_schema([core_schema.union_schema([a_s, b_s]), core_schema.bool_schema()])
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert outer.to_python(1.5) == 1.5
    message = str(caught[0].message)
    assert message.index('Expected `A`') < message.index('Expected `B`') < message.index('Expected `bool`')
    # JSON keys go through the same gate
    fk = SchemaSerializer(
        core_schema.dict_schema(
            core_schema.union_schema([a_s, b_s, core_schema.int_schema()]), core_schema.int_schema()
        )
    )
    assert fk.to_python({3: 1}, mode='json') == {'3': 1}


def test_model_extra_variants():
    class E(Model):
        pass

    fields = core_schema.model_fields_schema(
        {'a': core_schema.model_field(core_schema.int_schema())}, extra_behavior='allow'
    )
    s = SchemaSerializer(core_schema.model_schema(E, fields, extra_behavior='allow'))
    m = E(a=1)
    m.__pydantic_extra__ = {'x': {'y': 2}}
    assert s.to_python(m) == {'a': 1, 'x': {'y': 2}}
    assert s.to_json(m) == b'{"a":1,"x":{"y":2}}'
    m.__pydantic_extra__ = None
    assert s.to_python(m) == {'a': 1}
    # anything else there still ends up in the fields serializer's fallback
    m.__pydantic_extra__ = 'garbage'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert s.to_python(m) == ({'a': 1}, 'garbage')
    assert 'general-fields' in str(caught[0].message)
    # and so does a model / fields schema pair disagreeing about extras (prebuilt reuse off)
    plain_fields = core_schema.model_fields_schema(
        {'a': core_schema.model_field(core_schema.int_schema())}, extra_behavior='ignore'
    )
    s2 = SchemaSerializer(core_schema.model_schema(E, plain_fields, extra_behavior='allow'), None, False)
    m.__pydantic_extra__ = {'x': 1}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        assert s2.to_python(m) == ({'a': 1}, {'x': 1})


def test_dunder_dict_lookups():
    calls = []

    class Counting(Model):
        def __getattribute__(self, name):
            if name == '__dict__':
                calls.append(name)
            return object.__getattribute__(self, name)

    s = model_serializer(Counting, {'a': core_schema.int_schema()})
    assert s.to_python(Counting(a=1)) == {'a': 1}
    # (asked for once per serialization)
    assert calls == ['__dict__']

    class NoDict:
        __slots__ = ()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert isinstance(s.to_python(NoDict()), NoDict)
    assert 'Counting' in str(caught[0].message)

    class Raising(Model):
        @property
        def __dict__(self):
            raise RuntimeError('boom')

    rs = model_serializer(Raising, {'a': core_schema.int_schema()})
    with pytest.raises(RuntimeError, match='boom'):
        rs.to_python(Raising())
