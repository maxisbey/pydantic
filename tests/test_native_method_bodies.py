"""The native bodies `pydantic-core` gives `BaseModel.model_validate()`, `model_validate_json()`, `model_dump()`,
`model_dump_json()` and `TypeAdapter.validate_python()`, `validate_json()`, `dump_python()`, `dump_json()` on CPython
3.12+ (see its `method_bodies` module) must behave exactly like the Python bodies -- which these tests run through
fresh function objects created from the same code -- results, exceptions and warnings alike, and step aside for
anything they don't know: overrides, patched functions or defaults, plugins, mocks of incomplete schemas, unusual
argument types.
"""

from __future__ import annotations

import sys
import types
import warnings
from typing import Any
from unittest import mock

import pytest
from pydantic_core import SchemaSerializer, SchemaValidator, ValidationError, _pydantic_core, core_schema

from pydantic import (
    BaseModel,
    ConfigDict,
    PydanticUserError,
    TypeAdapter,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.plugin import PydanticPluginProtocol, ValidatePythonHandlerProtocol, _loader

NATIVE = hasattr(_pydantic_core, '_use_native_method_bodies')


def python_clone(function: types.FunctionType) -> types.FunctionType:
    """A new function object with the same code, globals and defaults: it necessarily runs the Python body."""
    clone = types.FunctionType(function.__code__, function.__globals__, function.__name__, function.__defaults__)
    clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    clone.__qualname__ = function.__qualname__
    return clone


PY_MODEL_VALIDATE = classmethod(python_clone(BaseModel.__dict__['model_validate'].__func__))
PY_MODEL_VALIDATE_JSON = classmethod(python_clone(BaseModel.__dict__['model_validate_json'].__func__))
PY_MODEL_DUMP = python_clone(BaseModel.model_dump)
PY_MODEL_DUMP_JSON = python_clone(BaseModel.model_dump_json)
PY_TA_VALIDATE_PYTHON = python_clone(TypeAdapter.validate_python)
PY_TA_VALIDATE_JSON = python_clone(TypeAdapter.validate_json)
PY_TA_DUMP_PYTHON = python_clone(TypeAdapter.dump_python)
PY_TA_DUMP_JSON = python_clone(TypeAdapter.dump_json)


class Model(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    a: int
    b: str = 'x'
    c: list[float] | None = None


class Sub(Model):
    d: bytes = b'raw'


def outcome(call):
    """('ok', result) or ('err', type, str) of calling `call`, plus the warnings emitted (category, message, filename, lineno)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = ('ok', call())
        except Exception as e:  # noqa: BLE001
            result = ('err', type(e), str(e))
    return result, [(w.category, str(w.message), w.filename, w.lineno) for w in caught]


VALIDATE_INPUTS = [
    {'a': 1},
    {'a': '2', 'b': 'y', 'c': [1, 2.5]},
    {'a': 'nan'},
    {'A': 1},
    Model(a=3),
    'not a dict',
    None,
]

VALIDATE_KWARGS = [
    {},
    {'strict': True},
    {'strict': False},
    {'strict': None},
    {'strict': 1},
    {'strict': 'yes'},
    {'extra': 'forbid'},
    {'extra': 'nonsense'},
    {'extra': b'forbid'},
    {'from_attributes': True},
    {'context': {'k': 'v'}},
    {'context': 42},
    {'by_alias': True, 'by_name': False},
    {'by_alias': False},
    {'by_alias': False, 'by_name': True},
    {'by_alias': False, 'by_name': None},
    {'by_alias': 0, 'by_name': 1},
    {'by_name': True},
    {'strict': True, 'context': None, 'by_alias': None, 'by_name': None, 'from_attributes': None, 'extra': None},
    {'unknown': 1},
]


@pytest.mark.parametrize('kwargs', VALIDATE_KWARGS, ids=repr)
@pytest.mark.parametrize('cls', [Model, Sub])
def test_model_validate_matches_python_body(cls, kwargs):
    for obj in VALIDATE_INPUTS + [{'a': 1, 'd': 'zzz'}]:
        native = outcome(lambda: cls.model_validate(obj, **kwargs))
        python = outcome(lambda: PY_MODEL_VALIDATE.__get__(None, cls)(obj, **kwargs))
        assert native == python


def test_model_validate_call_shapes():
    py = PY_MODEL_VALIDATE.__get__(None, Model)
    assert outcome(lambda: Model.model_validate(obj={'a': 1})) == outcome(lambda: py(obj={'a': 1}))
    assert outcome(lambda: Model.model_validate()) == outcome(lambda: py())
    assert outcome(lambda: Model.model_validate({'a': 1}, {'a': 2})) == outcome(lambda: py({'a': 1}, {'a': 2}))
    assert outcome(lambda: Model.model_validate({'a': 1}, strict=True, strict2=1)) == outcome(
        lambda: py({'a': 1}, strict=True, strict2=1)
    )
    # keyword names that are equal but not the interned objects
    name = ''.join(['str', 'ict'])
    assert Model.model_validate({'a': '1'}, **{name: False}) == Model(a=1)
    with pytest.raises(ValidationError):
        Model.model_validate({'a': '1'}, **{name: True})
    # the plain function, on things that aren't model classes
    function = BaseModel.__dict__['model_validate'].__func__
    py_function = PY_MODEL_VALIDATE.__func__
    for not_a_model in (
        int,
        object(),
        None,
        types.SimpleNamespace(__pydantic_validator__=Model.__pydantic_validator__),
    ):
        assert outcome(lambda: function(not_a_model, {'a': 1})) == outcome(lambda: py_function(not_a_model, {'a': 1}))
    assert function(types.SimpleNamespace(__pydantic_validator__=Model.__pydantic_validator__), {'a': 5}) == Model(a=5)


@pytest.mark.parametrize(
    'kwargs',
    [
        {},
        {'strict': True},
        {'extra': 'forbid'},
        {'context': {'k': 'v'}},
        {'by_alias': False},
        {'by_alias': False, 'by_name': True},
        {'strict': 'yes'},
        {'unknown': 1},
    ],
    ids=repr,
)
def test_model_validate_json_matches_python_body(kwargs):
    for data in ['{"a": 1}', b'{"a": "2", "c": [1]}', '{"a": "x"}', '{bad json', 1, None, bytearray(b'{"a": 3}')]:
        native = outcome(lambda: Model.model_validate_json(data, **kwargs))
        python = outcome(lambda: PY_MODEL_VALIDATE_JSON.__get__(None, Model)(data, **kwargs))
        assert native == python


class Unserializable:
    def __repr__(self):
        return '<Unserializable>'


DUMP_KWARGS = [
    {},
    {'mode': 'json'},
    {'mode': 'python'},
    {'mode': None},
    {'mode': 'other'},
    {'mode': 1},
    {'include': {'a'}},
    {'exclude': {'b': True}},
    {'include': ['a']},
    {'context': {'k': 1}},
    {'by_alias': True},
    {'by_alias': 'yes'},
    {'exclude_unset': True},
    {'exclude_unset': None},
    {'exclude_defaults': True, 'exclude_none': True},
    {'exclude_computed_fields': True},
    {'round_trip': True},
    {'warnings': False},
    {'warnings': 'error'},
    {'warnings': 'none'},
    {'warnings': 'loud'},
    {'warnings': None},
    {'fallback': repr},
    {'serialize_as_any': True},
    {'polymorphic_serialization': True},
    {'mode': 'json', 'by_alias': True, 'exclude_none': True},
    {'unknown': 1},
]


def dump_subjects():
    clean = Model(a=1, c=[1.5])
    dirty = Model(a=1)
    dirty.a = 'not an int'  # pyright: ignore[reportAttributeAccessIssue]
    weird = Model.model_construct(a=Unserializable(), zzz=1)
    return [clean, dirty, weird, Sub(a=2)]


@pytest.mark.parametrize('kwargs', DUMP_KWARGS, ids=repr)
def test_model_dump_matches_python_body(kwargs):
    for subject in dump_subjects():
        native = outcome(lambda: subject.model_dump(**kwargs))
        python = outcome(lambda: PY_MODEL_DUMP(subject, **kwargs))
        assert native == python


@pytest.mark.parametrize(
    'kwargs', DUMP_KWARGS + [{'indent': 2}, {'indent': -1}, {'indent': '2'}, {'ensure_ascii': True}], ids=repr
)
def test_model_dump_json_matches_python_body(kwargs):
    for subject in dump_subjects() + [Model(a=1, b='caf\xe9 \U0001f600')]:
        native = outcome(lambda: subject.model_dump_json(**kwargs))
        python = outcome(lambda: PY_MODEL_DUMP_JSON(subject, **kwargs))
        assert native == python


def test_model_dump_call_shapes():
    m = Model(a=1)
    assert outcome(lambda: m.model_dump('json')) == outcome(lambda: PY_MODEL_DUMP(m, 'json'))
    assert outcome(lambda: BaseModel.model_dump()) == outcome(lambda: PY_MODEL_DUMP())
    assert outcome(lambda: BaseModel.model_dump(1)) == outcome(lambda: PY_MODEL_DUMP(1))
    assert outcome(lambda: BaseModel.model_dump(m, m)) == outcome(lambda: PY_MODEL_DUMP(m, m))
    assert BaseModel.model_dump(m, **{''.join(['mo', 'de']): 'json'}) == {'a': 1, 'b': 'x', 'c': None}


def test_serializer_warning_attribution_matches_python_body():
    """The `Pydantic serializer warnings` UserWarning keeps being attributed to the line of the schema method call in
    `pydantic/main.py` / `pydantic/type_adapter.py` (module name and registry included), as with the frame."""
    dirty = Model(a=1)
    dirty.a = 'not an int'  # pyright: ignore[reportAttributeAccessIssue]
    ta = TypeAdapter(Model)

    for native_call, python_call, module in [
        (lambda: dirty.model_dump(), lambda: PY_MODEL_DUMP(dirty), sys.modules['pydantic.main']),
        (lambda: dirty.model_dump_json(), lambda: PY_MODEL_DUMP_JSON(dirty), sys.modules['pydantic.main']),
        (lambda: ta.dump_python(dirty), lambda: PY_TA_DUMP_PYTHON(ta, dirty), sys.modules['pydantic.type_adapter']),
        (lambda: ta.dump_json(dirty), lambda: PY_TA_DUMP_JSON(ta, dirty), sys.modules['pydantic.type_adapter']),
    ]:
        (_, native_warnings), (_, python_warnings) = outcome(native_call), outcome(python_call)
        assert len(native_warnings) == 1
        assert native_warnings == python_warnings
        # "default" action semantics: once per location, through the registry of the pydantic module
        module.__dict__.pop('__warningregistry__', None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('default')
            native_call()
            python_call()
            native_call()
        assert len(caught) == 1
        assert '__warningregistry__' in module.__dict__
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(UserWarning, match='Pydantic serializer warnings'):
                native_call()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warnings.filterwarnings('ignore', module=module.__name__)
            native_call()
        assert caught == []


TA_VALIDATE_KWARGS = VALIDATE_KWARGS + [
    {'experimental_allow_partial': True},
    {'experimental_allow_partial': 'trailing-strings'},
    {'experimental_allow_partial': 'nope'},
    {'experimental_allow_partial': None},
]


@pytest.mark.parametrize('kwargs', TA_VALIDATE_KWARGS, ids=repr)
def test_type_adapter_validate_python_matches_python_body(kwargs):
    ta = TypeAdapter(Model)
    ta_list = TypeAdapter(list[int])
    for adapter, inputs in [(ta, VALIDATE_INPUTS), (ta_list, [[1, '2'], ['x'], (), 1])]:
        for obj in inputs:
            native = outcome(lambda: adapter.validate_python(obj, **kwargs))
            python = outcome(lambda: PY_TA_VALIDATE_PYTHON(adapter, obj, **kwargs))
            assert native == python


@pytest.mark.parametrize(
    'kwargs',
    [{}, {'strict': True}, {'experimental_allow_partial': True}, {'by_alias': False}, {'context': 1}, {'unknown': 1}],
    ids=repr,
)
def test_type_adapter_validate_json_matches_python_body(kwargs):
    ta = TypeAdapter(Model)
    for data in ['{"a": 1}', b'{"a": "2"}', '{"a": ', 1, None]:
        native = outcome(lambda: ta.validate_json(data, **kwargs))
        python = outcome(lambda: PY_TA_VALIDATE_JSON(ta, data, **kwargs))
        assert native == python


@pytest.mark.parametrize('kwargs', DUMP_KWARGS, ids=repr)
def test_type_adapter_dump_python_matches_python_body(kwargs):
    ta = TypeAdapter(Model)
    ta_any = TypeAdapter(Any)
    for adapter, subjects in [(ta, dump_subjects()), (ta_any, [1, {'x': Unserializable()}, Model(a=1)])]:
        for subject in subjects:
            native = outcome(lambda: adapter.dump_python(subject, **kwargs))
            python = outcome(lambda: PY_TA_DUMP_PYTHON(adapter, subject, **kwargs))
            assert native == python


@pytest.mark.parametrize('kwargs', DUMP_KWARGS + [{'indent': 2}, {'indent': '2'}, {'ensure_ascii': True}], ids=repr)
def test_type_adapter_dump_json_matches_python_body(kwargs):
    ta = TypeAdapter(Model)
    for subject in dump_subjects() + [Model(a=1, b='caf\xe9')]:
        native = outcome(lambda: ta.dump_json(subject, **kwargs))
        python = outcome(lambda: PY_TA_DUMP_JSON(ta, subject, **kwargs))
        assert native == python


def test_type_adapter_call_shapes_and_attribute_sources():
    ta = TypeAdapter(Model)
    assert outcome(lambda: ta.validate_python()) == outcome(lambda: PY_TA_VALIDATE_PYTHON(ta))
    assert outcome(lambda: ta.validate_python(object={'a': 1})) == outcome(
        lambda: PY_TA_VALIDATE_PYTHON(ta, object={'a': 1})
    )
    assert outcome(lambda: ta.dump_python(Model(a=1), 'json')) == outcome(
        lambda: PY_TA_DUMP_PYTHON(ta, Model(a=1), 'json')
    )

    # `validator` / `serializer` are plain instance attributes: whatever is there is used
    other = TypeAdapter(int)
    ta.validator = other.validator
    ta.serializer = other.serializer
    assert ta.validate_python('3') == 3
    assert ta.dump_json(4) == b'4'
    del ta.validator
    assert outcome(lambda: ta.validate_python(1)) == outcome(lambda: PY_TA_VALIDATE_PYTHON(ta, 1))
    assert outcome(lambda: ta.validate_python(1))[0][1] is AttributeError

    class Recording:
        def __init__(self):
            self.calls = []

        def validate_python(self, obj, **kwargs):
            self.calls.append((obj, kwargs))
            return 'validated'

        def to_python(self, obj, **kwargs):
            self.calls.append((obj, kwargs))
            return 'dumped'

    ta.validator = recording = Recording()
    ta.serializer = recording
    assert ta.validate_python(1, strict=True) == 'validated'
    assert ta.dump_python(2, mode='json') == 'dumped'
    py_recording = Recording()
    PY_TA_VALIDATE_PYTHON(types.SimpleNamespace(validator=py_recording), 1, strict=True)
    PY_TA_DUMP_PYTHON(types.SimpleNamespace(serializer=py_recording), 2, mode='json')
    assert recording.calls == py_recording.calls

    class WithProperty(TypeAdapter):
        @property
        def validator(self):
            return other.validator

        @validator.setter
        def validator(self, value):
            pass

    assert WithProperty(Model).validate_python('7') == 7

    class WithGetattribute(TypeAdapter):
        seen = []

        def __getattribute__(self, name):
            type(self).seen.append(name)
            return object.__getattribute__(self, name)

    wga = WithGetattribute(int)
    WithGetattribute.seen.clear()
    assert wga.validate_python('8') == 8
    assert 'validator' in WithGetattribute.seen


def test_overrides_and_super():
    calls = []

    class Overriding(Model):
        @classmethod
        def model_validate(cls, obj, **kwargs):
            calls.append(('validate', kwargs))
            return super().model_validate(obj, **kwargs)

        def model_dump(self, **kwargs):
            calls.append(('dump', kwargs))
            return super().model_dump(**kwargs)

    m = Overriding.model_validate({'a': '1'}, strict=False)
    assert type(m) is Overriding and m.a == 1
    assert m.model_dump(mode='json') == {'a': 1, 'b': 'x', 'c': None}
    assert calls == [('validate', {'strict': False}), ('dump', {'mode': 'json'})]

    class OverridingAdapter(TypeAdapter):
        def validate_python(self, obj, /, **kwargs):
            calls.append(('ta', kwargs))
            return super().validate_python(obj, **kwargs)

    assert OverridingAdapter(int).validate_python('2', strict=False) == 2
    assert calls[-1] == ('ta', {'strict': False})


class CallerProbe(BaseModel):
    a: int = 0

    @field_validator('a')
    @classmethod
    def probe(cls, v):
        cls.caller = sys._getframe(1).f_code.co_name
        return v


def caller_seen_by_validator():
    CallerProbe.model_validate({'a': 1})
    return CallerProbe.caller


def test_patched_defaults_and_code_are_honored():
    function = BaseModel.__dict__['model_validate'].__func__
    kwdefaults = function.__kwdefaults__
    try:
        kwdefaults['strict'] = True
        with pytest.raises(ValidationError):
            Model.model_validate({'a': '1'})
        assert Model.model_validate({'a': '1'}, strict=False).a == 1
    finally:
        kwdefaults['strict'] = None
    assert Model.model_validate({'a': '1'}).a == 1
    if NATIVE:
        # the original values being back, so is the native body
        assert caller_seen_by_validator() == 'caller_seen_by_validator'
        kwdefaults['unrelated'] = 1
        try:
            assert caller_seen_by_validator() == 'model_validate'
        finally:
            del kwdefaults['unrelated']
        assert caller_seen_by_validator() == 'caller_seen_by_validator'

    dump = BaseModel.model_dump
    original_kwdefaults = dump.__kwdefaults__
    try:
        dump.__kwdefaults__ = {**original_kwdefaults, 'mode': 'json'}
        assert Sub(a=1).model_dump()['d'] == 'raw'
    finally:
        dump.__kwdefaults__ = original_kwdefaults
    assert Sub(a=1).model_dump()['d'] == b'raw'

    original_code = dump.__code__

    def replacement(self, *, mode='python', include=None, exclude=None, context=None, by_alias=None, exclude_unset=False, exclude_defaults=False, exclude_none=False, exclude_computed_fields=False, round_trip=False, warnings=True, fallback=None, serialize_as_any=False, polymorphic_serialization=None):  # fmt: skip
        return 'replaced'

    try:
        dump.__code__ = replacement.__code__
        assert Model(a=1).model_dump() == 'replaced'
    finally:
        dump.__code__ = original_code
    assert Model(a=1).model_dump() == {'a': 1, 'b': 'x', 'c': None}


def test_shadowed_or_replaced_schema_objects():
    m = Model(a=1)

    class FakeSerializer:
        def to_python(self, obj, **kwargs):
            return ('fake', sorted(kwargs))

        def to_json(self, obj, **kwargs):
            return b'"fake"'

    m.__dict__['__pydantic_serializer__'] = FakeSerializer()
    assert m.model_dump() == PY_MODEL_DUMP(m) == ('fake', sorted(BaseModel.model_dump.__kwdefaults__))
    assert m.model_dump_json() == '"fake"'
    del m.__dict__['__pydantic_serializer__']
    assert m.model_dump() == {'a': 1, 'b': 'x', 'c': None}

    class Swapped(Model):
        pass

    Swapped.__pydantic_validator__ = SchemaValidator(core_schema.int_schema())
    assert Swapped.model_validate('5') == 5
    Swapped.__pydantic_serializer__ = SchemaSerializer(
        core_schema.dict_schema(serialization=core_schema.plain_serializer_function_ser_schema(lambda d: sorted(d)))
    )
    swapped = Swapped.model_construct(a=1)
    assert outcome(lambda: swapped.model_dump()) == outcome(lambda: PY_MODEL_DUMP(swapped))
    assert outcome(lambda: swapped.model_dump_json()) == outcome(lambda: PY_MODEL_DUMP_JSON(swapped))

    class FakeValidator:
        def validate_python(self, obj, **kwargs):
            return ('fake', obj, {k: v for k, v in kwargs.items() if v is not None})

    Swapped.__pydantic_validator__ = FakeValidator()
    assert Swapped.model_validate(1, strict=True) == ('fake', 1, {'strict': True})

    class Meta(type(BaseModel)):
        @property
        def __pydantic_validator__(cls):  # a data descriptor on the metaclass wins
            return SchemaValidator(core_schema.str_schema())

        @__pydantic_validator__.setter
        def __pydantic_validator__(cls, value):
            pass

    class WithMeta(BaseModel, metaclass=Meta):
        a: int

    assert WithMeta.model_validate('text') == 'text'


def test_custom_getattribute_on_model():
    seen = []

    class Watching(Model):
        def __getattribute__(self, name):
            seen.append(name)
            return object.__getattribute__(self, name)

    w = Watching(a=1)
    seen.clear()
    assert w.model_dump() == {'a': 1, 'b': 'x', 'c': None}
    assert '__pydantic_serializer__' in seen


def test_incomplete_model_is_rebuilt_with_the_caller_namespace():
    """The mock validator of an incomplete model rebuilds it looking at the namespace of the frame calling
    `model_validate()`: that frame must be found at the same depth."""

    class Incomplete(BaseModel):
        model_config = ConfigDict(defer_build=True)
        x: LocalType  # noqa: F821

    LocalType = int  # noqa: N806, F841

    assert Incomplete.model_validate({'x': '3'}).x == 3

    class IncompleteJson(BaseModel):
        x: OtherLocalType  # noqa: F821

    OtherLocalType = str  # noqa: N806, F841

    assert IncompleteJson.model_validate_json('{"x": "s"}').x == 's'
    m = IncompleteJson(x='t')

    class IncompleteDump(BaseModel):
        y: ThirdLocalType  # noqa: F821

    ThirdLocalType = IncompleteJson  # noqa: N806, F841
    assert IncompleteDump.__pydantic_complete__ is False
    d = IncompleteDump.model_construct(y=m)
    assert d.model_dump() == {'y': {'x': 't'}}

    def make_adapter():
        return TypeAdapter('DeferredLocal', config=ConfigDict(defer_build=True), _parent_depth=3)

    def scope():
        DeferredLocal = int  # noqa: N806, F841
        adapter = make_adapter()
        return adapter, adapter.validate_python('4'), adapter.dump_json(5)

    _, validated, dumped = scope()
    assert validated == 4 and dumped == b'5'


def test_plugin_handlers_run():
    events = []

    class Handler(ValidatePythonHandlerProtocol):
        def on_enter(self, input, **kwargs):
            events.append(('enter', input))

        def on_success(self, result):
            events.append(('success', result))

    class Plugin(PydanticPluginProtocol):
        def new_schema_validator(self, schema, schema_type, schema_type_path, schema_kind, config, plugin_settings):
            return Handler(), None, None

    previous_plugins = _loader._plugins
    _loader._plugins = {__name__ + '.Plugin': Plugin()}
    try:

        class Plugged(BaseModel):
            a: int

        adapter = TypeAdapter(Plugged)
    finally:
        _loader._plugins = previous_plugins

    m = Plugged.model_validate({'a': 1})
    m2 = adapter.validate_python({'a': 2})
    assert events == [('enter', {'a': 1}), ('success', m), ('enter', {'a': 2}), ('success', m2)]
    assert (m.a, m2.a) == (1, 2)


def test_validators_and_serializers_run_with_context():
    class WithHooks(BaseModel):
        a: int

        @field_validator('a')
        @classmethod
        def check(cls, v, info):
            return v + (info.context or {}).get('add', 0)

        @field_serializer('a')
        def ser(self, v, info):
            return v * (info.context or {}).get('mul', 1)

    m = WithHooks.model_validate({'a': 1}, context={'add': 10})
    assert m.a == 11
    assert m.model_dump(context={'mul': 3}) == {'a': 33}
    ta = TypeAdapter(WithHooks)
    assert ta.validate_python({'a': 1}, context={'add': 1}).a == 2
    assert ta.dump_python(m, context={'mul': 2}) == {'a': 22}


@pytest.mark.skipif(not NATIVE, reason='native method bodies are CPython 3.12+ only')
def test_no_python_frame():
    """The observable difference: no Python frame for these methods (nor a `c_call` for the schema method)."""
    depths = []

    class Probe(BaseModel):
        a: int

        @field_validator('a')
        @classmethod
        def probe(cls, v):
            depths.append(sys._getframe(1).f_code.co_name)
            return v

        @field_serializer('a')
        def ser(self, v):
            depths.append(sys._getframe(1).f_code.co_name)
            return v

    ta = TypeAdapter(Probe)
    m = Probe.model_validate({'a': 1})
    Probe.model_validate_json('{"a": 1}')
    ta.validate_python({'a': 1})
    ta.validate_json('{"a": 1}')
    m.model_dump()
    m.model_dump_json()
    ta.dump_python(m)
    ta.dump_json(m)
    assert depths == ['test_no_python_frame'] * 8

    depths.clear()
    PY_MODEL_VALIDATE.__get__(None, Probe)({'a': 1})
    PY_MODEL_DUMP(m)
    assert depths == ['model_validate', 'model_dump']

    events = []

    def profile(frame, event, arg):
        if event == 'call':
            events.append(frame.f_code.co_name)
        elif event == 'c_call' and arg is not sys.setprofile:
            events.append(arg.__name__)

    sys.setprofile(profile)
    try:
        Model.model_validate({'a': 1})
        Model(a=1).model_dump()
    finally:
        sys.setprofile(None)
    assert events == []

    try:
        Model.model_validate({'a': 'x'})
    except ValidationError as e:
        tb = e.__traceback__
    entries = []
    while tb is not None:
        entries.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    assert entries == ['test_no_python_frame']


def test_registration_checks_signatures():
    if not NATIVE:
        pytest.skip('native method bodies are CPython 3.12+ only')
    use = _pydantic_core._use_native_method_bodies

    def model_dump(self, *, mode='python'):
        return mode

    with pytest.raises(RuntimeError, match='not the expected signature'):
        use(model_dump=model_dump)
    with pytest.raises(RuntimeError, match='not a plain function'):
        use(model_dump=BaseModel.__dict__['model_validate'])
    with pytest.raises(TypeError, match='unexpected keyword argument'):
        use(other=model_dump)
    # registering the registered functions again is a no-op
    use(model_dump=BaseModel.model_dump, model_validate=BaseModel.__dict__['model_validate'].__func__)
    assert Model(a=1).model_dump() == {'a': 1, 'b': 'x', 'c': None}


def test_by_alias_and_by_name_error():
    ta = TypeAdapter(Model)
    for call in [
        lambda: Model.model_validate({'a': 1}, by_alias=False),
        lambda: Model.model_validate_json('{"a": 1}', by_alias=False, by_name=False),
        lambda: ta.validate_python({'a': 1}, by_alias=False),
        lambda: ta.validate_json('{"a": 1}', by_alias=False, by_name=None),
    ]:
        with pytest.raises(PydanticUserError) as exc_info:
            call()
        assert exc_info.value.code == 'validate-by-alias-and-name-false'


PY_BASE_MODEL_INIT = python_clone(BaseModel.__init__)


class NotSelf(BaseModel):
    a: int = 0

    @model_validator(mode='wrap')
    @classmethod
    def replace(cls, values, handler):
        handler(values)
        return 'something else'


def test_base_model_init_as_a_function_matches_python_body():
    """`BaseModel.__init__` called as a function (`super().__init__(**data)`, explicit calls)."""

    class Custom(Model):
        def __init__(self, scale: int = 1, /, **data):
            data['a'] = data.get('a', 0) * scale
            super().__init__(**data)

    class PyCustom(Model):
        def __init__(self, scale: int = 1, /, **data):
            data['a'] = data.get('a', 0) * scale
            PY_BASE_MODEL_INIT(self, **data)

    def as_data(result):
        (status, *rest), caught = result
        if status == 'ok':
            rest = [rest[0].model_dump(), rest[0].model_fields_set]
        else:
            rest = [rest[0], rest[1].replace('PyCustom', 'Custom')]
        return (status, *rest), caught

    for args, kwargs in [
        ((), {'a': 1}),
        ((3,), {'a': 2, 'c': [1]}),
        ((), {'a': 'x'}),
        ((), {}),
        ((), {'a': 1, 'self': 2}),
        ((), {'a': 1, 'b': None}),
    ]:
        native = as_data(outcome(lambda: Custom(*args, **kwargs)))
        python = as_data(outcome(lambda: PyCustom(*args, **kwargs)))
        assert native == python

    m = Model.__new__(Model)
    pm = Model.__new__(Model)
    for kwargs in [{'a': 1}, {'a': 'bad'}, {}, {'a': 1, 'zzz': 2}]:
        assert outcome(lambda: BaseModel.__init__(m, **kwargs)) == outcome(lambda: PY_BASE_MODEL_INIT(pm, **kwargs))
        assert outcome(lambda: m.__dict__) == outcome(lambda: pm.__dict__)
    assert outcome(lambda: BaseModel.__init__(m, 1)) == outcome(lambda: PY_BASE_MODEL_INIT(pm, 1))
    assert outcome(lambda: BaseModel.__init__()) == outcome(lambda: PY_BASE_MODEL_INIT())
    assert outcome(lambda: BaseModel.__init__(self=m, a=1)) == outcome(lambda: PY_BASE_MODEL_INIT(self=pm, a=1))
    assert outcome(lambda: BaseModel.__init__(m, **{'a': 1, 2: 3})) == outcome(
        lambda: PY_BASE_MODEL_INIT(pm, **{'a': 1, 2: 3})
    )

    # the "validator returned another object" warning, attributed to the caller of `__init__` either way
    class Sub(NotSelf):
        def __init__(self, **data):
            super().__init__(**data)

    class PySub(NotSelf):
        def __init__(self, **data):
            PY_BASE_MODEL_INIT(self, **data)

    (native_result, native_warnings), (python_result, python_warnings) = (
        outcome(lambda: Sub(a=1)),
        outcome(lambda: PySub(a=1)),
    )
    assert native_result[0] == python_result[0] == 'ok'
    assert len(native_warnings) == 1 and 'other than `self`' in native_warnings[0][1]
    assert [w[:3] for w in native_warnings] == [w[:3] for w in python_warnings]
    assert native_warnings[0][3] == Sub.__init__.__code__.co_firstlineno + 1
    assert python_warnings[0][3] == PySub.__init__.__code__.co_firstlineno + 1


def test_base_model_init_steps_aside():
    # incomplete model with a custom `__init__`: the mock validator attempts the rebuild with the namespace found
    # at a fixed frame depth, the same one either way
    class Deferred(BaseModel):
        model_config = ConfigDict(defer_build=True)
        x: DeferredType  # noqa: F821

        def __init__(self, **data):
            super().__init__(**data)

    class PyDeferred(BaseModel):
        model_config = ConfigDict(defer_build=True)
        x: DeferredType  # noqa: F821

        def __init__(self, **data):
            PY_BASE_MODEL_INIT(self, **data)

    DeferredType = int  # noqa: N806

    def make(cls):
        DeferredType = str  # noqa: N806, F841
        return cls(x='2').x

    def same(native, python):
        (status, *rest), caught = python
        if status == 'err':
            rest[1] = rest[1].replace('PyDeferred', 'Deferred')
        else:
            rest = [rest[0]]
            (status, *native_rest), native_caught = native
            native = (status, *native_rest[:1]), native_caught
        return native == ((status, *rest), caught)

    assert same(outcome(lambda: make(Deferred)), outcome(lambda: make(PyDeferred)))
    assert same(outcome(lambda: Deferred(x='2').x), outcome(lambda: PyDeferred(x='2').x))

    # instance-level shadowing of the validator, custom `__getattribute__`
    class Shadow(Model):
        def __init__(self, **data):
            self.__dict__['__pydantic_validator__'] = SchemaValidator(core_schema.any_schema())
            super().__init__(**data)

    with pytest.warns(UserWarning, match='other than `self`'):
        Shadow(a=1)

    seen = []

    class Watching(Model):
        def __init__(self, **data):
            super().__init__(**data)

        def __getattribute__(self, name):
            seen.append(name)
            return object.__getattribute__(self, name)

    assert Watching(a=1).a == 1
    assert '__pydantic_validator__' in seen

    # patched code
    original_code = BaseModel.__init__.__code__

    def replacement(self, /, **data):
        object.__setattr__(self, 'replaced', data)

    class Plain(Model):
        def __init__(self, **data):
            super().__init__(**data)

    try:
        BaseModel.__init__.__code__ = replacement.__code__
        p = Plain.__new__(Plain)
        p.__init__(a=1)
        assert p.__dict__ == {'replaced': {'a': 1}}
    finally:
        BaseModel.__init__.__code__ = original_code
    assert Plain(a=1).a == 1


@pytest.mark.skipif(not NATIVE, reason='native method bodies are CPython 3.12+ only')
def test_base_model_init_as_a_function_has_no_frame():
    callers = []

    class Probe(BaseModel):
        a: int = 0

        def __init__(self, **data):
            super().__init__(**data)

        @field_validator('a')
        @classmethod
        def probe(cls, v):
            callers.append(sys._getframe(1).f_code.co_name)
            return v

    Probe(a=1)
    p = Probe.__new__(Probe)
    BaseModel.__init__(p, a=2)
    PY_BASE_MODEL_INIT(p, a=3)
    assert callers == ['__init__', 'test_base_model_init_as_a_function_has_no_frame', '__init__']


def test_patched_schema_methods_are_called():
    """A wrapper patched over a method of `SchemaValidator` / `SchemaSerializer` *on the class* (plain assignment,
    `mock.patch.object`) is what every entry point calls for as long as it is in place -- natively run or not --,
    and things are back to normal (native bodies included) once it is restored."""

    class M(BaseModel):
        a: int = 0

    class Sub(M):
        def __init__(self, **data):
            super().__init__(**data)

    ta = TypeAdapter(M)
    m = M(a=1)
    calls: list = []
    originals = {
        (SchemaValidator, 'validate_python'): SchemaValidator.validate_python,
        (SchemaValidator, 'validate_json'): SchemaValidator.validate_json,
        (SchemaSerializer, 'to_python'): SchemaSerializer.to_python,
        (SchemaSerializer, 'to_json'): SchemaSerializer.to_json,
    }

    def spy(name):
        original = originals[name]

        def wrapper(self, *args, **kwargs):
            calls.append(name[1])
            return original(self, *args, **kwargs)

        return wrapper

    def exercise():
        calls.clear()
        M(a=1)
        Sub(a=1)
        M.model_validate({'a': 2})
        ta.validate_python({'a': 3})
        M.model_validate_json('{"a": 4}')
        ta.validate_json('{"a": 5}')
        m.model_dump()
        ta.dump_python(m)
        m.model_dump_json()
        ta.dump_json(m)
        return list(calls)

    assert exercise() == []
    everything = [
        'validate_python',
        'validate_python',
        'validate_python',
        'validate_python',
        'validate_json',
        'validate_json',
        'to_python',
        'to_python',
        'to_json',
        'to_json',
    ]
    try:
        for cls, name in originals:
            setattr(cls, name, spy((cls, name)))
        assert exercise() == everything
        # a behaviour-changing wrapper is honoured too
        original = originals[SchemaValidator, 'validate_python']

        def strict(self, *args, **kwargs):
            kwargs['strict'] = True
            return original(self, *args, **kwargs)

        SchemaValidator.validate_python = strict
        for call in (
            lambda: M(a='1'),
            lambda: Sub(a='1'),
            lambda: M.model_validate({'a': '1'}),
            lambda: ta.validate_python({'a': '1'}),
        ):
            with pytest.raises(ValidationError):
                call()
    finally:
        for (cls, name), original in originals.items():
            setattr(cls, name, original)
    assert M(a='7').a == 7 and exercise() == []

    # one method patched: that one is called wherever the Python bodies call it, the others as usual
    for cls, name in originals:
        with mock.patch.object(cls, name, new=spy((cls, name))):
            assert exercise() == [n for n in everything if n == name], name
        assert exercise() == []


# Class modifications made by code running *inside* the interpreter-level lookups these methods start with (a
# namespace key that is a `str` subclass with a colliding hash and a Python `__eq__`), replacing -- and freeing -- the
# very schema objects being looked up. Each scenario runs in a fresh interpreter, once with the native bodies and
# once with the Python ones: same transcript (and no crash: a use of the freed object would be one).

_LOOKUP_SCENARIO_PREAMBLE = """
import gc, sys, types
from pydantic import BaseModel
from pydantic._internal._model_construction import ModelMetaclass
from pydantic_core import SchemaSerializer, SchemaValidator, core_schema as cs

def python_clone(function):
    clone = types.FunctionType(function.__code__, function.__globals__, function.__name__, function.__defaults__)
    clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    return clone

if sys.argv[1] == 'python':
    for name in ('model_validate', 'model_validate_json'):
        setattr(BaseModel, name, classmethod(python_clone(BaseModel.__dict__[name].__func__)))
    for name in ('model_dump', 'model_dump_json'):
        setattr(BaseModel, name, python_clone(BaseModel.__dict__[name]))

fired = []
armed = None  # the class whose schema object the next colliding lookup replaces

def churn():
    # (what was replaced is freed, and its memory reused)
    gc.collect()
    return [bytes([255]) * n for n in range(60, 140) for _ in range(200)]

def key(name, replace):
    class K(str):
        def __hash__(self):
            return hash(name)
        def __eq__(self, other):
            global armed
            if armed is not None and str.__eq__(other, name):
                target, armed = armed, None
                fired.append(name)
                replace(target)
                churn()
            return str.__eq__(self, other)
    return K('zzz' + name)

serializers = 0
def replace_serializer(cls):
    global serializers
    serializers += 1
    tag = serializers
    cls.__pydantic_serializer__ = SchemaSerializer(cs.model_schema(
        cls,
        cls.__pydantic_core_schema__['schema'],
        serialization=cs.plain_serializer_function_ser_schema(lambda m: {'replacement': tag}),
    ))

class N(BaseModel):
    a: int = 0
    marker: str = 'replacement'

def replace_validator(cls):
    cls.__pydantic_validator__ = SchemaValidator(N.__pydantic_core_schema__)

def model(name, *keys, metaclass=ModelMetaclass):
    ns = {'__module__': __name__, '__qualname__': name, '__annotations__': {'a': int}, 'a': 0, **{k: lambda self: None for k in keys}}
    return metaclass(name, (BaseModel,), ns)
"""

_SERIALIZER_REPLACED_SCENARIO = """
# 1. an instance `__dict__` key colliding with '__pydantic_serializer__' replacing the class-level serializer in the
#    middle of the instance dictionary lookup `object.__getattribute__()` ends with: that call goes to the serializer
#    found in the MRO before (held for the duration), later ones to the replacement
class M(BaseModel):
    a: int = 0
m = M(a=1)
m.__dict__[key('__pydantic_serializer__', replace_serializer)] = 5
print(m.model_dump(), m.model_dump_json())
armed = M
print(m.model_dump(), fired)
print(m.model_dump(), m.model_dump_json())
armed = M
print(m.model_dump_json(), fired)
print(m.model_dump(), m.model_dump_json())
# 2. a class namespace key doing the same in the middle of the MRO lookup: what that lookup finds is the replacement
fired.clear()
M2 = model('M2', key('__pydantic_serializer__', replace_serializer))
m = M2(a=2)
print(m.model_dump(), m.model_dump_json())
M2.other = 1  # (a new version tag: whatever was remembered about the class is looked up again)
armed = M2
print(m.model_dump(), fired)
print(m.model_dump(), m.model_dump_json())
M2.other = 2
armed = M2
print(m.model_dump_json(), fired)
print(m.model_dump(), m.model_dump_json())
"""

_VALIDATOR_REPLACED_SCENARIO = """
# 1. a class namespace key colliding with '__pydantic_serializer__' replacing the validator: `model_validate()` never
#    looks that name up, nothing fires until something does
M1 = model('M1', key('__pydantic_serializer__', replace_validator))
print(M1.model_validate({'a': 1}))
M1.other = 1
armed = M1
print(M1.model_validate({'a': 2}), M1.model_validate_json('{"a": 3}'), fired)
M1.__pydantic_serializer__
print(fired, M1.model_validate({'a': 4}), M1.model_validate_json('{"a": 5}'))
# 2. colliding with '__pydantic_validator__': the replacement made in the middle of that very lookup is what it finds
fired.clear()
M2 = model('M2', key('__pydantic_validator__', replace_validator))
print(M2.model_validate({'a': 1}))
M2.other = 1
armed = M2
print(M2.model_validate({'a': 2}), fired)
print(M2.model_validate({'a': 3}), M2.model_validate_json('{"a": 4}'))
# 3. the same from the metaclass namespace, which `type.__getattribute__()` looks at first
fired.clear()
Meta = type('Meta', (ModelMetaclass,), {key('__pydantic_validator__', replace_validator): lambda self: None})
M3 = model('M3', metaclass=Meta)
print(M3.model_validate({'a': 1}))
Meta.other = 1
M3.other = 1
armed = M3
print(M3.model_validate({'a': 2}), fired)
print(M3.model_validate({'a': 3}), M3.model_validate_json('{"a": 4}'))
for i in range(3000):  # (the interpreter's type attribute cache recycled)
    t = type(f'T{i}', (), {})
    [getattr(t, n, None) for n in ('__pydantic_validator__', '__pydantic_serializer__', 'x')]
print(M1.model_validate({'a': 6}), M2.model_validate({'a': 6}), M3.model_validate({'a': 6}))
print([c.__pydantic_validator__.title for c in (M1, M2, M3)])
"""


def _run_lookup_scenario(scenario: str, bodies: str) -> list[str]:
    import subprocess

    done = subprocess.run(
        [sys.executable, '-X', 'faulthandler', '-c', _LOOKUP_SCENARIO_PREAMBLE + scenario, bodies],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, (bodies, done.stdout, done.stderr[-3000:])
    return done.stdout.splitlines()


def test_class_serializer_replaced_from_within_the_lookups():
    native = _run_lookup_scenario(_SERIALIZER_REPLACED_SCENARIO, 'native')
    assert native == _run_lookup_scenario(_SERIALIZER_REPLACED_SCENARIO, 'python')
    assert native == [
        "{'a': 1} " + '{"a":1}',
        "{'a': 1} ['__pydantic_serializer__']",
        "{'replacement': 1} " + '{"replacement":1}',
        '{"replacement":1} ' + "['__pydantic_serializer__', '__pydantic_serializer__']",
        "{'replacement': 2} " + '{"replacement":2}',
        "{'a': 2} " + '{"a":2}',
        "{'replacement': 3} ['__pydantic_serializer__']",
        "{'replacement': 3} " + '{"replacement":3}',
        '{"replacement":4} ' + "['__pydantic_serializer__', '__pydantic_serializer__']",
        "{'replacement': 4} " + '{"replacement":4}',
    ]


def test_class_validator_replaced_from_within_the_lookups():
    native = _run_lookup_scenario(_VALIDATOR_REPLACED_SCENARIO, 'native')
    assert native == _run_lookup_scenario(_VALIDATOR_REPLACED_SCENARIO, 'python')
    assert native == [
        'a=1',
        'a=2 a=3 []',
        "['__pydantic_serializer__'] a=4 marker='replacement' a=5 marker='replacement'",
        'a=1',
        "a=2 marker='replacement' ['__pydantic_validator__']",
        "a=3 marker='replacement' a=4 marker='replacement'",
        'a=1',
        "a=2 marker='replacement' ['__pydantic_validator__']",
        "a=3 marker='replacement' a=4 marker='replacement'",
        "a=6 marker='replacement' a=6 marker='replacement' a=6 marker='replacement'",
        "['N', 'N', 'N']",
    ]
