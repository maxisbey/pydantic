"""The per-category dictionaries of `DecoratorInfos` are only materialized when accessed (most classes don't
define any decorator). These tests pin that this is transparent through the public attributes."""

import copy
import pickle

import pytest

from pydantic import BaseModel, computed_field, field_serializer, field_validator, model_validator
from pydantic._internal._decorators import DecoratorInfos

CATEGORIES = (
    'validators',
    'field_validators',
    'root_validators',
    'field_serializers',
    'model_serializers',
    'model_validators',
    'computed_fields',
)


def test_categories_match_slots():
    assert DecoratorInfos._categories == CATEGORIES
    assert DecoratorInfos.__slots__ == tuple('_' + name for name in CATEGORIES)


def test_empty_infos_public_attributes():
    infos = DecoratorInfos()
    for name in CATEGORIES:
        assert getattr(infos, '_' + name) is None
    for name in CATEGORIES:
        value = getattr(infos, name)
        assert value == {}
        assert type(value) is dict
        # materialized once, then stable:
        assert getattr(infos, name) is value
        assert getattr(infos, '_' + name) is value


def test_repr_and_eq_do_not_depend_on_materialization():
    a = DecoratorInfos()
    b = DecoratorInfos()
    expected_repr = 'DecoratorInfos(' + ', '.join(f'{name}={{}}' for name in CATEGORIES) + ')'
    assert repr(a) == expected_repr
    assert a == b
    b.validators  # materialize one category on `b` only
    assert a == b
    assert repr(b) == expected_repr
    assert a != object()
    assert DecoratorInfos.__hash__ is None
    with pytest.raises(TypeError):
        hash(a)


def test_init_arguments_and_setter():
    d = {'x': 1}
    infos = DecoratorInfos(field_validators=d)  # pyright: ignore[reportArgumentType]
    assert infos.field_validators is d
    assert infos._validators is None
    new = {'y': 2}
    infos.validators = new  # pyright: ignore[reportAttributeAccessIssue]
    assert infos.validators is new
    assert infos._validators is new


def test_model_without_decorators_keeps_categories_unmaterialized():
    class Model(BaseModel):
        x: int = 1

    infos = Model.__dict__['__pydantic_decorators__']
    assert all(getattr(infos, '_' + name) is None for name in CATEGORIES)
    Model(x=2)
    Model.model_json_schema()
    assert all(getattr(infos, '_' + name) is None for name in CATEGORIES)
    # Public access materializes a per-instance dictionary that external code may mutate:
    infos.computed_fields['sentinel'] = 'value'  # pyright: ignore[reportArgumentType]
    assert Model.__pydantic_decorators__.computed_fields == {'sentinel': 'value'}

    class Other(BaseModel):
        pass

    assert Other.__pydantic_decorators__.computed_fields == {}
    assert Other.__pydantic_decorators__.computed_fields is not Model.__pydantic_decorators__.computed_fields


def test_model_with_decorators_and_inheritance():
    class Parent(BaseModel):
        x: int = 1

        @field_validator('x')
        @classmethod
        def val_x(cls, v: int) -> int:
            return v + 1

        @model_validator(mode='after')
        def val_model(self) -> 'Parent':
            return self

    class Child(Parent):
        y: int = 2

        @field_serializer('y')
        def ser_y(self, v: int) -> int:
            return v * 10

        @computed_field
        @property
        def z(self) -> int:
            return 3

    parent_infos = Parent.__pydantic_decorators__
    child_infos = Child.__pydantic_decorators__
    assert list(parent_infos.field_validators) == ['val_x']
    assert list(parent_infos.model_validators) == ['val_model']
    assert parent_infos._field_serializers is None
    assert parent_infos._computed_fields is None
    assert list(child_infos.field_validators) == ['val_x']
    assert list(child_infos.model_validators) == ['val_model']
    assert list(child_infos.field_serializers) == ['ser_y']
    assert list(child_infos.computed_fields) == ['z']
    assert child_infos._validators is None
    assert child_infos._root_validators is None
    assert child_infos._model_serializers is None
    assert child_infos.field_validators['val_x'] is not parent_infos.field_validators['val_x']

    assert Child(x=1).model_dump() == {'x': 2, 'y': 20, 'z': 3}
    assert Child.model_computed_fields.keys() == {'z'}
    assert Parent.model_computed_fields == {}


def test_copy_and_pickle_state():
    class Model(BaseModel):
        x: int = 1

        @field_validator('x')
        @classmethod
        def val_x(cls, v: int) -> int:
            return v

    infos = Model.__pydantic_decorators__
    copied = copy.copy(infos)
    assert copied == infos
    assert copied._validators is None
    assert copied.field_validators is infos.field_validators
    deep = copy.deepcopy(DecoratorInfos())
    assert deep == DecoratorInfos()
    assert all(getattr(deep, '_' + name) is None for name in CATEGORIES)
    restored = pickle.loads(pickle.dumps(DecoratorInfos(computed_fields={})))
    assert restored._computed_fields == {}
    assert restored._validators is None
    assert restored == DecoratorInfos()


def test_build_for_plain_class():
    class Plain:
        @field_validator('x')
        @classmethod
        def val_x(cls, v: int) -> int:
            return v

    infos = DecoratorInfos.build(Plain, replace_wrapped_methods=False)
    assert list(infos.field_validators) == ['val_x']
    assert infos._validators is None

    class Empty:
        pass

    infos = DecoratorInfos.build(Empty, replace_wrapped_methods=False)
    assert all(getattr(infos, '_' + name) is None for name in CATEGORIES)
    assert infos == DecoratorInfos()


def test_concurrent_first_access_yields_a_single_dictionary():
    """Two threads doing the *first* access of a category concurrently must get the same dictionary object
    (a thread switch is forced inside the property getter with a trace hook), so no write can be lost.
    """
    import sys
    import threading

    class Model(BaseModel):
        a: int = 1

    infos = Model.__pydantic_decorators__
    assert infos._field_validators is None
    in_getter = threading.Event()
    release = threading.Event()

    def tracer(frame, event, arg):
        if frame.f_code.co_name == 'fget':

            def local(frame, event, arg):
                if event == 'line' and frame.f_locals.get('value') == {}:
                    in_getter.set()
                    release.wait(5)
                return local

            return local
        return None

    results = {}

    def thread_a():
        sys.settrace(tracer)
        try:
            field_validators = infos.field_validators
        finally:
            sys.settrace(None)
        field_validators['added_by_A'] = 'A'
        results['A'] = field_validators

    def thread_b():
        in_getter.wait(1)
        # (thread A is parked inside the getter; let it resume shortly, whether this thread blocks or not)
        threading.Timer(0.2, release.set).start()
        field_validators = infos.field_validators
        field_validators['added_by_B'] = 'B'
        results['B'] = field_validators

    threads = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    final = Model.__pydantic_decorators__.field_validators
    assert results['A'] is results['B'] is final
    assert sorted(final) == ['added_by_A', 'added_by_B']


def test_lazy_category_first_access_is_reentrant_on_the_same_thread():
    """A same-thread re-entry during the first access of a category must not deadlock: here a GC finalizer running
    inside that first access builds a model class inheriting a validator (which materializes the categories of the new
    class through the same properties). Runs in a subprocess with aggressive GC thresholds and a watchdog.
    """
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import gc, os, sys, threading, faulthandler
        from pydantic import BaseModel, field_validator
        from pydantic._internal._decorators import DecoratorInfos

        def fire():
            faulthandler.dump_traceback(sys.stderr)
            os._exit(3)

        watchdog = threading.Timer(60, fire)
        watchdog.daemon = True
        watchdog.start()

        class Base(BaseModel):
            x: int = 0

            @field_validator('x')
            @classmethod
            def vx(cls, v):
                return v + 1

        built = 0

        class Garbage:
            def __init__(self):
                self.cycle = self

            def __del__(self):
                global built
                K = type('K', (Base,), {'__module__': __name__})
                built += K(x=0).x

        old = gc.get_threshold()
        for thresholds in [(700, 10, 10), (3, 1, 1), (1, 1, 1)]:
            gc.collect()
            gc.set_threshold(*thresholds)
            for i in range(500):
                Garbage()
                infos = DecoratorInfos()
                infos.model_validators
                junk = [[] for _ in range(i % 5)]
                infos.computed_fields
                Garbage()
                infos.validators
        gc.set_threshold(*old)
        gc.collect()
        watchdog.cancel()
        print('ok', built > 0)
        """
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'ok True'
