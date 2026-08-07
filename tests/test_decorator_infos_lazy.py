"""The per-category dictionaries of `DecoratorInfos` are only materialized when accessed (most classes don't
define any decorator). These tests pin that this is transparent through the public attributes."""

import pytest

from pydantic import field_validator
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
