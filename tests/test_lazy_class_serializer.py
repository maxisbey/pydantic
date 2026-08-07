"""The `SchemaSerializer` of model classes is built on first access (`_model_construction._LazyClassSerializer`)."""

import threading
from typing import Optional

from pydantic_core import SchemaSerializer

from pydantic import BaseModel, TypeAdapter, create_model
from pydantic._internal._model_construction import _LazyClassSerializer


def raw_serializer(cls: type[BaseModel]):
    return cls.__dict__.get('__pydantic_serializer__')


def test_built_on_first_class_access():
    class Model(BaseModel):
        a: int = 1

    placeholder = raw_serializer(Model)
    assert isinstance(placeholder, _LazyClassSerializer)
    assert (
        repr(placeholder)
        == '<__pydantic_serializer__ of test_built_on_first_class_access.<locals>.Model (built on first access)>'
    )
    assert Model.__pydantic_complete__
    serializer = Model.__pydantic_serializer__
    assert isinstance(serializer, SchemaSerializer)
    assert raw_serializer(Model) is serializer
    assert Model.__pydantic_serializer__ is serializer


def test_built_on_first_instance_use():
    class Model(BaseModel):
        a: int = 1

    m = Model()
    assert isinstance(raw_serializer(Model), _LazyClassSerializer)
    assert m.model_dump() == {'a': 1}
    assert isinstance(raw_serializer(Model), SchemaSerializer)
    assert m.model_dump_json() == '{"a":1}'
    assert m.__pydantic_serializer__ is Model.__pydantic_serializer__


def test_type_adapter_shares_the_class_serializer():
    class Model(BaseModel):
        a: int = 1

    ta = TypeAdapter(Model)
    assert isinstance(ta.serializer, SchemaSerializer)
    assert ta.serializer is Model.__pydantic_serializer__
    assert ta.dump_json(Model(a=2)) == b'{"a":2}'


def test_prebuilt_serializer_of_referenced_model_is_built_and_reused():
    class Inner(BaseModel):
        x: int = 0

    class Outer(BaseModel):
        inner: Inner
        others: list[Inner] = []

    assert isinstance(raw_serializer(Inner), _LazyClassSerializer)
    assert Outer(inner={'x': 1}).model_dump() == {'inner': {'x': 1}, 'others': []}
    # Building `Outer`'s serializer looked `Inner`'s up (prebuilt reuse), which built it:
    assert isinstance(raw_serializer(Inner), SchemaSerializer)

    # A type adapter over a container of models does the same:
    class Item(BaseModel):
        v: str = 'v'

    ta = TypeAdapter(list[Item])
    assert ta.dump_python([Item()]) == [{'v': 'v'}]
    assert isinstance(raw_serializer(Item), SchemaSerializer)


def test_self_referencing_and_interconnected_models():
    class Node(BaseModel):
        value: int
        next: Optional['Node'] = None

    n = Node(value=1, next={'value': 2, 'next': {'value': 3}})
    assert n.model_dump() == {'value': 1, 'next': {'value': 2, 'next': {'value': 3, 'next': None}}}

    classes: list[type[BaseModel]] = []
    for i in range(40):
        fields = {'value': (int, ...)}
        for j, prev in enumerate(classes[-3:]):
            fields[f'ref{j}'] = (prev | None, None)
        classes.append(create_model(f'N{i}', **fields))
    last = classes[-1]
    instance = last.model_validate({'value': 1, 'ref2': {'value': 2}})
    # (would take forever if the serializers of the referenced classes were rebuilt inline instead of reused)
    assert instance.model_dump(exclude_none=True) == {'value': 1, 'ref2': {'value': 2}}
    assert all(isinstance(raw_serializer(cls), SchemaSerializer) for cls in classes[:-1])


def test_force_rebuild_does_not_build_and_resets():
    class Model(BaseModel):
        a: int

    placeholder = raw_serializer(Model)
    Model.model_fields['a'].exclude = True
    assert Model.model_rebuild(force=True)
    new_placeholder = raw_serializer(Model)
    assert isinstance(new_placeholder, _LazyClassSerializer) and new_placeholder is not placeholder
    assert Model(a=1).model_dump() == {}


def test_concurrent_first_access():
    class Model(BaseModel):
        a: int = 1

    results = []
    barrier = threading.Barrier(8)

    def use():
        barrier.wait()
        results.append(Model(a=3).model_dump_json())

    threads = [threading.Thread(target=use) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ['{"a":3}'] * 8
    assert isinstance(raw_serializer(Model), SchemaSerializer)


def test_subclass_has_its_own():
    class Parent(BaseModel):
        a: int = 1

    class Child(Parent):
        b: int = 2

    assert Child().model_dump() == {'a': 1, 'b': 2}
    assert isinstance(raw_serializer(Child), SchemaSerializer)
    assert isinstance(raw_serializer(Parent), _LazyClassSerializer)
    assert Parent().model_dump() == {'a': 1}
