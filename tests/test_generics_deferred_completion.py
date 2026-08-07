"""Tests for the deferred completion of parametrized generic model classes (`Model[int]`).

The core schema, validator and serializer of classes created by `BaseModel.__class_getitem__()` are only
built when the class is first used, with the same inputs as if this was done during class creation.
"""

import inspect
import threading
from typing import Generic, TypeVar

import pytest
from pydantic_core import SchemaSerializer, SchemaValidator

from pydantic import BaseModel, PydanticUserError, TypeAdapter, ValidationError
from pydantic._internal._mock_val_ser import MockCoreSchema, MockValSer, complete_deferred_model
from pydantic._internal._model_construction import _LazyClassSerializer
from pydantic.plugin._schema_validator import PluggableSchemaValidator

T = TypeVar('T')


def is_deferred(cls: type[BaseModel]) -> bool:
    schema = cls.__dict__.get('__pydantic_core_schema__')
    return isinstance(schema, MockCoreSchema) and schema._deferred_completion is not None


def is_complete(cls: type[BaseModel]) -> bool:
    return (
        cls.__dict__.get('__pydantic_complete__', False)
        and isinstance(cls.__dict__['__pydantic_core_schema__'], dict)
        and isinstance(cls.__dict__['__pydantic_validator__'], (SchemaValidator, PluggableSchemaValidator))
        # (the serializer itself is built on first access, see `_model_construction._LazyClassSerializer`)
        and isinstance(cls.__dict__['__pydantic_serializer__'], (SchemaSerializer, _LazyClassSerializer))
        and isinstance(cls.__pydantic_serializer__, SchemaSerializer)
    )


def make_model(calls: list | None = None):
    class Model(BaseModel, Generic[T]):
        x: T

        @classmethod
        def __pydantic_on_complete__(cls) -> None:
            if calls is not None:
                calls.append(cls.__name__)

    return Model


def test_parametrized_class_completion_is_deferred() -> None:
    calls: list[str] = []
    Model = make_model(calls)
    assert calls == ['Model']

    IntModel = Model[int]
    assert is_deferred(IntModel)
    assert not IntModel.__pydantic_complete__
    assert isinstance(IntModel.__dict__['__pydantic_validator__'], MockValSer)
    assert isinstance(IntModel.__dict__['__pydantic_serializer__'], MockValSer)
    assert calls == ['Model']
    # Fields (and anything only depending on them) are available without completing the class:
    assert IntModel.model_fields['x'].annotation is int
    assert str(inspect.signature(IntModel)) == '(*, x: int) -> None'
    assert is_deferred(IntModel)

    # Same object from the generics cache, still deferred:
    assert Model[int] is IntModel
    assert is_deferred(IntModel)


def test_completed_on_instantiation() -> None:
    calls: list[str] = []
    Model = make_model(calls)
    IntModel = Model[int]

    assert IntModel(x='1').x == 1
    assert is_complete(IntModel)
    assert calls == ['Model', 'Model[int]']
    with pytest.raises(ValidationError):
        IntModel(x='a')
    # The hook isn't called again:
    IntModel(x=2)
    IntModel.model_rebuild()
    assert calls == ['Model', 'Model[int]']


@pytest.mark.parametrize(
    'use',
    [
        pytest.param(lambda m: m.model_validate({'x': 1}), id='model_validate'),
        pytest.param(lambda m: m.model_json_schema(), id='model_json_schema'),
        pytest.param(lambda m: m.__pydantic_core_schema__['type'], id='core_schema_item'),
        pytest.param(lambda m: m.__pydantic_serializer__.to_python, id='serializer_attribute'),
        pytest.param(lambda m: m.model_rebuild(), id='model_rebuild'),
        pytest.param(lambda m: m.model_rebuild(force=True), id='model_rebuild_force'),
        pytest.param(lambda m: TypeAdapter(m), id='type_adapter'),
        pytest.param(lambda m: complete_deferred_model(m), id='complete_deferred_model'),
    ],
)
def test_completion_triggers(use) -> None:
    calls: list[str] = []
    Model = make_model(calls)
    IntModel = Model[int]
    assert is_deferred(IntModel)

    use(IntModel)

    assert is_complete(IntModel)
    assert calls == ['Model', 'Model[int]']


def test_model_rebuild_return_value() -> None:
    Model = make_model()

    assert Model[int].model_rebuild() is None
    assert is_complete(Model[int])
    assert Model[int].model_rebuild() is None
    assert Model[str].model_rebuild(force=True) is True
    assert is_complete(Model[str])


def test_type_adapter_shares_core_attributes() -> None:
    Model = make_model()
    IntModel = Model[int]

    ta = TypeAdapter(IntModel)

    assert is_complete(IntModel)
    assert ta.core_schema is IntModel.__pydantic_core_schema__
    assert ta.validator is IntModel.__pydantic_validator__
    assert ta.serializer is IntModel.__pydantic_serializer__
    assert ta.validate_python({'x': '1'}).x == 1


def test_completed_when_referenced_by_other_model() -> None:
    calls: list[str] = []
    Model = make_model(calls)
    IntModel = Model[int]

    class Outer(BaseModel):
        m: IntModel
        opt: Model[str] | None = None

    # Referenced classes are completed first, and their schema is embedded as for any complete class:
    assert is_complete(IntModel)
    assert is_complete(Model[str])
    assert calls == ['Model', 'Model[int]', 'Model[str]']
    assert Outer.__pydantic_core_schema__['schema']['fields']['m']['schema']['type'] == 'model'
    assert Outer.__pydantic_core_schema__['schema']['fields']['m']['schema']['cls'] is IntModel
    assert Outer(m={'x': '1'}, opt={'x': 'a'}).model_dump() == {'m': {'x': 1}, 'opt': {'x': 'a'}}


def test_subclassing_does_not_require_completion() -> None:
    calls: list[str] = []
    Model = make_model(calls)

    class IntModel(Model[int]):
        y: str = 'y'

    assert is_complete(IntModel)
    assert is_deferred(Model[int])
    assert calls == ['Model', 'IntModel']
    assert IntModel(x='1').model_dump() == {'x': 1, 'y': 'y'}
    assert is_deferred(Model[int])
    assert issubclass(IntModel, Model[int])
    assert isinstance(IntModel(x=1), Model[int])


def test_deferred_completion_failure_then_rebuild() -> None:
    class Model(BaseModel, Generic[T]):
        x: T
        y: 'Undefined'  # noqa: F821

    assert not Model.__pydantic_complete__

    IntModel = Model[int]
    assert is_deferred(IntModel)

    # The deferred completion fails the same way the eager one would have; the regular
    # "class not fully defined" logic then applies:
    with pytest.raises(PydanticUserError, match='`Model\\[int\\]` is not fully defined; you should define `Undefined`'):
        IntModel(x=1, y=2)
    assert not is_deferred(IntModel)
    assert not IntModel.__pydantic_complete__
    assert IntModel.model_rebuild(raise_errors=False, _types_namespace={}) is False

    Undefined = int  # noqa: F841

    # Rebuilt automatically (using the namespace where it is used), as for any incomplete model:
    assert IntModel(x=1, y='2').y == 2
    assert is_complete(IntModel)


def test_deferred_completion_uses_class_creation_namespace() -> None:
    """The deferred completion resolves annotations as it would have been done at class creation
    (i.e. *not* using the namespace of the frame where the class happens to be first used).
    """

    def make():
        Local = int

        class Model(BaseModel, Generic[T]):
            x: T
            y: 'Local'

        return Model

    Model = make()
    IntModel = Model[int]
    assert is_deferred(IntModel)

    def use():
        Local = str  # noqa: F841  (would be picked up by a `model_rebuild()` from this frame)
        return IntModel(x='1', y='2')

    instance = use()
    assert instance.y == 2
    assert IntModel.model_fields['y'].annotation is int


def test_self_referencing_generic() -> None:
    class Node(BaseModel, Generic[T]):
        value: T
        children: 'list[Node[T]]' = []

    IntNode = Node[int]
    node = IntNode(value='1', children=[{'value': 2, 'children': [{'value': '3'}]}])
    assert node.children[0].children[0].value == 3
    assert is_complete(IntNode)
    assert IntNode.model_json_schema()['$defs']['Node_int_']['properties']['children']['items'] == {
        '$ref': '#/$defs/Node_int_'
    }


def test_defer_build_config_still_applies() -> None:
    class Model(BaseModel, Generic[T]):
        model_config = {'defer_build': True}
        x: T

    IntModel = Model[int]
    # `defer_build` takes precedence (regular mocks, rebuilt through `model_rebuild()` on first use):
    assert not is_deferred(IntModel)
    assert isinstance(IntModel.__dict__['__pydantic_validator__'], MockValSer)
    assert IntModel(x='1').x == 1
    assert is_complete(IntModel)


def test_concurrent_first_use_completes_once() -> None:
    calls: list[str] = []
    Model = make_model(calls)
    IntModel = Model[int]
    barrier = threading.Barrier(8)
    results: list[int] = []

    def use() -> None:
        barrier.wait()
        results.append(IntModel(x='1').x)

    threads = [threading.Thread(target=use) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [1] * 8
    assert is_complete(IntModel)
    assert calls == ['Model', 'Model[int]']
