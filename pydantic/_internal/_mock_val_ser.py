from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from pydantic_core import CoreSchema, SchemaSerializer, SchemaValidator

from ..errors import PydanticErrorCodes, PydanticUserError
from ..plugin._schema_validator import PluggableSchemaValidator

if TYPE_CHECKING:
    from ..dataclasses import PydanticDataclass
    from ..main import BaseModel
    from ..type_adapter import TypeAdapter


ValSer = TypeVar('ValSer', bound=SchemaValidator | PluggableSchemaValidator | SchemaSerializer)
T = TypeVar('T')


class MockCoreSchema(Mapping[str, Any]):
    """Mocker for `pydantic_core.CoreSchema` which optionally attempts to
    rebuild the thing it's mocking when one of its methods is accessed and raises an error if that fails.
    """

    __slots__ = '_error_message', '_code', '_attempt_rebuild', '_built_memo', '_deferred_completion'

    def __init__(
        self,
        error_message: str,
        *,
        code: PydanticErrorCodes,
        attempt_rebuild: Callable[[], CoreSchema | None] | None = None,
        deferred_completion: Callable[[], None] | None = None,
    ) -> None:
        self._error_message = error_message
        self._code: PydanticErrorCodes = code
        self._attempt_rebuild = attempt_rebuild
        self._built_memo: CoreSchema | None = None
        # Only set for parametrized generic model classes whose completion was deferred
        # at class creation (see `_model_construction.defer_model_class_completion()`):
        self._deferred_completion = deferred_completion

    def __getitem__(self, key: str) -> Any:
        return self._get_built().__getitem__(key)

    def __len__(self) -> int:
        return self._get_built().__len__()

    def __iter__(self) -> Iterator[str]:
        return self._get_built().__iter__()

    def _get_built(self) -> CoreSchema:
        if self._built_memo is not None:
            return self._built_memo

        if self._attempt_rebuild:
            schema = self._attempt_rebuild()
            if schema is not None:
                self._built_memo = schema
                return schema
        raise PydanticUserError(self._error_message, code=self._code)

    def rebuild(self) -> CoreSchema | None:
        self._built_memo = None
        if self._attempt_rebuild:
            schema = self._attempt_rebuild()
            if schema is not None:
                return schema
            else:
                raise PydanticUserError(self._error_message, code=self._code)
        return None


class MockValSer(Generic[ValSer]):
    """Mocker for `pydantic_core.SchemaValidator` or `pydantic_core.SchemaSerializer` which optionally attempts to
    rebuild the thing it's mocking when one of its methods is accessed and raises an error if that fails.
    """

    __slots__ = '_error_message', '_code', '_val_or_ser', '_attempt_rebuild'

    def __init__(
        self,
        error_message: str,
        *,
        code: PydanticErrorCodes,
        val_or_ser: Literal['validator', 'serializer'],
        attempt_rebuild: Callable[[], ValSer | None] | None = None,
    ) -> None:
        self._error_message = error_message
        self._val_or_ser = SchemaValidator if val_or_ser == 'validator' else SchemaSerializer
        self._code: PydanticErrorCodes = code
        self._attempt_rebuild = attempt_rebuild

    def __getattr__(self, item: str) -> None:
        __tracebackhide__ = True
        if self._attempt_rebuild:
            val_ser = self._attempt_rebuild()
            if val_ser is not None:
                return getattr(val_ser, item)

        # raise an AttributeError if `item` doesn't exist
        getattr(self._val_or_ser, item)
        raise PydanticUserError(self._error_message, code=self._code)

    def rebuild(self) -> ValSer | None:
        if self._attempt_rebuild:
            val_ser = self._attempt_rebuild()
            if val_ser is not None:
                return val_ser
            else:
                raise PydanticUserError(self._error_message, code=self._code)
        return None


def set_type_adapter_mocks(adapter: TypeAdapter) -> None:
    """Set `core_schema`, `validator` and `serializer` to mock core types on a type adapter instance.

    Args:
        adapter: The type adapter instance to set the mocks on
    """
    type_repr = str(adapter._type)
    undefined_type_error_message = (
        f'`TypeAdapter[{type_repr}]` is not fully defined; you should define `{type_repr}` and all referenced types,'
        f' then call `.rebuild()` on the instance.'
    )

    def attempt_rebuild_fn(attr_fn: Callable[[TypeAdapter], T]) -> Callable[[], T | None]:
        def handler() -> T | None:
            if adapter.rebuild(raise_errors=False, _parent_namespace_depth=5) is not False:
                return attr_fn(adapter)
            return None

        return handler

    adapter.core_schema = MockCoreSchema(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        attempt_rebuild=attempt_rebuild_fn(lambda ta: ta.core_schema),
    )
    adapter.validator = MockValSer(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        val_or_ser='validator',
        attempt_rebuild=attempt_rebuild_fn(lambda ta: ta.validator),
    )
    adapter.serializer = MockValSer(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        val_or_ser='serializer',
        attempt_rebuild=attempt_rebuild_fn(lambda ta: ta.serializer),
    )


class _RebuildModelAndGetAttribute:
    """The `attempt_rebuild` callable of the mocks set on an incomplete Pydantic model: try rebuilding
    the model, and return the now set attribute if it succeeded.

    This is a (cheap to create) equivalent of a closure over the class and attribute name. It is called
    from the mock's method accessed by the user, hence the parent namespace depth of 5 (this `__call__()`
    frame, the mock frame, and then the user's frames).
    """

    __slots__ = ('_cls', '_attribute', '_mock')

    def __init__(self, cls: type[BaseModel], attribute: str, /) -> None:
        self._cls = cls
        self._attribute = attribute
        # The mock object this is the `attempt_rebuild` of, only set if the completion of the class was deferred:
        self._mock: MockCoreSchema | MockValSer[Any] | None = None

    def __call__(self) -> Any | None:
        cls = self._cls
        if cls.model_rebuild(raise_errors=False, _parent_namespace_depth=5) is not False:
            return getattr(cls, self._attribute)
        if (mock := self._mock) is not None:
            # The completion of this class was deferred, and has now been attempted by `model_rebuild()` exactly
            # as it would have been during class creation -- and failed the same way: the mock objects that would
            # have been set on the class back then are now set. To raise the same error as these would, their
            # error message (mentioning the undefined annotation) is used from now on:
            replacement = cls.__dict__.get(self._attribute)
            if isinstance(replacement, (MockCoreSchema, MockValSer)) and replacement is not mock:
                mock._error_message = replacement._error_message
        return None


def complete_deferred_model(cls: type[Any]) -> None:
    """If `cls` is a (parametrized generic) model class whose completion was deferred at class creation
    and not attempted since then, complete it now (exactly as it would have been at class creation).

    This is a no-op in any other case.
    """
    try:
        schema = cls.__dict__['__pydantic_core_schema__']
    except (AttributeError, KeyError, TypeError):
        return
    if type(schema) is MockCoreSchema and (deferred_completion := schema._deferred_completion) is not None:
        deferred_completion()


class _RebuildDataclassAndGetAttribute:
    """Same as `_RebuildModelAndGetAttribute`, for Pydantic dataclasses."""

    __slots__ = ('_cls', '_attribute')

    def __init__(self, cls: type[PydanticDataclass], attribute: str, /) -> None:
        self._cls = cls
        self._attribute = attribute

    def __call__(self) -> Any | None:
        from ..dataclasses import rebuild_dataclass

        cls = self._cls
        if rebuild_dataclass(cls, raise_errors=False, _parent_namespace_depth=5) is not False:
            return getattr(cls, self._attribute)
        return None


def set_model_mocks(
    cls: type[BaseModel], undefined_name: str | None = None, *, deferred_completion: Callable[[], None] | None = None
) -> None:
    """Set `__pydantic_core_schema__`, `__pydantic_validator__` and `__pydantic_serializer__` to mock core types on a model.

    Args:
        cls: The model class to set the mocks on
        undefined_name: Name of the undefined thing, used in error messages
        deferred_completion: The function completing the class as it would have been during class creation,
            if this was deferred (in which case `cls.model_rebuild()` will call it first).
    """
    undefined_name = undefined_name if undefined_name is not None else 'all referenced types'

    undefined_type_error_message = (
        f'`{cls.__name__}` is not fully defined; you should define {undefined_name},'
        f' then call `{cls.__name__}.model_rebuild()`.'
    )

    core_schema_rebuild = _RebuildModelAndGetAttribute(cls, '__pydantic_core_schema__')
    validator_rebuild = _RebuildModelAndGetAttribute(cls, '__pydantic_validator__')
    serializer_rebuild = _RebuildModelAndGetAttribute(cls, '__pydantic_serializer__')
    core_schema = cls.__pydantic_core_schema__ = MockCoreSchema(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        attempt_rebuild=core_schema_rebuild,
        deferred_completion=deferred_completion,
    )
    validator = cls.__pydantic_validator__ = MockValSer(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        val_or_ser='validator',
        attempt_rebuild=validator_rebuild,
    )
    serializer = cls.__pydantic_serializer__ = MockValSer(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        val_or_ser='serializer',
        attempt_rebuild=serializer_rebuild,
    )
    if deferred_completion is not None:
        core_schema_rebuild._mock = core_schema
        validator_rebuild._mock = validator
        serializer_rebuild._mock = serializer


def set_dataclass_mocks(cls: type[PydanticDataclass], undefined_name: str | None = None) -> None:
    """Set `__pydantic_validator__` and `__pydantic_serializer__` to `MockValSer`s on a dataclass.

    Args:
        cls: The model class to set the mocks on
        undefined_name: Name of the undefined thing, used in error messages
    """
    undefined_name = undefined_name if undefined_name is not None else 'all referenced types'

    undefined_type_error_message = (
        f'`{cls.__name__}` is not fully defined; you should define {undefined_name},'
        f' then call `pydantic.dataclasses.rebuild_dataclass({cls.__name__})`.'
    )

    cls.__pydantic_core_schema__ = MockCoreSchema(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        attempt_rebuild=_RebuildDataclassAndGetAttribute(cls, '__pydantic_core_schema__'),
    )
    cls.__pydantic_validator__ = MockValSer(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        val_or_ser='validator',
        attempt_rebuild=_RebuildDataclassAndGetAttribute(cls, '__pydantic_validator__'),
    )
    cls.__pydantic_serializer__ = MockValSer(  # pyright: ignore[reportAttributeAccessIssue]
        undefined_type_error_message,
        code='class-not-fully-defined',
        val_or_ser='serializer',
        attempt_rebuild=_RebuildDataclassAndGetAttribute(cls, '__pydantic_serializer__'),
    )
