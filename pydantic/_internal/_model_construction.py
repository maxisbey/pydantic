"""Private logic for creating models."""

from __future__ import annotations as _annotations

import operator
import sys
import threading
import typing
import warnings
import weakref
from abc import ABCMeta
from collections.abc import Callable, Mapping
from functools import cache, wraps
from types import FunctionType
from typing import TYPE_CHECKING, Any, ForwardRef, Generic, Literal, NoReturn, TypeVar, cast

from pydantic_core import CoreSchema, PydanticUndefined, SchemaSerializer, SchemaValidator, _pydantic_core
from typing_extensions import (  # noqa: UP035 (for `get_args` and `get_origin`)
    TypeAliasType,
    dataclass_transform,
    deprecated,
    get_args,
    get_origin,
)
from typing_inspection import typing_objects

from ..errors import PydanticUndefinedAnnotation, PydanticUserError
from ..plugin._loader import get_plugins
from ..plugin._schema_validator import create_schema_validator
from ..warnings import GenericBeforeBaseModelWarning, PydanticDeprecatedSince20, PydanticDeprecatedSince210
from ._class_namespace import type_own_dict_get
from ._config import ConfigWrapper
from ._decorators import DecoratorInfos, PydanticDescriptorProxy, get_attribute_from_bases, unwrap_wrapped_function
from ._fields import (
    collect_model_fields,
    getattr_from_model_class,
    is_valid_field_name,
    is_valid_privateattr_name,
    rebuild_model_fields,
)
from ._generate_schema import GenerateSchema, InvalidSchemaError
from ._generics import PydanticGenericMetadata, get_model_typevars_map
from ._import_utils import import_cached_base_model, import_cached_field_info
from ._mock_val_ser import MockCoreSchema, set_model_mocks
from ._namespace_utils import NsResolver
from ._signature import LazySignature
from ._typing_extra import (
    eval_type,
    is_classvar_annotation,
    parent_frame_namespace,
)
from ._utils import SafeGetItemProxy

if TYPE_CHECKING:
    from ..fields import Field as PydanticModelField
    from ..fields import FieldInfo, ModelPrivateAttr
    from ..fields import PrivateAttr as PydanticModelPrivateAttr
    from ..main import BaseModel
    from ._fields import PydanticExtraInfo
else:
    PydanticModelField = object()
    PydanticModelPrivateAttr = object()

object_setattr = object.__setattr__

_rebuild_lock = threading.RLock()
"""
A lock used to make model rebuilds thread-safe when first instantiating an incomplete model.

Rebuilding a model isn't thread-safe (the class attributes are mutated during the rebuild,
while other threads may be reading them to perform validation/serialization), so `model_rebuild()`
calls are serialized using this lock. The lock is reentrant, as rebuilding a model can trigger the
rebuild of another one (e.g. when a generic origin is rebuilt during parametrization in
`__class_getitem__()`). For the same reason, the lock is global and not per-class: two threads
holding their own class's lock could otherwise request the other's and deadlock.

The same lock is used when completing a parametrized generic model class whose completion was deferred.
"""


_dict_setitem = dict.__setitem__


class _ModelNamespaceDict(dict):
    """A dictionary subclass that intercepts attribute setting on model classes and
    warns about overriding of decorators.

    This is the pure Python version of `pydantic-core`'s `_ModelNamespaceDict` (implementing `__setitem__()`
    -- called for every assignment of every model class body -- natively), used on Python implementations
    other than CPython (available as `_PythonModelNamespaceDict`, see below).
    """

    def __setitem__(self, k: str, v: object) -> None:
        # Called for every assignment in a model class body, so this is kept as cheap as possible
        # for the common case of a name not already present in the namespace:
        if k in self:
            existing: Any = self.get(k, None)
            if existing and v is not existing and isinstance(existing, PydanticDescriptorProxy):
                warnings.warn(
                    f'`{k}` overrides an existing Pydantic `{existing.decorator_info.decorator_repr}` decorator',
                    stacklevel=2,
                )

        _dict_setitem(self, k, v)


_PythonModelNamespaceDict = _ModelNamespaceDict
# On CPython, `pydantic-core` provides this same `dict` subclass with `__setitem__()` implemented natively.
# As the mapping returned by `ModelMetaclass.__prepare__()`, every name bound while executing the body of
# a model class goes through it, and a Python-level `__setitem__()` call for each of them is measurably slower.
_ModelNamespaceDict = getattr(_pydantic_core, '_ModelNamespaceDict', _PythonModelNamespaceDict)


def NoInitField(
    *,
    init: Literal[False] = False,
) -> Any:
    """Only for typing purposes. Used as default value of `__pydantic_fields_set__`,
    `__pydantic_extra__`, `__pydantic_private__`, so they could be ignored when
    synthesizing the `__init__` signature.
    """


# For ModelMetaclass.register():
_T = TypeVar('_T')


_NO_ABSTRACT_METHODS: frozenset[str] = frozenset()
"""The `__abstractmethods__` value shared by all the model classes without abstract methods."""


@dataclass_transform(kw_only_default=True, field_specifiers=(PydanticModelField, PydanticModelPrivateAttr, NoInitField))
class ModelMetaclass(ABCMeta):
    def __new__(
        mcs,
        cls_name: str,
        bases: tuple[type[Any], ...],
        namespace: dict[str, Any],
        __pydantic_generic_metadata__: PydanticGenericMetadata | None = None,
        __pydantic_reset_parent_namespace__: bool = True,
        _create_model_module: str | None = None,
        **kwargs: Any,
    ) -> type:
        """Metaclass for creating Pydantic models.

        Args:
            cls_name: The name of the class to be created.
            bases: The base classes of the class to be created.
            namespace: The attribute dictionary of the class to be created.
            __pydantic_generic_metadata__: Metadata for generic models.
            __pydantic_reset_parent_namespace__: Reset parent namespace.
            _create_model_module: The module of the class to be created, if created by `create_model`.
            **kwargs: Catch-all for any other keyword arguments.

        Returns:
            The new class created by the metaclass.
        """
        # Note `ModelMetaclass` refers to `BaseModel`, but is also used to *create* `BaseModel`, so we rely on the fact
        # that `BaseModel` itself won't have any bases, but any subclass of it will, to determine whether the `__new__`
        # call we're in the middle of is for the `BaseModel` class.
        if bases:
            raw_annotations: dict[str, Any]
            if sys.version_info >= (3, 14):
                if (
                    '__annotations__' in namespace
                ):  # `from __future__ import annotations` was used in the model's module
                    raw_annotations = namespace['__annotations__']
                else:
                    # See https://docs.python.org/3.14/library/annotationlib.html#using-annotations-in-a-metaclass:
                    from annotationlib import Format, call_annotate_function, get_annotate_from_class_namespace

                    if annotate := get_annotate_from_class_namespace(namespace):
                        try:
                            # Try the VALUE format first, as it is way more expensive to use the FORWARDREF format:
                            raw_annotations = call_annotate_function(annotate, format=Format.VALUE)
                        except Exception:
                            raw_annotations = call_annotate_function(annotate, format=Format.FORWARDREF)
                    else:
                        raw_annotations = {}
            else:
                raw_annotations = namespace.get('__annotations__', {})

            base_field_names, class_vars, base_private_attributes = mcs._collect_bases_data(bases)

            config_wrapper = ConfigWrapper.for_model(bases, namespace, raw_annotations, kwargs)
            namespace['model_config'] = config_wrapper.config_dict
            ignored_types, defer_build, frozen = config_wrapper._settings('ignored_types', 'defer_build', 'frozen')
            private_attributes = inspect_namespace(
                namespace, raw_annotations, ignored_types, class_vars, base_field_names
            )
            if private_attributes or base_private_attributes:
                original_model_post_init = get_model_post_init(namespace, bases)
                if original_model_post_init is not None:
                    # if there are private attributes and a model_post_init function, we handle both

                    @wraps(original_model_post_init)
                    def wrapped_model_post_init(self: BaseModel, context: Any, /) -> None:
                        """We need to both initialize private attributes and call the user-defined model_post_init
                        method.
                        """
                        init_private_attributes(self, context)
                        original_model_post_init(self, context)

                    namespace['model_post_init'] = wrapped_model_post_init
                else:
                    namespace['model_post_init'] = init_private_attributes

            namespace['__class_vars__'] = class_vars
            namespace['__private_attributes__'] = {**base_private_attributes, **private_attributes}

            cls: type[BaseModel] = super().__new__(mcs, cls_name, bases, namespace, **kwargs)  # pyright: ignore[reportAssignmentType]
            BaseModel_ = import_cached_base_model()

            mro = cls.__mro__
            if Generic in mro and mro.index(Generic) < mro.index(BaseModel_):
                warnings.warn(
                    GenericBeforeBaseModelWarning(
                        'Classes should inherit from `BaseModel` before generic classes (e.g. `typing.Generic[T]`) '
                        'for pydantic generics to work properly.'
                    ),
                    stacklevel=2,
                )

            custom_init = not getattr(cls.__init__, '__pydantic_base_init__', False)
            post_init = None if cls.model_post_init is BaseModel_.model_post_init else 'model_post_init'

            decorators = DecoratorInfos.build(cls)  # (with `replace_wrapped_methods=True`, the default)
            if decorators._computed_fields:
                decorators.update_from_config(config_wrapper)

            # Use the getattr below to grab the __parameters__ from the `typing.Generic` parent class
            generic_metadata: PydanticGenericMetadata
            if __pydantic_generic_metadata__:
                generic_metadata = __pydantic_generic_metadata__
            else:
                if mcs is ModelMetaclass:
                    parent_parameters = getattr_from_model_class(cls, '__pydantic_generic_metadata__', {}).get(
                        'parameters', ()
                    )
                    parameters = getattr_from_model_class(cls, '__parameters__', None) or parent_parameters
                else:
                    parent_parameters = getattr(cls, '__pydantic_generic_metadata__', {}).get('parameters', ())
                    parameters = getattr(cls, '__parameters__', None) or parent_parameters
                if parameters and parent_parameters and not all(x in parameters for x in parent_parameters):
                    from ..root_model import RootModelRootType

                    missing_parameters = tuple(x for x in parameters if x not in parent_parameters)
                    if RootModelRootType in parent_parameters and RootModelRootType not in parameters:
                        # This is a special case where the user has subclassed RootModel, but has not parameterized
                        # RootModel with the generic type identifiers being used. Ex:
                        # class MyModel(RootModel, Generic[T]):
                        #    root: T
                        # Should instead just be:
                        # class MyModel(RootModel[T]):
                        #   root: T
                        parameters_str = ', '.join([x.__name__ for x in missing_parameters])
                        error_message = (
                            f'{cls.__name__} is a subclass of `RootModel`, but does not include the generic type identifier(s) '
                            f'{parameters_str} in its parameters. '
                            f'You should parametrize RootModel directly, e.g., `class {cls.__name__}(RootModel[{parameters_str}]): ...`.'
                        )
                    else:
                        combined_parameters = parent_parameters + missing_parameters
                        parameters_str = ', '.join([str(x) for x in combined_parameters])
                        generic_type_label = f'typing.Generic[{parameters_str}]'
                        error_message = (
                            f'All parameters must be present on typing.Generic;'
                            f' you should inherit from {generic_type_label}.'
                        )
                        if Generic not in bases:  # pragma: no cover
                            # We raise an error here not because it is desirable, but because some cases are mishandled.
                            # It would be nice to remove this error and still have things behave as expected, it's just
                            # challenging because we are using a custom `__class_getitem__` to parametrize generic models,
                            # and not returning a typing._GenericAlias from it.
                            bases_str = ', '.join([x.__name__ for x in bases] + [generic_type_label])
                            error_message += (
                                f' Note: `typing.Generic` must go last: `class {cls.__name__}({bases_str}): ...`)'
                            )
                    raise TypeError(error_message)

                generic_metadata = {
                    'origin': None,
                    'args': (),
                    'parameters': parameters,
                }

            # The class attributes are set next to each other on purpose: setting an attribute on a class
            # invalidates its attribute lookup cache, so interleaving lookups on `cls` with these is slower.
            if not type_own_dict_get(cls, '__abstractmethods__', True):
                # `ABCMeta` creates a new (GC-tracked) empty frozenset for every class; share a single one instead,
                # so that each model class retains one less object to be traversed by the garbage collector.
                cls.__abstractmethods__ = _NO_ABSTRACT_METHODS
            cls.__pydantic_custom_init__ = custom_init
            cls.__pydantic_post_init__ = post_init
            cls.__pydantic_setattr_handlers__ = {}
            cls.__pydantic_decorators__ = decorators
            cls.__pydantic_generic_metadata__ = generic_metadata
            cls.__pydantic_complete__ = False  # Ensure this specific class gets completed

            # preserve `__set_name__` protocol defined in https://peps.python.org/pep-0487
            # for attributes not in `new_namespace` (e.g. private attributes)
            for name, obj in private_attributes.items():
                obj.__set_name__(cls, name)

            if __pydantic_reset_parent_namespace__:
                parent_namespace: dict[str, Any] | None = parent_frame_namespace()
                if parent_namespace is not None:
                    parent_namespace = build_lenient_weakvaluedict(parent_namespace)
                cls.__pydantic_parent_namespace__ = parent_namespace
            else:
                parent_namespace = getattr(cls, '__pydantic_parent_namespace__', None)
            if parent_namespace is not None and isinstance(parent_namespace, dict):
                parent_namespace = unpack_lenient_weakvaluedict(parent_namespace)

            ns_resolver = NsResolver(None, parent_namespace)  # (positional arguments as this is slightly cheaper)
            typevars_map = get_model_typevars_map(cls)

            fields_complete = set_model_fields(
                cls, config_wrapper=config_wrapper, ns_resolver=ns_resolver, typevars_map=typevars_map
            )

            # This is also set in `complete_model_class()`, after schema gen because they are recreated.
            # We set them here as well for backwards compatibility:
            cls.__pydantic_computed_fields__ = (
                {k: v.info for k, v in computed_fields.items()}
                if (computed_fields := decorators._computed_fields)
                else {}
            )

            if defer_build:
                set_model_mocks(cls)
            elif generic_metadata['origin'] is not None:
                # This is a parametrized generic model class (e.g. `Model[int]`), being created by
                # `BaseModel.__class_getitem__()`. Such classes are commonly only created to be subclassed
                # (`class IntModel(Model[int]): ...`) or are never used directly, so the (costly) core schema,
                # validator and serializer creation is deferred until the class is actually used (instantiated,
                # referenced as an annotation in another model or type adapter, rebuilt, or any access to these
                # attributes).
                defer_model_class_completion(cls, config_wrapper, _create_model_module)
            else:
                # Any operation that requires accessing the field infos instances should be put inside
                # `complete_model_class()`:
                complete_model_class(
                    cls,
                    config_wrapper,
                    ns_resolver,
                    raise_errors=False,
                    create_model_module=_create_model_module,
                    typevars_map=typevars_map,
                    fields_complete=fields_complete,
                )

            if frozen and '__hash__' not in namespace:
                set_default_hash_func(cls, bases)

            # using super(cls, cls) on the next line ensures we only call the parent class's __pydantic_init_subclass__
            # I believe the `type: ignore` is only necessary because mypy doesn't realize that this code branch is
            # only hit for _proper_ subclasses of BaseModel
            super(cls, cls).__pydantic_init_subclass__(**kwargs)  # type: ignore[misc]
            return cls
        else:
            # These are instance variables, but have been assigned to `NoInitField` to trick the type checker.
            for instance_slot in '__pydantic_fields_set__', '__pydantic_extra__', '__pydantic_private__':
                namespace.pop(
                    instance_slot,
                    None,  # In case the metaclass is used with a class other than `BaseModel`.
                )
            namespace.get('__annotations__', {}).clear()
            return super().__new__(mcs, cls_name, bases, namespace, **kwargs)

    if not TYPE_CHECKING:  # pragma: no branch
        # We put `__getattr__` in a non-TYPE_CHECKING block because otherwise, mypy allows arbitrary attribute access

        def __getattr__(self, item: str) -> Any:
            """This is necessary to keep attribute access working for class attribute access."""
            # Note: `_fields._getattr_from_model_class()` and the `pydantic-core` implementations (among which the
            # attribute access slot installed on this exact class below) mirror this logic and must be kept in sync.
            private_attributes = self.__dict__.get('__private_attributes__')
            if private_attributes and item in private_attributes:
                return private_attributes[item]
            raise AttributeError(item)

    @classmethod
    def __prepare__(cls, *args: Any, **kwargs: Any) -> dict[str, object]:
        return _ModelNamespaceDict()

    # Due to performance and memory issues, in the ABCMeta.__subclasscheck__ implementation, we don't support
    # registered virtual subclasses. See https://github.com/python/cpython/issues/92810#issuecomment-2762454345.
    # This may change once CPython is fixed (possibly in 3.15), in which case we should conditionally
    # define `register()`.
    def register(self, subclass: type[_T]) -> type[_T]:
        warnings.warn(
            f"For performance reasons, virtual subclasses registered using '{self.__qualname__}.register()' "
            "are not supported in 'isinstance()' and 'issubclass()' checks.",
            stacklevel=2,
        )
        return super().register(subclass)

    __instancecheck__ = type.__instancecheck__  # pyright: ignore[reportAssignmentType]
    __subclasscheck__ = type.__subclasscheck__  # pyright: ignore[reportAssignmentType]

    @staticmethod
    def _collect_bases_data(bases: tuple[type[Any], ...]) -> tuple[set[str], set[str], dict[str, ModelPrivateAttr]]:
        BaseModel = import_cached_base_model()

        field_names: set[str] = set()
        class_vars: set[str] = set()
        private_attributes: dict[str, ModelPrivateAttr] = {}
        for base in bases:
            if base is not BaseModel and issubclass(base, BaseModel):
                # model_fields might not be defined yet in the case of generics, so we use getattr here:
                base_fields = getattr(base, '__pydantic_fields__', None)
                if base_fields:
                    field_names.update(base_fields)
                if base_class_vars := base.__class_vars__:
                    class_vars.update(base_class_vars)
                if base_private_attributes := base.__private_attributes__:
                    private_attributes.update(base_private_attributes)
        return field_names, class_vars, private_attributes

    @property
    @deprecated(
        'The `__fields__` attribute is deprecated, use the `model_fields` class property instead.', category=None
    )
    def __fields__(self) -> dict[str, FieldInfo]:
        warnings.warn(
            'The `__fields__` attribute is deprecated, use the `model_fields` class property instead.',
            PydanticDeprecatedSince20,
            stacklevel=2,
        )
        return getattr(self, '__pydantic_fields__', {})

    @property
    def __pydantic_fields_complete__(self) -> bool:
        """Whether the fields were successfully collected (i.e. type hints were successfully resolved).

        This is a private attribute, not meant to be used outside Pydantic.
        """
        field_infos: dict[str, FieldInfo] | None = type_own_dict_get(self, '__pydantic_fields__', None)
        if field_infos is None:
            return False

        pydantic_extra_info: PydanticExtraInfo | None = self.__pydantic_extra_info__  # pyright: ignore[reportAttributeAccessIssue]
        if pydantic_extra_info is not None and not pydantic_extra_info.complete:
            return False

        for field_info in field_infos.values():
            if not field_info._complete:
                return False
        return True

    def __dir__(self) -> list[str]:
        attributes = list(super().__dir__())
        if '__fields__' in attributes:
            attributes.remove('__fields__')
        return attributes


# A Python-level `__getattr__()` on a metaclass makes CPython use a generic slot function for *every* attribute access
# on its classes (`type.__getattribute__()` called through a temporary method wrapper, and for a missing attribute a
# formatted `AttributeError`, cleared to call `__getattr__()` in a Python frame, which raises again), several times
# the cost of an attribute access on a plain class -- and class attribute accesses on models are ubiquitous during class
# creation, schema generation and at runtime. On CPython, `pydantic-core` implements the equivalent of that generic
# slot plus `ModelMetaclass.__getattr__()` as a C function, set as the slot of this exact type object: metaclasses
# deriving from `ModelMetaclass` (for which CPython computes the generic slot from the `__getattr__()` above, or from
# their own `__getattr__()`/`__getattribute__()`) and later assignments of these methods on `ModelMetaclass` (which
# make CPython recompute the slot) behave exactly as with the Python method alone.
_install_model_metaclass_getattro = getattr(_pydantic_core, '_install_model_metaclass_getattro', None)
if _install_model_metaclass_getattro is not None:  # pragma: no branch
    _install_model_metaclass_getattro(ModelMetaclass)


def init_private_attributes(self: BaseModel, context: Any, /) -> None:
    """This function is meant to behave like a BaseModel method to initialize private attributes.

    It takes context as an argument since that's what pydantic-core passes when calling it.

    Args:
        self: The BaseModel instance.
        context: The context.
    """
    if getattr(self, '__pydantic_private__', None) is None:
        pydantic_private = {}
        for name, private_attr in self.__private_attributes__.items():
            # Avoid needlessly creating a new dict for the validated data:
            if private_attr.default_factory_takes_validated_data:
                default = private_attr.get_default(
                    call_default_factory=True, validated_data={**self.__dict__, **pydantic_private}
                )
            else:
                default = private_attr.get_default(call_default_factory=True)
            if default is not PydanticUndefined:
                pydantic_private[name] = default
        object_setattr(self, '__pydantic_private__', pydantic_private)


def get_model_post_init(namespace: dict[str, Any], bases: tuple[type[Any], ...]) -> Callable[..., Any] | None:
    """Get the `model_post_init` method from the namespace or the class bases, or `None` if not defined."""
    if 'model_post_init' in namespace:
        return namespace['model_post_init']

    BaseModel = import_cached_base_model()

    model_post_init = get_attribute_from_bases(bases, 'model_post_init')
    if model_post_init is not BaseModel.model_post_init:
        return model_post_init


def inspect_namespace(  # noqa C901
    namespace: dict[str, Any],
    raw_annotations: dict[str, Any],
    ignored_types: tuple[type[Any], ...],
    base_class_vars: set[str],
    base_class_fields: set[str],
) -> dict[str, ModelPrivateAttr]:
    """Iterate over the namespace and:
    * gather private attributes
    * check for items which look like fields but are not (e.g. have no annotation) and warn.

    Args:
        namespace: The attribute dictionary of the class to be created.
        raw_annotations: The (non-evaluated) annotations of the model.
        ignored_types: A tuple of ignore types.
        base_class_vars: A set of base class variables.
        base_class_fields: A set of base class fields.

    Returns:
        A dict containing private attributes info.

    Raises:
        TypeError: If there is a `__root__` field in model.
        NameError: If private attribute name is invalid.
        PydanticUserError:
            - If a field does not have a type annotation.
            - If a field on base class was overridden by a non-annotated attribute.
    """
    ModelPrivateAttr, PrivateAttr = _import_private_attr()

    FieldInfo = import_cached_field_info()
    private_attr_or_field_info_types = (ModelPrivateAttr, FieldInfo)

    # (the concatenation is only skipped for the default -- or an equal -- value: anything else behaves as before)
    all_ignored_types = default_ignored_types() if ignored_types == () else ignored_types + default_ignored_types()

    private_attributes: dict[str, ModelPrivateAttr] = {}

    if '__root__' in raw_annotations or '__root__' in namespace:
        raise TypeError("To define root models, use `pydantic.RootModel` rather than a field called '__root__'")

    ignored_names: set[str] = set()
    for var_name, value in list(namespace.items()):
        # Note: `value.__class__ in _PLAIN_VALUE_TYPES or not isinstance(value, ...)` is a cheaper equivalent of the
        # `isinstance()` check alone (which is relatively expensive when negative), see `_PLAIN_VALUE_TYPES`.
        if var_name.startswith('__') and (
            value.__class__ in _PLAIN_VALUE_TYPES or not isinstance(value, private_attr_or_field_info_types)
        ):
            # Fast path for dunder names (`__module__`, `__qualname__`, `__annotations__`, etc.), which make up for
            # the majority of the namespace. Unless a private attribute or field is assigned to them (an error, see below),
            # they are irrelevant here (`ignored_names` is only used for valid private attribute names, i.e. not dunders).
            continue
        if var_name == 'model_config' or var_name == '__pydantic_extra__':
            continue
        elif (
            var_name in raw_annotations
            and not var_name.startswith('_')
            and (value.__class__ in _PLAIN_VALUE_TYPES or not isinstance(value, ModelPrivateAttr))
        ):
            # Fast path for the assignment of an annotated, valid field name (i.e. a field with a default
            # value), which make up for most of the remaining namespace items: none of the branches below
            # has any effect for these (`ignored_names` is only relevant for private attribute names).
            continue
        elif (
            isinstance(value, type)
            and value.__module__ == namespace['__module__']
            and '__qualname__' in namespace
            and value.__qualname__.startswith(f'{namespace["__qualname__"]}.')
        ):
            # `value` is a nested type defined in this namespace; don't error
            continue
        elif isinstance(value, all_ignored_types) or value.__class__.__module__ == 'functools':
            ignored_names.add(var_name)
            continue
        elif isinstance(value, ModelPrivateAttr):
            if var_name.startswith('__'):
                raise NameError(
                    'Private attributes must not use dunder names;'
                    f' use a single underscore prefix instead of {var_name!r}.'
                )
            elif is_valid_field_name(var_name):
                raise NameError(
                    'Private attributes must not use valid field names;'
                    f' use sunder names, e.g. {"_" + var_name!r} instead of {var_name!r}.'
                )
            private_attributes[var_name] = value
            del namespace[var_name]
        elif isinstance(value, FieldInfo) and not is_valid_field_name(var_name):
            suggested_name = var_name.lstrip('_') or 'my_field'  # don't suggest '' for all-underscore name
            raise NameError(
                f'Fields must not use names with leading underscores;'
                f' e.g., use {suggested_name!r} instead of {var_name!r}.'
            )

        elif var_name.startswith('__'):
            continue
        elif is_valid_privateattr_name(var_name):
            if var_name not in raw_annotations or not is_classvar_annotation(raw_annotations[var_name]):
                private_attributes[var_name] = cast(ModelPrivateAttr, PrivateAttr(default=value))
                del namespace[var_name]
        elif var_name in base_class_vars:
            continue
        elif var_name not in raw_annotations:
            if var_name in base_class_fields:
                raise PydanticUserError(
                    f'Field {var_name!r} defined on a base class was overridden by a non-annotated attribute. '
                    f'All field definitions, including overrides, require a type annotation.',
                    code='model-field-overridden',
                )
            elif isinstance(value, FieldInfo):
                raise PydanticUserError(
                    f'Field {var_name!r} requires a type annotation', code='model-field-missing-annotation'
                )
            else:
                raise PydanticUserError(
                    f'A non-annotated attribute was detected: `{var_name} = {value!r}`. All model fields require a '
                    f'type annotation; if `{var_name}` is not meant to be a field, you may be able to resolve this '
                    f"error by annotating it as a `ClassVar` or updating `model_config['ignored_types']`.",
                    code='model-field-missing-annotation',
                )

    for ann_name, ann_type in raw_annotations.items():
        if (
            # Inlined version of `is_valid_privateattr_name()`:
            (ann_name.startswith('_') and not ann_name.startswith('__'))
            and ann_name not in private_attributes
            and ann_name not in ignored_names
            # This condition can be a false negative when `ann_type` is stringified,
            # but it is handled in most cases in `set_model_fields`:
            and not is_classvar_annotation(ann_type)
            and ann_type not in all_ignored_types
            and getattr(ann_type, '__module__', None) != 'functools'
        ):
            if isinstance(ann_type, str):
                # Walking up the frames to get the module namespace where the model is defined
                # (as the model class wasn't created yet, we unfortunately can't use `cls.__module__`):
                frame = sys._getframe(2)
                if frame is not None:
                    try:
                        ann_type = eval_type(
                            ForwardRef(ann_type, is_argument=False, is_class=True),
                            globalns=frame.f_globals,
                            localns=frame.f_locals,
                        )
                    except (NameError, TypeError):
                        pass

            if typing_objects.is_annotated(get_origin(ann_type)):
                _, *metadata = get_args(ann_type)
                # A plain loop rather than `next()` over a generator expression, which would make
                # `ModelPrivateAttr` a cell variable allocated on every call of this function:
                private_attr = None
                for v in metadata:
                    if isinstance(v, ModelPrivateAttr):
                        private_attr = v
                        break
                if private_attr is not None:
                    private_attributes[ann_name] = private_attr
                    continue
            private_attributes[ann_name] = PrivateAttr()

    return private_attributes


def set_default_hash_func(cls: type[BaseModel], bases: tuple[type[Any], ...]) -> None:
    base_hash_func = get_attribute_from_bases(bases, '__hash__')
    new_hash_func = make_hash_func(cls)
    if base_hash_func in {None, object.__hash__} or getattr(base_hash_func, '__code__', None) == new_hash_func.__code__:
        # If `__hash__` is some default, we generate a hash function.
        # It will be `None` if not overridden from BaseModel.
        # It may be `object.__hash__` if there is another
        # parent class earlier in the bases which doesn't override `__hash__` (e.g. `typing.Generic`).
        # It may be a value set by `set_default_hash_func` if `cls` is a subclass of another frozen model.
        # In the last case we still need a new hash function to account for new `model_fields`.
        cls.__hash__ = new_hash_func


def make_hash_func(cls: type[BaseModel]) -> Any:
    getter = operator.itemgetter(*cls.__pydantic_fields__.keys()) if cls.__pydantic_fields__ else lambda _: 0

    def hash_func(self: Any) -> int:
        try:
            return hash(getter(self.__dict__))
        except KeyError:
            # In rare cases (such as when using the deprecated copy method), the __dict__ may not contain
            # all model fields, which is how we can get here.
            # getter(self.__dict__) is much faster than any 'safe' method that accounts for missing keys,
            # and wrapping it in a `try` doesn't slow things down much in the common case.
            return hash(getter(SafeGetItemProxy(self.__dict__)))

    return hash_func


def set_model_fields(
    cls: type[BaseModel],
    config_wrapper: ConfigWrapper,
    ns_resolver: NsResolver,
    typevars_map: Mapping[TypeVar, Any],
) -> bool:
    """Collect and set `cls.__pydantic_fields__` and `cls.__class_vars__`.

    Args:
        cls: BaseModel or dataclass.
        config_wrapper: The config wrapper instance.
        ns_resolver: Namespace resolver to use when getting model annotations.
        typevars_map: A dictionary mapping type variables to their concrete types.

    Returns:
        Whether the fields are complete, i.e. what the `cls.__pydantic_fields_complete__` property would compute.
    """
    fields, pydantic_extra_info, class_vars = collect_model_fields(
        cls, config_wrapper, ns_resolver, typevars_map=typevars_map
    )

    cls.__pydantic_fields__ = fields
    cls.__pydantic_extra_info__ = pydantic_extra_info
    cls.__class_vars__.update(class_vars)

    fields_complete = pydantic_extra_info is None or pydantic_extra_info.complete
    if fields_complete:
        for field_info in fields.values():
            if not field_info._complete:
                fields_complete = False
                break

    for k in class_vars:
        # Class vars should not be private attributes
        #     We remove them _here_ and not earlier because we rely on inspecting the class to determine its classvars,
        #     but private attributes are determined by inspecting the namespace _prior_ to class creation.
        #     In the case that a classvar with a leading-'_' is defined via a ForwardRef (e.g., when using
        #     `__future__.annotations`), we want to remove the private attribute which was detected _before_ we knew it
        #     evaluated to a classvar

        value = cls.__private_attributes__.pop(k, None)
        if value is not None and value.default is not PydanticUndefined:
            setattr(cls, k, value.default)

    return fields_complete


class _LazyClassValSer:
    """Base class of `_LazyClassSerializer`: the `__pydantic_serializer__` class attribute of a complete model class
    until it is first accessed: a non-data descriptor building the actual `SchemaSerializer` -- from the very same
    core schema, core config and options -- on that first access (through the class or an instance), and replacing
    itself by it in the class namespace.

    Most model classes of a large hierarchy of models are never serialized *directly* in a given process (only
    through the models referencing them, whose serializers embed theirs), if at all, so this saves building (and
    finalizing) these structures at import for nothing.

    pydantic-core looks the attribute up in the class namespace when building the serializer of another model
    referencing this one (to reuse "prebuilt" structures), and knows how to get the actual object from such a
    placeholder through the `__pydantic_schema_serializer__` property (which builds it just the same).
    """

    __slots__ = ('_cls', '_spec', '_building_thread')
    _name: typing.ClassVar[str]

    def __init__(self, cls: type[BaseModel], spec: tuple[CoreSchema, Any, bool], /) -> None:
        self._cls = cls
        # (schema, core config, use prebuilt structures):
        self._spec = spec
        self._building_thread: int | None = None

    def _build(self, schema: CoreSchema, core_config: Any, use_prebuilt: bool, /) -> Any:
        raise NotImplementedError

    def _force(self) -> Any:
        """Build the object and set it on the class (unless the attribute was replaced in the meantime), or return
        `None` if this is a re-entrant call (the object is being built higher in the stack of this thread: the
        class references itself, in a way its own structure isn't reused anyway).
        """
        thread = threading.get_ident()
        if self._building_thread == thread:
            return None
        self._building_thread = thread
        try:
            value = self._build(*self._spec)
        finally:
            self._building_thread = None
        cls = self._cls
        current = type_own_dict_get(cls, self._name, None)
        if current is self:
            setattr(cls, self._name, value)
        elif current is not None:
            # Replaced in the meantime (e.g. built by another thread): use what the class now provides.
            return getattr(cls, self._name)
        return value

    def __get__(self, instance: Any, owner: type[Any] | None = None, /) -> Any:
        value = self._force()
        if value is None:
            raise AttributeError(self._name)
        return value

    def __repr__(self) -> str:
        return f'<{self._name} of {self._cls.__qualname__} (built on first access)>'


class _LazyClassSerializer(_LazyClassValSer):
    __slots__ = ()
    _name = '__pydantic_serializer__'

    def _build(self, schema: CoreSchema, core_config: Any, use_prebuilt: bool, /) -> Any:
        return SchemaSerializer(schema, core_config, use_prebuilt)

    @property
    def __pydantic_schema_serializer__(self) -> SchemaSerializer:
        """For pydantic-core, reusing prebuilt serializers of referenced models (see `PrebuiltSerializer`)."""
        value = self._force()
        if value is None:
            raise AttributeError('__pydantic_schema_serializer__')
        return value


def complete_model_class(
    cls: type[BaseModel],
    config_wrapper: ConfigWrapper,
    ns_resolver: NsResolver,
    *,
    raise_errors: bool = True,
    call_on_complete_hook: bool = True,
    create_model_module: str | None = None,
    is_force_rebuild: bool = False,
    typevars_map: Mapping[TypeVar, Any] | None = None,
    fields_complete: bool | None = None,
) -> bool:
    """Finish building a model class.

    This logic must be called after class has been created since validation functions must be bound
    and `get_type_hints` requires a class object.

    Args:
        cls: BaseModel or dataclass.
        config_wrapper: The config wrapper instance.
        ns_resolver: The namespace resolver instance to use during schema building.
        raise_errors: Whether to raise errors.
        call_on_complete_hook: Whether to call the `__pydantic_on_complete__` hook.
        create_model_module: The module of the class to be created, if created by `create_model`.
        is_force_rebuild: Whether the model is being force-rebuilt (if True, pre-built serializers and
            validators are not used, to avoid stale references).
        typevars_map: The model typevars map, if already computed by the caller.
        fields_complete: What `cls.__pydantic_fields_complete__` is, if already known by the caller.

    Returns:
        `True` if the model is successfully completed, else `False`.

    Raises:
        PydanticUndefinedAnnotation: If `PydanticUndefinedAnnotation` occurs during core schema generation
            and `raise_errors` is True.
    """
    if typevars_map is None:
        typevars_map = get_model_typevars_map(cls)

    if fields_complete is None:
        fields_complete = cls.__pydantic_fields_complete__
    if not fields_complete:
        # Note: when coming from `ModelMetaclass.__new__()`, this results in fields being built twice.
        # We do so a second time here so that we can get the ``NameError`` for the specific undefined annotation.
        # Alternatively, we could let `GenerateSchema()` raise the error, but there are cases where incomplete
        # fields are inherited in `collect_model_fields()` and can actually have their annotation resolved in the
        # generate schema process. As we want to avoid having `__pydantic_fields_complete__` set to `False`
        # when `__pydantic_complete__` is `True`, we rebuild here:
        try:
            cls.__pydantic_fields__, cls.__pydantic_extra_info__ = rebuild_model_fields(
                cls,
                config_wrapper=config_wrapper,
                ns_resolver=ns_resolver,
                typevars_map=typevars_map,
            )
        except NameError as e:
            exc = PydanticUndefinedAnnotation.from_name_error(e)
            set_model_mocks(cls, f'`{exc.name}`' if exc.name is not None else None)
            if raise_errors:
                raise exc from e

        if not raise_errors and not cls.__pydantic_fields_complete__:
            # No need to continue with schema gen, it is guaranteed to fail
            return False

        assert cls.__pydantic_fields_complete__

    gen_schema = GenerateSchema(
        config_wrapper,
        ns_resolver,
        typevars_map,
        # The fields are now known to be complete:
        _model_being_completed=cls,
    )

    try:
        schema = gen_schema.generate_schema(cls)
    except PydanticUndefinedAnnotation as e:
        if raise_errors:
            raise
        set_model_mocks(cls, f'`{e.name}`' if e.name is not None else None)
        return False

    known_core_config = gen_schema._model_being_completed_core_config
    if known_core_config is not None and known_core_config[0] is config_wrapper.config_dict:
        # The core config was already computed from this exact config (and title) during schema
        # generation, and snapshotted before anything else could touch it. Only the (idempotent)
        # computation is skipped: a distinct object is still used, and the deprecation warning it
        # may emit is still emitted from here as well.
        core_config = known_core_config[1]
        if config_wrapper.config_dict.get('schema_generator') is not None:
            warnings.warn(
                'The `schema_generator` setting has been deprecated since v2.10. This setting no longer has any effect.',
                PydanticDeprecatedSince210,
                stacklevel=1,
            )
    else:
        core_config = config_wrapper.core_config(title=cls.__name__)

    try:
        schema = gen_schema.clean_schema(schema)
    except InvalidSchemaError:
        set_model_mocks(cls)
        return False

    # This needs to happen *after* model schema generation, as the return types
    # of the properties are evaluated and the `ComputedFieldInfo` are recreated:
    # (the private `DecoratorInfos` slots are `None` for empty categories, see `_lazy_dict_slot()`)
    cls.__pydantic_computed_fields__ = (
        {k: v.info for k, v in computed_fields.items()}
        if (computed_fields := cls.__pydantic_decorators__._computed_fields)
        else {}
    )

    set_deprecated_descriptors(cls)

    cls.__pydantic_core_schema__ = schema

    if get_plugins():
        cls.__pydantic_validator__ = create_schema_validator(
            schema,
            cls,
            create_model_module or cls.__module__,
            cls.__qualname__,
            'create_model' if create_model_module else 'BaseModel',
            core_config,
            config_wrapper.plugin_settings,
            _use_prebuilt=not is_force_rebuild,
        )
    else:
        # What `create_schema_validator()` comes down to without plugins, minus the cost of the call and of
        # computing its arguments (`_use_prebuilt` passed positionally: no kwargs dict):
        cls.__pydantic_validator__ = SchemaValidator(schema, core_config, not is_force_rebuild)
    # The `SchemaSerializer` instance is only built when first accessed (see `_LazyClassSerializer`):
    cls.__pydantic_serializer__ = _LazyClassSerializer(cls, (schema, core_config, not is_force_rebuild))  # pyright: ignore[reportAttributeAccessIssue]

    # set __signature__ attr only for model class, but not for its instances
    # (because instances can define `__call__`, and `inspect.signature` shouldn't
    # use the `__signature__` attribute and instead generate from `__call__`).
    validate_by_name, extra = config_wrapper._settings('validate_by_name', 'extra')
    cls.__signature__ = LazySignature(cls.__init__, cls.__pydantic_fields__, validate_by_name, extra)

    cls.__pydantic_complete__ = True

    if call_on_complete_hook:
        cls.__pydantic_on_complete__()

    return True


def defer_model_class_completion(
    cls: type[BaseModel], config_wrapper: ConfigWrapper, create_model_module: str | None = None
) -> None:
    """Defer the completion of a (parametrized generic) model class being created.

    Mock core schema, validator and serializer are set on the class; the actual completion (which is
    performed by `complete_model_class()` for other classes during class creation) happens on the first
    call to `complete_deferred_model()` with this class (which `model_rebuild()` -- and as such any access
    to the mocks' attributes -- does first), with the same arguments as if it was done during class creation.

    Args:
        cls: The parametrized generic model class (its generic origin holds the relevant parent namespace).
        config_wrapper: The config wrapper instance of the class.
        create_model_module: The module of the class to be created, if created by `create_model`.
    """

    def complete() -> None:
        with _rebuild_lock:
            schema = cls.__dict__.get('__pydantic_core_schema__')
            if type(schema) is not MockCoreSchema or schema._deferred_completion is None:
                # Already done (or being done higher in the stack, in which case this class is being referenced
                # while generating its own core schema; proceeding matches what happens for other classes).
                return
            schema._deferred_completion = None

            # What follows matches was is done in `ModelMetaclass.__new__()` for classes created
            # by `create_generic_submodel()` (i.e. with `__pydantic_reset_parent_namespace__=False`):
            parent_namespace: dict[str, Any] | None = getattr(cls, '__pydantic_parent_namespace__', None)
            if isinstance(parent_namespace, dict):
                parent_namespace = unpack_lenient_weakvaluedict(parent_namespace)

            complete_model_class(
                cls,
                config_wrapper,
                NsResolver(None, parent_namespace),
                raise_errors=False,
                create_model_module=create_model_module,
            )

    set_model_mocks(cls, deferred_completion=complete)

    # As in `complete_model_class()` (this only requires the model fields, and e.g. `inspect.signature()`
    # shouldn't require the class to be completed):
    validate_by_name, extra = config_wrapper._settings('validate_by_name', 'extra')
    cls.__signature__ = LazySignature(cls.__init__, cls.__pydantic_fields__, validate_by_name, extra)  # pyright: ignore[reportAttributeAccessIssue]


def set_deprecated_descriptors(cls: type[BaseModel]) -> None:
    """Set data descriptors on the class for deprecated fields."""
    FieldInfo = import_cached_field_info()
    for field, field_info in cls.__pydantic_fields__.items():
        # (for the exact class, `deprecated=None` is known to mean no message without calling the property;
        # a subclass may override `deprecation_message`)
        if (field_info.deprecated is not None or field_info.__class__ is not FieldInfo) and (
            msg := field_info.deprecation_message
        ) is not None:
            desc = _DeprecatedFieldDescriptor(msg)
            desc.__set_name__(cls, field)
            setattr(cls, field, desc)

    for field, computed_field_info in cls.__pydantic_computed_fields__.items():
        if (
            (msg := computed_field_info.deprecation_message) is not None
            # If the property was already decorated with `@deprecated`, we avoid emitting the warning message
            # from `@computed_field` and give priority to the other. Ideally, the deprecation message from
            # `@computed_field` should take priority, but we can't safely unwrap (using `inspect.unwrap()`)
            # to get the inner property decorated by `@deprecated`, as we might skip other user-defined decorators
            # while doing so:
            and not hasattr(unwrap_wrapped_function(computed_field_info.wrapped_property), '__deprecated__')
        ):
            desc = _DeprecatedFieldDescriptor(msg, computed_field_info.wrapped_property)
            desc.__set_name__(cls, field)
            setattr(cls, field, desc)


class _DeprecatedFieldDescriptor:
    """Read-only data descriptor used to emit a runtime deprecation warning before accessing a deprecated field.

    Attributes:
        msg: The deprecation message to be emitted.
        wrapped_property: The property instance if the deprecated field is a computed field, or `None`.
        field_name: The name of the field being deprecated.
    """

    field_name: str

    def __init__(self, msg: str, wrapped_property: property | None = None) -> None:
        self.msg = msg
        self.wrapped_property = wrapped_property

    def __set_name__(self, cls: type[BaseModel], name: str) -> None:
        self.field_name = name

    def __get__(self, obj: BaseModel | None, obj_type: type[BaseModel] | None = None) -> Any:
        if obj is None:
            if self.wrapped_property is not None:
                return self.wrapped_property.__get__(None, obj_type)
            raise AttributeError(self.field_name)

        warnings.warn(self.msg, DeprecationWarning, stacklevel=2)

        if self.wrapped_property is not None:
            return self.wrapped_property.__get__(obj, obj_type)
        return obj.__dict__[self.field_name]

    # Defined to make it a data descriptor and take precedence over the instance's dictionary.
    # Note that it will not be called when setting a value on a model instance
    # as `BaseModel.__setattr__` is defined and takes priority.
    def __set__(self, obj: Any, value: Any) -> NoReturn:
        raise AttributeError(self.field_name)


class _PydanticWeakRef:
    """Wrapper for `weakref.ref` that enables `pickle` serialization.

    Cloudpickle fails to serialize weakref.ref objects due to an arcane error related to
    to abstract base classes (`abc.ABC`). This class works around the issue by wrapping
    `weakref.ref` instead of subclassing it.

    See https://github.com/pydantic/pydantic/issues/6763 for context.

    Semantics:
        - If not pickled, behaves the same as a `weakref.ref`.
        - If pickled along with the referenced object, the same `weakref.ref` behavior
          will be maintained between them after unpickling.
        - If pickled without the referenced object, after unpickling the underlying
          reference will be cleared (`__call__` will always return `None`).
    """

    def __init__(self, obj: Any):
        if obj is None:
            # The object will be `None` upon deserialization if the serialized weakref
            # had lost its underlying object.
            self._wr = None
        else:
            self._wr = weakref.ref(obj)

    def __call__(self) -> Any:
        if self._wr is None:
            return None
        else:
            return self._wr()

    def __reduce__(self) -> tuple[Callable, tuple[weakref.ReferenceType | None]]:
        return _PydanticWeakRef, (self(),)


def build_lenient_weakvaluedict(d: dict[str, Any] | None) -> dict[str, Any] | None:
    """Takes an input dictionary, and produces a new value that (invertibly) replaces the values with weakrefs.

    We can't just use a WeakValueDictionary because many types (including int, str, etc.) can't be stored as values
    in a WeakValueDictionary.

    The `unpack_lenient_weakvaluedict` function can be used to reverse this operation.
    """
    if d is None:
        return None
    result = {}
    for k, v in d.items():
        try:
            proxy = _PydanticWeakRef(v)
        except TypeError:
            proxy = v
        result[k] = proxy
    return result


def unpack_lenient_weakvaluedict(d: dict[str, Any] | None) -> dict[str, Any] | None:
    """Inverts the transform performed by `build_lenient_weakvaluedict`."""
    if d is None:
        return None

    result = {}
    for k, v in d.items():
        if isinstance(v, _PydanticWeakRef):
            v = v()
            if v is not None:
                result[k] = v
        else:
            result[k] = v
    return result


_PLAIN_VALUE_TYPES: set[type[Any]] = {
    str,
    int,
    float,
    bool,
    bytes,
    tuple,
    list,
    dict,
    set,
    frozenset,
    type(None),
    FunctionType,
}
"""Builtin types commonly found (as exact types) amongst the values of a class namespace (module and qualified names,
docstring, annotations, field default values, methods, etc.).

An object whose class is *exactly* one of these can't be an instance (in the `isinstance()` sense, including through
`__class__`) of the classes Pydantic looks for in namespaces (`FieldInfo`, `ModelPrivateAttr`, `PydanticDescriptorProxy`),
which is used to skip such (relatively expensive when negative) `isinstance()` checks.
"""


@cache
def _import_private_attr() -> tuple[type[ModelPrivateAttr], Callable[..., Any]]:
    """Return the `ModelPrivateAttr` class and `PrivateAttr` function (avoids paying for a local import on every call)."""
    from ..fields import ModelPrivateAttr, PrivateAttr

    return ModelPrivateAttr, PrivateAttr


@cache
def default_ignored_types() -> tuple[type[Any], ...]:
    from ..fields import ComputedFieldInfo

    ignored_types = [
        FunctionType,
        property,
        classmethod,
        staticmethod,
        PydanticDescriptorProxy,
        ComputedFieldInfo,
        TypeAliasType,  # from `typing_extensions`
    ]

    if sys.version_info >= (3, 12):
        ignored_types.append(typing.TypeAliasType)

    return tuple(ignored_types)


_RELEASED_AT_SHUTDOWN = (
    '__pydantic_validator__',
    '__pydantic_serializer__',
    '__pydantic_core_schema__',
    '__pydantic_fields__',
    '__signature__',
)


class _ShutdownRelease:
    """Release the per-class validation structures of all models when the interpreter shuts down.

    Class objects are self-referential (through their MRO and descriptors), so they -- and everything stored
    in their `__dict__`: core schema, `SchemaValidator`, `SchemaSerializer`, field infos -- can only be reclaimed
    by the cyclic garbage collector. At interpreter shutdown this means these (numerous) objects are traversed
    by the full collections run by `Py_Finalize()` and finally disposed of through the comparatively slow
    unreachable-objects machinery of the very last one.

    A single instance of this class is stored as a global of this module. The interpreter clears module
    globals during finalization *after* `atexit` callbacks ran, `sys.modules` was emptied and unreferenced
    modules were collected, but *before* that last collection. When the instance is finalized at that point
    (and only if the interpreter is actually shutting down), the attributes above are removed from every
    `BaseModel` subclass so that the structures are freed right away by reference counting.
    """

    __slots__ = ('_root',)

    def __init__(self, root: type[Any]) -> None:
        self._root = root

    def __del__(
        self,
        _is_finalizing: Callable[[], bool] = sys.is_finalizing,
        _subclasses: Callable[[type[Any]], list[type[Any]]] = type.__subclasses__,
        _type_dict: Callable[[type[Any]], Any] = type.__dict__['__dict__'].__get__,  # pyright: ignore[reportIndexIssue]
        _type_delattr: Callable[[type[Any], str], None] = type.__delattr__,
        _names: tuple[str, ...] = _RELEASED_AT_SHUTDOWN,
        # Builtins are captured too, so that this doesn't depend on the state of the `builtins` module:
        _set: type[set[Any]] = set,
        _Exception: type[Exception] = Exception,
    ) -> None:
        if not _is_finalizing():
            return
        stack = [self._root]
        seen = _set()
        while stack:
            try:
                subclasses = _subclasses(stack.pop())
            except _Exception:  # pragma: no cover
                continue
            for cls in subclasses:
                if cls in seen:
                    continue
                seen.add(cls)
                stack.append(cls)
                try:
                    cls_dict = _type_dict(cls)
                    for name in _names:
                        if name in cls_dict:
                            _type_delattr(cls, name)
                except _Exception:  # pragma: no cover
                    pass


def install_shutdown_release(root: type[BaseModel]) -> None:
    """Register `root` (the `BaseModel` class) for `_ShutdownRelease`. No-op where `sys.is_finalizing()` is missing."""
    global _shutdown_release
    if hasattr(sys, 'is_finalizing'):
        _shutdown_release = _ShutdownRelease(root)


_shutdown_release: _ShutdownRelease | None = None
