"""Cheap read accesses to the namespace of classes.

Reading an entry of the own namespace of a class (`cls.__dict__.get(name)`, as opposed to an attribute
access which involves the whole MRO and descriptors) happens thousands of times while Pydantic models are
being created (annotations, decorators, fields and core schemas of every base class are looked up this way),
and each such read from Python code first creates a `mappingproxy` object. On CPython, `pydantic-core`
provides equivalents of these reads without this cost; the pure Python versions below are used otherwise.
"""

from __future__ import annotations

from typing import Any


def _type_own_dict_get(cls: type[Any], name: str, default: Any, /) -> Any:
    """Equivalent of `cls.__dict__.get(name, default)`."""
    return cls.__dict__.get(name, default)


def _type_own_namespace_instances(
    cls: type[Any], class_or_tuple: Any, skipped_types: set[type[Any]] | frozenset[type[Any]], /
) -> list[tuple[str, Any]]:
    """Equivalent of `[(k, v) for k, v in vars(cls).items() if type(v) not in skipped_types and isinstance(v, class_or_tuple)]`.

    `skipped_types` is meant as a cheap pre-check: types (matched exactly) whose instances can't be instances of
    `class_or_tuple`.
    """
    return [(k, v) for k, v in vars(cls).items() if v.__class__ not in skipped_types and isinstance(v, class_or_tuple)]


_TYPE_DICT_DESCRIPTOR = type.__dict__['__dict__']
"""The descriptor behind the `__dict__` attribute of classes (used directly to get the genuine namespace of a class,
irrespective of what its metaclass makes of this attribute).
"""


def _type_lookup(cls: type[Any], name: str, default: Any, /) -> Any:
    """Return the object `name` is bound to in the namespace of the first class of the MRO of `cls` having it
    (i.e. what the interpreter looks up before invoking any descriptor), or `default`.
    """
    for base in cls.__mro__:
        if name in (namespace := _TYPE_DICT_DESCRIPTOR.__get__(base, type(base))):
            return namespace[name]
    return default


try:
    from pydantic_core._pydantic_core import _type_lookup as type_lookup
    from pydantic_core._pydantic_core import _type_own_dict_get as type_own_dict_get
    from pydantic_core._pydantic_core import _type_own_namespace_instances as type_own_namespace_instances
except ImportError:  # pragma: no cover
    type_own_dict_get = _type_own_dict_get
    type_own_namespace_instances = _type_own_namespace_instances
    type_lookup = _type_lookup

__all__ = ('type_lookup', 'type_own_dict_get', 'type_own_namespace_instances')
