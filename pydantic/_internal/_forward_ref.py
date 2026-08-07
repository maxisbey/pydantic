from __future__ import annotations as _annotations

from typing import Union

from ._repr import dataclass_style_eq


class PydanticRecursiveRef:
    type_ref: str

    __name__ = 'PydanticRecursiveRef'

    def __init__(self, type_ref: str) -> None:
        self.type_ref = type_ref

    def __repr__(self) -> str:
        return f'{self.__class__.__qualname__}(type_ref={self.type_ref!r})'

    def __eq__(self, other: object) -> bool:
        if other is self:
            return True
        if not isinstance(other, PydanticRecursiveRef) or other.__class__ is not self.__class__:
            return NotImplemented
        return dataclass_style_eq([(self.type_ref, other.type_ref)])

    __hash__ = object.__hash__

    def __call__(self) -> None:
        """Defining __call__ is necessary for the `typing` module to let you use an instance of
        this class as the result of resolving a standard ForwardRef.
        """

    def __or__(self, other):
        return Union[self, other]  # type: ignore  # noqa: UP007

    def __ror__(self, other):
        return Union[other, self]  # type: ignore  # noqa: UP007
