"""The exact-type shortcut in `expand_grouped_metadata()` must only contain non-`GroupedMetadata` types."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

import annotated_types as at

from pydantic import BaseModel, Field, StringConstraints, TypeAdapter
from pydantic._internal._known_annotated_metadata import (
    _get_non_grouped_metadata_types,
    collect_known_metadata,
    expand_grouped_metadata,
)


def test_shortcut_types_are_not_grouped_metadata():
    protocol_members = ('__iter__', '__is_annotated_types_grouped_metadata__')
    for tp in _get_non_grouped_metadata_types():
        # (`issubclass()` isn't supported by protocols with non-method members, so check structurally):
        assert not all(any(member in vars(base) for base in tp.__mro__) for member in protocol_members), tp
    # `StringConstraints` *is* grouped metadata and must not take the shortcut:
    assert StringConstraints not in _get_non_grouped_metadata_types()
    assert isinstance(StringConstraints(), at.GroupedMetadata)


def test_grouped_metadata_still_expanded():
    assert list(expand_grouped_metadata([at.Ge(4), at.Len(5)])) == [at.Ge(4), at.MinLen(5)]
    assert list(expand_grouped_metadata([at.Interval(gt=1, lt=3)])) == [at.Gt(1), at.Lt(3)]
    assert collect_known_metadata([StringConstraints(min_length=2), at.Gt(0)]) == ({'min_length': 2, 'gt': 0}, [])

    @dataclass(frozen=True)
    class MyGe(at.Ge, at.GroupedMetadata):  # a subclass of a shortcut type implementing the protocol
        def __iter__(self) -> Iterator[object]:  # type: ignore[override]
            yield at.Ge(self.ge + 1)

    assert list(expand_grouped_metadata([MyGe(1)])) == [at.Ge(2)]
    assert TypeAdapter(Annotated[int, MyGe(1)]).validate_python(2) == 2

    class UserGrouped(at.GroupedMetadata):
        def __iter__(self) -> Iterator[object]:
            yield at.Predicate(bool)
            yield at.Len(1, 2)

    assert list(expand_grouped_metadata([UserGrouped()])) == [at.Predicate(bool), at.Len(1, 2)]
    assert TypeAdapter(Annotated[list[int], UserGrouped()]).validate_python([1]) == [1]


def test_field_info_metadata_expanded():
    class Model(BaseModel):
        a: Annotated[str, Field(min_length=2), StringConstraints(to_upper=True)] = 'xx'
        b: Annotated[int, at.Interval(ge=0, le=10)] = 0

    assert Model(a='ab', b=10).a == 'AB'
    fi = Model.model_fields['a']
    expanded = list(expand_grouped_metadata([fi]))
    assert expanded[:-1] == fi.metadata
    assert expanded[-1].metadata == [] and expanded[-1] is not fi
