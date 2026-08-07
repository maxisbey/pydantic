"""The empty `__abstractmethods__` frozenset is shared between model classes (one less GC-tracked object per class);
abstract models keep their own set and stay abstract."""

import abc
import inspect

import pytest

from pydantic import BaseModel


def test_non_abstract_models_share_the_empty_frozenset():
    class A(BaseModel):
        x: int

    class B(BaseModel):
        y: str

    assert A.__abstractmethods__ == frozenset()
    assert type(A.__abstractmethods__) is frozenset
    assert A.__abstractmethods__ is B.__abstractmethods__
    assert '__abstractmethods__' in A.__dict__
    assert not inspect.isabstract(A)
    A(x=1)


def test_abstract_models_unchanged():
    class Base(BaseModel, abc.ABC):
        @abc.abstractmethod
        def f(self) -> int: ...

    class Impl(Base):
        def f(self) -> int:
            return 1

    class StillAbstract(Base):
        pass

    assert Base.__abstractmethods__ == frozenset({'f'})
    assert StillAbstract.__abstractmethods__ == frozenset({'f'})
    assert Impl.__abstractmethods__ == frozenset()
    assert inspect.isabstract(Base) and inspect.isabstract(StillAbstract) and not inspect.isabstract(Impl)
    with pytest.raises(TypeError, match="Can't instantiate abstract class Base"):
        Base()
    with pytest.raises(TypeError, match="Can't instantiate abstract class StillAbstract"):
        StillAbstract()
    assert Impl().f() == 1


def test_abstractmethods_can_still_be_reassigned_per_class():
    class A(BaseModel):
        x: int = 1

    class B(BaseModel):
        pass

    A.__abstractmethods__ = frozenset({'g'})
    assert inspect.isabstract(A)
    assert B.__abstractmethods__ == frozenset()
    with pytest.raises(TypeError):
        A()
    B()
