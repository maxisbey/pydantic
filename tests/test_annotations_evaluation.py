"""Tests for the string annotations (forward references) evaluation logic of the `_typing_extra` module.

The `try_eval_type()`/`eval_type()` functions avoid the (costly) `typing` module forward references
evaluation logic in most cases; results (or exceptions) must be strictly equivalent to it.
"""

# Quoted annotations and `typing` constructs are used on purpose in this file:
# ruff: noqa: UP006, UP007, UP035, UP037, UP045

from __future__ import annotations as _annotations

import collections.abc
import functools
import platform
import sys
import traceback
import typing
from typing import (
    Any,
    ClassVar,
    ForwardRef,
    Generic,
    List,
    Literal,
    Optional,
    TypeVar,
    Union,
    get_origin,
)

import pytest
import typing_extensions
from typing_extensions import ParamSpec, TypeAliasType, TypeVarTuple, Unpack

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic._internal import _typing_extra
from pydantic._internal._namespace_utils import LazyLocalNamespace
from pydantic._internal._typing_extra import NoneType, eval_type, get_function_type_hints, try_eval_type

T = TypeVar('T')
P = ParamSpec('P')
Ts = TypeVarTuple('Ts')


class Plain:
    pass


class GenericClass(Generic[T]):
    pass


class Sub(BaseModel):
    x: int = 0


class Model(BaseModel, Generic[T]):
    x: T


class_getitem_calls: list[Any] = []


class CountingGetitem:
    def __class_getitem__(cls, item):
        class_getitem_calls.append(item)
        return list[item]


IntOrStr = int | str
UserRole = Literal['user', 'assistant']
MaybePlain = Optional['Plain']
NewInt = typing.NewType('NewInt', int)
IntAlias = TypeAliasType('IntAlias', int)
RecursiveList = List['RecursiveList']

NAMESPACE: dict[str, Any] = {
    **{name: getattr(typing, name) for name in typing.__all__},
    'collections': collections,
    'typing_extensions': typing_extensions,
    'Unpack': Unpack,
    'Field': Field,
    'T': T,
    'P': P,
    'Ts': Ts,
    'Plain': Plain,
    'GenericClass': GenericClass,
    'Model': Model,
    'Sub': Sub,
    'CountingGetitem': CountingGetitem,
    'IntOrStr': IntOrStr,
    'UserRole': UserRole,
    'MaybePlain': MaybePlain,
    'NewInt': NewInt,
    'IntAlias': IntAlias,
    'RecursiveList': RecursiveList,
    # A name bound to a string referencing itself:
    'SelfRef': 'SelfRef',
    '__builtins__': __builtins__,
}


def reference_eval_type(value: Any, globalns: Any, localns: Any, type_params: Any = None) -> Any:
    """The reference implementation: the `typing` module forward references evaluation logic (the private
    `typing._eval_type()` function, backing `typing.get_type_hints()`), called -- for the running Python
    version -- exactly like Pydantic always used to (and still does whenever this logic can't be avoided).

    `value` is a `ForwardRef` instance (see `reference_eval()` for string annotations) or an already evaluated
    annotation, possibly containing forward references.
    """
    if type(localns) is LazyLocalNamespace:
        localns = dict(localns)
    if sys.version_info >= (3, 14):
        result = typing._eval_type(value, globalns, localns, type_params=type_params, prefer_fwd_module=True)
        # On Python 3.14+, `None` isn't converted to `NoneType` by the `typing` module anymore. Pydantic still does so:
        return NoneType if result is None else result
    elif sys.version_info >= (3, 13):
        return typing._eval_type(value, globalns, localns, type_params=type_params)
    else:
        return typing._eval_type(value, globalns, localns)


def reference_eval(annotation: str, globalns: Any, localns: Any, type_params: Any = None) -> Any:
    """The reference implementation for string annotations: what the `typing` module does (converted to forward
    references usable in any context, as `typing.get_type_hints()` does for classes).
    """
    fwd_ref = ForwardRef(annotation, is_argument=False, is_class=True)
    return reference_eval_type(fwd_ref, globalns, localns, type_params)


def check_raises_like_reference(expected_exc: Exception, annotation: Any, func: Any, *args: Any) -> None:
    """Check that `func(annotation, *args)` (a Pydantic evaluation function) raises the same exception as the
    reference implementation did (`expected_exc`).

    For type and recursion errors, Pydantic adds a note to (or on Python 3.10, wraps) the exception.
    """
    with pytest.raises(type(expected_exc)) as exc_info:
        func(annotation, *args)
    exc = exc_info.value
    if isinstance(expected_exc, (TypeError, RecursionError)):
        shown = annotation.__forward_arg__ if isinstance(annotation, ForwardRef) else annotation
        message = f'Unable to evaluate type annotation {shown!r}.'
        if sys.version_info >= (3, 11):
            assert str(exc) == str(expected_exc)
            if isinstance(annotation, (str, ForwardRef)):
                assert message in exc.__notes__
        elif isinstance(expected_exc, TypeError):
            assert str(exc.__cause__) == str(expected_exc)
            if isinstance(annotation, (str, ForwardRef)):
                assert str(exc) == message
        else:
            assert str(exc).startswith(str(expected_exc))
    else:
        assert str(exc) == str(expected_exc)
    if isinstance(expected_exc, NameError):
        assert exc.name == expected_exc.name
    if isinstance(expected_exc, SyntaxError):
        assert exc.msg == expected_exc.msg


def structure(tp: Any) -> Any:
    """A nested structure describing a type hint, to compare evaluated annotations strictly (`==` can't be used:
    `Union[int, str] == Union[str, int]`, forward references may compare equal to their evaluated type, etc).
    """
    if isinstance(tp, ForwardRef):
        return ('ForwardRef', tp.__forward_arg__)
    if isinstance(tp, _typing_extra.WithArgsTypes):
        return (
            type(tp),
            structure(get_origin(tp)),
            tuple(structure(arg) for arg in tp.__args__),
            # `FieldInfo` doesn't implement `__eq__()`:
            tuple(repr(m) for m in getattr(tp, '__metadata__', ())),
            getattr(tp, '__unpacked__', None),
            repr(tp),
        )
    if isinstance(tp, (list, tuple)):
        return (type(tp), tuple(structure(e) for e in tp))
    # Classes by identity, other objects (e.g. literal values) by equality:
    return ('is', id(tp), tp) if isinstance(tp, type) else ('eq', type(tp), tp)


ANNOTATIONS = [
    'int',
    'Plain',
    'None',
    'str | None',
    'None | str',
    'Plain | None',
    'dict[str, Any] | None',
    'dict[str, list[int | None]]',
    'list[str]',
    'tuple[int, ...]',
    'tuple[()]',
    'type[Plain]',
    'IntOrStr',
    'list[IntOrStr]',
    'UserRole',
    'UserRole | None',
    'NewInt',
    'IntAlias',
    'list[IntAlias]',
    "Literal['a', 'b']",
    "Literal['a', 1, None, True, b'c']",
    "Literal['a'] | None",
    "Optional[Literal['a']]",
    "dict[Literal['a', 'b'], int]",
    'Optional[int]',
    'Union[int, str, None]',
    'List[Dict[str, Plain]]',
    'Any',
    'typing_extensions.Any',
    'T',
    'P',
    'list[T]',
    'GenericClass[int]',
    'GenericClass[T]',
    'GenericClass',
    'Model',
    'Model[int]',
    'Model[int] | None',
    'dict[str, Model[Plain]]',
    "Annotated[int, 'metadata']",
    'Annotated[int | None, Field(alias="a", description="d")]',
    "Annotated[dict[str, Any] | None, Field(alias='_meta')]",
    'Annotated[list[int], Field(gt=1), 1]',
    'Callable[[int, str], Plain]',
    'Callable[..., Plain]',
    'Callable[P, T]',
    'collections.abc.Callable[[int, str], Plain]',
    'collections.abc.Callable[..., Plain]',
    'collections.abc.Sequence[Plain]',
    'collections.abc.Mapping[str, list[int] | None]',
    'ClassVar[int]',
    'ClassVar[list[Plain]]',
    "Annotated[ClassVar[int], 'metadata']",
    'Final[int]',
    'Unpack[Ts]',
    'tuple[Unpack[Ts]]',
    'frozenset[UserRole]',
    # Nested forward references, requiring the `typing` module logic:
    "list['Plain']",
    "type['Plain']",
    "Optional['Plain']",
    "Union['Plain', None]",
    "dict[str, 'Plain | None']",
    "List['int']",
    'MaybePlain',
    'list[MaybePlain]',
    "'Plain'",
    "'Plain | None'",
    "Annotated['Plain', Field(gt=1)]",
    "Annotated[list['Plain'], 'metadata']",
    "Callable[['Plain'], int]",
    "collections.abc.Callable[['Plain'], int]",
    "Union[Literal['a'], list['Plain']]",
    "GenericClass['Plain']",
    "Model['Plain']",
    "ClassVar[list['Plain']]",
    "List['ClassVar[int]']",
    "list['ClassVar[int]']",
    "'ClassVar[int]'",
    "'Final'",
    "'None'",
    # Recursive references (`typing` guards against infinite recursion):
    'RecursiveList',
    'List[RecursiveList]',
    'SelfRef',
    "'SelfRef'",
    'List[SelfRef]',
    # Values left as-is by the `typing` module on some Python versions:
    'ClassVar',
    'Final',
    '3',
    "b'Plain'",
    '[int]',
    # Failing to evaluate:
    'Undefined',
    'list[Undefined]',
    'Undefined | None',
    "list['Undefined']",
    "Optional['Undefined']",
    'Generic',
    'Protocol',
    'Generic[T]',
    'Union',
    'Literal',
    '(int, str)',
    'int()',
    "1 + 'a'",
    'list["1 + \'a\'"]',
    'Plain[int]',
    'Plain.undefined',
    'None | None',
    '...',
    '__debug__',
    'int if True else str',
]

if sys.version_info >= (3, 11):
    ANNOTATIONS.extend(
        [
            'tuple[*Ts]',
            'tuple[int, *tuple[str, ...]]',
            '*tuple[str, ...]',
            '*Ts',
            ' *Ts',
        ]
    )


def local_namespaces() -> dict[str, Any]:
    return {
        'empty dict': {},
        # `str` evaluates to a forward reference to `Plain`:
        'shadowing dict': {'Plain': int, 'str': 'Plain', 'Undefined': float},
        'lazy': LazyLocalNamespace({'Plain': int}, {'Plain': Plain, 'T': int}),
        'None': None,
    }


@pytest.mark.parametrize('localns_kind', local_namespaces().keys())
@pytest.mark.parametrize('annotation', ANNOTATIONS)
def test_string_annotation_evaluation_matches_typing(annotation: str, localns_kind: str) -> None:
    localns = local_namespaces()[localns_kind]

    try:
        expected = reference_eval(annotation, NAMESPACE, localns)
    except Exception as e:
        expected_exc = e
    else:
        expected_exc = None

    # `eval_type()`:
    for _ in range(2):
        if expected_exc is not None:
            check_raises_like_reference(expected_exc, annotation, eval_type, NAMESPACE, localns)
        else:
            assert structure(eval_type(annotation, NAMESPACE, localns)) == structure(expected)

    # `try_eval_type()`:
    for _ in range(2):
        if isinstance(expected_exc, NameError):
            result, evaluated = try_eval_type(annotation, NAMESPACE, localns)
            assert not evaluated
            assert isinstance(result, ForwardRef)
            assert result.__forward_arg__ == annotation
            if sys.version_info < (3, 14):
                assert result.__forward_evaluated__ is False
                assert result.__forward_is_class__ is True
                assert result.__forward_is_argument__ is False
        elif expected_exc is not None:
            check_raises_like_reference(expected_exc, annotation, try_eval_type, NAMESPACE, localns)
        else:
            result, evaluated = try_eval_type(annotation, NAMESPACE, localns)
            assert evaluated
            assert structure(result) == structure(expected)


@pytest.mark.parametrize('localns_kind', local_namespaces().keys())
@pytest.mark.parametrize('annotation', ANNOTATIONS)
def test_evaluated_annotation_evaluation_matches_typing(annotation: str, localns_kind: str) -> None:
    """Already evaluated annotations (possibly containing forward references) can also be passed to the
    `eval_type()`/`try_eval_type()` functions.
    """
    localns = local_namespaces()[localns_kind]
    try:
        value = eval(annotation, NAMESPACE, {})
    except Exception:
        pytest.skip('Annotation not evaluable')

    # Pydantic applies these conversions to values (the `typing` module only does so for arguments):
    if value is None:
        converted = NoneType
    elif isinstance(value, str):
        converted = ForwardRef(value, is_argument=False, is_class=True)
    else:
        converted = value

    try:
        expected = structure(reference_eval_type(converted, NAMESPACE, localns))
    except NameError as e:
        result, evaluated = try_eval_type(value, NAMESPACE, localns)
        assert not evaluated
        if isinstance(value, str):
            assert isinstance(result, ForwardRef) and result.__forward_arg__ == value
        else:
            assert result is value
        check_raises_like_reference(e, value, eval_type, NAMESPACE, localns)
    except Exception as e:
        check_raises_like_reference(e, value, try_eval_type, NAMESPACE, localns)
        check_raises_like_reference(e, value, eval_type, NAMESPACE, localns)
    else:
        result, evaluated = try_eval_type(value, NAMESPACE, localns)
        assert evaluated
        assert structure(result) == expected
        assert structure(eval_type(value, NAMESPACE, localns)) == expected


def forward_ref_instance_kinds() -> dict[str, Any]:
    """Factories of `ForwardRef` instances (and the local namespace to use, `None` meaning as parametrized)."""

    def evaluated(annotation: str) -> ForwardRef:
        # On Python < 3.14, instances hold an evaluation state:
        instance = ForwardRef(annotation, is_argument=False, is_class=True)
        try:
            reference_eval_type(instance, NAMESPACE, {'Plain': float, 'Undefined': bytes, 'T': str})
        except Exception:
            pass
        return instance

    return {
        'class': lambda a: ForwardRef(a, is_argument=False, is_class=True),
        'argument': lambda a: ForwardRef(a),
        'module': lambda a: ForwardRef(a, is_argument=False, is_class=True, module=__name__),
        'evaluated': evaluated,
    }


@pytest.mark.parametrize('instance_kind', forward_ref_instance_kinds().keys())
@pytest.mark.parametrize('localns_kind', [*local_namespaces().keys(), 'globals'])
@pytest.mark.parametrize('annotation', ANNOTATIONS)
def test_forward_ref_instance_evaluation_matches_typing(annotation: str, localns_kind: str, instance_kind: str) -> None:
    """`ForwardRef` instances (e.g. as returned by `try_eval_type()` when evaluation failed, or created by other
    means) can also be passed to the `eval_type()`/`try_eval_type()` functions.
    """
    # (The 'globals' kind uses the very same object for both namespaces, which matters on Python < 3.14):
    localns = NAMESPACE if localns_kind == 'globals' else local_namespaces()[localns_kind]
    make_instance = forward_ref_instance_kinds()[instance_kind]

    def state(instance: ForwardRef) -> Any:
        if sys.version_info >= (3, 14):
            return None
        return (instance.__forward_evaluated__, structure(instance.__forward_value__))

    try:
        ref_instance = make_instance(annotation)
    except SyntaxError:
        # (Python < 3.14 eagerly compiles the forward reference code)
        pytest.skip('Forward reference not constructible')
    try:
        expected = structure(reference_eval_type(ref_instance, NAMESPACE, localns))
    except Exception as e:
        expected_exc = e
    else:
        expected_exc = None

    for lenient in (False, True):
        instance = make_instance(annotation)
        assert state(instance) == state(make_instance(annotation))
        for _ in range(2):
            if expected_exc is None:
                if lenient:
                    result, evaluated = try_eval_type(instance, NAMESPACE, localns)
                    assert evaluated
                else:
                    result = eval_type(instance, NAMESPACE, localns)
                assert structure(result) == expected
            elif lenient and isinstance(expected_exc, NameError):
                result, evaluated = try_eval_type(instance, NAMESPACE, localns)
                assert not evaluated
                assert result is instance
            else:
                func = try_eval_type if lenient else eval_type
                check_raises_like_reference(expected_exc, instance, func, NAMESPACE, localns)
            assert state(instance) == state(ref_instance)


TYPE_PARAMS_ANNOTATIONS = [
    'T',
    'K',
    'list[T]',
    'dict[K, T] | None',
    "Optional['K']",
    "List['T']",
    'int',
    'Plain',
    'Undefined',
    'K.undefined',
]


def type_params_kinds() -> dict[str, Any]:
    K = TypeVar('K')
    ShadowingT = TypeVar('T')  # Same name as the `T` type variable available in `NAMESPACE`
    return {'None': None, 'empty': (), 'unbound': (K,), 'shadowing': (ShadowingT, K)}


@pytest.mark.parametrize('type_params_kind', type_params_kinds().keys())
@pytest.mark.parametrize('localns_kind', local_namespaces().keys())
@pytest.mark.parametrize('annotation', TYPE_PARAMS_ANNOTATIONS)
def test_type_params_evaluation_matches_typing(annotation: str, localns_kind: str, type_params_kind: str) -> None:
    """`eval_type()` can be given type parameters (whose scoping is emulated differently by the `typing` module
    depending on the Python version, and which aren't taken into account at all before Python 3.13).
    """
    localns = local_namespaces()[localns_kind]
    type_params = type_params_kinds()[type_params_kind]

    try:
        expected = reference_eval(annotation, NAMESPACE, localns, type_params)
    except Exception as e:
        for _ in range(2):
            check_raises_like_reference(e, annotation, eval_type, NAMESPACE, localns, type_params)
    else:
        for _ in range(2):
            assert structure(eval_type(annotation, NAMESPACE, localns, type_params)) == structure(expected)


@pytest.mark.parametrize(
    ('globalns', 'localns'),
    [(None, None), (None, {}), (None, {'Undefined': int, 'Opt': Optional}), ({'Opt': Optional}, None)],
)
@pytest.mark.parametrize(
    'annotation', ['int', 'list[int]', "list['int']", "Opt['int']", 'Undefined', 'Undefined | None', 'None', "'str'"]
)
def test_missing_namespaces_evaluation_matches_typing(annotation: str, globalns: Any, localns: Any) -> None:
    """Namespaces are optional (the `typing` module then uses specific defaults)."""
    try:
        expected = reference_eval(annotation, globalns, localns)
    except Exception as e:
        expected_exc = e
    else:
        expected_exc = None

    for _ in range(2):
        if expected_exc is None:
            assert structure(eval_type(annotation, globalns, localns)) == structure(expected)
            result, evaluated = try_eval_type(annotation, globalns, localns)
            assert evaluated
            assert structure(result) == structure(expected)
        else:
            check_raises_like_reference(expected_exc, annotation, eval_type, globalns, localns)
            if isinstance(expected_exc, NameError):
                result, evaluated = try_eval_type(annotation, globalns, localns)
                assert not evaluated
                assert isinstance(result, ForwardRef) and result.__forward_arg__ == annotation
            else:
                check_raises_like_reference(expected_exc, annotation, try_eval_type, globalns, localns)


def test_none_conversions() -> None:
    assert try_eval_type(None, NAMESPACE, {}) == (NoneType, True)
    assert try_eval_type('None', NAMESPACE, {}) == (NoneType, True)
    assert eval_type('None', NAMESPACE, {'None': 1}) is NoneType
    assert eval_type('NONE', {'NONE': None}, {}) is NoneType
    assert eval_type('int | None', NAMESPACE, {}) == Optional[int]


def test_syntax_errors_always_raised() -> None:
    for _ in range(2):
        with pytest.raises(SyntaxError, match='Forward reference must be an expression'):
            try_eval_type('in valid', NAMESPACE, {})
        with pytest.raises(SyntaxError, match='Forward reference must be an expression'):
            eval_type('def f(): ...', NAMESPACE, {})


def test_annotation_evaluated_once_per_call() -> None:
    """Annotation expressions are evaluated exactly once per call (e.g. no caching of `FieldInfo` instances,
    no double evaluation when the `typing` module logic is required).
    """
    class_getitem_calls.clear()

    r1, _ = try_eval_type("Annotated[int, Field(description='a')]", NAMESPACE, {})
    r2, _ = try_eval_type("Annotated[int, Field(description='a')]", NAMESPACE, {})
    assert r1.__metadata__[0] is not r2.__metadata__[0]

    assert eval_type('CountingGetitem[int]', NAMESPACE, {}) == list[int]
    assert class_getitem_calls == [int]
    # (String arguments of PEP 585 generic aliases are only evaluated on Python 3.11+)
    assert eval_type("Optional[CountingGetitem['Plain']]", NAMESPACE, {}) == reference_eval(
        "Optional[list['Plain']]", NAMESPACE, {}
    )
    assert class_getitem_calls == [int, 'Plain']
    if sys.version_info >= (3, 11):
        assert try_eval_type("CountingGetitem['Undefined']", NAMESPACE, {})[1] is False
        assert class_getitem_calls == [int, 'Plain', 'Undefined']


def test_names_resolution_order() -> None:
    """Locals first, then globals, then builtins."""
    globalns = {'A': int, 'str': bytes, '__builtins__': __builtins__}

    assert eval_type('A', globalns, {}) is int
    assert eval_type('A', globalns, {'A': bool}) is bool
    assert eval_type('A', globalns, LazyLocalNamespace({'A': str}, {'A': bool})) is bool
    assert eval_type('str', globalns, {}) is bytes
    assert eval_type('float', globalns, {}) is float
    assert eval_type('float | str | A', globalns, {'A': None}) == Optional[Union[float, bytes]]

    if sys.version_info < (3, 14):
        # Builtins are the ones referenced by the globals, as `eval()` behaves. On Python 3.14+, the standard
        # library resolves simple names differently, and the actual builtins are used no matter what.
        globalns['__builtins__'] = {'float': complex}
        assert eval_type('float', globalns, {}) is complex
        assert eval_type('float | str | A', globalns, {'A': None}) == Optional[Union[complex, bytes]]
        # `list` isn't a builtin anymore:
        result, evaluated = try_eval_type('list[int]', globalns, {})
        assert not evaluated
        assert result.__forward_arg__ == 'list[int]'
        with pytest.raises(NameError, match="name 'list' is not defined"):
            eval_type('list[int]', globalns, {})

    # No `'__builtins__'` key: the `builtins` module is used (and inserted, `eval()` behaves this way):
    globalns = {}
    assert eval_type('int', globalns, {}) is int
    assert eval_type('list[int]', globalns, {}) == list[int]
    assert globalns['__builtins__']


def test_rebinding_between_evaluations() -> None:
    """No result caching of any sort: names are looked up for each evaluation."""
    globalns: dict[str, Any] = {'__builtins__': __builtins__, 'Opt': Optional}

    class A:
        pass

    globalns['Model'] = A
    assert eval_type('Model', globalns, {}) is A
    assert eval_type('list[Model]', globalns, {}) == list[A]
    assert eval_type("Opt['Model']", globalns, {}) == Optional[A]

    class B:
        pass

    globalns['Model'] = B
    assert eval_type('Model', globalns, {}) is B
    assert eval_type('list[Model]', globalns, {}) == list[B]
    assert eval_type("Opt['Model']", globalns, {}) == Optional[B]

    del globalns['Model']
    with pytest.raises(NameError):
        eval_type('Model', globalns, {})
    assert eval_type('Model', globalns, {'Model': A}) is A


def test_same_annotation_in_different_modules(create_module: Any) -> None:
    module_1 = create_module(
        # language=Python
        """
from __future__ import annotations

from pydantic import BaseModel

class Ref(BaseModel):
    a: int

class Model(BaseModel):
    ref: Ref | None = None
    refs: 'list[Ref]' = []
"""
    )
    module_2 = create_module(
        # language=Python
        """
from __future__ import annotations

from pydantic import BaseModel

class Ref(BaseModel):
    b: str

class Model(BaseModel):
    ref: Ref | None = None
    refs: 'list[Ref]' = []
"""
    )
    assert module_1.Model.model_fields['ref'].annotation == Optional[module_1.Ref]
    assert module_1.Model.model_fields['refs'].annotation == list[module_1.Ref]
    assert module_2.Model.model_fields['ref'].annotation == Optional[module_2.Ref]
    assert module_2.Model.model_fields['refs'].annotation == list[module_2.Ref]
    assert module_2.Model(ref={'b': '1'}, refs=[{'b': '2'}]).model_dump() == {'ref': {'b': '1'}, 'refs': [{'b': '2'}]}
    with pytest.raises(ValidationError):
        module_2.Model(ref={'a': 1})


def test_class_namespace_shadowing() -> None:
    class Other(BaseModel):
        a: int

    class Model(BaseModel):
        Plain: ClassVar[type[Other]] = Other
        x: 'Plain | None' = None
        y: 'Literal["Plain"]' = 'Plain'
        z: 'list[Plain]' = []

    # `Plain` resolves to the class attribute (this is consistent with the standard library):
    assert Model.model_fields['x'].annotation == Optional[Other]
    assert Model.model_fields['y'].annotation == Literal['Plain']
    assert Model.model_fields['z'].annotation == list[Other]
    assert Model(x={'a': '1'}, z=[{'a': '2'}]).model_dump() == {'x': {'a': 1}, 'y': 'Plain', 'z': [{'a': 2}]}


def test_type_variables_and_generics() -> None:
    class GenericModel(BaseModel, Generic[T]):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        a: 'T'
        b: 'list[T] | None' = None
        c: 'GenericClass[T] | None' = None

    assert GenericModel.model_fields['a'].annotation is T
    assert GenericModel[int].model_fields['a'].annotation is int
    assert GenericModel[int].model_fields['b'].annotation == Optional[list[int]]
    assert GenericModel[int].model_fields['c'].annotation == Optional[GenericClass[int]]
    assert GenericModel[int](a='1', b=['2']).model_dump() == {'a': 1, 'b': [2], 'c': None}

    class Outer(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        inner: 'GenericModel[Plain | None]'
        inners: 'dict[str, GenericModel[int]]' = {}

    assert Outer.model_fields['inner'].annotation is GenericModel[Plain | None]
    assert Outer.model_fields['inners'].annotation == dict[str, GenericModel[int]]


@pytest.mark.skipif(sys.version_info < (3, 12), reason='Requires the PEP 695 syntax.')
def test_pep695_type_params(create_module: Any) -> None:
    module = create_module(
        # language=Python
        """
from __future__ import annotations

from typing import Generic
from pydantic import BaseModel, validate_call

class Model[T](BaseModel):
    a: T
    b: 'list[T] | None' = None

type Alias[T] = 'list[T]'

@validate_call
def func[T](a: 'T | int', b: 'list[T]') -> 'T | int':
    return a
"""
    )
    (T,) = module.Model.__type_params__  # noqa: N806
    assert module.Model.model_fields['a'].annotation is T
    assert module.Model.model_fields['b'].annotation == Optional[list[T]]
    assert module.func(1, [2]) == 1
    if sys.version_info >= (3, 13):
        # (`typing._eval_type()` only takes type parameters into account on Python 3.13+)
        (T,) = module.func.raw_function.__type_params__  # noqa: N806
        assert get_function_type_hints(module.func.raw_function) == {
            'a': Union[T, int],
            'b': list[T],
            'return': Union[T, int],
        }


def test_function_type_hints() -> None:
    def f(a: 'Optional[int]', b: "List['Plain']", *, c: 'Undefined' = 1) -> 'None':  # noqa: F821
        pass

    with pytest.raises(NameError, match="name 'Undefined' is not defined"):
        get_function_type_hints(f)
    assert get_function_type_hints(f, include_keys={'a', 'b', 'return'}) == {
        'a': Optional[int],
        'b': List[Plain],
        'return': NoneType,
    }
    hints = get_function_type_hints(functools.partial(f, 1), include_keys={'a'}, globalns=NAMESPACE)
    assert hints == {'a': Optional[int]}


def test_typed_dict_and_named_tuple_string_annotations() -> None:
    class TD(typing_extensions.TypedDict):
        a: 'int | None'
        b: "typing_extensions.Required[Literal['x']]"
        c: typing_extensions.NotRequired['list[dict[str, int]]']

    class NT(typing.NamedTuple):
        a: 'int | None'
        b: 'list[int | str]'

    class Model(BaseModel):
        td: TD
        nt: NT

    assert Model(td={'a': '1', 'b': 'x', 'c': [{'x': '3'}]}, nt=['2', [3.0]]).model_dump() == {
        'td': {'a': 1, 'b': 'x', 'c': [{'x': 3}]},
        'nt': (2, [3]),
    }
    with pytest.raises(ValidationError):
        Model(td={'a': 1, 'b': 'y'}, nt=[2, []])


def test_model_with_all_kinds_of_string_annotations(create_module: Any) -> None:
    module = create_module(
        # language=Python
        """
from __future__ import annotations

import collections.abc
from typing import Annotated, Any, Callable, ClassVar, Final, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

Role = Literal['user', 'assistant']
RequestId = int | str

class Sub(BaseModel):
    x: int = 0

class Model(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    a: str
    b: str | None = None
    c: dict[str, Any] | None = None
    d: Literal['2.0'] = '2.0'
    e: RequestId = 1
    f: Annotated[dict[str, Any] | None, Field(alias='_meta')] = None
    g: list[Sub] | None = None
    h: Role | None = None
    i: Optional[Sub] = None
    j: Union[int, 'Sub'] = 2
    k: 'list["Sub"]' = []
    l: type[Sub] = Sub
    m: Callable[[int], str] | None = None
    n: collections.abc.Callable[..., str] | None = None
    o: tuple[int, ...] = ()
    p: 'Later | None' = None
    q: Annotated[int, Field(gt=1)] = 2
    cv: ClassVar[str | None] = None
    cv2: 'ClassVar[int]' = 1
    _private: int = PrivateAttr(default=4)
    _private2: 'NotDefinedAnywhere' = 5

class Later(BaseModel):
    y: str = 'y'

Model.model_rebuild()
"""
    )
    Model = module.Model  # noqa: N806
    assert Model.__class_vars__ == {'cv', 'cv2'}
    assert set(Model.__private_attributes__) == {'_private', '_private2'}
    assert Model.model_fields['b'].annotation == Optional[str]
    assert Model.model_fields['e'].annotation == Union[int, str]
    assert Model.model_fields['f'].alias == '_meta'
    assert Model.model_fields['j'].annotation == Union[int, module.Sub]
    if sys.version_info >= (3, 11):
        # (String arguments of PEP 585 generic aliases are only evaluated on Python 3.11+)
        assert Model.model_fields['k'].annotation == list[module.Sub]
    assert Model.model_fields['p'].annotation == Optional[module.Later]
    instance = Model(a='a', _meta={'k': 1}, g=[{'x': '1'}], h='user', k=[{}], m=str, p={'y': 'z'}, q=5)
    assert instance.model_dump(by_alias=True, exclude={'l', 'm'}) == {
        'a': 'a',
        'b': None,
        'c': None,
        'd': '2.0',
        'e': 1,
        '_meta': {'k': 1},
        'g': [{'x': 1}],
        'h': 'user',
        'i': None,
        'j': 2,
        'k': [{'x': 0}],
        'n': None,
        'o': (),
        'p': {'y': 'z'},
        'q': 5,
    }
    for field, value in [('d', '3.0'), ('h', 'system'), ('q', 1), ('e', 1.5), ('g', [{'x': 'a'}])]:
        with pytest.raises(ValidationError):
            Model(a='a', **{field: value})


@pytest.mark.skipif(platform.python_implementation() == 'PyPy', reason='Recursion limits behave differently on PyPy')
@pytest.mark.thread_unsafe(reason='hits the recursion limit')
def test_implicit_recursive_alias_note_at_any_stack_depth() -> None:
    """The `RecursionError` raised for an implicit recursive type alias carries the documentation hint whatever the
    stack depth the model is defined at (the handler adding it may run without any recursion headroom left, so it
    must not need any).
    """
    MyType = List['MyType']  # noqa: UP006

    def build() -> bool:
        try:
            type('Model', (BaseModel,), {'__annotations__': {'x': MyType}, '__module__': __name__})
        except RecursionError as e:
            return 'named-recursive-types' in ''.join(traceback.format_exception_only(type(e), e))
        raise AssertionError('RecursionError not raised')

    def at_depth(n: int) -> bool:
        return build() if n == 0 else at_depth(n - 1)

    kept = [at_depth(n) for n in range(24)]
    assert all(kept), ''.join('Y' if k else 'n' for k in kept)
