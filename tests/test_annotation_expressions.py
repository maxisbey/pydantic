"""String annotations made of the usual expressions (names, subscripts, `|` unions, `Field(...)` calls, constants)
are evaluated by `pydantic-core`'s `_AnnotationExpression` without compiling code. The results, exceptions, side
effects, warnings and imports must be exactly those of the evaluation of the compiled code, and anything else
(or anything involving objects not vetted to behave the same outside of the compiled code frame) must be left to
the code evaluation.
"""

import builtins
import enum
import keyword
import sys
import types
import typing
import warnings
from typing import (  # noqa: UP035, F401
    Annotated,
    Any,
    Callable,
    ClassVar,
    Dict,
    Final,
    Generic,
    List,
    Literal,
    Optional,
    TypeVar,
    Union,
)

import annotated_types as at
import pytest
import typing_extensions

from pydantic import BaseModel, Field
from pydantic._internal import _typing_extra
from pydantic._internal._typing_extra import eval_type, try_eval_type
from pydantic.fields import FieldInfo

from .test_annotations_evaluation import reference_eval, structure

parse = _typing_extra._parse_annotation_expression
pytestmark = pytest.mark.skipif(parse is None, reason='pydantic-core annotation expressions not available')

T = TypeVar('T')
calls: 'dict[str, Any]' = {}


class Plain:
    pass


class Model(BaseModel):
    x: int = 1


class Gen(Generic[T]):
    pass


class GenModel(BaseModel, Generic[T]):
    v: T


class Color(enum.Enum):
    RED = 1


class OrMeta(type):
    def __or__(cls, other):
        calls.setdefault('or', []).append(sys._getframe(1).f_code.co_name)
        return ('or', other)

    def __ror__(cls, other):
        calls.setdefault('or', []).append(sys._getframe(1).f_code.co_name)
        return ('ror', other)


class WithOr(metaclass=OrMeta):
    pass


class CustomClassGetitem:
    def __class_getitem__(cls, item):
        calls.setdefault('cgi', []).append(sys._getframe(1).f_code.co_name)
        return ('cgi', item)


def marker(*args, **kwargs):
    calls.setdefault('marker', []).append(sys._getframe(1).f_code.co_name)
    return ('marker', args, tuple(kwargs.items()))


NAMESPACE = {
    'Any': Any,
    'Annotated': Annotated,
    'Callable': Callable,
    'ClassVar': ClassVar,
    'Dict': dict,
    'Final': Final,
    'List': list,
    'Literal': Literal,
    'Optional': Optional,
    'Union': Union,
    'typing': typing,
    'te': typing_extensions,
    'at': at,
    'Gt': at.Gt,
    'MinLen': at.MinLen,
    'Field': Field,
    'T': T,
    'Plain': Plain,
    'Model': Model,
    'Gen': Gen,
    'GenModel': GenModel,
    'Color': Color,
    'WithOr': WithOr,
    'CustomClassGetitem': CustomClassGetitem,
    'marker': marker,
    'three': 3,
}

SUPPORTED = [
    # what generated models are typically made of:
    'list[Plain]',
    'dict[str, Any]',
    'dict[str, list[int | None]]',
    'str | None',
    'Plain | None',
    'Model | None',
    'None | Model',
    'int | str | bytes | None',
    'int | str | list[int] | type[Plain]',
    'list[str] | None',
    'None | int | str',
    'Literal["a", "b"]',
    "Literal['a', 'b'] | None",
    "Literal['2.0']",
    'Literal[-32700]',
    'Literal[1, -1, 0, 22, 1.5, -0.25, None, True, False]',
    'Literal[100000000000000000000, "with space", "", \'_x9\']',
    "Annotated[str | None, Field(alias='mimeType')]",
    "Annotated[float | None, Field(alias='costPriority', ge=0.0, le=1.0)]",
    'Annotated[int, Field(ge=0)]',
    'Annotated[int, Field(), Gt(1), MinLen(2)]',
    "Annotated[list[str] | None, Field(alias='enumNames')]",
    "Annotated[int, Field(default=3, description='d', examples=[1, 2], json_schema_extra=None)]",
    'Optional[int]',
    'Union[int, str]',
    'Union[Annotated[int, Field(strict=True)], str]',
    'List[int]',
    'Dict[str, Model]',
    'Callable[[int, str], bool]',
    'Callable[..., Any]',
    'ClassVar[int]',
    'Final[int]',
    'tuple[()]',
    'tuple[int, ...]',
    'tuple[int,]',
    'type[Plain]',
    'Color',
    'Color | None',
    'int',
    'three',
    '(int)',
    '(int,)',
    '(int, str)',
    '()',
    '[int]',
    '[]',
    'Field()',
    "Field(alias = 'a' ,)",
    'Gt(1)',
    'list[ int ]|None',
    'int\t| None ',
    '...',
    'None',
    'True',
    # names looked up but missing (genuine `NameError`):
    'Missing',
    'Missing | None',
    'list[Missing]',
    'Annotated[Missing, Field(alias=Missing2)]',
    # errors from the operations themselves:
    'int[str]',
    'Literal[[1]] | None',
    'three | None',
    'Field(1, 2, 3)',
    'Field(nonexistent_but_named=1)' if False else 'Gt()',
    'ClassVar[int, str]',
]

# valid Python left to the compiler (parsing):
UNPARSED = [
    'typing .List[int]',  # (attribute accesses aren't part of the subset)
    'te.Literal[1]',
    'typing.Optional[Plain]',
    'Annotated[int, at.MinLen(2)]',
    "b'x'",
    "u'x'",
    "f'x'",
    "'\\n'",
    "'it''s'",
    "'''x'''",
    '"a" "b"',
    '007' if False else '00',
    '1e3',
    '1.',
    '.5',
    '0x10',
    '1_000',
    '1j',
    '__debug__',
    'lambda: int',
    'int if three else str',
    'not int',
    'int == str',
    'int - 1',
    '-three',
    '--1',
    '+1',
    '~1',
    'list[1:2]',
    'list[*three]' if sys.version_info >= (3, 11) else 'list[int:]',
    'Field(*())',
    'Field(**{})',
    'Field(None=1)',
    'Field(True=1)',
    'Field(x=1, x=2)',
    'Field(x=1, 2)',
    'Field(x for x in ())',
    '{}',
    '{1: 2}',
    '{1}',
    'ﬁ',
    'µ | None',
    ' int',
    'int\n',
    '(int |\n None)',
    'int  # comment',
    "'a'[0]",
    '"ab"[1, 2]',
    '(1, 2)[0]',
    '[int][0]',
    '1(2)',
    "'x'()",
    '[' * 40 + 'int' + ']' * 40,
]

# parsed, but involving objects that aren't vetted (evaluation left to the code):
UNVETTED = [
    'WithOr | None',
    'None | WithOr',
    'int | WithOr',
    'CustomClassGetitem[int]',
    'Annotated[int, marker()]',
    'Annotated[int, marker(x=1)]',
    'marker(Field())',
    'GenModel[int]',
    'Model[int]',
    "Field(min_items=1, alias='a')",
    'Field(regex=1)',
    'three(1)',
    'three[1]',
    'T | None' if sys.version_info >= (3, 12) else 'WithOr[int]',
    'Gen[int]' if sys.version_info >= (3, 12) else 'WithOr()',
    # (on Python 3.14+, unions type check unusual operands through the `typing` module)
    *(("int | str | 'Fwd'", 'int | None | 1.5', 'Optional[int] | T') if sys.version_info >= (3, 14) else ()),
]


def make_globalns(builtins_kind: str = 'module') -> 'dict[str, Any]':
    ns = dict(NAMESPACE)
    if builtins_kind == 'module':
        ns['__builtins__'] = builtins
    elif builtins_kind == 'dict':
        ns['__builtins__'] = builtins.__dict__
    elif builtins_kind == 'custom':
        ns['__builtins__'] = {**builtins.__dict__, 'int': float}
    else:
        assert builtins_kind == 'missing'
    return ns


_original_import = builtins.__import__


def observe(func: 'Callable[[], Any]') -> 'tuple[Any, dict[str, Any], list[Any], list[Any]]':
    """Call `func()`, returning `(('ok', structure) | ('exc', type, str, name), side effect calls, warnings, imports)`."""
    calls.clear()
    imports: list[Any] = []

    def import_hook(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        imports.append((name, (globals or {}).get('__name__')))
        return _original_import(name, globals, locals, fromlist, level)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        builtins.__import__ = import_hook
        try:
            value = func()
        except Exception as e:
            result: Any = ('exc', type(e), str(e), getattr(e, 'name', None))
        else:
            result = None
        finally:
            builtins.__import__ = _original_import
    if result is None:
        result = ('ok', normalize(value))
    return result, dict(calls), [(str(w.message), w.category, w.filename) for w in caught], imports


def normalize(value: Any) -> Any:
    """`structure()`, with the objects lacking `__eq__()` (field infos, markers) compared by `repr()`."""
    if isinstance(value, FieldInfo) or type(value).__module__.startswith('annotated_types'):
        return ('repr', repr(value))
    if isinstance(value, types.FunctionType):
        return ('function', value.__qualname__)
    if isinstance(value, (list, tuple)) and not hasattr(value, '_fields'):
        return (type(value), tuple(normalize(v) for v in value))
    return _normalize_structure(structure(value))


def _normalize_structure(st: Any) -> Any:
    if isinstance(st, tuple):
        return tuple(_normalize_structure(v) for v in st)
    if isinstance(st, FieldInfo):
        return ('repr', repr(st))
    return st


def code_eval(source: str, globalns: Any, localns: Any) -> Any:
    """The plain evaluation of the compiled source."""
    return eval(compile(source, '<string>', 'eval'), globalns, localns)  # noqa: S307


UNRESOLVED = ('unresolved forward reference',)


def warm_up(func: 'Callable[[], Any]') -> None:
    """Call `func()` ignoring any exception, so that the various caches (of the `typing` module, of parametrized
    generic models) are in the same state for the observed reference and tested calls that follow.
    """
    try:
        func()
    except Exception:
        pass


def compare(got: Any, expected: Any) -> None:
    """Compare observations, module what Pydantic makes of type and recursion errors (a note / a wrapping)."""
    if expected[0][0] == 'exc' and expected[0][1] in (TypeError, RecursionError):
        assert got[0][:2] == expected[0][:2]
        if sys.version_info >= (3, 11):
            assert got[0] == expected[0]
        assert got[1:] == expected[1:]
    else:
        assert got == expected


@pytest.mark.parametrize('annotation', SUPPORTED + UNVETTED)
@pytest.mark.parametrize('builtins_kind', ['module', 'dict', 'missing', 'custom'])
@pytest.mark.parametrize('locals_kind', ['empty', 'shadowing', 'same'])
def test_matches_typing_evaluation(annotation: str, builtins_kind: str, locals_kind: str) -> None:
    def make_namespaces() -> 'tuple[dict[str, Any], dict[str, Any]]':
        globalns = make_globalns(builtins_kind)
        if locals_kind == 'empty':
            return globalns, {}
        elif locals_kind == 'same':
            return globalns, globalns
        return globalns, {'Plain': Model, 'three': 'three', 'str': bytes}

    ref_globalns, ref_localns = make_namespaces()
    warm_up(lambda: reference_eval(annotation, *make_namespaces()))
    expected = observe(lambda: reference_eval(annotation, ref_globalns, ref_localns))

    for lenient in (True, False):
        _typing_extra._forward_ref_codes.pop(annotation, None)
        for _attempt in range(2):  # (first sight, then cached)
            globalns, localns = make_namespaces()
            if lenient:

                def evaluate() -> Any:
                    result, evaluated = try_eval_type(annotation, globalns, localns)  # noqa: B023
                    if not evaluated:
                        assert isinstance(result, typing.ForwardRef) and result.__forward_arg__ == annotation  # noqa: B023
                        return UNRESOLVED
                    return result

            else:

                def evaluate() -> Any:
                    return eval_type(annotation, globalns, localns)  # noqa: B023

            got = observe(evaluate)
            if lenient and got[0] == ('ok', normalize(UNRESOLVED)):
                assert expected[0][:2] == ('exc', NameError)
                assert got[1:] == expected[1:]
            else:
                compare(got, expected)
            # Same side effect as a code evaluation (which adds the builtins to the globals if missing):
            assert globalns.keys() == ref_globalns.keys()


@pytest.mark.parametrize('annotation', SUPPORTED)
def test_supported_expressions_are_not_compiled(annotation: str) -> None:
    _typing_extra._forward_ref_codes.pop(annotation, None)
    globalns = make_globalns()
    warm_up(lambda: reference_eval(annotation, dict(globalns), {}))
    expected = observe(lambda: reference_eval(annotation, dict(globalns), {}))
    got = observe(lambda: try_eval_type(annotation, globalns, {})[0])
    recipe = _typing_extra._forward_ref_codes.get(annotation)
    if sys.version_info >= (3, 14):
        if annotation.isidentifier() and not keyword.iskeyword(annotation):
            # (plain names are looked up without any recipe)
            assert recipe is None
        elif annotation.startswith('Union['):
            # (a class implemented in C on 3.14+, whose `__class_getitem__` imports through the C API: compiled)
            assert type(recipe) is types.CodeType
        elif expected[0][0] == 'exc':
            # (forward references compile code lazily on 3.14+, so unresolvable annotations keep their parsed
            # expression; evaluation errors may come from either kind of recipe, e.g. `int[str]` isn't vetted)
            assert recipe is not None
        else:
            assert type(recipe).__name__ == '_AnnotationExpression', annotation
    elif _typing_extra._simple_annotation_forms.get(annotation) is not None and expected[0][0] == 'ok':
        # (plain and optional names are looked up without any recipe)
        assert recipe is None
    elif expected[0][0] == 'exc':
        # (a forward reference had to be created out of actual code, as the value for an unresolvable annotation
        # or to report the evaluation error)
        assert type(recipe) is types.CodeType
    else:
        assert type(recipe).__name__ == '_AnnotationExpression', annotation
    if type(recipe).__name__ == '_AnnotationExpression':
        assert recipe.source == annotation
    if expected[0][:2] != ('exc', NameError):
        compare(got, expected)


@pytest.mark.parametrize('source', UNPARSED)
def test_left_to_the_compiler(source: str) -> None:
    assert parse(source) is None
    _typing_extra._forward_ref_codes.pop(source, None)
    globalns = make_globalns()
    warm_up(lambda: reference_eval(source, dict(globalns), {}))
    expected = observe(lambda: reference_eval(source, dict(globalns), {}))
    got = observe(lambda: eval_type(source, globalns, {}))
    if expected[0][0] == 'exc' and expected[0][1] is SyntaxError:
        assert got[0][:2] == expected[0][:2] and got[1:] == expected[1:]
    else:
        compare(got, expected)
    assert type(_typing_extra._forward_ref_codes.get(source, compile('0', '', 'eval'))) is types.CodeType


@pytest.mark.parametrize('annotation', UNVETTED)
def test_unvetted_objects_use_the_code_evaluation(annotation: str) -> None:
    assert parse(annotation) is not None
    _typing_extra._forward_ref_codes.pop(annotation, None)
    globalns = make_globalns()
    warm_up(lambda: reference_eval(annotation, dict(globalns), {}))
    expected = observe(lambda: reference_eval(annotation, dict(globalns), {}))
    got = observe(lambda: eval_type(annotation, globalns, {}))
    compare(got, expected)
    # (user code ran from the compiled code frame, exactly like for the reference)
    for frames in got[1].values():
        assert frames and all(name == '<module>' for name in frames)
    assert type(_typing_extra._forward_ref_codes[annotation]) is types.CodeType


def test_generic_model_parametrization_from_module_level_evaluation() -> None:
    """Parametrizing a generic model registers the new class in the module it is done from, found by frame
    inspection: this must keep working from string annotations evaluated at the module level.
    """
    module = types.ModuleType('test_annexpr_module')
    module.__dict__.update({'GenModel': GenModel, 'Optional': Optional})
    sys.modules[module.__name__] = module
    try:
        value, evaluated = try_eval_type('Optional[GenModel[bool]]', module.__dict__, module.__dict__)
        assert evaluated and value == Optional[GenModel[bool]]  # noqa: UP045
        assert module.__dict__['GenModel[bool]'] is GenModel[bool]
    finally:
        del sys.modules[module.__name__]


def test_deprecated_field_arguments_warn_from_the_code_frame() -> None:
    globalns = make_globalns()
    with pytest.warns(DeprecationWarning, match='min_items') as record:
        value, _ = try_eval_type("Annotated[list[int], Field(min_items=2, alias='L')]", globalns, {})
    assert record[0].filename == '<string>'
    assert value.__metadata__[0].alias == 'L'


def test_name_errors() -> None:
    globalns = make_globalns()
    with pytest.raises(NameError) as exc_info:
        eval_type('dict[str, Undefined123]', globalns, {})
    assert str(exc_info.value) == "name 'Undefined123' is not defined"
    assert exc_info.value.name == 'Undefined123'
    long_name = 'N' * 250
    with pytest.raises(NameError) as exc_info:
        eval_type(f'list[{long_name}]', globalns, {})
    with pytest.raises(NameError) as ref_info:
        code_eval(f'list[{long_name}]', dict(globalns), {})
    assert str(exc_info.value) == str(ref_info.value)
    assert exc_info.value.name == ref_info.value.name == long_name
    # lenient evaluation: a forward reference (out of compiled code) instead
    result, evaluated = try_eval_type('dict[str, Undefined123]', globalns, {})
    assert not evaluated and result == typing.ForwardRef('dict[str, Undefined123]', is_argument=False, is_class=True)


def test_constants() -> None:
    globalns = make_globalns()
    literal = eval_type("Literal['abc', 'a b', '', -5, 100000000000000000000, 1.5, True, None]", globalns, {})
    expected = code_eval("Literal['abc', 'a b', '', -5, 100000000000000000000, 1.5, True, None]", dict(globalns), {})
    assert literal == expected
    assert [type(a) for a in literal.__args__] == [type(a) for a in expected.__args__]
    # identifier-like string constants are interned, as the compiler does:
    assert literal.__args__[0] is expected.__args__[0] is sys.intern('abc')
    assert literal.__args__[2] is expected.__args__[2]
    # constants are created once per expression (as for the constants of a code object):
    again = _typing_extra._forward_ref_codes["Literal['abc', 'a b', '', -5, 100000000000000000000, 1.5, True, None]"]
    assert type(again).__name__ == '_AnnotationExpression'
    first = again.evaluate(globalns, {}, builtins.__dict__, _typing_extra._annotation_eval_context)
    second = again.evaluate(globalns, {}, builtins.__dict__, _typing_extra._annotation_eval_context)
    assert typing.get_args(first)[4] is typing.get_args(second)[4]
    assert eval_type('tuple[()]', globalns, {}) == tuple[()]
    assert eval_type('Literal[-0.0]', globalns, {}).__args__[0] == -0.0
    assert repr(eval_type('Literal[-0.0]', globalns, {}).__args__[0]) == '-0.0'


def test_registered_callables() -> None:
    def custom(*args: Any, **kwargs: Any) -> Any:
        return ('custom', args, kwargs)

    globalns = {**make_globalns(), 'custom': custom}
    _typing_extra._forward_ref_codes.pop('Annotated[int, custom(1, k=2)]', None)
    assert eval_type('Annotated[int, custom(1, k=2)]', globalns, {}) == Annotated[int, ('custom', (1,), {'k': 2})]
    # (not registered: the code got compiled)
    assert type(_typing_extra._forward_ref_codes['Annotated[int, custom(1, k=2)]']) is types.CodeType

    _typing_extra.register_annotation_callable(custom, frozenset({'k'}))
    for source, compiled in (('Annotated[str, custom(1, k=2)]', False), ('Annotated[str, custom(other=2)]', True)):
        _typing_extra._forward_ref_codes.pop(source, None)
        eval_type(source, globalns, {})
        assert (type(_typing_extra._forward_ref_codes[source]) is types.CodeType) is compiled


def test_unusual_namespaces_use_the_code_evaluation() -> None:
    class Globals(dict):  # noqa: FURB189
        pass

    class Locals(dict):  # noqa: FURB189
        def __missing__(self, key):
            if key == 'whatever':
                return complex
            raise KeyError(key)

    source = 'dict[str, whatever]'
    if sys.version_info < (3, 14):
        assert eval_type(source, {'__builtins__': builtins}, Locals()) == dict[str, complex]
    globalns = Globals(make_globalns())
    assert eval_type('dict[str, Plain]', globalns, {}) == dict[str, Plain]

    class Builtins(dict):  # noqa: FURB189
        pass

    globalns = {**make_globalns(), '__builtins__': Builtins(builtins.__dict__)}
    assert eval_type('dict[str, int]', globalns, {}) == dict[str, int]


def test_cache_entries() -> None:
    _typing_extra._forward_ref_codes.clear()
    globalns = make_globalns()
    assert try_eval_type('dict[str, Plain]', globalns, {}) == (dict[str, Plain], True)
    recipe = _typing_extra._forward_ref_codes['dict[str, Plain]']
    assert (
        type(recipe).__name__ == '_AnnotationExpression' and repr(recipe) == "_AnnotationExpression('dict[str, Plain]')"
    )
    # actual code replaces the expression when needed:
    code = _typing_extra._get_forward_ref_code('dict[str, Plain]')
    assert type(code) is types.CodeType and _typing_extra._forward_ref_codes['dict[str, Plain]'] is code
    assert _typing_extra._get_forward_ref_code('dict[str, Plain]') is code
    assert try_eval_type('dict[str, Plain]', globalns, {}) == (dict[str, Plain], True)


def test_models_with_such_annotations() -> None:
    class Sub(BaseModel):
        a: "Annotated[int | None, Field(alias='theA', ge=0)]" = None
        b: "Literal['x', 'y'] | None" = None
        c: 'dict[str, list[Sub]] | None' = None

    class Outer(BaseModel):
        subs: 'list[Sub]'
        kind: "Literal['outer']" = 'outer'

    outer = Outer(subs=[{'theA': 1, 'b': 'y', 'c': {'k': [{'theA': 2}]}}])
    assert outer.subs[0].a == 1 and outer.subs[0].c['k'][0].a == 2
    assert Outer.model_json_schema()['$defs']['Sub']['properties']['theA'] == {
        'anyOf': [{'minimum': 0, 'type': 'integer'}, {'type': 'null'}],
        'default': None,
        'title': 'Thea',
    }
    with pytest.raises(Exception, match='greater than or equal to 0'):
        Sub(theA=-1)
