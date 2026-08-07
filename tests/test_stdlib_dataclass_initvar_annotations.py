"""Standard dataclasses with string/postponed `InitVar[...]` annotations used from Pydantic entry points, in a
fresh interpreter that never imports `pydantic.dataclasses` itself (on Python < 3.11, `typing` requires evaluated
annotations to be callable, which `InitVar[int]` isn't unless patched by Pydantic).
"""

import subprocess
import sys
import textwrap

import pytest

SCENARIOS = {
    'TypeAdapter': """
        from __future__ import annotations
        from dataclasses import InitVar, dataclass
        from pydantic import TypeAdapter

        @dataclass
        class DC:
            a: int
            seed: InitVar[int] = 0
            def __post_init__(self, seed): self.a += seed

        print(TypeAdapter(DC).validate_python({'a': 1, 'seed': 2}))
    """,
    'BaseModel field': """
        from __future__ import annotations
        from dataclasses import InitVar, dataclass
        from pydantic import BaseModel

        @dataclass
        class DC:
            a: int
            seed: InitVar[int] = 0
            def __post_init__(self, seed): self.a += seed

        class M(BaseModel):
            d: DC

        print(M(d={'a': 1, 'seed': 5}).d)
    """,
    'quoted InitVar + validate_call': """
        from dataclasses import InitVar, dataclass
        from pydantic import validate_call

        @dataclass
        class DC:
            a: int
            seed: 'InitVar[int]' = 0
            def __post_init__(self, seed): self.a += seed

        @validate_call
        def f(d: DC): return d

        print(f({'a': 1, 'seed': 3}))
    """,
    'RootModel': """
        from __future__ import annotations
        from dataclasses import InitVar, dataclass
        from pydantic import RootModel

        @dataclass
        class DC:
            a: int
            seed: InitVar[int] = 0
            def __post_init__(self, seed): self.a += seed

        print(RootModel[list[DC]]([{'a': 1, 'seed': 4}]).root[0])
    """,
}
EXPECTED = {
    'TypeAdapter': 'DC(a=3)',
    'BaseModel field': 'DC(a=6)',
    'quoted InitVar + validate_call': 'DC(a=4)',
    'RootModel': 'DC(a=5)',
}


@pytest.mark.parametrize('scenario', list(SCENARIOS))
def test_stdlib_dataclass_string_initvar_annotation_fresh_process(scenario: str) -> None:
    code = textwrap.dedent(SCENARIOS[scenario]) + "\nimport sys\nprint('pydantic.dataclasses' in sys.modules)\n"
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0] == EXPECTED[scenario]


@pytest.mark.skipif(sys.version_info >= (3, 11), reason='InitVar only needs to be made callable before 3.11')
def test_initvar_patched_without_pydantic_dataclasses_import() -> None:
    code = textwrap.dedent("""
        import sys
        from dataclasses import InitVar
        from pydantic import BaseModel
        print(callable(InitVar[int]), 'pydantic.dataclasses' in sys.modules)
        import pydantic.dataclasses
        print(pydantic.dataclasses._call_initvar is InitVar.__call__)
    """)
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ['True', 'False', 'True']
