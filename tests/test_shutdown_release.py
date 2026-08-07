"""Tests for the interpreter-shutdown release of per-class model structures (`_model_construction._ShutdownRelease`)."""

import subprocess
import sys
import textwrap

import pytest

from pydantic import BaseModel
from pydantic._internal import _model_construction


def test_release_is_noop_outside_of_finalization() -> None:
    class Model(BaseModel):
        x: int = 1

    release = _model_construction._shutdown_release
    assert release is not None
    # Simulate the finalizer being invoked while the interpreter is *not* shutting down
    # (e.g. the module being reloaded): nothing must be touched.
    release.__del__()

    assert Model(x=2).x == 2
    for name in _model_construction._RELEASED_AT_SHUTDOWN:
        assert name in Model.__dict__


@pytest.mark.skipif(not hasattr(sys, 'is_finalizing'), reason='requires sys.is_finalizing()')
def test_models_usable_until_module_teardown_and_clean_exit() -> None:
    code = textwrap.dedent(
        """
        import sys
        from pydantic import BaseModel

        class Inner(BaseModel):
            a: int = 1

        class Outer(BaseModel):
            inner: Inner
            b: str = 'x'

        class UsesModelsWhenDeleted:
            def __del__(self):
                # Runs during interpreter shutdown (when `__main__` is torn down): models must still work.
                sys.stdout.write(Outer(inner={'a': 1}, b='late').model_dump_json() + chr(10))

        holder = UsesModelsWhenDeleted()

        import atexit

        @atexit.register
        def _use_models_at_exit():
            sys.stdout.write(Outer.model_validate({'inner': {'a': 3}}).model_dump_json() + chr(10))
        """
    )
    result = subprocess.run([sys.executable, '-W', 'error', '-c', code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ''
    assert result.stdout.splitlines() == ['{"inner":{"a":3},"b":"x"}', '{"inner":{"a":1},"b":"late"}']
