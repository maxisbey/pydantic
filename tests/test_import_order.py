"""Import-order guarantees of `import pydantic` that exist for performance reasons (see `pydantic/__init__.py`)."""

import subprocess
import sys


def test_uuid_is_loaded_before_the_pydantic_core_extension():
    # libuuid (loaded by `uuid`) uses thread-local storage; on glibc < 2.39 loading it *after* the pydantic-core
    # extension module leaves the process on glibc's slow TLS path (sourceware BZ 19924), so pydantic loads it first.
    code = (
        'import sys, pydantic\n'
        'modules = list(sys.modules)\n'
        "print(modules.index('uuid') < modules.index('pydantic_core._pydantic_core'))\n"
        "print('uuid' in vars(pydantic))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ['True', 'False']


def test_internal_subpackage_bound_after_bare_import():
    # `import pydantic` alone (no model, no submodule) leaves `pydantic._internal` importable as an attribute,
    # as it has always been (its submodules used to be imported eagerly by `pydantic.errors`).
    code = (
        'import sys, pydantic\n'
        "print(type(pydantic._internal).__name__, 'pydantic._internal' in sys.modules)\n"
        'from pydantic import ValidationError\n'
        'print(pydantic._internal.__name__)\n'
    )
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ['module', 'True', 'pydantic._internal']
