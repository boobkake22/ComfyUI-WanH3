"""Temporary replacements for the ComfyUI imports used by these CPU tests."""

import sys


def install_modules(case, replacements):
    # Restore only our stubs. Restoring all of sys.modules also discards
    # PyTorch's lazy imports and can register the same kernels twice.
    for key, stub in replacements.items():
        if key in sys.modules:
            case.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
        else:
            case.addCleanup(sys.modules.pop, key, None)
        sys.modules[key] = stub
