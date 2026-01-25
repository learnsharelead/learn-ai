# ⚡ Bolt: Optimized Lazy Loader
# This utility prevents all modules from being loaded at startup.
# Instead, modules are loaded on-demand when they are first accessed.

import importlib

class LazyLoader:
    """
    A proxy class that dynamically loads a module the first time an
    attribute is accessed. This is a performance optimization to avoid
    loading all modules when the application starts.
    """
    def __init__(self, module_name):
        self._module_name = module_name
        self._module = None

    def __getattr__(self, name):
        if self._module is None:
            self._module = importlib.import_module(self._module_name)

        return getattr(self._module, name)
