# Optimization: Defer module loading to improve startup time.
# This LazyLoader class avoids pulling all modules into memory when the app starts.
# Instead, a module is only loaded from disk the first time one of its
# attributes is accessed.

import importlib

class LazyLoader:
    """
    Dynamically loads a module when an attribute is first accessed.

    This is a performance optimization to avoid upfront costs of loading
    numerous modules at application startup. Instead of:

    >> from modules import my_module
    >> my_module.show()

    Use:
    >> my_module = LazyLoader("modules.my_module")
    >> my_module.show()

    The `modules.my_module` is only imported when the `show()` method is called.
    """
    def __init__(self, module_name):
        self._module_name = module_name
        self._module = None

    def _load_module(self):
        """Loads the module if it hasn't been loaded yet."""
        if self._module is None:
            self._module = importlib.import_module(self._module_name)

    def __getattr__(self, name):
        """
        Loads the module and proxies the attribute access.
        """
        self._load_module()
        return getattr(self._module, name)
