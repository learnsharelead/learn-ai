# utils/lazy_loader.py

import importlib
import types

class LazyLoader(types.ModuleType):
    """
    Proxy object that defers the import of a module until its first attribute access.

    This is a performance optimization that can significantly speed up application startup
    by avoiding the upfront cost of importing dozens of modules. Instead of loading them all
    at once, we load them on-demand.

    Usage:
        module = lazy_load("my_heavy_module")
        module.some_function()  # a. "my_heavy_module" is imported here
                                # b. `some_function` is called
    """
    def __init__(self, module_name):
        super().__init__(module_name)
        self._module_name = module_name
        self._module = None

    def _load_module(self):
        """Loads the actual module when first needed."""
        if self._module is None:
            self._module = importlib.import_module(self._module_name)
        return self._module

    def __getattr__(self, name):
        """
        Intercept attribute access, load the module if needed, and proxy the access.

        This is the core of the lazy-loading mechanism. The first time an attribute
        like `module.my_function` is accessed, this method is called. It triggers
        the `_load_module()` method, then returns the requested attribute from the
        now-loaded module.
        """
        module = self._load_module()
        return getattr(module, name)

def lazy_load(module_name):
    """
    Factory function to create a LazyLoader instance for a given module name.

    Args:
        module_name (str): The full name of the module to lazy-load (e.g., "modules.data_preprocessing").

    Returns:
        LazyLoader: A proxy object for the specified module.
    """
    return LazyLoader(module_name)
