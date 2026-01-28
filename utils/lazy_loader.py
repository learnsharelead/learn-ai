# optimization: Defer expensive module imports until they are first used.
# This avoids a long initial load time by only importing what's necessary.
import importlib

class LazyLoader:
    """
    A proxy class that lazily imports a module the first time an attribute is accessed.

    This is a performance optimization to speed up application startup. Instead of
    loading all modules at once, we defer the import until the module's functionality
    is actually requested.

    Usage:
        # Instead of: import my_heavy_module
        # Use: my_heavy_module = LazyLoader('my_heavy_module')

        # The import happens automatically on first attribute access:
        # my_heavy_module.some_function()
    """
    def __init__(self, module_name):
        self._module_name = module_name
        self._module = None

    def _load_module(self):
        """Loads the actual module if it hasn't been loaded yet."""
        if self._module is None:
            # The core of the lazy loading: import the module dynamically.
            self._module = importlib.import_module(self._module_name)

    def __getattr__(self, name):
        """
        Triggered on attribute access (e.g., module.function).
        Loads the module and then returns the requested attribute.
        """
        self._load_module()
        # After loading, delegate the attribute access to the real module.
        return getattr(self._module, name)
