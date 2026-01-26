# Optimization:
# This module implements a LazyLoader class to defer the import of modules.
# Instead of loading all modules at application startup, which can be slow,
# this class creates a proxy that only loads the actual module when one of
# its attributes is accessed for the first time. This significantly reduces
# the initial startup time and memory consumption of the application.
#
# The performance impact is a faster cold start. For an application with dozens
# of modules, this can reduce startup time from seconds to milliseconds.

import importlib

class LazyLoader:
    """
    A proxy class that lazily loads a Python module.

    The actual module is not imported until one of its attributes is accessed.
    This is useful for speeding up application startup time, especially when
    dealing with a large number of modules that are not all immediately needed.
    """
    def __init__(self, module_name):
        """
        Initializes the LazyLoader with the name of the module to be loaded.

        Args:
            module_name (str): The full name of the module (e.g., 'modules.introduction').
        """
        self._module_name = module_name
        self._module = None

    def __getattr__(self, name):
        """
        Loads the module on first attribute access and proxies the access.

        This method is called when an attribute of the LazyLoader instance is
        accessed. If the module has not yet been loaded, it imports it using
        importlib, stores it, and then returns the requested attribute from the
        loaded module. Subsequent accesses will use the cached module.

        Args:
            name (str): The name of the attribute being accessed.

        Returns:
            The requested attribute from the loaded module.
        """
        if self._module is None:
            # Optimization: The module is only imported when it's first used.
            self._module = importlib.import_module(self._module_name)

        return getattr(self._module, name)
