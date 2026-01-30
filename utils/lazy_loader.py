import importlib
import threading
from types import ModuleType

class LazyLoader(ModuleType):
    """
    A thread-safe LazyLoader that defers module import until an attribute is accessed.
    Inherits from ModuleType to maintain compatibility with tools expecting a module.
    """
    def __init__(self, name, package=None):
        self._module_name = name
        self._package = package
        self._module = None
        self._lock = threading.Lock()
        super().__init__(name)

    def _load(self):
        """Loads the actual module and updates this object's dictionary."""
        with self._lock:
            if self._module is None:
                # Import the target module, supporting relative imports
                module = importlib.import_module(self._module_name, self._package)
                self._module = module
                # Update this proxy's dictionary with the actual module's dictionary
                self.__dict__.update(module.__dict__)
        return self._module

    def __getattr__(self, item):
        """Triggered when an attribute is accessed for the first time."""
        if self._module is None:
            self._load()
        return getattr(self._module, item)

    def __dir__(self):
        """Allows for proper inspection of the module even when lazily loaded."""
        if self._module is None:
            self._load()
        return dir(self._module)
