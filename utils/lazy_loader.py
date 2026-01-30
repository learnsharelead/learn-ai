import importlib
import sys
from types import ModuleType
import threading

class LazyLoader(ModuleType):
    """
    A proxy object that only imports the target module when an attribute is accessed.
    This significantly improves the startup performance of applications
    with many large modules (like Streamlit apps).
    """
    def __init__(self, module_path):
        self._module_path = module_path
        self._module = None
        self._lock = threading.Lock()
        # Initialize as a ModuleType so it passes some type checks
        name = module_path.split('.')[-1]
        super().__init__(name)

    def _load(self):
        if self._module is None:
            with self._lock:
                if self._module is None:
                    # Import the module and store it
                    self._module = importlib.import_module(self._module_path)
        return self._module

    def __getattr__(self, name):
        # This is called for any attribute access (e.g., .show())
        return getattr(self._load(), name)

    def __dir__(self):
        # Helps with tab completion and inspection
        try:
            return dir(self._load())
        except Exception:
            return []

    def __repr__(self):
        return f"<LazyLoader for {self._module_path}>"
