# utils/lazy_loader.py

import importlib
import logging

# Set up a logger for the lazy loader
logger = logging.getLogger(__name__)

class LazyLoader:
    """
    Dynamically loads a module the first time an attribute is accessed.
    This avoids upfront costs of importing heavy modules.
    """
    def __init__(self, module_name):
        """
        Initializes the LazyLoader with the name of the module to load.

        Args:
            module_name (str): The full path of the module to be lazy-loaded
                               (e.g., 'modules.data_preprocessing').
        """
        self._module_name = module_name
        self._module = None

    def __getattr__(self, name):
        """
        Overrides the default attribute access method. This method is called
        only when an attribute is not found in the usual places.

        It loads the module on the first attribute access and then proxies
        the attribute request to the loaded module.

        Args:
            name (str): The name of the attribute being accessed.

        Returns:
            The requested attribute from the loaded module.
        """
        if self._module is None:
            try:
                self._module = importlib.import_module(self._module_name)
                logger.info(f"Successfully lazy-loaded module: {self._module_name}")
            except ImportError as e:
                logger.error(f"Failed to import module {self._module_name}: {e}")
                # Raise the original ImportError to provide a clear error message
                # to the user or developer.
                raise

        # After the module is loaded, get the requested attribute from it.
        # This part runs for all subsequent attribute accesses as well.
        return getattr(self._module, name)
