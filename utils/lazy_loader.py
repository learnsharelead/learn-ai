# Optimization:
# This module implements a lazy loader for Python modules.
# In a large Streamlit application like this one, importing all modules
# at startup can significantly increase the initial load time. Eager
# imports mean that even if a user only visits one page, the code for
# all pages is loaded, which is inefficient.
#
# The LazyLoader class acts as a proxy for a module. It only performs
# the actual import when an attribute of the module is accessed for the

# first time. This "just-in-time" loading defers the cost of importing,
# leading to a much faster startup time for the application.
#
# For example, instead of:
# from modules import introduction
# introduction.show()
#
# We can do:
# introduction = LazyLoader("modules.introduction")
# introduction.show()  # The import happens here
#
# This change means that the `introduction` module is only loaded when
# its `show()` function is called, not when the application starts.
# Applying this pattern to all modules can reduce startup times from
# seconds to milliseconds.

import importlib

class LazyLoader:
    """
    Lazily loads a module. The actual import is deferred until the first
    time an attribute of the module is accessed.
    """
    def __init__(self, module_name):
        self._module_name = module_name
        self._module = None

    def _load_module(self):
        """Loads the actual module."""
        if self._module is None:
            self._module = importlib.import_module(self._module_name)

    def __getattr__(self, name):
        """
        Loads the module when an attribute is accessed for the first time.
        """
        self._load_module()
        return getattr(self._module, name)
