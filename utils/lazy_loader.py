import importlib

class LazyLoader:
    """
    Dynamically loads a module when an attribute is first accessed.
    This is a performance optimization to speed up application startup.
    Instead of loading all modules upfront, we defer their import until
    they are actually needed.
    """
    def __init__(self, module_name):
        self._module_name = module_name
        self._module = None

    def __getattr__(self, name):
        if self._module is None:
            # The first time an attribute is accessed, we load the module.
            print(f"⚡ Bolt is lazy loading: {self._module_name}")
            self._module = importlib.import_module(self._module_name)

        # All subsequent attribute accesses are proxied to the loaded module.
        return getattr(self._module, name)
