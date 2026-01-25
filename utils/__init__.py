# utils/__init__.py

# Expose the lazy_load function for direct import from the utils package.
# This simplifies the import statement in app.py and other potential consumers.
# Instead of `from utils.lazy_loader import lazy_load`, we can now use `from utils import lazy_load`.
from .lazy_loader import lazy_load
