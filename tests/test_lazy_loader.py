import unittest
import sys
from utils.lazy_loader import LazyLoader

class TestLazyLoader(unittest.TestCase):
    def test_lazy_loading_mechanism(self):
        """
        Verify that modules are not imported during LazyLoader instantiation
        but are successfully imported when an attribute is accessed.
        """
        module_path = 'modules.introduction'

        # Ensure it's not already in sys.modules for a clean test
        # (Though in some test environments it might be, we'll check the internal state)
        if module_path in sys.modules:
            del sys.modules[module_path]

        loader = LazyLoader(module_path)

        # Internal state should be None initially
        self.assertIsNone(loader._module)
        self.assertNotIn(module_path, sys.modules)

        # Access an attribute should trigger load
        has_show = hasattr(loader, 'show')
        self.assertTrue(has_show)
        self.assertIsNotNone(loader._module)
        self.assertIn(module_path, sys.modules)

        # Verify it's the correct module
        import modules.introduction as real_intro
        self.assertEqual(loader._module, real_intro)
        self.assertEqual(loader.show, real_intro.show)

    def test_dir_delegation(self):
        """Verify that dir() on LazyLoader returns module contents."""
        loader = LazyLoader('modules.data_preprocessing')
        import modules.data_preprocessing as real_dp

        loader_dir = dir(loader)
        real_dir = dir(real_dp)

        # All items in real module should be in loader's dir
        for item in real_dir:
            self.assertIn(item, loader_dir)

    def test_repr(self):
        """Verify the repr string."""
        loader = LazyLoader('modules.neural_networks')
        self.assertEqual(repr(loader), "<LazyLoader for modules.neural_networks>")

if __name__ == '__main__':
    unittest.main()
