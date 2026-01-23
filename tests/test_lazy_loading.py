import unittest
from utils.lazy_loader import lazy_load, MODULES

class TestLazyLoading(unittest.TestCase):

    def test_lazy_load_all_modules(self):
        """
        Tests that the lazy_load function can successfully import all modules.
        """
        for module_name in MODULES.keys():
            with self.subTest(module=module_name):
                try:
                    module = lazy_load(module_name)
                    self.assertIsNotNone(module)
                    self.assertTrue(hasattr(module, "show"))
                except ImportError:
                    self.fail(f"lazy_load() raised ImportError unexpectedly for module: {module_name}")

if __name__ == '__main__':
    unittest.main()
