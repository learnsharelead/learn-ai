# tests/test_lazy_loader.py

import unittest
import sys
from utils.lazy_loader import LazyLoader

class TestLazyLoader(unittest.TestCase):
    """Unit tests for the LazyLoader class."""

    def setUp(self):
        """
        Set up the test environment. This method is called before each test.
        It ensures that the dummy module is not in sys.modules, providing
        a clean slate for each test case.
        """
        # Remove the dummy module from sys.modules if it was loaded by a previous test
        if 'tests.dummy_module' in sys.modules:
            del sys.modules['tests.dummy_module']

    def test_module_is_not_loaded_on_instantiation(self):
        """
        Verify that the module is not actually imported when the LazyLoader
        is instantiated. This is the core 'lazy' behavior.
        """
        # Instantiate the LazyLoader for our dummy module
        _ = LazyLoader('tests.dummy_module')
        # Assert that the module has not been added to sys.modules yet
        self.assertNotIn('tests.dummy_module', sys.modules,
                          "Module should not be loaded on LazyLoader instantiation.")

    def test_module_is_loaded_on_attribute_access(self):
        """
        Verify that accessing an attribute on the LazyLoader instance
        triggers the actual import of the module.
        """
        # Instantiate the loader
        dummy = LazyLoader('tests.dummy_module')
        # Access an attribute, which should trigger the import
        _ = dummy.DUMMY_VARIABLE
        # Assert that the module is now present in sys.modules
        self.assertIn('tests.dummy_module', sys.modules,
                      "Module should be loaded upon first attribute access.")

    def test_attribute_access_works_correctly(self):
        """
        Verify that the attributes of the lazy-loaded module are correctly
        returned when accessed through the LazyLoader instance.
        """
        dummy = LazyLoader('tests.dummy_module')

        # Test variable access
        self.assertEqual(dummy.DUMMY_VARIABLE, "dummy_value",
                         "Incorrect variable value returned from lazy-loaded module.")

        # Test function access and execution
        self.assertEqual(dummy.dummy_function(), "dummy_function_result",
                         "Incorrect result from function call on lazy-loaded module.")

    def test_import_error_on_nonexistent_module(self):
        """
        Verify that an ImportError is raised if the lazy-loaded module
        does not exist when an attribute is accessed.
        """
        nonexistent_loader = LazyLoader('nonexistent_module')

        # Use assertRaises as a context manager to check for the expected exception
        with self.assertRaises(ImportError,
                               msg="ImportError should be raised for a nonexistent module."):
            # This access should trigger the import and raise the error
            _ = nonexistent_loader.some_attribute

if __name__ == '__main__':
    unittest.main()
