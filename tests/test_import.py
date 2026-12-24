import unittest
import cgfd3d._cuda as core


class TestImport(unittest.TestCase):
    def test_extension_import_and_abi(self):
        self.assertEqual(core.ABI_VERSION, 1)


if __name__ == "__main__":
    unittest.main()
