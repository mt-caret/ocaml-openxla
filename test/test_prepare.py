"""Fast regression tests for the portability bugs found during the experiment."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).absolute().parent.parent / "tools"))
from prepare import relocate_vendor_links


class VendorRelocationTests(unittest.TestCase):
    def test_main_repo_link_survives_move(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            work = parent / "original"
            source = work / "xla"
            vendor = work / "vendor"
            source.mkdir(parents=True)
            vendor.mkdir()
            (source / "BUILD").write_text("source input\n")
            (vendor / "BUILD").symlink_to(source / "BUILD")
            (vendor / "bazel-external").symlink_to(work / "old-output-base")
            relocate_vendor_links(work)
            moved = parent / "moved"
            work.rename(moved)
            self.assertEqual((moved / "vendor/BUILD").read_text(), "source input\n")
            self.assertFalse(os.path.lexists(moved / "vendor/bazel-external"))

    def test_python_bytecode_cache_is_disposable(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / "vendor").mkdir()
            cache = work / "vendor/__pycache__"
            cache.symlink_to("/tmp/rules_python_pycache/example/__pycache__")
            relocate_vendor_links(work)
            self.assertFalse(cache.is_symlink())
            self.assertTrue(cache.is_dir())

    def test_unknown_absolute_link_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / "vendor").mkdir()
            (work / "vendor/input").symlink_to("/undeclared/source")
            with self.assertRaisesRegex(SystemExit, "Non-portable vendor link"):
                relocate_vendor_links(work)


if __name__ == "__main__":
    unittest.main()
