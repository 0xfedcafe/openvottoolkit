"""Tests for workspace related methods and classes."""

import logging
import os
import tempfile
import unittest
from vot import get_logger
from vot.workspace.storage import Cache, LocalStorage

from vot.workspace import Workspace, NullStorage

class TestStacks(unittest.TestCase):
    """Tests for workspace related methods."""

    def test_void_storage(self) -> None:
        """Test if void storage works."""

        storage = NullStorage()

        with storage.write("test.data") as handle:
            handle.write("test")

        self.assertIsNone(storage.read("test.data"))

    def test_local_storage(self) -> None:
        """Test if local storage works."""

        with tempfile.TemporaryDirectory() as testdir:
            storage = LocalStorage(testdir)

            with storage.write("test.txt") as handle:
                handle.write("Test")

            self.assertTrue(storage.isdocument("test.txt"))

        # TODO: more tests

    def test_local_storage_copy(self) -> None:
        """Test if local storage copies files into the storage root."""

        with tempfile.TemporaryDirectory() as testdir:
            source = os.path.join(testdir, "source.txt")
            with open(source, "w", encoding="utf-8") as handle:
                handle.write("Test")

            storage = LocalStorage(os.path.join(testdir, "storage"))
            storage.copy(source, os.path.join("nested", "copied.txt"))

            self.assertTrue(storage.isdocument(os.path.join("nested", "copied.txt")))
            self.assertTrue(os.path.isfile(source))

    def test_workspace_create(self) -> None:
        """Test if workspace creation works."""

        get_logger().setLevel(logging.WARN) # Disable progress bar

        default_config = dict(stack="tests/basic", registry=["./trackers.ini"])

        with tempfile.TemporaryDirectory() as testdir:
            Workspace.initialize(testdir, default_config, download=True)
            Workspace.load(testdir)

    def test_transformers_receive_workspace_cache(self) -> None:
        """The re-detection transformer gets its cache from the workspace storage."""
        from vot.workspace.storage import FilesystemStorage

        with tempfile.TemporaryDirectory() as testdir:
            with open(os.path.join(testdir, "stack.yaml"), "w") as handle:
                handle.write("title: Test\n"
                             "experiments:\n"
                             "  redetection:\n"
                             "    type: unsupervised\n"
                             "    transformers:\n"
                             "      - type: redetection\n"
                             "        length: 20\n")
            with open(os.path.join(testdir, "config.yaml"), "w") as handle:
                handle.write("stack: ./stack.yaml\nregistry: []\n")
            # One sequence, described by its metadata only; it is not read here.
            os.makedirs(os.path.join(testdir, "sequences", "one"))
            with open(os.path.join(testdir, "sequences", "list.txt"), "w") as handle:
                handle.write("one\n")
            with open(os.path.join(testdir, "sequences", "one", "sequence"), "w") as handle:
                handle.write("name=one\nfps=30\nformat=default\nchannels.color=color/%08d.jpg\n"
                             "length=2\nwidth=16\nheight=12\n")
            with open(os.path.join(testdir, "sequences", "one", "groundtruth.txt"), "w") as handle:
                handle.write("1,1,4,4\n2,2,4,4\n")

            workspace = Workspace.load(testdir)
            transformers = list(workspace.stack.experiments["redetection"].transformers)
            self.assertEqual(len(transformers), 1)
            cache = transformers[0]._cache
            assert isinstance(cache, FilesystemStorage)
            expected = os.path.join(os.path.realpath(testdir), "cache", "transformer")
            self.assertEqual(os.path.realpath(cache.directory()), expected)

    def test_cache(self) -> None:
        """Test if local storage cache works."""

        with tempfile.TemporaryDirectory() as testdir:

            cache = Cache(LocalStorage(testdir))

            self.assertFalse("test" in cache)

            cache["test"] = 1

            self.assertTrue("test" in cache)

            self.assertTrue(cache["test"] == 1)

            del cache["test"]

            self.assertRaises(KeyError, lambda: cache["test"])

    def test_evicted_item_stays_on_disk(self) -> None:
        """An item evicted from memory when the cache is full is read back from its file."""

        with tempfile.TemporaryDirectory() as testdir:

            cache = Cache(LocalStorage(testdir))
            cache["first"] = 1
            cache["second"] = 2

            self.assertEqual(cache.popitem(), ("first", 1))
            self.assertEqual(cache.currsize, 1)
            self.assertEqual(sorted(os.listdir(testdir)), ["first", "second"])
            self.assertEqual(cache["first"], 1)

    def test_cache_nested_key(self) -> None:
        """Test if persistent cache tuple keys are stored as relative paths."""

        with tempfile.TemporaryDirectory() as testdir:

            storage = LocalStorage(testdir)
            cache = Cache(storage)
            key = ("analysis", "experiment", "value")

            cache[key] = {"result": 1}

            self.assertTrue(storage.isdocument(os.path.join(*key)))
            self.assertEqual(Cache(storage)[key], {"result": 1})

    def test_cache_with_non_filesystem_storage(self) -> None:
        """Test if cache tuple keys do not require filesystem storage."""

        cache = Cache(NullStorage())
        key = ("analysis", "value")

        cache[key] = 1

        self.assertTrue(key in cache)
        self.assertEqual(cache[key], 1)

        del cache[key]

        self.assertFalse(key in cache)


class TestLocalStorageListing(unittest.TestCase):
    """Tests for ``LocalStorage.folders`` / ``LocalStorage.documents``: a missing root
    and an empty one both give an empty list."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_missing_root_lists_as_empty(self) -> None:
        """A storage whose root does not exist lists as empty instead of raising."""
        storage = LocalStorage(os.path.join(self.root, "does_not_exist"))
        self.assertFalse(os.path.exists(storage.base))
        self.assertEqual(storage.folders(), [])
        self.assertEqual(storage.documents(), [])

    def test_empty_root_lists_as_empty(self) -> None:
        """A storage whose root exists but is empty lists as empty."""
        storage = LocalStorage(self.root)
        self.assertTrue(os.path.isdir(storage.base))
        self.assertEqual(storage.folders(), [])
        self.assertEqual(storage.documents(), [])

    def test_folders_lists_only_subdirectories(self) -> None:
        """``folders`` returns subdirectory names and ignores files."""
        os.mkdir(os.path.join(self.root, "alpha"))
        os.mkdir(os.path.join(self.root, "beta"))
        with open(os.path.join(self.root, "note.txt"), "w") as fp:
            fp.write("x")

        storage = LocalStorage(self.root)
        self.assertEqual(sorted(storage.folders()), ["alpha", "beta"])

    def test_documents_lists_only_files(self) -> None:
        """``documents`` returns file names and ignores subdirectories."""
        os.mkdir(os.path.join(self.root, "alpha"))
        with open(os.path.join(self.root, "note.txt"), "w") as fp:
            fp.write("x")

        storage = LocalStorage(self.root)
        self.assertEqual(storage.documents(), ["note.txt"])

    def test_substorage_of_missing_subfolder_lists_as_empty(self) -> None:
        """A substorage pointing at a not-yet-created subfolder lists as empty.

        This is the fresh-workspace case: ``storage.substorage("results")`` before any
        evaluation has written results.
        """
        storage = LocalStorage(self.root).substorage("results")
        self.assertFalse(os.path.exists(storage.base))
        self.assertEqual(storage.folders(), [])
        self.assertEqual(storage.documents(), [])
