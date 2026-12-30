from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from storage.sqlite_session import sqlite_session


class TransactionTests(unittest.TestCase):
    def test_commit_rollback_and_immediate_close(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.sqlite"
            with sqlite_session(path, foreign_keys=True) as first:
                self.assertEqual(first.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                first.execute("CREATE TABLE entries (id INTEGER PRIMARY KEY)")
                first.execute("INSERT INTO entries VALUES (1)")
            with self.assertRaises(sqlite3.ProgrammingError):
                first.execute("SELECT 1")
            with self.assertRaises(sqlite3.IntegrityError):
                with sqlite_session(path) as second:
                    second.execute("INSERT INTO entries VALUES (2)")
                    second.execute("INSERT INTO entries VALUES (1)")
            with self.assertRaises(sqlite3.ProgrammingError):
                second.execute("SELECT 1")
            with sqlite_session(path, rows=True) as third:
                self.assertEqual([r["id"] for r in third.execute("SELECT id FROM entries")], [1])
