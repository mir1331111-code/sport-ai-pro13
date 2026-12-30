"""Short-lived SQLite transactions for ledgers and reports."""
from contextlib import closing, contextmanager
import sqlite3


@contextmanager
def sqlite_session(path, *, rows=False, foreign_keys=False, **options):
    # Connection.__exit__ commits or rolls back, but does not close the handle.
    with closing(sqlite3.connect(path, **options)) as connection, connection:
        if rows:
            connection.row_factory = sqlite3.Row
        if foreign_keys:
            connection.execute("PRAGMA foreign_keys=ON")
        yield connection
