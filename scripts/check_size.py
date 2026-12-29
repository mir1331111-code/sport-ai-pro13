"""Enforce a physical line budget across tracked Python files, including tests."""
import os
import subprocess
from pathlib import Path

LIMIT = 1500


def check(root):
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=root)
    failed = False
    for entry in tracked.split(b"\0"):
        if not entry:
            continue
        name = os.fsdecode(entry)
        with (root / name).open("rb") as source:
            count = sum(1 for _ in source)
        if count > LIMIT:
            print(f"::error file={name}::{count} lines exceeds the {LIMIT} line limit")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(check(Path(__file__).resolve().parents[1]))
