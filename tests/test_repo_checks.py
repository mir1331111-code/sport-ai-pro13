import hashlib
import subprocess
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from model import assets
from scripts.check_size import check


class RepositoryChecks(unittest.TestCase):
    def test_size_boundary_including_unterminated_last_line(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            path = root / "new module.py"
            path.write_bytes(b"#\n" * 1500)
            subprocess.run(["git", "add", path.name], cwd=root, check=True)
            self.assertEqual(check(root), 0)
            path.write_bytes(path.read_bytes() + b"#")
            with patch("builtins.print") as report:
                self.assertEqual(check(root), 1)
                self.assertIn("1501", report.call_args.args[0])

    def test_model_cache_requires_pinned_bytes_and_rejects_corruption(self):
        expected = b'{"fixture":true}'
        name = "example.json"
        with TemporaryDirectory() as d, patch.dict(assets.DIGESTS, {name: hashlib.sha256(expected).hexdigest()}):
            with patch.object(assets, "urlopen", return_value=BytesIO(expected)) as fetch:
                self.assertEqual(assets.load_bytes(name, d), expected)
                self.assertEqual(assets.load_bytes(name, d), expected)
                fetch.assert_called_once()
            path = Path(d) / assets.TAG / name
            path.write_bytes(b"damaged cache")
            with patch.object(assets, "urlopen", return_value=BytesIO(b"invalid")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    assets.load_bytes(name, d)
            self.assertEqual(path.read_bytes(), b"damaged cache")
