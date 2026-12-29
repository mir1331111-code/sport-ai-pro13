"""Download only pinned, checksum-verified model data. Run python -m model.assets."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

TAG = "weights-2026-12-29"
URL = f"https://github.com/mir1331111-code/sport-ai-pro13/releases/download/{TAG}"
DIGESTS = {name: digest for digest, name in (
    line.split() for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
)}


def load_bytes(name, cache=None):
    expected = DIGESTS[name]
    root = Path(cache or Path(__file__).resolve().parents[1] / ".model-cache") / TAG
    path = root / name
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    with urlopen(f"{URL}/{name}", timeout=20) as response:
        data = response.read(2_000_000)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    root.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=root, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return data


if __name__ == "__main__":
    for asset in DIGESTS:
        print(asset, len(load_bytes(asset)), "SHA-256 OK")
