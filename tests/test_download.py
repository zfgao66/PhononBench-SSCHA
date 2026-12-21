"""Exercise a resumed transfer without network access."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import download


class RangeResponse(io.BytesIO):
    def __init__(self, content, lo, hi, total):
        super().__init__(content)
        self.status = 206
        self.headers = {
            "Content-Range": f"bytes {lo}-{hi}/{total}",
            "Content-Length": str(hi + 1 - lo),
        }
        self.url = "https://release-assets.githubusercontent.com/test"


class Transfers(unittest.TestCase):
    def test_resumption(self):
        data = b"0123456789abcdef" * 100
        digest = hashlib.sha256(data).hexdigest()
        item = {
            "name": "Demo.zip",
            "url": download.BASE + "Demo.zip",
            "sha256": digest,
            "bytes": len(data),
        }
        expected = []

        def respond(request, timeout):
            low, high = map(int, request.get_header("Range").split("=")[1].split("-"))
            expected.append(low)
            return RangeResponse(
                data[low : low + 70] if len(expected) == 1 else data[low : high + 1],
                low,
                high,
                len(data),
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(download, "urlopen", respond),
        ):
            folder = Path(d)
            part = folder / (".Demo.zip." + digest[:12] + ".part")
            part.write_bytes(data[:100])
            download.fetch(item, folder, False)
            self.assertEqual(expected, [100, 170])
            self.assertFalse(part.exists())
            self.assertEqual((folder / "Demo.zip").read_bytes(), data)
            download.fetch(item, folder, True)
            self.assertEqual(len(expected), 2)

    def test_wrong_range(self):
        item = {
            "name": "Demo.zip",
            "url": download.BASE + "Demo.zip",
            "sha256": "0" * 64,
            "bytes": 100,
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                download, "urlopen", return_value=RangeResponse(b"x", 2, 2, 100)
            ),
        ):
            with self.assertRaises(ValueError):
                download.fetch(item, Path(d), False)
            self.assertFalse((Path(d) / "Demo.zip").exists())


if __name__ == "__main__":
    unittest.main()
