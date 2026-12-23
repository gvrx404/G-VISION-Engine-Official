import tempfile
import unittest
from pathlib import Path

from package import pack, verify


class PackageTests(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "game.exe"
            binary.write_bytes(b"executable")
            assets = root / "assets"
            assets.mkdir()
            (assets / "scene").write_bytes(b"scene")
            output = root / "release"
            pack(binary, assets, output, "1.0")
            self.assertEqual(verify(output)["version"], "1.0")
            (output / "assets" / "scene").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(output)

    def test_reject_existing_and_nested_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "game"
            binary.write_bytes(b"binary")
            assets = root / "assets"
            assets.mkdir()
            for output in (root, assets / "release"):
                with self.assertRaises(ValueError):
                    pack(binary, assets, output, "1")
