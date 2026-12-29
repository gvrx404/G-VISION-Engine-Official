import tempfile
import unittest
from pathlib import Path

from verify_windows_player import imports, verify_static_msvc_runtime


def make_pe(import_name=None):
    pe_offset = 0x80
    optional = pe_offset + 4 + 20
    optional_size = 0xF0
    section_table = optional + optional_size
    raw_offset = 0x200
    data = bytearray(0x400)
    data[:2] = b"MZ"
    data[0x3C:0x40] = pe_offset.to_bytes(4, "little")
    data[pe_offset:pe_offset + 4] = b"PE\0\0"
    coff = pe_offset + 4
    data[coff + 2:coff + 4] = (1).to_bytes(2, "little")
    data[coff + 16:coff + 18] = optional_size.to_bytes(2, "little")
    data[optional:optional + 2] = (0x20B).to_bytes(2, "little")
    data[optional + 112 + 8:optional + 112 + 12] = (0x1000).to_bytes(4, "little")
    section = section_table
    data[section + 8:section + 12] = (0x200).to_bytes(4, "little")
    data[section + 12:section + 16] = (0x1000).to_bytes(4, "little")
    data[section + 16:section + 20] = (0x200).to_bytes(4, "little")
    data[section + 20:section + 24] = raw_offset.to_bytes(4, "little")
    if import_name:
        name_rva = 0x1028
        data[raw_offset + 12:raw_offset + 16] = name_rva.to_bytes(4, "little")
        data[raw_offset + 0x28:raw_offset + 0x28 + len(import_name) + 1] = import_name.encode() + b"\0"
    return bytes(data)


class WindowsPlayerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

    def inspect(self, contents):
        player = Path(self.temporary.name) / "gv-player.exe"
        player.write_bytes(contents)
        return player

    def test_reads_windows_platform_imports(self):
        path = self.inspect(make_pe("kernel32.dll"))
        self.assertEqual(imports(path), ["kernel32.dll"])
        self.assertEqual(verify_static_msvc_runtime(path), ["kernel32.dll"])

    def test_rejects_dynamic_msvc_runtime_and_ucrt_imports(self):
        for name in ("VCRUNTIME140.dll", "MSVCP140.dll", "api-ms-win-crt-runtime-l1-1-0.dll"):
            with self.subTest(name=name):
                path = self.inspect(make_pe(name))
                with self.assertRaisesRegex(ValueError, "dynamic MSVC runtime"):
                    verify_static_msvc_runtime(path)

    def test_rejects_malformed_pe_files(self):
        path = self.inspect(b"not a PE file")
        with self.assertRaisesRegex(ValueError, "not a Windows PE"):
            imports(path)


if __name__ == "__main__":
    unittest.main()
