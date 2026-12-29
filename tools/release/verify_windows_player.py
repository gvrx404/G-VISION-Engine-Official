"""Inspect a Windows Player PE image and reject dynamic MSVC CRT imports."""
import argparse
from pathlib import Path

MAX_SECTIONS = 96
MAX_IMPORTS = 8192
MAX_DLL_NAME_BYTES = 4096


def _read_uint(data, offset, width, field):
    end = offset + width
    if offset < 0 or end > len(data):
        raise ValueError(f"Truncated PE {field}")
    return int.from_bytes(data[offset:end], "little")


def _rva_offset(sections, rva, data_length):
    for virtual_address, span, raw_size, raw_offset in sections:
        if virtual_address <= rva < virtual_address + span:
            offset = raw_offset + rva - virtual_address
            if rva - virtual_address >= raw_size or offset >= data_length:
                raise ValueError("PE import points outside section data")
            return offset
    raise ValueError(f"PE import RVA {rva:#x} is not mapped")


def imports(path):
    data = Path(path).read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError("Player is not a Windows PE executable")
    pe_offset = _read_uint(data, 0x3C, 4, "header offset")
    if data[pe_offset:pe_offset + 4] != b"PE\0\0":
        raise ValueError("Player has an invalid PE signature")
    coff = pe_offset + 4
    section_count = _read_uint(data, coff + 2, 2, "section count")
    optional_size = _read_uint(data, coff + 16, 2, "optional header size")
    if section_count > MAX_SECTIONS:
        raise ValueError("Player PE has too many sections")
    optional = coff + 20
    magic = _read_uint(data, optional, 2, "optional header magic")
    if magic == 0x20B:
        directory_offset = 112
    elif magic == 0x10B:
        directory_offset = 96
    else:
        raise ValueError(f"Unsupported PE optional header {magic:#x}")
    if optional_size < directory_offset + 16 * 8:
        raise ValueError("Player PE optional header has no import directory")
    import_rva = _read_uint(data, optional + directory_offset + 8, 4, "import directory RVA")
    if import_rva == 0:
        return []

    section_table = optional + optional_size
    sections = []
    for index in range(section_count):
        header = section_table + index * 40
        virtual_size = _read_uint(data, header + 8, 4, "section virtual size")
        virtual_address = _read_uint(data, header + 12, 4, "section virtual address")
        raw_size = _read_uint(data, header + 16, 4, "section raw size")
        raw_offset = _read_uint(data, header + 20, 4, "section raw offset")
        sections.append((virtual_address, max(virtual_size, raw_size), raw_size, raw_offset))

    descriptor = _rva_offset(sections, import_rva, len(data))
    result = []
    for _ in range(MAX_IMPORTS):
        if descriptor + 20 > len(data):
            raise ValueError("Truncated PE import descriptor table")
        values = [_read_uint(data, descriptor + offset, 4, "import descriptor") for offset in range(0, 20, 4)]
        if not any(values):
            return result
        name_rva = values[3]
        if name_rva == 0:
            raise ValueError("PE import descriptor has no DLL name")
        name_offset = _rva_offset(sections, name_rva, len(data))
        terminator = data.find(b"\0", name_offset, min(len(data), name_offset + MAX_DLL_NAME_BYTES + 1))
        if terminator < 0:
            raise ValueError("PE import DLL name is missing a bounded terminator")
        try:
            result.append(data[name_offset:terminator].decode("ascii"))
        except UnicodeDecodeError as error:
            raise ValueError("PE import DLL name is not ASCII") from error
        descriptor += 20
    raise ValueError("Player PE import table exceeds the descriptor limit")


def verify_static_msvc_runtime(path):
    dlls = imports(path)
    dynamic = [name for name in dlls if name.lower().startswith(("msvcr", "msvcp", "vcruntime", "ucrtbase", "api-ms-win-crt-"))]
    if dynamic:
        raise ValueError("Player imports the dynamic MSVC runtime: " + ", ".join(dynamic))
    return dlls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path, help="Windows Player executable to inspect")
    args = parser.parse_args()
    try:
        dlls = verify_static_msvc_runtime(args.player)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Windows Player check failed: {error}\n")
    print("No dynamic MSVC CRT imports")
    print("Imported DLLs: " + ", ".join(sorted(dlls)))


if __name__ == "__main__":
    main()
