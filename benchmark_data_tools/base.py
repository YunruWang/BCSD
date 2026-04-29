from collections import defaultdict
from pathlib import Path

from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection


class BinaryBase:
    def __init__(self, unstrip_path: str):
        self.unstrip_path = str(unstrip_path)
        path = Path(unstrip_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        self.addr2name = self.extract_addr2name(path)

    def get_func_name(self, name, functions):
        if name not in functions:
            return name

        suffix = 0
        while True:
            new_name = f"{name}_{suffix}"
            if new_name not in functions:
                return new_name
            suffix += 1

    def scan_section(self, functions, section):
        if not section or not isinstance(section, SymbolTableSection) or section["sh_entsize"] == 0:
            return

        for symbol in section.iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC":
                continue
            if symbol["st_shndx"] == "SHN_UNDEF":
                continue

            func_name = self.get_func_name(symbol.name, functions)
            if func_name not in functions:
                functions[func_name] = {}
            functions[func_name]["begin"] = symbol.entry["st_value"]

    def extract_addr2name(self, path: Path):
        functions = {}
        with path.open("rb") as stream:
            elf = ELFFile(stream)
            self.scan_section(functions, elf.get_section_by_name(".symtab"))
            self.scan_section(functions, elf.get_section_by_name(".dynsym"))

        addr2name = {func["begin"]: name for name, func in functions.items()}
        return defaultdict(lambda: -1, addr2name)
