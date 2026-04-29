import importlib
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List


OPT_PATTERN = re.compile(r"(?<![A-Za-z0-9])(O[0-3s])(?![A-Za-z0-9])", re.IGNORECASE)


def infer_opt_label(path: Path) -> str:
    match = OPT_PATTERN.search(str(path))
    if not match:
        return "unknown"
    opt = match.group(1)
    return "Os" if opt.lower() == "os" else opt.upper()


def collect_binary_files(path: Path) -> List[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            file_path
            for file_path in path.rglob("*")
            if file_path.is_file() and not file_path.is_symlink()
        )
    raise FileNotFoundError(f"No such binary input path: {path}")


def _load_bin2asm_dependencies():
    scripts_dir = Path(__file__).resolve().parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    bin2asm_module = importlib.import_module("bin2asm")
    r2pipe_module = importlib.import_module("r2pipe")
    return bin2asm_module, r2pipe_module


def _relative_binary_name(binary_path: Path, input_root: Path) -> str:
    try:
        return str(binary_path.relative_to(input_root))
    except ValueError:
        return binary_path.name


def _build_asm_text(
    asm_body: str,
    function_name: str,
    offset: int,
    binary_path: Path,
    input_root: Path,
) -> str:
    relative_binary = _relative_binary_name(binary_path, input_root)
    opt = infer_opt_label(binary_path)
    sample_id = f"{relative_binary}::{function_name}@{offset:016x}"
    metadata = [
        f" .name {function_name}",
        f" .funcname {function_name}",
        f" .offset {offset:016x}",
        f" .file {binary_path.name}",
        f" .source {relative_binary}",
        f" .opt {opt}",
        f" .sample_id {sample_id}",
    ]
    return "\n".join(metadata) + "\n" + asm_body


def extract_asm_corpus(
    binary_input: Path,
    asm_dir: Path,
    min_instructions: int = 10,
    clean: bool = True,
) -> Dict[str, int]:
    binary_input = Path(binary_input)
    asm_dir = Path(asm_dir)

    if clean and asm_dir.exists():
        shutil.rmtree(asm_dir)
    asm_dir.mkdir(parents=True, exist_ok=True)

    bin2asm_module, r2pipe_module = _load_bin2asm_dependencies()
    binary_files = collect_binary_files(binary_input)

    total_binaries = 0
    valid_binaries = 0
    total_functions = 0
    unique_outputs = set()

    for binary_path in binary_files:
        total_binaries += 1
        if not bin2asm_module.validEXE(binary_path):
            continue

        valid_binaries += 1
        r2 = r2pipe_module.open(str(binary_path))
        try:
            r2.cmd("aaaa")
            functions = r2.cmdj("aflj") or []
            for function in functions:
                r2.cmd(f's {function["offset"]}')
                asm_body = bin2asm_module.fn2asm(r2.cmdj("pdfj"), min_instructions)
                if not asm_body:
                    continue

                uid = bin2asm_module.sha3(asm_body)
                asm_text = _build_asm_text(
                    asm_body=asm_body,
                    function_name=function["name"],
                    offset=function["offset"],
                    binary_path=binary_path,
                    input_root=binary_input,
                )

                output_path = asm_dir / uid
                with output_path.open("w", encoding="utf-8") as fh:
                    fh.write(asm_text)

                unique_outputs.add(output_path.name)
                total_functions += 1
        finally:
            try:
                r2.quit()
            except Exception:
                pass

    return {
        "scanned_files": total_binaries,
        "valid_binaries": valid_binaries,
        "emitted_functions": total_functions,
        "unique_asm_files": len(unique_outputs),
    }
