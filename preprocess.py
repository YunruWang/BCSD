import argparse
import difflib
import json
import pickle
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

DEBUG_DIR = Path("debug")


class BasePreprocessor(ABC):
    model_name: str = "base"

    def validate_record(self, record: Dict[str, Any]) -> None:
        if "id" not in record:
            raise KeyError("Missing required field: id")
        if "opt" not in record:
            raise KeyError("Missing required field: opt")
        if "asm" not in record:
            raise KeyError("Missing required field: asm")

    def build_output_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_record(record)
        return {
            "id": record["id"],
            "opt": record["opt"],
            "asm": self.transform_asm(record),
        }

    def asm_as_lines(self, record: Dict[str, Any]) -> List[str]:
        asm = record["asm"]
        if isinstance(asm, list):
            return [str(line).rstrip("\n") for line in asm]
        if isinstance(asm, str):
            return asm.splitlines()
        raise TypeError(
            f"Unsupported asm type for sample {record.get('id', '<unknown>')}: {type(asm).__name__}"
        )

    @abstractmethod
    def transform_asm(self, record: Dict[str, Any]) -> Any:
        raise NotImplementedError


class CLAPPreprocessor(BasePreprocessor):
    model_name = "clap"

    BRANCH_TARGET_PATTERN = re.compile(r" (loc|locret|sub)_(\w+)")
    SELF_PATTERN = re.compile(r"\$\+(\w+)")

    def __init__(
        self,
        mismatch_log_path: Optional[Path] = None,
    ):
        self.mismatch_log_path = mismatch_log_path

    def _dump_cfg_asm_mismatch(
        self,
        record: Dict[str, Any],
        original_asm: Sequence[str],
        flattened_asm: Sequence[str],
    ) -> None:
        if self.mismatch_log_path is None:
            return

        diff_lines = list(
            difflib.unified_diff(
                original_asm,
                flattened_asm,
                fromfile="original.asm",
                tofile="cfg_flattened.asm",
                lineterm="",
            )
        )
        payload = {
            "id": record["id"],
            "opt": record["opt"],
            "original_instruction_count": len(original_asm),
            "cfg_instruction_count": len(flattened_asm),
            "original_asm": list(original_asm),
            "cfg_flattened_asm": list(flattened_asm),
            "diff": diff_lines,
        }
        with self.mismatch_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _build_instruction_layout(
        self,
        record: Dict[str, Any],
    ) -> Tuple[List[str], List[Optional[int]]]:
        cfg_graph = record.get("cfg_graph")
        if cfg_graph is None:
            raise KeyError(
                f"CLAP preprocessing requires cfg_graph in project payloads ({record['id']})"
            )

        flattened_asm: List[str] = []
        flattened_addrs: List[Optional[int]] = []
        disassembler = self._build_capstone()

        for block_start, attrs in sorted(cfg_graph.nodes(data=True), key=lambda item: item[0]):
            block_asm = [str(inst).rstrip("\n") for inst in attrs.get("asm", [])]

            block_addrs = self._disassemble_block_addrs(
                block_start=block_start,
                raw_block=attrs.get("raw"),
                expected_count=len(block_asm),
                disassembler=disassembler,
            )
            flattened_asm.extend(block_asm)
            flattened_addrs.extend(block_addrs)

        original_asm = self.asm_as_lines(record)
        if flattened_asm != original_asm:
            self._dump_cfg_asm_mismatch(record, original_asm, flattened_asm)

        return flattened_asm, flattened_addrs

    def _build_capstone(self):
        try:
            from capstone import CS_ARCH_X86, CS_MODE_64, Cs
        except ImportError:
            return None
        return Cs(CS_ARCH_X86, CS_MODE_64)

    def _disassemble_block_addrs(
        self,
        block_start: int,
        raw_block: Any,
        expected_count: int,
        disassembler: Any,
    ) -> List[Optional[int]]:
        if disassembler is None or raw_block is None:
            return [None] * expected_count

        raw_bytes = bytes(raw_block)
        addrs = [ins.address for ins in disassembler.disasm(raw_bytes, block_start)]
        if len(addrs) != expected_count:
            return [None] * expected_count
        return addrs

    def transform_asm(self, record: Dict[str, Any]) -> List[str]:
        asm_lines, instr_addrs = self._build_instruction_layout(record)
        addr_to_instr_index = {
            addr: idx + 1 for idx, addr in enumerate(instr_addrs) if addr is not None
        }

        rebased_lines: List[str] = []
        for idx, inst in enumerate(asm_lines):
            stripped_inst = inst.lstrip()
            current_addr = instr_addrs[idx]

            if stripped_inst.startswith("j"):
                for prefix, target_addr_hex in self.BRANCH_TARGET_PATTERN.findall(inst):
                    target_addr = int(target_addr_hex, 16)
                    target_idx = addr_to_instr_index.get(target_addr)
                    if target_idx is None:
                        continue
                    inst = inst.replace(
                        f" {prefix}_{target_addr_hex}",
                        f" INSTR{target_idx}",
                    )

                if current_addr is not None:
                    for offset_hex in self.SELF_PATTERN.findall(inst):
                        target_addr = current_addr + int(offset_hex, 16)
                        target_idx = addr_to_instr_index.get(target_addr)
                        if target_idx is None:
                            continue
                        inst = inst.replace(f"$+{offset_hex}", f"INSTR{target_idx}")

            rebased_lines.append(inst)

        return rebased_lines


class JTransPreprocessor(BasePreprocessor):
    model_name = "jtrans"

    REGISTER_SET = {
        "rax", "rbx", "rcx", "rdx", "esi", "edi", "rbp", "rsp",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    }
    SEGMENT_PREFIXES = ("cs:", "ss:", "fs:", "ds:", "es:", "gs:")
    TYPE_PREFIXES = (
        "ptr ",
        "offset ",
        "xmmword ",
        "dword ",
        "qword ",
        "word ",
        "byte ",
        "short ",
    )
    MAXLEN = 512

    def _is_register(self, value: str) -> bool:
        return value in self.REGISTER_SET

    def _is_pure_number(self, value: str) -> bool:
        return len(value) == 1 and value.isdigit()

    def _is_addr(self, value: str) -> bool:
        return len(value) >= 2 and value[0] == "[" and value[-1] == "]"

    def _is_hex_number(self, value: str) -> bool:
        if not value or value[-1] not in {"h", "H"}:
            return False
        for char in value[:-1]:
            if char.isdigit() or ("A" <= char <= "F") or ("a" <= char <= "f"):
                continue
            return False
        return True

    def _parse_operand(self, operator: str, location: int, operand: str) -> str:
        operand = operand.strip(" ")
        for prefix in self.TYPE_PREFIXES:
            operand = operand.replace(prefix, "")
        operand = operand.replace("-", "+")

        for seg in self.SEGMENT_PREFIXES:
            if operand.startswith(seg):
                return f"{seg[:2]}:xxx"

        if operator and operator[0] == "j" and not self._is_register(operand):
            if operand.startswith(("loc_", "locret_", "sub_")):
                return "hex_" + operand[operand.find("_") + 1 :]
            return "UNK_ADDR"

        if operand.startswith("loc_"):
            return "loc_xxx"
        if operand.startswith("off_"):
            return "off_xxx"
        if operand.startswith("unk_"):
            return "unk_xxx"
        if operand.startswith("locret"):
            return "locretxxx"
        if operand.startswith("sub_"):
            return "sub_xxx"
        if operand.startswith("arg_"):
            return "arg_xxx"
        if operand.startswith("def_"):
            return "def_xxx"
        if operand.startswith("var_"):
            return "var_xxx"
        if operand.startswith("(") and operand.endswith(")"):
            return "CONST"
        if operator == "lea" and location == 2:
            if not self._is_hex_number(operand) and not self._is_addr(operand):
                return "GLOBAL_VAR"
        if operator == "call" and location == 1 and len(operand) > 3:
            return "callfunc_xxx"
        if operator == "extrn":
            return "extrn_xxx"

        if self._is_hex_number(operand) or self._is_pure_number(operand):
            return "CONST"

        if self._is_addr(operand):
            params = operand[1:-1].split("+")
            for idx, param in enumerate(params):
                if self._is_hex_number(param) or self._is_pure_number(param):
                    params[idx] = "CONST"
                elif param.startswith("var_"):
                    params[idx] = "var_xxx"
                elif param.startswith("arg_"):
                    params[idx] = "arg_xxx"
                elif not self._is_register(param):
                    if "*" not in param:
                        params[idx] = "CONST_VAR"
            return "[" + "+".join(params) + "]"

        if not self._is_register(operand) and len(operand) > 4:
            return "CONST"
        return operand

    def _parse_asm(self, code: str) -> Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]:
        annotation = None
        operand = None
        operand1 = operand2 = operand3 = None

        if ";" in code:
            index = code.find(";")
            annotation = code[index + 1 :]
            code = code[:index]

        if " " in code:
            index = code.find(" ")
            operator = code[:index]
            operand = code[index + 1 :]
        else:
            operator = code

        if operand is not None:
            if "," in operand:
                parts = operand.split(",")
                if len(parts) == 2:
                    operand1, operand2 = parts[0], parts[1]
                else:
                    operand1, operand2, operand3 = parts[0], parts[1], parts[2]
            else:
                operand1 = operand

        if operand1 is not None:
            operand1 = self._parse_operand(operator, 1, operand1)
        if operand2 is not None:
            operand2 = self._parse_operand(operator, 2, operand2)
        if operand3 is not None:
            operand3 = self._parse_operand(operator, 3, operand3)
        return operator, operand1, operand2, operand3, annotation

    def _gen_funcstr(self, record: Dict[str, Any], convert_jump: bool = True) -> str:
        cfg = record.get("cfg_graph")
        if cfg is None:
            raise KeyError(
                f"JTrans preprocessing requires cfg_graph in project payloads ({record['id']})"
            )

        block_starts = sorted(cfg.nodes)
        code_tokens: List[str] = []
        block_to_token_offset: Dict[int, int] = {}

        for block_start in block_starts:
            block_to_token_offset[block_start] = len(code_tokens)
            asm_lines = cfg.nodes[block_start].get("asm", [])
            for code in asm_lines:
                operator, operand1, operand2, operand3, _annotation = self._parse_asm(str(code))
                code_tokens.append(operator)
                if operand1 is not None:
                    code_tokens.append(operand1)
                if operand2 is not None:
                    code_tokens.append(operand2)
                if operand3 is not None:
                    code_tokens.append(operand3)

        for index, token in enumerate(code_tokens):
            if token.startswith("hex_"):
                jump_addr = int(token[4:], base=16)
                jump_id = block_to_token_offset.get(jump_addr)
                if jump_id is not None:
                    if jump_id < self.MAXLEN:
                        code_tokens[index] = f"JUMP_ADDR_{jump_id}"
                    else:
                        code_tokens[index] = "JUMP_ADDR_EXCEEDED"
                else:
                    code_tokens[index] = "UNK_JUMP_ADDR"
                if not convert_jump:
                    code_tokens[index] = "CONST"

        return " ".join(code_tokens)

    def transform_asm(self, record: Dict[str, Any]) -> str:
        return self._gen_funcstr(record, convert_jump=True)


class NovaStudentPreprocessor(BasePreprocessor):
    model_name = "nova_student"

    def transform_asm(self, record: Dict[str, Any]) -> str:
        return "\n".join(self.asm_as_lines(record))


PREPROCESSOR_REGISTRY = {
    "clap": CLAPPreprocessor,
    "jtrans": JTransPreprocessor,
    "nova_student": NovaStudentPreprocessor,
}


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc


def load_project_payload(path: Path) -> Dict[str, Any]:
    try:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Unable to unpickle {path}. Missing dependency: {exc.name}"
        ) from exc

    if not isinstance(payload, dict):
        raise TypeError(f"Expected a dict payload in {path}, got {type(payload).__name__}")
    if "records" not in payload:
        raise KeyError(f"Missing 'records' in project payload {path}")
    if not isinstance(payload["records"], list):
        raise TypeError(f"'records' must be a list in project payload {path}")
    return payload


def iter_project_pickles(path: Path) -> Iterator[Path]:
    if path.is_dir():
        for project_path in sorted(path.rglob("*.pkl")):
            yield project_path
        return
    if path.suffix == ".pkl":
        yield path
        return
    raise ValueError(f"Unsupported input path for project payloads: {path}")


def iter_input_records(path: Path) -> Iterator[Dict[str, Any]]:
    if path.is_file() and path.suffix == ".jsonl":
        yield from iter_jsonl(path)
        return

    for project_path in iter_project_pickles(path):
        payload = load_project_payload(project_path)
        for record in payload["records"]:
            yield record


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def preprocess_path(
    input_path: Path,
    output_path: Path,
    preprocessor: BasePreprocessor,
) -> int:
    count = 0

    def rows() -> Iterator[Dict[str, Any]]:
        nonlocal count
        for record in iter_input_records(input_path):
            yield preprocessor.build_output_record(record)
            count += 1

    write_jsonl(output_path, rows())
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate model-specific JSONL files consumable by models.py"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Project payload directory, a single project .pkl, or an upstream JSONL file",
    )
    parser.add_argument(
        "--model",
        choices=sorted(PREPROCESSOR_REGISTRY.keys()),
        required=True,
        help="Which model-specific JSONL file to generate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output path. Defaults to <input_name>_<model>.jsonl",
    )
    return parser.parse_args()


def default_output_path(input_path: Path, model_name: str) -> Path:
    if input_path.is_dir():
        base_name = input_path.name
    else:
        base_name = input_path.stem
    return Path(f"{base_name}_{model_name}.jsonl")


def default_clap_mismatch_log_path(input_path: Path) -> Path:
    if input_path.is_dir():
        base_name = input_path.name
    else:
        base_name = input_path.stem
    return DEBUG_DIR / f"{base_name}_clap_cfg_asm_mismatches.jsonl"


def main() -> None:
    args = parse_args()
    if args.model == "clap":
        mismatch_log_path = default_clap_mismatch_log_path(args.input)
        mismatch_log_path.parent.mkdir(parents=True, exist_ok=True)
        mismatch_log_path.write_text("", encoding="utf-8")
        preprocessor = CLAPPreprocessor(
            mismatch_log_path=mismatch_log_path,
        )
    else:
        preprocessor = PREPROCESSOR_REGISTRY[args.model]()
    output_path = args.output or default_output_path(args.input, args.model)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = preprocess_path(
        input_path=args.input,
        output_path=output_path,
        preprocessor=preprocessor,
    )
    print(f"[{args.model}] wrote {count} samples to {output_path}")


if __name__ == "__main__":
    main()
