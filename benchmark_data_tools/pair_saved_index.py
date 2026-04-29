import argparse
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple


DEFAULT_OPT_ORDER: Sequence[str] = ("O3", "O0", "Os", "O1", "O2")
OPT_PATTERN = re.compile(r"(?<![A-Za-z0-9])(O[0-3s])(?![A-Za-z0-9])", re.IGNORECASE)
EXTRACT_FILENAME_PATTERN = re.compile(
    r"^(?P<binary_name>.+)-(?P<digest>[0-9a-f]{32})_extract\.pkl$"
)
DEFAULT_VARIANT_DELIMITER = "__"
EXTRACT_METADATA_FILENAME = ".extract_metadata.jsonl"


def load_extract_metadata(project_dir: Path) -> Optional[Dict[str, Tuple[str, str]]]:
    metadata_path = project_dir / EXTRACT_METADATA_FILENAME
    if not metadata_path.exists():
        return None

    metadata: Dict[str, Tuple[str, str]] = {}
    with metadata_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON metadata at {metadata_path}:{line_no}") from exc

            extract_name = payload.get("extract_name")
            binary_family = payload.get("binary_family")
            variant_label = payload.get("variant_label")
            if not extract_name or not binary_family or not variant_label:
                raise ValueError(
                    f"Metadata row at {metadata_path}:{line_no} must contain "
                    "'extract_name', 'binary_family', and 'variant_label'"
                )
            metadata[str(extract_name)] = (str(binary_family), str(variant_label))

    return metadata
def recover_binary_name(path: Path) -> str:
    match = EXTRACT_FILENAME_PATTERN.match(path.name)
    if not match:
        raise ValueError(
            f"Unable to recover original binary name from extract pickle: {path.name}"
        )
    return match.group("binary_name")


def parse_binary_and_variant(
    binary_name: str,
    variant_delimiter: str = DEFAULT_VARIANT_DELIMITER,
    variant_regex: Optional[str] = None,
) -> Tuple[str, str]:
    if variant_regex:
        match = re.match(variant_regex, binary_name)
        if not match:
            raise ValueError(
                f"Binary name {binary_name!r} does not match variant regex {variant_regex!r}"
            )
        binary_key = match.groupdict().get("binary")
        variant_label = match.groupdict().get("variant")
        if not binary_key or not variant_label:
            raise ValueError(
                "Variant regex must expose named capture groups 'binary' and 'variant'"
            )
        return binary_key, variant_label

    if variant_delimiter and variant_delimiter in binary_name:
        binary_key, variant_label = binary_name.rsplit(variant_delimiter, 1)
        if binary_key and variant_label:
            return binary_key, variant_label

    match = OPT_PATTERN.search(binary_name)
    if match:
        variant_label = match.group(1)
        variant_label = "Os" if variant_label.lower() == "os" else variant_label.upper()
        binary_key = binary_name[: match.start()].rstrip("-_.")
        if binary_key:
            return binary_key, variant_label

    raise ValueError(
        "Unable to infer binary family and variant label from "
        f"{binary_name!r}. Use filenames like <binary>{variant_delimiter}<variant> "
        "or pass --variant-regex with named groups 'binary' and 'variant'."
    )


def collect_extract_pickles(
    project_dir: Path,
    variant_delimiter: str = DEFAULT_VARIANT_DELIMITER,
    variant_regex: Optional[str] = None,
) -> Dict[str, Dict[str, Path]]:
    binary_to_variants: Dict[str, Dict[str, Path]] = defaultdict(dict)
    metadata = load_extract_metadata(project_dir)

    if metadata is not None:
        for extract_name, (binary_key, variant_label) in sorted(metadata.items()):
            path = project_dir / extract_name
            if not path.exists():
                raise FileNotFoundError(
                    f"Metadata entry references missing extract pickle: {path}"
                )
            if variant_label in binary_to_variants[binary_key]:
                raise RuntimeError(
                    f"Duplicate variant label {variant_label!r} for binary {binary_key!r} "
                    f"in project {project_dir.name}"
                )
            binary_to_variants[binary_key][variant_label] = path
        return dict(binary_to_variants)

    for path in sorted(project_dir.glob("*_extract.pkl")):
        binary_name = recover_binary_name(path)
        binary_key, variant_label = parse_binary_and_variant(
            binary_name,
            variant_delimiter=variant_delimiter,
            variant_regex=variant_regex,
        )
        if variant_label in binary_to_variants[binary_key]:
            raise RuntimeError(
                f"Duplicate variant label {variant_label!r} for binary {binary_key!r} "
                f"in project {project_dir.name}"
            )
        binary_to_variants[binary_key][variant_label] = path
    return dict(binary_to_variants)


def build_saved_index(
    project_dir: Path,
    opt_order: Optional[Sequence[str]] = None,
    min_variants: int = 2,
    variant_delimiter: str = DEFAULT_VARIANT_DELIMITER,
    variant_regex: Optional[str] = None,
) -> Tuple[Path, Dict[str, Dict[str, Dict[str, list]]]]:
    if min_variants < 2:
        raise ValueError("min_variants must be at least 2")

    binary_to_variant_paths = collect_extract_pickles(
        project_dir,
        variant_delimiter=variant_delimiter,
        variant_regex=variant_regex,
    )

    saved_index: Dict[str, Dict[str, Dict[str, list]]] = {}
    for binary_key, variant_paths in sorted(binary_to_variant_paths.items()):
        loaded = {
            variant_label: pickle.load(path.open("rb"))
            for variant_label, path in sorted(variant_paths.items())
        }

        func_to_variants: Dict[str, Dict[str, list]] = defaultdict(dict)
        for variant_label, functions in loaded.items():
            for func_name, variant in functions.items():
                func_to_variants[func_name][variant_label] = variant

        kept_functions: Dict[str, Dict[str, list]] = {}
        for func_name, variants in sorted(func_to_variants.items()):
            if opt_order is not None:
                missing = [label for label in opt_order if label not in variants]
                if missing:
                    continue
                ordered_variants = {label: variants[label] for label in opt_order}
                kept_functions[func_name] = ordered_variants
                continue

            if len(variants) < min_variants:
                continue
            kept_functions[func_name] = {
                label: variants[label] for label in sorted(variants)
            }

        if kept_functions:
            saved_index[binary_key] = kept_functions

    output_path = project_dir / "saved_index.pkl"
    with output_path.open("wb") as fh:
        pickle.dump(saved_index, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return output_path, saved_index


def count_saved_index_functions(saved_index: Dict[str, Dict[str, Dict[str, list]]]) -> int:
    return sum(len(functions) for functions in saved_index.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pair per-variant *_extract.pkl files into saved_index.pkl"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument(
        "--opt-order",
        nargs="+",
        default=None,
        help="Optional legacy variant order. When set, functions must contain every listed label.",
    )
    parser.add_argument(
        "--min-variants",
        type=int,
        default=2,
        help="Minimum number of variants a function must appear in to be kept.",
    )
    parser.add_argument(
        "--variant-delimiter",
        type=str,
        default=DEFAULT_VARIANT_DELIMITER,
        help="Delimiter separating <binary> and <variant> in filenames, e.g. foo__gcc-O2.",
    )
    parser.add_argument(
        "--variant-regex",
        type=str,
        default=None,
        help="Optional regex with named groups 'binary' and 'variant' used instead of --variant-delimiter.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path, saved_index = build_saved_index(
        project_dir=args.project_dir,
        opt_order=tuple(args.opt_order) if args.opt_order is not None else None,
        min_variants=args.min_variants,
        variant_delimiter=args.variant_delimiter,
        variant_regex=args.variant_regex,
    )
    print(f"Saved {count_saved_index_functions(saved_index)} functions to {output_path}")


if __name__ == "__main__":
    main()
