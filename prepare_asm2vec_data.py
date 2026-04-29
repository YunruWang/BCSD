import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("./asm2vec-pytorch"))
from asm2vec_binary_utils import _load_bin2asm_dependencies  # type: ignore

from function_corpus_adapters import VariantBinary, create_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Asm2Vec asm files with stable cross-variant IDs"
    )
    parser.add_argument(
        "--dataset-type",
        choices=["binarycorp-bin3m", "benchset"],
        required=True,
        help="Which raw binary layout to read",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--min-instructions",
        type=int,
        default=10,
        help="Ignore functions shorter than this during extraction",
    )
    parser.add_argument(
        "--limit-binaries",
        type=int,
        default=None,
        help="Optional cap on how many binaries to scan",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Append into an existing output directory instead of rebuilding it",
    )
    return parser.parse_args()


def sha3_text(data: str) -> str:
    return hashlib.sha3_256(data.encode("utf-8")).hexdigest()


def build_sample_id(sample: VariantBinary, function_name: str) -> str:
    return f"{sample.binary_key}::{function_name}"


def build_output_name(
    sample: VariantBinary,
    function_name: str,
    offset: int,
    variant_label: str,
) -> str:
    payload = "|".join(
        (
            sample.split,
            sample.relative_path,
            function_name,
            f"{offset:016x}",
            variant_label,
        )
    )
    return sha3_text(payload)


def build_asm_text(
    asm_body: str,
    sample: VariantBinary,
    function_name: str,
    offset: int,
) -> str:
    sample_id = build_sample_id(sample, function_name)
    metadata = [
        f" .name {function_name}",
        f" .funcname {function_name}",
        f" .offset {offset:016x}",
        f" .file {sample.binary_path.name}",
        f" .source {sample.relative_path}",
        f" .binary {sample.relative_path}",
        f" .binary_key {sample.binary_key}",
        f" .binary_family {sample.binary_family}",
        f" .project {sample.project or ''}",
        f" .split {sample.split}",
        f" .opt {sample.variant_label}",
        f" .opt_level {sample.opt_level}",
        f" .variant {sample.variant_label}",
        f" .sample_id {sample_id}",
    ]
    return "\n".join(metadata) + "\n" + asm_body


def main() -> None:
    args = parse_args()
    adapter = create_adapter(args.dataset_type, args.dataset_root)
    bin2asm_module, r2pipe_module = _load_bin2asm_dependencies()

    if not args.no_clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "scanned_binaries": 0,
        "valid_binaries": 0,
        "emitted_functions": 0,
        "written_files": 0,
    }

    for sample_index, sample in enumerate(adapter.iter_samples(args.split), start=1):
        if args.limit_binaries is not None and sample_index > args.limit_binaries:
            break

        stats["scanned_binaries"] += 1
        if not bin2asm_module.validEXE(sample.binary_path):
            continue

        stats["valid_binaries"] += 1
        r2 = r2pipe_module.open(str(sample.binary_path))
        try:
            r2.cmd("aaaa")
            functions = r2.cmdj("aflj") or []
            for function in functions:
                function_name = function.get("name") or "unknown_func"
                function_offset = int(function["offset"])
                r2.cmd(f"s {function_offset}")

                asm_body = bin2asm_module.fn2asm(
                    r2.cmdj("pdfj"),
                    args.min_instructions,
                )
                if not asm_body:
                    continue

                output_name = build_output_name(
                    sample=sample,
                    function_name=function_name,
                    offset=function_offset,
                    variant_label=sample.variant_label,
                )
                output_path = args.output_dir / output_name
                asm_text = build_asm_text(
                    asm_body=asm_body,
                    sample=sample,
                    function_name=function_name,
                    offset=function_offset,
                )
                with output_path.open("w", encoding="utf-8") as fh:
                    fh.write(asm_text)

                stats["emitted_functions"] += 1
                stats["written_files"] += 1
        finally:
            try:
                r2.quit()
            except Exception:
                pass

    print(
        f"Wrote {stats['written_files']} asm files from "
        f"{stats['valid_binaries']}/{stats['scanned_binaries']} binaries to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
