import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set

try:
    from .dataset_adapters import ADAPTER_REGISTRY, BinarySample, create_adapter
    from .pair_saved_index import (
        DEFAULT_VARIANT_DELIMITER,
        EXTRACT_METADATA_FILENAME,
        build_saved_index,
        count_saved_index_functions,
    )
except ImportError:
    from dataset_adapters import ADAPTER_REGISTRY, BinarySample, create_adapter
    from pair_saved_index import (
        DEFAULT_VARIANT_DELIMITER,
        EXTRACT_METADATA_FILENAME,
        build_saved_index,
        count_saved_index_functions,
    )


def strip_binary(binary_path: Path, stripped_path: Path, strip_tool: str) -> None:
    stripped_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [strip_tool, "-s", str(binary_path), "-o", str(stripped_path)]
    subprocess.run(cmd, check=True)


def write_ida_config(config_path: Path, unstrip_path: Path, output_path: Path) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "unstrip_path": str(unstrip_path),
                "output_path": str(output_path),
            },
            fh,
        )


def run_ida_extract(
    ida_path: str,
    ida_script: Path,
    stripped_binary: Path,
    idb_path: Path,
    log_path: Path,
    config_path: Path,
) -> None:
    idb_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ida_path,
        f"-L{log_path}",
        "-c",
        "-A",
        f"-S{ida_script} {config_path}",
        f"-o{idb_path}",
        str(stripped_binary),
    ]
    subprocess.run(cmd, check=True)


def process_binary(
    sample: BinarySample,
    project_output_dir: Path,
    ida_path: str,
    ida_script: Path,
    strip_tool: str,
    keep_stripped: bool,
    skip_strip_architectures: Set[str],
) -> Dict[str, str]:
    binary_path = sample.binary_path
    digest = hashlib.md5(str(binary_path).encode("utf-8")).hexdigest()
    extract_name = f"{binary_path.name}-{digest}_extract.pkl"
    extract_path = project_output_dir / extract_name
    row = {
        "extract_name": extract_name,
        "extract_path": str(extract_path),
        "binary_family": sample.binary_family,
        "variant_label": sample.variant_label,
        "source_binary": binary_path.name,
        "source_path": str(binary_path),
    }

    if extract_path.exists():
        print(f"Skipping existing extract {extract_name}")
        return row

    temp_dir = project_output_dir / ".work"
    stripped_path = temp_dir / "strip" / f"{binary_path.name}-{digest}.strip"
    config_path = temp_dir / "config" / f"{binary_path.name}-{digest}.json"
    idb_path = temp_dir / "idb" / f"{binary_path.name}-{digest}.idb"
    log_path = temp_dir / "log" / f"{binary_path.name}-{digest}.log"

    ida_input_path = binary_path
    if sample.architecture in skip_strip_architectures:
        print(
            f"Skipping strip for {binary_path.name} "
            f"(architecture {sample.architecture})"
        )
    else:
        try:
            strip_binary(binary_path, stripped_path, strip_tool=strip_tool)
            ida_input_path = stripped_path
        except subprocess.CalledProcessError as exc:
            if stripped_path.exists():
                stripped_path.unlink()
            print(
                f"Warning: strip failed for {binary_path.name}; "
                f"falling back to the original binary. {exc}"
            )

    write_ida_config(config_path, unstrip_path=binary_path, output_path=extract_path)
    run_ida_extract(
        ida_path=ida_path,
        ida_script=ida_script,
        stripped_binary=ida_input_path,
        idb_path=idb_path,
        log_path=log_path,
        config_path=config_path,
    )

    if ida_input_path == stripped_path and not keep_stripped and stripped_path.exists():
        stripped_path.unlink()
    return row


def write_extract_metadata(project_output_dir: Path, rows: List[Dict[str, str]]) -> Path:
    metadata_path = project_output_dir / EXTRACT_METADATA_FILENAME
    with metadata_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metadata_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build benchmark-ready saved_index.pkl files from project-organized binaries"
    )
    parser.add_argument(
        "--binary-root",
        type=Path,
        required=True,
        help="Dataset root consumed by the selected adapter",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default="project_dir",
        choices=sorted(ADAPTER_REGISTRY.keys()),
        help="Dataset adapter used to interpret --binary-root",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Root output directory. Results will be written under <output-root>/<split>/<project>/",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split label for the project_dir adapter. Defaults to train there.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Optional split filter for adapters that discover multiple splits, e.g. benchmark.",
    )
    parser.add_argument(
        "--ida-path",
        type=str,
        required=True,
        help="Path to idat64 / idat",
    )
    parser.add_argument(
        "--strip-tool",
        type=str,
        default="strip",
        help="strip executable to use before IDA extraction",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="How many binaries to extract in parallel",
    )
    parser.add_argument(
        "--project-glob",
        type=str,
        default="*",
        help="Optional glob for selecting project directories under --binary-root",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="Only scan direct children when the adapter supports recursive traversal",
    )
    parser.add_argument(
        "--keep-stripped",
        action="store_true",
        help="Keep temporary stripped binaries under .work/strip/",
    )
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
    parser.add_argument(
        "--benchmark-architectures",
        nargs="+",
        default=None,
        help="Known architecture labels for the benchmark adapter, e.g. x86_64 arm64 mips64 powerpc64.",
    )
    parser.add_argument(
        "--skip-strip-architectures",
        nargs="+",
        default=("arm64", "mips64", "powerpc64"),
        help=(
            "Architectures that should bypass strip and be passed directly to IDA. "
            "Defaults to arm64 mips64 powerpc64."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ida_script = Path(__file__).resolve().parent / "ida_extract.py"
    adapter = create_adapter(
        name=args.adapter,
        dataset_root=args.binary_root,
        split=args.split,
        splits=args.splits,
        project_glob=args.project_glob,
        recursive=(not args.non_recursive) if args.adapter == "project_dir" else False,
        variant_delimiter=args.variant_delimiter,
        variant_regex=args.variant_regex,
        benchmark_architectures=args.benchmark_architectures,
    )

    total_projects = 0
    total_binaries = 0
    total_functions = 0
    skip_strip_architectures = set(args.skip_strip_architectures)

    seen_projects = 0
    for split, project_name, samples in adapter.iter_project_groups():
        if not samples:
            continue

        seen_projects += 1
        total_projects += 1
        total_binaries += len(samples)

        project_output_dir = args.output_root / split / project_name
        project_output_dir.mkdir(parents=True, exist_ok=True)

        futures = []
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            for sample in samples:
                futures.append(
                    executor.submit(
                        process_binary,
                        sample=sample,
                        project_output_dir=project_output_dir,
                        ida_path=args.ida_path,
                        ida_script=ida_script,
                        strip_tool=args.strip_tool,
                        keep_stripped=args.keep_stripped,
                        skip_strip_architectures=skip_strip_architectures,
                    )
                )

            extraction_rows: List[Dict[str, str]] = []
            for future in as_completed(futures):
                row = future.result()
                extraction_rows.append(row)
                print(f"Extracted {row['extract_name']}")

        write_extract_metadata(project_output_dir, extraction_rows)

        saved_index_path, saved_index = build_saved_index(
            project_dir=project_output_dir,
            opt_order=tuple(args.opt_order) if args.opt_order is not None else None,
            min_variants=args.min_variants,
            variant_delimiter=args.variant_delimiter,
            variant_regex=args.variant_regex,
        )
        function_count = count_saved_index_functions(saved_index)
        total_functions += function_count
        print(
            f"Built {saved_index_path} with {function_count} paired functions "
            f"from {len(samples)} binaries"
        )

    if seen_projects == 0:
        raise RuntimeError(f"No projects with binaries were found under {args.binary_root}")

    print(
        f"Done. Processed {total_projects} projects, {total_binaries} binaries, "
        f"and wrote {total_functions} paired functions under {args.output_root}"
    )


if __name__ == "__main__":
    main()
