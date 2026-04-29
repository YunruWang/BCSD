import argparse
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set


class SavedIndexProjectParser:
    """
    Parse a single BinaryCorp project directory into project-level intermediate data.

    The emitted records are meant for downstream preprocessing, so they preserve
    the original NetworkX CFG object and raw bytes in a pickle-friendly format.
    """

    OPT_ORDER: Sequence[str] = ("O3", "O0", "Os", "O1", "O2")

    DEFAULT_EXCLUDED_FUNCTIONS: Set[str] = {
        "_start",
        "deregister_tm_clones",
        "register_tm_clones",
        "__do_global_dtors_aux",
        "frame_dummy",
        "__libc_csu_init",
        "__libc_csu_fini",
        "__libc_start_main",
        "__libc_start_call_main",
        "__gmon_start__",
        "_dl_relocate_static_pie",
    }

    def __init__(
        self,
        project_dir: Path,
        exclude_runtime_functions: bool = True,
        extra_excluded_functions: Optional[Iterable[str]] = None,
        min_variants: int = 2,
    ) -> None:
        self.project_dir = Path(project_dir)
        self.saved_index_path = self.project_dir / "saved_index.pkl"
        self.exclude_runtime_functions = exclude_runtime_functions
        self.extra_excluded_functions = set(extra_excluded_functions or [])
        self.project_name = self.project_dir.name
        self._legacy_label_cache: Dict[int, List[str]] = {}
        if min_variants < 1:
            raise ValueError("min_variants must be at least 1")
        self.min_variants = min_variants

    def _load_pickle(self, path: Path) -> Any:
        with path.open("rb") as fh:
            return pickle.load(fh)

    def load_saved_index(self) -> Dict[str, Any]:
        if not self.saved_index_path.exists():
            raise FileNotFoundError(f"saved_index.pkl not found under {self.project_dir}")
        data = self._load_pickle(self.saved_index_path)
        if not isinstance(data, dict):
            raise TypeError("saved_index.pkl is expected to contain a dict")
        return data

    def should_keep_function(self, function_name: str) -> bool:
        if function_name in self.extra_excluded_functions:
            return False
        if self.exclude_runtime_functions and function_name in self.DEFAULT_EXCLUDED_FUNCTIONS:
            return False
        return True

    def build_sample_id(self, function_name: str, binary_name: Optional[str] = None) -> str:
        if binary_name:
            return f"{self.project_name}__{binary_name}__{function_name}"
        return f"{self.project_name}__{function_name}"

    def _parse_variant_record(
        self,
        function_name: str,
        label: str,
        variant: list,
        split: Optional[str] = None,
        binary_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if len(variant) != 5:
            raise ValueError(
                f"Unexpected variant format for {function_name} ({label}): expected len 5, got {len(variant)}"
            )

        addr, asm, raw_bytes, cfg_graph, _cfg_json = variant
        record: Dict[str, Any] = {
            "id": self.build_sample_id(function_name, binary_name=binary_name),
            "project": self.project_name,
            "binary": binary_name,
            "function": function_name,
            "opt": label,
            "addr": addr,
            "asm": list(asm),
            "raw_bytes": bytes(raw_bytes),
            "cfg_graph": cfg_graph,
        }
        if split is not None:
            record["split"] = split
        return record

    def _looks_like_legacy_saved_index(self, saved_index: Dict[str, Any]) -> bool:
        if not saved_index:
            return True
        first_value = next(iter(saved_index.values()))
        return isinstance(first_value, list)

    def _extract_variant_specs_from_filenames(self) -> List[tuple[str, str]]:
        specs: List[tuple[str, str]] = []
        for path in sorted(self.project_dir.glob("*_extract.pkl")):
            name = path.name
            if not name.endswith("_extract.pkl"):
                continue
            stem = name[: -len("_extract.pkl")]
            variant_part, sep, digest = stem.rpartition("-")
            if not sep or len(digest) != 32:
                continue

            prefix = f"{self.project_name}-"
            if variant_part.startswith(prefix):
                base_label = variant_part[len(prefix) :]
            else:
                base_label = variant_part
            specs.append((base_label, digest))
        return specs

    def _resolve_legacy_variant_labels(self, expected_count: int) -> List[str]:
        cached = self._legacy_label_cache.get(expected_count)
        if cached is not None:
            return cached

        specs = self._extract_variant_specs_from_filenames()
        if len(specs) == expected_count:
            base_counts = Counter(base_label for base_label, _digest in specs)
            labels: List[str] = []
            for base_label, digest in specs:
                if base_counts[base_label] == 1:
                    labels.append(base_label)
                else:
                    labels.append(f"{base_label}@{digest[:8]}")
            self._legacy_label_cache[expected_count] = labels
            return labels

        if expected_count == len(self.OPT_ORDER):
            labels = list(self.OPT_ORDER)
            self._legacy_label_cache[expected_count] = labels
            return labels

        raise ValueError(
            f"Unable to resolve labels for legacy saved_index in {self.project_dir}: "
            f"expected {expected_count} variants per function, found {len(specs)} extract pickles"
        )

    def _iter_legacy_records(
        self,
        saved_index: Dict[str, Any],
        split: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        for function_name, variants in saved_index.items():
            if not self.should_keep_function(function_name):
                continue
            if len(variants) < self.min_variants:
                continue
            variant_labels = self._resolve_legacy_variant_labels(len(variants))
            if len(variants) != len(variant_labels):
                raise ValueError(
                    f"Variant label count mismatch for {function_name} in {self.project_dir}: "
                    f"{len(variants)} variants vs {len(variant_labels)} labels"
                )
            for opt, variant in zip(variant_labels, variants):
                yield self._parse_variant_record(function_name, opt, variant, split=split)

    def _iter_multi_binary_records(
        self,
        saved_index: Dict[str, Any],
        split: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        for binary_name, functions in saved_index.items():
            if not isinstance(functions, dict):
                raise TypeError(
                    "Multi-binary saved_index.pkl is expected to map binary names to function dicts"
                )

            for function_name, variants_by_label in functions.items():
                if not self.should_keep_function(function_name):
                    continue
                if not isinstance(variants_by_label, dict):
                    raise TypeError(
                        f"Expected {binary_name}/{function_name} to map variant labels to variants"
                    )
                if len(variants_by_label) < self.min_variants:
                    continue

                for label, variant in sorted(variants_by_label.items()):
                    yield self._parse_variant_record(
                        function_name,
                        label,
                        variant,
                        split=split,
                        binary_name=binary_name,
                    )

    def iter_records(self, split: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        saved_index = self.load_saved_index()
        if self._looks_like_legacy_saved_index(saved_index):
            yield from self._iter_legacy_records(saved_index, split=split)
            return
        yield from self._iter_multi_binary_records(saved_index, split=split)

    def to_list(self, split: Optional[str] = None) -> List[Dict[str, Any]]:
        return list(self.iter_records(split=split))

    def build_project_payload(self, split: Optional[str] = None) -> Dict[str, Any]:
        return {
            "project": self.project_name,
            "project_dir": str(self.project_dir),
            "split": split,
            "records": self.to_list(split=split),
        }

    def dump_project_pickle(self, output_path: Path, split: Optional[str] = None) -> int:
        payload = self.build_project_payload(split=split)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return len(payload["records"])


class BinaryCorpParser:
    """
    Traverse a BinaryCorp root directory shaped like:

    binarycorp/
      train/
        <project>/
          saved_index.pkl
          *_extract.pkl
      test/
        <project>/
          saved_index.pkl
          *_extract.pkl
    """

    DEFAULT_SPLITS: Sequence[str] = ("train", "test")

    def __init__(
        self,
        binarycorp_dir: Path,
        splits: Optional[Iterable[str]] = None,
        exclude_runtime_functions: bool = True,
        extra_excluded_functions: Optional[Iterable[str]] = None,
        min_variants: int = 2,
    ) -> None:
        self.binarycorp_dir = Path(binarycorp_dir)
        self.splits = tuple(splits or self.DEFAULT_SPLITS)
        self.exclude_runtime_functions = exclude_runtime_functions
        self.extra_excluded_functions = set(extra_excluded_functions or [])
        self.min_variants = min_variants

    def iter_project_dirs(self) -> Iterator[tuple[str, Path]]:
        for split in self.splits:
            split_dir = self.binarycorp_dir / split
            if not split_dir.exists():
                continue
            for child in sorted(split_dir.iterdir()):
                if not child.is_dir():
                    continue
                if not (child / "saved_index.pkl").exists():
                    continue
                yield split, child

    def iter_project_parsers(self) -> Iterator[tuple[str, SavedIndexProjectParser]]:
        for split, project_dir in self.iter_project_dirs():
            yield split, SavedIndexProjectParser(
                project_dir=project_dir,
                exclude_runtime_functions=self.exclude_runtime_functions,
                extra_excluded_functions=self.extra_excluded_functions,
                min_variants=self.min_variants,
            )

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        for split, parser in self.iter_project_parsers():
            yield from parser.iter_records(split=split)

    def to_list(self) -> List[Dict[str, Any]]:
        return list(self.iter_records())

    def build_output_path(self, output_dir: Path, split: str, project_name: str) -> Path:
        return output_dir / split / f"{project_name}.pkl"

    def dump_projects(self, output_dir: Path) -> List[Dict[str, Any]]:
        summaries: List[Dict[str, Any]] = []
        output_dir = Path(output_dir)

        for split, parser in self.iter_project_parsers():
            output_path = self.build_output_path(output_dir, split, parser.project_name)
            record_count = parser.dump_project_pickle(output_path=output_path, split=split)
            summaries.append(
                {
                    "split": split,
                    "project": parser.project_name,
                    "output_path": output_path,
                    "record_count": record_count,
                }
            )

        return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dump BinaryCorp projects into project-level pickle payloads"
    )
    parser.add_argument(
        "--binarycorp-dir",
        type=Path,
        required=True,
        help="Root BinaryCorp directory containing train/ and test/ subdirectories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where per-project pickle payloads will be written",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Optional subset of splits to export. Defaults to train and test.",
    )
    parser.add_argument(
        "--include-runtime-functions",
        action="store_true",
        help="Keep BinaryCorp runtime/helper functions instead of filtering them out.",
    )
    parser.add_argument(
        "--extra-excluded-function",
        action="append",
        default=[],
        help="Function name to exclude. Can be provided multiple times.",
    )
    parser.add_argument(
        "--min-variants",
        type=int,
        default=2,
        help="Minimum number of variants a function must appear in to be exported.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parser = BinaryCorpParser(
        binarycorp_dir=args.binarycorp_dir,
        splits=args.splits,
        exclude_runtime_functions=not args.include_runtime_functions,
        extra_excluded_functions=args.extra_excluded_function,
        min_variants=args.min_variants,
    )
    summaries = parser.dump_projects(args.output_dir)

    total_projects = len(summaries)
    total_records = sum(item["record_count"] for item in summaries)
    print(
        f"Exported {total_projects} projects and {total_records} records to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
