from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from .base import BaseDatasetAdapter, BinarySample
from .benchmark import BenchmarkDatasetAdapter
from .project_dir import ProjectDirectoryAdapter


ADAPTER_REGISTRY = {
    "project_dir": ProjectDirectoryAdapter,
    "benchmark": BenchmarkDatasetAdapter,
}


def create_adapter(
    name: str,
    dataset_root: Path,
    split: Optional[str] = None,
    splits: Optional[Iterable[str]] = None,
    project_glob: str = "*",
    recursive: bool = True,
    variant_delimiter: str = "__",
    variant_regex: Optional[str] = None,
    benchmark_architectures: Optional[Iterable[str]] = None,
) -> BaseDatasetAdapter:
    if name == "project_dir":
        return ProjectDirectoryAdapter(
            dataset_root=dataset_root,
            split=split or "train",
            project_glob=project_glob,
            recursive=recursive,
            variant_delimiter=variant_delimiter,
            variant_regex=variant_regex,
        )

    if name == "benchmark":
        return BenchmarkDatasetAdapter(
            dataset_root=dataset_root,
            splits=splits,
            project_glob=project_glob,
            recursive=recursive,
            architectures=benchmark_architectures,
        )

    raise ValueError(f"Unsupported adapter: {name}")


__all__ = [
    "ADAPTER_REGISTRY",
    "BaseDatasetAdapter",
    "BenchmarkDatasetAdapter",
    "BinarySample",
    "ProjectDirectoryAdapter",
    "create_adapter",
]
