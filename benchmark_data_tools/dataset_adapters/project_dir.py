from __future__ import annotations

from pathlib import Path
from typing import Iterator, List

try:
    from ..pair_saved_index import DEFAULT_VARIANT_DELIMITER, parse_binary_and_variant
except ImportError:
    from pair_saved_index import DEFAULT_VARIANT_DELIMITER, parse_binary_and_variant
from .base import BaseDatasetAdapter, BinarySample


class ProjectDirectoryAdapter(BaseDatasetAdapter):
    def __init__(
        self,
        dataset_root: Path,
        split: str = "train",
        project_glob: str = "*",
        recursive: bool = True,
        variant_delimiter: str = DEFAULT_VARIANT_DELIMITER,
        variant_regex: str | None = None,
    ) -> None:
        super().__init__(dataset_root)
        self.split = split
        self.project_glob = project_glob
        self.recursive = recursive
        self.variant_delimiter = variant_delimiter
        self.variant_regex = variant_regex

    def iter_project_groups(self) -> Iterator[tuple[str, str, List[BinarySample]]]:
        for project_dir in self._sorted_dirs(self.dataset_root, self.project_glob):
            binaries = self._sorted_files(project_dir, recursive=self.recursive)
            if not binaries:
                continue

            samples: List[BinarySample] = []
            for binary_path in binaries:
                binary_family, variant_label = parse_binary_and_variant(
                    binary_path.name,
                    variant_delimiter=self.variant_delimiter,
                    variant_regex=self.variant_regex,
                )
                samples.append(
                    BinarySample(
                        split=self.split,
                        project=project_dir.name,
                        binary_family=binary_family,
                        variant_label=variant_label,
                        binary_path=binary_path,
                        architecture=None,
                    )
                )
            yield self.split, project_dir.name, samples
