from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple


@dataclass(frozen=True)
class BinarySample:
    split: str
    project: str
    binary_family: str
    variant_label: str
    binary_path: Path
    architecture: str | None = None


class BaseDatasetAdapter(ABC):
    def __init__(self, dataset_root: Path) -> None:
        self.dataset_root = Path(dataset_root)

    @abstractmethod
    def iter_project_groups(self) -> Iterator[Tuple[str, str, List[BinarySample]]]:
        raise NotImplementedError

    def _sorted_files(self, directory: Path, recursive: bool = True) -> List[Path]:
        iterator = directory.rglob("*") if recursive else directory.glob("*")
        return sorted(path for path in iterator if path.is_file() and not path.is_symlink())

    def _sorted_dirs(self, directory: Path, glob_pattern: str = "*") -> Sequence[Path]:
        return sorted(path for path in directory.glob(glob_pattern) if path.is_dir())
