from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, List, Sequence, Tuple

from .base import BaseDatasetAdapter, BinarySample


class BenchmarkDatasetAdapter(BaseDatasetAdapter):
    DEFAULT_SPLITS: Sequence[str] = ("train", "test")
    DEFAULT_ARCHITECTURES: Sequence[str] = ("x86_64", "arm64", "mips64", "powerpc64")

    def __init__(
        self,
        dataset_root: Path,
        splits: Iterable[str] | None = None,
        project_glob: str = "*",
        recursive: bool = False,
        architectures: Iterable[str] | None = None,
    ) -> None:
        super().__init__(dataset_root)
        self.splits = tuple(splits or self.DEFAULT_SPLITS)
        self.project_glob = project_glob
        self.recursive = recursive
        self.architectures = tuple(sorted(architectures or self.DEFAULT_ARCHITECTURES, key=len, reverse=True))

    def _parse_binary_name(self, project_name: str, binary_name: str) -> Tuple[str, str, str]:
        prefix = f"{project_name}_"
        if not binary_name.startswith(prefix):
            raise ValueError(
                f"Benchmark binary {binary_name!r} must start with project prefix {prefix!r}"
            )

        remainder = binary_name[len(prefix) :]
        parts = remainder.split("_")
        if len(parts) < 5:
            raise ValueError(
                "Benchmark binary names must follow "
                "<project>_<compiler>_<opt>_<arch>_<obf>_<binaryname>"
            )

        compiler = parts[0]
        opt = parts[1]
        arch, arch_len = self._consume_arch(parts[2:])
        tail = parts[2 + arch_len :]
        if len(tail) < 2:
            raise ValueError(
                f"Unable to parse obfuscation and binary name from benchmark binary {binary_name!r}"
            )

        obf = tail[0]
        binary_family = "_".join(tail[1:])
        if not binary_family:
            raise ValueError(f"Missing binary family in benchmark binary {binary_name!r}")

        variant_label = "_".join((compiler, opt, arch, obf))
        return binary_family, variant_label, arch

    def _consume_arch(self, parts: Sequence[str]) -> Tuple[str, int]:
        joined = "_".join(parts)
        for arch in self.architectures:
            candidate = f"{arch}_"
            if joined.startswith(candidate):
                return arch, len(arch.split("_"))
            if joined == arch:
                return arch, len(arch.split("_"))
        raise ValueError(
            f"Unable to infer architecture from tokens {parts!r}. "
            f"Known architectures: {', '.join(self.architectures)}"
        )

    def iter_project_groups(self) -> Iterator[tuple[str, str, List[BinarySample]]]:
        for split in self.splits:
            split_dir = self.dataset_root / split
            if not split_dir.exists():
                continue

            for project_dir in self._sorted_dirs(split_dir, self.project_glob):
                binaries = self._sorted_files(project_dir, recursive=self.recursive)
                if not binaries:
                    continue

                samples: List[BinarySample] = []
                for binary_path in binaries:
                    binary_family, variant_label, arch = self._parse_binary_name(
                        project_name=project_dir.name,
                        binary_name=binary_path.name,
                    )
                    samples.append(
                        BinarySample(
                            split=split,
                            project=project_dir.name,
                            binary_family=binary_family,
                            variant_label=variant_label,
                            binary_path=binary_path,
                            architecture=arch,
                        )
                    )

                yield split, project_dir.name, samples
