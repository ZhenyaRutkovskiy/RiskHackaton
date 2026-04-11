from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd


class DataProfiler:
    """Utility class for loading and profiling tabular files from `data/`."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        readme_name: str = "readme.txt",
        head_rows: int = 5,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.readme_name = readme_name
        self.head_rows = head_rows

    def _resolve_csv_path(self, file_name_or_path: str | Path) -> Path:
        path = Path(file_name_or_path)
        if not path.is_absolute():
            path = self.data_dir / path
        return path

    def _read_csv_auto(self, csv_path: Path) -> pd.DataFrame:
        return pd.read_csv(csv_path, sep=None, engine="python")

    def list_csv_files(self) -> list[str]:
        """Returns sorted list of CSV file names in `data_dir`."""
        if not self.data_dir.exists():
            return []
        return sorted(path.name for path in self.data_dir.glob("*.csv"))

    def load_csv(self, file_name_or_path: str | Path) -> pd.DataFrame:
        """Loads a CSV file by file name (inside data_dir) or absolute path."""
        csv_path = self._resolve_csv_path(file_name_or_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        return self._read_csv_auto(csv_path)

    def load_all_csv(self) -> dict[str, pd.DataFrame]:
        """Loads all CSV files from data_dir into {stem: dataframe}."""
        dataframes: dict[str, pd.DataFrame] = {}
        for file_name in self.list_csv_files():
            csv_path = self.data_dir / file_name
            dataframes[csv_path.stem] = self._read_csv_auto(csv_path)
        return dataframes

    def load_readme(self) -> str:
        """Loads `readme.txt` from data_dir. Returns empty string if missing."""
        readme_path = self.data_dir / self.readme_name
        if not readme_path.exists():
            return ""
        return readme_path.read_text(encoding="utf-8").strip()

    @staticmethod
    def get_info_dfs_v(*dfs: pd.DataFrame) -> str:
        """Returns `DataFrame.info()` output for one file as plain text."""
        buffer = StringIO()
        for df in dfs:
            df.info(buf=buffer, show_counts=True)
        return buffer.getvalue().strip()

    def get_info_text(self, file_name_or_path: str | Path) -> str:
        """Returns `DataFrame.info()` output for one file as plain text."""
        df = self.load_csv(file_name_or_path)
        buffer = StringIO()
        df.info(buf=buffer, show_counts=True)
        return buffer.getvalue().strip()

    def get_all_info_text(self) -> dict[str, str]:
        """Returns {file_name: info_text} for all CSV files."""
        info_map: dict[str, str] = {}
        for file_name in self.list_csv_files():
            info_map[file_name] = self.get_info_text(file_name)
        return info_map

    def get_shapes(self) -> dict[str, tuple[int, int]]:
        """Returns {file_name: (rows, cols)} for all CSV files."""
        shapes: dict[str, tuple[int, int]] = {}
        for file_name in self.list_csv_files():
            df = self.load_csv(file_name)
            shapes[file_name] = df.shape
        return shapes

    def get_head_markdown(self, file_name_or_path: str | Path, n: int | None = None) -> str:
        """Returns head(n) as markdown table."""
        rows = n if n is not None else self.head_rows
        df = self.load_csv(file_name_or_path)
        return df.head(rows).to_markdown(index=False)

    def get_missing_stats(self, file_name_or_path: str | Path) -> dict[str, dict[str, Any]]:
        """Returns null count and null ratio by column."""
        df = self.load_csv(file_name_or_path)
        total_rows = max(len(df), 1)
        result: dict[str, dict[str, Any]] = {}
        for col in df.columns:
            null_count = int(df[col].isna().sum())
            result[str(col)] = {
                "null_count": null_count,
                "null_ratio": round(null_count / total_rows, 6),
            }
        return result

    def build_context_text(
        self,
        include_readme: bool = True,
        include_info: bool = True,
        include_head: bool = True,
        include_missing: bool = False,
    ) -> str:
        """
        Aggregates dataset context into one prompt-ready text string.
        """
        parts: list[str] = []
        csv_files = self.list_csv_files()

        parts.append("Вот список всех таблиц:")
        parts.extend(f"- {name}" for name in csv_files)

        if include_readme:
            readme_text = self.load_readme()
            parts.append("\nВот README:")
            parts.append(readme_text if readme_text else "(readme.txt не найден)")

        if include_info:
            parts.append("\nВот описание каждого файла .info():")
            for file_name in csv_files:
                parts.append(f"\n[{file_name}]")
                parts.append(self.get_info_text(file_name))

        if include_head:
            parts.append(f"\nВот первые {self.head_rows} строк каждого файла:")
            for file_name in csv_files:
                parts.append(f"\n[{file_name}]")
                parts.append(self.get_head_markdown(file_name, n=self.head_rows))

        if include_missing:
            parts.append("\nВот статистика пропусков:")
            for file_name in csv_files:
                parts.append(f"\n[{file_name}]")
                missing = self.get_missing_stats(file_name)
                for column, stat in missing.items():
                    parts.append(
                        f"- {column}: null_count={stat['null_count']}, "
                        f"null_ratio={stat['null_ratio']}"
                    )

        return "\n".join(parts).strip()

    def profile_bundle(self) -> dict[str, Any]:
        """
        Returns one ready-to-use variable with all key profiling artifacts.
        """
        return {
            "csv_files": self.list_csv_files(),
            "readme": self.load_readme(),
            "info_by_file": self.get_all_info_text(),
            "shapes": self.get_shapes(),
            "context_text": self.build_context_text(),
        }

if __name__ == "__main__":
    data_profiler = DataProfiler(data_dir="../../data/")
    print(data_profiler.profile_bundle())
