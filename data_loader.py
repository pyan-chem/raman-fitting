from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from models import LoadedSpectrum


_DELIMITER_MAP = {
    "auto": None,
    "comma": ",",
    "tab": "\t",
    "semicolon": ";",
    "space": r"\s+",
}


def _read_sample_text(path: Path, max_lines: int = 25) -> str:
    lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for _ in range(max_lines):
            line = handle.readline()
            if not line:
                break
            if line.strip():
                lines.append(line)
    return "".join(lines)


def detect_delimiter(path: str | Path) -> str:
    file_path = Path(path)
    sample = _read_sample_text(file_path)
    if not sample:
        return r"\s+"

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", "\t", ";", " "])
        delimiter = dialect.delimiter
        return r"\s+" if delimiter == " " else delimiter
    except csv.Error:
        return r"\s+"


def _normalize_delimiter(delimiter: str | None) -> str:
    if delimiter is None:
        return r"\s+"
    normalized = delimiter.strip().lower()
    return _DELIMITER_MAP.get(normalized, delimiter)


def load_spectrum(
    path: str | Path,
    *,
    delimiter: str = "auto",
    x_column: int = 0,
    y_column: int = 1,
    sort_by_x: bool = True,
) -> LoadedSpectrum:
    file_path = Path(path)
    if delimiter == "auto":
        separator = detect_delimiter(file_path)
        delimiter_used = "auto"
    else:
        separator = _normalize_delimiter(delimiter)
        delimiter_used = delimiter

    frame = pd.read_csv(
        file_path,
        sep=separator,
        header=None,
        comment="#",
        engine="python",
        skip_blank_lines=True,
    )

    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(how="all")
    frame = frame.dropna(subset=[x_column, y_column])

    x = frame.iloc[:, x_column].to_numpy(dtype=float)
    y = frame.iloc[:, y_column].to_numpy(dtype=float)

    if sort_by_x:
        order = np.argsort(x)
        x = x[order]
        y = y[order]

    return LoadedSpectrum(
        source_path=file_path,
        frame=frame,
        x=x,
        y=y,
        delimiter=delimiter_used,
        x_column=x_column,
        y_column=y_column,
    )

