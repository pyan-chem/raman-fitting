from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from models import LoadedSpectrum, SpectrumType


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


def read_spectrum_table(
    path: str | Path, delimiter: str = "auto", *, nrows: int | None = None
) -> tuple[pd.DataFrame, str]:
    separator = detect_delimiter(path) if delimiter == "auto" else _normalize_delimiter(delimiter)
    frame = pd.read_csv(
        path,
        sep=separator,
        header=None,
        comment="#",
        engine="python",
        skip_blank_lines=True,
        nrows=nrows,
    )
    return frame, separator


def load_spectrum(
    path: str | Path,
    *,
    delimiter: str = "auto",
    x_column: int = 0,
    y_column: int = 1,
    sort_by_x: bool = True,
    spectrum_type: SpectrumType = "raman",
) -> LoadedSpectrum:
    file_path = Path(path)
    frame, _ = read_spectrum_table(file_path, delimiter)
    if not all(0 <= index < frame.shape[1] for index in (x_column, y_column)):
        raise ValueError("Choose X and Y columns that are present in the file.")
    if x_column == y_column:
        raise ValueError("Choose different columns for X and Y.")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(how="all")
    frame = frame.dropna(subset=[x_column, y_column])
    frame = frame.loc[np.isfinite(frame[x_column]) & np.isfinite(frame[y_column])]
    if frame.empty:
        raise ValueError("The selected columns contain no usable numeric pairs.")

    x = frame.iloc[:, x_column].to_numpy(dtype=float)
    y = frame.iloc[:, y_column].to_numpy(dtype=float)

    if sort_by_x:
        order = np.argsort(x)
        x = x[order]
        y = y[order]

    absorbance = None
    if spectrum_type == "ir_transmittance":
        if np.any(y <= 0):
            raise ValueError("IR percent transmittance must be greater than zero for absorbance conversion.")
        absorbance = 2.0 - np.log10(y)

    return LoadedSpectrum(
        source_path=file_path,
        frame=frame,
        x=x,
        y=y,
        delimiter=delimiter,
        x_column=x_column,
        y_column=y_column,
        spectrum_type=spectrum_type,
        absorbance_from_transmittance=absorbance,
    )

