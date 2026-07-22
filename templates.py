from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from models import PeakGuess, PeakShape, PeakTemplate


@dataclass(slots=True)
class PeakTemplateParseResult:
    template: PeakTemplate
    warnings: list[str]


class PeakTemplateParseError(ValueError):
    pass


_ALLOWED_SHAPES: set[str] = {"gaussian", "lorentzian", "pseudovoigt"}


def _unique_name(existing_names: set[str], base_name: str) -> str:
    candidate = base_name
    counter = 2
    while candidate in existing_names:
        candidate = f"{base_name} ({counter})"
        counter += 1
    return candidate


def unique_template_name(existing_names: set[str], base_name: str) -> str:
    return _unique_name(existing_names, base_name)


def _get_column_lookup(frame: pd.DataFrame) -> dict[str, str]:
    return {column.lower(): column for column in frame.columns}


def _lookup_column(lookup: dict[str, str], *names: str) -> str | None:
    for name in names:
        column = lookup.get(name.lower())
        if column is not None:
            return column
    return None


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value)


def _parse_float(value: object, row_number: int, field_name: str) -> float:
    if _is_missing(value):
        raise PeakTemplateParseError(f"Row {row_number}: missing required '{field_name}' value.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise PeakTemplateParseError(f"Row {row_number}: invalid '{field_name}' value {value!r}.") from exc


def _parse_bool(value: object, default: bool = False) -> bool:
    if _is_missing(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    return default


def _parse_name(value: object, row_number: int) -> tuple[str, bool]:
    if _is_missing(value):
        return f"Peak {row_number}", False
    text = str(value).strip()
    if not text:
        return f"Peak {row_number}", False
    return text, True


def _parse_shape(value: object, row_number: int, warnings: list[str]) -> PeakShape:
    if _is_missing(value):
        warnings.append(f"Row {row_number}: missing shape, defaulted to gaussian.")
        return "gaussian"
    text = str(value).strip().lower()
    if text not in _ALLOWED_SHAPES:
        warnings.append(f"Row {row_number}: invalid shape {value!r}, defaulted to gaussian.")
        return "gaussian"
    return text  # type: ignore[return-value]


def _default_l_ratio(shape: PeakShape) -> float:
    return 0.5 if shape == "pseudovoigt" else 0.0


def parse_peak_template_csv(file_path: str | Path) -> PeakTemplateParseResult:
    path = Path(file_path)
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise PeakTemplateParseError(f"Could not parse {path.name}: {exc}") from exc

    if frame.empty:
        raise PeakTemplateParseError(f"{path.name} does not contain any peak rows.")

    lookup = _get_column_lookup(frame)
    shape_column = _lookup_column(lookup, "shape")
    name_column = _lookup_column(lookup, "name")
    center_column = _lookup_column(lookup, "center")
    amplitude_column = _lookup_column(lookup, "amplitude")
    width_column = _lookup_column(lookup, "width")
    l_ratio_column = _lookup_column(lookup, "l_ratio")
    fixed_center_column = _lookup_column(lookup, "fixed_center", "fix_center")
    fixed_amplitude_column = _lookup_column(lookup, "fixed_amplitude", "fix_amplitude")
    fixed_width_column = _lookup_column(lookup, "fixed_width", "fix_width")
    fixed_l_ratio_column = _lookup_column(lookup, "fixed_l_ratio", "fix_l_ratio")

    if center_column is None or amplitude_column is None or width_column is None:
        raise PeakTemplateParseError(
            f"{path.name} must contain center, amplitude, and width columns."
        )

    warnings: list[str] = []
    peaks: list[PeakGuess] = []

    for csv_row_number, (_, row) in enumerate(frame.iterrows(), start=1):
        if row.isna().all():
            continue

        shape = _parse_shape(row[shape_column] if shape_column is not None else None, csv_row_number, warnings)
        name, name_is_custom = _parse_name(row[name_column] if name_column is not None else None, csv_row_number)
        amplitude = _parse_float(row[amplitude_column], csv_row_number, "amplitude")
        center = _parse_float(row[center_column], csv_row_number, "center")
        width = _parse_float(row[width_column], csv_row_number, "width")

        if l_ratio_column is None:
            l_ratio = _default_l_ratio(shape)
        else:
            l_ratio_value = row[l_ratio_column]
            if _is_missing(l_ratio_value):
                l_ratio = _default_l_ratio(shape)
            else:
                try:
                    l_ratio = float(l_ratio_value)
                except (TypeError, ValueError) as exc:
                    raise PeakTemplateParseError(f"Row {csv_row_number}: invalid 'l_ratio' value {l_ratio_value!r}.") from exc

        peaks.append(
            PeakGuess(
                shape=shape,
                amplitude=amplitude,
                center=center,
                width=width,
                name=name,
                name_is_custom=name_is_custom,
                l_ratio=l_ratio,
                fix_center=_parse_bool(row[fixed_center_column] if fixed_center_column is not None else None),
                fix_amplitude=_parse_bool(row[fixed_amplitude_column] if fixed_amplitude_column is not None else None),
                fix_width=_parse_bool(row[fixed_width_column] if fixed_width_column is not None else None),
                fix_l_ratio=_parse_bool(row[fixed_l_ratio_column] if fixed_l_ratio_column is not None else None),
            )
        )

    if not peaks:
        raise PeakTemplateParseError(f"{path.name} does not contain any valid peaks.")

    template = PeakTemplate(template_name=path.name, source_path=path, peaks=peaks)
    return PeakTemplateParseResult(template=template, warnings=warnings)
