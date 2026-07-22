from __future__ import annotations

from pathlib import Path
import re
from typing import cast

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.artist import Artist
from matplotlib.backends.backend_qt import NavigationToolbar2QT as NavigationToolbar
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtCore, QtWidgets

from data_loader import load_spectrum
from fitting import CENTER_BOUND_OFFSET, WIDTH_LOWER_BOUND, WIDTH_UPPER_BOUND, fit_peaks
from models import BaselineResult, BaselineSettings, FitResult, LoadedSpectrum, PeakGuess, PeakResult, PeakShape, PeakTemplate
from processing import apply_baseline, crop_range, parse_roi_text
from templates import PeakTemplateParseError, PeakTemplateParseResult, parse_peak_template_csv, unique_template_name


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        self.figure = Figure(figsize=(10, 8), constrained_layout=True)
        self.axes = self.figure.subplots(3, 1)
        super().__init__(self.figure)


def _setting_str(settings: QtCore.QSettings, key: str, default: str) -> str:
    return cast(str, settings.value(key, default))


def _setting_int(settings: QtCore.QSettings, key: str, default: int) -> int:
    return int(cast(int | str, settings.value(key, default)))


def _setting_float(settings: QtCore.QSettings, key: str, default: float) -> float:
    return float(cast(float | int | str, settings.value(key, default)))


def _setting_bool(settings: QtCore.QSettings, key: str, default: bool) -> bool:
    value = settings.value(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "on"}


def _sanitize_component_column_name(raw_name: str, fallback_name: str) -> str:
    name = raw_name.strip()
    if not name:
        return fallback_name

    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[\\/:*?\"<>|]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or fallback_name


def _component_column_names(fit_result: FitResult) -> list[str]:
    names: list[str] = []
    seen_counts: dict[str, int] = {}

    for index, _ in enumerate(fit_result.component_curves, start=1):
        fallback = f"peak_{index}"
        raw_name = ""
        if index - 1 < len(fit_result.peaks):
            raw_name = fit_result.peaks[index - 1].name

        base_name = _sanitize_component_column_name(raw_name, fallback)
        count = seen_counts.get(base_name, 0) + 1
        seen_counts[base_name] = count
        names.append(base_name if count == 1 else f"{base_name}_{count}")

    return names


def build_processed_spectrum_frame(
    loaded: LoadedSpectrum,
    baseline_result: BaselineResult | None,
    fit_result: FitResult | None,
) -> pd.DataFrame:
    """Build the processed export table.

    Peak component columns are filled with NaN outside the fitted x-range so the
    exported curves stay aligned with the selected fit window.
    """
    x = loaded.x
    raw_y = loaded.y
    baseline = np.full_like(x, np.nan, dtype=float)
    corrected = np.full_like(x, np.nan, dtype=float)

    if baseline_result is not None:
        baseline = baseline_result.baseline
        corrected = baseline_result.corrected

    columns: dict[str, np.ndarray] = {
        "raman_shift": x,
        "raw_intensity": raw_y,
        "baseline": baseline,
        "corrected_intensity": corrected,
    }

    if fit_result is None:
        # Keep the processed export focused on baseline outputs when no fit exists.
        return pd.DataFrame(columns)

    fitted_total = np.interp(x, fit_result.x, fit_result.total, left=np.nan, right=np.nan)
    residual = np.interp(x, fit_result.x, fit_result.residual, left=np.nan, right=np.nan)
    columns["fitted_total"] = fitted_total
    columns["residual"] = residual

    for column_name, component_curve in zip(_component_column_names(fit_result), fit_result.component_curves, strict=True):
        columns[column_name] = np.interp(x, fit_result.x, component_curve, left=np.nan, right=np.nan)

    return pd.DataFrame(columns)


class RamanAnalyzerWindow(QtWidgets.QMainWindow):
    SETTINGS_ORGANIZATION = "Copilot"
    SETTINGS_APPLICATION = "RamanAnalyzer"
    LAST_DATA_DIRECTORY_KEY = "last_data_directory"
    DEFAULT_PICK_WIDTH = 3.0
    PEAK_COL_NAME = 0
    PEAK_COL_SHAPE = 1
    PEAK_COL_CENTER = 2
    PEAK_COL_FIX_CENTER = 3
    PEAK_COL_AMPLITUDE = 4
    PEAK_COL_FIX_AMPLITUDE = 5
    PEAK_COL_WIDTH = 6
    PEAK_COL_FIX_WIDTH = 7
    PEAK_COL_L_RATIO = 8
    PEAK_COL_FIX_L_RATIO = 9
    PEAK_TABLE_COLUMNS = 10

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Raman Spectrum Analyzer")
        self.resize(1500, 950)

        self.loaded: LoadedSpectrum | None = None
        self.baseline_result: BaselineResult | None = None
        self.fit_result = None
        self.fit_range: tuple[float, float] | None = None
        self.current_fit_x: np.ndarray | None = None
        self.current_fit_y: np.ndarray | None = None
        self.picking_peak_centers = False
        self.peak_pick_row_index = 0
        self.selected_peak_centers: list[float] = []
        self.peak_name_is_custom: list[bool] = []
        self.templates: list[PeakTemplate] = []
        self._peak_marker_artists: list[Artist] = []

        self._build_ui()
        self._connect_events()
        self._restore_ui_settings()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        layout = QtWidgets.QHBoxLayout(central)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        left_panel = QtWidgets.QScrollArea()
        left_panel.setWidgetResizable(True)
        left_container = QtWidgets.QWidget()
        self.left_layout = QtWidgets.QVBoxLayout(left_container)
        left_panel.setWidget(left_container)
        splitter.addWidget(left_panel)

        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        self.canvas = MplCanvas()
        self.toolbar = NavigationToolbar(self.canvas, self)
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 1)

        self._build_file_group()
        self._build_baseline_group()
        self._build_fit_group()
        self._build_results_group()
        self._build_export_group()

        self.status = self.statusBar()
        self.cursor_label = QtWidgets.QLabel("x: -, y: -")
        self.status.addPermanentWidget(self.cursor_label)

        self._refresh_controls_enabled(False)
        self._draw_empty_plot()

    def _settings(self) -> QtCore.QSettings:
        return QtCore.QSettings(self.SETTINGS_ORGANIZATION, self.SETTINGS_APPLICATION)

    def _project_directory(self) -> Path:
        return Path(__file__).resolve().parent

    def _initial_data_directory(self) -> Path:
        settings = self._settings()
        stored_directory = settings.value(self.LAST_DATA_DIRECTORY_KEY, "")
        candidates: list[Path] = []
        if isinstance(stored_directory, str) and stored_directory:
            candidates.append(Path(stored_directory))
        candidates.append(self._project_directory())
        candidates.append(Path.home())
        for candidate in candidates:
            if candidate.exists() and candidate.is_dir():
                return candidate
        return Path.home()

    def _remember_data_directory(self, file_path: str) -> None:
        parent_directory = Path(file_path).parent
        if parent_directory.exists():
            self._settings().setValue(self.LAST_DATA_DIRECTORY_KEY, str(parent_directory))

    def _build_file_group(self) -> None:
        group = QtWidgets.QGroupBox("Data Import")
        form = QtWidgets.QFormLayout(group)

        file_row = QtWidgets.QHBoxLayout()
        self.file_path_edit = QtWidgets.QLineEdit()
        browse_button = QtWidgets.QPushButton("Browse")
        browse_button.clicked.connect(self.load_file_dialog)
        file_row.addWidget(self.file_path_edit)
        file_row.addWidget(browse_button)
        file_widget = QtWidgets.QWidget()
        file_widget.setLayout(file_row)

        self.delimiter_combo = QtWidgets.QComboBox()
        self.delimiter_combo.addItems(["auto", "comma", "tab", "semicolon", "space"])

        self.x_column_combo = QtWidgets.QComboBox()
        self.y_column_combo = QtWidgets.QComboBox()
        self.x_column_combo.currentIndexChanged.connect(self._on_column_selection_changed)
        self.y_column_combo.currentIndexChanged.connect(self._on_column_selection_changed)

        load_button = QtWidgets.QPushButton("Load Spectrum")
        load_button.clicked.connect(self.load_spectrum)

        self.import_info = QtWidgets.QLabel("No file loaded.")

        form.addRow("File", file_widget)
        form.addRow("Delimiter", self.delimiter_combo)
        form.addRow("X column", self.x_column_combo)
        form.addRow("Y column", self.y_column_combo)
        form.addRow(load_button)
        form.addRow(self.import_info)

        self.left_layout.addWidget(group)

    def _build_baseline_group(self) -> None:
        group = QtWidgets.QGroupBox("Baseline Correction")
        form = QtWidgets.QFormLayout(group)

        self.baseline_method_combo = QtWidgets.QComboBox()
        self.baseline_method_combo.addItems(["rubberband", "poly", "spline", "als", "arPLS"])

        self.baseline_roi_edit = QtWidgets.QLineEdit("[[100, 300], [1800, 2200]]")
        self.baseline_order_spin = QtWidgets.QSpinBox()
        self.baseline_order_spin.setRange(1, 12)
        self.baseline_order_spin.setValue(1)
        self.baseline_s_spin = QtWidgets.QDoubleSpinBox()
        self.baseline_s_spin.setRange(0.0, 1e6)
        self.baseline_s_spin.setDecimals(3)
        self.baseline_s_spin.setValue(2.0)
        self.baseline_lam_spin = QtWidgets.QDoubleSpinBox()
        self.baseline_lam_spin.setRange(1.0, 1e12)
        self.baseline_lam_spin.setDecimals(1)
        self.baseline_lam_spin.setValue(1e5)
        self.baseline_p_spin = QtWidgets.QDoubleSpinBox()
        self.baseline_p_spin.setRange(0.0, 1.0)
        self.baseline_p_spin.setDecimals(4)
        self.baseline_p_spin.setSingleStep(0.01)
        self.baseline_p_spin.setValue(0.01)
        self.baseline_niter_spin = QtWidgets.QSpinBox()
        self.baseline_niter_spin.setRange(1, 500)
        self.baseline_niter_spin.setValue(10)
        self.baseline_ratio_spin = QtWidgets.QDoubleSpinBox()
        self.baseline_ratio_spin.setRange(0.0, 1.0)
        self.baseline_ratio_spin.setDecimals(4)
        self.baseline_ratio_spin.setSingleStep(0.001)
        self.baseline_ratio_spin.setValue(0.01)

        apply_button = QtWidgets.QPushButton("Apply Baseline")
        apply_button.clicked.connect(self.apply_baseline)

        form.addRow("Method", self.baseline_method_combo)
        form.addRow("ROI ranges", self.baseline_roi_edit)
        form.addRow("Polynomial order", self.baseline_order_spin)
        form.addRow("Spline s", self.baseline_s_spin)
        form.addRow("ALS / arPLS lambda", self.baseline_lam_spin)
        form.addRow("ALS p", self.baseline_p_spin)
        form.addRow("ALS niter", self.baseline_niter_spin)
        form.addRow("arPLS ratio", self.baseline_ratio_spin)
        form.addRow(apply_button)

        self.left_layout.addWidget(group)

    def _build_fit_group(self) -> None:
        group = QtWidgets.QGroupBox("Peak Fitting")
        form = QtWidgets.QFormLayout(group)

        range_widget = QtWidgets.QWidget()
        range_layout = QtWidgets.QHBoxLayout(range_widget)
        range_layout.setContentsMargins(0, 0, 0, 0)

        self.fit_x_min_spin = QtWidgets.QDoubleSpinBox()
        self.fit_x_max_spin = QtWidgets.QDoubleSpinBox()
        for spin in (self.fit_x_min_spin, self.fit_x_max_spin):
            spin.setDecimals(4)
            spin.setRange(-1e9, 1e9)
            spin.valueChanged.connect(self.update_fit_range)
        range_layout.addWidget(QtWidgets.QLabel("Min"))
        range_layout.addWidget(self.fit_x_min_spin)
        range_layout.addWidget(QtWidgets.QLabel("Max"))
        range_layout.addWidget(self.fit_x_max_spin)

        self.peak_table = QtWidgets.QTableWidget(0, self.PEAK_TABLE_COLUMNS)
        self.peak_table.setHorizontalHeaderLabels(
            ["Name", "Shape", "Center", "Fix", "Amp", "Fix", "Width", "Fix", "L", "Fix"]
        )
        self.peak_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.peak_table.verticalHeader().setDefaultSectionSize(22)
        self.peak_table.setWordWrap(False)
        self.peak_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.peak_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)

        fit_button = QtWidgets.QPushButton("Fit Peaks")
        fit_button.clicked.connect(self.fit_peak_model)

        self.add_peak_button = QtWidgets.QPushButton("Add Peak")
        self.add_peak_button.clicked.connect(self.add_peak_row)

        self.remove_peak_button = QtWidgets.QPushButton("Remove Selected Peak")
        self.remove_peak_button.clicked.connect(self.remove_selected_peak_row)

        self.clear_peaks_button = QtWidgets.QPushButton("Clear All Peaks")
        self.clear_peaks_button.clicked.connect(self.clear_all_peaks)

        self.pick_peak_button = QtWidgets.QPushButton("Pick Peak Centers")
        self.pick_peak_button.setCheckable(True)
        self.pick_peak_button.toggled.connect(self._toggle_peak_center_picking)

        self.show_peak_labels_checkbox = QtWidgets.QCheckBox("Show peak labels")
        self.show_peak_labels_checkbox.setChecked(False)
        self.show_peak_labels_checkbox.toggled.connect(self._redraw_current_state)

        self.show_legend_checkbox = QtWidgets.QCheckBox("Show legend")
        self.show_legend_checkbox.setChecked(False)
        self.show_legend_checkbox.toggled.connect(self._redraw_current_state)

        self.fix_all_center_checkbox = QtWidgets.QCheckBox("Fix all Centers")
        self.fix_all_amplitude_checkbox = QtWidgets.QCheckBox("Fix all Amplitudes")
        self.fix_all_width_checkbox = QtWidgets.QCheckBox("Fix all Widths")
        self.fix_all_l_ratio_checkbox = QtWidgets.QCheckBox("Fix all L ratios")
        self.fix_all_center_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_CENTER, checked))
        self.fix_all_amplitude_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_AMPLITUDE, checked))
        self.fix_all_width_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_WIDTH, checked))
        self.fix_all_l_ratio_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_L_RATIO, checked))

        action_row = QtWidgets.QWidget()
        action_layout = QtWidgets.QHBoxLayout(action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.addWidget(self.add_peak_button)
        action_layout.addWidget(self.remove_peak_button)
        action_layout.addWidget(self.clear_peaks_button)
        action_layout.addWidget(self.pick_peak_button)
        action_layout.addWidget(self.show_peak_labels_checkbox)
        action_layout.addWidget(self.show_legend_checkbox)
        action_layout.addWidget(fit_button)

        fix_all_row = QtWidgets.QWidget()
        fix_all_layout = QtWidgets.QGridLayout(fix_all_row)
        fix_all_layout.setContentsMargins(0, 0, 0, 0)
        fix_all_layout.setHorizontalSpacing(10)
        fix_all_layout.addWidget(self.fix_all_center_checkbox, 0, 0)
        fix_all_layout.addWidget(self.fix_all_amplitude_checkbox, 0, 1)
        fix_all_layout.addWidget(self.fix_all_width_checkbox, 0, 2)
        fix_all_layout.addWidget(self.fix_all_l_ratio_checkbox, 0, 3)

        form.addRow("Fit range", range_widget)
        form.addRow("Peaks", action_row)
        form.addRow("Fixed columns", fix_all_row)
        form.addRow(self.peak_table)

        self.left_layout.addWidget(group)
        self._resize_peak_table_height()
        self._build_template_group()

    def _build_template_group(self) -> None:
        group = QtWidgets.QGroupBox("Peak Templates")
        layout = QtWidgets.QVBoxLayout(group)

        action_row = QtWidgets.QWidget()
        action_layout = QtWidgets.QGridLayout(action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)

        self.import_template_button = QtWidgets.QPushButton("Import Template CSV")
        self.remove_template_button = QtWidgets.QPushButton("Remove Selected Template")
        self.clear_templates_button = QtWidgets.QPushButton("Clear Templates")
        self.append_template_button = QtWidgets.QPushButton("Append Selected Template to Active Peaks")
        self.replace_template_button = QtWidgets.QPushButton("Replace Active Peaks with Selected Template")

        self.import_template_button.clicked.connect(self.import_template_csv)
        self.remove_template_button.clicked.connect(self.remove_selected_template)
        self.clear_templates_button.clicked.connect(self.clear_templates)
        self.append_template_button.clicked.connect(self.append_selected_template_to_active_peaks)
        self.replace_template_button.clicked.connect(self.replace_active_peaks_with_selected_template)

        action_layout.addWidget(self.import_template_button, 0, 0)
        action_layout.addWidget(self.remove_template_button, 0, 1)
        action_layout.addWidget(self.clear_templates_button, 1, 0)
        action_layout.addWidget(self.append_template_button, 1, 1)
        action_layout.addWidget(self.replace_template_button, 2, 0, 1, 2)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_side = QtWidgets.QWidget()
        left_side_layout = QtWidgets.QVBoxLayout(left_side)
        left_side_layout.setContentsMargins(0, 0, 0, 0)
        left_side_layout.addWidget(QtWidgets.QLabel("Imported Templates"))
        self.template_list_widget = QtWidgets.QListWidget()
        self.template_list_widget.currentRowChanged.connect(self._on_template_selection_changed)
        left_side_layout.addWidget(self.template_list_widget)

        right_side = QtWidgets.QWidget()
        right_side_layout = QtWidgets.QVBoxLayout(right_side)
        right_side_layout.setContentsMargins(0, 0, 0, 0)
        right_side_layout.addWidget(QtWidgets.QLabel("Template Preview"))
        self.template_preview_table = QtWidgets.QTableWidget(0, 10)
        self.template_preview_table.setHorizontalHeaderLabels(
            ["Name", "Shape", "Center", "Amplitude", "Width", "L ratio", "Fixed center", "Fixed amplitude", "Fixed width", "Fixed L ratio"]
        )
        self.template_preview_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.template_preview_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.template_preview_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.template_preview_table.setMinimumHeight(220)
        right_side_layout.addWidget(self.template_preview_table)

        splitter.addWidget(left_side)
        splitter.addWidget(right_side)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        left_side.setMinimumHeight(340)
        self.template_list_widget.setMinimumHeight(140)
        self.template_list_widget.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.template_preview_table.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        group.setMinimumHeight(500)

        layout.addWidget(action_row)
        layout.addWidget(splitter)
        self.left_layout.addWidget(group)

    def _build_results_group(self) -> None:
        group = QtWidgets.QGroupBox("Results")
        layout = QtWidgets.QVBoxLayout(group)

        self.metrics_label = QtWidgets.QLabel("R²: -, RMSE: -, RSS: -")
        layout.addWidget(self.metrics_label)

        self.results_table = QtWidgets.QTableWidget(0, 9)
        self.results_table.setHorizontalHeaderLabels([
            "Peak",
            "Shape",
            "Center",
            "Amplitude",
            "Width",
            "L ratio",
            "Area",
            "Center stderr",
            "Amplitude stderr",
        ])
        self.results_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.results_table)

        self.left_layout.addWidget(group)

    def _build_export_group(self) -> None:
        group = QtWidgets.QGroupBox("Export")
        layout = QtWidgets.QHBoxLayout(group)

        self.export_data_button = QtWidgets.QPushButton("Export CSV")
        self.export_fit_button = QtWidgets.QPushButton("Export Fit Parameters")
        self.export_plot_button = QtWidgets.QPushButton("Export Plot")

        self.export_data_button.clicked.connect(self.export_processed_data)
        self.export_fit_button.clicked.connect(self.export_peak_parameters)
        self.export_plot_button.clicked.connect(self.export_plot)

        layout.addWidget(self.export_data_button)
        layout.addWidget(self.export_fit_button)
        layout.addWidget(self.export_plot_button)
        self.left_layout.addWidget(group)

        self.left_layout.addStretch(1)

    def _connect_events(self) -> None:
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

    def _refresh_controls_enabled(self, enabled: bool) -> None:
        for widget in [
            self.baseline_method_combo,
            self.baseline_roi_edit,
            self.baseline_order_spin,
            self.baseline_s_spin,
            self.baseline_lam_spin,
            self.baseline_p_spin,
            self.baseline_niter_spin,
            self.baseline_ratio_spin,
            self.fit_x_min_spin,
            self.fit_x_max_spin,
            self.add_peak_button,
            self.remove_peak_button,
            self.clear_peaks_button,
            self.pick_peak_button,
            self.show_peak_labels_checkbox,
            self.show_legend_checkbox,
            self.peak_table,
            self.import_template_button,
            self.remove_template_button,
            self.clear_templates_button,
            self.append_template_button,
            self.replace_template_button,
            self.template_list_widget,
            self.template_preview_table,
            self.results_table,
            self.export_data_button,
            self.export_fit_button,
            self.export_plot_button,
        ]:
            widget.setEnabled(enabled)

    def _resize_peak_table_height(self) -> None:
        row_count = max(1, self.peak_table.rowCount())
        header_height = self.peak_table.horizontalHeader().sizeHint().height()
        row_height = self.peak_table.verticalHeader().defaultSectionSize()
        target_height = header_height + row_height * row_count + 8
        max_height = 340
        capped_height = min(target_height, max_height)
        self.peak_table.setMinimumHeight(capped_height)
        self.peak_table.setMaximumHeight(capped_height)

    def _default_peak_name(self, row_index: int) -> str:
        return f"Peak {row_index + 1}"

    def _peak_row_default_values(self, row_index: int | None = None) -> dict[str, object]:
        if row_index is None:
            row_index = self.peak_table.rowCount()

        if self.fit_range is not None:
            fit_center = (self.fit_range[0] + self.fit_range[1]) / 2.0
        elif self.loaded is not None:
            fit_center = (float(np.min(self.loaded.x)) + float(np.max(self.loaded.x))) / 2.0
        else:
            fit_center = (self.fit_x_min_spin.value() + self.fit_x_max_spin.value()) / 2.0 if self.fit_x_max_spin.value() > self.fit_x_min_spin.value() else self.fit_x_min_spin.value()

        return {
            "name": self._default_peak_name(row_index),
            "shape": "gaussian",
            "center": fit_center,
            "amplitude": 1.0,
            "width": self.DEFAULT_PICK_WIDTH,
            "l_ratio": 0.5,
            "name_is_custom": False,
            "fix_center": False,
            "fix_amplitude": False,
            "fix_width": False,
            "fix_l_ratio": False,
        }

    def _refresh_peak_name_row_properties(self) -> None:
        for row in range(self.peak_table.rowCount()):
            name_widget = cast(QtWidgets.QLineEdit, self.peak_table.cellWidget(row, self.PEAK_COL_NAME))
            name_widget.setProperty("peak_row", row)

    def _on_peak_name_edited(self, text: str) -> None:  # noqa: ARG002
        sender = cast(QtWidgets.QLineEdit | None, self.sender())
        if sender is None:
            return
        row = sender.property("peak_row")
        if row is None:
            return
        row_index = int(row)
        if 0 <= row_index < len(self.peak_name_is_custom):
            self.peak_name_is_custom[row_index] = True
            self._redraw_current_state()

    def _peak_row_label(self, row_index: int) -> str:
        if 0 <= row_index < self.peak_table.rowCount():
            name_widget = cast(QtWidgets.QLineEdit, self.peak_table.cellWidget(row_index, self.PEAK_COL_NAME))
            name = name_widget.text().strip()
            if self.peak_name_is_custom[row_index] and name:
                return name
        return self._default_peak_name(row_index)

    def _refresh_default_peak_names(self) -> None:
        for row in range(self.peak_table.rowCount()):
            if row >= len(self.peak_name_is_custom) or self.peak_name_is_custom[row]:
                continue
            name_widget = cast(QtWidgets.QLineEdit, self.peak_table.cellWidget(row, self.PEAK_COL_NAME))
            name_widget.blockSignals(True)
            name_widget.setText(self._default_peak_name(row))
            name_widget.blockSignals(False)

    def _set_peak_fix_column(self, column: int, checked: bool) -> None:
        for row in range(self.peak_table.rowCount()):
            check_box = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, column))
            check_box.blockSignals(True)
            check_box.setChecked(checked)
            check_box.blockSignals(False)

    def _row_data_from_peak_guess(self, peak: PeakGuess, row_index: int) -> dict[str, object]:
        return {
            "name": peak.name or self._default_peak_name(row_index),
            "name_is_custom": peak.name_is_custom,
            "shape": peak.shape,
            "center": peak.center,
            "amplitude": peak.amplitude,
            "width": peak.width,
            "l_ratio": peak.l_ratio,
            "fix_center": peak.fix_center,
            "fix_amplitude": peak.fix_amplitude,
            "fix_width": peak.fix_width,
            "fix_l_ratio": peak.fix_l_ratio,
        }

    def _create_peak_row_widgets(self, row: int, row_data: dict[str, object] | None = None) -> None:
        values = self._peak_row_default_values()
        if row_data is not None:
            values.update(row_data)

        shape_value = str(values["shape"])
        name_value = str(values["name"])
        center_value = float(cast(float | int | str, values["center"]))
        amplitude_value = float(cast(float | int | str, values["amplitude"]))
        width_value = float(cast(float | int | str, values["width"]))
        l_ratio_value = float(cast(float | int | str, values["l_ratio"]))
        name_is_custom_value = bool(cast(bool, values["name_is_custom"]))
        fix_center_value = bool(cast(bool, values["fix_center"]))
        fix_amplitude_value = bool(cast(bool, values["fix_amplitude"]))
        fix_width_value = bool(cast(bool, values["fix_width"]))
        fix_l_ratio_value = bool(cast(bool, values["fix_l_ratio"]))

        name_edit = QtWidgets.QLineEdit()
        name_edit.setText(name_value)
        name_edit.textEdited.connect(self._on_peak_name_edited)
        name_edit.setProperty("peak_row", row)
        self.peak_table.setCellWidget(row, self.PEAK_COL_NAME, name_edit)

        shape_combo = QtWidgets.QComboBox()
        shape_combo.addItems(["gaussian", "lorentzian", "pseudovoigt"])
        shape_combo.setCurrentText(shape_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_SHAPE, shape_combo)

        center_spin = QtWidgets.QDoubleSpinBox()
        center_spin.setDecimals(4)
        center_spin.setRange(-1e9, 1e9)
        center_spin.setValue(center_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_CENTER, center_spin)

        fix_center = QtWidgets.QCheckBox()
        fix_center.setChecked(fix_center_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_CENTER, fix_center)

        amplitude_spin = QtWidgets.QDoubleSpinBox()
        amplitude_spin.setDecimals(4)
        amplitude_spin.setRange(0.0, 1e12)
        amplitude_spin.setValue(amplitude_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_AMPLITUDE, amplitude_spin)

        fix_amplitude = QtWidgets.QCheckBox()
        fix_amplitude.setChecked(fix_amplitude_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_AMPLITUDE, fix_amplitude)

        width_spin = QtWidgets.QDoubleSpinBox()
        width_spin.setDecimals(4)
        width_spin.setRange(1e-6, 1e9)
        width_spin.setValue(width_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_WIDTH, width_spin)

        fix_width = QtWidgets.QCheckBox()
        fix_width.setChecked(fix_width_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_WIDTH, fix_width)

        l_ratio_spin = QtWidgets.QDoubleSpinBox()
        l_ratio_spin.setDecimals(4)
        l_ratio_spin.setRange(0.0, 1.0)
        l_ratio_spin.setSingleStep(0.05)
        l_ratio_spin.setValue(l_ratio_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_L_RATIO, l_ratio_spin)

        fix_l_ratio = QtWidgets.QCheckBox()
        fix_l_ratio.setChecked(fix_l_ratio_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_L_RATIO, fix_l_ratio)

        if row >= len(self.peak_name_is_custom):
            self.peak_name_is_custom.append(name_is_custom_value)
        else:
            self.peak_name_is_custom[row] = name_is_custom_value

    def add_peak_row(self) -> None:
        row = self.peak_table.rowCount()
        self.peak_table.insertRow(row)
        self._create_peak_row_widgets(row)
        self._clear_peak_center_picking()
        self._invalidate_fit_result()
        self._resize_peak_table_height()
        self.peak_table.selectRow(row)
        self._redraw_current_state()

    def remove_selected_peak_row(self) -> None:
        row = self.peak_table.currentRow()
        if row < 0:
            self.status.showMessage("Select a peak row to remove.", 5000)
            return

        self.peak_table.removeRow(row)
        if 0 <= row < len(self.peak_name_is_custom):
            self.peak_name_is_custom.pop(row)
        self._refresh_peak_name_row_properties()
        self._refresh_default_peak_names()
        self._clear_peak_center_picking()
        self._invalidate_fit_result()
        self._resize_peak_table_height()
        if self.peak_table.rowCount() > 0:
            self.peak_table.selectRow(min(row, self.peak_table.rowCount() - 1))
        self._redraw_current_state()

    def clear_all_peaks(self) -> None:
        self.peak_table.setRowCount(0)
        self.peak_name_is_custom = []
        self._clear_peak_center_picking()
        self._invalidate_fit_result()
        self._resize_peak_table_height()
        self._redraw_current_state()

    def _restore_peak_rows(self, peak_rows: list[dict[str, object]]) -> None:
        self.peak_table.setRowCount(0)
        self.peak_name_is_custom = []
        for row_data in peak_rows:
            if not isinstance(row_data, dict):
                continue
            row = self.peak_table.rowCount()
            self.peak_table.insertRow(row)
            self._create_peak_row_widgets(row, row_data)
        self._refresh_peak_name_row_properties()
        self._refresh_default_peak_names()
        self._resize_peak_table_height()

    def _invalidate_fit_result(self) -> None:
        self.fit_result = None
        self.current_fit_x = None
        self.current_fit_y = None
        self._populate_results_table()

    def _selected_template_index(self) -> int:
        return self.template_list_widget.currentRow()

    def _selected_template(self) -> PeakTemplate | None:
        index = self._selected_template_index()
        if 0 <= index < len(self.templates):
            return self.templates[index]
        return None

    def _template_preview_value(self, peak: PeakGuess, column: int) -> str:
        if column == 0:
            return peak.name or ""
        if column == 1:
            return peak.shape
        if column == 2:
            return f"{peak.center:.6f}"
        if column == 3:
            return f"{peak.amplitude:.6f}"
        if column == 4:
            return f"{peak.width:.6f}"
        if column == 5:
            return "" if peak.shape != "pseudovoigt" else f"{peak.l_ratio:.6f}"
        if column == 6:
            return "Yes" if peak.fix_center else "No"
        if column == 7:
            return "Yes" if peak.fix_amplitude else "No"
        if column == 8:
            return "Yes" if peak.fix_width else "No"
        if column == 9:
            return "Yes" if peak.fix_l_ratio else "No"
        return ""

    def _refresh_template_preview(self) -> None:
        template = self._selected_template()
        if template is None:
            self.template_preview_table.setRowCount(0)
            return

        self.template_preview_table.setRowCount(len(template.peaks))
        for row, peak in enumerate(template.peaks):
            values = [
                peak.name,
                peak.shape,
                f"{peak.center:.6f}",
                f"{peak.amplitude:.6f}",
                f"{peak.width:.6f}",
                "" if peak.shape != "pseudovoigt" else f"{peak.l_ratio:.6f}",
                "Yes" if peak.fix_center else "No",
                "Yes" if peak.fix_amplitude else "No",
                "Yes" if peak.fix_width else "No",
                "Yes" if peak.fix_l_ratio else "No",
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.template_preview_table.setItem(row, column, item)

    def _refresh_template_list(self, select_index: int | None = None) -> None:
        self.template_list_widget.blockSignals(True)
        self.template_list_widget.clear()
        for template in self.templates:
            self.template_list_widget.addItem(template.template_name)
        if select_index is not None and 0 <= select_index < len(self.templates):
            self.template_list_widget.setCurrentRow(select_index)
        elif self.templates:
            self.template_list_widget.setCurrentRow(len(self.templates) - 1)
        self.template_list_widget.blockSignals(False)
        self._refresh_template_preview()

    def _on_template_selection_changed(self, row: int) -> None:
        self._refresh_template_preview()

    def _append_peak_guesses_to_active_table(self, guesses: list[PeakGuess]) -> None:
        if not guesses:
            return

        for peak in guesses:
            row = self.peak_table.rowCount()
            self.peak_table.insertRow(row)
            self._create_peak_row_widgets(row, self._row_data_from_peak_guess(peak, row))
        self._refresh_peak_name_row_properties()
        self._resize_peak_table_height()
        self._clear_peak_center_picking()
        self._invalidate_fit_result()
        self._redraw_current_state()

    def _replace_active_peaks_with_guesses(self, guesses: list[PeakGuess]) -> None:
        self.peak_table.setRowCount(0)
        self.peak_name_is_custom = []
        self._append_peak_guesses_to_active_table(guesses)

    def import_template_csv(self) -> None:
        file_paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Import peak template CSV",
            str(self._initial_data_directory()),
            "CSV files (*.csv);;All files (*.*)",
        )
        if not file_paths:
            return

        imported_index: int | None = None
        warnings: list[str] = []
        errors: list[str] = []

        for file_path in file_paths:
            try:
                parse_result: PeakTemplateParseResult = parse_peak_template_csv(file_path)
                template_name = unique_template_name({template.template_name for template in self.templates}, parse_result.template.template_name)
                template = PeakTemplate(
                    template_name=template_name,
                    source_path=parse_result.template.source_path,
                    peaks=parse_result.template.peaks,
                )
                self.templates.append(template)
                imported_index = len(self.templates) - 1
                if parse_result.warnings:
                    warnings.extend([f"{template_name}: {warning}" for warning in parse_result.warnings])
            except PeakTemplateParseError as exc:
                errors.append(str(exc))

        self._refresh_template_list(imported_index)

        if errors:
            QtWidgets.QMessageBox.critical(self, "Template import failed", "\n".join(errors))
        if warnings:
            QtWidgets.QMessageBox.warning(self, "Template import warnings", "\n".join(warnings))

    def remove_selected_template(self) -> None:
        index = self._selected_template_index()
        if index < 0 or index >= len(self.templates):
            self.status.showMessage("Select a template to remove.", 5000)
            return

        self.templates.pop(index)
        next_index = min(index, len(self.templates) - 1) if self.templates else None
        self._refresh_template_list(next_index)

    def clear_templates(self) -> None:
        self.templates = []
        self._refresh_template_list(None)

    def append_selected_template_to_active_peaks(self) -> None:
        template = self._selected_template()
        if template is None:
            self.status.showMessage("Select a template to append.", 5000)
            return

        self._append_peak_guesses_to_active_table(template.peaks)

    def replace_active_peaks_with_selected_template(self) -> None:
        template = self._selected_template()
        if template is None:
            self.status.showMessage("Select a template to replace the active peaks.", 5000)
            return

        self._replace_active_peaks_with_guesses(template.peaks)

    def _save_ui_settings(self) -> None:
        settings = self._settings()
        settings.setValue("window_geometry", self.saveGeometry())
        settings.setValue("file_path", self.file_path_edit.text().strip())
        settings.setValue("delimiter", self.delimiter_combo.currentText())
        settings.setValue("x_column", self.x_column_combo.currentData())
        settings.setValue("y_column", self.y_column_combo.currentData())
        settings.setValue("baseline_method", self.baseline_method_combo.currentText())
        settings.setValue("baseline_roi", self.baseline_roi_edit.text())
        settings.setValue("baseline_order", self.baseline_order_spin.value())
        settings.setValue("baseline_s", self.baseline_s_spin.value())
        settings.setValue("baseline_lam", self.baseline_lam_spin.value())
        settings.setValue("baseline_p", self.baseline_p_spin.value())
        settings.setValue("baseline_niter", self.baseline_niter_spin.value())
        settings.setValue("baseline_ratio", self.baseline_ratio_spin.value())
        settings.setValue("fit_x_min", self.fit_x_min_spin.value())
        settings.setValue("fit_x_max", self.fit_x_max_spin.value())
        settings.setValue("show_peak_labels", self.show_peak_labels_checkbox.isChecked())
        settings.setValue("show_legend", self.show_legend_checkbox.isChecked())

        peak_rows: list[dict[str, object]] = []
        for row in range(self.peak_table.rowCount()):
            name_widget = cast(QtWidgets.QLineEdit, self.peak_table.cellWidget(row, self.PEAK_COL_NAME))
            shape_widget = cast(QtWidgets.QComboBox, self.peak_table.cellWidget(row, self.PEAK_COL_SHAPE))
            center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_CENTER))
            name_is_custom = self.peak_name_is_custom[row] if row < len(self.peak_name_is_custom) else False
            fix_center_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_CENTER))
            amplitude_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_AMPLITUDE))
            fix_amplitude_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_AMPLITUDE))
            width_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_WIDTH))
            fix_width_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_WIDTH))
            l_ratio_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_L_RATIO))
            fix_l_ratio_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_L_RATIO))
            peak_rows.append(
                {
                    "name": name_widget.text(),
                    "name_is_custom": name_is_custom,
                    "shape": shape_widget.currentText(),
                    "center": center_widget.value(),
                    "amplitude": amplitude_widget.value(),
                    "width": width_widget.value(),
                    "l_ratio": l_ratio_widget.value(),
                    "fix_center": fix_center_widget.isChecked(),
                    "fix_amplitude": fix_amplitude_widget.isChecked(),
                    "fix_width": fix_width_widget.isChecked(),
                    "fix_l_ratio": fix_l_ratio_widget.isChecked(),
                }
            )
        settings.setValue("peak_rows", peak_rows)

    def _restore_ui_settings(self) -> None:
        settings = self._settings()

        geometry = settings.value("window_geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

        self.file_path_edit.setText(_setting_str(settings, "file_path", ""))
        self.delimiter_combo.setCurrentText(_setting_str(settings, "delimiter", "auto"))
        self.baseline_method_combo.setCurrentText(_setting_str(settings, "baseline_method", "rubberband"))
        self.baseline_roi_edit.setText(_setting_str(settings, "baseline_roi", "[[100, 300], [1800, 2200]]"))
        self.baseline_order_spin.setValue(_setting_int(settings, "baseline_order", 1))
        self.baseline_s_spin.setValue(_setting_float(settings, "baseline_s", 2.0))
        self.baseline_lam_spin.setValue(_setting_float(settings, "baseline_lam", 1e5))
        self.baseline_p_spin.setValue(_setting_float(settings, "baseline_p", 0.01))
        self.baseline_niter_spin.setValue(_setting_int(settings, "baseline_niter", 10))
        self.baseline_ratio_spin.setValue(_setting_float(settings, "baseline_ratio", 0.01))
        self.fit_x_min_spin.setValue(_setting_float(settings, "fit_x_min", 0.0))
        self.fit_x_max_spin.setValue(_setting_float(settings, "fit_x_max", 0.0))
        self.show_peak_labels_checkbox.setChecked(_setting_bool(settings, "show_peak_labels", False))
        self.show_legend_checkbox.setChecked(_setting_bool(settings, "show_legend", False))

        peak_rows = settings.value("peak_rows", [])
        if isinstance(peak_rows, list):
            self._restore_peak_rows(peak_rows)

        last_file_path = settings.value("file_path", "")
        if last_file_path:
            try:
                loaded = load_spectrum(
                    cast(str, last_file_path),
                    delimiter=_setting_str(settings, "delimiter", "auto"),
                    x_column=_setting_int(settings, "x_column", 0),
                    y_column=_setting_int(settings, "y_column", 1),
                )
                self.loaded = loaded
                self.baseline_result = None
                self.fit_result = None
                self._populate_column_combos(loaded.frame.shape[1])
                self.x_column_combo.setCurrentIndex(_setting_int(settings, "x_column", 0))
                self.y_column_combo.setCurrentIndex(_setting_int(settings, "y_column", 1))
                self.fit_x_min_spin.setValue(float(np.min(loaded.x)))
                self.fit_x_max_spin.setValue(float(np.max(loaded.x)))
                self._refresh_controls_enabled(True)
                self.pick_peak_button.setEnabled(False)
                self._draw_raw_plot(loaded.x, loaded.y)
                self.import_info.setText(
                    f"Loaded {Path(cast(str, last_file_path)).name} with {len(loaded.x)} points. Delimiter: {loaded.delimiter}"
                )
            except Exception:
                self.loaded = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # type: ignore[name-defined]
        self._save_ui_settings()
        super().closeEvent(event)

    def _draw_empty_plot(self) -> None:
        for axis in self.canvas.axes:
            axis.clear()
            axis.set_axis_off()
        self._finalize_plot_redraw()

    def _clear_peak_center_picking(self, clear_markers: bool = True) -> None:
        self.picking_peak_centers = False
        self.peak_pick_row_index = 0
        if clear_markers:
            self.selected_peak_centers = []
        if hasattr(self, "pick_peak_button"):
            self.pick_peak_button.blockSignals(True)
            self.pick_peak_button.setChecked(False)
            self.pick_peak_button.blockSignals(False)

    def _toggle_peak_center_picking(self, active: bool) -> None:
        if active and self.peak_table.rowCount() == 0:
            self.pick_peak_button.blockSignals(True)
            self.pick_peak_button.setChecked(False)
            self.pick_peak_button.blockSignals(False)
            self.status.showMessage("Please add at least one peak before picking centers.", 5000)
            return

        if active and self.baseline_result is None:
            self.pick_peak_button.blockSignals(True)
            self.pick_peak_button.setChecked(False)
            self.pick_peak_button.blockSignals(False)
            self.status.showMessage("Apply baseline correction before picking peak centers.", 5000)
            return

        if active:
            self.picking_peak_centers = True
            self.peak_pick_row_index = 0
            self.selected_peak_centers = []
            self.status.showMessage(
                f"Peak picking enabled. Click the corrected subplot to fill {self.peak_table.rowCount()} rows.",
                5000,
            )
        else:
            self.picking_peak_centers = False
            self.status.showMessage("Peak picking stopped.", 3000)

    def _current_fit_bounds(self) -> tuple[float, float] | None:
        if self.fit_range is not None:
            return self.fit_range

        x_min = self.fit_x_min_spin.value()
        x_max = self.fit_x_max_spin.value()
        if x_min == x_max:
            return None
        return (min(x_min, x_max), max(x_min, x_max))

    def _peak_centers_from_table(self) -> list[float]:
        centers: list[float] = []
        for row in range(self.peak_table.rowCount()):
            center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_CENTER))
            centers.append(center_widget.value())
        return centers

    def _clear_peak_marker_artists(self) -> None:
        for artist in self._peak_marker_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._peak_marker_artists = []

    def _draw_peak_center_markers(self, axis: Axes) -> None:
        self._clear_peak_marker_artists()

        if self.peak_table.rowCount() == 0:
            return

        for index in range(self.peak_table.rowCount()):
            center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(index, self.PEAK_COL_CENTER))
            center = center_widget.value()
            line = axis.axvline(center, color="#d95f02", linestyle=":", linewidth=1.2, alpha=0.9)
            self._peak_marker_artists.append(line)

            if self.show_peak_labels_checkbox.isChecked():
                label_text = self._peak_row_label(index)
                label = axis.text(
                    center,
                    0.97,
                    label_text,
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="#d95f02",
                    clip_on=True,
                )
                self._peak_marker_artists.append(label)

    def _populate_peak_row(self, row: int, center: float, amplitude: float) -> None:
        center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_CENTER))
        amplitude_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_AMPLITUDE))
        width_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_WIDTH))

        center_widget.setValue(center)
        amplitude_widget.setValue(amplitude)
        if width_widget.value() <= 0:
            width_widget.setValue(self.DEFAULT_PICK_WIDTH)

    def _apply_fit_result_to_peak_table(self) -> None:
        if self.fit_result is None:
            return

        for row, peak in enumerate(self.fit_result.peaks):
            if row >= self.peak_table.rowCount():
                break

            center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_CENTER))
            amplitude_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_AMPLITUDE))
            width_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_WIDTH))
            l_ratio_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_L_RATIO))

            center_widget.setValue(peak.center)
            amplitude_widget.setValue(peak.amplitude)
            width_widget.setValue(peak.width)
            if peak.l_ratio is not None:
                l_ratio_widget.setValue(peak.l_ratio)

    def _finalize_plot_redraw(self) -> None:
        self.canvas.draw()
        self.toolbar.update()
        self.toolbar.push_current()

    def _on_mouse_move(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            self.cursor_label.setText("x: -, y: -")
            return
        self.cursor_label.setText(f"x: {event.xdata:.3f}, y: {event.ydata:.3f}")

    def load_file_dialog(self) -> None:
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Raman data",
            str(self._initial_data_directory()),
            "Data files (*.txt *.csv *.dat);;All files (*.*)",
        )
        if file_path:
            self.file_path_edit.setText(file_path)

    def _populate_column_combos(self, column_count: int) -> None:
        self.x_column_combo.blockSignals(True)
        self.y_column_combo.blockSignals(True)
        self.x_column_combo.clear()
        self.y_column_combo.clear()
        for index in range(column_count):
            label = f"Column {index + 1}"
            self.x_column_combo.addItem(label, index)
            self.y_column_combo.addItem(label, index)
        self.x_column_combo.setCurrentIndex(0)
        self.y_column_combo.setCurrentIndex(1 if column_count > 1 else 0)
        self.x_column_combo.blockSignals(False)
        self.y_column_combo.blockSignals(False)

    def _on_column_selection_changed(self) -> None:
        if self.loaded is None:
            return
        self.import_info.setText(
            f"Columns selected: x={self.x_column_combo.currentData()}, y={self.y_column_combo.currentData()}"
        )

    def load_spectrum(self) -> None:
        try:
            file_path = self.file_path_edit.text().strip()
            if not file_path:
                raise ValueError("Please choose a data file first.")

            delimiter = self.delimiter_combo.currentText()
            x_column = int(self.x_column_combo.currentData() or 0)
            y_column = int(self.y_column_combo.currentData() or 1)
            loaded = load_spectrum(file_path, delimiter=delimiter, x_column=x_column, y_column=y_column)
            self.loaded = loaded
            self.baseline_result = None
            self.fit_result = None
            self._clear_peak_center_picking()

            column_count = loaded.frame.shape[1]
            self._populate_column_combos(column_count)
            self.x_column_combo.setCurrentIndex(x_column)
            self.y_column_combo.setCurrentIndex(y_column)

            self.fit_x_min_spin.setValue(float(np.min(loaded.x)))
            self.fit_x_max_spin.setValue(float(np.max(loaded.x)))

            self.import_info.setText(
                f"Loaded {Path(file_path).name} with {len(loaded.x)} points. Delimiter: {loaded.delimiter}"
            )
            self._refresh_controls_enabled(True)
            self.pick_peak_button.setEnabled(False)
            self._draw_raw_plot(loaded.x, loaded.y)
            self._remember_data_directory(file_path)
            self._save_ui_settings()
            self.status.showMessage("Spectrum loaded successfully.", 5000)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))

    def _baseline_settings(self) -> BaselineSettings:
        settings = BaselineSettings()
        settings.method = self.baseline_method_combo.currentText()
        settings.roi = parse_roi_text(self.baseline_roi_edit.text())
        settings.polynomial_order = self.baseline_order_spin.value()
        settings.s = self.baseline_s_spin.value()
        settings.lam = self.baseline_lam_spin.value()
        settings.p = self.baseline_p_spin.value()
        settings.niter = self.baseline_niter_spin.value()
        settings.ratio = self.baseline_ratio_spin.value()
        return settings

    def apply_baseline(self) -> None:
        if self.loaded is None:
            QtWidgets.QMessageBox.information(self, "No data", "Load a spectrum first.")
            return

        try:
            settings = self._baseline_settings()
            self.baseline_result = apply_baseline(self.loaded.x, self.loaded.y, settings)
            self._draw_baseline_plot(self.baseline_result)
            self.pick_peak_button.setEnabled(True)
            self.status.showMessage("Baseline correction completed.", 5000)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Baseline correction failed", str(exc))

    def update_fit_range(self) -> None:
        if self.loaded is None:
            return
        x_min = self.fit_x_min_spin.value()
        x_max = self.fit_x_max_spin.value()
        self.fit_range = (min(x_min, x_max), max(x_min, x_max))
        self._redraw_current_state()

    def collect_peak_guesses(self) -> list[PeakGuess]:
        guesses: list[PeakGuess] = []
        for row in range(self.peak_table.rowCount()):
            name_widget = cast(QtWidgets.QLineEdit, self.peak_table.cellWidget(row, self.PEAK_COL_NAME))
            shape_widget = cast(QtWidgets.QComboBox, self.peak_table.cellWidget(row, self.PEAK_COL_SHAPE))
            center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_CENTER))
            fix_center_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_CENTER))
            amplitude_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_AMPLITUDE))
            fix_amplitude_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_AMPLITUDE))
            width_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_WIDTH))
            fix_width_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_WIDTH))
            l_ratio_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(row, self.PEAK_COL_L_RATIO))
            fix_l_ratio_widget = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, self.PEAK_COL_FIX_L_RATIO))

            shape = cast(PeakShape, shape_widget.currentText())
            center = center_widget.value()
            amplitude = amplitude_widget.value()
            width = width_widget.value()
            l_ratio = l_ratio_widget.value()
            guesses.append(
                PeakGuess(
                    shape=shape,
                    center=center,
                    amplitude=amplitude,
                    width=width,
                    name=name_widget.text().strip(),
                    name_is_custom=self.peak_name_is_custom[row] if row < len(self.peak_name_is_custom) else False,
                    l_ratio=l_ratio,
                    fix_center=fix_center_widget.isChecked(),
                    fix_amplitude=fix_amplitude_widget.isChecked(),
                    fix_width=fix_width_widget.isChecked(),
                    fix_l_ratio=fix_l_ratio_widget.isChecked(),
                )
            )
        return guesses

    def _on_canvas_click(self, event) -> None:
        if not self.picking_peak_centers or self.loaded is None or self.baseline_result is None:
            return

        baseline_axis = self.canvas.axes[1]
        if event.inaxes is not baseline_axis:
            return

        fit_bounds = self._current_fit_bounds()
        if fit_bounds is None:
            self.status.showMessage("Set a valid fit range before picking peak centers.", 5000)
            return

        if event.xdata is None:
            return

        x_value = float(event.xdata)
        if not (fit_bounds[0] <= x_value <= fit_bounds[1]):
            self.status.showMessage(
                f"Click inside the fit range [{fit_bounds[0]:.3f}, {fit_bounds[1]:.3f}] to pick a peak center.",
                5000,
            )
            return

        if self.peak_pick_row_index >= self.peak_table.rowCount():
            self._clear_peak_center_picking()
            self.status.showMessage("Peak center picking is already complete.", 5000)
            return

        amplitude = float(np.interp(x_value, self.baseline_result.x, self.baseline_result.corrected))
        self._populate_peak_row(self.peak_pick_row_index, x_value, amplitude)
        self.selected_peak_centers.append(x_value)
        self.peak_pick_row_index += 1

        self._redraw_current_state()

        if self.peak_pick_row_index >= self.peak_table.rowCount():
            self._clear_peak_center_picking(clear_markers=False)
            self.status.showMessage("Peak center picking completed.", 5000)
        else:
            self.status.showMessage(
                f"Picked peak {self.peak_pick_row_index} of {self.peak_table.rowCount()}.",
                3000,
            )

    def _validate_peak_guesses(self, fit_x_min: float, fit_x_max: float, guesses: list[PeakGuess]) -> list[str]:
        issues: list[str] = []

        if fit_x_min >= fit_x_max:
            issues.append("The fitting range minimum must be smaller than the maximum.")

        if self.loaded is None:
            issues.append("No spectrum is loaded.")
            return issues

        spectrum_min = float(np.min(self.loaded.x))
        spectrum_max = float(np.max(self.loaded.x))
        if fit_x_min < spectrum_min or fit_x_max > spectrum_max:
            issues.append(
                f"The fitting range must stay inside the loaded spectrum range [{spectrum_min:.3f}, {spectrum_max:.3f}]."
            )

        for index, guess in enumerate(guesses, start=1):
            label = self._peak_row_label(index - 1)
            if not (fit_x_min <= guess.center <= fit_x_max):
                issues.append(f"{label} center ({guess.center:.3f}) must be inside the fitting range.")
            if guess.amplitude < 0:
                issues.append(f"{label} amplitude must be non-negative.")
            if guess.width <= 0:
                issues.append(f"{label} width must be positive.")
            if not (0.0 <= guess.l_ratio <= 1.0):
                issues.append(f"{label} L ratio must be between 0 and 1.")

        return issues

    def _warn_if_fit_range_is_wide(self, fit_width: float, guesses: list[PeakGuess]) -> None:
        average_width = float(np.mean([guess.width for guess in guesses])) if guesses else 0.0
        if average_width > 0 and fit_width > 20.0 * average_width:
            QtWidgets.QMessageBox.warning(
                self,
                "Wide fitting range",
                "The selected fitting range is much wider than the initial peak widths. Consider narrowing it for more stable fitting.",
            )

    def fit_peak_model(self) -> None:
        if self.loaded is None:
            QtWidgets.QMessageBox.information(self, "No data", "Load a spectrum first.")
            return

        if self.peak_table.rowCount() == 0:
            QtWidgets.QMessageBox.information(self, "No peaks", "Please add at least one peak before fitting.")
            return

        try:
            source_x = self.baseline_result.x if self.baseline_result is not None else self.loaded.x
            source_y = self.baseline_result.corrected if self.baseline_result is not None else self.loaded.y
            if source_x.size == 0:
                raise ValueError("No data available for fitting.")

            x_min, x_max = self.fit_range or (float(source_x.min()), float(source_x.max()))
            guesses = self.collect_peak_guesses()
            issues = self._validate_peak_guesses(x_min, x_max, guesses)
            if issues:
                QtWidgets.QMessageBox.warning(self, "Cannot fit peaks", "\n".join(issues))
                return

            self._warn_if_fit_range_is_wide(x_max - x_min, guesses)

            fit_x, fit_y = crop_range(source_x, source_y, x_min, x_max)
            if fit_x.size < 5:
                raise ValueError("The selected fitting range is too small.")

            self.current_fit_x = fit_x
            self.current_fit_y = fit_y
            self.fit_result = fit_peaks(fit_x, fit_y, guesses)

            self._populate_results_table()
            self._apply_fit_result_to_peak_table()
            self._redraw_current_state()
            self._save_ui_settings()
            self.status.showMessage("Peak fitting completed.", 5000)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Peak fitting failed", f"{exc}\n\nCheck peak guesses and fit range.")

    def _populate_results_table(self) -> None:
        if self.fit_result is None:
            self.results_table.setRowCount(0)
            self.metrics_label.setText("R²: -, RMSE: -, RSS: -")
            return

        result = self.fit_result
        self.results_table.setRowCount(len(result.peaks))
        for row, peak in enumerate(result.peaks):
            values = [
                str(peak.index),
                peak.shape,
                f"{peak.center:.6f}",
                f"{peak.amplitude:.6f}",
                f"{peak.width:.6f}",
                "" if peak.l_ratio is None else f"{peak.l_ratio:.6f}",
                f"{peak.area:.6f}",
                "" if peak.center_stderr is None else f"{peak.center_stderr:.6f}",
                "" if peak.amplitude_stderr is None else f"{peak.amplitude_stderr:.6f}",
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.results_table.setItem(row, column, item)

        self.metrics_label.setText(
            f"R²: {result.r2:.6f}, RMSE: {result.rmse:.6f}, RSS: {result.rss:.6f}"
        )

    def _redraw_current_state(self) -> None:
        if self.loaded is None:
            return

        if self.baseline_result is None:
            self._draw_raw_plot(self.loaded.x, self.loaded.y)
            return

        if self.fit_result is None or self.current_fit_x is None:
            self._draw_baseline_plot(self.baseline_result)
            return

        self._draw_fit_plot(self.baseline_result, self.fit_result, self.fit_range)

    def _draw_raw_plot(self, x: np.ndarray, y: np.ndarray) -> None:
        raw_axis, baseline_axis, fit_axis = self.canvas.axes
        self._clear_peak_marker_artists()
        for axis in (baseline_axis, fit_axis):
            axis.clear()
        raw_axis.clear()
        raw_axis.plot(x, y, color="black", linewidth=1, label="Raw")
        raw_axis.set_title("Raw Raman Spectrum")
        raw_axis.set_ylabel("Intensity, a.u.")
        raw_axis.grid(True, alpha=0.2)
        raw_axis.set_xlim(float(np.min(x)), float(np.max(x)))
        if self.show_legend_checkbox.isChecked():
            raw_axis.legend(loc="best", frameon=False, fontsize=8)
        baseline_axis.set_axis_off()
        fit_axis.set_axis_off()
        self._finalize_plot_redraw()

    def _draw_baseline_plot(self, baseline_result: BaselineResult) -> None:
        raw_axis, baseline_axis, fit_axis = self.canvas.axes
        self._clear_peak_marker_artists()
        raw_axis.clear()
        baseline_axis.clear()
        fit_axis.clear()

        raw_axis.plot(baseline_result.x, baseline_result.raw_y, color="0.25", linewidth=1, label="Raw")
        raw_axis.plot(baseline_result.x, baseline_result.baseline, color="#d95f02", linewidth=1.5, label="Baseline")
        raw_axis.set_title("Raw Spectrum and Baseline")
        raw_axis.set_ylabel("Intensity, a.u.")
        raw_axis.grid(True, alpha=0.2)
        raw_axis.set_xlim(float(np.min(baseline_result.x)), float(np.max(baseline_result.x)))
        if self.show_legend_checkbox.isChecked():
            raw_axis.legend(loc="best", frameon=False, fontsize=8)

        baseline_axis.plot(baseline_result.x, baseline_result.corrected, color="black", linewidth=1, label="Corrected")
        self._draw_peak_center_markers(baseline_axis)
        baseline_axis.set_ylabel("Intensity, a.u.")
        baseline_axis.set_title("Baseline-Corrected Spectrum")
        baseline_axis.grid(True, alpha=0.2)
        baseline_axis.set_xlim(float(np.min(baseline_result.x)), float(np.max(baseline_result.x)))
        if self.show_legend_checkbox.isChecked():
            baseline_axis.legend(loc="best", frameon=False, fontsize=8)

        fit_axis.set_axis_off()
        self._finalize_plot_redraw()

    def _draw_fit_plot(self, baseline_result: BaselineResult, fit_result, fit_range: tuple[float, float] | None) -> None:
        raw_axis, baseline_axis, fit_axis = self.canvas.axes
        self._clear_peak_marker_artists()
        raw_axis.clear()
        baseline_axis.clear()
        fit_axis.clear()

        raw_axis.plot(baseline_result.x, baseline_result.raw_y, color="0.3", linewidth=1, label="Raw")
        raw_axis.plot(baseline_result.x, baseline_result.baseline, color="#d95f02", linewidth=1.5, label="Baseline")
        raw_axis.set_title("Raw Spectrum, Baseline, and Fit Range")
        raw_axis.set_ylabel("Intensity, a.u.")
        raw_axis.grid(True, alpha=0.2)
        raw_axis.set_xlim(float(np.min(baseline_result.x)), float(np.max(baseline_result.x)))
        if self.show_legend_checkbox.isChecked():
            raw_axis.legend(loc="best", frameon=False, fontsize=8)

        corrected_x = baseline_result.x
        corrected_y = baseline_result.corrected
        baseline_axis.plot(corrected_x, corrected_y, color="black", linewidth=1, label="Corrected")
        baseline_axis.plot(fit_result.x, fit_result.total, color="#1b9e77", linewidth=2, label="Total fit")
        for _, component in zip(fit_result.peaks, fit_result.components, strict=True):
            baseline_axis.plot(fit_result.x, component, linestyle="--", linewidth=1, alpha=0.8)
        self._draw_peak_center_markers(baseline_axis)
        if fit_range is not None:
            baseline_axis.axvspan(fit_range[0], fit_range[1], color="#7570b3", alpha=0.12)
        if self.show_legend_checkbox.isChecked():
            baseline_axis.legend(loc="best", frameon=False, fontsize=8)
        baseline_axis.set_title("Baseline-Corrected Spectrum and Peak Fit")
        baseline_axis.set_ylabel("Intensity, a.u.")
        baseline_axis.grid(True, alpha=0.2)
        baseline_axis.set_xlim(float(np.min(baseline_result.x)), float(np.max(baseline_result.x)))

        fit_axis.plot(fit_result.x, fit_result.residual, color="#e7298a", linewidth=1, marker=None)
        fit_axis.axhline(0.0, color="0.5", linewidth=0.8)
        fit_axis.set_title("Residual")
        fit_axis.set_xlabel("Raman shift, cm$^{-1}$")
        fit_axis.set_ylabel("Residual")
        fit_axis.grid(True, alpha=0.2)
        if fit_range is not None:
            fit_axis.set_xlim(fit_range[0], fit_range[1])
        else:
            fit_axis.set_xlim(float(np.min(fit_result.x)), float(np.max(fit_result.x)))

        self._finalize_plot_redraw()

    def export_processed_data(self) -> None:
        if self.loaded is None:
            return

        default_name = self.loaded.source_path.with_name(f"{self.loaded.source_path.stem}_processed.csv")
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export processed spectrum",
            str(default_name),
            "CSV files (*.csv)",
        )
        if not file_path:
            return

        frame = build_processed_spectrum_frame(self.loaded, self.baseline_result, self.fit_result)
        frame.to_csv(file_path, index=False)
        self.status.showMessage(f"Exported processed data to {file_path}", 5000)

    def export_peak_parameters(self) -> None:
        if self.fit_result is None:
            QtWidgets.QMessageBox.information(self, "No fit available", "Fit peaks before exporting parameters.")
            return

        loaded = self.loaded
        if loaded is None:
            return

        default_name = loaded.source_path.with_name(f"{loaded.source_path.stem}_peak_parameters.csv")
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export peak parameters",
            str(default_name),
            "CSV files (*.csv)",
        )
        if not file_path:
            return

        rows = []
        for peak in self.fit_result.peaks:
            rows.append(
                {
                    "peak_index": peak.index,
                    "name": peak.name,
                    "shape": peak.shape,
                    "center": peak.center,
                    "amplitude": peak.amplitude,
                    "width": peak.width,
                    "l_ratio": peak.l_ratio,
                    "fixed_center": peak.fixed_center,
                    "fixed_amplitude": peak.fixed_amplitude,
                    "fixed_width": peak.fixed_width,
                    "fixed_l_ratio": peak.fixed_l_ratio,
                    "area": peak.area,
                    "center_stderr": peak.center_stderr,
                    "amplitude_stderr": peak.amplitude_stderr,
                    "width_stderr": peak.width_stderr,
                    "l_ratio_stderr": peak.l_ratio_stderr,
                }
            )
        pd.DataFrame(rows).to_csv(file_path, index=False)
        self.status.showMessage(f"Exported peak parameters to {file_path}", 5000)

    def export_plot(self) -> None:
        if self.loaded is None:
            return

        default_name = self.loaded.source_path.with_name(f"{self.loaded.source_path.stem}_analysis.png")
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export plot",
            str(default_name),
            "PNG files (*.png);;PDF files (*.pdf)",
        )
        if not file_path:
            return

        self.canvas.figure.savefig(file_path, dpi=200)
        self.status.showMessage(f"Exported plot to {file_path}", 5000)


def main() -> None:
    app = QtWidgets.QApplication([])
    window = RamanAnalyzerWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()

