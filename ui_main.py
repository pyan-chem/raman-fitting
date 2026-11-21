from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, floor
from pathlib import Path
import re
from typing import cast

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_qt import NavigationToolbar2QT as NavigationToolbar
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.widgets import SpanSelector
from PySide6 import QtCore, QtGui, QtWidgets

from data_loader import load_spectrum, read_spectrum_table
from fitting import CENTER_BOUND_OFFSET, WIDTH_LOWER_BOUND, WIDTH_UPPER_BOUND, fit_peaks
from models import BaselineResult, BaselineSettings, FitResult, LoadedSpectrum, PeakGuess, PeakShape, PeakTemplate, SpectrumType
from processing import apply_baseline, crop_range, parse_roi_text
from templates import PeakTemplateParseError, PeakTemplateParseResult, parse_peak_template_csv, unique_template_name


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        self.figure = Figure(figsize=(8, 5), layout="constrained")
        self.rows = self.figure.add_gridspec(5, 1)
        spectrum = self.figure.add_subplot(self.rows[:])
        self.axes = (spectrum, self.figure.add_subplot(self.rows[-1], sharex=spectrum))
        super().__init__(self.figure)

    def show_residual(self, visible: bool) -> None:
        spectrum, residual = self.axes
        spectrum.set_subplotspec(self.rows[:-1] if visible else self.rows[:])
        residual.set_visible(visible)
        spectrum.tick_params(labelbottom=not visible)


class SpectrumToolbar(NavigationToolbar):
    toolitems = tuple(item for item in NavigationToolbar.toolitems if item[3] != "save_figure")


def _scroll_past_input(widget: QtWidgets.QWidget, event: QtGui.QWheelEvent) -> None:
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QtWidgets.QAbstractScrollArea):
            viewport = parent.viewport()
            forwarded = QtGui.QWheelEvent(
                viewport.mapFromGlobal(event.globalPosition()), event.globalPosition(),
                event.pixelDelta(), event.angleDelta(), event.buttons(), event.modifiers(),
                event.phase(), event.inverted(),
            )
            QtWidgets.QApplication.sendEvent(viewport, forwarded)
            if forwarded.isAccepted():
                event.accept()
                return
        parent = parent.parentWidget()
    event.ignore()


class NumberInput(QtWidgets.QDoubleSpinBox):
    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _scroll_past_input(self, event)


class IntegerInput(QtWidgets.QSpinBox):
    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _scroll_past_input(self, event)


class ChoiceInput(QtWidgets.QComboBox):
    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        _scroll_past_input(self, event)


class ScrollOnlyTabBar(QtWidgets.QTabBar):
    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        event.ignore()


@dataclass
class PeakDrag:
    row: int
    anchor_x: float
    anchor_pixel: float
    original_center: float
    center: float


class SettingsTabs(QtWidgets.QTabWidget):
    _content_height: int | None = None

    def set_content_height(self, height: int) -> None:
        if self._content_height != height:
            self._content_height = height
            self.setMaximumHeight(height)
            self.updateGeometry()

    def sizeHint(self) -> QtCore.QSize:
        hint = super().sizeHint()
        if self._content_height is not None:
            hint.setHeight(self._content_height)
        return hint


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


def _component_column_names(fit_result: FitResult, reserved: set[str]) -> list[str]:
    names: list[str] = []
    used = set(reserved)

    for index, _ in enumerate(fit_result.component_curves, start=1):
        fallback = f"peak_{index}"
        raw_name = ""
        if index - 1 < len(fit_result.peaks):
            raw_name = fit_result.peaks[index - 1].name

        base_name = _sanitize_component_column_name(raw_name, fallback)
        candidate = base_name
        count = 1
        while candidate in used:
            count += 1
            candidate = f"{base_name}_{count}"
        used.add(candidate)
        names.append(candidate)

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

    if loaded.spectrum_type == "raman":
        columns = {
            "raman_shift": x,
            "raw_intensity": raw_y,
            "baseline": baseline,
            "corrected_intensity": corrected,
        }
    else:
        columns = {"wavenumber_cm-1": x}
        if loaded.spectrum_type == "ir_transmittance":
            columns["raw_transmittance_percent"] = raw_y
        columns["input_absorbance"] = loaded.analysis_y
        columns["baseline_absorbance"] = baseline
        columns["corrected_absorbance"] = corrected

    if fit_result is None:
        # Keep the processed export focused on baseline outputs when no fit exists.
        return pd.DataFrame(columns)

    fitted_total = np.interp(x, fit_result.x, fit_result.total, left=np.nan, right=np.nan)
    residual = np.interp(x, fit_result.x, fit_result.residual, left=np.nan, right=np.nan)
    columns["fitted_total"] = fitted_total
    columns["residual"] = residual

    component_names = _component_column_names(fit_result, set(columns))
    for column_name, component_curve in zip(component_names, fit_result.component_curves, strict=True):
        columns[column_name] = np.interp(x, fit_result.x, component_curve, left=np.nan, right=np.nan)

    return pd.DataFrame(columns)


class RamanAnalyzerWindow(QtWidgets.QMainWindow):
    SETTINGS_ORGANIZATION = "Copilot"
    SETTINGS_APPLICATION = "RamanAnalyzer"
    LAST_DATA_DIRECTORY_KEY = "last_data_directory"
    DEFAULT_PEAK_WIDTH = 3.0
    ROI_METHODS = {"poly", "spline"}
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
        self.setWindowTitle("Raman / IR Spectrum Analyzer")
        self.resize(1240, 780)

        self.loaded: LoadedSpectrum | None = None
        self.baseline_result: BaselineResult | None = None
        self.fit_result: FitResult | None = None
        self.fit_range: tuple[float, float] | None = None
        self.fit_outdated = False
        self.applied_baseline_settings: BaselineSettings | None = None
        self._peak_drag: PeakDrag | None = None
        self.peak_name_is_custom: list[bool] = []
        self.templates: list[PeakTemplate] = []
        self._preview_source: tuple[str, str, int, int] | None = None
        self._preserve_plot_limits = True
        self._plot_context: tuple[int, int, int, int] | None = None
        self._peak_markers: list[Line2D] = []
        self._fit_components: list[Line2D] = []
        self._peak_labels: list[Text] = []

        self._build_ui()
        self._connect_events()
        self._restore_ui_settings()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        self.action_bar = QtWidgets.QHBoxLayout()
        layout.addLayout(self.action_bar)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter)

        sidebar = QtWidgets.QWidget()
        sidebar.setMinimumWidth(275)
        sidebar.setMaximumWidth(345)
        self.sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        self.sidebar_layout.setContentsMargins(0, 0, 3, 0)
        self.settings_tabs = SettingsTabs()
        self.settings_tabs.setTabBar(ScrollOnlyTabBar())
        self.sidebar_layout.addWidget(self.settings_tabs)
        self._build_sidebar_summary()
        splitter.addWidget(sidebar)
        right_panel = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        right_panel.setChildrenCollapsible(False)
        plot_panel = QtWidgets.QWidget()
        plot_layout = QtWidgets.QVBoxLayout(plot_panel)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = MplCanvas()
        self.canvas.setMinimumSize(300, 215)
        self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.canvas.installEventFilter(self)
        self.toolbar = SpectrumToolbar(self.canvas, self)
        plot_header = QtWidgets.QHBoxLayout()
        plot_header.addWidget(self.toolbar, 1)
        self.plot_view = ChoiceInput()
        self.plot_view.addItems(["Analysis view", "Input / baseline"])
        self.plot_view.setToolTip("Choose the curves shown on the spectrum plot.")
        plot_header.addWidget(self.plot_view)
        full_view = QtWidgets.QToolButton()
        full_view.setText("Full view")
        full_view.setToolTip("Reset X and Y to show all data in the current plot view")
        full_view.clicked.connect(self._reset_plot_view)
        plot_header.addWidget(full_view)
        plot_layout.addLayout(plot_header)
        plot_layout.addWidget(self.canvas, 1)
        right_panel.addWidget(plot_panel)
        self.data_tabs = QtWidgets.QTabWidget()
        self.data_tabs.setTabBar(ScrollOnlyTabBar())
        self.data_tabs.setMinimumHeight(170)
        right_panel.addWidget(self.data_tabs)
        right_panel.setStretchFactor(0, 1)
        right_panel.setSizes([490, 220])
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([324, 871])

        self.sample_label = QtWidgets.QLabel("No spectrum loaded")
        self.sample_label.setMinimumWidth(0)
        self.sample_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.action_bar.addWidget(self.sample_label, 1)
        self._build_file_group()
        self._build_baseline_group()
        self._build_fit_group()
        self._build_results_group()
        self._build_export_group()

        self.status = self.statusBar()
        self.workflow_status = QtWidgets.QLabel("Choose a spectrum to begin.")
        self.status.addWidget(self.workflow_status, 1)
        self.cursor_label = QtWidgets.QLabel("x: -, y: -")
        self.status.addPermanentWidget(self.cursor_label)

        self._refresh_controls_enabled(False)
        self._draw_empty_plot()

    def _build_sidebar_summary(self) -> None:
        self.spectrum_summary = QtWidgets.QGroupBox("Loaded spectrum")
        summary_layout = QtWidgets.QVBoxLayout(self.spectrum_summary)
        self.spectrum_details = QtWidgets.QLabel()
        self.spectrum_details.setWordWrap(True)
        summary_layout.addWidget(self.spectrum_details)
        self.spectrum_summary.hide()
        self.sidebar_layout.addWidget(self.spectrum_summary)

        self.peak_panel = QtWidgets.QGroupBox("Fit peaks")
        peak_layout = QtWidgets.QVBoxLayout(self.peak_panel)
        self.peak_list = QtWidgets.QListWidget()
        self.peak_list.setMinimumHeight(72)
        self.peak_list.setUniformItemSizes(True)
        self.peak_list.setAlternatingRowColors(True)
        peak_layout.addWidget(self.peak_list, 1)

        self.selected_center_spin = NumberInput()
        self.selected_center_spin.setDecimals(4)
        self.selected_center_spin.setRange(-1e9, 1e9)
        self.selected_center_spin.setSpecialValueText("—")
        self.selected_center_spin.setKeyboardTracking(False)
        selected = QtWidgets.QFormLayout()
        selected.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        selected.addRow("Center (cm⁻¹)", self.selected_center_spin)
        peak_layout.addLayout(selected)
        self.peak_edit_hint = QtWidgets.QLabel("Select a peak to adjust its center.")
        self.peak_edit_hint.setWordWrap(True)
        peak_layout.addWidget(self.peak_edit_hint)
        self.peak_panel.hide()
        self.sidebar_layout.addWidget(self.peak_panel, 1)
        self.sidebar_layout.addStretch(1)

    def _add_settings_tab(self, page: QtWidgets.QWidget, title: str) -> None:
        scroll = QtWidgets.QScrollArea()
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.settings_tabs.addTab(scroll, title)
        page.installEventFilter(self)
        scroll.viewport().installEventFilter(self)
        self._fit_settings_page()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        event_type = event.type()
        if event_type in {QtCore.QEvent.Type.LayoutRequest, QtCore.QEvent.Type.Resize}:
            current = self.settings_tabs.currentWidget()
            if current is not None and (
                (watched is current.widget() and event_type == QtCore.QEvent.Type.LayoutRequest)
                or (watched is current.viewport() and event_type == QtCore.QEvent.Type.Resize)
            ):
                self._fit_settings_page()
        elif event_type == QtCore.QEvent.Type.MouseButtonPress:
            row = watched.property("peak_row")
            if row is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
                self.peak_table.selectRow(row)
        elif event_type == QtCore.QEvent.Type.FocusOut and watched is self.canvas:
            self._cancel_peak_drag()
        return super().eventFilter(watched, event)

    def _fit_settings_page(self) -> None:
        scroll = self.settings_tabs.currentWidget()
        if scroll is None:
            return
        page = scroll.widget()
        height = page.sizeHint().height()
        if page.layout().hasHeightForWidth():
            width = max(scroll.viewport().width(), self.settings_tabs.width() - 8)
            height = max(height, page.layout().totalHeightForWidth(width))
        height += self.settings_tabs.tabBar().sizeHint().height() + 14
        self.settings_tabs.set_content_height(height)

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
        group = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(group)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)

        file_row = QtWidgets.QHBoxLayout()
        file_row.setContentsMargins(0, 0, 0, 0)
        self.file_path_edit = QtWidgets.QLineEdit()
        self.file_path_edit.setPlaceholderText("Choose or enter a file")
        self.file_path_edit.setMinimumWidth(0)
        self.file_path_edit.editingFinished.connect(self._preview_import)
        browse_button = QtWidgets.QPushButton("Browse…")
        browse_button.clicked.connect(self.load_file_dialog)
        file_row.addWidget(self.file_path_edit)
        file_row.addWidget(browse_button)
        file_widget = QtWidgets.QWidget()
        file_widget.setLayout(file_row)

        self.delimiter_combo = ChoiceInput()
        self.delimiter_combo.addItems(["auto", "comma", "tab", "semicolon", "space"])
        self.delimiter_combo.currentTextChanged.connect(self._preview_import)
        self.spectrum_type_combo = ChoiceInput()
        self.spectrum_type_combo.addItem("Raman", "raman")
        self.spectrum_type_combo.addItem("IR · Absorbance", "ir_absorbance")
        self.spectrum_type_combo.addItem("IR · % Transmittance", "ir_transmittance")
        self.spectrum_type_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.spectrum_type_combo.setMinimumContentsLength(15)
        self.spectrum_type_combo.currentIndexChanged.connect(self._on_import_type_changed)
        self.transmittance_note = QtWidgets.QLabel("Baseline correction and fitting use absorbance converted from %T.")
        self.transmittance_note.setWordWrap(True)
        self.transmittance_note.hide()

        self.x_column_combo = ChoiceInput()
        self.y_column_combo = ChoiceInput()
        self.x_column_combo.currentIndexChanged.connect(self._on_column_selection_changed)
        self.y_column_combo.currentIndexChanged.connect(self._on_column_selection_changed)

        load_button = QtWidgets.QPushButton("Load Spectrum")
        load_button.clicked.connect(self.load_spectrum)

        self.import_info = QtWidgets.QLabel("No file loaded.")
        self.import_info.setWordWrap(True)
        self.import_preview = QtWidgets.QTableWidget()
        self.import_preview.setMinimumHeight(140)
        self.import_preview.setMaximumHeight(165)
        self.import_preview.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.import_preview.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.import_preview.horizontalHeader().setDefaultSectionSize(83)
        self.import_preview.verticalHeader().hide()
        self.axis_direction_checkbox = QtWidgets.QCheckBox("Descending X axis")
        self.axis_direction_checkbox.setToolTip("Display descending wavenumber. CSV rows remain in ascending order.")
        self.axis_direction_checkbox.toggled.connect(self._reset_plot_view)
        self.axis_direction_checkbox.hide()

        form.addRow(file_widget)
        form.addRow("Spectrum", self.spectrum_type_combo)
        form.addRow(self.transmittance_note)
        form.addRow("Delimiter", self.delimiter_combo)
        form.addRow("X column", self.x_column_combo)
        form.addRow("Y column", self.y_column_combo)
        form.addRow(self.import_preview)
        form.addRow(load_button)
        form.addRow(self.import_info)
        form.addRow(self.axis_direction_checkbox)

        self._add_settings_tab(group, "Import")

    def _build_baseline_group(self) -> None:
        group = QtWidgets.QWidget()
        self.baseline_form = form = QtWidgets.QFormLayout(group)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)

        self.baseline_method_combo = ChoiceInput()
        self.baseline_method_combo.addItems(["rubberband", "poly", "spline", "als", "arPLS"])

        self.baseline_roi_edit = QtWidgets.QLineEdit()
        self.baseline_roi_edit.setPlaceholderText("Full spectrum")
        self.baseline_roi_edit.setToolTip("Enter pairs such as [[900, 930], [1060, 1100]] or drag intervals on the plot.")
        self.baseline_roi_button = QtWidgets.QPushButton("Select intervals")
        self.baseline_roi_button.setToolTip("Drag across the spectrum to add one or more baseline intervals.")
        self.baseline_roi_button.setCheckable(True)
        self.clear_roi_button = QtWidgets.QPushButton("Clear intervals")
        self.clear_roi_button.clicked.connect(self.baseline_roi_edit.clear)
        self.baseline_status = QtWidgets.QLabel("Baseline correction is optional.")
        self.baseline_status.setWordWrap(True)
        self.baseline_order_spin = IntegerInput()
        self.baseline_order_spin.setRange(0, 12)
        self.baseline_order_spin.setValue(1)
        self.baseline_order_spin.setToolTip("Polynomial degree. Use at least degree + 1 distinct X values.")
        self.baseline_s_spin = NumberInput()
        self.baseline_s_spin.setRange(0.0, 1e6)
        self.baseline_s_spin.setDecimals(3)
        self.baseline_s_spin.setValue(2.0)
        self.baseline_s_spin.setToolTip("Spline smoothing. Zero interpolates the selected points and requires distinct X values.")
        self.baseline_lam_spin = NumberInput()
        self.baseline_lam_spin.setRange(1.0, 1e12)
        self.baseline_lam_spin.setDecimals(1)
        self.baseline_lam_spin.setValue(1e5)
        self.baseline_lam_spin.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.baseline_lam_spin.setGroupSeparatorShown(True)
        self.baseline_lam_spin.setToolTip("Smoothness penalty. Larger values produce a smoother baseline.")
        self.baseline_p_spin = NumberInput()
        self.baseline_p_spin.setDecimals(6)
        self.baseline_p_spin.setRange(1e-6, 1 - 1e-6)
        self.baseline_p_spin.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.baseline_p_spin.setValue(0.01)
        self.baseline_p_spin.setToolTip("ALS weight for points above the baseline. Smaller values favor a lower baseline for positive peaks.")
        self.baseline_niter_spin = IntegerInput()
        self.baseline_niter_spin.setRange(1, 500)
        self.baseline_niter_spin.setValue(10)
        self.baseline_niter_spin.setToolTip("Number of ALS reweighting passes.")
        self.baseline_ratio_spin = NumberInput()
        self.baseline_ratio_spin.setDecimals(6)
        self.baseline_ratio_spin.setRange(1e-6, 1 - 1e-6)
        self.baseline_ratio_spin.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.baseline_ratio_spin.setValue(0.01)
        self.baseline_ratio_spin.setToolTip("arPLS relative stopping tolerance. Smaller values require closer convergence.")

        self.apply_baseline_button = QtWidgets.QPushButton("Apply Baseline")
        self.apply_baseline_button.clicked.connect(self.apply_baseline)
        self.remove_baseline_button = QtWidgets.QPushButton("Remove baseline")
        self.remove_baseline_button.clicked.connect(self._remove_baseline)

        form.addRow("Method", self.baseline_method_combo)
        form.addRow("ROI ranges", self.baseline_roi_edit)
        form.addRow(self.baseline_roi_button)
        form.addRow(self.clear_roi_button)
        form.addRow("Polynomial order", self.baseline_order_spin)
        form.addRow("Spline s", self.baseline_s_spin)
        form.addRow("Smoothness λ", self.baseline_lam_spin)
        form.addRow("ALS p", self.baseline_p_spin)
        form.addRow("ALS iterations", self.baseline_niter_spin)
        form.addRow("arPLS tolerance", self.baseline_ratio_spin)
        form.addRow(self.apply_baseline_button)
        form.addRow(self.remove_baseline_button)
        form.addRow(self.baseline_status)

        self._add_settings_tab(group, "Baseline")

    def _build_fit_group(self) -> None:
        settings = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(settings)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)

        self.fit_x_min_spin = NumberInput()
        self.fit_x_max_spin = NumberInput()
        for spin in (self.fit_x_min_spin, self.fit_x_max_spin):
            spin.setDecimals(4)
            spin.setRange(-1e9, 1e9)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.update_fit_range)
        self.fit_range_button = QtWidgets.QPushButton("Select fit range")
        self.fit_range_button.setCheckable(True)
        self.reset_range_button = QtWidgets.QPushButton("Reset to full range")
        self.reset_range_button.clicked.connect(self._reset_fit_range)
        self.fit_source_label = QtWidgets.QLabel()
        self.fit_source_label.setWordWrap(True)
        form.addRow("Minimum", self.fit_x_min_spin)
        form.addRow("Maximum", self.fit_x_max_spin)
        form.addRow(self.fit_range_button)
        form.addRow(self.reset_range_button)
        form.addRow(self.fit_source_label)

        self.peak_table = QtWidgets.QTableWidget(0, self.PEAK_TABLE_COLUMNS)
        self.peak_table.setHorizontalHeaderLabels(
            ["Name", "Shape", "Center", "🔒", "Amplitude", "🔒", "Width", "🔒", "L ratio", "🔒"]
        )
        header = self.peak_table.horizontalHeader()
        header.setMinimumSectionSize(28)
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        for col, parameter in (
            (self.PEAK_COL_FIX_CENTER, "center"),
            (self.PEAK_COL_FIX_AMPLITUDE, "amplitude"),
            (self.PEAK_COL_FIX_WIDTH, "width"),
            (self.PEAK_COL_FIX_L_RATIO, "Lorentzian ratio"),
        ):
            header.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.Fixed)
            header.resizeSection(col, 34)
            self.peak_table.horizontalHeaderItem(col).setToolTip(f"Hold {parameter} fixed during fitting")
        self.peak_table.verticalHeader().setDefaultSectionSize(28)
        self.peak_table.setWordWrap(False)
        self.peak_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.peak_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)

        self.fit_button = QtWidgets.QPushButton("Run Fit")
        self.fit_button.setToolTip("Fit the current peak table within the selected range")
        self.fit_button.setStyleSheet(
            "QPushButton:enabled { background: #20645a; color: white; border-radius: 4px;"
            " padding: 5px 12px; font-weight: bold; }"
            "QPushButton:hover:enabled { background: #174c45; }"
        )
        self.fit_button.clicked.connect(self.fit_peak_model)

        self.add_peak_button = QtWidgets.QPushButton("Add Peak")
        self.add_peak_button.clicked.connect(self.add_peak_row)

        self.remove_peak_button = QtWidgets.QPushButton("Remove selected")
        self.remove_peak_button.clicked.connect(self.remove_selected_peak_row)

        self.clear_peaks_button = QtWidgets.QPushButton("Clear peaks")
        self.clear_peaks_button.clicked.connect(self.clear_all_peaks)

        self.show_peak_labels_checkbox = QtWidgets.QCheckBox("Show peak labels")
        self.show_peak_labels_checkbox.setChecked(False)
        self.show_peak_labels_checkbox.toggled.connect(self._redraw_current_state)

        form.addRow(self.show_peak_labels_checkbox)
        self._add_settings_tab(settings, "Fit")
        self.action_bar.addWidget(self.fit_button)

        self.fix_all_center_checkbox = QtWidgets.QCheckBox("Fix all Centers")
        self.fix_all_amplitude_checkbox = QtWidgets.QCheckBox("Fix all Amplitudes")
        self.fix_all_width_checkbox = QtWidgets.QCheckBox("Fix all Widths")
        self.fix_all_l_ratio_checkbox = QtWidgets.QCheckBox("Fix all L ratios")
        self.fix_all_center_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_CENTER, checked))
        self.fix_all_amplitude_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_AMPLITUDE, checked))
        self.fix_all_width_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_WIDTH, checked))
        self.fix_all_l_ratio_checkbox.toggled.connect(lambda checked: self._set_peak_fix_column(self.PEAK_COL_FIX_L_RATIO, checked))

        page = QtWidgets.QWidget()
        page_layout = QtWidgets.QVBoxLayout(page)
        page_layout.setContentsMargins(6, 6, 6, 6)
        action_layout = QtWidgets.QHBoxLayout()
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.addWidget(self.add_peak_button)
        action_layout.addWidget(self.remove_peak_button)
        action_layout.addWidget(self.clear_peaks_button)
        self.template_button = QtWidgets.QPushButton("Apply template…")
        self._build_template_group()
        self.template_button.clicked.connect(self.template_dialog.open)
        action_layout.addWidget(self.template_button)
        action_layout.addStretch(1)
        self.fix_all_button = QtWidgets.QToolButton()
        self.fix_all_button.setText("Lock columns")
        self.fix_all_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        lock_menu = QtWidgets.QMenu(self.fix_all_button)
        for checkbox in (
            self.fix_all_center_checkbox, self.fix_all_amplitude_checkbox,
            self.fix_all_width_checkbox, self.fix_all_l_ratio_checkbox,
        ):
            action = QtWidgets.QWidgetAction(lock_menu)
            action.setDefaultWidget(checkbox)
            lock_menu.addAction(action)
        self.fix_all_button.setMenu(lock_menu)
        action_layout.addWidget(self.fix_all_button)
        page_layout.addLayout(action_layout)
        page_layout.addWidget(self.peak_table, 1)
        self.data_tabs.addTab(page, "Peak parameters")

    def _build_template_group(self) -> None:
        self.template_dialog = QtWidgets.QDialog(self)
        self.template_dialog.setWindowTitle("Peak templates")
        self.template_dialog.resize(1040, 490)
        layout = QtWidgets.QVBoxLayout(self.template_dialog)

        action_row = QtWidgets.QWidget()
        action_layout = QtWidgets.QGridLayout(action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)

        self.import_template_button = QtWidgets.QPushButton("Import CSV…")
        self.remove_template_button = QtWidgets.QPushButton("Remove selected")
        self.clear_templates_button = QtWidgets.QPushButton("Clear templates")
        self.append_template_button = QtWidgets.QPushButton("Append to peaks")
        self.replace_template_button = QtWidgets.QPushButton("Replace peaks")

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
        layout.addWidget(action_row)
        layout.addWidget(splitter, 1)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.template_dialog.reject)
        layout.addWidget(buttons)

    def _build_results_group(self) -> None:
        group = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(group)
        layout.setContentsMargins(6, 6, 6, 6)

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

        self.data_tabs.addTab(group, "Fit results")

    def _build_export_group(self) -> None:
        self.export_button = QtWidgets.QToolButton()
        self.export_button.setText("Export")
        self.export_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(self.export_button)
        self.export_data_button = menu.addAction("Spectrum data (CSV)", self.export_processed_data)
        self.export_fit_button = menu.addAction("Peak parameters (CSV)", self.export_peak_parameters)
        self.export_plot_button = menu.addAction("Current plot (PNG / PDF)", self.export_plot)
        self.export_button.setMenu(menu)
        self.action_bar.addWidget(self.export_button)

    def _connect_events(self) -> None:
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.canvas.mpl_connect("button_release_event", self._on_canvas_release)
        self.canvas.mpl_connect("key_press_event", self._on_canvas_key)
        self.canvas.mpl_connect("resize_event", self._place_peak_labels)
        self.peak_table.currentCellChanged.connect(self._on_peak_selection_changed)
        self.results_table.cellClicked.connect(lambda row, _column: self.peak_table.selectRow(row))
        self.peak_list.currentRowChanged.connect(self._on_sidebar_peak_selected)
        self.selected_center_spin.valueChanged.connect(self._on_sidebar_center_changed)
        self.plot_view.currentIndexChanged.connect(self._on_plot_view_changed)
        self.settings_tabs.currentChanged.connect(self._on_settings_tab_changed)
        self.baseline_roi_button.toggled.connect(self._on_selection_mode_changed)
        self.fit_range_button.toggled.connect(self._on_selection_mode_changed)
        self._span_selector: SpanSelector | None = None
        self.baseline_method_combo.currentTextChanged.connect(self._on_baseline_parameters_changed)
        self.baseline_roi_edit.textChanged.connect(self._on_baseline_parameters_changed)
        for spin in (
            self.baseline_order_spin, self.baseline_s_spin, self.baseline_lam_spin,
            self.baseline_p_spin, self.baseline_niter_spin, self.baseline_ratio_spin,
        ):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._on_baseline_parameters_changed)
        self._on_baseline_parameters_changed()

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
            self.fit_range_button,
            self.reset_range_button,
            self.template_button,
            self.apply_baseline_button,
            self.show_peak_labels_checkbox,
            self.peak_table,
            self.import_template_button,
            self.remove_template_button,
            self.clear_templates_button,
            self.append_template_button,
            self.replace_template_button,
            self.template_list_widget,
            self.template_preview_table,
            self.plot_view,
        ]:
            widget.setEnabled(enabled)
        self._refresh_workflow_state(enabled)

    def _refresh_workflow_state(self, enabled: bool | None = None) -> None:
        has_data = self.loaded is not None if enabled is None else enabled
        has_peaks = self.peak_table.rowCount() > 0
        has_fit = self.fit_result is not None
        self.fit_button.setEnabled(has_data and has_peaks)
        self.fix_all_button.setEnabled(has_data and has_peaks)
        self.remove_peak_button.setEnabled(has_data and has_peaks)
        self.clear_peaks_button.setEnabled(has_data and has_peaks)
        self.remove_baseline_button.setEnabled(self.baseline_result is not None)
        uses_roi = self.baseline_method_combo.currentText() in self.ROI_METHODS
        self.baseline_roi_button.setEnabled(has_data and uses_roi)
        self.clear_roi_button.setEnabled(has_data and uses_roi and bool(self.baseline_roi_edit.text()))
        export_ready = has_data and not self.fit_outdated
        self.export_button.setEnabled(export_ready)
        self.export_data_button.setEnabled(export_ready)
        self.export_plot_button.setEnabled(export_ready)
        self.export_fit_button.setEnabled(has_fit and export_ready)
        self.fit_source_label.setText(f"Fit input: {self._analysis_source_label()}" if has_data else "")
        if self.fit_outdated:
            status = "Inputs changed. Run Fit again to update results and export."
        elif has_fit:
            status = f"Fit complete · {self._analysis_source_label()}"
        elif has_data:
            status = "Set a fit range and add peaks. Drag a peak marker to adjust its center."
        else:
            status = "Choose a spectrum to begin."
        self.workflow_status.setText(status)
        self.workflow_status.setStyleSheet("font-weight: bold; color: #a5441c;" if self.fit_outdated else "")

    def _default_peak_name(self, row_index: int) -> str:
        return f"Peak {row_index + 1}"

    def _peak_row_default_values(self, row_index: int) -> dict[str, object]:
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
            "width": self.DEFAULT_PEAK_WIDTH,
            "l_ratio": 0.5,
            "name_is_custom": False,
            "fix_center": False,
            "fix_amplitude": False,
            "fix_width": False,
            "fix_l_ratio": False,
        }

    def _refresh_peak_row_properties(self) -> None:
        for row in range(self.peak_table.rowCount()):
            for column in range(self.PEAK_TABLE_COLUMNS):
                widget = self.peak_table.cellWidget(row, column)
                widget.setProperty("peak_row", row)
                if isinstance(widget, QtWidgets.QDoubleSpinBox):
                    widget.lineEdit().setProperty("peak_row", row)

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
            self._on_peak_parameters_changed()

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
        changed = False
        for row in range(self.peak_table.rowCount()):
            check_box = cast(QtWidgets.QCheckBox, self.peak_table.cellWidget(row, column))
            if check_box.isChecked() != checked:
                with QtCore.QSignalBlocker(check_box):
                    check_box.setChecked(checked)
                changed = True
        if changed:
            self._on_peak_parameters_changed()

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
        values = self._peak_row_default_values(row)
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
        self.peak_table.setCellWidget(row, self.PEAK_COL_NAME, name_edit)

        shape_combo = ChoiceInput()
        shape_combo.addItems(["gaussian", "lorentzian", "pseudovoigt"])
        shape_combo.setCurrentText(shape_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_SHAPE, shape_combo)

        center_spin = NumberInput()
        center_spin.setDecimals(4)
        center_spin.setRange(-1e9, 1e9)
        center_spin.setValue(center_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_CENTER, center_spin)

        fix_center = QtWidgets.QCheckBox()
        fix_center.setChecked(fix_center_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_CENTER, fix_center)

        amplitude_spin = NumberInput()
        amplitude_spin.setDecimals(8)
        amplitude_spin.setRange(0.0, 1e12)
        amplitude_spin.setValue(amplitude_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_AMPLITUDE, amplitude_spin)

        fix_amplitude = QtWidgets.QCheckBox()
        fix_amplitude.setChecked(fix_amplitude_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_AMPLITUDE, fix_amplitude)

        width_spin = NumberInput()
        width_spin.setDecimals(4)
        width_spin.setRange(1e-6, 1e9)
        width_spin.setValue(width_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_WIDTH, width_spin)

        fix_width = QtWidgets.QCheckBox()
        fix_width.setChecked(fix_width_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_WIDTH, fix_width)

        l_ratio_spin = NumberInput()
        l_ratio_spin.setDecimals(4)
        l_ratio_spin.setRange(0.0, 1.0)
        l_ratio_spin.setSingleStep(0.05)
        l_ratio_spin.setValue(l_ratio_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_L_RATIO, l_ratio_spin)

        fix_l_ratio = QtWidgets.QCheckBox()
        fix_l_ratio.setChecked(fix_l_ratio_value)
        self.peak_table.setCellWidget(row, self.PEAK_COL_FIX_L_RATIO, fix_l_ratio)

        for spin in (center_spin, amplitude_spin, width_spin, l_ratio_spin):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._on_peak_parameters_changed)
        for checkbox, parameter in (
            (fix_center, "center"), (fix_amplitude, "amplitude"),
            (fix_width, "width"), (fix_l_ratio, "Lorentzian ratio"),
        ):
            checkbox.setToolTip(f"Lock {parameter}")
            checkbox.setAccessibleName(f"Lock {parameter}")
            checkbox.toggled.connect(self._on_peak_parameters_changed)

        def update_shape(shape: str) -> None:
            pseudo_voigt = shape == "pseudovoigt"
            l_ratio_spin.setEnabled(pseudo_voigt)
            fix_l_ratio.setEnabled(pseudo_voigt)

        update_shape(shape_value)
        shape_combo.currentTextChanged.connect(update_shape)
        shape_combo.currentTextChanged.connect(self._on_peak_parameters_changed)

        if row >= len(self.peak_name_is_custom):
            self.peak_name_is_custom.append(name_is_custom_value)
        else:
            self.peak_name_is_custom[row] = name_is_custom_value
        for column in range(self.PEAK_TABLE_COLUMNS):
            widget = self.peak_table.cellWidget(row, column)
            widget.setProperty("peak_row", row)
            widget.installEventFilter(self)
            if isinstance(widget, QtWidgets.QDoubleSpinBox):
                editor = widget.lineEdit()
                editor.setProperty("peak_row", row)
                editor.installEventFilter(self)

    def add_peak_row(self) -> None:
        self._cancel_peak_drag()
        row = self.peak_table.rowCount()
        self.peak_table.insertRow(row)
        self._create_peak_row_widgets(row)
        self.peak_table.selectRow(row)
        self._on_peak_parameters_changed()

    def remove_selected_peak_row(self) -> None:
        row = self.peak_table.currentRow()
        if row < 0:
            self.status.showMessage("Select a peak row to remove.", 5000)
            return

        self._cancel_peak_drag()
        self.peak_table.removeRow(row)
        if 0 <= row < len(self.peak_name_is_custom):
            self.peak_name_is_custom.pop(row)
        self._refresh_peak_row_properties()
        self._refresh_default_peak_names()
        if self.peak_table.rowCount() > 0:
            self.peak_table.selectRow(min(row, self.peak_table.rowCount() - 1))
        self._on_peak_parameters_changed()

    def clear_all_peaks(self) -> None:
        self._cancel_peak_drag()
        self.peak_table.setRowCount(0)
        self.peak_name_is_custom = []
        self._on_peak_parameters_changed()

    def _restore_peak_rows(self, peak_rows: list[dict[str, object]]) -> None:
        self.peak_table.setRowCount(0)
        self.peak_name_is_custom = []
        for row_data in peak_rows:
            if not isinstance(row_data, dict):
                continue
            row = self.peak_table.rowCount()
            self.peak_table.insertRow(row)
            self._create_peak_row_widgets(row, row_data)
        self._refresh_default_peak_names()
        self._refresh_peak_sidebar()

    def _invalidate_fit_result(self, *, new_spectrum: bool = False) -> None:
        self.fit_outdated = not new_spectrum and (self.fit_outdated or self.fit_result is not None)
        self.fit_result = None
        self._populate_results_table()
        self._refresh_workflow_state()

    def _on_peak_parameters_changed(self) -> None:
        self._cancel_peak_drag()
        self._invalidate_fit_result()
        self._refresh_peak_sidebar()
        self._redraw_current_state()

    def _peak_center_input(self, row: int) -> NumberInput | None:
        widget = self.peak_table.cellWidget(row, self.PEAK_COL_CENTER) if row >= 0 else None
        return widget if isinstance(widget, NumberInput) else None

    def _refresh_peak_sidebar(self) -> None:
        with QtCore.QSignalBlocker(self.peak_list):
            scroll = self.peak_list.verticalScrollBar()
            position = scroll.value()
            self.peak_list.clear()
            for row in range(self.peak_table.rowCount()):
                center = self._peak_center_input(row)
                name = self._peak_row_label(row)
                item = QtWidgets.QListWidgetItem(f"{name}    {center.value():.4f}")
                item.setToolTip(name)
                self.peak_list.addItem(item)
            scroll.setValue(position)
        self._on_peak_selection_changed(self.peak_table.currentRow())

    def _update_peak_panel_visibility(self) -> None:
        visible = self.loaded is not None and self.settings_tabs.currentIndex() == 2
        self.peak_panel.setVisible(visible)
        self.sidebar_layout.setStretch(self.sidebar_layout.count() - 1, 0 if visible else 1)

    def _on_peak_selection_changed(self, row: int, *_previous: int) -> None:
        if self._peak_drag is not None and self._peak_drag.row != row:
            self._cancel_peak_drag()
        center = self._peak_center_input(row)
        with QtCore.QSignalBlocker(self.peak_list), QtCore.QSignalBlocker(self.selected_center_spin):
            self.peak_list.setCurrentRow(row if center is not None else -1)
            self.selected_center_spin.setEnabled(center is not None)
            self.selected_center_spin.setValue(center.value() if center is not None else self.selected_center_spin.minimum())
        if center is not None:
            locked = self.peak_table.cellWidget(row, self.PEAK_COL_FIX_CENTER).isChecked()
            tip = "Drag the highlighted marker in Analysis view."
            if locked:
                tip += " The center is locked during fitting."
        elif self.peak_table.rowCount():
            tip = "Select a peak to adjust its center."
        else:
            tip = "Add a peak in Peak parameters."
        self.peak_edit_hint.setText(tip)
        self._highlight_peak(row)
        self.canvas.draw_idle()

    def _on_sidebar_peak_selected(self, row: int) -> None:
        if row >= 0 and row != self.peak_table.currentRow():
            self.peak_table.selectRow(row)

    def _on_sidebar_center_changed(self, value: float) -> None:
        center = self._peak_center_input(self.peak_table.currentRow())
        if center is not None:
            center.setValue(value)

    def _highlight_peak(self, row: int) -> None:
        for index, marker in enumerate(self._peak_markers):
            selected = index == row
            marker.set_color("#087b69" if selected else "#9b5b21")
            marker.set_linestyle("-" if selected else ":")
            marker.set_linewidth(2.0 if selected else 1.1)
            marker.set_zorder(5 if selected else 2)
            if index < len(self._peak_labels):
                self._peak_labels[index].set_color("#087b69" if selected else "#d95f02")
        for index, line in enumerate(self._fit_components):
            line.set_linewidth(2 if index == row else 1)
            line.set_alpha(1 if index == row else 0.8)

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
        self._on_peak_parameters_changed()

    def _replace_active_peaks_with_guesses(self, guesses: list[PeakGuess]) -> None:
        self._cancel_peak_drag()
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
        if self.loaded is not None:
            settings.setValue("file_path", str(self.loaded.source_path))
            settings.setValue("delimiter", self.loaded.delimiter)
            settings.setValue("x_column", self.loaded.x_column)
            settings.setValue("y_column", self.loaded.y_column)
            settings.setValue("spectrum_type", self.loaded.spectrum_type)
        settings.setValue("descending_axis", self.axis_direction_checkbox.isChecked())
        settings.setValue("baseline_method", self.baseline_method_combo.currentText())
        settings.setValue("baseline_roi", self.baseline_roi_edit.text())
        settings.setValue("baseline_order", self.baseline_order_spin.value())
        settings.setValue("baseline_s", self.baseline_s_spin.value())
        settings.setValue("baseline_lam", self.baseline_lam_spin.value())
        settings.setValue("baseline_p", self.baseline_p_spin.value())
        settings.setValue("baseline_niter", self.baseline_niter_spin.value())
        settings.setValue("baseline_ratio", self.baseline_ratio_spin.value())
        if self.fit_range is not None:
            settings.setValue("fit_x_min", self.fit_range[0])
            settings.setValue("fit_x_max", self.fit_range[1])
        settings.setValue("show_peak_labels", self.show_peak_labels_checkbox.isChecked())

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

        self.delimiter_combo.setCurrentText(_setting_str(settings, "delimiter", "auto"))
        saved_type = _setting_str(settings, "spectrum_type", "raman")
        self.spectrum_type_combo.setCurrentIndex(max(0, self.spectrum_type_combo.findData(saved_type)))
        self.axis_direction_checkbox.setChecked(_setting_bool(settings, "descending_axis", True))
        self.baseline_method_combo.setCurrentText(_setting_str(settings, "baseline_method", "rubberband"))
        self.baseline_roi_edit.setText(_setting_str(settings, "baseline_roi", ""))
        self.baseline_order_spin.setValue(_setting_int(settings, "baseline_order", 1))
        self.baseline_s_spin.setValue(_setting_float(settings, "baseline_s", 2.0))
        self._restore_baseline_number(self.baseline_lam_spin, settings, "baseline_lam", 1e5)
        self._restore_baseline_number(self.baseline_p_spin, settings, "baseline_p", 0.01)
        self.baseline_niter_spin.setValue(_setting_int(settings, "baseline_niter", 10))
        self._restore_baseline_number(self.baseline_ratio_spin, settings, "baseline_ratio", 0.01)
        self.show_peak_labels_checkbox.setChecked(_setting_bool(settings, "show_peak_labels", False))

        peak_rows = settings.value("peak_rows", [])
        if isinstance(peak_rows, list):
            self._restore_peak_rows(peak_rows)

        last_file_path = _setting_str(settings, "file_path", "")
        if last_file_path:
            self.file_path_edit.setText(last_file_path)
            self._preview_import()
            try:
                loaded = load_spectrum(
                    last_file_path,
                    delimiter=self.delimiter_combo.currentText(),
                    x_column=_setting_int(settings, "x_column", 0),
                    y_column=_setting_int(settings, "y_column", 1),
                    spectrum_type=cast(SpectrumType, self.spectrum_type_combo.currentData()),
                )
                self._set_loaded_spectrum(loaded)
                saved_range = (
                    _setting_float(settings, "fit_x_min", 0.0),
                    _setting_float(settings, "fit_x_max", 0.0),
                )
                if loaded.x.min() <= saved_range[0] < saved_range[1] <= loaded.x.max():
                    self._set_fit_range(*saved_range)
            except Exception as exc:  # noqa: BLE001
                self.import_info.setText(f"Could not reopen the last spectrum: {exc}")

    @staticmethod
    def _restore_baseline_number(
        spin: QtWidgets.QDoubleSpinBox, settings: QtCore.QSettings, key: str, default: float
    ) -> None:
        value = _setting_float(settings, key, default)
        spin.setValue(value if spin.minimum() <= value <= spin.maximum() else default)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._save_ui_settings()
        super().closeEvent(event)

    def _draw_empty_plot(self) -> None:
        spectrum, _ = self.canvas.axes
        spectrum.set_axis_off()
        self.canvas.show_residual(False)
        spectrum.text(0.5, 0.5, "Import a spectrum to begin", transform=spectrum.transAxes,
                      ha="center", va="center", color="#52616b")
        self._finalize_plot_redraw()

    def _current_fit_bounds(self) -> tuple[float, float] | None:
        if self.fit_range is not None and self.fit_range[0] < self.fit_range[1]:
            return self.fit_range
        return None

    def _draw_peak_center_markers(self, axis: Axes) -> None:
        for index in range(self.peak_table.rowCount()):
            center_widget = cast(QtWidgets.QDoubleSpinBox, self.peak_table.cellWidget(index, self.PEAK_COL_CENTER))
            center = center_widget.value()
            marker = axis.axvline(center, color="#9b5b21", linestyle=":", linewidth=1.1, alpha=0.85)
            self._peak_markers.append(marker)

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
                label.set_in_layout(False)
                self._peak_labels.append(label)

    def _place_peak_labels(self, *_args) -> None:
        if not self._peak_labels:
            return
        axis = self.canvas.axes[0]
        height = max(axis.bbox.height, 1)
        font_px = 8 * self.canvas.figure.dpi / 72
        transform = axis.get_xaxis_transform()
        ordered = sorted(
            ((transform.transform((label.get_position()[0], 0))[0], label) for label in self._peak_labels),
            key=lambda position: position[0],
        )
        lane_ends = [axis.bbox.x0] * 3
        for pixel_x, label in ordered:
            half_width = (len(label.get_text()) * font_px * 0.62 + 6) / 2
            start, end = pixel_x - half_width, pixel_x + half_width
            lane = next((i for i, right in enumerate(lane_ends) if start >= right), None)
            visible = lane is not None and end <= axis.bbox.x1
            label.set_visible(visible)
            if visible:
                label.set_y(0.98 - lane * (font_px + 3) / height)
                lane_ends[lane] = end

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

            for widget, value in (
                (center_widget, peak.center), (amplitude_widget, peak.amplitude),
                (width_widget, peak.width), (l_ratio_widget, peak.l_ratio),
            ):
                if value is not None:
                    with QtCore.QSignalBlocker(widget):
                        widget.setValue(value)
        self._refresh_peak_sidebar()

    def _finalize_plot_redraw(self, *, reset_navigation: bool = True) -> None:
        if reset_navigation:
            self.toolbar.update()
            self.toolbar.push_current()
        self.canvas.draw_idle()

    def _reset_plot_view(self) -> None:
        self._preserve_plot_limits = False
        self._redraw_current_state()

    def _on_mouse_move(self, event) -> None:
        if self._peak_drag is not None:
            self._update_peak_drag(event.x)
        if event.xdata is None or event.ydata is None:
            self.cursor_label.setText("x: -, y: -")
            return
        self.cursor_label.setText(f"x: {event.xdata:.3f}, y: {event.ydata:.3f}")

    def load_file_dialog(self) -> None:
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Raman or IR data",
            str(self._initial_data_directory()),
            "Data files (*.txt *.csv *.dat);;All files (*.*)",
        )
        if file_path:
            self.file_path_edit.setText(file_path)
            self._preview_import()

    def _on_import_type_changed(self) -> None:
        pending_type = self.spectrum_type_combo.currentData()
        loaded_ir = self.loaded is not None and self.loaded.spectrum_type != "raman"
        self.transmittance_note.setVisible(pending_type == "ir_transmittance")
        self.axis_direction_checkbox.setVisible(pending_type != "raman" or loaded_ir)

    @staticmethod
    def _file_revision(file_path: str, delimiter: str) -> tuple[str, str, int, int]:
        stat = Path(file_path).stat()
        return (file_path, delimiter, stat.st_mtime_ns, stat.st_size)

    def _preview_import(self) -> None:
        file_path = self.file_path_edit.text().strip()
        delimiter = self.delimiter_combo.currentText()
        revision = None
        if file_path:
            try:
                revision = self._file_revision(file_path, delimiter)
            except OSError:
                pass  # The read below provides the error shown in the import panel.
        if revision is not None and self._preview_source == revision:
            return
        same_file = self._preview_source is not None and self._preview_source[0] == file_path
        x_column = self.x_column_combo.currentData() if same_file else 0
        y_column = self.y_column_combo.currentData() if same_file else 1
        self._preview_source = None
        self.import_preview.clear()
        self.import_preview.setRowCount(0)
        self.import_preview.setColumnCount(0)
        if not file_path:
            self._populate_column_combos(0)
            self.import_info.setText("Choose a file to preview its columns.")
            return
        try:
            sample, separator = read_spectrum_table(file_path, delimiter, nrows=6)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            self._populate_column_combos(0)
            self.import_info.setText(f"Preview unavailable: {exc}")
            return

        self._preview_source = revision
        row_count, column_count = sample.shape
        self._populate_column_combos(column_count, x_column, y_column)
        self.import_preview.setRowCount(row_count)
        self.import_preview.setColumnCount(column_count)
        for row, values in enumerate(sample.itertuples(index=False, name=None)):
            for column, value in enumerate(values):
                text = "" if pd.isna(value) else f"{value:.7g}" if isinstance(value, float) else str(value)
                item = QtWidgets.QTableWidgetItem(text)
                item.setToolTip(str(value))
                self.import_preview.setItem(row, column, item)
        self._on_column_selection_changed()
        delimiter_name = {",": "comma", "\t": "tab", ";": "semicolon", r"\s+": "whitespace"}.get(separator, separator)
        self.import_info.setText(f"Preview · {column_count} columns · {delimiter_name}. Select X and Y, then load.")

    def _populate_column_combos(self, column_count: int, x_column: int | None = 0, y_column: int | None = 1) -> None:
        with QtCore.QSignalBlocker(self.x_column_combo), QtCore.QSignalBlocker(self.y_column_combo):
            for combo, selected, default in (
                (self.x_column_combo, x_column, 0), (self.y_column_combo, y_column, 1)
            ):
                combo.clear()
                for index in range(column_count):
                    combo.addItem(f"Column {index + 1}", index)
                if column_count:
                    valid_selection = selected is not None and 0 <= selected < column_count
                    combo.setCurrentIndex(selected if valid_selection else min(default, column_count - 1))

    def _on_column_selection_changed(self) -> None:
        x_column = self.x_column_combo.currentData()
        y_column = self.y_column_combo.currentData()
        headers = []
        for index in range(self.import_preview.columnCount()):
            roles = "/".join(role for role, column in (("X", x_column), ("Y", y_column)) if column == index)
            headers.append(f"{index + 1} · {roles}" if roles else f"Column {index + 1}")
        self.import_preview.setHorizontalHeaderLabels(headers)

    def load_spectrum(self) -> None:
        try:
            file_path = self.file_path_edit.text().strip()
            if not file_path:
                raise ValueError("Please choose a data file first.")
            delimiter = self.delimiter_combo.currentText()
            previous_preview = self._preview_source
            self._preview_import()
            revision = self._preview_source
            same_import = previous_preview is not None and previous_preview[:2] == (file_path, delimiter)
            if same_import and revision is not None and previous_preview != revision:
                self.import_info.setText("The file changed. Review the updated preview, then load again.")
                return
            x_column = self.x_column_combo.currentData()
            y_column = self.y_column_combo.currentData()
            spectrum_type = cast(SpectrumType, self.spectrum_type_combo.currentData())
            loaded = load_spectrum(
                file_path, delimiter=delimiter, x_column=0 if x_column is None else x_column,
                y_column=1 if y_column is None else y_column, spectrum_type=spectrum_type,
            )
            if revision is not None and revision != self._file_revision(file_path, delimiter):
                self._preview_import()
                self.import_info.setText("The file changed during import. Review the preview, then load again.")
                return
            self._set_loaded_spectrum(loaded)
            self._remember_data_directory(file_path)
            self._save_ui_settings()
            self.status.showMessage("Spectrum loaded successfully.", 5000)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))

    def _set_loaded_spectrum(self, loaded: LoadedSpectrum) -> None:
        self._cancel_peak_drag()
        for button in (self.fit_range_button, self.baseline_roi_button):
            with QtCore.QSignalBlocker(button):
                button.setChecked(False)
        self.loaded = loaded
        self.baseline_result = None
        self.applied_baseline_settings = None
        self._invalidate_fit_result(new_spectrum=True)
        self._populate_column_combos(loaded.frame.shape[1], loaded.x_column, loaded.y_column)
        self._on_column_selection_changed()
        self._on_import_type_changed()
        with QtCore.QSignalBlocker(self.plot_view):
            self.plot_view.setCurrentIndex(0)
            if self.plot_view.count() == 3:
                self.plot_view.removeItem(2)
            if loaded.spectrum_type == "ir_transmittance":
                self.plot_view.addItem("Original %T")
        self.sample_label.setText(f"{loaded.source_path.name}  ·  {self.spectrum_type_combo.currentText()}")
        self.sample_label.setToolTip(str(loaded.source_path))
        self.spectrum_details.setText(f"{loaded.x.size:,} points\n{loaded.x.min():.7g}–{loaded.x.max():.7g} cm⁻¹")
        self.spectrum_summary.show()
        self._update_peak_panel_visibility()
        self.import_info.setText(f"Loaded X from column {loaded.x_column + 1} and Y from column {loaded.y_column + 1}.")
        self._refresh_controls_enabled(True)
        self._update_baseline_status()
        self._preserve_plot_limits = False
        self._set_fit_range(float(loaded.x.min()), float(loaded.x.max()))

    def _baseline_settings(self) -> BaselineSettings:
        settings = BaselineSettings()
        settings.method = self.baseline_method_combo.currentText()
        if settings.method in self.ROI_METHODS:
            try:
                settings.roi = parse_roi_text(self.baseline_roi_edit.text())
            except (ValueError, SyntaxError, TypeError) as exc:
                raise ValueError("Enter intervals such as [[900, 930], [1060, 1100]], or select them on the plot.") from exc
            settings.roi.sort()
        if settings.method == "poly":
            settings.polynomial_order = self.baseline_order_spin.value()
        elif settings.method == "spline":
            settings.s = self.baseline_s_spin.value()
        elif settings.method == "als":
            settings.lam = self.baseline_lam_spin.value()
            settings.p = self.baseline_p_spin.value()
            settings.niter = self.baseline_niter_spin.value()
        elif settings.method == "arPLS":
            settings.lam = self.baseline_lam_spin.value()
            settings.ratio = self.baseline_ratio_spin.value()
        return settings

    def _on_baseline_parameters_changed(self) -> None:
        method = self.baseline_method_combo.currentText()
        roi_visible = method in self.ROI_METHODS
        for widget, visible in (
            (self.baseline_roi_edit, roi_visible), (self.baseline_roi_button, roi_visible),
            (self.clear_roi_button, roi_visible), (self.baseline_order_spin, method == "poly"),
            (self.baseline_s_spin, method == "spline"), (self.baseline_lam_spin, method in {"als", "arPLS"}),
            (self.baseline_p_spin, method == "als"), (self.baseline_niter_spin, method == "als"),
            (self.baseline_ratio_spin, method == "arPLS"),
        ):
            self.baseline_form.setRowVisible(widget, visible)
        if not roi_visible:
            self.baseline_roi_button.setChecked(False)
        self._update_baseline_status()
        self._refresh_workflow_state()
        if self.plot_view.currentIndex() == 1:
            self._redraw_current_state()

    def _update_baseline_status(self) -> None:
        applied = self.applied_baseline_settings
        if applied is None:
            self.baseline_status.setText("Baseline correction is optional.")
            return
        try:
            pending = self._baseline_settings() != applied
        except ValueError:
            pending = True
        if pending:
            self.baseline_status.setText(f"Using applied {applied.method} baseline. Apply to use the edited settings.")
        else:
            self.baseline_status.setText(f"Applied {applied.method} baseline.")

    def apply_baseline(self) -> None:
        if self.loaded is None:
            QtWidgets.QMessageBox.information(self, "No data", "Load a spectrum first.")
            return

        try:
            settings = self._baseline_settings()
            x = self.loaded.x
            if settings.roi:
                mask = np.zeros(x.shape, dtype=bool)
                for low, high in settings.roi:
                    inside = (x >= low) & (x <= high)
                    if not np.all(np.isfinite([low, high])) or low >= high or not np.any(inside):
                        raise ValueError(f"Baseline interval {low:g}–{high:g} has no usable data. Select an interval on the plot.")
                    if np.any(mask & inside):
                        raise ValueError("Baseline intervals overlap. Use separate intervals or combine them.")
                    mask |= inside
                baseline_points = np.unique(x[mask]).size
                selected_points = int(mask.sum())
            else:
                baseline_points = np.unique(x).size
                selected_points = x.size
            min_points = {"poly": settings.polynomial_order + 1, "spline": 4}.get(settings.method, 3)
            if baseline_points < min_points:
                raise ValueError(f"Select at least {min_points} distinct X values for {settings.method} baseline correction.")
            if settings.method == "spline" and settings.s == 0 and selected_points != baseline_points:
                raise ValueError("Spline interpolation (s = 0) requires distinct X values. Use a positive s to smooth repeated values.")
            calculation = settings
            if settings.method in self.ROI_METHODS:
                intervals = settings.roi or [(float(x.min()), float(x.max()))]
                # Rampy uses strict inequalities. Include samples exactly at the displayed bounds.
                inclusive = [(np.nextafter(low, -np.inf), np.nextafter(high, np.inf)) for low, high in intervals]
                calculation = replace(settings, roi=inclusive)
            self.baseline_result = apply_baseline(x, self.loaded.analysis_y, calculation)
            self.applied_baseline_settings = settings
            self._invalidate_fit_result()
            self._update_baseline_status()
            with QtCore.QSignalBlocker(self.baseline_roi_button), QtCore.QSignalBlocker(self.plot_view):
                self.baseline_roi_button.setChecked(False)
                self.plot_view.setCurrentIndex(1)
            self._redraw_current_state()
            self.status.showMessage("Baseline correction completed.", 5000)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Baseline correction failed", str(exc))

    def _remove_baseline(self) -> None:
        self.baseline_result = None
        self.applied_baseline_settings = None
        self._invalidate_fit_result()
        self._update_baseline_status()
        self._redraw_current_state()

    def _reset_fit_range(self) -> None:
        if self.loaded is not None:
            self._preserve_plot_limits = False
            self._set_fit_range(float(self.loaded.x.min()), float(self.loaded.x.max()))

    def _set_fit_range(self, low: float, high: float) -> None:
        with QtCore.QSignalBlocker(self.fit_x_min_spin), QtCore.QSignalBlocker(self.fit_x_max_spin):
            self.fit_x_min_spin.setValue(low)
            self.fit_x_max_spin.setValue(high)
        if self.fit_range != (low, high):
            self.fit_range = (low, high)
            self._invalidate_fit_result()
        self._redraw_current_state()

    def update_fit_range(self) -> None:
        if self.loaded is None:
            return
        x_min = self.fit_x_min_spin.value()
        x_max = self.fit_x_max_spin.value()
        tolerance = 0.5 * 10 ** -self.fit_x_min_spin.decimals()
        if abs(x_min - self.loaded.x.min()) <= tolerance:
            x_min = float(self.loaded.x.min())
        if abs(x_max - self.loaded.x.max()) <= tolerance:
            x_max = float(self.loaded.x.max())
        if self.fit_range != (x_min, x_max):
            self.fit_range = (x_min, x_max)
            self._invalidate_fit_result()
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
        axis = self.canvas.axes[0]
        if (self.loaded is None or self.plot_view.currentIndex() != 0 or self.toolbar.mode
                or self.fit_range_button.isChecked() or self.baseline_roi_button.isChecked()):
            return
        if event.inaxes is not axis or event.button != MouseButton.LEFT or not self._peak_markers:
            return
        transform = axis.get_xaxis_transform()
        distances = [
            abs(transform.transform((marker.get_xdata()[0], 0))[0] - event.x)
            for marker in self._peak_markers
        ]
        active = self.peak_table.currentRow()
        row = min(range(len(distances)), key=lambda index: (distances[index], index != active))
        if distances[row] > 8:
            return
        center = self._peak_center_input(row)
        if center is None:
            return

        self._cancel_peak_drag()
        self.peak_table.selectRow(row)
        self.settings_tabs.setCurrentIndex(2)
        if self._current_fit_bounds() is not None:
            value = center.value()
            anchor = float(transform.inverted().transform((event.x, axis.bbox.y0))[0])
            self._peak_drag = PeakDrag(row, anchor, event.x, value, value)
            self.canvas.setCursor(QtCore.Qt.CursorShape.SizeHorCursor)

    def _update_peak_drag(self, pixel: float | None) -> None:
        drag = self._peak_drag
        bounds = self._current_fit_bounds()
        loaded = self.loaded
        if drag is None or pixel is None or bounds is None or loaded is None:
            return
        center = self._peak_center_input(drag.row)
        if center is None:
            return
        target = drag.original_center
        if abs(pixel - drag.anchor_pixel) >= 3:
            axis = self.canvas.axes[0]
            x = float(axis.get_xaxis_transform().inverted().transform((pixel, axis.bbox.y0))[0])
            scale = 10 ** center.decimals()
            low = ceil(max(bounds[0], float(loaded.x[0])) * scale) / scale
            high = floor(min(bounds[1], float(loaded.x[-1])) * scale) / scale
            if low > high:
                return
            target = min(high, max(low, round(drag.original_center + x - drag.anchor_x, center.decimals())))
        if target != drag.center:
            drag.center = target
            self._preview_peak_center(drag, target)

    def _preview_peak_center(self, drag: PeakDrag, center: float) -> None:
        row = drag.row
        if row < len(self._peak_markers):
            self._peak_markers[row].set_xdata([center, center])
        if row < len(self._peak_labels):
            self._peak_labels[row].set_x(center)
            self._place_peak_labels()
        if self.fit_result is not None and row < len(self._fit_components):
            self._fit_components[row].set_xdata(self.fit_result.x + (center - drag.original_center))
        if self.peak_table.currentRow() == row:
            with QtCore.QSignalBlocker(self.selected_center_spin):
                self.selected_center_spin.setValue(center)
        self.canvas.draw_idle()

    def _on_canvas_release(self, event) -> None:
        if self._peak_drag is None or event.button != MouseButton.LEFT:
            return
        self._update_peak_drag(event.x)
        drag = self._peak_drag
        self._peak_drag = None
        self.canvas.unsetCursor()
        center = self._peak_center_input(drag.row)
        if center is None or drag.center == drag.original_center:
            return
        axis = self.canvas.axes[0]
        x_limits, y_limits = axis.get_xlim(), axis.get_ylim()
        had_fit = self.fit_result is not None
        center.setValue(drag.center)
        if had_fit:
            axis.set_xlim(x_limits)
            axis.set_ylim(y_limits)
            self.toolbar.push_current()
        self.data_tabs.setCurrentIndex(0)
        self.status.clearMessage()
        self.canvas.draw_idle()

    def _cancel_peak_drag(self) -> None:
        if self._peak_drag is not None:
            drag = self._peak_drag
            self._peak_drag = None
            self.canvas.unsetCursor()
            self._preview_peak_center(drag, drag.original_center)

    def _on_canvas_key(self, event) -> None:
        if event.key == "escape":
            self._cancel_peak_drag()

    def _on_settings_tab_changed(self, index: int) -> None:
        self._fit_settings_page()
        self._update_peak_panel_visibility()
        if index != 1:
            self.baseline_roi_button.setChecked(False)
        if index != 2:
            self.fit_range_button.setChecked(False)
        if index == 1:
            self.plot_view.setCurrentIndex(1)
        elif index == 2:
            self.plot_view.setCurrentIndex(0)

    def _on_plot_view_changed(self, index: int) -> None:
        if index != 0:
            with QtCore.QSignalBlocker(self.fit_range_button):
                self.fit_range_button.setChecked(False)
        if index != 1:
            with QtCore.QSignalBlocker(self.baseline_roi_button):
                self.baseline_roi_button.setChecked(False)
        self.status.clearMessage()
        self._redraw_current_state()

    def _stop_toolbar_navigation(self) -> None:
        if self.toolbar.mode == "pan/zoom":
            self.toolbar.pan()
        elif self.toolbar.mode == "zoom rect":
            self.toolbar.zoom()

    def _on_selection_mode_changed(self, active: bool) -> None:
        if not active:
            self.status.clearMessage()
            self._redraw_current_state()
            return

        self._stop_toolbar_navigation()
        picking_roi = self.sender() is self.baseline_roi_button
        other = self.fit_range_button if picking_roi else self.baseline_roi_button
        with QtCore.QSignalBlocker(other), QtCore.QSignalBlocker(self.plot_view):
            other.setChecked(False)
            self.plot_view.setCurrentIndex(1 if picking_roi else 0)
        if picking_roi:
            self.status.showMessage("Drag baseline intervals on the upper plot. Click Select intervals again to finish.")
        else:
            self.status.showMessage("Drag across the upper plot to set the fit range.")
        self._redraw_current_state()

    def _disconnect_span_selector(self) -> None:
        if self._span_selector is not None:
            self._span_selector.disconnect_events()
            self._span_selector = None

    def _on_span_selected(self, low: float, high: float) -> None:
        if self.loaded is None:
            return
        low = max(round(float(low), 4), float(self.loaded.x.min()))
        high = min(round(float(high), 4), float(self.loaded.x.max()))
        if low >= high:
            return
        if self.baseline_roi_button.isChecked():
            try:
                ranges = self._baseline_settings().roi
            except ValueError as exc:
                self.status.showMessage(str(exc), 5000)
                return
            self.baseline_roi_edit.setText(str([list(pair) for pair in sorted([*ranges, (low, high)])]))
        elif self.fit_range_button.isChecked():
            with QtCore.QSignalBlocker(self.fit_range_button):
                self.fit_range_button.setChecked(False)
            self.status.clearMessage()
            self._set_fit_range(low, high)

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
        self._cancel_peak_drag()
        if self.loaded is None:
            QtWidgets.QMessageBox.information(self, "No data", "Load a spectrum first.")
            return

        if self.peak_table.rowCount() == 0:
            QtWidgets.QMessageBox.information(self, "No peaks", "Please add at least one peak before fitting.")
            return

        try:
            source_x = self.loaded.x
            source_y = self._fit_input_y()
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

            self.fit_result = fit_peaks(fit_x, fit_y, guesses)
            self.fit_outdated = False

            self._populate_results_table()
            self._apply_fit_result_to_peak_table()
            for widget in (self.fit_range_button, self.baseline_roi_button):
                with QtCore.QSignalBlocker(widget):
                    widget.setChecked(False)
            with QtCore.QSignalBlocker(self.plot_view):
                self.plot_view.setCurrentIndex(0)
            self.data_tabs.setCurrentIndex(1)
            self._refresh_workflow_state()
            self._preserve_plot_limits = False
            self._redraw_current_state()
            plot_axis = self.canvas.axes[0]
            bounds = (float(fit_x.min()), float(fit_x.max()))
            if bounds[0] < bounds[1]:
                plot_axis.set_xlim(bounds[::-1] if plot_axis.xaxis_inverted() else bounds)
                self.toolbar.push_current()
                self.canvas.draw_idle()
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
                peak.name or str(peak.index),
                peak.shape,
                f"{peak.center:.6f}",
                f"{peak.amplitude:.8g}",
                f"{peak.width:.6f}",
                "" if peak.l_ratio is None else f"{peak.l_ratio:.6f}",
                f"{peak.area:.6f}",
                "" if peak.center_stderr is None else f"{peak.center_stderr:.6f}",
                "" if peak.amplitude_stderr is None else f"{peak.amplitude_stderr:.8g}",
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.results_table.setItem(row, column, item)

        self.metrics_label.setText(
            f"R²: {result.r2:.6f}, RMSE: {result.rmse:.6f}, RSS: {result.rss:.6f}"
        )

    def _fit_input_y(self) -> np.ndarray:
        if self.baseline_result is not None:
            return self.baseline_result.corrected
        assert self.loaded is not None
        return self.loaded.analysis_y

    def _analysis_source_label(self) -> str:
        if self.loaded is None:
            return ""
        if self.baseline_result is not None:
            quantity = "Raman intensity" if self.loaded.spectrum_type == "raman" else "absorbance"
            return f"Baseline-corrected {quantity}"
        if self.loaded.spectrum_type == "ir_transmittance":
            return "Absorbance converted from %T"
        if self.loaded.spectrum_type == "ir_absorbance":
            return "Imported absorbance"
        return "Raw Raman spectrum"

    def _redraw_current_state(self) -> None:
        loaded = self.loaded
        if loaded is None:
            return
        self._cancel_peak_drag()

        spectrum, residual = self.canvas.axes
        view = self.plot_view.currentIndex()
        showing_fit = view == 0 and self.fit_result is not None
        context = (view, id(loaded), id(self.baseline_result), id(self.fit_result))
        keep_limits = self._preserve_plot_limits and context == self._plot_context
        limits = spectrum.get_xlim() if keep_limits else None
        spectrum_y = spectrum.get_ylim() if keep_limits else None
        residual_y = residual.get_ylim() if keep_limits and showing_fit else None
        self._plot_context = context
        self._preserve_plot_limits = True
        self._disconnect_span_selector()
        self._peak_markers = []
        self._fit_components = []
        self._peak_labels = []
        spectrum.clear()
        residual.clear()
        spectrum.set_axis_on()
        self.canvas.show_residual(showing_fit)

        descending = loaded.spectrum_type != "raman" and self.axis_direction_checkbox.isChecked()
        x_label = "Raman shift (cm⁻¹)" if loaded.spectrum_type == "raman" else "Wavenumber (cm⁻¹)"
        y_label = "Intensity (a.u.)" if loaded.spectrum_type == "raman" else "Absorbance"
        x = loaded.x
        if view == 2 and loaded.spectrum_type == "ir_transmittance":
            spectrum.plot(x, loaded.y, color="#34465a", linewidth=1.1, label="Measured %T")
            spectrum.set_title("Original IR spectrum", loc="left")
            y_label = "Transmittance (%)"
        elif view == 1:
            label = "Raw Raman" if loaded.spectrum_type == "raman" else "Input absorbance"
            spectrum.plot(x, loaded.analysis_y, color="#34465a", linewidth=1.1, label=label)
            if self.baseline_result is not None:
                spectrum.plot(x, self.baseline_result.baseline, color="#b45c24", linewidth=1.5, label="Applied baseline")
            if self.baseline_method_combo.currentText() in self.ROI_METHODS:
                try:
                    intervals = self._baseline_settings().roi
                except ValueError:
                    intervals = []
                for index, (low, high) in enumerate(intervals):
                    if np.isfinite(low) and np.isfinite(high):
                        spectrum.axvspan(low, high, color="#dd9c40", alpha=0.20, label="Baseline intervals" if index == 0 else None)
            spectrum.set_title("Input and baseline", loc="left")
        else:
            observed, = spectrum.plot(x, self._fit_input_y(), color="#34465a", linewidth=1.1, label="Observed")
            self._draw_peak_center_markers(spectrum)
            bounds = self._current_fit_bounds()
            if bounds is not None and (bounds[0] > x.min() or bounds[1] < x.max()):
                spectrum.axvspan(*bounds, color="#237769", alpha=0.09)
            if showing_fit:
                assert self.fit_result is not None
                total = self._draw_fit_curves(spectrum, residual, self.fit_result)
            spectrum.set_title(self._analysis_source_label(), loc="left")

        if showing_fit:
            residual.set_xlabel(x_label)
        else:
            spectrum.set_xlabel(x_label)
        spectrum.set_ylabel(y_label)
        spectrum.grid(True, alpha=0.22)
        if showing_fit:
            legend = spectrum.legend(handles=[observed, total],
                                     loc="lower right", ncols=2, framealpha=0.8, fontsize=8)
            legend.set_in_layout(False)
        elif view == 1 and self.baseline_result is not None:
            legend = spectrum.legend(loc="upper right", frameon=False, fontsize=8)
            legend.set_in_layout(False)
        self._highlight_peak(self.peak_table.currentRow())
        if limits is None:
            low, high = float(x.min()), float(x.max())
            if low == high:
                padding = max(abs(low) * 0.01, 1.0)
                low, high = low - padding, high + padding
            limits = (high, low) if descending else (low, high)
        spectrum.set_xlim(limits)
        if spectrum_y is None:
            spectrum.autoscale(enable=True, axis="y")
        else:
            spectrum.set_ylim(spectrum_y)
        if showing_fit:
            if residual_y is None:
                residual.autoscale(enable=True, axis="y")
            else:
                residual.set_ylim(residual_y)
        if self._peak_labels:
            spectrum.callbacks.connect("xlim_changed", self._place_peak_labels)
            self._place_peak_labels()
        if self.fit_range_button.isChecked() or self.baseline_roi_button.isChecked():
            self._span_selector = SpanSelector(
                spectrum, self._on_span_selected, "horizontal", button=1,
                props={"facecolor": "#259677", "alpha": 0.25},
            )
        self._finalize_plot_redraw(reset_navigation=not keep_limits)

    def _draw_fit_curves(self, spectrum: Axes, residual: Axes, result: FitResult) -> Line2D:
        for component in result.components:
            trace, = spectrum.plot(result.x, component, linestyle="--", linewidth=1, alpha=0.8)
            self._fit_components.append(trace)
        total, = spectrum.plot(result.x, result.total, color="#127065", linewidth=1.9, label="Total fit")
        residual.plot(result.x, result.residual, color="#9f3d68", linewidth=1)
        residual.axhline(0.0, color="#67717c", linewidth=0.8)
        residual.set_ylabel("Residual")
        residual.grid(True, alpha=0.22)
        return total

    def export_processed_data(self) -> None:
        if self.loaded is None or self.fit_outdated:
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
        frame = pd.DataFrame(rows)
        if loaded.spectrum_type != "raman":
            frame["spectrum_type"] = loaded.spectrum_type
            if self.baseline_result is not None:
                frame["fit_input"] = "baseline_corrected_absorbance"
            elif loaded.spectrum_type == "ir_transmittance":
                frame["fit_input"] = "absorbance_from_transmittance"
            else:
                frame["fit_input"] = "imported_absorbance"
        frame.to_csv(file_path, index=False)
        self.status.showMessage(f"Exported peak parameters to {file_path}", 5000)

    def export_plot(self) -> None:
        if self.loaded is None or self.fit_outdated:
            return
        self._cancel_peak_drag()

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

