from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rampy
from matplotlib.backend_bases import KeyEvent, MouseButton, MouseEvent
from matplotlib.image import imread
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from models import BaselineSettings
from processing import apply_baseline
from ui_main import RamanAnalyzerWindow


@pytest.fixture
def workbench(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    monkeypatch.setattr(RamanAnalyzerWindow, "_settings", lambda self: settings)
    messages = []
    for level in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QtWidgets.QMessageBox, level, lambda parent, title, message: messages.append((title, message))
        )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = RamanAnalyzerWindow()
    yield window, messages
    window.close()
    app.processEvents()


@pytest.fixture
def spectrum_path(tmp_path):
    x = np.linspace(900, 1100, 401)
    peak = np.exp(-np.log(2) * ((x - 1000) / 7) ** 2)
    path = tmp_path / "spectrum.csv"
    np.savetxt(path, np.column_stack((x, peak, 100 * 10 ** -peak)), delimiter=",")
    return path


def add_peak_and_fit(window, path):
    window.file_path_edit.setText(str(path))
    window.load_spectrum()
    window.fit_x_min_spin.setValue(970)
    window.fit_x_max_spin.setValue(1030)
    window.add_peak_row()
    window.peak_table.cellWidget(0, window.PEAK_COL_CENTER).setValue(1000)
    window.peak_table.cellWidget(0, window.PEAK_COL_AMPLITUDE).setValue(1)
    window.peak_table.cellWidget(0, window.PEAK_COL_WIDTH).setValue(7)
    window.fit_peak_model()
    assert window.fit_result is not None


@pytest.mark.parametrize("edit", ["range", "center", "baseline", "import"])
def test_input_change_removes_old_fit_and_blocks_peak_export(workbench, spectrum_path, edit):
    window, messages = workbench
    add_peak_and_fit(window, spectrum_path)
    assert window.results_table.rowCount() == 1
    if edit == "range":
        window.fit_x_min_spin.setValue(980)
    elif edit == "center":
        window.peak_table.cellWidget(0, window.PEAK_COL_CENTER).setValue(1001)
    elif edit == "baseline":
        window.apply_baseline()
    else:
        window.load_spectrum()
    assert window.fit_result is None, messages
    assert window.results_table.rowCount() == 0
    assert not window.export_fit_button.isEnabled()


def test_fit_and_export_use_the_same_updated_range(workbench, spectrum_path, monkeypatch, tmp_path):
    window, messages = workbench
    add_peak_and_fit(window, spectrum_path)
    spectrum, residual = window.canvas.axes
    assert residual.get_visible()
    assert spectrum.get_shared_x_axes().joined(spectrum, residual)
    assert any(line.get_label() == "Total fit" for line in spectrum.lines)

    window.fit_x_min_spin.setValue(980)
    window.fit_x_max_spin.setValue(1020)
    assert not window.export_data_button.isEnabled()
    window.fit_peak_model()
    assert window.export_fit_button.isEnabled()
    csv_path = tmp_path / "export.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(csv_path), ""))
    window.export_processed_data()
    frame = pd.read_csv(csv_path).dropna(subset=["fitted_total"])
    assert (frame.raman_shift.min(), frame.raman_shift.max()) == (980, 1020)
    np.testing.assert_allclose(residual.lines[0].get_xdata(), frame.raman_shift)
    assert not messages


def test_import_preview_ir_transmittance_and_direction(workbench, spectrum_path, monkeypatch, tmp_path):
    window, messages = workbench
    window.file_path_edit.setText(str(spectrum_path))
    window.file_path_edit.editingFinished.emit()
    assert window.loaded is None
    assert window.import_preview.columnCount() == 3
    assert float(window.import_preview.item(0, 0).text()) == 900
    window.spectrum_type_combo.setCurrentIndex(window.spectrum_type_combo.findData("ir_transmittance"))
    window.y_column_combo.setCurrentIndex(2)
    window.load_spectrum()
    assert window.loaded is not None, messages
    assert window.loaded.y.min() == pytest.approx(10)
    assert window.loaded.analysis_y.max() == pytest.approx(1)
    assert window.canvas.axes[0].xaxis_inverted()
    window.axis_direction_checkbox.setChecked(False)
    assert not window.canvas.axes[0].xaxis_inverted()
    assert np.all(np.diff(window.loaded.x) > 0)

    csv_path: Path = tmp_path / "ir.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(csv_path), ""))
    window.export_processed_data()
    frame = pd.read_csv(csv_path)
    assert frame["wavenumber_cm-1"].is_monotonic_increasing
    assert frame["raw_transmittance_percent"].min() == pytest.approx(10)
    assert frame["input_absorbance"].max() == pytest.approx(1)

    add_peak_and_fit(window, spectrum_path)
    assert window.fit_result.peaks[0].center == pytest.approx(1000, abs=0.1)
    assert window.fit_result.observed.max() == pytest.approx(1)
    csv_path = tmp_path / "ir-peaks.csv"
    window.export_peak_parameters()
    peak = pd.read_csv(csv_path).iloc[0]
    assert peak["spectrum_type"] == "ir_transmittance"
    assert peak["fit_input"] == "absorbance_from_transmittance"
    assert not messages


def test_invalid_transmittance_does_not_replace_loaded_spectrum(workbench, spectrum_path, tmp_path):
    window, messages = workbench
    add_peak_and_fit(window, spectrum_path)
    active = window.loaded
    fit = window.fit_result
    invalid = tmp_path / "zero-transmittance.csv"
    np.savetxt(invalid, [[900, 75], [901, 0], [902, 76]], delimiter=",")
    window.file_path_edit.setText(str(invalid))
    window.spectrum_type_combo.setCurrentIndex(window.spectrum_type_combo.findData("ir_transmittance"))
    window.load_spectrum()
    assert window.loaded is active
    assert window.fit_result is fit
    assert "greater than zero" in messages[-1][1]


def test_changed_file_refreshes_preview_before_import(workbench, tmp_path):
    window, messages = workbench
    path = tmp_path / "regenerated.csv"
    path.write_text("900,10\n901,15\n902,10\n", encoding="utf-8")
    window.file_path_edit.setText(str(path))
    window.file_path_edit.editingFinished.emit()
    assert window.import_preview.columnCount() == 2

    path.write_text("900,1,20\n901,2,30\n902,3,20\n", encoding="utf-8")
    window.load_spectrum()
    assert window.loaded is None
    assert window.import_preview.columnCount() == 3
    window.y_column_combo.setCurrentIndex(2)
    window.load_spectrum()
    assert window.loaded is not None
    assert window.loaded.y.tolist() == [20, 30, 20]
    assert not messages


def test_weak_ir_peak_amplitude_survives_fit_and_table_writeback(workbench, tmp_path):
    window, messages = workbench
    x = np.linspace(980, 1020, 81)
    y = 0.00004 * np.exp(-np.log(2) * ((x - 1000) / 6) ** 2)
    path = tmp_path / "weak-absorbance.csv"
    np.savetxt(path, np.column_stack((x, y)), delimiter=",")
    window.file_path_edit.setText(str(path))
    window.spectrum_type_combo.setCurrentIndex(window.spectrum_type_combo.findData("ir_absorbance"))
    window.load_spectrum()
    window.add_peak_row()
    window.peak_table.cellWidget(0, window.PEAK_COL_WIDTH).setValue(6)
    amplitude = window.peak_table.cellWidget(0, window.PEAK_COL_AMPLITUDE)
    amplitude.setValue(0.00004)
    window.peak_table.cellWidget(0, window.PEAK_COL_FIX_AMPLITUDE).setChecked(True)
    window.fit_peak_model()
    assert window.fit_result is not None, messages
    assert window.fit_result.peaks[0].amplitude == pytest.approx(0.00004)
    assert amplitude.value() == pytest.approx(0.00004)


def test_automatic_fit_bounds_reopen_with_full_data_precision(workbench, tmp_path):
    window, messages = workbench
    bounds = (900.00006, 1099.99994)
    path = tmp_path / "fractional.csv"
    np.savetxt(path, [[bounds[0], 1], [1000, 2], [bounds[1], 3]], delimiter=",")
    window.file_path_edit.setText(str(path))
    window.load_spectrum()
    assert window.fit_range == pytest.approx(bounds, rel=0, abs=1e-10)
    original_range = window.fit_range
    window.close()

    reopened = RamanAnalyzerWindow()
    try:
        assert reopened.fit_range == original_range
        assert reopened.loaded is not None
        assert not messages
    finally:
        reopened.close()


@pytest.mark.parametrize("roi", ["", "[[900, 902]]"])
def test_polynomial_baseline_uses_samples_at_interval_bounds(workbench, tmp_path, roi):
    window, messages = workbench
    path = tmp_path / "short.csv"
    np.savetxt(path, [[900, 0], [901, 1], [902, 4]], delimiter=",")
    window.file_path_edit.setText(str(path))
    window.load_spectrum()
    window.baseline_method_combo.setCurrentText("poly")
    window.baseline_order_spin.setValue(2)
    window.baseline_roi_edit.setText(roi)
    window.apply_baseline()
    assert window.baseline_result is not None, messages
    np.testing.assert_allclose(window.baseline_result.corrected, 0, atol=1e-12)


def test_graphical_selection_creates_fit_and_baseline_ranges(workbench, spectrum_path):
    window, messages = workbench
    window.resize(1366, 768)
    window.show()
    window.file_path_edit.setText(str(spectrum_path))
    window.load_spectrum()
    window.settings_tabs.setCurrentIndex(2)

    def mouse(name, x):
        window.canvas.draw()
        axis = window.canvas.axes[0]
        px, py = axis.transData.transform((x, 0.2))
        event = MouseEvent(name, window.canvas, px, py, button=MouseButton.LEFT)
        window.canvas.callbacks.process(name, event)

    window.fit_range_button.click()
    mouse("button_press_event", 970)
    mouse("motion_notify_event", 1030)
    mouse("button_release_event", 1030)
    assert window.fit_range == pytest.approx((970, 1030), abs=1)

    window.settings_tabs.setCurrentIndex(1)
    window.baseline_method_combo.setCurrentText("poly")
    window.baseline_roi_button.click()
    mouse("button_press_event", 910)
    mouse("motion_notify_event", 930)
    mouse("button_release_event", 930)
    assert window._baseline_settings().roi[0] == pytest.approx((910, 930), abs=1)
    assert window.width() == 1366
    assert window.peak_table.viewport().width() > 700
    for index in range(window.settings_tabs.count()):
        window.settings_tabs.setCurrentIndex(index)
        QtWidgets.QApplication.processEvents()
        assert window.settings_tabs.currentWidget().horizontalScrollBar().maximum() == 0
    assert not messages


def test_many_peaks_keep_compact_legend_on_screen_and_export(
    workbench, spectrum_path, monkeypatch, tmp_path,
):
    window, messages = workbench
    window.resize(1366, 768)
    window.show()
    QtWidgets.QApplication.processEvents()
    add_peak_and_fit(window, spectrum_path)
    fit = window.fit_result
    assert fit is not None
    count = 42
    window.fit_result = replace(
        fit, peaks=[replace(fit.peaks[0], name=f"EMC peak {i}") for i in range(count)],
        components=fit.components * count,
    )
    window._redraw_current_state()
    window.canvas.draw()
    axis, residual = window.canvas.axes
    assert axis.bbox.height > 180
    assert residual.bbox.height > 35
    assert [entry.get_text() for entry in axis.get_legend().get_texts()] == ["Observed", "Total fit"]
    assert not any(
        button.text() in {"Show full legend", "Pick on plot"}
        for button in window.findChildren(QtWidgets.QAbstractButton)
    )
    destination = tmp_path / "analysis.png"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(destination), ""))
    window.export_plot()
    assert imread(destination).shape[1] > 500
    assert not window.canvas.figure.legends
    assert not messages


def plot_mouse(window, action, x):
    axis = window.canvas.axes[0]
    px, py = axis.get_xaxis_transform().transform((x, 0.5))
    event = MouseEvent(action, window.canvas, px, py, button=MouseButton.LEFT)
    window.canvas.callbacks.process(action, event)


@pytest.mark.parametrize("spectrum_type", ["raman", "ir_absorbance"])
def test_click_and_drag_activates_and_updates_only_the_target_peak(workbench, spectrum_path, spectrum_type):
    window, messages = workbench
    window.resize(1366, 768)
    window.show()
    window.spectrum_type_combo.setCurrentIndex(window.spectrum_type_combo.findData(spectrum_type))
    window.file_path_edit.setText(str(spectrum_path))
    window.load_spectrum()
    window.add_peak_row()
    first = window.peak_table.cellWidget(0, window.PEAK_COL_CENTER)
    first.setValue(970)
    width = window.peak_table.cellWidget(0, window.PEAK_COL_WIDTH)
    amplitude = window.peak_table.cellWidget(0, window.PEAK_COL_AMPLITUDE)
    width.setValue(12)
    amplitude.setValue(7)
    window.add_peak_row()
    second = window.peak_table.cellWidget(1, window.PEAK_COL_CENTER)
    second.setValue(1030)
    window.canvas.draw()
    assert window.peak_table.currentRow() == 1
    plot_mouse(window, "button_press_event", 970)
    assert window.peak_table.currentRow() == 0
    assert window.peak_list.currentRow() == 0
    plot_mouse(window, "motion_notify_event", 990)
    assert first.value() == 970
    assert window.selected_center_spin.value() == pytest.approx(990, abs=0.5)
    plot_mouse(window, "button_release_event", 990)
    assert first.value() == pytest.approx(990, abs=0.5)
    assert second.value() == 1030
    assert width.value() == 12
    assert amplitude.value() == 7
    assert not messages


def test_plot_click_keeps_fit_and_drag_commit_invalidates_it(workbench, spectrum_path):
    window, messages = workbench
    add_peak_and_fit(window, spectrum_path)
    window.canvas.draw()
    fitted = window.fit_result
    plot_mouse(window, "button_press_event", 1000)
    plot_mouse(window, "button_release_event", 1000)
    assert window.fit_result is fitted
    assert window.export_fit_button.isEnabled()
    plot_mouse(window, "button_press_event", 1000)
    plot_mouse(window, "motion_notify_event", 1010)
    assert window.fit_result is fitted
    plot_mouse(window, "button_release_event", 1010)
    assert window.fit_result is None
    assert not window.export_fit_button.isEnabled()
    assert window.peak_table.cellWidget(0, window.PEAK_COL_CENTER).value() == pytest.approx(1010, abs=0.5)
    assert not messages


def test_canceling_drag_restores_preview_and_preserves_fit(workbench, spectrum_path):
    window, _ = workbench
    add_peak_and_fit(window, spectrum_path)
    window.canvas.draw()
    old_fit = window.fit_result
    plot_mouse(window, "button_press_event", 1000)
    plot_mouse(window, "motion_notify_event", 1020)
    assert window.selected_center_spin.value() > 1019
    escape = KeyEvent("key_press_event", window.canvas, key="escape")
    window.canvas.callbacks.process("key_press_event", escape)
    plot_mouse(window, "button_release_event", 1020)
    assert window.selected_center_spin.value() == 1000
    assert window.fit_result is old_fit
    assert window.export_fit_button.isEnabled()


def test_drag_stays_in_fit_range_and_keeps_zoom_after_invalidating_fit(workbench, spectrum_path):
    window, _ = workbench
    add_peak_and_fit(window, spectrum_path)
    xlim = (960, 1040)
    axis = window.canvas.axes[0]
    axis.set_xlim(xlim)
    window.canvas.draw()
    plot_mouse(window, "button_press_event", 1000)
    plot_mouse(window, "motion_notify_event", 1038)
    plot_mouse(window, "button_release_event", 1038)
    assert window.fit_result is None
    assert window.selected_center_spin.value() == 1030
    assert axis.get_xlim() == xlim
    window.toolbar.home()
    assert axis.get_xlim() == (900, 1100)


def test_peak_editor_and_sidebar_select_the_same_row(workbench, spectrum_path):
    window, _ = workbench
    window.show()
    window.file_path_edit.setText(str(spectrum_path))
    window.load_spectrum()
    window.add_peak_row()
    window.add_peak_row()
    field = window.peak_table.cellWidget(0, window.PEAK_COL_CENTER).lineEdit()
    QtTest.QTest.mouseClick(field, QtCore.Qt.MouseButton.LeftButton)
    assert window.peak_list.currentRow() == 0
    window.peak_list.setCurrentRow(1)
    window.selected_center_spin.setValue(1025)
    assert window.peak_table.currentRow() == 1
    assert window.peak_table.cellWidget(1, window.PEAK_COL_CENTER).value() == 1025
    assert window.peak_table.cellWidget(0, window.PEAK_COL_CENTER).value() == 1000


def test_wheel_scrolls_page_without_modifying_focused_fields(workbench, spectrum_path):
    window, messages = workbench
    window.show()
    window.file_path_edit.setText(str(spectrum_path))
    window.load_spectrum()
    window.settings_tabs.setCurrentIndex(2)
    scroll = window.settings_tabs.currentWidget()
    scroll.setFixedHeight(95)
    QtTest.QTest.qWait(20)
    bar = scroll.verticalScrollBar()
    assert bar.maximum() > 0

    def wheel(widget):
        pos = widget.rect().center()
        event = QtGui.QWheelEvent(
            QtCore.QPointF(pos), QtCore.QPointF(widget.mapToGlobal(pos)),
            QtCore.QPoint(), QtCore.QPoint(0, -120), QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False,
        )
        widget.setFocus()
        QtWidgets.QApplication.sendEvent(widget, event)

    fit_lower = window.fit_x_min_spin.value()
    wheel(window.fit_x_min_spin)
    assert window.fit_x_min_spin.value() == fit_lower
    assert bar.value() > 0
    window.settings_tabs.setCurrentIndex(1)
    method = window.baseline_method_combo.currentIndex()
    wheel(window.baseline_method_combo)
    assert window.baseline_method_combo.currentIndex() == method
    assert not messages


def test_home_and_full_view_restore_current_signed_data_after_switching_views(workbench, tmp_path):
    window, messages = workbench
    x = np.linspace(900, 1100, 401)
    signal = 200 + np.cos(x)
    path = tmp_path / "offset.csv"
    np.savetxt(path, np.column_stack((x, signal)), delimiter=",")
    window.file_path_edit.setText(str(path))
    window.load_spectrum()
    window.baseline_method_combo.setCurrentText("poly")
    window.apply_baseline()
    assert window.baseline_result is not None
    axis = window.canvas.axes[0]
    assert axis.get_ylim()[0] > 0

    window.plot_view.setCurrentIndex(0)
    negative = float(window.baseline_result.corrected.min())
    assert negative < 0
    axis.set_ylim(0, 1)
    window.toolbar.push_current()
    window.toolbar.home()
    assert axis.get_ylim()[0] < negative
    axis.set_ylim(0, 1)
    window._reset_plot_view()
    assert axis.get_ylim()[0] < negative
    assert axis.get_xlim() == (900, 1100)
    assert not messages


def test_baseline_input_bounds_and_method_fields(workbench):
    window, _ = workbench
    window.baseline_method_combo.setCurrentText("arPLS")
    assert window.baseline_ratio_spin.minimum() > 0
    assert window.baseline_ratio_spin.maximum() < 1
    assert window.baseline_form.isRowVisible(window.baseline_ratio_spin)
    assert not window.baseline_form.isRowVisible(window.baseline_niter_spin)
    window.baseline_method_combo.setCurrentText("als")
    assert 0 < window.baseline_p_spin.minimum() < window.baseline_p_spin.maximum() < 1
    assert window.baseline_lam_spin.minimum() > 0
    assert window.baseline_niter_spin.minimum() == 1
    assert window.baseline_form.isRowVisible(window.baseline_niter_spin)
    window.baseline_method_combo.setCurrentText("poly")
    assert window.baseline_order_spin.minimum() == 0
    assert window.baseline_s_spin.minimum() == 0


@pytest.mark.parametrize(("settings", "parameter"), [
    (BaselineSettings(method="arPLS", ratio=0), "ratio"),
    (BaselineSettings(method="arPLS", ratio=1), "ratio"),
    (BaselineSettings(method="arPLS", lam=float("inf")), "lambda"),
    (BaselineSettings(method="als", p=0), "p"),
    (BaselineSettings(method="als", p=1), "p"),
    (BaselineSettings(method="als", niter=0), "iterations"),
    (BaselineSettings(method="spline", s=-1), "smoothing"),
    (BaselineSettings(method="poly", polynomial_order=-1), "degree"),
])
def test_invalid_baseline_parameters_are_rejected_before_solver(monkeypatch, settings, parameter):
    def should_not_run(*args, **kwargs):
        pytest.fail("Invalid baseline settings reached the Rampy solver")

    monkeypatch.setattr("processing.rp.baseline", should_not_run)
    with pytest.raises(ValueError, match=parameter):
        x = np.arange(20, dtype=float)
        apply_baseline(x, np.sin(x), settings)


def test_arpls_matches_rampy_on_regular_noisy_spectrum():
    x = np.linspace(100, 1000, 401)
    rng = np.random.default_rng(21)
    y = 10 + 0.001 * x + 3 * np.exp(-((x - 450) / 20) ** 2) + rng.normal(0, 0.03, x.size)
    _, expected = rampy.baseline(x, y, method="arPLS", lam=1e5, ratio=0.01)
    result = apply_baseline(x, y, BaselineSettings(method="arPLS"))
    np.testing.assert_allclose(result.baseline, expected.ravel(), rtol=1e-9, atol=1e-9)


def test_arpls_finishes_on_flat_spectrum():
    x = np.linspace(100, 2000, 4173)
    y = np.full(x.shape, 5.0)
    result = apply_baseline(x, y, BaselineSettings(method="arPLS", ratio=1e-6))
    np.testing.assert_array_equal(result.baseline, y)
    np.testing.assert_array_equal(result.corrected, 0)


@pytest.mark.parametrize("x", [np.arange(4, dtype=float), np.array([0, 1, np.nan])])
def test_arpls_rejects_misaligned_or_nonfinite_x(x):
    with pytest.raises(ValueError, match="finite|shape"):
        apply_baseline(x, np.array([1.5, 3.0, 1.5]), BaselineSettings(method="arPLS"))


def test_legacy_invalid_convergence_values_reopen_with_safe_defaults(workbench):
    window, _ = workbench
    settings = window._settings()
    settings.setValue("baseline_ratio", 0)
    settings.setValue("baseline_p", 1)
    reopened = RamanAnalyzerWindow()
    try:
        assert reopened.baseline_ratio_spin.value() == BaselineSettings().ratio
        assert reopened.baseline_p_spin.value() == BaselineSettings().p
    finally:
        reopened.close()


def test_settings_tabs_end_at_content_instead_of_filling_sidebar(workbench, spectrum_path):
    window, messages = workbench
    window.resize(1366, 768)
    window.show()
    add_peak_and_fit(window, spectrum_path)
    window.settings_tabs.setCurrentIndex(2)
    QtWidgets.QApplication.processEvents()
    assert window.settings_tabs.height() < window.canvas.height()
    assert window.spectrum_summary.isVisible()
    window.settings_tabs.setCurrentIndex(0)
    window.spectrum_type_combo.setCurrentIndex(window.spectrum_type_combo.findData("ir_transmittance"))
    QtTest.QTest.qWait(20)
    assert window.settings_tabs.currentWidget().verticalScrollBar().maximum() == 0
    assert not messages
