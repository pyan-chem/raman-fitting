from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from PySide6 import QtWidgets

from data_loader import load_spectrum
from fitting import fit_peaks
from models import BaselineSettings, LoadedSpectrum, PeakGuess
from processing import apply_baseline, crop_range
from templates import parse_peak_template_csv


def test_load_two_column_raman_data(tmp_path: Path) -> None:
    data_path = tmp_path / "spectrum.txt"
    data_path.write_text(
        "# header\n"
        "50 10\n"
        "40 9\n"
        "bad row\n"
        "60 12\n",
        encoding="utf-8",
    )

    loaded = load_spectrum(data_path, delimiter="auto", x_column=0, y_column=1)

    assert loaded.x.tolist() == [40.0, 50.0, 60.0]
    assert loaded.y.tolist() == [9.0, 10.0, 12.0]


def test_crop_selected_raman_shift_range() -> None:
    x = np.array([10.0, 20.0, 30.0, 40.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    cropped_x, cropped_y = crop_range(x, y, 15.0, 35.0)

    assert cropped_x.tolist() == [20.0, 30.0]
    assert cropped_y.tolist() == [2.0, 3.0]


def test_baseline_correction_wrapper() -> None:
    x = np.linspace(100.0, 800.0, 400)
    baseline = 0.02 * x + 5.0
    peak = 50.0 * np.exp(-np.log(2.0) * ((x - 420.0) / 12.0) ** 2)
    y = baseline + peak

    result = apply_baseline(x, y, BaselineSettings(method="poly", polynomial_order=1))

    assert result.baseline.shape == x.shape
    assert result.corrected.shape == x.shape
    assert np.max(result.corrected) > 40.0


def test_peak_fitting_wrapper_with_synthetic_gaussian_data() -> None:
    x = np.linspace(100.0, 800.0, 400)
    baseline = 0.01 * x + 2.0
    peak = 80.0 * np.exp(-np.log(2.0) * ((x - 420.0) / 10.0) ** 2)
    y = baseline + peak

    baseline_result = apply_baseline(x, y, BaselineSettings(method="poly", polynomial_order=1))
    fit = fit_peaks(
        baseline_result.x,
        baseline_result.corrected,
        [PeakGuess(shape="gaussian", amplitude=70.0, center=418.0, width=8.0)],
    )

    assert len(fit.peaks) == 1
    assert abs(fit.peaks[0].center - 420.0) < 5.0
    assert fit.r2 > 0.95


def test_peak_fitting_keeps_fixed_parameters_constant() -> None:
    x = np.linspace(100.0, 800.0, 400)
    baseline = 0.01 * x + 2.0
    peak = 80.0 * np.exp(-np.log(2.0) * ((x - 420.0) / 10.0) ** 2)
    y = baseline + peak

    baseline_result = apply_baseline(x, y, BaselineSettings(method="poly", polynomial_order=1))
    fit = fit_peaks(
        baseline_result.x,
        baseline_result.corrected,
        [
            PeakGuess(
                shape="gaussian",
                amplitude=70.0,
                center=418.0,
                width=8.0,
                fix_center=True,
                fix_width=True,
            )
        ],
    )

    assert len(fit.peaks) == 1
    assert fit.peaks[0].center == 418.0
    assert fit.peaks[0].width == 8.0
    assert fit.peaks[0].amplitude != 70.0


def test_peak_fitting_allows_zero_initial_amplitude() -> None:
    x = np.linspace(100.0, 800.0, 400)
    baseline = 0.01 * x + 2.0
    peak = 70.0 * np.exp(-np.log(2.0) * ((x - 420.0) / 10.0) ** 2)
    y = baseline + peak

    baseline_result = apply_baseline(x, y, BaselineSettings(method="poly", polynomial_order=1))
    fit = fit_peaks(
        baseline_result.x,
        baseline_result.corrected,
        [PeakGuess(shape="gaussian", amplitude=0.0, center=418.0, width=8.0)],
    )

    assert len(fit.peaks) == 1
    assert fit.peaks[0].amplitude >= 0.0
    assert fit.peaks[0].amplitude > 0.0


def test_processed_export_includes_individual_peak_curves() -> None:
    x = np.linspace(100.0, 800.0, 400)
    baseline = 0.01 * x + 2.0
    peak_1 = 60.0 * np.exp(-np.log(2.0) * ((x - 360.0) / 9.0) ** 2)
    peak_2 = 45.0 * np.exp(-np.log(2.0) * ((x - 520.0) / 14.0) ** 2)
    y = baseline + peak_1 + peak_2

    loaded = LoadedSpectrum(
        source_path=Path("synthetic.txt"),
        frame=pd.DataFrame({"x": x, "y": y}),
        x=x,
        y=y,
        delimiter="auto",
        x_column=0,
        y_column=1,
    )
    baseline_result = apply_baseline(x, y, BaselineSettings(method="poly", polynomial_order=1))
    fit = fit_peaks(
        baseline_result.x,
        baseline_result.corrected,
        [
            PeakGuess(shape="gaussian", amplitude=55.0, center=358.0, width=8.0),
            PeakGuess(shape="gaussian", amplitude=40.0, center=518.0, width=12.0),
        ],
    )

    from ui_main import build_processed_spectrum_frame

    frame = build_processed_spectrum_frame(loaded, baseline_result, fit)

    assert "peak_1" in frame.columns
    assert "peak_2" in frame.columns

    fitted_mask = frame["fitted_total"].notna()
    peak_sum = frame.loc[fitted_mask, "peak_1"] + frame.loc[fitted_mask, "peak_2"]
    assert np.allclose(peak_sum.to_numpy(), frame.loc[fitted_mask, "fitted_total"].to_numpy(), atol=1e-6)


def test_processed_export_uses_sanitized_unique_peak_names() -> None:
    x = np.linspace(100.0, 800.0, 400)
    baseline = 0.01 * x + 2.0
    peak_1 = 60.0 * np.exp(-np.log(2.0) * ((x - 360.0) / 9.0) ** 2)
    peak_2 = 45.0 * np.exp(-np.log(2.0) * ((x - 520.0) / 14.0) ** 2)
    y = baseline + peak_1 + peak_2

    loaded = LoadedSpectrum(
        source_path=Path("synthetic.txt"),
        frame=pd.DataFrame({"x": x, "y": y}),
        x=x,
        y=y,
        delimiter="auto",
        x_column=0,
        y_column=1,
    )
    baseline_result = apply_baseline(x, y, BaselineSettings(method="poly", polynomial_order=1))
    fit = fit_peaks(
        baseline_result.x,
        baseline_result.corrected,
        [
            PeakGuess(shape="gaussian", amplitude=55.0, center=358.0, width=8.0, name="FEMC 1"),
            PeakGuess(shape="gaussian", amplitude=40.0, center=518.0, width=12.0, name="FEMC/1"),
        ],
    )

    from ui_main import build_processed_spectrum_frame

    frame = build_processed_spectrum_frame(loaded, baseline_result, fit)

    assert "FEMC_1" in frame.columns
    assert "FEMC_1_2" in frame.columns

    fitted_mask = frame["fitted_total"].notna()
    peak_sum = frame.loc[fitted_mask, "FEMC_1"] + frame.loc[fitted_mask, "FEMC_1_2"]
    assert np.allclose(peak_sum.to_numpy(), frame.loc[fitted_mask, "fitted_total"].to_numpy(), atol=1e-6)


def test_peak_row_add_and_remove_preserves_remaining_rows(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from ui_main import RamanAnalyzerWindow

    class InMemorySettings:
        def __init__(self) -> None:
            self.data: dict[str, object] = {}

        def value(self, key: str, default: object = None) -> object:
            return self.data.get(key, default)

        def setValue(self, key: str, value: object) -> None:
            self.data[key] = value

    settings = InMemorySettings()
    monkeypatch.setattr(RamanAnalyzerWindow, "_settings", lambda self: settings)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = RamanAnalyzerWindow()
    window._refresh_controls_enabled(True)

    window.add_peak_row()
    window.add_peak_row()

    first_center = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(0, window.PEAK_COL_CENTER))
    first_amplitude = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(0, window.PEAK_COL_AMPLITUDE))
    second_center = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(1, window.PEAK_COL_CENTER))
    second_amplitude = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(1, window.PEAK_COL_AMPLITUDE))

    first_center.setValue(310.0)
    first_amplitude.setValue(12.0)
    second_center.setValue(540.0)
    second_amplitude.setValue(34.0)

    window.fix_all_center_checkbox.setChecked(True)
    window.fix_all_amplitude_checkbox.setChecked(True)
    window.fix_all_width_checkbox.setChecked(True)
    window.fix_all_l_ratio_checkbox.setChecked(True)

    for row in range(window.peak_table.rowCount()):
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_CENTER)).isChecked() is True
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_AMPLITUDE)).isChecked() is True
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_WIDTH)).isChecked() is True
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_L_RATIO)).isChecked() is True

    window.fix_all_center_checkbox.setChecked(False)
    window.fix_all_amplitude_checkbox.setChecked(False)
    window.fix_all_width_checkbox.setChecked(False)
    window.fix_all_l_ratio_checkbox.setChecked(False)

    for row in range(window.peak_table.rowCount()):
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_CENTER)).isChecked() is False
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_AMPLITUDE)).isChecked() is False
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_WIDTH)).isChecked() is False
        assert cast(QtWidgets.QCheckBox, window.peak_table.cellWidget(row, window.PEAK_COL_FIX_L_RATIO)).isChecked() is False

    window.peak_table.selectRow(0)
    window.remove_selected_peak_row()

    assert window.peak_table.rowCount() == 1
    remaining_center = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(0, window.PEAK_COL_CENTER))
    remaining_amplitude = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(0, window.PEAK_COL_AMPLITUDE))
    assert remaining_center.value() == 540.0
    assert remaining_amplitude.value() == 34.0
    assert window.show_legend_checkbox.isChecked() is False
    assert window.show_peak_labels_checkbox.isChecked() is False
    assert window.template_list_widget.minimumHeight() >= 140
    assert window.template_preview_table.minimumHeight() >= 220

    window.close()
    app.quit()


def test_negative_amplitude_is_rejected_by_validation(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from ui_main import RamanAnalyzerWindow

    class InMemorySettings:
        def __init__(self) -> None:
            self.data: dict[str, object] = {}

        def value(self, key: str, default: object = None) -> object:
            return self.data.get(key, default)

        def setValue(self, key: str, value: object) -> None:
            self.data[key] = value

    settings = InMemorySettings()
    monkeypatch.setattr(RamanAnalyzerWindow, "_settings", lambda self: settings)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = RamanAnalyzerWindow()
    window.loaded = LoadedSpectrum(
        source_path=Path("synthetic.txt"),
        frame=pd.DataFrame({"x": [100.0, 200.0], "y": [1.0, 2.0]}),
        x=np.array([100.0, 200.0]),
        y=np.array([1.0, 2.0]),
        delimiter="auto",
        x_column=0,
        y_column=1,
    )

    issues = window._validate_peak_guesses(
        100.0,
        200.0,
        [PeakGuess(shape="gaussian", amplitude=-1.0, center=150.0, width=8.0)],
    )

    assert any("non-negative" in issue for issue in issues)

    window.close()
    app.quit()


def test_peak_template_parser_supports_name_and_fixed_columns(tmp_path: Path) -> None:
    template_path = tmp_path / "sample_fit_parameters.csv"
    template_path.write_text(
        "name,shape,center,amplitude,width,l_ratio,fixed_center,fixed_amplitude,fixed_width,fixed_l_ratio\n"
        "D band,pseudovoigt,1350.0,120.0,18.0,0.55,True,False,True,False\n",
        encoding="utf-8",
    )

    result = parse_peak_template_csv(template_path)

    assert result.template.template_name == "sample_fit_parameters.csv"
    assert result.template.peaks[0].name == "D band"
    assert result.template.peaks[0].shape == "pseudovoigt"
    assert result.template.peaks[0].fix_center is True
    assert result.template.peaks[0].fix_width is True


def test_peak_template_parser_defaults_missing_name_and_fixed_columns(tmp_path: Path) -> None:
    template_path = tmp_path / "old_fit_parameters.csv"
    template_path.write_text(
        "peak_index,shape,center,amplitude,width,l_ratio,area\n"
        "1,gaussian,420.0,88.0,10.0,,1000.0\n"
        "2,pseudovoigt,520.0,55.0,12.0,0.25,800.0\n",
        encoding="utf-8",
    )

    result = parse_peak_template_csv(template_path)

    assert [peak.name for peak in result.template.peaks] == ["Peak 1", "Peak 2"]
    assert all(peak.name_is_custom is False for peak in result.template.peaks)
    assert all(peak.fix_center is False for peak in result.template.peaks)
    assert result.template.peaks[0].l_ratio == 0.0
    assert result.template.peaks[1].l_ratio == 0.25


def test_template_append_and_replace_preserve_existing_active_peaks(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from templates import parse_peak_template_csv
    from ui_main import RamanAnalyzerWindow

    class InMemorySettings:
        def __init__(self) -> None:
            self.data: dict[str, object] = {}

        def value(self, key: str, default: object = None) -> object:
            return self.data.get(key, default)

        def setValue(self, key: str, value: object) -> None:
            self.data[key] = value

    template_path = tmp_path / "template.csv"
    template_path.write_text(
        "name,shape,center,amplitude,width,l_ratio,fixed_center,fixed_amplitude,fixed_width,fixed_l_ratio\n"
        "D band,pseudovoigt,1350.0,120.0,18.0,0.55,True,False,True,False\n"
        "G band,gaussian,1580.0,90.0,12.0,,False,False,False,False\n",
        encoding="utf-8",
    )
    template = parse_peak_template_csv(template_path).template

    settings = InMemorySettings()
    monkeypatch.setattr(RamanAnalyzerWindow, "_settings", lambda self: settings)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = RamanAnalyzerWindow()
    window._refresh_controls_enabled(True)

    window.add_peak_row()
    window.add_peak_row()
    first_name = cast(QtWidgets.QLineEdit, window.peak_table.cellWidget(0, window.PEAK_COL_NAME))
    first_center = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(0, window.PEAK_COL_CENTER))
    first_name.setText("D band")
    window.peak_name_is_custom[0] = True
    first_center.setValue(300.0)

    second_center = cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(1, window.PEAK_COL_CENTER))
    second_center.setValue(600.0)

    window.templates = [template]
    window._refresh_template_list(0)
    window.append_selected_template_to_active_peaks()

    assert window.peak_table.rowCount() == 4
    assert cast(QtWidgets.QLineEdit, window.peak_table.cellWidget(0, window.PEAK_COL_NAME)).text() == "D band"
    assert cast(QtWidgets.QDoubleSpinBox, window.peak_table.cellWidget(0, window.PEAK_COL_CENTER)).value() == 300.0
    assert cast(QtWidgets.QLineEdit, window.peak_table.cellWidget(2, window.PEAK_COL_NAME)).text() == "D band"
    assert cast(QtWidgets.QLineEdit, window.peak_table.cellWidget(3, window.PEAK_COL_NAME)).text() == "G band"

    window.replace_active_peaks_with_selected_template()

    assert window.peak_table.rowCount() == 2
    assert cast(QtWidgets.QLineEdit, window.peak_table.cellWidget(0, window.PEAK_COL_NAME)).text() == "D band"
    assert cast(QtWidgets.QLineEdit, window.peak_table.cellWidget(1, window.PEAK_COL_NAME)).text() == "G band"

    window.close()
    app.quit()
