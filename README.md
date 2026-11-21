# Raman / IR Spectrum Analyzer

A desktop tool for baseline correction, peak fitting, and export of Raman and infrared spectra. The PySide6 interface combines the spectrum, fit residuals, and editable peak parameters in one window.

## Quick start

Python 3.12 is the tested version. To install from a fresh checkout with Conda, run the following commands. You can also activate an existing environment and start from the `python -m pip install` command.

```bash
git clone https://github.com/pyan-chem/raman-fitting.git
cd raman-fitting
conda create -n raman-fitting python=3.12 pip
conda activate raman-fitting
python -m pip install -r requirements.txt
python ui_main.py
```

## Import a spectrum

Open a `.txt`, `.csv`, or `.dat` file and check the preview in **Import**. Select the X column (Raman shift or IR wavenumber in cm⁻¹) and the Y column (Raman intensity, IR absorbance, or IR percent transmittance). The app can detect common delimiters automatically. You can also set the delimiter in **Import**.

For example, save these two columns as a text file to try the import preview.

```text
100  12.3
101  12.8
102  13.1
```

For IR percent transmittance, baseline correction and fitting use absorbance computed as `A = 2 − log10(%T)`. Select **Original %T** to inspect the measured values. The conversion requires positive transmittance values. IR plots default to a descending wavenumber axis, which you can change in **Import**. Spectrum CSVs use ascending X order.

## Fit peaks

1. Optionally apply baseline correction in **Baseline**. Polynomial and spline correction support intervals selected on the plot or entered numerically. An empty interval field uses the full spectrum.
2. In **Fit**, drag a fit range on the plot or enter numeric bounds. **Full view** and the plot toolbar's Home button reset zoom for the current view independently of the fit range.
3. Add peaks in **Peak parameters** or use **Apply template…** to load peak definitions. Choose Gaussian, Lorentzian, or pseudo-Voigt shapes and lock any parameters to hold them fixed during fitting.
4. Click a peak in the table, in the **Fit peaks** list, or on its vertical center marker in **Analysis view**. Drag the marker horizontally and release to update its center within the fit range. Press **Esc** during a drag to cancel. Use the sidebar's **Center** field for precise edits.
5. Select **Run Fit** and check the total fit, individual components, residuals, and **Fit results** table. After editing the fitting inputs, run the fit again to refresh results and restore fit exports.

The mouse wheel scrolls pages and tables. Edit numbers by typing or using the input arrows. Choose a dropdown value explicitly.

## Baseline settings

| Method | Controls and defaults |
| --- | --- |
| Rubberband | Uses the full spectrum without adjustable parameters. |
| Polynomial | Degree 0–12, default 1. Choose baseline intervals with at least degree + 1 distinct X values. |
| Spline | Smoothing 0–1,000,000, default 2. The cubic spline needs at least four distinct X values. Zero interpolates the selected samples and requires distinct X values. |
| ALS | Smoothness λ from 1 to 10¹², default 10⁵. The weight `p` ranges from 0.000001 to 0.999999, default 0.01. Iterations range from 1 to 500, default 10. |
| arPLS | Uses the same λ control. The relative convergence tolerance ranges from 0.000001 to 0.999999, default 0.01. The solver reports if it reaches 200 iterations without converging. |

Larger λ values favor smoother baselines. For positive peaks, smaller ALS `p` values put less weight on points above the baseline. Smaller arPLS tolerances require closer convergence.

## Export results

- **Spectrum data (CSV)** includes the input spectrum and baseline fields. A completed fit adds the fitted total, residual, and component curves. For IR transmittance, the CSV includes both measured percent transmittance and converted absorbance.
- **Peak parameters (CSV)** includes fitted peak parameters, lock settings, and available standard errors. Reuse this file as a template for another spectrum.
- **Current plot (PNG / PDF)** exports the plot in the current view.

## Run the tests

```bash
python -m pytest -q
```

## License

Copyright © 2026 pyan-chem. This project is licensed under the GNU General Public License, version 3 only (GPL-3.0-only). See [LICENSE](LICENSE).
