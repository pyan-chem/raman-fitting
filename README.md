# Raman Spectrum Analyzer

A desktop Raman spectrum analysis tool built around `rampy` and `PySide6`. It supports importing Raman data, correcting the baseline, manually picking peaks, fitting peak models with fixed parameters, using reusable peak templates, and exporting processed spectra and fit parameters.

## Features

- Import Raman data from text-based files
- Baseline correction using `rampy`
- Manual peak picking from the corrected spectrum
- Peak fitting with fixed parameters
- Peak templates for reusing previously exported fit parameter sets
- Export of processed spectrum data and fit parameters

## Installation

This project is intended to run inside the existing `rampy` conda environment.

```bash
conda activate rampy
pip install -r requirements.txt
```

If you prefer to verify the environment first, make sure `rampy`, `PySide6`, `numpy`, `pandas`, `scipy`, `matplotlib`, and `pytest` are available.

## Run

Start the application from the project directory:

```bash
python ui_main.py
```

## Expected Input Data Format

- Use a plain text Raman spectrum file such as `.txt`, `.csv`, or `.dat`
- The file should contain at least two numeric columns:
  - Raman shift / x values
  - Intensity / y values
- The app can auto-detect common delimiters or you can choose one manually in the UI
- You can also select which columns to use for x and y after loading a file

Example:

```text
100  12.3
101  12.8
102  13.1
```

## Raw Data

Raw sample data is not included in this repository. A local example file may exist in the `raw data/` folder for testing, but the project is designed to work with your own exported Raman spectra.

## Basic Workflow

1. Import a Raman data file.
2. Apply baseline correction.
3. Add active peaks, or import a peak template.
4. Pick peak centers manually if needed.
5. Adjust peak shapes, names, and fixed parameters.
6. Fit the peaks.
7. Export the processed spectrum and fit parameters.

## Notes

- `peak_parameters.csv` contains fitted peak parameters for reuse as templates.
- `processed_spectrum.csv` contains the processed spectrum, fitted total curve, residual, and individual fitted peak curves.
- Peak templates are not fitted automatically; they must be applied to the active peaks first.
