from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

import rampy as rp
import matplotlib.pyplot as plt


def sum_pseudovoigt(x: np.ndarray, *params: float) -> np.ndarray:
    fitted = np.zeros_like(x, dtype=float)
    for index in range(0, len(params), 4):
        amplitude, center, hwhm, l_ratio = params[index : index + 4]
        fitted += rp.pseudovoigt(x, amplitude, center, hwhm, l_ratio)
    return fitted


def detect_peak_candidates(x: np.ndarray, y: np.ndarray, max_peaks: int = 5) -> np.ndarray:
    mask = x >= 200.0
    peak_indices, properties = find_peaks(y[mask], prominence=250.0, distance=20)

    absolute_indices = np.flatnonzero(mask)[peak_indices]
    prominence_order = np.argsort(properties["prominences"])[::-1]
    selected = absolute_indices[prominence_order[:max_peaks]]
    return selected[np.argsort(x[selected])]


def main() -> None:
    data_path = Path(__file__).parent / "raw data" / "PYA_sample1_532nm_600grid_01.txt"
    output_dir = data_path.parent

    spectrum = np.genfromtxt(data_path)

    x = spectrum[:, 0]
    y = spectrum[:, 1]
    corrected, baseline = rp.baseline(x, y, method="rubberband")
    corrected = corrected.ravel()
    baseline = baseline.ravel()

    selected_peaks = detect_peak_candidates(x, corrected)

    initial_parameters: list[float] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    for peak_index in selected_peaks:
        peak_height = float(corrected[peak_index])
        peak_center = float(x[peak_index])
        initial_parameters.extend([peak_height, peak_center, 10.0, 0.5])
        lower_bounds.extend([0.0, peak_center - 12.0, 1.0, 0.0])
        upper_bounds.extend([np.inf, peak_center + 12.0, 60.0, 1.0])

    fitted_parameters, covariance = curve_fit(
        sum_pseudovoigt,
        x,
        corrected,
        p0=initial_parameters,
        bounds=(lower_bounds, upper_bounds),
        maxfev=50000,
    )

    fitted_signal = sum_pseudovoigt(x, *fitted_parameters)

    print(f"Loaded {data_path.name}")
    print(f"Shape: {spectrum.shape}")
    print("Selected peaks for fitting:")
    for peak_number, peak_index in enumerate(selected_peaks, start=1):
        print(f"  Peak {peak_number}: x = {x[peak_index]:.3f}, corrected y = {corrected[peak_index]:.2f}")

    print("Fit parameters:")
    for peak_number, start in enumerate(range(0, len(fitted_parameters), 4), start=1):
        amplitude, center, hwhm, l_ratio = fitted_parameters[start : start + 4]
        area = rp.area_peak("pseudovoigt", amplitude, hwhm, lorentzian_fraction=l_ratio)
        print(
            f"  Peak {peak_number}: amplitude={amplitude:.2f}, center={center:.3f}, "
            f"hwhm={hwhm:.3f}, l_ratio={l_ratio:.3f}, area={area:.2f}"
        )

    fit_report_path = output_dir / f"{data_path.stem}_fit_parameters.txt"
    with fit_report_path.open("w", encoding="utf-8") as report_file:
        report_file.write("Peak\tamplitude\tcenter\thwhm\tl_ratio\tarea\n")
        for peak_number, start in enumerate(range(0, len(fitted_parameters), 4), start=1):
            amplitude, center, hwhm, l_ratio = fitted_parameters[start : start + 4]
            area = rp.area_peak("pseudovoigt", amplitude, hwhm, lorentzian_fraction=l_ratio)
            report_file.write(
                f"{peak_number}\t{amplitude:.6f}\t{center:.6f}\t{hwhm:.6f}\t{l_ratio:.6f}\t{area:.6f}\n"
            )

    figure, (ax_raw, ax_corrected) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    ax_raw.plot(x, y, color="0.25", linewidth=1, label="Raw signal")
    ax_raw.plot(x, baseline, color="#d95f02", linewidth=1.5, label="Rubberband baseline")
    ax_raw.set_ylabel("Intensity, a.u.")
    ax_raw.legend(loc="best")
    ax_raw.set_title("Raman spectrum with baseline correction")

    ax_corrected.plot(x, corrected, color="black", linewidth=1, label="Baseline corrected")
    ax_corrected.plot(x, fitted_signal, color="#1b9e77", linewidth=2, label="Peak fit")

    for peak_number in range(0, len(fitted_parameters), 4):
        component = rp.pseudovoigt(x, *fitted_parameters[peak_number : peak_number + 4])
        ax_corrected.plot(x, component, linestyle="--", linewidth=1, alpha=0.8)

    ax_corrected.set_xlabel("Raman shift, cm$^{-1}$")
    ax_corrected.set_ylabel("Intensity, a.u.")
    ax_corrected.legend(loc="best")

    figure.tight_layout()

    output_path = output_dir / f"{data_path.stem}_baseline_fit.png"
    figure.savefig(output_path, dpi=200)

    print(f"Saved fit report to {fit_report_path}")
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()