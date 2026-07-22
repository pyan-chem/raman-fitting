from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

import rampy as rp

from models import FitResult, PeakGuess, PeakResult


SHAPE_PARAM_COUNTS = {
    "gaussian": 3,
    "lorentzian": 3,
    "pseudovoigt": 4,
}

CENTER_BOUND_OFFSET = 10.0
AMPLITUDE_BOUND_MULTIPLIER = 10.0
AMPLITUDE_BOUND_OFFSET = 1000.0
WIDTH_LOWER_BOUND = 0.1
WIDTH_UPPER_BOUND = 30.0
L_RATIO_LOWER_BOUND = 0.0
L_RATIO_UPPER_BOUND = 1.0


@dataclass(slots=True)
class PeakModelSlice:
    shape: str
    start: int
    stop: int


@dataclass(slots=True)
class ParameterSpec:
    peak_index: int
    name: str
    initial: float
    lower: float
    upper: float
    fixed: bool


def _peak_parameter_names(shape: str) -> list[str]:
    if shape == "pseudovoigt":
        return ["amplitude", "center", "width", "l_ratio"]
    return ["amplitude", "center", "width"]


def _peak_parameter_values(guess: PeakGuess) -> list[float]:
    values = [guess.amplitude, guess.center, guess.width]
    if guess.shape == "pseudovoigt":
        values.append(guess.l_ratio)
    return values


def _parameter_bounds(name: str, guess: PeakGuess) -> tuple[float, float]:
    if name == "amplitude":
        lower = 0.0
        upper = max(AMPLITUDE_BOUND_MULTIPLIER * guess.amplitude, guess.amplitude + AMPLITUDE_BOUND_OFFSET)
    elif name == "center":
        lower = guess.center - CENTER_BOUND_OFFSET
        upper = guess.center + CENTER_BOUND_OFFSET
    elif name == "width":
        lower = WIDTH_LOWER_BOUND
        upper = WIDTH_UPPER_BOUND
    elif name == "l_ratio":
        lower = L_RATIO_LOWER_BOUND
        upper = L_RATIO_UPPER_BOUND
    else:
        raise ValueError(f"Unsupported parameter name: {name}")
    return lower, upper


def _parameter_is_fixed(name: str, guess: PeakGuess) -> bool:
    return {
        "amplitude": guess.fix_amplitude,
        "center": guess.fix_center,
        "width": guess.fix_width,
        "l_ratio": guess.fix_l_ratio,
    }[name]


def build_parameter_specs(peak_guesses: list[PeakGuess]) -> list[ParameterSpec]:
    specs: list[ParameterSpec] = []
    for peak_index, guess in enumerate(peak_guesses):
        for name, initial in zip(_peak_parameter_names(guess.shape), _peak_parameter_values(guess), strict=True):
            lower, upper = _parameter_bounds(name, guess)
            specs.append(
                ParameterSpec(
                    peak_index=peak_index,
                    name=name,
                    initial=initial,
                    lower=lower,
                    upper=upper,
                    fixed=_parameter_is_fixed(name, guess),
                )
            )
    return specs


def _component(x: np.ndarray, guess: PeakGuess, params: tuple[float, ...]) -> np.ndarray:
    if guess.shape == "gaussian":
        amplitude, center, width = params
        return rp.gaussian(x, amplitude, center, width)
    if guess.shape == "lorentzian":
        amplitude, center, width = params
        return rp.lorentzian(x, amplitude, center, width)
    amplitude, center, width, l_ratio = params
    return rp.pseudovoigt(x, amplitude, center, width, l_ratio)


def _area(shape: str, amplitude: float, width: float, l_ratio: float | None) -> float:
    if shape == "pseudovoigt":
        return float(rp.area_peak("pseudovoigt", amplitude, width, lorentzian_fraction=float(l_ratio)))
    return float(rp.area_peak(shape, amplitude, width))


def build_model(peak_guesses: list[PeakGuess]):
    slices: list[PeakModelSlice] = []
    start = 0
    for guess in peak_guesses:
        stop = start + SHAPE_PARAM_COUNTS[guess.shape]
        slices.append(PeakModelSlice(shape=guess.shape, start=start, stop=stop))
        start = stop

    def model(x: np.ndarray, *params: float) -> np.ndarray:
        total = np.zeros_like(x, dtype=float)
        for guess, item in zip(peak_guesses, slices, strict=True):
            total += _component(x, guess, tuple(params[item.start : item.stop]))
        return total

    return model, slices


def _compose_peak_params(specs: list[ParameterSpec], free_values: np.ndarray | list[float]) -> list[list[float]]:
    values_by_peak: dict[int, list[float]] = {}
    free_index = 0

    for spec in specs:
        peak_values = values_by_peak.setdefault(spec.peak_index, [])
        if spec.fixed:
            peak_values.append(spec.initial)
        else:
            peak_values.append(float(free_values[free_index]))
            free_index += 1

    return [values_by_peak[index] for index in sorted(values_by_peak)]


def _evaluate_model_from_values(x: np.ndarray, peak_guesses: list[PeakGuess], values_by_peak: list[list[float]]) -> np.ndarray:
    total = np.zeros_like(x, dtype=float)
    for guess, params in zip(peak_guesses, values_by_peak, strict=True):
        total += _component(x, guess, tuple(params))
    return total


def fit_peaks(x: np.ndarray, y: np.ndarray, peak_guesses: list[PeakGuess]) -> FitResult:
    if not peak_guesses:
        raise ValueError("At least one peak guess is required.")

    model, slices = build_model(peak_guesses)
    specs = build_parameter_specs(peak_guesses)
    free_specs = [spec for spec in specs if not spec.fixed]

    if free_specs:
        initial = np.array([spec.initial for spec in free_specs], dtype=float)
        lower = np.array([spec.lower for spec in free_specs], dtype=float)
        upper = np.array([spec.upper for spec in free_specs], dtype=float)

        def residuals(free_values: np.ndarray) -> np.ndarray:
            values_by_peak = _compose_peak_params(specs, free_values)
            fitted = _evaluate_model_from_values(x, peak_guesses, values_by_peak)
            return fitted - y

        result = least_squares(
            residuals,
            initial,
            bounds=(lower, upper),
            max_nfev=50000,
        )

        if not result.success:
            raise ValueError(result.message)

        fitted_free = result.x
        total = _evaluate_model_from_values(x, peak_guesses, _compose_peak_params(specs, fitted_free))
        residual = y - total
        covariance = None
        if result.jac.size:
            jacobian = result.jac
            dof = max(1, len(y) - len(fitted_free))
            covariance = np.linalg.pinv(jacobian.T @ jacobian) * (2.0 * result.cost / dof)
        free_errors = np.sqrt(np.diag(covariance)) if covariance is not None and covariance.size else None
        fitted_params_source = _compose_peak_params(specs, fitted_free)
    else:
        fitted_params_source = [[spec.initial for spec in specs if spec.peak_index == peak_index] for peak_index in range(len(peak_guesses))]
        total = _evaluate_model_from_values(x, peak_guesses, fitted_params_source)
        residual = y - total
        covariance = None
        free_errors = None

    residual = y - total
    rss = float(np.sum(residual**2))
    rmse = float(np.sqrt(np.mean(residual**2)))
    total_variance = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - rss / total_variance) if total_variance else float("nan")

    components: list[np.ndarray] = []
    results: list[PeakResult] = []
    spec_to_free_index: dict[int, int] = {
        index: free_index for free_index, index in enumerate(i for i, spec in enumerate(specs) if not spec.fixed)
    }

    for peak_index, (guess, item) in enumerate(zip(peak_guesses, slices, strict=True), start=1):
        params = tuple(fitted_params_source[peak_index - 1])
        component = _component(x, guess, params)
        components.append(component)

        amplitude = float(params[0])
        center = float(params[1])
        width = float(params[2])
        l_ratio = float(params[3]) if guess.shape == "pseudovoigt" else None
        area = _area(guess.shape, amplitude, width, l_ratio)

        amplitude_stderr = None
        center_stderr = None
        width_stderr = None
        l_ratio_stderr = None
        if free_errors is not None:
            for local_index, name in enumerate(_peak_parameter_names(guess.shape)):
                spec_index = item.start + local_index
                spec = specs[spec_index]
                if spec.fixed:
                    continue
                free_index = spec_to_free_index[spec_index]
                stderr_value = float(free_errors[free_index])
                if name == "amplitude":
                    amplitude_stderr = stderr_value
                elif name == "center":
                    center_stderr = stderr_value
                elif name == "width":
                    width_stderr = stderr_value
                elif name == "l_ratio":
                    l_ratio_stderr = stderr_value

        results.append(
            PeakResult(
                index=peak_index,
                name=guess.name,
                shape=guess.shape,
                amplitude=amplitude,
                center=center,
                width=width,
                l_ratio=l_ratio,
                area=area,
                fixed_center=guess.fix_center,
                fixed_amplitude=guess.fix_amplitude,
                fixed_width=guess.fix_width,
                fixed_l_ratio=guess.fix_l_ratio,
                amplitude_stderr=amplitude_stderr,
                center_stderr=center_stderr,
                width_stderr=width_stderr,
                l_ratio_stderr=l_ratio_stderr,
            )
        )

    return FitResult(
        x=x,
        observed=y,
        total=total,
        residual=residual,
        components=components,
        component_curves=components.copy(),
        peaks=results,
        r2=r2,
        rmse=rmse,
        rss=rss,
        covariance=covariance,
    )

