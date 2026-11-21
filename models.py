from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


PeakShape = Literal["gaussian", "lorentzian", "pseudovoigt"]
SpectrumType = Literal["raman", "ir_absorbance", "ir_transmittance"]


@dataclass(slots=True)
class LoadedSpectrum:
    source_path: Path
    frame: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    delimiter: str
    x_column: int
    y_column: int
    spectrum_type: SpectrumType = "raman"
    absorbance_from_transmittance: np.ndarray | None = None

    @property
    def analysis_y(self) -> np.ndarray:
        if self.absorbance_from_transmittance is not None:
            return self.absorbance_from_transmittance
        return self.y


@dataclass(slots=True)
class BaselineSettings:
    method: str = "rubberband"
    roi: list[tuple[float, float]] = field(default_factory=list)
    polynomial_order: int = 1
    s: float = 2.0
    lam: float = 1e5
    p: float = 0.01
    niter: int = 10
    ratio: float = 0.01


@dataclass(slots=True)
class BaselineResult:
    x: np.ndarray
    raw_y: np.ndarray
    baseline: np.ndarray
    corrected: np.ndarray


@dataclass(slots=True)
class PeakGuess:
    shape: PeakShape
    amplitude: float
    center: float
    width: float
    name: str = ""
    l_ratio: float = 0.5
    name_is_custom: bool = False
    fix_amplitude: bool = False
    fix_center: bool = False
    fix_width: bool = False
    fix_l_ratio: bool = False


@dataclass(slots=True)
class PeakResult:
    index: int
    name: str
    shape: PeakShape
    amplitude: float
    center: float
    width: float
    l_ratio: float | None
    area: float
    fixed_center: bool = False
    fixed_amplitude: bool = False
    fixed_width: bool = False
    fixed_l_ratio: bool = False
    amplitude_stderr: float | None = None
    center_stderr: float | None = None
    width_stderr: float | None = None
    l_ratio_stderr: float | None = None


@dataclass(slots=True)
class FitResult:
    x: np.ndarray
    observed: np.ndarray
    total: np.ndarray
    residual: np.ndarray
    components: list[np.ndarray]
    peaks: list[PeakResult]
    r2: float
    rmse: float
    rss: float
    covariance: np.ndarray | None = None
    component_curves: list[np.ndarray] = field(default_factory=list)


@dataclass(slots=True)
class PeakTemplate:
    template_name: str
    source_path: Path
    peaks: list[PeakGuess]

