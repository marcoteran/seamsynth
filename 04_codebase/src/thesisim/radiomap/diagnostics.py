"""Controlled native-model recovery, separate from confounded world RSS/range QA."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.io.preview import _json
from thesisim.radiomap.project import RadioMapProject
from thesisim.rf.config import PropagationConfig, Transmitter
from thesisim.rf.propagation import FloatArray, NativePropagation
from thesisim.world.composition import World


@dataclass(frozen=True)
class LogDistanceFit:
    """OLS intercept dBm, dimensionless exponent, residual sigma dB (N-2 divisor)."""

    intercept_dbm: float
    exponent: float
    sigma_db: float


def fit_log_distance(distance: FloatArray, rss: FloatArray, d0: float) -> LogDistanceFit:
    """Fit finite uncensored values; reject nonestimable inputs, never drop rows."""
    if (
        distance.ndim != 1
        or rss.shape != distance.shape
        or len(distance) < 3
        or not np.isfinite(d0)
        or d0 <= 0
        or not np.isfinite(distance).all()
        or not np.isfinite(rss).all()
        or (distance < d0).any()
    ):
        raise ConfigError("Fit requires at least three finite RSS/range pairs with range >= d0 > 0")
    x = -10 * (np.log10(distance) - np.log10(d0))
    matrix = np.column_stack((np.ones(len(x)), x))
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, rss, rcond=None)
    if rank != 2:
        raise ConfigError("Log-distance fit is not estimable: insufficient range variation")
    residual = rss - matrix @ coefficients
    sigma = float(np.linalg.norm(residual) / np.sqrt(len(x) - 2))
    if not np.isfinite(coefficients).all() or not np.isfinite(sigma):
        raise ConfigError("Log-distance fit overflowed")
    return LogDistanceFit(float(coefficients[0]), float(coefficients[1]), sigma)


def write_recovery_qa(
    root: Path,
    world: World,
    project: RadioMapProject,
    tx: Transmitter,
    points: FloatArray,
    means: FloatArray,
) -> None:
    """Save an auditable iid control and descriptive baseline-world scatter.

    Six-standard-error tolerances were specified in ADR-033 before execution.
    This control does not test spatial/temporal correlations, ITU, multiwall or
    the full receiver pipeline. All control draws/arrays and assumptions persist.
    """
    config = PropagationConfig(**(project.propagation.model_dump() | {"model": "log_distance"}))
    control_tx = Transmitter(**(tx.model_dump() | {"antenna": "isotropic"}))
    d0, n, sigma = (
        config.reference_distance.value,
        config.exponent.value,
        project.rf_noise.indoor_sigma.value,
    )
    distance = d0 * np.geomspace(1.0, 100.0, 4096)
    rx = np.tile(np.asarray(tx.position_enu_m), (len(distance), 1))
    rx[:, 0] += distance
    control = NativePropagation(config).mean_rss_dbm(control_tx, rx, world, tx.band)
    streams = RandomStreams(project.survey_seed)
    observed = control + streams.generator("qa/parameter_recovery").normal(
        0.0, sigma, len(distance)
    )
    fitted = fit_log_distance(distance, observed, d0)
    x = -10 * (np.log10(distance) - np.log10(d0))
    sxx = float(np.sum((x - x.mean()) ** 2))
    errors = np.array(
        [
            sigma * np.sqrt(1 / len(x) + float(x.mean()) ** 2 / sxx),
            sigma / np.sqrt(sxx),
            sigma / np.sqrt(2 * (len(x) - 2)),
        ]
    )
    target = np.array([tx.reference_rss.value, n, sigma])
    recovered = np.array([fitted.intercept_dbm, fitted.exponent, fitted.sigma_db])
    tolerance = 6 * errors + 100 * np.finfo(float).eps * np.maximum(1, np.abs(target))
    passed = bool((np.abs(recovered - target) <= tolerance).all())
    root.mkdir(exist_ok=True)
    np.savez_compressed(
        root / "recovery.npz", distance_m=distance, mean_dbm=control, observed_dbm=observed
    )
    _json(
        root / "recovery.json",
        dict(
            evidence_label="E0",
            passed=passed,
            samples=len(distance),
            scope="Native isotropic log-distance iid Gaussian control; not survey calibration or validation of ITU/multiwall/stochastic link pipeline",
            assumption="Independent Gaussian dB residuals; no walls, receiver censoring, quantization, body loss or correlation",
            config=config.model_dump(mode="json"),
            transmitter=control_tx.model_dump(mode="json"),
            survey_seed=project.survey_seed,
            stream="qa/parameter_recovery",
            child_seed=streams.seed("qa/parameter_recovery"),
            parameter_order=["intercept_dbm", "exponent", "sigma_db"],
            target=target.tolist(),
            fit=asdict(fitted),
            tolerances=tolerance.tolist(),
            gate="Absolute error <= six theoretical standard errors plus floating-point floor; sigma SE is approximate",
        ),
    )
    fig = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(fig)
    control_ax, world_ax = fig.subplots(1, 2)
    control_ax.scatter(distance, observed, s=2, alpha=0.2, label="iid control")
    control_ax.plot(distance, control, color="black", label="configured native mean")
    control_ax.plot(
        distance,
        fitted.intercept_dbm + fitted.exponent * x,
        color="red",
        linestyle="--",
        label="OLS recovery",
    )
    control_ax.set(
        xscale="log",
        xlabel="Slant range (m)",
        ylabel="RSS (dBm)",
        title=f"Controlled recovery: {'PASS' if passed else 'FAIL'}",
    )
    control_ax.legend()
    ranges = np.linalg.norm(points - np.asarray(tx.position_enu_m), axis=1)
    world_ax.scatter(ranges, means, s=10)
    world_ax.set(
        xlabel="Slant range (m)",
        ylabel="Deterministic mean RSS (dBm)",
        title=f"Baseline world: {tx.id}\nDescriptive only; backend/geometry/antenna effects",
    )
    fig.suptitle("SYNTHETIC E0 engineering QA; no field calibration or scientific confirmation")
    fig.savefig(root / "rss_distance.png", dpi=130)
    fig.clear()
    if not passed:
        raise ConfigError("Controlled log-distance recovery failed; inspect incomplete bundle QA")
