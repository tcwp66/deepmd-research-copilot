import re
from dataclasses import dataclass


@dataclass
class GaussianResult:
    scf_converged: bool
    optimization_completed: bool
    normal_termination: bool
    final_energy_hartree: float | None
    energy_history_hartree: list[float]
    max_force: float | None
    rms_force: float | None
    max_displacement: float | None
    rms_displacement: float | None
    scf_cycles: int


SCF_DONE_RE = re.compile(
    r"SCF Done:\s+E\([^)]+\)\s+=\s+([-+]?\d+(?:\.\d+)?(?:[DEde][-+]?\d+)?)"
)
OPT_METRIC_RE = re.compile(
    r"^\s*(Maximum Force|RMS\s+Force|Maximum Displacement|RMS\s+Displacement)"
    r"\s+([-+]?\d+(?:\.\d+)?(?:[DEde][-+]?\d+)?)",
    re.MULTILINE,
)


def _to_float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def parse_gaussian_log(text: str) -> GaussianResult:
    """Extract common convergence and optimization metrics from Gaussian output."""
    energy_history = [_to_float(item) for item in SCF_DONE_RE.findall(text)]

    metrics: dict[str, list[float]] = {
        "Maximum Force": [],
        "RMS Force": [],
        "Maximum Displacement": [],
        "RMS Displacement": [],
    }
    for name, value in OPT_METRIC_RE.findall(text):
        normalized = " ".join(name.split())
        metrics[normalized].append(_to_float(value))

    return GaussianResult(
        scf_converged=bool(energy_history),
        optimization_completed="Optimization completed" in text,
        normal_termination="Normal termination" in text,
        final_energy_hartree=energy_history[-1] if energy_history else None,
        energy_history_hartree=energy_history,
        max_force=metrics["Maximum Force"][-1] if metrics["Maximum Force"] else None,
        rms_force=metrics["RMS Force"][-1] if metrics["RMS Force"] else None,
        max_displacement=(
            metrics["Maximum Displacement"][-1]
            if metrics["Maximum Displacement"]
            else None
        ),
        rms_displacement=(
            metrics["RMS Displacement"][-1] if metrics["RMS Displacement"] else None
        ),
        scf_cycles=len(energy_history),
    )
