from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class ConfigFinding:
    level: str
    field: str
    message: str
    suggestion: str


def load_deepmd_config(text: str) -> dict[str, Any]:
    """Load a DeepMD input.json file."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("DeepMD config must be a JSON object.")
    return data


def check_deepmd_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return heuristic risk checks for DeepMD-kit input.json."""
    findings: list[ConfigFinding] = []

    model = _as_dict(config.get("model"))
    descriptor = _as_dict(model.get("descriptor"))
    fitting_net = _as_dict(model.get("fitting_net"))
    learning_rate = _as_dict(config.get("learning_rate"))
    training = _as_dict(config.get("training"))
    loss = _as_dict(config.get("loss"))

    _check_required(findings, config, "model", "The model block is missing.")
    _check_required(findings, model, "descriptor", "The descriptor block is missing.")
    _check_required(findings, config, "learning_rate", "The learning_rate block is missing.")
    _check_required(findings, config, "training", "The training block is missing.")

    descriptor_type = descriptor.get("type")
    if descriptor_type and descriptor_type not in {"se_e2_a", "se_e2_r", "se_atten", "hybrid"}:
        findings.append(
            ConfigFinding(
                "warning",
                "model.descriptor.type",
                f"Descriptor type '{descriptor_type}' is not one of the common DeepMD descriptors.",
                "Confirm that this descriptor is supported by your installed DeepMD-kit version.",
            )
        )

    rcut = _to_float(descriptor.get("rcut"))
    if rcut is None:
        findings.append(
            ConfigFinding(
                "warning",
                "model.descriptor.rcut",
                "Descriptor cutoff rcut is missing.",
                "Set rcut based on the chemistry and neighbor range; check coordination statistics before training.",
            )
        )
    elif rcut < 4.0:
        findings.append(
            ConfigFinding(
                "warning",
                "model.descriptor.rcut",
                f"rcut={rcut:g} may be too small for many materials systems.",
                "For CdSe/CdS or ligand systems, inspect neighbor distributions and consider a larger cutoff.",
            )
        )
    elif rcut > 9.0:
        findings.append(
            ConfigFinding(
                "info",
                "model.descriptor.rcut",
                f"rcut={rcut:g} is large and may increase memory and training cost.",
                "Keep it only if neighbor statistics or chemistry justify long-range local environments.",
            )
        )

    neuron = descriptor.get("neuron")
    if isinstance(neuron, list) and len(neuron) < 3:
        findings.append(
            ConfigFinding(
                "info",
                "model.descriptor.neuron",
                "Descriptor network is shallow.",
                "If force error plateaus, compare against a wider or deeper descriptor network.",
            )
        )

    fitting_neuron = fitting_net.get("neuron")
    if isinstance(fitting_neuron, list) and max([0, *[_safe_int(x) for x in fitting_neuron]]) < 120:
        findings.append(
            ConfigFinding(
                "info",
                "model.fitting_net.neuron",
                "Fitting network width is modest.",
                "For heterogeneous core/shell/interface systems, test whether a wider fitting net reduces validation force RMSE.",
            )
        )

    start_lr = _to_float(learning_rate.get("start_lr"))
    stop_lr = _to_float(learning_rate.get("stop_lr"))
    decay_steps = _safe_int(learning_rate.get("decay_steps"))
    if start_lr is not None and start_lr > 0.005:
        findings.append(
            ConfigFinding(
                "warning",
                "learning_rate.start_lr",
                f"start_lr={start_lr:g} is high and may cause unstable loss.",
                "Try 1e-3 as a safer baseline, then tune using lcurve.out.",
            )
        )
    if stop_lr is not None and start_lr is not None and stop_lr >= start_lr:
        findings.append(
            ConfigFinding(
                "error",
                "learning_rate.stop_lr",
                "stop_lr should be lower than start_lr.",
                "Use an exponentially decayed learning rate such as start_lr=1e-3 and stop_lr=1e-6.",
            )
        )
    if decay_steps is not None and decay_steps < 1000:
        findings.append(
            ConfigFinding(
                "warning",
                "learning_rate.decay_steps",
                "decay_steps is very short, so the learning rate may decay before the model learns force patterns.",
                "Increase decay_steps or compare lcurve.out for early plateaus.",
            )
        )

    numb_steps = _safe_int(training.get("numb_steps"))
    if numb_steps is None:
        findings.append(
            ConfigFinding(
                "warning",
                "training.numb_steps",
                "Training steps are missing.",
                "Set numb_steps explicitly and judge convergence from lcurve.out rather than from step count alone.",
            )
        )
    elif numb_steps < 10000:
        findings.append(
            ConfigFinding(
                "warning",
                "training.numb_steps",
                f"numb_steps={numb_steps} may be too short for a production DeepMD model.",
                "Use this only for smoke tests; production runs usually need longer schedules and validation monitoring.",
            )
        )

    batch_size = training.get("batch_size")
    if batch_size in {None, "auto"}:
        findings.append(
            ConfigFinding(
                "info",
                "training.batch_size",
                "batch_size is auto or missing.",
                "This is acceptable, but record the effective batch size for reproducibility.",
            )
        )
    elif _safe_int(batch_size) == 1:
        findings.append(
            ConfigFinding(
                "info",
                "training.batch_size",
                "batch_size=1 may make training noisy.",
                "If GPU memory allows, compare against a larger batch or auto mode.",
            )
        )

    systems = _get_systems(training)
    if len(systems) <= 1:
        findings.append(
            ConfigFinding(
                "warning",
                "training.training_data.systems",
                "Only one training system was detected.",
                "For force-field transferability, include bulk, surface, interface, strained, high-temperature, and ligand/contact environments where relevant.",
            )
        )

    start_pref_f = _to_float(loss.get("start_pref_f"))
    limit_pref_f = _to_float(loss.get("limit_pref_f"))
    if start_pref_f is not None and limit_pref_f is not None and start_pref_f < limit_pref_f:
        findings.append(
            ConfigFinding(
                "warning",
                "loss.start_pref_f",
                "Force prefactor starts below the final prefactor.",
                "Check whether this schedule matches your intended energy/force weighting.",
            )
        )

    if not findings:
        findings.append(
            ConfigFinding(
                "info",
                "config",
                "No high-risk DeepMD config pattern was detected by the heuristic checker.",
                "Still validate with lcurve.out, independent test systems, and DP-GEN model deviation.",
            )
        )

    risk_score = _risk_score(findings)
    return {
        "risk_score": risk_score,
        "summary": _risk_summary(risk_score),
        "findings": [asdict(item) for item in findings],
        "detected": {
            "descriptor_type": descriptor_type,
            "rcut": rcut,
            "numb_steps": numb_steps,
            "batch_size": batch_size,
            "num_training_systems": len(systems),
        },
    }


def _check_required(findings: list[ConfigFinding], obj: dict[str, Any], field: str, message: str) -> None:
    if field not in obj:
        findings.append(
            ConfigFinding(
                "error",
                field,
                message,
                "Add this block before launching a production training run.",
            )
        )


def _get_systems(training: dict[str, Any]) -> list[Any]:
    for key in ("training_data", "validation_data"):
        block = training.get(key)
        if isinstance(block, dict) and isinstance(block.get("systems"), list):
            return block["systems"]
    if isinstance(training.get("systems"), list):
        return training["systems"]
    return []


def _risk_score(findings: list[ConfigFinding]) -> int:
    score = 0
    for item in findings:
        if item.level == "error":
            score += 35
        elif item.level == "warning":
            score += 15
        elif item.level == "info":
            score += 3
    return min(score, 100)


def _risk_summary(score: int) -> str:
    if score >= 70:
        return "high"
    if score >= 35:
        return "medium"
    return "low"


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None
