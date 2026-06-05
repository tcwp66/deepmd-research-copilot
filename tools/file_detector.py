from __future__ import annotations

import re
from dataclasses import dataclass


GAUSSIAN_TOOL = "Gaussian log parser"
DEEPMD_TOOL = "DeepMD loss parser"
DPGEN_DEVIATION_TOOL = "DP-GEN deviation parser"
DPGEN_RUN_LOG_TOOL = "DP-GEN run log parser"
UNKNOWN_TOOL = "Unknown"

SUPPORTED_TOOLS = [
    GAUSSIAN_TOOL,
    DEEPMD_TOOL,
    DPGEN_DEVIATION_TOOL,
    DPGEN_RUN_LOG_TOOL,
]


@dataclass
class DetectionResult:
    tool_type: str
    family: str
    subtype: str
    confidence: float
    reasons: list[str]
    scores: dict[str, int]


def detect_file_type(file_name: str, text: str) -> DetectionResult:
    """Detect the best parser for a Gaussian, DeepMD, or DP-GEN text file."""
    lower_name = file_name.lower()
    sample = text[:200_000]
    lower = sample.lower()
    scores = {tool: 0 for tool in SUPPORTED_TOOLS}
    reasons: dict[str, list[str]] = {tool: [] for tool in SUPPORTED_TOOLS}

    def add(tool: str, points: int, reason: str) -> None:
        scores[tool] += points
        reasons[tool].append(reason)

    _score_filename(lower_name, add)
    _score_content(sample, lower, add)

    best_tool = max(scores, key=scores.get)
    best_score = scores[best_tool]
    if best_score < 25:
        return DetectionResult(
            tool_type=UNKNOWN_TOOL,
            family="Unknown",
            subtype="需要手动选择",
            confidence=0.0,
            reasons=["没有找到足够明确的 Gaussian / DeepMD / DP-GEN 特征。"],
            scores=scores,
        )

    return DetectionResult(
        tool_type=best_tool,
        family=_tool_family(best_tool),
        subtype=_tool_subtype(best_tool),
        confidence=min(best_score / 100, 1.0),
        reasons=reasons[best_tool][:5],
        scores=scores,
    )


def _score_filename(lower_name: str, add) -> None:
    if "dpgen_run" in lower_name or "dpgen.log" in lower_name:
        add(DPGEN_RUN_LOG_TOOL, 85, "文件名包含 dpgen_run/dpgen.log。")
    if "model_devi" in lower_name:
        add(DPGEN_DEVIATION_TOOL, 85, "文件名包含 model_devi。")
    if "lcurve" in lower_name:
        add(DEEPMD_TOOL, 85, "文件名包含 lcurve。")
    if lower_name.endswith((".gjf", ".com")):
        add(GAUSSIAN_TOOL, 35, "文件扩展名像 Gaussian 输入文件。")


def _score_content(sample: str, lower: str, add) -> None:
    if re.search(r"scf\s+done:\s+e\([^)]+\)\s*=", sample, re.IGNORECASE):
        add(GAUSSIAN_TOOL, 85, "内容包含 Gaussian 的 SCF Done 能量行。")
    if "normal termination of gaussian" in lower:
        add(GAUSSIAN_TOOL, 55, "内容包含 Normal termination of Gaussian。")
    if "entering gaussian system" in lower:
        add(GAUSSIAN_TOOL, 45, "内容包含 Entering Gaussian System。")
    if "optimization completed" in lower and "maximum force" in lower:
        add(GAUSSIAN_TOOL, 35, "内容包含优化完成和力收敛指标。")
    if "standard orientation" in lower or "input orientation" in lower:
        add(GAUSSIAN_TOOL, 20, "内容包含 Gaussian orientation 表。")

    if "rmse_f_trn" in lower or "rmse_f_val" in lower:
        add(DEEPMD_TOOL, 75, "内容包含 DeepMD 力误差列 rmse_f_trn/rmse_f_val。")
    if "rmse_e_trn" in lower or "rmse_e_val" in lower:
        add(DEEPMD_TOOL, 45, "内容包含 DeepMD 能量误差列 rmse_e_trn/rmse_e_val。")
    if re.search(r"(^|\n)\s*#?\s*step\s+.*\blr\b", sample, re.IGNORECASE):
        add(DEEPMD_TOOL, 35, "表头包含 step 和学习率 lr。")

    if "max_devi_f" in lower:
        add(DPGEN_DEVIATION_TOOL, 90, "内容包含 DP-GEN model_devi 的 max_devi_f 列。")
    if all(token in lower for token in ["max_devi_v", "min_devi_v", "avg_devi_v"]):
        add(DPGEN_DEVIATION_TOOL, 45, "内容包含 model_devi 的 virial deviation 列。")
    if re.search(r"(^|\n)\s*#?\s*step\s+max_devi", sample, re.IGNORECASE):
        add(DPGEN_DEVIATION_TOOL, 45, "表头以 step max_devi 开头。")

    if "no valid gaussian data" in lower:
        add(DPGEN_RUN_LOG_TOOL, 90, "日志包含 no valid gaussian data。")
    if "skip gaussian output without normal termination" in lower:
        add(DPGEN_RUN_LOG_TOOL, 85, "日志包含 Gaussian normal termination 跳过信息。")
    if "failed tasks" in lower:
        add(DPGEN_RUN_LOG_TOOL, 70, "日志包含 failed tasks。")
    if "too many unsuccessfully terminated jobs" in lower:
        add(DPGEN_RUN_LOG_TOOL, 70, "日志包含 DP-GEN/Dispatcher 任务失败信号。")
    if re.search(r"\biter\.\d{6}\b", lower):
        add(DPGEN_RUN_LOG_TOOL, 35, "日志包含 DP-GEN 迭代号 iter.000xxx。")
    if "candidate" in lower and any(token in lower for token in ["accurate", "failed", "model_devi"]):
        add(DPGEN_RUN_LOG_TOOL, 35, "日志包含 candidate/accurate/failed 或 model_devi 信号。")


def _tool_family(tool: str) -> str:
    if tool == GAUSSIAN_TOOL:
        return "Gaussian"
    if tool == DEEPMD_TOOL:
        return "DeepMD"
    if tool in {DPGEN_DEVIATION_TOOL, DPGEN_RUN_LOG_TOOL}:
        return "DP-GEN"
    return "Unknown"


def _tool_subtype(tool: str) -> str:
    return {
        GAUSSIAN_TOOL: "Gaussian output log",
        DEEPMD_TOOL: "DeepMD lcurve.out",
        DPGEN_DEVIATION_TOOL: "DP-GEN model_devi.out",
        DPGEN_RUN_LOG_TOOL: "DP-GEN run log",
    }.get(tool, "需要手动选择")
