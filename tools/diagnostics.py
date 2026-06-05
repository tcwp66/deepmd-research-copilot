from __future__ import annotations

import pandas as pd

from tools.gaussian_parser import GaussianResult


def diagnose_gaussian(result: GaussianResult) -> list[str]:
    advice = []

    if result.scf_converged:
        advice.append("SCF has at least one converged cycle.")
    else:
        advice.append("No SCF Done record was found. Check SCF convergence settings.")

    if result.optimization_completed:
        advice.append("Geometry optimization completed successfully.")
    elif result.max_force is not None:
        advice.append("Optimization is not marked complete. Review the final force and displacement criteria.")
    else:
        advice.append("No geometry convergence table was found. This may be a single-point job or an interrupted run.")

    if not result.normal_termination:
        advice.append("Gaussian did not report Normal termination. Inspect the final error message before trusting the result.")

    if result.max_force is not None:
        if result.max_force < 4.5e-4:
            advice.append("Final maximum force is near the default Gaussian convergence target.")
        elif result.max_force > 1.0e-2:
            advice.append("Final maximum force is high. Consider restarting optimization from the last structure.")

    return advice


def diagnose_lcurve(df: pd.DataFrame) -> list[str]:
    advice = []
    if df.empty:
        return ["No lcurve rows were parsed."]

    force_column = _first_existing(df, ["rmse_f_val", "rmse_f_trn", "rmse_f"])
    energy_column = _first_existing(df, ["rmse_e_val", "rmse_e_trn", "rmse_e"])
    train_force = _first_existing(df, ["rmse_f_trn", "rmse_f"])
    val_force = _first_existing(df, ["rmse_f_val"])

    if force_column:
        final_force = float(df[force_column].iloc[-1])
        if final_force < 0.10:
            advice.append("Final force RMSE is below 0.10 eV/A, which is a strong DeepMD training signal.")
        elif final_force <= 0.30:
            advice.append("Final force RMSE is acceptable, but more data or longer training may still help.")
        else:
            advice.append("Final force RMSE is high. Check data quality, learning rate decay, and training-set coverage.")

        if len(df) >= 10:
            early = float(df[force_column].iloc[max(0, len(df) // 10)])
            late = final_force
            if late > early * 0.9:
                advice.append("The force loss barely decreased in the later curve. Consider more training steps or revisiting hyperparameters.")

    if energy_column:
        final_energy = float(df[energy_column].iloc[-1])
        if final_energy < 0.01:
            advice.append("Final energy RMSE is below 0.01 eV, which is usually a good sign.")

    if train_force and val_force and float(df[train_force].iloc[-1]) > 0:
        gap = float(df[val_force].iloc[-1]) / float(df[train_force].iloc[-1])
        if gap > 2.0:
            advice.append("Validation force RMSE is more than twice training RMSE, suggesting overfitting or a train/validation distribution gap.")

    return advice or ["Parsed successfully. No obvious warning pattern was detected."]


def diagnose_deviation(
    df: pd.DataFrame,
    summary: dict[str, int],
    f_trust_lo: float,
    f_trust_hi: float,
) -> list[str]:
    total = max(len(df), 1)
    candidate = summary.get("candidate", 0)
    failed = summary.get("failed", 0)
    accurate = summary.get("accurate", 0)
    failed_ratio = failed / total

    advice = [
        f"Using f_trust_lo={f_trust_lo:g} and f_trust_hi={f_trust_hi:g}, {candidate} frames are candidates for FP labeling."
    ]

    if candidate == 0 and failed_ratio > 0.8:
        advice.append("Most frames are failed. The exploration region may be too far from the training set, or f_trust_hi may be too strict.")
    elif candidate == 0 and accurate > 0:
        advice.append("No candidate frames were selected because most frames are already accurate. Consider broader exploration if active learning has stalled.")
    elif candidate > 0:
        advice.append("Candidate frames exist and can be sent to first-principles labeling in the DP-GEN workflow.")

    if failed_ratio > 0.95:
        advice.append("Failed ratio exceeds 95%. Consider increasing model_devi_skip, softening the initial structure, or raising f_trust_hi after checking units.")

    if "step" in df.columns and len(df) >= 5:
        first = float(df["max_devi_f"].iloc[0])
        later = float(df["max_devi_f"].iloc[min(len(df) - 1, 4)])
        if first > f_trust_hi and later < first * 0.5:
            advice.append("Deviation drops quickly after the first few frames. Adding model_devi_skip may avoid selecting non-equilibrated structures.")

    return advice


def diagnose_dpgen_run_log(events: pd.DataFrame, issue_counts: dict[str, int]) -> list[str]:
    advice = []

    if not events.empty and "metric" in events.columns:
        candidate_events = events[events["metric"] == "candidate"]
        failed_events = events[events["metric"].isin(["failed", "failed_tasks"])]

        if not candidate_events.empty:
            max_candidate = candidate_events["percent"].dropna().max()
            if pd.notna(max_candidate):
                advice.append(f"最高 candidate 比例约为 {max_candidate:.2f}%。这说明探索阶段确实找到了一些模型不确定构型。")
            else:
                advice.append("日志里出现 candidate 记录，但没有解析到百分比；建议结合对应 iter 的 model_devi.out 看分布。")

        if not failed_events.empty:
            max_failed = failed_events["percent"].dropna().max()
            if pd.notna(max_failed) and max_failed > 50:
                advice.append("failed 或 failed tasks 比例偏高，常见原因是探索构型太激进、初始结构坏接触、或 Gaussian FP 阶段失败率高。")

    if issue_counts.get("skip_without_normal_termination", 0) > 0:
        advice.append("日志中出现 Gaussian output without normal termination，优先检查 SCF 不收敛、墙时间超时和异常结构。")

    if issue_counts.get("no_valid_gaussian_data", 0) > 0:
        advice.append("日志中出现 no valid gaussian data，说明 FP 输出没有被后处理接受；这通常是 Gaussian 失败或 dpdata 解析失败，不是 RAG/上传解析问题。")

    if issue_counts.get("too_many_unsuccessful_jobs", 0) > 0:
        advice.append("出现 too many unsuccessfully terminated jobs，建议降低 fp_task_max、检查 g16_wrap.sh 门控，并优先处理失败 Gaussian log。")

    if issue_counts.get("aborted_by_walltime", 0) > 0:
        advice.append("存在 walltime 截断，建议延长 Gaussian 墙时间或降低单批 FP 任务复杂度。")

    if issue_counts.get("aborted_by_fmax_gate", 0) > 0:
        advice.append("存在 fmax gate 截断，说明部分结构力过高；应回头清洗坏接触或降低探索强度。")

    return advice or ["已解析 DP-GEN run log，但没有发现明显异常信号。建议继续结合 model_devi.out 和 lcurve.out 判断本轮质量。"]


def _first_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None
