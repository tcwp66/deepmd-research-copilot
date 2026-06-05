from __future__ import annotations

from dataclasses import asdict
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.rag_service import DB_SQLITE, flatten_sources, retrieve
from tools.deepmd_config_checker import check_deepmd_config, load_deepmd_config
from tools.deepmd_lcurve_parser import parse_lcurve
from tools.diagnostics import (
    diagnose_deviation,
    diagnose_dpgen_run_log,
    diagnose_gaussian,
    diagnose_lcurve,
)
from tools.dpgen_deviation_parser import classify_deviation, parse_model_deviation
from tools.dpgen_run_log_parser import parse_dpgen_run_log, summarize_run_log_events
from tools.file_detector import (
    DEEPMD_TOOL,
    DPGEN_DEVIATION_TOOL,
    DPGEN_RUN_LOG_TOOL,
    GAUSSIAN_TOOL,
    UNKNOWN_TOOL,
    detect_file_type,
)
from tools.gaussian_parser import parse_gaussian_log


app = FastAPI(
    title="DeepMD Research Copilot API",
    version="0.1.0",
    description="RAG + Agent backend for DeepMD, DP-GEN, and Gaussian workflow diagnostics.",
)


class RAGQuery(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    category: str | None = None
    mode: Literal["naive", "category"] = "naive"


class ConfigCheckRequest(BaseModel):
    config: dict[str, Any]


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "vector_db_exists": DB_SQLITE.exists(),
        "vector_db_path": str(DB_SQLITE),
    }


@app.post("/rag/query")
def rag_query(payload: RAGQuery) -> dict[str, Any]:
    try:
        category = payload.category if payload.mode == "category" else None
        results = retrieve(payload.question, top_k=payload.top_k, category=category)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG retrieval failed: {exc}") from exc

    sources = flatten_sources(results)
    return {
        "question": payload.question,
        "answer_policy": "The frontend or LLM layer must cite source rank IDs returned here.",
        "sources": sources,
    }


@app.post("/tools/analyze-log")
async def analyze_log(
    file: UploadFile = File(...),
    f_trust_lo: float = 0.12,
    f_trust_hi: float = 0.45,
    override_tool: str | None = None,
) -> dict[str, Any]:
    text = await _read_text(file)
    detection = detect_file_type(file.filename or "", text)
    tool = override_tool or detection.tool_type

    try:
        if tool == GAUSSIAN_TOOL:
            result = parse_gaussian_log(text)
            return {
                "detected": asdict(detection),
                "tool": tool,
                "metrics": asdict(result),
                "advice": diagnose_gaussian(result),
            }

        if tool == DEEPMD_TOOL:
            df = parse_lcurve(text)
            return {
                "detected": asdict(detection),
                "tool": tool,
                "columns": list(df.columns),
                "num_rows": int(len(df)),
                "final_row": _json_row(df.tail(1).to_dict(orient="records")),
                "advice": diagnose_lcurve(df),
            }

        if tool == DPGEN_DEVIATION_TOOL:
            df = parse_model_deviation(text)
            classified, summary = classify_deviation(df, f_trust_lo=f_trust_lo, f_trust_hi=f_trust_hi)
            return {
                "detected": asdict(detection),
                "tool": tool,
                "num_rows": int(len(classified)),
                "summary": summary,
                "max_devi_f": float(classified["max_devi_f"].max()),
                "advice": diagnose_deviation(classified, summary, f_trust_lo, f_trust_hi),
            }

        if tool == DPGEN_RUN_LOG_TOOL:
            events, issue_counts = parse_dpgen_run_log(text)
            return {
                "detected": asdict(detection),
                "tool": tool,
                "num_events": int(len(events)),
                "issue_counts": issue_counts,
                "event_summary": summarize_run_log_events(events),
                "advice": diagnose_dpgen_run_log(events, issue_counts),
            }

        if tool == UNKNOWN_TOOL:
            raise HTTPException(status_code=400, detail="Could not detect a supported file type.")

        raise HTTPException(status_code=400, detail=f"Unsupported tool: {tool}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Parser failed: {exc}") from exc


@app.post("/agent/check-config")
def check_config(payload: ConfigCheckRequest) -> dict[str, Any]:
    return check_deepmd_config(payload.config)


@app.post("/agent/check-config-file")
async def check_config_file(file: UploadFile = File(...)) -> dict[str, Any]:
    text = await _read_text(file)
    try:
        config = load_deepmd_config(text)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON config: {exc}") from exc
    return check_deepmd_config(config)


async def _read_text(file: UploadFile) -> str:
    raw = await file.read()
    for encoding in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _json_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    row = rows[0]
    return {key: _json_value(value) for key, value in row.items()}


def _json_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value
