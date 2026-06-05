from __future__ import annotations

import json

import httpx
import pandas as pd
import streamlit as st


API_BASE = "http://localhost:8000"


st.set_page_config(page_title="DeepMD Research Copilot", layout="wide")
st.title("DeepMD Research Copilot")
st.caption("RAG + Agent assistant for DeepMD, DP-GEN, and Gaussian force-field workflows.")

with st.sidebar:
    api_base = st.text_input("FastAPI endpoint", API_BASE)
    st.info("Start backend with: uvicorn backend.api:app --port 8000")


def post_json(path: str, payload: dict):
    with httpx.Client(timeout=120, trust_env=False) as client:
        response = client.post(f"{api_base}{path}", json=payload)
        response.raise_for_status()
        return response.json()


def post_file(path: str, file, params: dict | None = None):
    content = file.getvalue()
    files = {"file": (file.name, content, "application/octet-stream")}
    with httpx.Client(timeout=120, trust_env=False) as client:
        response = client.post(f"{api_base}{path}", files=files, params=params or {})
        response.raise_for_status()
        return response.json()


rag_tab, log_tab, config_tab, eval_tab = st.tabs(
    ["RAG", "Log Tools", "Config Agent", "Evaluation"]
)

with rag_tab:
    st.subheader("Source-grounded RAG")
    question = st.text_area(
        "Question",
        value="DeepMD force loss does not decrease. What should I check?",
        height=100,
    )
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        top_k = st.slider("top_k", 1, 10, 5)
    with col2:
        mode = st.selectbox("retrieval mode", ["naive", "category"])
    with col3:
        category = st.selectbox(
            "category",
            ["", "DeepMD", "DP-GEN", "Gaussian", "DataGeneration", "Strain", "RAG"],
        )

    if st.button("Retrieve", type="primary"):
        try:
            data = post_json(
                "/rag/query",
                {
                    "question": question,
                    "top_k": top_k,
                    "mode": mode,
                    "category": category or None,
                },
            )
            sources = data["sources"]
            st.success(f"Retrieved {len(sources)} sources.")
            for source in sources:
                with st.expander(
                    f"[{source['rank']}] {source['category']} | {source['topic']} | distance={source['distance']}"
                ):
                    st.code(source["source_path"])
                    st.write(source["text"])
        except Exception as exc:
            st.error(f"RAG request failed: {exc}")

with log_tab:
    st.subheader("Training and workflow log analysis")
    uploaded = st.file_uploader(
        "Upload lcurve.out, model_devi.out, dpgen_run.log, or Gaussian log",
        type=["out", "log", "txt"],
    )
    col1, col2 = st.columns(2)
    with col1:
        f_trust_lo = st.number_input("f_trust_lo", value=0.12, step=0.01)
    with col2:
        f_trust_hi = st.number_input("f_trust_hi", value=0.45, step=0.01)

    if uploaded and st.button("Analyze log", type="primary"):
        try:
            data = post_file(
                "/tools/analyze-log",
                uploaded,
                params={"f_trust_lo": f_trust_lo, "f_trust_hi": f_trust_hi},
            )
            st.write("Tool:", data.get("tool"))
            st.json(data.get("detected", {}))
            if "metrics" in data:
                st.dataframe(pd.DataFrame([data["metrics"]]), use_container_width=True)
            if "summary" in data:
                st.dataframe(pd.DataFrame([data["summary"]]), use_container_width=True)
            if "final_row" in data:
                st.dataframe(pd.DataFrame([data["final_row"]]), use_container_width=True)
            if "issue_counts" in data:
                st.json(data["issue_counts"])
            st.subheader("Advice")
            for item in data.get("advice", []):
                st.info(item)
        except Exception as exc:
            st.error(f"Log analysis failed: {exc}")

with config_tab:
    st.subheader("DeepMD input.json checker")
    config_file = st.file_uploader("Upload DeepMD input.json", type=["json"])
    if config_file and st.button("Check config", type="primary"):
        try:
            data = post_file("/agent/check-config-file", config_file)
            st.metric("Risk", data["summary"], data["risk_score"])
            st.json(data["detected"])
            st.dataframe(pd.DataFrame(data["findings"]), use_container_width=True)
        except Exception as exc:
            st.error(f"Config check failed: {exc}")

with eval_tab:
    st.subheader("RAG evaluation snapshot")
    st.write(
        "Run `python eval\\rag_eval.py --mode naive|category|rerank` to regenerate these metrics."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {"mode": "naive", "hit@1": 0.700, "hit@3": 0.800, "hit@5": 0.850},
                {"mode": "category", "hit@1": 0.750, "hit@3": 0.825, "hit@5": 0.825},
                {"mode": "rerank", "hit@1": 0.625, "hit@3": 0.775, "hit@5": 0.850},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Example bad-case policy"):
        st.write(
            "If a query is ambiguous, ask for the workflow category or use the uploaded file type to constrain retrieval."
        )
