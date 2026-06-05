import sys
from dataclasses import asdict
from pathlib import Path

import chromadb
import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from openai import OpenAI
from streamlit.runtime import exists as streamlit_runtime_exists

from tools.deepmd_lcurve_parser import parse_lcurve
from tools.diagnostics import (
    diagnose_dpgen_run_log,
    diagnose_deviation,
    diagnose_gaussian,
    diagnose_lcurve,
)
from tools.dpgen_deviation_parser import classify_deviation, parse_model_deviation
from tools.dpgen_run_log_parser import parse_dpgen_run_log, summarize_run_log_events
from tools.file_detector import SUPPORTED_TOOLS, UNKNOWN_TOOL, detect_file_type
from tools.gaussian_parser import parse_gaussian_log


if __name__ == "__main__" and not streamlit_runtime_exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__] + sys.argv[1:]
    sys.exit(stcli.main())


DB_DIR = "vector_db/chroma"
DB_SQLITE = Path(DB_DIR) / "chroma.sqlite3"
COLLECTION_NAME = "atomsim_knowledge"
EMBEDDING_MODEL = "BAAI/bge-m3"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"
CATEGORY_OPTIONS = [
    "All",
    "Gaussian",
    "DeepMD",
    "DP-GEN",
    "Strain",
    "DataGeneration",
    "Optimization",
    "Thesis",
    "Code Comments",
    "RAG",
]


@st.cache_resource
def load_collection(db_signature: str):
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        local_files_only=True,
    )
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )


def get_db_signature() -> str:
    if not DB_SQLITE.exists():
        return "missing"
    stat = DB_SQLITE.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def retrieve(query: str, category: str | None = None, n_results: int = 5):
    collection = load_collection(get_db_signature())

    where = None
    if category and category != "All":
        where = {"category": category}

    return collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where,
    )


def build_context(results) -> tuple[str, list[dict]]:
    context_blocks = []
    sources = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results.get("distances", [[]])[0]

    for idx, doc in enumerate(documents, start=1):
        meta = metadatas[idx - 1]
        distance = distances[idx - 1] if idx - 1 < len(distances) else None
        source = {
            "index": idx,
            "category": meta.get("category", ""),
            "topic": meta.get("topic", ""),
            "source_path": meta.get("source_path", ""),
            "distance": distance,
        }
        sources.append(source)
        context_blocks.append(
            "\n".join(
                [
                    f"[参考资料 {idx}]",
                    f"category: {source['category']}",
                    f"topic: {source['topic']}",
                    f"source_path: {source['source_path']}",
                    "content:",
                    doc,
                ]
            )
        )

    return "\n\n".join(context_blocks), sources


def generate_answer(question: str, context: str, model: str) -> str:
    client = OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key="ollama",
        http_client=httpx.Client(trust_env=False, timeout=120),
    )

    prompt = f"""
你是一个熟悉 Gaussian、DeepMD、DP-GEN 和机器学习力场的科研 RAG 助手。
请只根据下面的参考资料回答问题。如果参考资料不足，请明确说“不确定”，不要编造。
回答中需要引用参考资料编号，例如：[参考资料 1]。

用户问题：
{question}

参考资料：
{context}

请按下面结构回答：
1. 结论
2. 可能原因
3. 排查步骤
4. 建议修改
5. 参考来源
""".strip()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "你是严谨的科研 RAG 问答助手，回答必须基于给定资料。",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


def decode_uploaded_file(uploaded_file) -> str:
    raw = uploaded_file.read()
    for encoding in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def metric_dataframe(items: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [{"metric": key, "value": value} for key, value in items.items()]
    )


def render_advice(advice: list[str]) -> None:
    st.subheader("诊断建议")
    for item in advice:
        st.info(item)


def render_rag_page() -> None:
    st.header("知识库问答")
    st.caption("基于本地 Gaussian / DeepMD / DP-GEN 知识库检索，再调用 Ollama 生成回答。")

    with st.sidebar:
        st.subheader("RAG 设置")
        category = st.selectbox("知识类别", CATEGORY_OPTIONS)
        top_k = st.slider("检索数量", 1, 10, 5)
        model = st.text_input("Ollama 模型", value=DEFAULT_OLLAMA_MODEL)
        generate_enabled = st.toggle("生成回答", value=True)

    question = st.text_area(
        "请输入问题",
        value="DeepMD force loss 不下降可能是什么原因？",
        height=120,
    )

    if not st.button("提交", type="primary"):
        return

    if not question.strip():
        st.warning("请先输入问题。")
        st.stop()

    try:
        with st.spinner("正在检索知识库..."):
            results = retrieve(question, category=category, n_results=top_k)
            context, _sources = build_context(results)
    except Exception as exc:
        st.error("知识库加载或检索失败，请确认 Chroma 数据库和本地 embedding 模型可用。")
        st.exception(exc)
        return

    if generate_enabled:
        st.subheader("AI 回答")
        try:
            with st.spinner(f"正在调用 Ollama 模型 {model}..."):
                answer = generate_answer(question, context, model=model)
            st.markdown(answer)
        except Exception as exc:
            st.error(
                "大模型生成失败。请确认 Ollama 已启动，并且模型名称可用。"
                f"例如运行：ollama pull {model}"
            )
            st.exception(exc)

    st.subheader("检索来源")
    for idx, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][idx]
        distance = results["distances"][0][idx]
        title = (
            f"{idx + 1}. {meta.get('category')} | "
            f"{meta.get('topic')} | distance={distance:.4f}"
        )
        with st.expander(title):
            st.write(doc)
            st.markdown("**Source path:**")
            st.code(meta.get("source_path", ""))


def render_gaussian_tool(text: str) -> None:
    result = parse_gaussian_log(text)
    values = asdict(result).copy()
    energy_history = values.pop("energy_history_hartree")

    st.subheader("关键指标")
    st.dataframe(metric_dataframe(values), use_container_width=True, hide_index=True)

    if energy_history:
        energy_df = pd.DataFrame(
            {
                "scf_cycle": range(1, len(energy_history) + 1),
                "energy_hartree": energy_history,
            }
        )
        st.plotly_chart(
            px.line(
                energy_df,
                x="scf_cycle",
                y="energy_hartree",
                markers=True,
                title="SCF Energy History",
            ),
            use_container_width=True,
        )

    render_advice(diagnose_gaussian(result))


def render_lcurve_tool(text: str) -> None:
    df = parse_lcurve(text)
    st.subheader("训练曲线数据")
    st.dataframe(df.tail(20), use_container_width=True)

    y_columns = [
        column
        for column in ["rmse_f_trn", "rmse_f_val", "rmse_e_trn", "rmse_e_val", "lr"]
        if column in df.columns
    ]
    if y_columns and "step" in df.columns:
        st.plotly_chart(
            px.line(
                df,
                x="step",
                y=y_columns,
                log_y=True,
                title="DeepMD Training Curve",
            ),
            use_container_width=True,
        )

    summary_items = {}
    for column in y_columns:
        summary_items[f"final_{column}"] = float(df[column].iloc[-1])
    if summary_items:
        st.subheader("最终误差")
        st.dataframe(
            metric_dataframe(summary_items),
            use_container_width=True,
            hide_index=True,
        )

    render_advice(diagnose_lcurve(df))


def render_deviation_tool(text: str) -> None:
    st.subheader("DP-GEN 阈值")
    left, right = st.columns(2)
    with left:
        f_trust_lo = st.number_input(
            "f_trust_lo",
            min_value=0.0,
            value=0.12,
            step=0.01,
            format="%.4f",
        )
    with right:
        f_trust_hi = st.number_input(
            "f_trust_hi",
            min_value=0.0001,
            value=0.45,
            step=0.01,
            format="%.4f",
        )

    df = parse_model_deviation(text)
    classified, summary = classify_deviation(df, f_trust_lo, f_trust_hi)

    st.subheader("分类统计")
    st.dataframe(metric_dataframe(summary), use_container_width=True, hide_index=True)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(
            px.histogram(
                classified,
                x="max_devi_f",
                color="category",
                nbins=60,
                title="Model Deviation Distribution",
            ),
            use_container_width=True,
        )
    with chart_right:
        if "step" in classified.columns:
            st.plotly_chart(
                px.line(
                    classified,
                    x="step",
                    y="max_devi_f",
                    color="category",
                    title="max_devi_f by Step",
                ),
                use_container_width=True,
            )

    st.subheader("解析数据预览")
    st.dataframe(classified.head(50), use_container_width=True)
    render_advice(diagnose_deviation(classified, summary, f_trust_lo, f_trust_hi))


def render_dpgen_run_log_tool(text: str) -> None:
    events, issue_counts = parse_dpgen_run_log(text)

    st.subheader("异常信号统计")
    st.dataframe(metric_dataframe(issue_counts), use_container_width=True, hide_index=True)

    if not events.empty:
        summary = summarize_run_log_events(events)
        st.subheader("按迭代汇总")
        st.dataframe(summary, use_container_width=True)

        percent_events = events.dropna(subset=["percent"])
        if not percent_events.empty:
            st.plotly_chart(
                px.scatter(
                    percent_events,
                    x="iteration",
                    y="percent",
                    color="metric",
                    hover_data=["system", "line"],
                    title="DP-GEN Run Log Percent Signals",
                ),
                use_container_width=True,
            )

        st.subheader("解析到的日志事件")
        st.dataframe(events.tail(100), use_container_width=True)

    render_advice(diagnose_dpgen_run_log(events, issue_counts))


def render_detection_result(detection) -> None:
    st.subheader("自动识别结果")
    columns = st.columns(3)
    columns[0].metric("类型", detection.family)
    columns[1].metric("子类型", detection.subtype)
    columns[2].metric("置信度", f"{detection.confidence:.0%}")

    if detection.tool_type == UNKNOWN_TOOL:
        st.warning("没有识别出明确类型，请在下面手动选择解析器。")
    elif detection.confidence >= 0.75:
        st.success(f"已自动选择：{detection.tool_type}")
    else:
        st.warning(f"识别结果不够强，当前暂选：{detection.tool_type}")

    with st.expander("查看判断依据"):
        for reason in detection.reasons:
            st.write(f"- {reason}")
        st.dataframe(
            pd.DataFrame(
                [
                    {"parser": parser, "score": score}
                    for parser, score in detection.scores.items()
                ]
            ).sort_values("score", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


def render_tools_page() -> None:
    st.header("科研工具助手")
    st.caption("上传 Gaussian log、DeepMD lcurve.out、DP-GEN model_devi.out 或 dpgen_run.log，自动解析、画图并给出诊断建议。")

    uploaded_file = st.file_uploader(
        "上传文件",
        type=["log", "out", "txt", "dat"],
    )

    if uploaded_file is None:
        st.info("请选择一个文件开始分析。")
        return

    text = decode_uploaded_file(uploaded_file)
    detection = detect_file_type(uploaded_file.name, text)
    render_detection_result(detection)

    selected_tool = detection.tool_type
    manual_default = detection.tool_type == UNKNOWN_TOOL
    with st.expander("手动覆盖解析器", expanded=manual_default):
        manual_override = st.toggle("手动选择文件类型", value=manual_default)
        if manual_override:
            selected_tool = st.selectbox("解析器", SUPPORTED_TOOLS)

    with st.expander("原始文件预览"):
        st.text(text[:5000])

    if selected_tool == UNKNOWN_TOOL:
        st.stop()

    try:
        if selected_tool == "Gaussian log parser":
            render_gaussian_tool(text)
        elif selected_tool == "DeepMD loss parser":
            render_lcurve_tool(text)
        elif selected_tool == "DP-GEN deviation parser":
            render_deviation_tool(text)
        else:
            render_dpgen_run_log_tool(text)
    except Exception as exc:
        st.error("解析失败。请确认文件类型选择正确，或检查文件格式是否完整。")
        st.exception(exc)


def main() -> None:
    st.set_page_config(page_title="AtomSim-RAG", page_icon=":mag:", layout="wide")
    st.title("AtomSim-RAG")
    st.caption("LLM + 专用解析工具 + 科研工作流")

    with st.sidebar:
        page = st.radio("页面", ["科研工具助手", "知识库问答"])

    if page == "科研工具助手":
        render_tools_page()
    else:
        render_rag_page()


if __name__ == "__main__" or streamlit_runtime_exists():
    main()
