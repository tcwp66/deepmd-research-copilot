from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨的原子模拟科研助手，熟悉 Gaussian、DeepMD、DP-GEN、"
    "机器学习力场、RAG 和科研工作流。回答时先判断现象含义，再给出排查步骤和可执行建议；"
    "如果证据不足，要明确说明不确定，不能编造日志结果。"
)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("instruction", "input", "output"):
                if key not in row:
                    raise ValueError(f"{path}:{line_no} missing required key: {key}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_user_content(row: dict) -> str:
    instruction = row["instruction"].strip()
    input_text = row.get("input", "").strip()
    if not input_text:
        return instruction
    return f"{instruction}\n\n输入片段：\n{input_text}"


def to_messages(row: dict, system_prompt: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_content(row)},
            {"role": "assistant", "content": row["output"].strip()},
        ]
    }


def to_alpaca(row: dict, system_prompt: str) -> dict:
    return {
        "instruction": row["instruction"].strip(),
        "input": row.get("input", "").strip(),
        "output": row["output"].strip(),
        "system": system_prompt,
    }


def split_rows(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_ratio))
    val_rows = shuffled[:val_count]
    train_rows = shuffled[val_count:]
    return train_rows, val_rows


def convert(
    source: Path,
    output_dir: Path,
    val_ratio: float,
    seed: int,
    system_prompt: str,
) -> dict:
    rows = read_jsonl(source)
    instructions = [row["instruction"] for row in rows]
    duplicate_count = len(instructions) - len(set(instructions))
    if duplicate_count:
        raise ValueError(f"found duplicate instructions: {duplicate_count}")

    train_rows, val_rows = split_rows(rows, val_ratio=val_ratio, seed=seed)

    train_messages = [to_messages(row, system_prompt) for row in train_rows]
    val_messages = [to_messages(row, system_prompt) for row in val_rows]
    train_alpaca = [to_alpaca(row, system_prompt) for row in train_rows]
    val_alpaca = [to_alpaca(row, system_prompt) for row in val_rows]

    write_jsonl(output_dir / "atomsim_messages_train.jsonl", train_messages)
    write_jsonl(output_dir / "atomsim_messages_val.jsonl", val_messages)
    write_json(output_dir / "atomsim_alpaca_train.json", train_alpaca)
    write_json(output_dir / "atomsim_alpaca_val.json", val_alpaca)
    write_json(
        output_dir / "dataset_info.json",
        {
            "atomsim_sft_train": {
                "file_name": "atomsim_alpaca_train.json",
                "formatting": "alpaca",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "system": "system",
                },
            },
            "atomsim_sft_val": {
                "file_name": "atomsim_alpaca_val.json",
                "formatting": "alpaca",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "system": "system",
                },
            },
        },
    )

    summary = {
        "source": str(source),
        "output_dir": str(output_dir),
        "total": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "val_ratio": val_ratio,
        "seed": seed,
        "formats": [
            "messages_jsonl",
            "llamafactory_alpaca_json",
            "llamafactory_dataset_info",
        ],
    }
    write_json(output_dir / "conversion_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert AtomSim SFT JSONL into LoRA training formats.")
    parser.add_argument(
        "--source",
        default=str(ROOT / "sft_data" / "atomsim_sft_seed.jsonl"),
        help="Source JSONL with instruction/input/output rows.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "lora_data"),
        help="Output directory for converted LoRA datasets.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=20260602, help="Deterministic shuffle seed.")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="System prompt for chat data.")
    args = parser.parse_args()

    summary = convert(
        source=Path(args.source),
        output_dir=Path(args.output_dir),
        val_ratio=args.val_ratio,
        seed=args.seed,
        system_prompt=args.system_prompt,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
