from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    for encoding in ("utf-8", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = "\n".join(line.rstrip() for line in text.splitlines())
    if not cleaned.strip():
        return []

    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def iter_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                item
                for item in path.rglob("*")
                if item.suffix.lower() in {".pdf", ".md", ".txt", ".log", ".out", ".json"}
            )
    return sorted(files)


def make_id(path: Path, idx: int, text: str) -> str:
    digest = hashlib.sha1(f"{path}:{idx}:{text[:80]}".encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"doc_{digest}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDF/Markdown/TXT/log files into RAG chunks.")
    parser.add_argument("paths", nargs="+", help="Files or directories to ingest.")
    parser.add_argument("--out", default="data/chunks.jsonl")
    parser.add_argument("--category", default="DeepMD")
    parser.add_argument("--source-type", default="document")
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=120)
    parser.add_argument("--append", action="store_true", help="Append to output instead of overwriting.")
    args = parser.parse_args()

    input_paths = [Path(item) for item in args.paths]
    files = iter_files(input_paths)
    mode = "a" if args.append else "w"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open(mode, encoding="utf-8") as f:
        for path in files:
            text = read_text(path)
            for idx, chunk in enumerate(chunk_text(text, args.chunk_size, args.overlap)):
                item = {
                    "id": make_id(path, idx, chunk),
                    "category": args.category,
                    "topic": path.stem,
                    "source_type": args.source_type,
                    "source_path": str(path),
                    "tags": [args.category, path.suffix.lower().lstrip(".")],
                    "text": chunk,
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1

    print(f"Wrote {count} chunks from {len(files)} files to {out_path}")


if __name__ == "__main__":
    main()
