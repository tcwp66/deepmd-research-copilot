from io import StringIO

import pandas as pd


DEVIATION_COLUMNS = [
    "step",
    "max_devi_v",
    "min_devi_v",
    "avg_devi_v",
    "max_devi_f",
    "min_devi_f",
    "avg_devi_f",
]


def parse_model_deviation(text: str) -> pd.DataFrame:
    """Parse DP-GEN model_devi.out into a numeric dataframe."""
    rows = []
    header = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        clean_line = line.lstrip("#").strip()
        parts = clean_line.split()
        if not parts:
            continue

        try:
            float(parts[0])
        except ValueError:
            header = parts
            continue

        rows.append(clean_line)

    if not rows:
        raise ValueError("No numeric rows found in model_devi.out.")

    first_row_width = len(rows[0].split())
    if not header or len(header) != first_row_width:
        header = DEVIATION_COLUMNS[:first_row_width]
        if len(header) < first_row_width:
            header += [f"col_{idx}" for idx in range(len(header), first_row_width)]

    df = pd.read_csv(
        StringIO("\n".join(rows)),
        sep=r"\s+",
        names=header,
        engine="python",
    )

    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if "max_devi_f" not in df.columns and len(df.columns) >= 5:
        df = df.rename(columns={df.columns[4]: "max_devi_f"})

    if "max_devi_f" not in df.columns:
        raise ValueError("Could not identify max_devi_f column.")

    return df.dropna(subset=["max_devi_f"]).reset_index(drop=True)


def classify_deviation(
    df: pd.DataFrame,
    f_trust_lo: float = 0.12,
    f_trust_hi: float = 0.45,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Classify frames into accurate, candidate, and failed regions."""
    if f_trust_lo >= f_trust_hi:
        raise ValueError("f_trust_lo must be smaller than f_trust_hi.")

    classified = df.copy()
    classified["category"] = "accurate"
    candidate_mask = (
        (classified["max_devi_f"] > f_trust_lo)
        & (classified["max_devi_f"] <= f_trust_hi)
    )
    classified.loc[candidate_mask, "category"] = "candidate"
    classified.loc[classified["max_devi_f"] > f_trust_hi, "category"] = "failed"

    counts = classified["category"].value_counts().to_dict()
    return classified, {
        "accurate": int(counts.get("accurate", 0)),
        "candidate": int(counts.get("candidate", 0)),
        "failed": int(counts.get("failed", 0)),
    }
