from io import StringIO

import pandas as pd


DEFAULT_LCURVE_COLUMNS = [
    "step",
    "rmse_val",
    "rmse_trn",
    "rmse_e_val",
    "rmse_e_trn",
    "rmse_f_val",
    "rmse_f_trn",
    "lr",
]


def _split_data_lines(text: str) -> tuple[list[str] | None, list[str]]:
    header = None
    data_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            columns = line.lstrip("#").strip().split()
            if columns:
                header = columns
            continue
        data_lines.append(line)

    return header, data_lines


def parse_lcurve(text: str) -> pd.DataFrame:
    """Parse DeepMD lcurve.out into a numeric dataframe."""
    header, data_lines = _split_data_lines(text)
    if not data_lines:
        raise ValueError("No numeric rows found in lcurve.out.")

    first_row_width = len(data_lines[0].split())
    if not header or len(header) != first_row_width:
        header = DEFAULT_LCURVE_COLUMNS[:first_row_width]
        if len(header) < first_row_width:
            header += [f"col_{idx}" for idx in range(len(header), first_row_width)]

    df = pd.read_csv(
        StringIO("\n".join(data_lines)),
        sep=r"\s+",
        names=header,
        engine="python",
    )

    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(how="all")
    if "step" in df.columns:
        df = df.sort_values("step").reset_index(drop=True)
    return df
