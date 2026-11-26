"""Loading and cleaning of the BETH labelled splits."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SPLIT_FILES = {
    "train": "labelled_training_data.csv",
    "validation": "labelled_validation_data.csv",
    "test": "labelled_testing_data.csv",
}

COLUMN_RENAMES = {
    "processId": "process_id",
    "threadId": "thread_id",
    "parentProcessId": "parent_process_id",
    "userId": "user_id",
    "mountNamespace": "mount_namespace",
    "eventId": "event_id",
    "eventName": "event_name",
    "argsNum": "args_num",
    "returnValue": "return_value",
    "processName": "process_name",
    "hostName": "host_name",
}

LOAD_COLUMNS = [*COLUMN_RENAMES, "sus", "evil"]


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one BETH split with snake_case names.

    `process_name` and `host_name` are kept for the leakage audit only; they are never model features.
    """
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_FILES)}")
    path = raw_dir / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; download the BETH dataset into data/raw first")
    df = pd.read_csv(path, usecols=LOAD_COLUMNS).rename(columns=COLUMN_RENAMES)
    return df.reset_index(drop=True)


def benign_mask(df: pd.DataFrame) -> pd.Series:
    """Events flagged by neither the suspicious (sus) nor the malicious (evil) label."""
    return (df["sus"] == 0) & (df["evil"] == 0)
