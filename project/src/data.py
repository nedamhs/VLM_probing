from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "release_v0"

SPLITS = ("train", "valid", "test")

# --- diagnosis: 20 raw labels -> 5 groups ---------------------------------
DIAGNOSIS_GROUPS: dict[str, str] = {
    "basal cell carcinoma": "basal cell carcinoma",
    "blue nevus": "nevus",
    "clark nevus": "nevus",
    "combined nevus": "nevus",
    "congenital nevus": "nevus",
    "dermal nevus": "nevus",
    "recurrent nevus": "nevus",
    "reed or spitz nevus": "nevus",
    "melanoma": "melanoma",
    "melanoma (in situ)": "melanoma",
    "melanoma (less than 0.76 mm)": "melanoma",
    "melanoma (0.76 to 1.5 mm)": "melanoma",
    "melanoma (more than 1.5 mm)": "melanoma",
    "melanoma metastasis": "melanoma",
    "seborrheic keratosis": "seborrheic keratosis",
    "dermatofibroma": "other",
    "lentigo": "other",
    "melanosis": "other",
    "miscellaneous": "other",
    "vascular lesion": "other",
}
DIAGNOSIS_LABELS = ["melanoma", "nevus", "basal cell carcinoma", "seborrheic keratosis", "other"]

# --- 7-point criteria: raw annotation -> grouped label --------------------
_ABS_REG_IRR = {"absent": "absent", "regular": "regular", "irregular": "irregular"}
CRITERIA_GROUPS: dict[str, dict[str, str]] = {
    "pigment_network": {"absent": "absent", "typical": "typical", "atypical": "atypical"},
    "blue_whitish_veil": {"absent": "absent", "present": "present"},
    "vascular_structures": {
        "absent": "absent",
        "arborizing": "regular",
        "comma": "regular",
        "hairpin": "regular",
        "within regression": "regular",
        "wreath": "regular",
        "dotted": "irregular",
        "linear irregular": "irregular",
    },
    "pigmentation": {
        "absent": "absent",
        "diffuse regular": "regular",
        "localized regular": "regular",
        "diffuse irregular": "irregular",
        "localized irregular": "irregular",
    },
    "streaks": _ABS_REG_IRR,
    "dots_and_globules": _ABS_REG_IRR,
    "regression_structures": {
        "absent": "absent",
        "blue areas": "present",
        "white areas": "present",
        "combinations": "present",
    },
}
CRITERIA = list(CRITERIA_GROUPS)
CRITERIA_LABELS: dict[str, list[str]] = {
    c: list(dict.fromkeys(m.values())) for c, m in CRITERIA_GROUPS.items()
}

# 7-point checklist scoring on grouped labels (Argenziano et al., 1998):
# major criteria score 2, minor criteria score 1; total >= 3 suggests melanoma.
SEVEN_POINT_RULES: dict[str, tuple[str, int]] = {
    "pigment_network": ("atypical", 2),
    "blue_whitish_veil": ("present", 2),
    "vascular_structures": ("irregular", 2),
    "pigmentation": ("irregular", 1),
    "streaks": ("irregular", 1),
    "dots_and_globules": ("irregular", 1),
    "regression_structures": ("present", 1),
}
SEVEN_POINT_THRESHOLD = 3


def seven_point_score(labels: dict[str, str | None]) -> int | None:
    """7-point score from grouped criterion labels; None if any label is missing."""
    score = 0
    for crit, (positive, points) in SEVEN_POINT_RULES.items():
        value = labels.get(crit)
        if value is None:
            return None
        score += points * (value == positive)
    return score


def load_meta(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load meta.csv with split assignment, grouped labels and absolute image paths.

    `idx` is the 0-based row position used by the official *_indexes.csv files.
    """
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "meta" / "meta.csv")
    df.insert(0, "idx", range(len(df)))

    df["split"] = None
    for split in SPLITS:
        rows = pd.read_csv(data_dir / "meta" / f"{split}_indexes.csv")["indexes"]
        df.loc[rows, "split"] = split
    assert df["split"].notna().all(), "some cases are not assigned to a split"

    df["diagnosis_group"] = df["diagnosis"].map(DIAGNOSIS_GROUPS)
    for crit, mapping in CRITERIA_GROUPS.items():
        df[f"{crit}_group"] = df[crit].map(mapping)
    grouped = [f"{c}_group" for c in CRITERIA] + ["diagnosis_group"]
    unmapped = df[grouped].isna().any(axis=1)
    assert not unmapped.any(), f"unmapped labels in rows {df.index[unmapped].tolist()}"

    images = data_dir / "images"
    df["derm_path"] = df["derm"].map(lambda p: str(_resolve_case(images, p)))
    df["clinic_path"] = df["clinic"].map(lambda p: str(_resolve_case(images, p)))
    return df


def _resolve_case(root: Path, rel: str) -> Path:
    """root/rel, matching each path component case-insensitively if needed.

    meta.csv has at least one wrong-case path (case 816: 'FCl/Fcl068.jpg', but the
    folder is 'FCL'). macOS ignores case so it works there; Linux (HPC3) does not.
    """
    path = root / rel
    if path.exists():
        return path
    current = root
    for part in Path(rel).parts:
        candidate = current / part
        if not candidate.exists() and current.is_dir():
            matches = [c for c in current.iterdir() if c.name.lower() == part.lower()]
            if len(matches) == 1:
                candidate = matches[0]
        current = candidate
    return current


def load_split(split: str, data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    if split == "all":
        return load_meta(data_dir)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or 'all', got {split!r}")
    df = load_meta(data_dir)
    return df[df["split"] == split].reset_index(drop=True)


def open_image(path, retries: int = 5):
    """Open an image as RGB, retrying transient network-filesystem errors
    (HPC3 /pub sometimes raises Errno 121/70 on reads)."""
    import time

    from PIL import Image

    for attempt in range(retries):
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
