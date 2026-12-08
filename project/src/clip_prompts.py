"""CLIP zero-shot prompts: sentences for every allowed label.

CLIP can't answer questions. It scores how well an image matches a sentence,
so for each target we write one or more sentences per label, and CLIP picks
the label whose sentences match the image best.

Labels must match data.py exactly (CRITERIA_LABELS / DIAGNOSIS_LABELS), so
evaluate_zero_shot.py can score the predictions.

Bump CLIP_PROMPT_VERSION whenever a sentence changes, so results from
different wordings never get mixed in the same output file.
"""
from __future__ import annotations

from data import CRITERIA_LABELS, DIAGNOSIS_LABELS

CLIP_PROMPT_VERSION = "v1"

# target -> label -> list of sentences (several wordings get averaged)
# Wording follows the term descriptions in prompts.py, so CLIP and Qwen get the
# same hints. Sentences are captions ("a dermoscopy image of ..."), not
# questions, because CLIP was trained on image-caption pairs.
P = "a dermoscopy image of a skin lesion"

CLIP_PROMPTS: dict[str, dict[str, list[str]]] = {
    # --- 7-point criteria -----------------------------------------------------
    "pigment_network": {
        "absent": [f"{P} with no pigment network"],
        "typical": [f"{P} with a typical pigment network of regular, evenly spaced brown lines"],
        "atypical": [f"{P} with an atypical pigment network of irregular, thickened or abruptly ending lines"],
    },
    "blue_whitish_veil": {
        "absent": [f"{P} without a blue-whitish veil"],
        "present": [f"{P} with a blue-whitish veil"],
    },
    "vascular_structures": {
        "absent": [f"{P} with no visible blood vessels"],
        "regular": [f"{P} with regular blood vessels, such as arborizing, comma, hairpin or wreath vessels"],
        "irregular": [f"{P} with irregular dotted or linear blood vessels"],
    },
    "pigmentation": {
        "absent": [f"{P} with no blotches of pigmentation"],
        "regular": [f"{P} with regular, uniform pigmentation"],
        "irregular": [f"{P} with irregular, unevenly distributed dark blotches"],
    },
    "streaks": {
        "absent": [f"{P} with no streaks"],
        "regular": [f"{P} with regular streaks evenly spaced around the border"],
        "irregular": [f"{P} with irregular streaks on only part of the border"],
    },
    "dots_and_globules": {
        "absent": [f"{P} with no dots or globules"],
        "regular": [f"{P} with regular dots and globules, evenly distributed"],
        "irregular": [f"{P} with irregular dots and globules of varying size, unevenly distributed"],
    },
    "regression_structures": {
        "absent": [f"{P} with no regression structures"],
        "present": [f"{P} with regression structures, such as white scar-like areas or blue-grey peppering"],
    },
    # --- diagnosis ------------------------------------------------------------
    "diagnosis": {
        "melanoma": ["a dermoscopy image of a melanoma"],
        "nevus": ["a dermoscopy image of a benign nevus"],
        "basal cell carcinoma": ["a dermoscopy image of a basal cell carcinoma"],
        "seborrheic keratosis": ["a dermoscopy image of a seborrheic keratosis"],
        "other": ["a dermoscopy image of a benign skin lesion such as a dermatofibroma, lentigo or vascular lesion"],
    },
}


def check_prompts() -> None:
    """Every target must have sentences for exactly the labels data.py allows."""
    allowed = {**CRITERIA_LABELS, "diagnosis": DIAGNOSIS_LABELS}
    for target, by_label in CLIP_PROMPTS.items():
        assert target in allowed, f"unknown target {target!r}"
        assert set(by_label) == set(allowed[target]), (
            f"{target}: prompts cover {sorted(by_label)}, data.py allows {sorted(allowed[target])}")
        assert all(by_label.values()), f"{target}: every label needs at least one sentence"
