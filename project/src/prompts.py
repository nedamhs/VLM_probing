"""Zero-shot prompts and output parsing.

Bump PROMPT_VERSION whenever a prompt's wording changes, so results from
different prompts never get mixed in the same output file.
"""
from __future__ import annotations

import json
import re

from data import CRITERIA, CRITERIA_LABELS, DIAGNOSIS_LABELS

PROMPT_VERSION = "v1"

SYSTEM_CONTEXT = (
    "You are an expert dermatologist analysing a dermoscopic image of a skin lesion."
)

FEATURE_PROMPT = f"""{SYSTEM_CONTEXT}
Assess the seven dermoscopic criteria of the 7-point checklist. For each criterion choose exactly one of the allowed values.

- pigment_network: "absent", "typical" (regular, evenly spaced lines), or "atypical" (irregular, thickened or abruptly ending lines)
- blue_whitish_veil: "absent" or "present"
- vascular_structures: "absent", "regular" (arborizing, comma, hairpin or wreath vessels, or vessels within regression areas), or "irregular" (dotted or linear irregular vessels)
- pigmentation: "absent", "regular" (uniform diffuse or localized pigmentation), or "irregular" (irregularly distributed blotches)
- streaks: "absent", "regular", or "irregular"
- dots_and_globules: "absent", "regular", or "irregular"
- regression_structures: "absent" or "present" (white scar-like areas and/or blue-grey peppering)

Respond with only a JSON object in this format:
{{"pigment_network": "...", "blue_whitish_veil": "...", "vascular_structures": "...", "pigmentation": "...", "streaks": "...", "dots_and_globules": "...", "regression_structures": "..."}}"""

DIAGNOSIS_PROMPT = f"""{SYSTEM_CONTEXT}
What is the most likely diagnosis? Choose exactly one of:
- "melanoma"
- "nevus" (any benign melanocytic nevus, e.g. Clark/dysplastic, Spitz/Reed, blue, dermal, congenital, combined or recurrent nevus)
- "basal cell carcinoma"
- "seborrheic keratosis"
- "other" (e.g. dermatofibroma, lentigo, melanosis, vascular lesion)

Respond with only a JSON object in this format:
{{"diagnosis": "..."}}"""

PROMPTS = {"features": FEATURE_PROMPT, "diagnosis": DIAGNOSIS_PROMPT}
TASK_KEYS = {"features": CRITERIA, "diagnosis": ["diagnosis"]}

# --- parsing ---------------------------------------------------------------

_COMMON_SYNONYMS = {
    "none": "absent", "no": "absent", "not present": "absent", "not seen": "absent",
    "not visible": "absent", "absence": "absent",
    "yes": "present", "seen": "present", "visible": "present",
}
_CRITERION_SYNONYMS = {
    "pigment_network": {"regular": "typical", "irregular": "atypical"},
    # for the regular/irregular criteria, models sometimes answer typical/atypical
    **{c: {"typical": "regular", "atypical": "irregular"}
       for c in ("vascular_structures", "pigmentation", "streaks", "dots_and_globules")},
}
_DIAGNOSIS_PATTERNS = [
    (r"melanoma", "melanoma"),
    (r"basal|bcc", "basal cell carcinoma"),
    (r"seborr?h?oe?ic|keratosis", "seborrheic keratosis"),
    (r"nevus|naevus|nevi|mole", "nevus"),
    (r"dermatofibroma|lentig|melanosis|vascular|angioma|other", "other"),
]


def _normalise(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", str(text).strip().lower()).strip(" .\"'")


def normalise_value(key: str, value) -> str | None:
    """Map a raw model answer for one key onto the allowed label set, or None."""
    if value is None:
        return None
    v = _normalise(value)
    if key == "diagnosis":
        if v in DIAGNOSIS_LABELS:
            return v
        # accept only an unambiguous match; e.g. "nevus, but melanoma cannot be
        # excluded" matches two labels and is left for the judge
        matches = {label for pattern, label in _DIAGNOSIS_PATTERNS if re.search(pattern, v)}
        return matches.pop() if len(matches) == 1 else None
    allowed = CRITERIA_LABELS[key]
    if v in allowed:
        return v
    v = _CRITERION_SYNONYMS.get(key, {}).get(v, v)
    v = _COMMON_SYNONYMS.get(v, v)
    if v in allowed:
        return v
    # e.g. "present" for a 3-way criterion is ambiguous -> leave unparsed
    return None


def _extract_json(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    blob = match.group(0)
    for candidate in (blob, blob.replace("'", '"')):
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def parse_output(task: str, text: str) -> dict:
    """Parse a raw generation into {key: label or None} plus bookkeeping.

    Returns dict(labels=..., raw_values=..., parse_ok=bool, unparsed_keys=[...]).
    Rows with parse_ok=False are the ones to send to the LLM judge.
    """
    keys = TASK_KEYS[task]
    obj = _extract_json(text) or {}
    obj = {_normalise(k).replace(" ", "_"): v for k, v in obj.items()}

    raw_values, labels = {}, {}
    for key in keys:
        raw = obj.get(key)
        if raw is None:  # fall back to a loose "key": "value" regex
            m = re.search(rf'{key.replace("_", "[ _]")}"?\s*[:=]\s*"?([A-Za-z \-]+)', text, re.I)
            raw = m.group(1) if m else None
        if raw is None and task == "diagnosis":
            raw = text  # free-text answer: let the pattern matcher try
        raw_values[key] = raw
        labels[key] = normalise_value(key, raw)

    unparsed = [k for k in keys if labels[k] is None]
    return {"labels": labels, "raw_values": raw_values,
            "parse_ok": not unparsed, "unparsed_keys": unparsed}
