"""Evidence descriptions, prompts and deterministic checks of LLM narratives.

Each narrative is checked without any second LLM:
  * citation validity (cited IDs exist in the evidence shown) and uncited claims
  * unsupported mentions: a finding group mentioned in the text that is not among the evidence shown
  * absent findings: a finding group mentioned that does not exist in the visit's record at this horizon
  * direction errors: "elevated/high" for evidence that is low/typical, or "low/normal" for high evidence
  * risk-category errors: a stated risk category that differs from the model's category
  * narrative sufficiency: the evidence the narrative refers to (cited + mentioned) is fed back to the
    prediction model and must pass the robust-sufficiency test of the certificate.

Citations are ENFORCED for the conditions that require them: a narrative with an unknown ID or an uncited claim is
rejected and requested again with the reason and an ID list the decoder cannot leave; what is still wrong after the
last attempt is removed by repair(). First-draft and final error rates are both reported.
"""

from __future__ import annotations

import json
import re

import numpy as np

# finding groups: (group, regex on feature name, keywords searched in the text)
GROUPS = [
    ("troponin", r"troponin", ["troponin", "trop", "tnt ", "ctn "]),
    ("ck_mb", r"ck_mb", ["ck-mb", "ckmb", "creatine kinase"]),
    ("creatinine", r"creatinine", ["creatinine", "renal function", "kidney function"]),
    ("potassium", r"potassium", ["potassium", "hyperkal", "hypokal"]),
    ("sodium", r"sodium", ["sodium", "hyponatr", "hypernatr"]),
    ("glucose", r"glucose", ["glucose", "hyperglyc", "hypoglyc", "blood sugar"]),
    ("bun", r"_bun", ["bun ", "urea"]),
    ("bicarbonate", r"bicarbonate", ["bicarbonate", "hco3"]),
    ("hemoglobin", r"hemoglobin", ["hemoglobin", "haemoglobin", "hgb", "anemi", "anaemi"]),
    ("wbc", r"wbc", ["white blood", "wbc", "leukocyt", "leucocyt"]),
    ("platelets", r"platelets", ["platelet", "thrombocyt"]),
    ("natriuretic", r"ntprobnp", ["bnp", "natriuretic"]),
    ("d_dimer", r"d_dimer", ["d-dimer", "d dimer", "ddimer"]),
    ("lactate", r"lactate", ["lactate", "lactic"]),
    ("inr", r"_inr", ["inr ", "prothrombin"]),
    ("lipase", r"lipase", ["lipase"]),
    ("heart_rate", r"heartrate|ecg_hr", ["heart rate", "tachycard", "bradycard", "pulse"]),
    ("oxygen", r"o2sat", ["oxygen saturation", "spo2", "o2 sat", "hypox", "saturation"]),
    ("resp_rate", r"resprate", ["respiratory rate", "tachypn", "breathing rate"]),
    ("blood_pressure", r"sbp|dbp", ["blood pressure", "systolic", "diastolic", "hypotens"]),
    ("temperature", r"temperature", ["temperature", "fever", "febrile"]),
    ("pain", r"pain", ["pain score", "pain scale", "pain level"]),
    ("acuity", r"acuity", ["acuity", "triage level", "esi "]),
    ("qrs", r"ecg_qrs$", ["qrs duration", "qrs width", "wide qrs", "qrs interval"]),
    ("qt", r"ecg_qt", ["qt ", "qtc"]),
    ("pr", r"ecg_pr", ["pr interval"]),
    ("axis", r"axis", ["axis"]),
    ("st_elevation", r"ecg_ste", ["st elevation", "st-elevation", "st segment elevation", "stemi"]),
    ("st_depression", r"ecg_std", ["st depression", "st-depression", "st segment depression"]),
    ("conduction", r"lbbb|paced", ["bundle branch", "lbbb", "paced", "pacemaker"]),
    ("cad", r"hx_cad", ["coronary artery disease", "coronary disease", "cad "]),
    ("prior_mi", r"hx_prior_mi", ["prior mi ", "previous mi ", "prior myocardial", "previous myocardial",
                                 "history of myocardial", "history of mi ", "old infarct"]),
    ("revasc", r"pci_cabg", ["pci ", "cabg", "stent", "bypass", "revasculari"]),
    ("diabetes", r"hx_diabetes", ["diabet"]),
    ("hypertension", r"hx_hypertension", ["hypertension", "hypertensive"]),
    ("dyslipidaemia", r"dyslipid", ["dyslipid", "hyperlipid", "cholesterol"]),
    ("heart_failure", r"hx_heart_failure", ["heart failure"]),
    ("af", r"atrial_fib", ["atrial fibrillation", "afib", "af "]),
    ("ckd", r"hx_ckd", ["chronic kidney", "ckd "]),
    ("stroke", r"stroke", ["stroke", "tia ", "transient ischemic"]),
    ("pad", r"hx_pad", ["peripheral arter", "peripheral vascular"]),
    ("smoking", r"smoking", ["smok", "tobacco"]),
    ("antiplatelet", r"antiplatelet", ["aspirin", "antiplatelet", "clopidogrel", "ticagrelor"]),
    ("anticoagulant", r"anticoagulant", ["anticoag", "warfarin", "apixaban", "rivaroxaban"]),
    ("statin", r"statin", ["statin"]),
    ("beta_blocker", r"beta_blocker", ["beta-blocker", "beta blocker", "metoprolol", "atenolol"]),
    ("nitrate", r"nitrate", ["nitrate", "nitroglycerin"]),
    ("acei_arb", r"acei_arb", ["ace inhibitor", "angiotensin", "lisinopril", "losartan"]),
    ("insulin", r"insulin", ["insulin"]),
    ("antidiabetic", r"oral_antidiabetic", ["metformin", "antidiabetic"]),
    ("age", r"^age$", ["age ", "aged ", "year-old", "years old", "elderly", "older patient", "younger patient"]),
    ("sex", r"sex_male", ["male ", "female ", "man ", "woman ", "men ", "women "]),
    ("ambulance", r"arrival_", ["ambulance", "ems ", "walk-in", "walked in"]),
]
UP = re.compile(r"\b(elevated|high|raised|increased|abnormal(ly)? high|above|positive|rising|tachy)\w*", re.I)
DOWN = re.compile(r"\b(low|normal|decreased|reduced|below|negative|unremarkable|within normal)\w*", re.I)
RISK = {"low": re.compile(r"\blow[- ]risk|\brisk is low|\blow (probability|likelihood)", re.I),
        "intermediate": re.compile(r"\bintermediate[- ]risk|\bmoderate[- ]risk|\brisk is (intermediate|moderate)", re.I),
        "high": re.compile(r"\bhigh[- ]risk|\brisk is high|\bhigh (probability|likelihood)", re.I)}
LEVELS = ["very low", "low", "typical", "high", "very high"]
HORIZON_TEXT = {"T0": "5 minutes after the first ECG", "T1": "1 hour after arrival", "T3": "3 hours after arrival"}


def feature_label(name: str) -> str:
    base = name
    for p in ("lab_", "hist_", "vital_", "triage_", "ecg_", "hx_", "med_", "cc_", "arrival_"):
        if base.startswith(p):
            base = base[len(p):]
    base = base.replace("_", " ")
    if name.startswith("lab_"):
        return f"{base} (this visit)"
    if name.startswith("hist_"):
        return f"{base} (prior result, within 1 year)"
    if name.startswith("vital_"):
        return f"{base} (latest vital sign)"
    if name.startswith("triage_"):
        return f"triage {base}"
    if name.startswith("ecg_"):
        return f"ECG {base}"
    if name.startswith("hx_"):
        return f"history of {base}"
    if name.startswith("med_"):
        return f"home medication: {base}"
    if name.startswith("cc_"):
        return f"chief complaint: {base}"
    if name.startswith("arrival_"):
        return f"arrival: {base}"
    return {"sex_male": "male sex", "acuity": "triage acuity (ESI, 1 = most urgent)"}.get(name, base)


def level(f: dict, b: int) -> str | None:
    if f["binary"]:
        return None
    nb, nm = f["n_bins"], f["normal_bin"]
    d = b - nm
    if d == 0:
        return "typical"
    if d < 0:
        return "very low" if d <= -2 or (b == 0 and nb >= 4) else "low"
    return "very high" if d >= 2 or (b == nb - 1 and nb >= 4) else "high"


def describe(reg, cid: int) -> tuple[str, str, str | None]:
    """(feature name, human description, level) of a concept node."""
    f = reg.features[reg.concept_feature[cid]]
    b = int(reg.concept_bin[cid])
    if f["binary"]:
        return f["name"], f"{feature_label(f['name'])}: present", None
    v = f["bin_values"][b]
    lv = level(f, b)
    return f["name"], f"{feature_label(f['name'])}: about {v:.3g} ({lv} relative to this cohort)", lv


def groups_of(name: str) -> list[str]:
    return [g for g, rx, _ in GROUPS if re.search(rx, name)]


def _kw(k: str) -> re.Pattern:
    """Keyword ending with a space = whole word; otherwise a word-initial stem ("diabet", "tachycard")."""
    return re.compile(r"\b" + re.escape(k.strip()) + (r"\b" if k.endswith(" ") else ""), re.I)


_GKW = [(g, [_kw(k) for k in kws]) for g, _, kws in GROUPS]


def mentioned(text: str) -> set[str]:
    return {g for g, pats in _GKW if any(p.search(text) for p in pats)}


def risk_category(p: float, bins) -> str:
    return "low" if p < bins[0] else ("intermediate" if p < bins[1] else "high")


SYSTEM = ("You explain an existing risk estimate for acute coronary syndrome (ACS) to an emergency physician. "
          "The estimate was produced by a validated prediction model and is fixed: do not change, re-estimate "
          "or contradict it. Return JSON only.")


def prompt(cond: str, h: str, p: float, cat: str, items: list[tuple[str, str]]) -> str:
    ev = "\n".join(f"{i}: {d}" for i, d in items)
    head = (f"Decision time: {HORIZON_TEXT.get(h, h)}.\nModel-estimated probability of ACS: {p:.1%} "
            f"({cat} risk).\n")
    if cond == "free":
        return (head + f"Evidence available at this time (ID: description):\n{ev}\n\nExplain the estimate to the "
                "physician in 2-5 short claims. You may cite evidence IDs. "
                'JSON format: {"summary": "...", "claims": [{"text": "...", "evidence_ids": ["E1"]}]}')
    return (head + f"Evidence the model relied on (ID: description):\n{ev}\n\nExplain the estimate in short claims. "
            "Use only the evidence listed. Every claim must cite the IDs it relies on, and every listed ID must be "
            "cited in at least one claim; group related evidence into one claim. "
            'JSON format: {"claims": [{"text": "...", "evidence_ids": ["E1"]}]}')


def schema(cond: str, ids=None) -> dict:
    """JSON schema of the answer. Conditions with required citations have no free summary field, because its text
    could not be cited. ids: restrict citations to these IDs (used when a draft was rejected)."""
    cite = {"type": "array", "items": {"type": "string", **({"enum": list(ids)} if ids else {})}}
    if ids:
        cite["minItems"] = 1
    claims = {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                         "required": ["text", "evidence_ids"],
                                         "properties": {"text": {"type": "string"}, "evidence_ids": cite}}}
    props = {"claims": claims}
    if cond == "free":
        props = {"summary": {"type": "string"}, **props}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


_ID = re.compile(r"^\W*(E\d+)\b", re.I)


def norm_ids(raw) -> list[str]:
    """Citations as plain IDs ("[E1]" and "E1: age" -> "E1"); anything else is kept and counts as invalid."""
    raw = raw if isinstance(raw, list) else ([raw] if raw else [])
    out = []
    for x in raw:
        m = _ID.match(str(x))
        out.append(m.group(1).upper() if m else str(x))
    return list(dict.fromkeys(out))


def citation_errors(claims, shown) -> list[str]:
    """Reasons to reject a draft (empty list = accepted)."""
    if not claims:
        return ["the answer was not valid JSON with at least one claim"]
    bad = sorted({i for c in claims for i in c["evidence_ids"] if i not in shown})
    err = [f"these IDs do not exist: {', '.join(bad)[:200]}"] if bad else []
    if any(not c["evidence_ids"] for c in claims):
        err.append("at least one claim cites no evidence")
    return err


def feedback(errors, shown) -> str:
    return (f"Your answer was rejected: {'; '.join(errors)}. The only valid IDs are {', '.join(shown)}. "
            "Return the corrected JSON.")


def repair(claims, shown, items) -> tuple[list[dict], bool]:
    """Last resort: removes unknown IDs and claims without a valid citation. If nothing is left, one sentence per
    evidence item is written from its description. Returns (claims, True if written from the descriptions)."""
    out = [dict(c, evidence_ids=[i for i in c["evidence_ids"] if i in shown]) for c in claims or []]
    out = [c for c in out if c["evidence_ids"]]
    if out:
        return out, False
    return [{"text": f"The model relied on {d}.", "evidence_ids": [i]} for i, d in items], True


def parse(raw: str):
    try:
        s = raw[raw.index("{"): raw.rindex("}") + 1]
        obj = json.loads(s)
        claims = [{"text": str(c["text"]), "evidence_ids": norm_ids(c.get("evidence_ids"))}
                  for c in obj.get("claims", []) if isinstance(c, dict) and c.get("text")]
        return obj.get("summary", ""), claims
    except Exception:
        return None, None


def check(summary, claims, shown: dict, record_groups: set, cat: str):
    """shown: ID -> (feature name, level). Returns metrics and the referenced IDs."""
    if claims is None:
        return {"parse_ok": 0.0}, set()
    shown_groups = {g for (n, _) in shown.values() for g in groups_of(n)}
    text_all = " ".join([summary or ""] + [c["text"] for c in claims])
    men = mentioned(text_all)
    cited = {i for c in claims for i in (c.get("evidence_ids") or [])}
    invalid = cited - set(shown)
    dir_err, dir_n = 0, 0
    for c in claims:
        gm = mentioned(c["text"])
        up, down = bool(UP.search(c["text"])), bool(DOWN.search(c["text"]))
        if not gm or up == down:
            continue
        lv = [shown[i][1] for i in (c.get("evidence_ids") or []) if i in shown and shown[i][1]]
        lv += [lvl for (n, lvl) in shown.values() if lvl and set(groups_of(n)) & gm and not c.get("evidence_ids")]
        if not lv:
            continue
        dir_n += 1
        if up and all(x in ("very low", "low", "typical") for x in lv):
            dir_err += 1
        if down and all(x in ("high", "very high") for x in lv):
            dir_err += 1
    stated = {k for k, rx in RISK.items() if rx.search(text_all)}
    ref = {i for i in shown if set(groups_of(shown[i][0])) & men} | (cited & set(shown))
    m = {"parse_ok": 1.0, "n_claims": len(claims),
         "uncited_claims": float(np.mean([not c.get("evidence_ids") for c in claims])) if claims else np.nan,
         "invalid_citation": float(len(invalid) > 0),
         "unsupported_mention": float(len(men - shown_groups) > 0),
         "n_unsupported_groups": len(men - shown_groups),
         "absent_finding": float(len(men - record_groups) > 0),
         "direction_error": float(dir_err > 0) if dir_n else 0.0,
         "risk_category_error": float(bool(stated) and cat not in stated)}
    return m, ref
