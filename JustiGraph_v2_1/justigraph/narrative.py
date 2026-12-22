"""Evidence descriptions, prompts and deterministic checks of LLM narratives (no second LLM).

Checks, per claim (claim_issues) and per text (check):
  * citations: unknown IDs, claims without a citation, shown evidence that no claim cites (omitted)
  * mentions: a finding that is not among the evidence shown; absent findings are not even in the visit's record
  * direction: the wording contradicts the level given in the evidence ("high" for a low value = opposite; "high" for
    a typical value, "normal" for a high or low one = shifted; "no diabetes" when diabetes is present = opposite)
  * risk category: a stated category that differs from the model's
The wording rules of version 2 (check_v2) are kept to measure how far the two detectors differ. Version 2 read "highlights"
as "high", took the direction from phrases about the RISK ("increased risk"), mixed up several findings of one claim, and
flagged "high acuity", although a low ESI number means high acuity.

ENFORCED where citations are required: wrong or missing citations, omitted evidence, mentions outside the evidence
shown, and contradicted directions. A rejected draft is rewritten with the reasons; what is still wrong after the last
attempt is replaced by the evidence description (repair). Final rates are therefore zero by construction, as far as the
detector sees; the first-draft rates describe the LLM, and scripts/07_review.py measures the detector itself.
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
    ("oxygen", r"o2sat", ["oxygen saturation", "spo2", "o2 sat", "hypox", "saturation", "oximetry"]),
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
            "cited in at least one claim; group related evidence into one claim. Describe each value with the level given "
            "in the list (for example high, low, typical). Do not mention findings, tests or diagnoses that are not "
            "listed, not even as missing. "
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


def parse(raw: str):
    try:
        s = raw[raw.index("{"): raw.rindex("}") + 1]
        obj = json.loads(s)
        claims = [{"text": str(c["text"]), "evidence_ids": norm_ids(c.get("evidence_ids"))}
                  for c in obj.get("claims", []) if isinstance(c, dict) and c.get("text")]
        return obj.get("summary", ""), claims
    except Exception:
        return None, None


def check_v2(summary, claims, shown: dict, record_groups: set, cat: str):
    """Version-2 detector, kept for comparison only."""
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


# ----------------------------------------------------------------------------- detector of version 2.1
_RISKWORD = r"(?:risk|probability|likelihood|chance|odds|concern|suspicion|estimate|prediction|score)"
_ADJ = (r"(?:very|slightly|moderately|relatively|significantly|somewhat|overall|elevated|increased|increases?|increasing|raised|raises?|raising|high(?:er)?|"
        r"low(?:er)?|lowers|lowering|reduced|reduces?|reducing|decreased|decreases?|decreasing|intermediate|moderate|elevates?|elevating|positive|normal)")
# wording about the risk or the estimate says nothing about the direction of a finding
_RISK_PHRASES = [
    re.compile(rf"\b(?:{_ADJ}[\s-]+)+(?:(?:the|a|an|their|this|patient's|model|model's|estimated|cardiac|cardiovascular|acs|overall|baseline)\s+)*{_RISKWORD}\b", re.I),
    re.compile(rf"\b{_RISKWORD}\b(?:\s+(?:of|for)\s+(?:\w+\s+){{0,3}}?(?:acs|syndrome|events?))?\s+(?:is|as|remains|to be|being|was)\s+(?:{_ADJ}\s*)+", re.I),
    re.compile(rf"\b{_RISKWORD}\s+(?:categor\w+|level|group)\b", re.I)]
_REL = re.compile(r"\b(above|higher than|greater than|exceed\w*|below|lower than|less than)\s+(?:the\s+)?(?:normal|typical|average|usual|expected)"
                  r"(?:\s+(?:range|value|level)s?)?", re.I)
_NOT = r"\b(?:not|no|without|neither|nor|isn't|wasn't|never)\s+(?:\w+\s+){0,2}?"
_UP = r"\b(?:elevated|elevation|high|higher|raised|increased|above|prolonged|rapid|fast|rising|older|advanced|elderly)\b"
_DOWN = r"\b(?:low|lower|decreased|reduced|below|slow|falling|younger|young|diminished)\b"
_TYP = r"\b(?:normal|typical|unremarkable|average|within normal(?: limits| range)?)\b"
_NEG = re.compile(r"\b(?:no|not|without|absence of|absent|lack(?:s|ing)?(?: of)?|denies|negative for|never)\b", re.I)
_CLAUSE = re.compile(r"[;:]\s|,\s|\.\s|\s(?:suggest\w*|indicat\w*|and|but|while|whereas|although|though|with|however|despite|plus)\s", re.I)
# words that name a finding and its direction at once: (pattern, group, direction)
_LOADED = [(re.compile(p, re.I), g, d) for p, g, d in [
    (r"\btachycard", "heart_rate", "up"), (r"\bbradycard", "heart_rate", "down"), (r"\bhypox", "oxygen", "down"),
    (r"\btachypn", "resp_rate", "up"), (r"\bhypotens", "blood_pressure", "down"),
    (r"\b(?:fever|febrile)\b", "temperature", "up"), (r"\b(?:anemi|anaemi)", "hemoglobin", "down"),
    (r"\bhyperkal", "potassium", "up"), (r"\bhypokal", "potassium", "down"), (r"\bhyperglyc", "glucose", "up"),
    (r"\bhypoglyc", "glucose", "down"), (r"\bhyponatr", "sodium", "down"), (r"\bhypernatr", "sodium", "up"),
    (r"\bleu[kc]ocytosis", "wbc", "up"), (r"\bthrombocytopeni", "platelets", "down"), (r"\belderly\b", "age", "up")]]
# "high acuity" is a LOW ESI number and an axis has no better or worse side: no direction check
_NO_DIRECTION = {"acuity", "axis"}
_BP_NOW = re.compile(r"\bhypertensi", re.I)
# "normal kidney function" is a reading of creatinine, not its level
_FUNCTION = re.compile(r"\b(?:renal|kidney) function\b", re.I)
_HISTORY = re.compile(r"\b(?:history|chronic|known|prior|previous|comorbid|past|diagnos|pre-?existing|risk factor)", re.I)


def _mentions(text: str, shown_groups: set) -> set[str]:
    """Findings named in a text. "Hypertensive" without a reference to the past, when only a blood pressure is
    shown, describes that blood pressure and not a history of hypertension."""
    text = re.sub(r"\bpulse oximetry\b", "oximetry", text, flags=re.I)
    m = mentioned(text)
    if "hypertension" in m and "hypertension" not in shown_groups and "blood_pressure" in shown_groups \
            and not _HISTORY.search(text):
        m = (m - {"hypertension"}) | {"blood_pressure"}
    return m


def _wording(clause: str) -> str | None:
    """up | down | typical | not_up | not_down | None (nothing said, or contradictory words)."""
    t = _REL.sub(lambda m: " above " if re.match(r"above|higher|greater|exceed", m.group(1), re.I) else " below ", clause)
    said = set()
    for rx, d in ((_UP, "up"), (_DOWN, "down")):
        if re.search(_NOT + rx, t, re.I):
            said.add("not_" + d)
            t = re.sub(_NOT + rx, " ", t, flags=re.I)
        if re.search(rx, t, re.I):
            said.add(d)
    t = re.sub(_NOT + r"(?:in |within )?(?:the )?" + _TYP, " ", t, flags=re.I)              # "not normal" has no direction
    if re.search(_TYP, t, re.I) and not re.search(r"\babnormal", t, re.I):
        said.add("typical")
    return said.pop() if len(said) == 1 else None


_SIDE = {"very low": -1, "low": -1, "typical": 0, "high": 1, "very high": 1}
_CONTRA = {"up": {-1: "opposite", 0: "shifted"}, "down": {1: "opposite", 0: "shifted"},
           "typical": {-1: "shifted", 1: "shifted"}, "not_up": {1: "opposite"}, "not_down": {-1: "opposite"}}


def direction_issues(text: str, cited, shown: dict) -> list[tuple[str, str]]:
    """[(ID, "opposite" | "shifted")] for wording that no cited (or, if none is cited, shown) evidence item of the
    same finding supports. Each clause is judged for the findings it names."""
    for rx in _RISK_PHRASES:
        text = rx.sub(" ", text)
    out = []
    for clause in _CLAUSE.split(text):
        groups = _mentions(clause, {g for n, _ in shown.values() for g in groups_of(n)})
        loaded = {g: d for rx, g, d in _LOADED if rx.search(clause)}
        said_all = _wording(clause)
        if _FUNCTION.search(clause) and "creatinine" not in clause.lower():
            groups.discard("creatinine")
        for g in groups - _NO_DIRECTION:
            ids = [i for i in shown if g in groups_of(shown[i][0])]
            ids = [i for i in ids if i in cited] or ids
            if not ids:
                continue
            if all(shown[i][1] is None for i in ids):                     # present/absent findings
                if _NEG.search(clause):
                    out.append((ids[0], "opposite"))
                continue
            said = loaded.get(g, said_all)
            if g in loaded and _NEG.search(clause):
                said = "not_" + loaded[g]
            if g == "blood_pressure" and _BP_NOW.search(clause) and said is None:
                said = "up"
            if said is None:
                continue
            verdict = [_CONTRA[said].get(_SIDE[shown[i][1]]) for i in ids if shown[i][1]]
            if verdict and all(verdict):
                out.append((ids[0], "opposite" if "opposite" in verdict else "shifted"))
    return list(dict.fromkeys(out))


def claim_issues(c: dict, shown: dict) -> dict:
    """Everything wrong with one claim. shown: ID -> (feature name, level)."""
    groups = {g for n, _ in shown.values() for g in groups_of(n)}
    cited = [i for i in c["evidence_ids"] if i in shown]
    return {"invalid": [i for i in c["evidence_ids"] if i not in shown], "uncited": not c["evidence_ids"],
            "outside": sorted(_mentions(c["text"], groups) - groups), "direction": direction_issues(c["text"], cited, shown)}


def omitted(claims, shown) -> list[str]:
    cited = {i for c in claims or [] for i in c["evidence_ids"]}
    return [i for i in shown if i not in cited]


def problems(claims, shown: dict, items) -> list[str]:
    """Reasons to reject a draft, written for the LLM (empty list = accepted)."""
    if not claims:
        return ["The answer was not valid JSON with at least one claim."]
    desc, out = dict(items), []
    names = {g: kws[0].strip() for g, _, kws in GROUPS}
    for k, c in enumerate(claims, 1):
        q = claim_issues(c, shown)
        if q["invalid"]:
            out.append(f"Claim {k} cites IDs that do not exist: {', '.join(q['invalid'])[:100]}.")
        if q["uncited"]:
            out.append(f"Claim {k} cites no evidence.")
        if q["outside"]:
            out.append(f"Claim {k} mentions findings that are not in the list: {', '.join(names[g] for g in q['outside'])}.")
        out += [f"Claim {k} describes {i} wrongly; the evidence is: {desc[i]}." for i, _ in q["direction"]]
    miss = omitted(claims, shown)
    if miss:
        out.append("These listed IDs are not cited: " + "; ".join(f"{i} ({desc[i]})" for i in miss) + ".")
    return out


def feedback(errors, shown) -> str:
    return ("Your answer was rejected:\n- " + "\n- ".join(errors) + f"\nThe only valid IDs are {', '.join(shown)}. Keep the "
            "correct claims, fix these points and return the complete corrected JSON.")


def sentence(i, desc) -> dict:
    return {"text": f"The model relied on {desc}.", "evidence_ids": [i], "from_description": True}


def repair(claims, shown, items) -> list[dict]:
    """Last resort: unknown IDs are removed; a claim that is still uncited, mentions something outside the evidence or
    contradicts it is dropped; evidence no longer cited is stated in its own words from the evidence list."""
    out = []
    for c in claims or []:
        q = claim_issues(c, shown)
        ids = [i for i in c["evidence_ids"] if i in shown]
        if ids and not q["outside"] and not q["direction"]:
            c = dict(c, evidence_ids=ids)
            if not claim_issues(c, shown)["direction"]:
                out.append(c)
    miss = set(omitted(out, shown))
    return out + [sentence(i, d) for i, d in items if i in miss]


def check(summary, claims, shown: dict, record_groups: set, cat: str):
    """Text-level metrics (0/1 unless stated) and the IDs the text refers to, by citation or by mention."""
    if claims is None:
        return {"parse_ok": 0.0}, set()
    groups = {g for n, _ in shown.values() for g in groups_of(n)}
    q = [claim_issues(c, shown) for c in claims]
    text = " ".join([summary or ""] + [c["text"] for c in claims])
    men = _mentions(summary or "", groups) | {g for c in claims for g in _mentions(c["text"], groups)}
    kinds = [k for x in q for _, k in x["direction"]] + [k for _, k in direction_issues(summary or "", [], shown)]
    stated = {k for k, rx in RISK.items() if rx.search(text)}
    cited = {i for c in claims for i in c["evidence_ids"]} & set(shown)
    miss = omitted(claims, shown)
    flagged = [bool(x["outside"] or x["direction"]) for x in q]
    return {"parse_ok": 1.0, "n_claims": len(claims), "invalid_citation": float(any(x["invalid"] for x in q)),
            "uncited_claim": float(any(x["uncited"] for x in q)), "unsupported_mention": float(bool(men - groups)),
            "absent_finding": float(bool(men - record_groups)), "direction_error": float(bool(kinds)),
            "direction_opposite": float("opposite" in kinds), "evidence_omitted": float(bool(miss)),
            "coverage_of_shown": 1 - len(miss) / max(len(shown), 1),
            "claims_flagged": float(np.mean(flagged)) if flagged else 0.0,
            "risk_category_error": float(bool(stated) and cat not in stated),
            "claims_from_description": float(np.mean([bool(c.get("from_description")) for c in claims])) if claims else 0.0,
            }, cited | {i for i in shown if set(groups_of(shown[i][0])) & men}
