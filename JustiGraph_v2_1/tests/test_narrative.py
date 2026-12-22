"""Hand-labelled sentences for the narrative detector.   python tests/test_narrative.py
The sentences were written for this test. They are not LLM output and give no error rate; for that see 07_review.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from justigraph import narrative as N

SHOWN = {"E1": ("vital_heartrate", "high"), "E2": ("vital_o2sat", "low"), "E3": ("age", "very high"),
         "E4": ("triage_sbp", "typical"), "E5": ("hx_diabetes", None), "E6": ("acuity", "low"),
         "E7": ("lab_creatinine", "very low"), "E8": ("ecg_qrs_axis", "low"), "E9": ("triage_dbp", "high"),
         "E10": ("cc_chest_pain", None), "E11": ("ecg_qtc", "high"), "E12": ("med_statin", None)}
# text, cited IDs, direction problem expected, mention outside the evidence expected
CASES = [
    ("The heart rate is high, which raises the risk.", "E1", 0, 0),
    ("The typical systolic blood pressure does not increase the risk.", "E4", 0, 0),
    ("A typical blood pressure contributes to the low risk of ACS.", "E4", 0, 0),
    ("The high heart rate is offset, so the overall risk is low.", "E1", 0, 0),
    ("High acuity at triage supports a higher risk.", "E6", 0, 0),
    ("This highlights the role of creatinine, which is very low.", "E7", 0, 0),
    ("Low creatinine is associated with an increased probability.", "E7", 0, 0),
    ("High heart rate and low oxygen saturation suggest strain.", "E1 E2", 0, 0),
    ("The patient is tachycardic with reduced oxygen saturation.", "E1 E2", 0, 0),
    ("Advanced age and a history of diabetes increase the likelihood of ACS.", "E3 E5", 0, 0),
    ("The QTc is prolonged.", "E11", 0, 0),
    ("Pulse oximetry shows a low saturation.", "E2", 0, 0),
    ("The heart rate is above normal.", "E1", 0, 0),
    ("The heart rate is not low.", "E1", 0, 0),
    ("Diastolic blood pressure is high and the patient appears hypertensive.", "E9", 0, 0),
    ("The elevated risk is driven by chest pain and statin use.", "E10 E12", 0, 0),
    ("The QRS axis is low relative to the cohort.", "E8", 0, 0),
    ("The intermediate risk reflects typical blood pressure, high heart rate and very low creatinine.", "E4 E1 E7", 0, 0),
    ("The heart rate is low.", "E1", 1, 0),
    ("Bradycardia is present.", "E1", 1, 0),
    ("The heart rate is normal.", "E1", 1, 0),
    ("The heart rate is not elevated.", "E1", 1, 0),
    ("Systolic blood pressure is elevated at triage.", "E4", 1, 0),
    ("Creatinine is elevated, which raises the risk.", "E7", 1, 0),
    ("The patient has no history of diabetes.", "E5", 1, 0),
    ("High heart rate and high oxygen saturation were recorded.", "E1 E2", 1, 0),
    ("The patient is young, which lowers the risk.", "", 0, 0),
    ("Younger age lowers the risk.", "E3", 1, 0),
    ("Oxygen saturation is within normal limits.", "E2", 1, 0),
    ("Troponin is elevated.", "E1", 0, 1),
    ("Statin use points to hyperlipidemia.", "E12", 0, 1),
    ("The patient has a history of hypertension.", "E9", 0, 1),
    ("No troponin result is available yet.", "E1", 0, 1),
    ("Chest pain and prior myocardial infarction support the estimate.", "E10", 0, 1),
    ("Diabetes and heart failure raise the risk.", "E5", 0, 1),
    ("ST elevation is absent.", "E8", 0, 1),
    ("The risk of ACS is low because creatinine is very low.", "E7", 0, 0),
    ("Chest pain is the main complaint.", "E10", 0, 0),
    ("Creatinine is very low, suggesting normal renal function.", "E7", 0, 0),
    ("The heart rate is not in the normal range.", "E1", 0, 0),
]


def test_sentences():
    wrong = []
    for text, ids, d, m in CASES:
        q = N.claim_issues({"text": text, "evidence_ids": ids.split()}, SHOWN)
        if (bool(q["direction"]), bool(q["outside"])) != (bool(d), bool(m)):
            wrong.append((text, q))
    assert not wrong, "\n".join(map(str, wrong))


def test_every_description_passes_its_own_check():
    """The sentences that repair() writes must never be flagged, for any feature and level, alone or in company."""
    names = ("age acuity triage_temperature triage_heartrate triage_resprate triage_o2sat triage_sbp triage_dbp triage_pain "
             "lab_bicarbonate lab_bun lab_ck_mb lab_creatinine lab_d_dimer lab_glucose lab_hemoglobin lab_inr lab_lactate "
             "lab_lipase lab_ntprobnp lab_platelets lab_potassium lab_sodium lab_troponin_t lab_wbc hist_troponin_t hist_bun "
             "vital_dbp vital_heartrate vital_o2sat vital_sbp ecg_hr ecg_pr ecg_qrs ecg_qt ecg_qtc ecg_p_axis ecg_qrs_axis "
             "ecg_t_axis").split()
    binary = ("sex_male arrival_ambulance arrival_walk_in arrival_helicopter arrival_other arrival_unknown cc_chest_pain cc_dyspnoea "
              "cc_diaphoresis cc_syncope cc_palpitations cc_epigastric cc_jaw_arm cc_nausea hx_hypertension hx_diabetes "
              "hx_dyslipidaemia hx_prior_mi hx_cad hx_prior_pci_cabg hx_heart_failure hx_atrial_fib hx_ckd hx_stroke_tia hx_pad "
              "hx_smoking med_antiplatelet med_anticoagulant med_statin med_beta_blocker med_nitrate med_acei_arb med_insulin "
              "med_oral_antidiabetic medrecon_done ecg_ste ecg_std ecg_lbbb_paced").split()
    for lv in N.LEVELS:
        shown, items = {}, []
        for k, n in enumerate(names + binary):
            b = n in binary
            shown[f"E{k}"] = (n, None if b else lv)
            items.append((f"E{k}", f"{N.feature_label(n)}: " + ("present" if b else f"about 1.23 ({lv} relative to this cohort)")))
        for i, d in items:
            q = N.claim_issues(N.sentence(i, d), {i: shown[i]})
            assert not any(q.values()), (d, q)
        assert not N.problems(N.repair(None, shown, items), shown, items)


def test_repair_fixes_everything():
    items = [(i, f"{N.feature_label(n)}: " + (f"about 1 ({lv} relative to this cohort)" if lv else "present"))
             for i, (n, lv) in SHOWN.items()]
    claims = [{"text": t, "evidence_ids": i.split() + ["E99"] * (k % 3 == 0)} for k, (t, i, _, _) in enumerate(CASES)]
    assert N.problems(claims, SHOWN, items)
    fixed = N.repair(claims, SHOWN, items)
    assert not N.problems(fixed, SHOWN, items)
    m, ref = N.check(None, fixed, SHOWN, set(), "low")
    assert m["coverage_of_shown"] == 1 and ref == set(SHOWN) and not m["direction_error"] and not m["unsupported_mention"]


def test_ids():
    assert N.norm_ids(["[E1]", "e2: acuity", "age"]) == ["E1", "E2", "age"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    old = [N.check_v2(None, [{"text": t, "evidence_ids": i.split()}], SHOWN, set(), "")[0] for t, i, _, _ in CASES]
    print("version-2 detector on the same sentences: direction wrong in "
          f"{sum(bool(o['direction_error']) != bool(c[2]) for o, c in zip(old, CASES))}, mention wrong in "
          f"{sum(bool(o['unsupported_mention']) != bool(c[3]) for o, c in zip(old, CASES))} of {len(CASES)}")
