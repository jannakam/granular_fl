"""Labels (MI vs normal) and the four demographic cohorts (sex x age band, split at 55)."""
import numpy as np

# ------------------------------------------------------------------ cohorts
AGE_SPLIT = 55
COHORTS = ["YM", "OM", "YF", "OF"]                     # index 0..3
COHORT_NAMES = {"YM": "Younger men (<55)", "OM": "Older men (55+)",
                "YF": "Younger women (<55)", "OF": "Older women (55+)"}
N_COHORTS = len(COHORTS)


def cohort_index(sex, age):
    """sex: 0 male / 1 female (PTB-XL coding); age in years -> int array 0..3."""
    sex = np.asarray(sex)
    old = (np.asarray(age) >= AGE_SPLIT).astype(int)
    return np.where(sex == 0, np.where(old, 1, 0), np.where(old, 3, 2))


# ------------------------------------------------------------------ labels
# PTB-XL diagnostic statements (scp_statements.csv). MI superclass:
MI_CODES = {"IMI", "ASMI", "ILMI", "AMI", "ALMI", "INJAS", "LMI", "INJAL",
            "IPLMI", "IPMI", "INJIN", "INJLA", "PMI", "INJIL"}
# Other diagnostic superclasses (ST/T change, conduction disturbance, hypertrophy):
OTHER_DIAG = {
    "NDT", "NST_", "DIG", "LNGQT", "ISC_", "ISCAL", "ISCIN", "ISCIL", "ISCAS",
    "ISCLA", "ANEUR", "EL", "ISCAN", "TAB_", "LAFB", "IRBBB", "1AVB", "IVCD",
    "CRBBB", "CLBBB", "LPFB", "WPW", "ILBBB", "3AVB", "2AVB",
    "LVH", "LAO/LAE", "RVH", "RAO/RAE", "SEHYP"}
MIN_LIKELIHOOD = 50.0


def label_record(scp):
    """1 = MI, 0 = normal, None = excluded.

    MI:     any MI statement with likelihood >= 50
    normal: NORM >= 50 and no MI, ST/T, conduction or hypertrophy statement
    excluded: MI only suspected (likelihood 15 or 35), or other pathology
    """
    mi = max((v for k, v in scp.items() if k in MI_CODES), default=None)
    if mi is not None:
        return 1 if mi >= MIN_LIKELIHOOD else None
    if scp.get("NORM", -1) >= MIN_LIKELIHOOD and not (set(scp) & OTHER_DIAG):
        return 0
    return None


SPLIT_BY_FOLD = {**{f: "train" for f in range(1, 9)}, 9: "val", 10: "test"}  # PTB-XL patient-level folds
