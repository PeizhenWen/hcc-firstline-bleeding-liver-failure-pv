#!/usr/bin/env python3
"""
Stage 1 — Complete 6-Axis De-Confounded Pharmacovigilance, Weibull TTO,
Concomitant DDI, 32-Specification Multiverse, and Pivotal Phase III RCT
External Calibration Pipeline for Study.

100% deterministic from frozen real public raw data in _WORK/01_raw_data/.
ZERO mock/fabricated values. Strictly excludes MedDRA Medication Errors SMQ/HLT
in the primary cohort (integrity_guard vs Study).
"""
from __future__ import annotations

import gzip
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
PRI = RAW / "primary"
VAL = RAW / "validation"
RES = ROOT / "_WORK/03_results"
TAB = ROOT / "_WORK/05_tables"
for d in (RES, TAB):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Pre-Specified Drug Dictionaries, MedDRA PT/SMQ Sets, and 30 Negative Controls
# ---------------------------------------------------------------------------
HCC_DRUG_KEYS = {
    "atezolizumab": ("atezolizumab", "tecentriq"),
    "bevacizumab": ("bevacizumab", "avastin", "mvasi", "zirabev", "alymsys", "vegzelma", "abevmy", "oyavas"),
    "durvalumab": ("durvalumab", "imfinzi"),
    "tremelimumab": ("tremelimumab", "imjudo"),
    "nivolumab": ("nivolumab", "opdivo"),
    "ipilimumab": ("ipilimumab", "yervoy"),
    "lenvatinib": ("lenvatinib", "lenvima"),
    "sorafenib": ("sorafenib", "nexavar"),
    "cabozantinib": ("cabozantinib", "cabometyx", "cometriq"),
    "regorafenib": ("regorafenib", "stivarga"),
    "tislelizumab": ("tislelizumab", "tevimbra"),
    "pembrolizumab": ("pembrolizumab", "keytruda"),
    "ramucirumab": ("ramucirumab", "cyramza"),
    "camrelizumab": ("camrelizumab",),
    "sintilimab": ("sintilimab",),
    "apatinib": ("apatinib", "rivoceranib"),
}

CORE_REGIMENS = [
    "Atezo+Bev",
    "Durva+Treme",
    "Nivo+Ipi",
    "Lenvatinib",
    "Sorafenib",
    "Cabozantinib",
    "Regorafenib",
    "Tislelizumab",
]

# Strict MedDRA Medication Errors SMQ/HLT exclusion regex (integrity_guard vs Study)
MEDERR_SMQ_RE = re.compile(
    r"medication error|drug administration error|product administration error|"
    r"prescribing error|product prescribing error|dispensing error|product dispensing error|"
    r"preparation error|product preparation error|monitoring error|"
    r"wrong drug|wrong dose|wrong technique|wrong schedule|wrong product|wrong route|wrong strength|wrong patient|"
    r"incorrect dose|incorrect product|incorrect route|inappropriate schedule|"
    r"dose omission|omission issue|underdose|overdose|product confusion|drug name confusion|"
    r"off label use|suspected off label use|unapproved indication|"
    r"intentional product use issue|intentional product misuse|product use issue|"
    r"expired product|counterfeit|intercepted medication|circumstance or information capable of leading to medication error|"
    r"extra dose administered|booster dose missed|product storage error|device use error",
    re.I,
)

PROGRESSION_PTS = {
    "malignant neoplasm progression",
    "disease progression",
    "hepatocellular carcinoma",
    "neoplasm progression",
    "metastasis",
    "metastases to lung",
    "metastases to liver",
    "metastases to bone",
    "hepatic cancer metastatic",
}

# Pre-specified MedDRA PT definitions (lowercased exact match) separating the clinical safety axes
OUTCOME_PTS = {
    "GI_VARICEAL_BLEED": {
        "gastrointestinal haemorrhage",
        "oesophageal varices haemorrhage",
        "upper gastrointestinal haemorrhage",
        "lower gastrointestinal haemorrhage",
        "haematemesis",
        "melaena",
        "haematochezia",
        "gastric haemorrhage",
        "gastric ulcer haemorrhage",
        "gastric varices haemorrhage",
        "duodenal ulcer haemorrhage",
        "rectal haemorrhage",
        "oesophageal haemorrhage",
        "intestinal haemorrhage",
        "large intestinal haemorrhage",
        "small intestinal haemorrhage",
        "bleeding varicose vein",
        "gastrointestinal ulcer haemorrhage",
        "peptic ulcer haemorrhage",
        "enterocolitis haemorrhagic",
        "oesophageal ulcer haemorrhage",
        "gastritis haemorrhagic",
        "gastrointestinal angiodysplasia haemorrhage",
        "diverticulum intestinal haemorrhagic",
        "anal haemorrhage",
        "varices oesophageal haemorrhage",
        "mallory-weiss syndrome",
    },
    "VARICEAL_BLEED": {
        "oesophageal varices haemorrhage",
        "gastric varices haemorrhage",
        "bleeding varicose vein",
        "varices oesophageal haemorrhage",
    },
    "GI_PERFORATION": {
        "gastrointestinal perforation",
        "intestinal perforation",
        "duodenal perforation",
        "large intestine perforation",
        "gastric perforation",
        "small intestinal perforation",
        "ileal perforation",
        "colonic perforation",
        "rectal perforation",
        "gastric ulcer perforation",
        "duodenal ulcer perforation",
        "peptic ulcer perforation",
        "oesophageal perforation",
        "diverticular perforation",
    },
    "ANY_MAJOR_BLEED": {
        "gastrointestinal haemorrhage",
        "oesophageal varices haemorrhage",
        "upper gastrointestinal haemorrhage",
        "lower gastrointestinal haemorrhage",
        "haematemesis",
        "melaena",
        "haematochezia",
        "gastric haemorrhage",
        "gastric ulcer haemorrhage",
        "gastric varices haemorrhage",
        "duodenal ulcer haemorrhage",
        "rectal haemorrhage",
        "oesophageal haemorrhage",
        "intestinal haemorrhage",
        "large intestinal haemorrhage",
        "small intestinal haemorrhage",
        "bleeding varicose vein",
        "gastrointestinal ulcer haemorrhage",
        "peptic ulcer haemorrhage",
        "enterocolitis haemorrhagic",
        "tumour haemorrhage",
        "cerebral haemorrhage",
        "haemorrhage intracranial",
        "subarachnoid haemorrhage",
        "intracranial tumour haemorrhage",
        "hepatic haemorrhage",
        "intra-abdominal haemorrhage",
        "peritoneal haemorrhage",
        "pulmonary haemorrhage",
        "haemoptysis",
        "shock haemorrhagic",
        "internal haemorrhage",
        "haemorrhage",
    },
    "IMH_CHOLANGITIS": {
        "immune-mediated hepatitis",
        "immune-mediated hepatic disorder",
        "autoimmune hepatitis",
        "immune-mediated cholangitis",
        "hepatitis",
        "hepatitis acute",
        "hepatitis fulminant",
        "hepatitis toxic",
        "drug-induced liver injury",
        "hepatotoxicity",
        "liver injury",
        "hepatocellular injury",
        "mixed liver injury",
        "cholestatic liver injury",
        "cholangitis",
        "cholangitis acute",
        "cholangitis sclerosing",
        "cholangitis autoimmune",
        "hepatic necrosis",
        "hepatitis cholestatic",
    },
    "IMH_NARROW": {
        "immune-mediated hepatitis",
        "immune-mediated hepatic disorder",
        "autoimmune hepatitis",
        "immune-mediated cholangitis",
        "cholangitis sclerosing",
        "cholangitis autoimmune",
    },
    "OVH_PT": {"oesophageal varices haemorrhage"},
    "UGH_PT": {"upper gastrointestinal haemorrhage"},
    "IMH_EXPLICIT": {"immune-mediated hepatitis"},
    "HE_PT": {"hepatic encephalopathy"},
    "IRAE_MYOCARDITIS": {
        "myocarditis",
        "immune-mediated myocarditis",
        "autoimmune myocarditis",
        "fulminant myocarditis",
    },
    "IRAE_MYOSITIS": {
        "myositis",
        "immune-mediated myositis",
        "polymyositis",
        "rhabdomyolysis",
    },
    "IRAE_MYASTHENIA": {
        "myasthenia gravis",
        "immune-mediated myasthenia gravis",
        "myasthenic syndrome",
        "myasthenia gravis crisis",
    },
    "CIRRHOTIC_DECOMP_FAIL": {
        "hepatic failure",
        "acute hepatic failure",
        "chronic hepatic failure",
        "acute on chronic liver failure",
        "subacute hepatic failure",
        "hepatic encephalopathy",
        "hyperammonaemic encephalopathy",
        "hyperammonaemia",
        "blood ammonia increased",
        "hepatic coma",
        "coma hepatic",
        "ascites",
        "haemorrhagic ascites",
        "malignant ascites",
        "hepatorenal syndrome",
        "hepatorenal failure",
        "portal hypertension",
        "hepatic cirrhosis",
        "spontaneous bacterial peritonitis",
    },
    "HEPATIC_ENCEPH": {
        "hepatic encephalopathy",
        "hyperammonaemic encephalopathy",
        "hyperammonaemia",
        "blood ammonia increased",
        "hepatic coma",
        "coma hepatic",
    },
    "HEPATIC_FAILURE": {
        "hepatic failure",
        "acute hepatic failure",
        "chronic hepatic failure",
        "acute on chronic liver failure",
        "subacute hepatic failure",
        "hepatorenal syndrome",
        "hepatorenal failure",
    },
    "IRAE_TRIAD": {
        "myocarditis",
        "immune-mediated myocarditis",
        "autoimmune myocarditis",
        "fulminant myocarditis",
        "myositis",
        "immune-mediated myositis",
        "polymyositis",
        "rhabdomyolysis",
        "myasthenia gravis",
        "immune-mediated myasthenia gravis",
        "myasthenic syndrome",
        "myasthenia gravis crisis",
    },
    "PNEUMONITIS_ILD": {
        "interstitial lung disease",
        "pneumonitis",
        "immune-mediated lung disease",
        "immune-mediated pneumonitis",
        "organising pneumonia",
    },
    "IM_COLITIS": {
        "colitis",
        "immune-mediated enterocolitis",
        "immune-mediated colitis",
        "enterocolitis",
        "colitis ulcerative",
        "autoimmune colitis",
    },
    "PROTEINURIA_NEPHROTIC": {
        "proteinuria",
        "nephrotic syndrome",
        "albuminuria",
        "urine protein/creatinine ratio increased",
        "glomerulonephritis",
        "thrombotic microangiopathy",
    },
    "THROMBOEMBOLISM": {
        "pulmonary embolism",
        "deep vein thrombosis",
        "portal vein thrombosis",
        "cerebral infarction",
        "ischaemic stroke",
        "myocardial infarction",
        "acute myocardial infarction",
        "thrombosis",
        "arterial thrombosis",
        "venous thrombosis",
        "mesenteric vein thrombosis",
        "embolism",
        "cerebrovascular accident",
    },
}

NEGATIVE_CONTROL_PTS_30 = [
    "Cholelithiasis",
    "Nephrolithiasis",
    "Toothache",
    "Cataract",
    "Deafness",
    "Renal cyst",
    "Rib fracture",
    "Skin abrasion",
    "Tooth disorder",
    "Osteoarthritis",
    "Hernia",
    "Skin laceration",
    "Spinal osteoarthritis",
    "Thermal burn",
    "Road traffic accident",
    "Large intestine polyp",
    "Tooth loss",
    "Benign prostatic hyperplasia",
    "Glaucoma",
    "Umbilical hernia",
    "Inguinal hernia",
    "Diverticulum intestinal",
    "Hydrocele",
    "Intervertebral disc protrusion",
    "Ligament sprain",
    "Hiatus hernia",
    "Abdominal hernia",
    "Dental caries",
    "Dermal cyst",
    "Synovial cyst",
]

CONCOM_PATS = {
    "anticoagulant": re.compile(
        r"\b(warfarin|apixaban|rivaroxaban|edoxaban|dabigatran|enoxaparin|heparin|dalteparin|"
        r"tinzaparin|fondaparinux|eliquis|xarelto|lixiana|pradaxa|coumadin|lovenox|clexane|danaparoid)\b", re.I
    ),
    "antiplatelet": re.compile(
        r"\b(aspirin|acetylsalicylic|clopidogrel|prasugrel|ticagrelor|cilostazol|dipyridamole|"
        r"plavix|brilinta|effient|bayaspirin|ticlopidine)\b", re.I
    ),
    "nsaid": re.compile(
        r"\b(ibuprofen|naproxen|diclofenac|celecoxib|meloxicam|loxoprofen|etoricoxib|indomethacin|"
        r"ketorolac|piroxicam|ketoprofen|mefenamic|flurbiprofen|sulindac|loxonin|voltaren|celebrex|etodolac)\b", re.I
    ),
    "ppi": re.compile(
        r"\b(omeprazole|esomeprazole|lansoprazole|pantoprazole|rabeprazole|vonoprazan|dexlansoprazole|"
        r"nexium|prilosec|prevacid|protonix|takecab|pariet|takepron)\b", re.I
    ),
    "nsbb": re.compile(r"\b(propranolol|carvedilol|nadolol|inderal|coreg|artist)\b", re.I),
    "he_proxy": re.compile(
        r"\b(rifaximin|lactulose|lactitol|xifaxan|rifxima|monilac|aminoleban|livact|branched.?chain|ornithine)\b", re.I
    ),
    "ascites_proxy": re.compile(
        r"\b(spironolactone|furosemide|tolvaptan|torsemide|azosemide|aldactone|lasix|samsca|human albumin|albumin human)\b", re.I
    ),
    "steroid": re.compile(
        r"\b(prednisolone|prednisone|methylprednisolone|dexamethasone|hydrocortisone|betamethasone|solu-medrol|decadron)\b", re.I
    ),
}

EUROPE_UK = {
    "FR", "DE", "IT", "GB", "UK", "ES", "EU", "NL", "BE", "SE", "CH", "AT", "PL", "PT", "DK",
    "NO", "FI", "IE", "GR", "CZ", "HU", "RO", "BG", "HR", "SK", "SI", "LT", "LV", "EE", "LU", "CY", "MT",
}
EAST_ASIA_NON_JP = {"CN", "TW", "KR", "HK", "SG", "MO"}

# ---------------------------------------------------------------------------
# 2. Core Statistical Helpers
# ---------------------------------------------------------------------------
def parse_ymd8(val):
    if not val:
        return None
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        try:
            dt = datetime(int(s[:4]), int(s[4:6]), int(s[6:8]))
            if 1995 <= dt.year <= 2026:
                return dt
        except ValueError:
            return None
    return None


def parse_age_years(age, unit):
    if age is None or str(age).strip() == "":
        return np.nan
    try:
        v = float(age)
    except ValueError:
        return np.nan
    u = str(unit or "801").strip()
    if u == "800":  # decade
        v *= 10.0
    elif u == "801":  # year
        pass
    elif u == "802":  # month
        v /= 12.0
    elif u == "803":  # week
        v /= 52.1775
    elif u == "804":  # day
        v /= 365.25
    elif u == "805":  # hour
        v /= 8766.0
    if 0.0 <= v <= 115.0:
        return v
    return np.nan


def calc_2x2(a: int, b: int, c: int, d: int) -> dict:
    a, b, c, d = int(a), int(b), int(c), int(d)
    # Haldane-Anscombe +0.5 continuity correction only when a zero cell occurs
    if min(a, b, c, d) == 0:
        a_c, b_c, c_c, d_c = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        a_c, b_c, c_c, d_c = float(a), float(b), float(c), float(d)
    ror = (a_c * d_c) / (b_c * c_c)
    log_ror = math.log(ror)
    se = math.sqrt(1.0 / a_c + 1.0 / b_c + 1.0 / c_c + 1.0 / d_c)
    ci_lo = math.exp(log_ror - 1.96 * se)
    ci_hi = math.exp(log_ror + 1.96 * se)

    # Exact Fisher when small expected cell, else chi2 / Wald
    if min(a, b, c, d) < 10:
        _, p_raw = stats.fisher_exact([[a, b], [c, d]])
    else:
        _, p_raw, _, _ = stats.chi2_contingency([[a, b], [c, d]], correction=False)

    p1 = a_c / (a_c + b_c)
    p0 = c_c / (c_c + d_c)
    prr = p1 / p0

    # Bayesian BCPNN IC / IC025
    n_tot = a + b + c + d
    exp_cnt = ((a + b) * (a + c)) / n_tot if n_tot > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_cnt + 0.5))
    ic_var = (1.0 / (a + 0.5) + 1.0 / (exp_cnt + 0.5)) / (math.log(2.0) ** 2)
    ic025 = ic - 1.96 * math.sqrt(ic_var)
    ic975 = ic + 1.96 * math.sqrt(ic_var)

    return {
        "a": a, "b": b, "c": c, "d": d,
        "n_exp": a + b, "n_comp": c + d,
        "rate_exp_pct": round(100.0 * a / (a + b), 2) if (a + b) > 0 else 0.0,
        "rate_comp_pct": round(100.0 * c / (c + d), 2) if (c + d) > 0 else 0.0,
        "ror": round(ror, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "log_ror": round(log_ror, 5),
        "se": round(se, 5),
        "prr": round(prr, 4),
        "ic": round(ic, 3),
        "ic025": round(ic025, 3),
        "ic975": round(ic975, 3),
        "p_raw": float(p_raw),
    }


def fit_empirical_null(neg_stats: list[dict], inits: list | None = None) -> dict:
    """Exact Unbiased Conditional Binomial Random-Effects Empirical Null (41-pt GH quadrature)."""
    nz = [x for x in neg_stats if (x["a"] + x["c"]) >= 1]
    n_nz = len(nz)
    if n_nz < 3:
        return {
            "n_total_neg_pts": len(neg_stats),
            "n_nonzero_neg_pts": n_nz,
            "total_neg_events_exp": int(sum(x["a"] for x in nz)),
            "total_neg_events_comp": int(sum(x["c"] for x in nz)),
            "mu_null": 0.0, "sigma_null": 0.0, "tau2_null": 0.0,
            "method": "Conditional_Binomial_GH41_Insufficient_NZ",
        }
    a_arr = np.array([x["a"] for x in nz], dtype=float)
    m_arr = np.array([x["a"] + x["c"] for x in nz], dtype=float)
    n1 = float(nz[0]["n_exp"])
    n0 = float(nz[0]["n_comp"])
    offset = math.log(max(n1, 1.0) / max(n0, 1.0))

    gh_x, gh_w = np.polynomial.hermite.hermgauss(41)
    log_gh_w = np.log(gh_w) - 0.5 * math.log(math.pi)
    sqrt2_x = math.sqrt(2.0) * gh_x
    log_comb = special.gammaln(m_arr + 1.0) - special.gammaln(a_arr + 1.0) - special.gammaln(m_arr - a_arr + 1.0)

    def neg_loglik(params):
        mu, log_sig = params
        sig = math.exp(np.clip(log_sig, -8.0, 1.0))
        theta = mu + sig * sqrt2_x[None, :]
        eta = np.clip(offset + theta, -30.0, 30.0)
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)
        ll_kq = log_comb[:, None] + a_arr[:, None] * log_p + (m_arr - a_arr)[:, None] * log_1mp + log_gh_w[None, :]
        ll_k = special.logsumexp(ll_kq, axis=1)
        neg_log_prior = 0.5 * (mu / 1.0) ** 2 + 0.5 * (sig / 0.35) ** 2
        return float(-np.sum(ll_k) + neg_log_prior)

    best = None
    if inits is None:
        inits = [(0.0, -2.5), (0.0, -1.2), (0.2, -1.5), (-0.2, -1.5)]
    for init in inits:
        res = optimize.minimize(neg_loglik, x0=init, method="L-BFGS-B", bounds=[(-3.0, 3.0), (-7.0, 0.7)])
        if best is None or res.fun < best.fun:
            best = res

    mu_hat = float(best.x[0])
    sig_hat = float(math.exp(best.x[1]))
    if sig_hat < 1e-3:
        sig_hat = 0.0
    tot_a = float(np.sum(a_arr))
    tot_c = float(np.sum(m_arr - a_arr))
    pooled_rr = ((tot_a + 0.5) / n1) / ((tot_c + 0.5) / n0)
    return {
        "n_total_neg_pts": len(neg_stats),
        "n_nonzero_neg_pts": int(n_nz),
        "total_neg_events_exp": int(tot_a),
        "total_neg_events_comp": int(tot_c),
        "pooled_neg_rr": round(float(pooled_rr), 3),
        "mu_null": round(mu_hat, 5),
        "sigma_null": round(sig_hat, 5),
        "tau2_null": round(sig_hat ** 2, 6),
        "method": "Conditional_Binomial_RandomEffects_GH41",
    }


def add_null_bootstrap(neg_stats: list[dict], null_fit: dict, n_boot: int = 200, seed: int = 2026) -> dict:
    """Resample negative-control preferred terms and carry uncertainty in the null mean."""
    out = dict(null_fit)
    out["n_boot"] = 0
    out["calibration_applied"] = False
    out["mu_boot_se"] = None
    if out.get("n_nonzero_neg_pts", 0) < 5 or not neg_stats:
        out["calibration_note"] = "Negative-control sample too small for a location shift."
        return out
    rng = np.random.default_rng(seed)
    start = (float(out["mu_null"]), math.log(max(float(out["sigma_null"]), 1e-3)))
    mus = []
    n = len(neg_stats)
    for _ in range(n_boot):
        sample = [neg_stats[i] for i in rng.integers(0, n, n)]
        fit = fit_empirical_null(sample, inits=[start])
        mus.append(float(fit["mu_null"]))
    mus_a = np.asarray(mus, dtype=float)
    lo = float(np.percentile(mus_a, 2.5))
    hi = float(np.percentile(mus_a, 97.5))
    sparse = int(out.get("total_neg_events_exp") or 0) < 15 or int(out.get("total_neg_events_comp") or 0) < 15
    excludes_zero = (lo > 0.0) or (hi < 0.0)
    out.update({
        "n_boot": int(n_boot),
        "mu_boot_mean": round(float(np.mean(mus_a)), 5),
        "mu_boot_se": round(float(np.std(mus_a, ddof=1)), 5),
        "mu_boot_lo": round(lo, 5),
        "mu_boot_hi": round(hi, 5),
        "calibration_applied": bool(excludes_zero and not sparse),
    })
    if out["calibration_applied"]:
        out["calibration_note"] = "Location shift applied. The bootstrap interval for the negative-control mean excluded zero and both arms had at least 15 control events."
    elif sparse:
        out["calibration_note"] = "Location shift not applied. Fewer than 15 negative-control events in one arm."
    else:
        out["calibration_note"] = "Location shift not applied. The bootstrap interval for the negative-control mean included zero."
    return out


def apply_calibration(st: dict, null_p: dict) -> dict:
    # Naive point calibration is stored for audit. Primary calibrated estimates move only when the null is identified.
    se_naive = math.sqrt(st["se"] ** 2 + null_p.get("tau2_null", 0.0))
    log_naive = st["log_ror"] - null_p.get("mu_null", 0.0)
    st["ror_cal_naive"] = round(math.exp(log_naive), 4)
    st["p_cal_naive"] = float(2.0 * stats.norm.sf(abs(log_naive / se_naive))) if se_naive > 0 else None
    applied = bool(null_p.get("calibration_applied"))
    mu0 = null_p["mu_null"] if applied else 0.0
    tau2 = null_p.get("tau2_null", 0.0) if applied else 0.0
    se_mu = float(null_p.get("mu_boot_se") or 0.0) if applied else 0.0
    se_cal = math.sqrt(st["se"] ** 2 + tau2 + se_mu ** 2)
    log_cal = st["log_ror"] - mu0
    z_cal = log_cal / se_cal if se_cal > 0 else 0.0
    p_cal = float(2.0 * stats.norm.sf(abs(z_cal)))
    st["calibration_applied"] = applied
    st["ror_cal"] = round(math.exp(log_cal), 4)
    st["ci_lo_cal"] = round(math.exp(log_cal - 1.96 * se_cal), 4)
    st["ci_hi_cal"] = round(math.exp(log_cal + 1.96 * se_cal), 4)
    st["p_cal"] = p_cal
    return st


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for r in range(n - 1, -1, -1):
        idx = order[r]
        prev = min(prev, pvals[idx] * n / (r + 1))
        q[idx] = min(1.0, prev)
    return [float(x) for x in q]


def e_value_from_or(or_val: float, ci_lo: float, ci_hi: float, max_prev_pct: float) -> dict:
    """VanderWeele & Ding (2017) E-value; uses sqrt(OR) whenever prevalence > 15%."""
    if not np.isfinite(or_val) or or_val <= 0:
        return {"e_point": None, "e_ci": None, "formula": "NA"}
    rare = max_prev_pct <= 15.0
    if or_val < 1.0:
        est = 1.0 / or_val
        bnd = 1.0 / ci_hi if ci_hi < 1.0 else 1.0
    else:
        est = or_val
        bnd = ci_lo if ci_lo > 1.0 else 1.0

    def _ev(rr):
        return 1.0 if rr <= 1.0 else rr + math.sqrt(rr * (rr - 1.0))

    rr_est = est if rare else math.sqrt(est)
    rr_bnd = bnd if rare else math.sqrt(bnd)
    return {
        "e_point": round(_ev(rr_est), 2),
        "e_ci": round(_ev(rr_bnd), 2),
        "formula": "OR_direct_rare" if rare else "sqrt_OR_common",
        "max_prevalence_pct": round(float(max_prev_pct), 2),
    }


def _firth_logit(y, X, maxiter=60, tol=1e-8):
    """Jeffreys-prior Firth logistic regression. Returns beta, SE, converged."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n <= p + 2:
        return None
    beta = np.zeros(p)
    conv = False
    for _ in range(maxiter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pi * (1.0 - pi), 1e-12, None)
        xw = X * w[:, None]
        fisher = X.T @ xw
        iinv = np.linalg.pinv(fisher, rcond=1e-10)
        h = np.clip(np.sum((X @ iinv) * xw, axis=1), 0.0, 1.0)
        score = X.T @ (y - pi + h * (0.5 - pi))
        delta = iinv @ score
        base = float(score @ score)
        step = 1.0
        accepted = False
        for _halve in range(10):
            beta_try = beta + step * delta
            eta_t = np.clip(X @ beta_try, -30.0, 30.0)
            pi_t = 1.0 / (1.0 + np.exp(-eta_t))
            w_t = np.clip(pi_t * (1.0 - pi_t), 1e-12, None)
            xw_t = X * w_t[:, None]
            iinv_t = np.linalg.pinv(X.T @ xw_t, rcond=1e-10)
            h_t = np.clip(np.sum((X @ iinv_t) * xw_t, axis=1), 0.0, 1.0)
            score_t = X.T @ (y - pi_t + h_t * (0.5 - pi_t))
            if float(score_t @ score_t) <= base * (1.0 + 1e-8):
                beta = beta_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            beta = beta + delta
            step = 1.0
        if float(np.max(np.abs(delta))) * step < tol:
            conv = True
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    pi = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(pi * (1.0 - pi), 1e-12, None)
    iinv = np.linalg.pinv(X.T @ (X * w[:, None]), rcond=1e-10)
    se = np.sqrt(np.clip(np.diag(iinv), 0.0, None))
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(se)):
        return None
    return beta, se, conv


def _firth_exposure_or(y, frame: pd.DataFrame, exp_col: str) -> dict | None:
    if exp_col not in frame.columns:
        return None
    keep = [exp_col] + [c for c in frame.columns if c != exp_col and float(frame[c].std()) > 1e-4 and float(frame[c].sum()) >= 5]
    X = sm.add_constant(frame[keep].astype(float), has_constant="add")
    arr = np.asarray(X, dtype=float)
    names = list(X.columns)
    retained = []
    for i, name in enumerate(names):
        trial = retained + [i]
        if np.linalg.matrix_rank(arr[:, trial], tol=1e-7) > len(retained):
            retained.append(i)
    if not retained:
        return None
    names = [names[i] for i in retained]
    arr = arr[:, retained]
    if exp_col not in names:
        return None
    fitted = _firth_logit(y, arr)
    if fitted is None:
        return None
    beta, se, conv = fitted
    j = names.index(exp_col)
    b = float(beta[j])
    s = float(se[j])
    stable = bool(conv and np.isfinite(b) and np.isfinite(s) and 0 < s < 5.0)
    if not stable:
        return {
            "aOR": None, "ci_lo": None, "ci_hi": None, "p": None,
            "converged": False, "method": "Firth", "n_covariates": int(len(names) - 1),
        }
    return {
        "aOR": round(math.exp(b), 4),
        "ci_lo": round(math.exp(b - 1.96 * s), 4),
        "ci_hi": round(math.exp(b + 1.96 * s), 4),
        "p": float(2.0 * stats.norm.sf(abs(b / s))),
        "converged": True,
        "method": "Firth",
        "n_covariates": int(len(names) - 1),
    }


def _design_matrix(d: pd.DataFrame, exp_col: str, full: bool, include_year: bool) -> pd.DataFrame:
    if full:
        cols = [exp_col, "is_hcp", "c_anticoag", "c_antiplat", "c_nsaid", "c_ppi", "c_nsbb", "c_cirrhosis_proxy"]
        cat_cols = [("age_cat", "65_74"), ("sex_cat", "M"), ("region_cat", "Japan")]
    else:
        cols = [exp_col, "is_hcp", "c_anticoag", "c_nsbb", "c_cirrhosis_proxy"]
        cat_cols = [("age_cat", "65_74"), ("sex_cat", "M")]
    parts = [d[cols].astype(float)]
    for cat_col, base_val in cat_cols:
        dum = pd.get_dummies(d[cat_col], prefix=cat_col, dtype=float)
        base_col = f"{cat_col}_{base_val}"
        if base_col in dum.columns:
            dum = dum.drop(columns=[base_col])
        elif dum.shape[1] > 0:
            dum = dum.iloc[:, 1:]
        parts.append(dum)
    if full and include_year and d["era_cat"].nunique() > 1:
        dum_y = pd.get_dummies(d["era_cat"], prefix="era", dtype=float)
        ref_era = f"era_{d['era_cat'].value_counts().index[0]}"
        if ref_era in dum_y.columns and dum_y.shape[1] > 1:
            dum_y = dum_y.drop(columns=[ref_era])
        parts.append(dum_y)
    return pd.concat(parts, axis=1)


def fit_adjusted_logit(sub_df: pd.DataFrame, outcome_col: str, exp_col: str = "is_exp", include_year: bool = True) -> dict:
    """Firth logistic odds ratio adjusted for age, sex, region, reporter, era, and concomitant medicines."""
    d = sub_df.copy()
    y = d[outcome_col].astype(float).values
    empty = {"aOR": None, "ci_lo": None, "ci_hi": None, "p": None, "converged": False, "method": "Firth"}
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return empty
    full = _firth_exposure_or(y, _design_matrix(d, exp_col, full=True, include_year=include_year), exp_col)
    if full and full.get("converged"):
        full.update({"reduced_fallback": False, "n_model": int(len(y)), "n_events": int(y.sum())})
        return full
    reduced = _firth_exposure_or(y, _design_matrix(d, exp_col, full=False, include_year=False), exp_col)
    if reduced and reduced.get("converged"):
        reduced.update({
            "reduced_fallback": True,
            "covariate_set": "age_sex_reporter_anticoagulant_nsbb_cirrhosis_proxy",
            "n_model": int(len(y)),
            "n_events": int(y.sum()),
        })
        return reduced
    return empty


def fit_weibull_tto(arr_in, n_boot: int = 300, seed: int = 2026) -> dict:
    """2-parameter Weibull MLE with bootstrap 95% CI on strictly positive TTO (1..1095 days)."""
    arr = np.asarray(arr_in, dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= 1.0) & (arr <= 1095.0)]
    n = len(arr)
    if n < 15:
        return {
            "n": int(n),
            "median_days": round(float(np.median(arr)), 1) if n > 0 else None,
            "iqr_lo": round(float(np.percentile(arr, 25)), 1) if n > 0 else None,
            "iqr_hi": round(float(np.percentile(arr, 75)), 1) if n > 0 else None,
            "mean_days": round(float(np.mean(arr)), 1) if n > 0 else None,
            "pct_le30": round(100.0 * float(np.mean(arr <= 30)), 1) if n > 0 else None,
            "pct_le90": round(100.0 * float(np.mean(arr <= 90)), 1) if n > 0 else None,
            "pct_91_180": round(100.0 * float(np.mean((arr > 90) & (arr <= 180))), 1) if n > 0 else None,
            "pct_gt180": round(100.0 * float(np.mean(arr > 180)), 1) if n > 0 else None,
            "beta": None, "beta_lo": None, "beta_hi": None, "eta_days": None,
            "failure_type": "Insufficient N (<15)",
        }
    beta, _, eta = stats.weibull_min.fit(arr, floc=0)
    rng = np.random.default_rng(seed)
    betas = []
    for _ in range(n_boot):
        samp = rng.choice(arr, size=n, replace=True)
        try:
            b_i, _, _ = stats.weibull_min.fit(samp, floc=0)
            if 0.05 < b_i < 20.0:
                betas.append(b_i)
        except Exception:
            pass
    b_lo = float(np.percentile(betas, 2.5)) if len(betas) >= 30 else np.nan
    b_hi = float(np.percentile(betas, 97.5)) if len(betas) >= 30 else np.nan
    if np.isfinite(b_hi) and b_hi < 1.0:
        ftype = "Decreasing onset density"
    elif np.isfinite(b_lo) and b_lo > 1.0:
        ftype = "Increasing onset density"
    else:
        ftype = "Approximately constant onset density"
    return {
        "n": int(n),
        "median_days": round(float(np.median(arr)), 1),
        "iqr_lo": round(float(np.percentile(arr, 25)), 1),
        "iqr_hi": round(float(np.percentile(arr, 75)), 1),
        "mean_days": round(float(np.mean(arr)), 1),
        "pct_le30": round(100.0 * float(np.mean(arr <= 30)), 1),
        "pct_le90": round(100.0 * float(np.mean(arr <= 90)), 1),
        "pct_91_180": round(100.0 * float(np.mean((arr > 90) & (arr <= 180))), 1),
        "pct_gt180": round(100.0 * float(np.mean(arr > 180)), 1),
        "beta": round(float(beta), 3),
        "beta_lo": round(b_lo, 3) if np.isfinite(b_lo) else None,
        "beta_hi": round(b_hi, 3) if np.isfinite(b_hi) else None,
        "eta_days": round(float(eta), 1),
        "failure_type": ftype,
    }


def compute_omega_ddi(df_scope: pd.DataFrame, d1_col: str, d2_col: str, y_col: str) -> dict:
    """Norén et al. (Stat Med 2008) Omega shrinkage DDI + RERI + adjusted interaction P."""
    d1 = df_scope[d1_col].astype(int).values
    d2 = df_scope[d2_col].astype(int).values
    y = df_scope[y_col].astype(int).values

    # 4 strata: (0,0), (1,0), (0,1), (1,1)
    n00 = int(((d1 == 0) & (d2 == 0)).sum()); y00 = int(((d1 == 0) & (d2 == 0) & (y == 1)).sum())
    n10 = int(((d1 == 1) & (d2 == 0)).sum()); y10 = int(((d1 == 1) & (d2 == 0) & (y == 1)).sum())
    n01 = int(((d1 == 0) & (d2 == 1)).sum()); y01 = int(((d1 == 0) & (d2 == 1) & (y == 1)).sum())
    n11 = int(((d1 == 1) & (d2 == 1)).sum()); y11 = int(((d1 == 1) & (d2 == 1) & (y == 1)).sum())

    # Norén baseline rates with alpha=0.5 shrinkage
    f00 = (y00 + 0.5) / (n00 + 1.0)
    f10 = (y10 + 0.5) / (n10 + 1.0)
    f01 = (y01 + 0.5) / (n01 + 1.0)
    f11 = (y11 + 0.5) / (n11 + 1.0)

    # Expected baseline g11 under Norén additive-odds independence model
    num = f00 / max(1.0 - f00, 1e-9)
    a10 = max(f10 / max(1.0 - f10, 1e-9) - num, 0.0)
    a01 = max(f01 / max(1.0 - f01, 1e-9) - num, 0.0)
    odds_exp = num + a10 + a01
    g11 = 1.0 - 1.0 / (1.0 + odds_exp)
    E11 = n11 * g11

    omega = math.log2((y11 + 0.5) / (E11 + 0.5))
    # Approximate Norén lower bound Omega_025 (variance ~ 1/(ln2)^2 * 1/(y11+0.5))
    # Using exact Norén (2008) phi(0.975) = 1.96 approximation + conservative variance
    se_omega = math.sqrt(1.0 / (y11 + 0.5)) / math.log(2.0)
    omega025 = omega - 1.96 * se_omega
    omega975 = omega + 1.96 * se_omega

    # Simple within-D1 effect of D2 (D1+D2 vs D1-alone)
    within_d1 = calc_2x2(y11, n11 - y11, y10, n10 - y10)

    # Adjusted logistic model with D1, D2, D1*D2 + orthogonal confounders (prevent collinearity with cirrhosis_proxy components)
    sub = df_scope.copy()
    sub["d1_x_d2"] = (sub[d1_col].astype(int) * sub[d2_col].astype(int)).astype(float)
    if d2_col == "c_nsbb":
        orth_covs = ["c_he_proxy", "c_ascites_proxy"]
    elif d2_col == "c_ascites_proxy":
        orth_covs = ["c_nsbb", "c_he_proxy"]
    elif d2_col == "c_he_proxy":
        orth_covs = ["c_nsbb", "c_ascites_proxy"]
    else:
        orth_covs = ["c_cirrhosis_proxy"]
    covs = [d1_col, d2_col, "d1_x_d2", "is_hcp"] + orth_covs
    X_parts = [sub[covs].astype(float)]
    for cat_col, base_v in [("age_cat", "65_74"), ("sex_cat", "M"), ("region_cat", "Japan")]:
        dum = pd.get_dummies(sub[cat_col], prefix=cat_col, dtype=float)
        bc = f"{cat_col}_{base_v}"
        dum = dum.drop(columns=[bc]) if bc in dum.columns else dum.iloc[:, 1:]
        X_parts.append(dum)
    X = pd.concat(X_parts, axis=1)
    keep = [d1_col, d2_col, "d1_x_d2"] + [c for c in X.columns if c not in (d1_col, d2_col, "d1_x_d2") and X[c].std() > 1e-4 and X[c].sum() >= 5]
    X = sm.add_constant(X[keep], has_constant="add")

    reri, reri_lo, reri_hi, p_int, aor_11, aor_within_d1, aor_within_lo, aor_within_hi = (None,) * 8
    try:
        mod = sm.Logit(y.astype(float), X).fit(disp=False, maxiter=100)
        if not bool(mod.mle_retvals.get("converged", False)):
            raise RuntimeError("interaction model did not converge")
        b1 = float(mod.params[d1_col])
        b2 = float(mod.params[d2_col])
        b3 = float(mod.params["d1_x_d2"])
        p_int = float(mod.pvalues["d1_x_d2"])
        # OR10 = exp(b1), OR01 = exp(b2), OR11 = exp(b1+b2+b3)
        or10 = math.exp(b1)
        or01 = math.exp(b2)
        or11 = math.exp(b1 + b2 + b3)
        reri = or11 - or10 - or01 + 1.0
        # Delta method SE for RERI
        cov_mat = mod.cov_params().loc[[d1_col, d2_col, "d1_x_d2"], [d1_col, d2_col, "d1_x_d2"]].values
        grad = np.array([or11 - or10, or11 - or01, or11])
        se_reri = math.sqrt(max(float(grad @ cov_mat @ grad), 0.0))
        reri_lo = reri - 1.96 * se_reri
        reri_hi = reri + 1.96 * se_reri
        aor_11 = round(or11, 3)

        # Within-D1 adjusted OR for D2 = exp(b2 + b3)
        b_w = b2 + b3
        c23 = mod.cov_params().loc[[d2_col, "d1_x_d2"], [d2_col, "d1_x_d2"]].values
        se_w = math.sqrt(max(float(c23[0, 0] + c23[1, 1] + 2.0 * c23[0, 1]), 0.0))
        aor_within_d1 = round(math.exp(b_w), 3)
        aor_within_lo = round(math.exp(b_w - 1.96 * se_w), 3)
        aor_within_hi = round(math.exp(b_w + 1.96 * se_w), 3)
    except Exception:
        pass

    return {
        "n00": n00, "y00": y00, "rate00_pct": round(100.0 * y00 / n00, 2) if n00 else 0.0,
        "n10": n10, "y10": y10, "rate10_pct": round(100.0 * y10 / n10, 2) if n10 else 0.0,
        "n01": n01, "y01": y01, "rate01_pct": round(100.0 * y01 / n01, 2) if n01 else 0.0,
        "n11": n11, "y11": y11, "rate11_pct": round(100.0 * y11 / n11, 2) if n11 else 0.0,
        "E11": round(E11, 2),
        "omega": round(omega, 3),
        "omega025": round(omega025, 3),
        "omega975": round(omega975, 3),
        "reri": round(reri, 3) if reri is not None else None,
        "reri_lo": round(reri_lo, 3) if reri_lo is not None else None,
        "reri_hi": round(reri_hi, 3) if reri_hi is not None else None,
        "p_interaction": p_int,
        "aOR_joint_11_vs_00": aor_11,
        "within_d1_crude_ror": within_d1["ror"],
        "within_d1_crude_ci": [within_d1["ci_lo"], within_d1["ci_hi"]],
        "within_d1_aOR": aor_within_d1,
        "within_d1_aOR_ci": [aor_within_lo, aor_within_hi],
    }


def smd_binary(p1: float, p0: float) -> float:
    denom = math.sqrt((p1 * (1.0 - p1) + p0 * (1.0 - p0)) / 2.0)
    return round((p1 - p0) / denom, 3) if denom > 1e-6 else 0.0


def smd_cont(x1, x0) -> float:
    x1 = np.asarray(x1, dtype=float); x1 = x1[np.isfinite(x1)]
    x0 = np.asarray(x0, dtype=float); x0 = x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sd = math.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2.0)
    return round(float((np.mean(x1) - np.mean(x0)) / sd), 3) if sd > 1e-6 else 0.0


# ---------------------------------------------------------------------------
# 3. Parse, Deduplicate, and Build Clean Cohort
# ---------------------------------------------------------------------------
def build_cohort():
    print("=== STEP 1: Parsing & 4-Step Deduplication of 31,677 FAERS HCC Cases ===", flush=True)
    raw_path = PRI / "faers_hcc_indication_all_cases.jsonl.gz"

    # Step 1A: Read all records; keep latest version per safetyreportid
    by_sid = {}
    raw_n = 0
    with gzip.open(raw_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            raw_n += 1
            rec = json.loads(line)
            sid = str(rec.get("id") or "")
            ver = int(rec.get("ver") or 1) if str(rec.get("ver") or "").isdigit() else 1
            rcd = str(rec.get("rcdate") or rec.get("rdate") or "")
            prev = by_sid.get(sid)
            if prev is None or (ver, rcd) > (prev[0], prev[1]):
                by_sid[sid] = (ver, rcd, rec)

    after_sid = len(by_sid)

    # Step 1B: Deduplicate identical companynumb (keeping latest version/date)
    by_comp = {}
    no_comp = []
    for ver, rcd, rec in by_sid.values():
        comp = str(rec.get("comp") or "").strip().upper()
        if comp:
            prev = by_comp.get(comp)
            if prev is None or (ver, rcd) > (prev[0], prev[1]):
                by_comp[comp] = (ver, rcd, rec)
        else:
            no_comp.append((ver, rcd, rec))
    dedup_step2 = list(by_comp.values()) + no_comp
    after_comp = len(dedup_step2)

    # Parse structured features for every remaining case
    rows = []
    mederr_pt_counts = Counter()
    multi_regimen_counts = Counter()

    neg_pts_low = [pt.lower() for pt in NEGATIVE_CONTROL_PTS_30]

    for ver, rcd, rec in dedup_step2:
        pts_raw = [str(r.get("pt") or "").strip() for r in (rec.get("reacts") or []) if r.get("pt")]
        pts_low = set(p.lower() for p in pts_raw)
        if not pts_low:
            continue

        # Identify medication error SMQ/HLT PTs
        err_hits = [p for p in pts_raw if MEDERR_SMQ_RE.search(p)]
        has_mederr = 1 if err_hits else 0
        for eh in err_hits:
            mederr_pt_counts[eh] += 1

        # Match suspect (PS/SS), PS-only, and any-role HCC systemic drugs
        sus_drugs = set()
        ps_drugs = set()
        any_drugs = set()
        drug_starts = defaultdict(list)
        all_drug_blobs = []

        for d in rec.get("drugs") or []:
            ch = str(d.get("ch") or "")
            blob = " ".join(
                [str(d.get("mp") or ""), str(d.get("act") or "")] + [str(x) for x in (d.get("gen") or [])]
            ).lower()
            all_drug_blobs.append(blob)
            sd = parse_ymd8(d.get("sd"))
            matched_here = []
            for k, terms in HCC_DRUG_KEYS.items():
                if any(t in blob for t in terms):
                    matched_here.append(k)
                    any_drugs.add(k)
                    # openFDA drugcharacterization 1 is suspect. 2 is concomitant and does not define exposure.
                    if ch == "1":
                        sus_drugs.add(k)
                        ps_drugs.add(k)
            if sd:
                for k in matched_here:
                    if ch == "1":
                        drug_starts[k].append(sd)

        # Mutually exclusive primary regimen assignment on suspect drugs (PS+SS)
        regimen = "Other_or_NonCore"
        is_multi_overlap = 0
        if sus_drugs == {"atezolizumab", "bevacizumab"}:
            regimen = "Atezo+Bev"
        elif sus_drugs == {"durvalumab", "tremelimumab"}:
            regimen = "Durva+Treme"
        elif sus_drugs == {"nivolumab", "ipilimumab"}:
            regimen = "Nivo+Ipi"
        elif sus_drugs == {"lenvatinib"}:
            regimen = "Lenvatinib"
        elif sus_drugs == {"sorafenib"}:
            regimen = "Sorafenib"
        elif sus_drugs == {"cabozantinib"}:
            regimen = "Cabozantinib"
        elif sus_drugs == {"regorafenib"}:
            regimen = "Regorafenib"
        elif sus_drugs == {"tislelizumab"}:
            regimen = "Tislelizumab"
        elif len(sus_drugs) >= 2:
            is_multi_overlap = 1
            multi_regimen_counts["+".join(sorted(sus_drugs))] += 1

        # Strict PS-only check: at least one constituent of the assigned regimen is ch == '1'
        reg_keys_map = {
            "Atezo+Bev": {"atezolizumab", "bevacizumab"},
            "Durva+Treme": {"durvalumab", "tremelimumab"},
            "Nivo+Ipi": {"nivolumab", "ipilimumab"},
            "Lenvatinib": {"lenvatinib"},
            "Sorafenib": {"sorafenib"},
            "Cabozantinib": {"cabozantinib"},
            "Regorafenib": {"regorafenib"},
            "Tislelizumab": {"tislelizumab"},
        }
        is_ps_only = 1 if (regimen in reg_keys_map and bool(ps_drugs & reg_keys_map[regimen])) else 0

        # Demographics & region
        age_y = parse_age_years(rec.get("age"), rec.get("ageu"))
        if np.isfinite(age_y) and age_y < 18.0:
            is_pediatric = 1
        else:
            is_pediatric = 0
        if not np.isfinite(age_y):
            age_cat = "Missing"
        elif age_y < 65:
            age_cat = "lt65"
        elif age_y < 75:
            age_cat = "65_74"
        else:
            age_cat = "ge75"

        sex_raw = str(rec.get("sex") or "")
        sex_cat = "M" if sex_raw == "1" else ("F" if sex_raw == "2" else "Missing")

        ctry = str(rec.get("ctry") or rec.get("psctry") or "UNK").strip().upper()
        if ctry == "US":
            region_cat = "US"
        elif ctry == "JP":
            region_cat = "Japan"
        elif ctry in EUROPE_UK:
            region_cat = "Europe_UK"
        elif ctry in EAST_ASIA_NON_JP:
            region_cat = "EastAsia_Other"
        elif ctry == "CA":
            region_cat = "Canada"
        else:
            region_cat = "Other_RoW"

        qual = str(rec.get("qual") or "")
        is_hcp = 1 if qual in ("1", "2", "3") else 0
        is_physician = 1 if qual == "1" else 0

        rdate = str(rec.get("rdate") or "")
        yr = int(rdate[:4]) if len(rdate) >= 4 and rdate[:4].isdigit() else 0
        qtr = f"{yr}Q{(int(rdate[4:6]) - 1) // 3 + 1}" if len(rdate) >= 6 and rdate[:6].isdigit() and 1 <= int(rdate[4:6]) <= 12 else "UNK"
        if yr <= 2019:
            era_cat = "2007_2019"
        elif yr <= 2022:
            era_cat = "2020_2022"
        else:
            era_cat = "2023_2026"

        # Event date & TTO (strictly relative to earliest start date of assigned regimen's suspect drug(s))
        narr = str(rec.get("narr") or "")
        m_ev = re.search(r"CASE EVENT DATE:\s*(\d{8})", narr)
        ev_dt = parse_ymd8(m_ev.group(1)) if m_ev else None
        reg_sds = []
        if regimen in reg_keys_map:
            for k in reg_keys_map[regimen]:
                reg_sds.extend(drug_starts.get(k, []))
        tto_raw = np.nan
        if ev_dt is not None and reg_sds:
            delta = (ev_dt - min(reg_sds)).days
            if -365 <= delta <= 3650:
                tto_raw = float(delta)
        tto_days = tto_raw if (np.isfinite(tto_raw) and 1.0 <= tto_raw <= 1095.0) else np.nan
        tto_days_inc0 = tto_raw if (np.isfinite(tto_raw) and 0.0 <= tto_raw <= 1095.0) else np.nan

        # Demographic-clinical fingerprint for Step 3 dedup
        fp_key = None
        if ev_dt is not None and np.isfinite(age_y) and ctry != "UNK" and sex_cat != "Missing":
            fp_key = f"{ctry}|{sex_cat}|{int(round(age_y))}|{ev_dt.strftime('%Y%m%d')}|{regimen}|{'/'.join(sorted(pts_low)[:3])}"

        # Outcomes
        is_death = 1 if str(rec.get("death") or "") == "1" else 0
        is_serious = 1 if str(rec.get("ser") or "") == "1" else 0
        is_hosp = 1 if str(rec.get("hosp") or "") == "1" else 0
        is_lt = 1 if str(rec.get("lt") or "") == "1" else 0
        has_prog = 1 if bool(pts_low & PROGRESSION_PTS) else 0

        # Concomitant medications (across ALL drugs listed on the report)
        full_dblob = " | ".join(all_drug_blobs)
        c_flags = {ck: (1 if pat.search(full_dblob) else 0) for ck, pat in CONCOM_PATS.items()}

        row = {
            "sid": str(rec.get("id") or ""),
            "ver": ver,
            "rcd": rcd,
            "fp_key": fp_key,
            "n_pts": len(pts_low),
            "regimen": regimen,
            "is_core_regimen": 1 if regimen in CORE_REGIMENS else 0,
            "is_multi_overlap": is_multi_overlap,
            "is_ps_only": is_ps_only,
            "has_mederr": has_mederr,
            "is_pediatric": is_pediatric,
            "has_prog": has_prog,
            "age": age_y,
            "age_cat": age_cat,
            "sex_cat": sex_cat,
            "ctry": ctry,
            "region_cat": region_cat,
            "is_hcp": is_hcp,
            "is_physician": is_physician,
            "year": yr,
            "quarter": qtr,
            "era_cat": era_cat,
            "tto_days": tto_days,
            "tto_days_inc0": tto_days_inc0,
            "has_tto": 1 if np.isfinite(tto_days) else 0,
            "is_day0_tto": 1 if (np.isfinite(tto_raw) and tto_raw == 0.0) else 0,
            "is_neg_tto": 1 if (np.isfinite(tto_raw) and tto_raw < 0.0) else 0,
            "is_serious": is_serious,
            "is_death": is_death,
            "is_hosp": is_hosp,
            "is_lt": is_lt,
            "c_anticoag": c_flags["anticoagulant"],
            "c_antiplat": c_flags["antiplatelet"],
            "c_nsaid": c_flags["nsaid"],
            "c_antithromb_nsaid": 1 if (c_flags["anticoagulant"] or c_flags["antiplatelet"] or c_flags["nsaid"]) else 0,
            "c_ppi": c_flags["ppi"],
            "c_nsbb": c_flags["nsbb"],
            "c_he_proxy": c_flags["he_proxy"],
            "c_ascites_proxy": c_flags["ascites_proxy"],
            "c_cirrhosis_proxy": 1 if (c_flags["nsbb"] or c_flags["he_proxy"] or c_flags["ascites_proxy"]) else 0,
            "c_steroid": c_flags["steroid"],
        }
        for okey, ptset in OUTCOME_PTS.items():
            row[okey] = 1 if bool(pts_low & ptset) else 0
        # A complete myocarditis-myositis-myasthenia triad requires one preferred term from each component.
        row["IRAE_ANY_COMPONENT"] = 1 if (
            row["IRAE_MYOCARDITIS"] or row["IRAE_MYOSITIS"] or row["IRAE_MYASTHENIA"]
        ) else 0
        row["IRAE_TRIAD"] = 1 if (
            row["IRAE_MYOCARDITIS"] and row["IRAE_MYOSITIS"] and row["IRAE_MYASTHENIA"]
        ) else 0

        def _pt_fatal(ptset):
            for rx in rec.get("reacts") or []:
                pt = str(rx.get("pt") or "").strip().lower()
                if pt in ptset and str(rx.get("out") or "") == "5":
                    return 1
            return 0

        row["GI_BLEED_PT_FATAL"] = _pt_fatal(OUTCOME_PTS["GI_VARICEAL_BLEED"])
        row["VARICEAL_PT_FATAL"] = _pt_fatal(OUTCOME_PTS["VARICEAL_BLEED"])
        row["IMH_PT_FATAL"] = _pt_fatal(OUTCOME_PTS["IMH_NARROW"])
        row["HE_PT_FATAL"] = _pt_fatal(OUTCOME_PTS["HEPATIC_ENCEPH"])
        row["FATAL_GI_BLEED"] = 1 if (row["GI_VARICEAL_BLEED"] and is_death) else 0
        row["FATAL_IMH"] = 1 if (row["IMH_NARROW"] and is_death) else 0
        row["FATAL_IMH_BROAD"] = 1 if (row["IMH_CHOLANGITIS"] and is_death) else 0
        row["FATAL_HE"] = 1 if (row["HEPATIC_ENCEPH"] and is_death) else 0
        row["FATAL_DECOMP_FAIL"] = 1 if (row["CIRRHOTIC_DECOMP_FAIL"] and is_death) else 0
        row["FATAL_IRAE_TRIAD"] = 1 if (row["IRAE_TRIAD"] and is_death) else 0
        row["FATAL_IRAE_ANY"] = 1 if (row["IRAE_ANY_COMPONENT"] and is_death) else 0

        for idx_nc, npt in enumerate(neg_pts_low):
            row[f"NC_{idx_nc:02d}"] = 1 if (npt in pts_low) else 0

        rows.append(row)

    df_all = pd.DataFrame(rows)
    # Step 1C: Demographic-clinical fingerprint dedup (keep latest ver/rcd)
    df_all = df_all.sort_values(["ver", "rcd"], ascending=[False, False])
    has_fp = df_all["fp_key"].notna()
    dup_fp = has_fp & df_all.duplicated(subset=["fp_key"], keep="first")
    n_fp_dup = int(dup_fp.sum())
    df_dedup = df_all[~dup_fp].copy().reset_index(drop=True)
    after_fp = len(df_dedup)

    # Step 1D: Exclude pediatric (<18y)
    n_ped = int(df_dedup["is_pediatric"].sum())
    df_adult = df_dedup[df_dedup["is_pediatric"] == 0].copy()

    # Step 1E: Restrict to 8 core mutually exclusive HCC systemic regimens (PS+SS)
    n_noncore = int((df_adult["is_core_regimen"] == 0).sum())
    n_multi_ov = int(df_adult["is_multi_overlap"].sum())
    df_core_with_mederr = df_adult[df_adult["is_core_regimen"] == 1].copy()

    # Step 1F: Exclude MedDRA medication-error preferred terms
    n_mederr_excl = int(df_core_with_mederr["has_mederr"].sum())
    df_after_mederr = df_core_with_mederr[df_core_with_mederr["has_mederr"] == 0].copy()
    # Step 1G: Drop reports whose recorded event date precedes the suspect-drug start date
    n_neg_onset = int(df_after_mederr["is_neg_tto"].sum())
    df_primary = df_after_mederr[df_after_mederr["is_neg_tto"] == 0].copy().reset_index(drop=True)

    flow = {
        "raw_hcc_icsrs": int(raw_n),
        "after_safetyreportid_dedup": int(after_sid),
        "removed_companynumb_dups": int(after_sid - after_comp),
        "after_companynumb_dedup": int(after_comp),
        "removed_fingerprint_dups": int(n_fp_dup),
        "after_4step_dedup": int(after_fp),
        "removed_pediatric_lt18": int(n_ped),
        "after_adult_filter": int(len(df_adult)),
        "removed_noncore_or_multi_overlap": int(n_noncore),
        "of_which_multi_regimen_overlap": int(n_multi_ov),
        "core_8regimen_before_mederr_excl": int(len(df_core_with_mederr)),
        "removed_meddra_mederr_smq": int(n_mederr_excl),
        "removed_negative_onset": int(n_neg_onset),
        "exposure_rule": "suspect_drugcharacterization_1_only",
        "primary_cohort_n": int(len(df_primary)),
        "primary_fatal_n": int(df_primary["is_death"].sum()),
        "primary_fatal_pct": round(100.0 * float(df_primary["is_death"].mean()), 2),
        "primary_hcp_n": int(df_primary["is_hcp"].sum()),
        "primary_hcp_pct": round(100.0 * float(df_primary["is_hcp"].mean()), 2),
        "primary_tto_complete_n": int(df_primary["has_tto"].sum()),
        "primary_tto_complete_pct": round(100.0 * float(df_primary["has_tto"].mean()), 2),
        "excluded_day0_tto_n": int(df_primary["is_day0_tto"].sum()),
        "excluded_negative_tto_n": int(n_neg_onset),
        "top_excluded_mederr_pts": mederr_pt_counts.most_common(15),
        "top_excluded_multi_regimen_combos": multi_regimen_counts.most_common(10),
    }

    print(f"  Raw={raw_n:,} -> 4-step dedup={after_fp:,} -> Core 8-regimen={len(df_core_with_mederr):,} -> medication-error excl (-{n_mederr_excl:,}) -> negative-onset excl (-{n_neg_onset:,}) -> Primary N={len(df_primary):,}", flush=True)
    print("  Primary cohort by regimen:", df_primary["regimen"].value_counts().to_dict(), flush=True)

    # Save frozen primary cohort table (without huge NC columns)
    save_cols = [c for c in df_primary.columns if not c.startswith("NC_") and c != "fp_key"]
    df_primary[save_cols].to_csv(RES / "primary_cohort_hcc_dedup.csv.gz", index=False, compression="gzip")

    # Save MedDRA definitions
    (RES / "meddra_pt_definitions.json").write_text(json.dumps({
        "outcome_domains": {k: sorted(list(v)) for k, v in OUTCOME_PTS.items()},
        "negative_control_pts_30": NEGATIVE_CONTROL_PTS_30,
        "medication_error_exclusion_regex": MEDERR_SMQ_RE.pattern,
        "top_excluded_mederr_pts": mederr_pt_counts.most_common(25),
    }, indent=2), encoding="utf-8")

    return df_primary, df_core_with_mederr, df_all, flow


# ---------------------------------------------------------------------------
# 4. Main Analytical Pipeline
# ---------------------------------------------------------------------------
def main():
    df_primary, df_with_mederr, df_raw_all, flow = build_cohort()
    bg_global = json.loads((PRI / "faers_global_background_30negctrl.json").read_text(encoding="utf-8"))

    # -----------------------------------------------------------------------
    # A. Per-Regimen Baseline Table (Table 1) & Quarterly Trend
    # -----------------------------------------------------------------------
    print("=== STEP 2: Regimen Baseline Profile & Whole-FAERS 30-PT Bias Audit ===", flush=True)
    regimen_summary = []
    whole_faers_null = {}
    tot_bg = int(bg_global["total_era"])

    for reg in CORE_REGIMENS:
        sub = df_primary[df_primary["regimen"] == reg]
        n = len(sub)
        age_valid = sub["age"].dropna()
        # Whole-FAERS 30-PT empirical null for this regimen vs global FAERS era
        nc_bg_stats = []
        for idx_nc, pt in enumerate(NEGATIVE_CONTROL_PTS_30):
            a_i = int(sub[f"NC_{idx_nc:02d}"].sum())
            c_i = max(int(bg_global["negative_control_pts_30"][pt]) - a_i, 0)
            nc_bg_stats.append(calc_2x2(a_i, n - a_i, c_i, max(tot_bg - n - c_i, 1)))
        wnull = fit_empirical_null(nc_bg_stats)
        whole_faers_null[reg] = wnull

        rec = {
            "regimen": reg,
            "n": int(n),
            "pct_cohort": round(100.0 * n / len(df_primary), 1),
            "median_pts": round(float(sub["n_pts"].median()), 1) if n else 0.0,
            "mean_pts": round(float(sub["n_pts"].mean()), 2) if n else 0.0,
            "age_median": round(float(age_valid.median()), 1) if len(age_valid) else None,
            "age_iqr_lo": round(float(age_valid.quantile(0.25)), 1) if len(age_valid) else None,
            "age_iqr_hi": round(float(age_valid.quantile(0.75)), 1) if len(age_valid) else None,
            "age_present_pct": round(100.0 * len(age_valid) / n, 1) if n else 0.0,
            "male_n": int((sub["sex_cat"] == "M").sum()),
            "male_pct_known": round(100.0 * (sub["sex_cat"] == "M").sum() / max((sub["sex_cat"] != "Missing").sum(), 1), 1),
            "japan_n": int((sub["region_cat"] == "Japan").sum()),
            "japan_pct": round(100.0 * (sub["region_cat"] == "Japan").mean(), 1),
            "us_n": int((sub["region_cat"] == "US").sum()),
            "us_pct": round(100.0 * (sub["region_cat"] == "US").mean(), 1),
            "europe_n": int((sub["region_cat"] == "Europe_UK").sum()),
            "europe_pct": round(100.0 * (sub["region_cat"] == "Europe_UK").mean(), 1),
            "hcp_pct": round(100.0 * float(sub["is_hcp"].mean()), 1),
            "fatal_n": int(sub["is_death"].sum()),
            "fatal_pct": round(100.0 * float(sub["is_death"].mean()), 2),
            "tto_complete_n": int(sub["has_tto"].sum()),
            "tto_complete_pct": round(100.0 * float(sub["has_tto"].mean()), 1),
            "c_anticoag_pct": round(100.0 * float(sub["c_anticoag"].mean()), 2),
            "c_antiplat_pct": round(100.0 * float(sub["c_antiplat"].mean()), 2),
            "c_nsaid_pct": round(100.0 * float(sub["c_nsaid"].mean()), 2),
            "c_ppi_pct": round(100.0 * float(sub["c_ppi"].mean()), 2),
            "c_nsbb_pct": round(100.0 * float(sub["c_nsbb"].mean()), 2),
            "c_cirrhosis_proxy_pct": round(100.0 * float(sub["c_cirrhosis_proxy"].mean()), 2),
            "c_steroid_pct": round(100.0 * float(sub["c_steroid"].mean()), 2),
            "gi_bleed_n": int(sub["GI_VARICEAL_BLEED"].sum()),
            "gi_bleed_pct": round(100.0 * float(sub["GI_VARICEAL_BLEED"].mean()), 2),
            "variceal_bleed_n": int(sub["VARICEAL_BLEED"].sum()),
            "variceal_bleed_pct": round(100.0 * float(sub["VARICEAL_BLEED"].mean()), 2),
            "gi_perf_n": int(sub["GI_PERFORATION"].sum()),
            "gi_perf_pct": round(100.0 * float(sub["GI_PERFORATION"].mean()), 2),
            "imh_n": int(sub["IMH_CHOLANGITIS"].sum()),
            "imh_pct": round(100.0 * float(sub["IMH_CHOLANGITIS"].mean()), 2),
            "imh_narrow_n": int(sub["IMH_NARROW"].sum()),
            "imh_narrow_pct": round(100.0 * float(sub["IMH_NARROW"].mean()), 2),
            "decomp_n": int(sub["CIRRHOTIC_DECOMP_FAIL"].sum()),
            "decomp_pct": round(100.0 * float(sub["CIRRHOTIC_DECOMP_FAIL"].mean()), 2),
            "he_n": int(sub["HEPATIC_ENCEPH"].sum()),
            "he_pct": round(100.0 * float(sub["HEPATIC_ENCEPH"].mean()), 2),
            "hep_fail_n": int(sub["HEPATIC_FAILURE"].sum()),
            "hep_fail_pct": round(100.0 * float(sub["HEPATIC_FAILURE"].mean()), 2),
            "ovh_pt_n": int(sub["OVH_PT"].sum()),
            "ovh_pt_pct": round(100.0 * float(sub["OVH_PT"].mean()), 2),
            "ugh_pt_n": int(sub["UGH_PT"].sum()),
            "ugh_pt_pct": round(100.0 * float(sub["UGH_PT"].mean()), 2),
            "imh_explicit_n": int(sub["IMH_EXPLICIT"].sum()),
            "imh_explicit_pct": round(100.0 * float(sub["IMH_EXPLICIT"].mean()), 2),
            "he_pt_n": int(sub["HE_PT"].sum()),
            "he_pt_pct": round(100.0 * float(sub["HE_PT"].mean()), 2),
            "irae_any_n": int(sub["IRAE_ANY_COMPONENT"].sum()),
            "irae_any_pct": round(100.0 * float(sub["IRAE_ANY_COMPONENT"].mean()), 2),
            "irae_triad_n": int(sub["IRAE_TRIAD"].sum()),
            "irae_triad_pct": round(100.0 * float(sub["IRAE_TRIAD"].mean()), 2),
            "gi_pt_fatal_n": int(sub["GI_BLEED_PT_FATAL"].sum()),
            "imh_pt_fatal_n": int(sub["IMH_PT_FATAL"].sum()),
            "he_pt_fatal_n": int(sub["HE_PT_FATAL"].sum()),
            "pneumonitis_n": int(sub["PNEUMONITIS_ILD"].sum()),
            "pneumonitis_pct": round(100.0 * float(sub["PNEUMONITIS_ILD"].mean()), 2),
            "im_colitis_n": int(sub["IM_COLITIS"].sum()),
            "im_colitis_pct": round(100.0 * float(sub["IM_COLITIS"].mean()), 2),
            "proteinuria_n": int(sub["PROTEINURIA_NEPHROTIC"].sum()),
            "proteinuria_pct": round(100.0 * float(sub["PROTEINURIA_NEPHROTIC"].mean()), 2),
            "thrombo_n": int(sub["THROMBOEMBOLISM"].sum()),
            "thrombo_pct": round(100.0 * float(sub["THROMBOEMBOLISM"].mean()), 2),
            "fatal_gi_bleed_n": int(sub["FATAL_GI_BLEED"].sum()),
            "cfp_gi_bleed_pct": round(100.0 * sub["FATAL_GI_BLEED"].sum() / max(sub["GI_VARICEAL_BLEED"].sum(), 1), 1),
            "fatal_imh_n": int(sub["FATAL_IMH"].sum()),
            "cfp_imh_narrow_pct": round(100.0 * sub["FATAL_IMH"].sum() / max(sub["IMH_NARROW"].sum(), 1), 1) if sub["IMH_NARROW"].sum() > 0 else None,
            "fatal_imh_broad_n": int(sub["FATAL_IMH_BROAD"].sum()),
            "cfp_imh_pct": round(100.0 * sub["FATAL_IMH_BROAD"].sum() / max(sub["IMH_CHOLANGITIS"].sum(), 1), 1),
            "fatal_he_n": int(sub["FATAL_HE"].sum()),
            "cfp_he_pct": round(100.0 * sub["FATAL_HE"].sum() / max(sub["HEPATIC_ENCEPH"].sum(), 1), 1) if sub["HEPATIC_ENCEPH"].sum() > 0 else None,
            "fatal_decomp_n": int(sub["FATAL_DECOMP_FAIL"].sum()),
            "cfp_decomp_pct": round(100.0 * sub["FATAL_DECOMP_FAIL"].sum() / max(sub["CIRRHOTIC_DECOMP_FAIL"].sum(), 1), 1),
            "fatal_triad_n": int(sub["FATAL_IRAE_TRIAD"].sum()),
            "cfp_triad_pct": round(100.0 * sub["FATAL_IRAE_TRIAD"].sum() / max(sub["IRAE_TRIAD"].sum(), 1), 1),
            "whole_faers_mu0": wnull["mu_null"],
            "whole_faers_sigma0": wnull["sigma_null"],
        }
        regimen_summary.append(rec)

    pd.DataFrame(regimen_summary).to_csv(TAB / "Table1_regimen_baseline.csv", index=False)

    # Annual/Quarterly trend for Figure 1B (2015–2026)
    yr_trend = {}
    for yr in range(2015, 2027):
        sub_y = df_primary[df_primary["year"] == yr]
        yr_trend[str(yr)] = {reg: int((sub_y["regimen"] == reg).sum()) for reg in CORE_REGIMENS}
        yr_trend[str(yr)]["total"] = int(len(sub_y))

    # -----------------------------------------------------------------------
    # B. Head-to-Head Active-Comparator Contrasts + 30-PT Empirical Null + aOR + E-value
    # -----------------------------------------------------------------------
    print("=== STEP 3: Active-Comparator Contrasts, 30-PT Empirical Null, aOR & E-Values ===", flush=True)
    CONTRAST_SPECS = [
        ("AtezoBev_vs_DurvaTreme", "Atezo+Bev", "Durva+Treme", "Primary 1L IO+VEGF vs Dual-ICI (STRIDE)"),
        ("AtezoBev_vs_NivoIpi", "Atezo+Bev", "Nivo+Ipi", "1L IO+VEGF vs Dual-ICI (CheckMate 9DW; early post-marketing)"),
        ("AtezoBev_vs_Lenvatinib", "Atezo+Bev", "Lenvatinib", "1L IO+VEGF vs Preferred 1L Multi-Kinase TKI"),
        ("AtezoBev_vs_Sorafenib", "Atezo+Bev", "Sorafenib", "1L IO+VEGF vs Benchmark TKI (IMbrave150 Comparator)"),
        ("DurvaTreme_vs_Lenvatinib", "Durva+Treme", "Lenvatinib", "1L Dual-ICI (STRIDE) vs Preferred 1L TKI"),
        ("DurvaTreme_vs_Sorafenib", "Durva+Treme", "Sorafenib", "1L Dual-ICI (STRIDE) vs Benchmark TKI (HIMALAYA Comparator)"),
        ("NivoIpi_vs_DurvaTreme", "Nivo+Ipi", "Durva+Treme", "Dual-ICI Head-to-Head (Q3W x4 CTLA-4 vs Single-Priming STRIDE)"),
        ("Lenvatinib_vs_Sorafenib", "Lenvatinib", "Sorafenib", "1L Multi-Kinase TKI Head-to-Head (REFLECT Comparator)"),
        ("Tislelizumab_vs_Sorafenib", "Tislelizumab", "Sorafenib", "1L Anti-PD-1 Monotherapy vs Sorafenib (RATIONALE-301)"),
        ("Cabozantinib_vs_Sorafenib", "Cabozantinib", "Sorafenib", "Multi-Kinase TKI (MET/VEGFR) vs Sorafenib"),
        ("Regorafenib_vs_Sorafenib", "Regorafenib", "Sorafenib", "2L Multi-Kinase TKI vs Sorafenib"),
    ]

    OUTCOME_LIST = [
        "GI_VARICEAL_BLEED",
        "VARICEAL_BLEED",
        "GI_PERFORATION",
        "IMH_CHOLANGITIS",
        "IMH_NARROW",
        "CIRRHOTIC_DECOMP_FAIL",
        "HEPATIC_ENCEPH",
        "HEPATIC_FAILURE",
        "is_death",
        "FATAL_GI_BLEED",
        "FATAL_IMH",
        "FATAL_DECOMP_FAIL",
        "IRAE_TRIAD",
        "IRAE_ANY_COMPONENT",
        "OVH_PT",
        "UGH_PT",
        "IMH_EXPLICIT",
        "HE_PT",
        "PNEUMONITIS_ILD",
        "IM_COLITIS",
        "PROTEINURIA_NEPHROTIC",
        "THROMBOEMBOLISM",
    ]

    contrasts_out = {}
    all_p_cal_refs = []
    all_p_raw_refs = []
    t2_rows = []
    nc_table_rows = []

    for cid, exp_reg, comp_reg, desc in CONTRAST_SPECS:
        sub = df_primary[df_primary["regimen"].isin([exp_reg, comp_reg])].copy()
        sub["is_exp"] = (sub["regimen"] == exp_reg).astype(int)
        d_exp = sub[sub["is_exp"] == 1]
        d_cmp = sub[sub["is_exp"] == 0]
        n1, n0 = len(d_exp), len(d_cmp)

        # Fit 30-PT active-comparator empirical null
        neg_stats = []
        for idx_nc, pt in enumerate(NEGATIVE_CONTROL_PTS_30):
            col = f"NC_{idx_nc:02d}"
            a_i = int(d_exp[col].sum())
            c_i = int(d_cmp[col].sum())
            neg_stats.append(calc_2x2(a_i, n1 - a_i, c_i, n0 - c_i))
        ac_null = add_null_bootstrap(neg_stats, fit_empirical_null(neg_stats), n_boot=200, seed=2026 + len(contrasts_out))

        nc_table_rows.append({
            "contrast": cid, "exp": exp_reg, "comp": comp_reg, "n_exp": n1, "n_comp": n0,
            "n_nonzero_neg_pts": ac_null["n_nonzero_neg_pts"],
            "neg_events_exp": ac_null["total_neg_events_exp"],
            "neg_events_comp": ac_null["total_neg_events_comp"],
            "mu_null": ac_null["mu_null"],
            "sigma_null": ac_null["sigma_null"],
            "mu_boot_lo": ac_null.get("mu_boot_lo"),
            "mu_boot_hi": ac_null.get("mu_boot_hi"),
            "calibration_applied": ac_null.get("calibration_applied"),
        })

        # Determine whether calendar era overlaps well enough to include in logit
        inc_yr = cid not in ("AtezoBev_vs_Sorafenib", "DurvaTreme_vs_Sorafenib", "NivoIpi_vs_DurvaTreme") or sub["era_cat"].nunique() > 1
        out_map = {}
        for ocol in OUTCOME_LIST:
            a = int(d_exp[ocol].sum())
            c = int(d_cmp[ocol].sum())
            st = calc_2x2(a, n1 - a, c, n0 - c)
            apply_calibration(st, ac_null)
            adj = fit_adjusted_logit(sub, ocol, "is_exp", include_year=inc_yr)
            st["adjusted_logit"] = adj
            max_prev = max(st["rate_exp_pct"], st["rate_comp_pct"])
            # E-value on adjusted OR if converged, else calibrated ROR
            if adj.get("converged") and adj.get("aOR") is not None:
                ev_adj = e_value_from_or(adj["aOR"], adj["ci_lo"], adj["ci_hi"], max_prev)
            else:
                ev_adj = e_value_from_or(st["ror"], st["ci_lo"], st["ci_hi"], max_prev)
            st["e_val"] = ev_adj
            st["e_val_crude_cal"] = e_value_from_or(st["ror_cal"], st["ci_lo_cal"], st["ci_hi_cal"], max_prev)
            out_map[ocol] = st
            all_p_cal_refs.append((cid, ocol, st["p_cal"]))
            all_p_raw_refs.append((cid, ocol, st["p_raw"]))

        contrasts_out[cid] = {
            "description": desc,
            "exp_regimen": exp_reg,
            "comp_regimen": comp_reg,
            "n_exp": int(n1),
            "n_comp": int(n0),
            "empirical_null_30pt": ac_null,
            "outcomes": out_map,
        }

    # Global BH FDR across all tested contrast x outcome calibrated p-values
    q_vals = bh_fdr([x[2] for x in all_p_cal_refs])
    q_raw_vals = bh_fdr([x[2] for x in all_p_raw_refs])
    for (cid, ocol, _), qv in zip(all_p_cal_refs, q_vals):
        contrasts_out[cid]["outcomes"][ocol]["q_cal"] = round(float(qv), 6)
    for (cid, ocol, _), qv in zip(all_p_raw_refs, q_raw_vals):
        contrasts_out[cid]["outcomes"][ocol]["q_raw"] = round(float(qv), 6)

    # Export Table 2 CSV & Table S2 CSV
    for cid, exp_reg, comp_reg, desc in CONTRAST_SPECS[:8]:
        for ocol in ["GI_VARICEAL_BLEED", "VARICEAL_BLEED", "IMH_CHOLANGITIS", "IMH_NARROW",
                     "CIRRHOTIC_DECOMP_FAIL", "HEPATIC_ENCEPH", "is_death", "IRAE_TRIAD", "PROTEINURIA_NEPHROTIC"]:
            st = contrasts_out[cid]["outcomes"][ocol]
            adj = st["adjusted_logit"]
            t2_rows.append({
                "contrast": cid, "exp": exp_reg, "comp": comp_reg, "outcome": ocol,
                "exp_events": f"{st['a']}/{st['n_exp']} ({st['rate_exp_pct']:.2f}%)",
                "comp_events": f"{st['c']}/{st['n_comp']} ({st['rate_comp_pct']:.2f}%)",
                "ror": st["ror"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                "ic025": st["ic025"],
                "cal_ror": st["ror_cal"], "cal_ci_lo": st["ci_lo_cal"], "cal_ci_hi": st["ci_hi_cal"],
                "q_cal": st["q_cal"],
                "aOR": adj.get("aOR"), "aOR_lo": adj.get("ci_lo"), "aOR_hi": adj.get("ci_hi"),
                "e_point": st["e_val"]["e_point"], "e_ci": st["e_val"]["e_ci"],
                "e_formula": st["e_val"]["formula"],
            })
    pd.DataFrame(t2_rows).to_csv(TAB / "Table2_active_comparator_tradeoffs.csv", index=False)
    pd.DataFrame(nc_table_rows).to_csv(TAB / "TableS2_empirical_null_30pt.csv", index=False)

    # Print key headline signals!
    for cid in ["AtezoBev_vs_DurvaTreme", "AtezoBev_vs_NivoIpi", "AtezoBev_vs_Lenvatinib",
                "DurvaTreme_vs_Lenvatinib", "NivoIpi_vs_DurvaTreme", "Lenvatinib_vs_Sorafenib"]:
        print(f"  [{cid}] mu0={contrasts_out[cid]['empirical_null_30pt']['mu_null']:.3f}, sig0={contrasts_out[cid]['empirical_null_30pt']['sigma_null']:.3f}", flush=True)
        for o in ["GI_VARICEAL_BLEED", "IMH_CHOLANGITIS", "IMH_NARROW", "CIRRHOTIC_DECOMP_FAIL", "HEPATIC_ENCEPH", "IRAE_TRIAD", "is_death"]:
            s = contrasts_out[cid]["outcomes"][o]
            print(f"    {o:22s}: {s['rate_exp_pct']:5.2f}% vs {s['rate_comp_pct']:5.2f}% | ROR={s['ror']:.2f} ({s['ci_lo']:.2f}-{s['ci_hi']:.2f}) | calROR={s['ror_cal']:.2f} q={s['q_cal']:.4g} | aOR={s['adjusted_logit'].get('aOR')} | E={s['e_val']['e_point']} ({s['e_val']['formula']})", flush=True)

    # -----------------------------------------------------------------------
    # C. Contemporaneous Overlap Sub-Analyses (CheckMate 9DW 2024-2026 & STRIDE 2022-2026)
    # -----------------------------------------------------------------------
    overlap_checks = {}
    for label, r1, r2, yr_min in [
        ("AtezoBev_vs_DurvaTreme_2022_2026", "Atezo+Bev", "Durva+Treme", 2022),
        ("AtezoBev_vs_NivoIpi_2024_2026", "Atezo+Bev", "Nivo+Ipi", 2024),
        ("NivoIpi_vs_DurvaTreme_2024_2026", "Nivo+Ipi", "Durva+Treme", 2024),
    ]:
        sub = df_primary[(df_primary["regimen"].isin([r1, r2])) & (df_primary["year"] >= yr_min)].copy()
        sub["is_exp"] = (sub["regimen"] == r1).astype(int)
        d1 = sub[sub["is_exp"] == 1]; d0 = sub[sub["is_exp"] == 0]
        res_ov = {"n_exp": int(len(d1)), "n_comp": int(len(d0)), "outcomes": {}}
        for ocol in ["GI_VARICEAL_BLEED", "IMH_CHOLANGITIS", "IMH_NARROW", "CIRRHOTIC_DECOMP_FAIL", "IRAE_TRIAD", "is_death"]:
            st = calc_2x2(int(d1[ocol].sum()), len(d1) - int(d1[ocol].sum()), int(d0[ocol].sum()), len(d0) - int(d0[ocol].sum()))
            st["adjusted_logit"] = fit_adjusted_logit(sub, ocol, "is_exp", include_year=False)
            res_ov["outcomes"][ocol] = st
        overlap_checks[label] = res_ov

    # -----------------------------------------------------------------------
    # D. Weibull TTO & Missingness Balance Audit (SMD)
    # -----------------------------------------------------------------------
    print("=== STEP 4: Weibull TTO Modeling & Missingness SMD Audit ===", flush=True)
    miss_audit = {}
    miss_rows = []
    for grp_name, sub in [("ALL_PRIMARY", df_primary)] + [(r, df_primary[df_primary["regimen"] == r]) for r in CORE_REGIMENS]:
        comp = sub[sub["has_tto"] == 1]
        miss = sub[sub["has_tto"] == 0]
        rec = {
            "group": grp_name,
            "n_total": int(len(sub)),
            "n_complete": int(len(comp)),
            "n_missing": int(len(miss)),
            "pct_complete": round(100.0 * len(comp) / max(len(sub), 1), 1),
            "smd_age": smd_cont(comp["age"], miss["age"]),
            "smd_male": smd_binary(float((comp["sex_cat"] == "M").mean()), float((miss["sex_cat"] == "M").mean())) if len(comp) and len(miss) else 0.0,
            "smd_japan": smd_binary(float((comp["region_cat"] == "Japan").mean()), float((miss["region_cat"] == "Japan").mean())) if len(comp) and len(miss) else 0.0,
            "smd_us": smd_binary(float((comp["region_cat"] == "US").mean()), float((miss["region_cat"] == "US").mean())) if len(comp) and len(miss) else 0.0,
            "smd_hcp": smd_binary(float(comp["is_hcp"].mean()), float(miss["is_hcp"].mean())) if len(comp) and len(miss) else 0.0,
            "smd_fatal": smd_binary(float(comp["is_death"].mean()), float(miss["is_death"].mean())) if len(comp) and len(miss) else 0.0,
            "smd_gi_bleed": smd_binary(float(comp["GI_VARICEAL_BLEED"].mean()), float(miss["GI_VARICEAL_BLEED"].mean())) if len(comp) and len(miss) else 0.0,
            "smd_imh": smd_binary(float(comp["IMH_CHOLANGITIS"].mean()), float(miss["IMH_CHOLANGITIS"].mean())) if len(comp) and len(miss) else 0.0,
            "smd_decomp": smd_binary(float(comp["CIRRHOTIC_DECOMP_FAIL"].mean()), float(miss["CIRRHOTIC_DECOMP_FAIL"].mean())) if len(comp) and len(miss) else 0.0,
            "fatal_complete_pct": round(100.0 * float(comp["is_death"].mean()), 1) if len(comp) else 0.0,
            "fatal_missing_pct": round(100.0 * float(miss["is_death"].mean()), 1) if len(miss) else 0.0,
            "japan_complete_pct": round(100.0 * float((comp["region_cat"] == "Japan").mean()), 1) if len(comp) else 0.0,
            "japan_missing_pct": round(100.0 * float((miss["region_cat"] == "Japan").mean()), 1) if len(miss) else 0.0,
        }
        miss_audit[grp_name] = rec
        miss_rows.append(rec)
    pd.DataFrame(miss_rows).to_csv(TAB / "TableS4_tto_missingness_smd.csv", index=False)

    weibull_out = {}
    w_rows = []
    tto_domains = [
        ("ALL_EVENTS", None),
        ("GI_VARICEAL_BLEED", "GI_VARICEAL_BLEED"),
        ("VARICEAL_BLEED", "VARICEAL_BLEED"),
        ("IMH_CHOLANGITIS", "IMH_CHOLANGITIS"),
        ("CIRRHOTIC_DECOMP_FAIL", "CIRRHOTIC_DECOMP_FAIL"),
        ("HEPATIC_ENCEPH", "HEPATIC_ENCEPH"),
        ("IMH_NARROW", "IMH_NARROW"),
        ("IRAE_ANY_COMPONENT", "IRAE_ANY_COMPONENT"),
        ("PROTEINURIA_NEPHROTIC", "PROTEINURIA_NEPHROTIC"),
        ("FATAL_ALL", "is_death"),
    ]
    for reg in ["ALL_PRIMARY", "Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Lenvatinib", "Sorafenib", "Cabozantinib", "Regorafenib"]:
        sub = df_primary if reg == "ALL_PRIMARY" else df_primary[df_primary["regimen"] == reg]
        sub_tto = sub[sub["has_tto"] == 1]
        dmap = {}
        for dlabel, dcol in tto_domains:
            arr = sub_tto["tto_days"].values if dcol is None else sub_tto.loc[sub_tto[dcol] == 1, "tto_days"].values
            wres = fit_weibull_tto(arr, n_boot=300, seed=2026)
            dmap[dlabel] = wres
            w_rows.append({"regimen": reg, "domain": dlabel, **wres})
        weibull_out[reg] = dmap
    pd.DataFrame(w_rows).to_csv(TAB / "TableS3_weibull_tto_windows.csv", index=False)

    # Sensitivity check including Day 0 TTO for Atezo+Bev GI bleed & Durva+Treme IMH
    day0_sens = {}
    for reg, dcol in [("Atezo+Bev", "GI_VARICEAL_BLEED"), ("Durva+Treme", "IMH_CHOLANGITIS"),
                      ("Lenvatinib", "HEPATIC_ENCEPH"), ("Atezo+Bev", "PROTEINURIA_NEPHROTIC")]:
        arr0 = df_primary[(df_primary["regimen"] == reg) & (df_primary[dcol] == 1)]["tto_days_inc0"].dropna().values
        day0_sens[f"{reg}__{dcol}"] = {
            "n_inc0": int(len(arr0)),
            "median_inc0": round(float(np.median(arr0)), 1) if len(arr0) else None,
        }

    # Mann-Whitney U TTO comparison tests
    tto_tests = {}
    mw_pairs = [
        ("AtezoBev_GI_Bleed_vs_IMH",
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["GI_VARICEAL_BLEED"] == 1)]["tto_days"].dropna(),
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["IMH_CHOLANGITIS"] == 1)]["tto_days"].dropna()),
        ("AtezoBev_GI_Bleed_vs_Proteinuria",
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["GI_VARICEAL_BLEED"] == 1)]["tto_days"].dropna(),
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["PROTEINURIA_NEPHROTIC"] == 1)]["tto_days"].dropna()),
        ("DurvaTreme_IMH_vs_AtezoBev_GI_Bleed",
         df_primary[(df_primary["regimen"] == "Durva+Treme") & (df_primary["IMH_CHOLANGITIS"] == 1)]["tto_days"].dropna(),
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["GI_VARICEAL_BLEED"] == 1)]["tto_days"].dropna()),
        ("DurvaTreme_IMH_vs_AtezoBev_IMH",
         df_primary[(df_primary["regimen"] == "Durva+Treme") & (df_primary["IMH_CHOLANGITIS"] == 1)]["tto_days"].dropna(),
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["IMH_CHOLANGITIS"] == 1)]["tto_days"].dropna()),
        ("Lenvatinib_HE_vs_AtezoBev_GI_Bleed",
         df_primary[(df_primary["regimen"] == "Lenvatinib") & (df_primary["HEPATIC_ENCEPH"] == 1)]["tto_days"].dropna(),
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["GI_VARICEAL_BLEED"] == 1)]["tto_days"].dropna()),
        ("DurvaTreme_Triad_vs_AtezoBev_Triad",
         df_primary[(df_primary["regimen"] == "Durva+Treme") & (df_primary["IRAE_TRIAD"] == 1)]["tto_days"].dropna(),
         df_primary[(df_primary["regimen"] == "Atezo+Bev") & (df_primary["IRAE_TRIAD"] == 1)]["tto_days"].dropna()),
    ]
    for label, s1, s2 in mw_pairs:
        if len(s1) >= 5 and len(s2) >= 5:
            u_stat, p_u = stats.mannwhitneyu(s1, s2, alternative="two-sided")
            tto_tests[label] = {
                "n1": int(len(s1)), "med1": round(float(np.median(s1)), 1),
                "n2": int(len(s2)), "med2": round(float(np.median(s2)), 1),
                "p_mwu": float(p_u),
            }
    print("  Key TTO medians:", {k: (v["med1"], v["med2"], f"p={v['p_mwu']:.3g}") for k, v in tto_tests.items()}, flush=True)

    # -----------------------------------------------------------------------
    # E. Concomitant Drug-Drug Interaction (DDI) & Channeling-Bias Proxy Audit
    # -----------------------------------------------------------------------
    print("=== STEP 5: Concomitant DDI Modeling (Omega_025, RERI, Interaction aOR) ===", flush=True)
    df_ddi = df_primary.copy()
    df_ddi["is_atezobev"] = (df_ddi["regimen"] == "Atezo+Bev").astype(int)
    df_ddi["is_lenva"] = (df_ddi["regimen"] == "Lenvatinib").astype(int)
    df_ddi["is_dual_ici"] = df_ddi["regimen"].isin(["Durva+Treme", "Nivo+Ipi"]).astype(int)

    DDI_SPECS = [
        ("AtezoBev_x_Anticoagulant__GI_Bleed", "is_atezobev", "c_anticoag", "GI_VARICEAL_BLEED"),
        ("AtezoBev_x_Antiplatelet__GI_Bleed", "is_atezobev", "c_antiplat", "GI_VARICEAL_BLEED"),
        ("AtezoBev_x_NSAID__GI_Bleed", "is_atezobev", "c_nsaid", "GI_VARICEAL_BLEED"),
        ("AtezoBev_x_AnyAntithrombNSAID__GI_Bleed", "is_atezobev", "c_antithromb_nsaid", "GI_VARICEAL_BLEED"),
        ("AtezoBev_x_NSBB__GI_Bleed", "is_atezobev", "c_nsbb", "GI_VARICEAL_BLEED"),
        ("AtezoBev_x_PPI__GI_Bleed", "is_atezobev", "c_ppi", "GI_VARICEAL_BLEED"),
        ("AtezoBev_x_PPI__Fatal", "is_atezobev", "c_ppi", "is_death"),
        ("AtezoBev_x_Anticoagulant__AnyMajorBleed", "is_atezobev", "c_anticoag", "ANY_MAJOR_BLEED"),
        ("Lenvatinib_x_AscitesDiuretic__HE", "is_lenva", "c_ascites_proxy", "HEPATIC_ENCEPH"),
        ("Lenvatinib_x_Anticoagulant__GI_Bleed", "is_lenva", "c_anticoag", "GI_VARICEAL_BLEED"),
        ("DualICI_x_Steroid__IMH", "is_dual_ici", "c_steroid", "IMH_CHOLANGITIS"),
    ]
    ddi_out = {}
    ddi_rows = []
    for label, d1c, d2c, yc in DDI_SPECS:
        res = compute_omega_ddi(df_ddi, d1c, d2c, yc)
        ddi_out[label] = res
        ddi_rows.append({"interaction": label, **res})
        print(f"  {label:42s}: {res['rate11_pct']:5.2f}% ({res['y11']}/{res['n11']}) vs {res['rate10_pct']:5.2f}% ({res['y10']}/{res['n10']}) | Omega={res['omega']:.2f} (Omega025={res['omega025']:.2f}) | RERI={res['reri']} | within_aOR={res['within_d1_aOR']}", flush=True)
    pd.DataFrame(ddi_rows).to_csv(TAB / "TableS5_ddi_concomitant.csv", index=False)

    # Channeling-Bias Portal-Hypertension Proxy Stratification (Atezo+Bev vs Durva+Treme)
    channeling = {}
    sub_ab_dt = df_primary[df_primary["regimen"].isin(["Atezo+Bev", "Durva+Treme"])].copy()
    for grp_lbl, mask in [
        ("NSBB_Present_VaricesProxy", sub_ab_dt["c_nsbb"] == 1),
        ("NSBB_Absent", sub_ab_dt["c_nsbb"] == 0),
        ("CirrhosisProxy_Present", sub_ab_dt["c_cirrhosis_proxy"] == 1),
        ("CirrhosisProxy_Absent", sub_ab_dt["c_cirrhosis_proxy"] == 0),
        ("AntithrombNSAID_Present", sub_ab_dt["c_antithromb_nsaid"] == 1),
        ("AntithrombNSAID_Absent", sub_ab_dt["c_antithromb_nsaid"] == 0),
    ]:
        s = sub_ab_dt[mask]
        ab = s[s["regimen"] == "Atezo+Bev"]; dt = s[s["regimen"] == "Durva+Treme"]
        channeling[grp_lbl] = {
            "gi_bleed": calc_2x2(int(ab["GI_VARICEAL_BLEED"].sum()), len(ab) - int(ab["GI_VARICEAL_BLEED"].sum()),
                                 int(dt["GI_VARICEAL_BLEED"].sum()), len(dt) - int(dt["GI_VARICEAL_BLEED"].sum())),
            "imh": calc_2x2(int(dt["IMH_CHOLANGITIS"].sum()), len(dt) - int(dt["IMH_CHOLANGITIS"].sum()),
                            int(ab["IMH_CHOLANGITIS"].sum()), len(ab) - int(ab["IMH_CHOLANGITIS"].sum())),
        }

    # -----------------------------------------------------------------------
    # F. Regional Replication Across Continents Within FAERS (Japan, US, Europe/UK, Non-US)
    # -----------------------------------------------------------------------
    print("=== STEP 6: Multi-Region Replication (Japan, US, Europe/UK, East Asia vs West) ===", flush=True)
    REGIONS = [
        ("Japan", df_primary["region_cat"] == "Japan"),
        ("Non_Japan", df_primary["region_cat"] != "Japan"),
        ("US", df_primary["region_cat"] == "US"),
        ("Europe_UK", df_primary["region_cat"] == "Europe_UK"),
        ("EastAsia_NonJP", df_primary["region_cat"] == "EastAsia_Other"),
        ("Non_US_All", df_primary["region_cat"] != "US"),
        ("Western_US_EU_CA", df_primary["region_cat"].isin(["US", "Europe_UK", "Canada"])),
        ("EastAsia_JP_CN_TW_KR", df_primary["region_cat"].isin(["Japan", "EastAsia_Other"])),
    ]
    regional_rep = {}
    reg_rows = []
    for rname, rmask in REGIONS:
        sr = df_primary[rmask]
        ab = sr[sr["regimen"] == "Atezo+Bev"]
        dt = sr[sr["regimen"] == "Durva+Treme"]
        le = sr[sr["regimen"] == "Lenvatinib"]
        so = sr[sr["regimen"] == "Sorafenib"]
        r_obj = {
            "n_total": int(len(sr)),
            "n_atezobev": int(len(ab)), "n_durvatreme": int(len(dt)),
            "n_lenvatinib": int(len(le)), "n_sorafenib": int(len(so)),
            "AtezoBev_vs_DurvaTreme_GI_Bleed": calc_2x2(int(ab["GI_VARICEAL_BLEED"].sum()), len(ab) - int(ab["GI_VARICEAL_BLEED"].sum()),
                                                        int(dt["GI_VARICEAL_BLEED"].sum()), len(dt) - int(dt["GI_VARICEAL_BLEED"].sum())) if len(ab) and len(dt) else None,
            "DurvaTreme_vs_AtezoBev_IMH": calc_2x2(int(dt["IMH_CHOLANGITIS"].sum()), len(dt) - int(dt["IMH_CHOLANGITIS"].sum()),
                                                   int(ab["IMH_CHOLANGITIS"].sum()), len(ab) - int(ab["IMH_CHOLANGITIS"].sum())) if len(ab) and len(dt) else None,
            "DurvaTreme_vs_AtezoBev_IMH_Narrow": calc_2x2(int(dt["IMH_NARROW"].sum()), len(dt) - int(dt["IMH_NARROW"].sum()),
                                                          int(ab["IMH_NARROW"].sum()), len(ab) - int(ab["IMH_NARROW"].sum())) if len(ab) and len(dt) else None,
            "Lenvatinib_vs_Sorafenib_HE": calc_2x2(int(le["HEPATIC_ENCEPH"].sum()), len(le) - int(le["HEPATIC_ENCEPH"].sum()),
                                                   int(so["HEPATIC_ENCEPH"].sum()), len(so) - int(so["HEPATIC_ENCEPH"].sum())) if len(le) and len(so) else None,
            "Lenvatinib_vs_AtezoBev_HE": calc_2x2(int(le["HEPATIC_ENCEPH"].sum()), len(le) - int(le["HEPATIC_ENCEPH"].sum()),
                                                  int(ab["HEPATIC_ENCEPH"].sum()), len(ab) - int(ab["HEPATIC_ENCEPH"].sum())) if len(le) and len(ab) else None,
        }
        regional_rep[rname] = r_obj
        reg_rows.append({
            "region": rname, "n_total": r_obj["n_total"],
            "n_AB": len(ab), "n_DT": len(dt), "n_Len": len(le), "n_Sor": len(so),
            "AB_vs_DT_Bleed_ROR": r_obj["AtezoBev_vs_DurvaTreme_GI_Bleed"]["ror"] if r_obj["AtezoBev_vs_DurvaTreme_GI_Bleed"] else None,
            "DT_vs_AB_IMH_ROR": r_obj["DurvaTreme_vs_AtezoBev_IMH"]["ror"] if r_obj["DurvaTreme_vs_AtezoBev_IMH"] else None,
            "DT_vs_AB_IMH_Narrow_ROR": r_obj["DurvaTreme_vs_AtezoBev_IMH_Narrow"]["ror"] if r_obj["DurvaTreme_vs_AtezoBev_IMH_Narrow"] else None,
            "Len_vs_Sor_HE_ROR": r_obj["Lenvatinib_vs_Sorafenib_HE"]["ror"] if r_obj["Lenvatinib_vs_Sorafenib_HE"] else None,
            "Len_vs_AB_HE_ROR": r_obj["Lenvatinib_vs_AtezoBev_HE"]["ror"] if r_obj["Lenvatinib_vs_AtezoBev_HE"] else None,
        })
    pd.DataFrame(reg_rows).to_csv(TAB / "TableS7_regional_replication.csv", index=False)

    # -----------------------------------------------------------------------
    # G. 32-Specification Multiverse Sensitivity Analysis (Specification Curve)
    # -----------------------------------------------------------------------
    print("=== STEP 7: Running 32-Specification Multiverse Sensitivity Curve ===", flush=True)
    # Precompute report-ID-only dedup core cohort for sensitivity S04
    df_sid_only = df_raw_all[(df_raw_all["is_core_regimen"] == 1) & (df_raw_all["is_pediatric"] == 0) & (df_raw_all["has_mederr"] == 0)].copy()

    SPECS_32 = [
        ("S01_Primary_4Step_MedErrExcl", lambda: df_primary, False),
        ("S02_Primary_Adjusted_Logit", lambda: df_primary, True),
        ("S03_Japan_Excluded", lambda: df_primary[df_primary["region_cat"] != "Japan"], False),
        ("S04_ReportID_Dedup_Only", lambda: df_sid_only, False),
        ("S05_Retain_MedErr_Tagged_Reports", lambda: df_with_mederr, False),
        ("S06_Exclude_Progression_Coded", lambda: df_primary[df_primary["has_prog"] == 0], False),
        ("S07_HCP_Reporters_Only", lambda: df_primary[df_primary["is_hcp"] == 1], False),
        ("S08_Physician_Reporters_Only", lambda: df_primary[df_primary["is_physician"] == 1], False),
        ("S09_Serious_Reports_Only", lambda: df_primary[df_primary["is_serious"] == 1], False),
        ("S10_Hospitalized_or_LT_or_Fatal", lambda: df_primary[(df_primary["is_hosp"] == 1) | (df_primary["is_lt"] == 1) | (df_primary["is_death"] == 1)], False),
        ("S11_Fatal_Reports_Only", lambda: df_primary[df_primary["is_death"] == 1], False),
        ("S12_Japan_Only", lambda: df_primary[df_primary["region_cat"] == "Japan"], False),
        ("S13_US_Only", lambda: df_primary[df_primary["region_cat"] == "US"], False),
        ("S14_Europe_UK_Only", lambda: df_primary[df_primary["region_cat"] == "Europe_UK"], False),
        ("S15_Non_US_Global", lambda: df_primary[df_primary["region_cat"] != "US"], False),
        ("S16_East_Asia_Combined", lambda: df_primary[df_primary["region_cat"].isin(["Japan", "EastAsia_Other"])], False),
        ("S17_Western_US_EU_CA", lambda: df_primary[df_primary["region_cat"].isin(["US", "Europe_UK", "Canada"])], False),
        ("S18_Era_2020_2026_Modern", lambda: df_primary[df_primary["year"] >= 2020], False),
        ("S19_Era_2022_2026_STRIDE_Overlap", lambda: df_primary[df_primary["year"] >= 2022], False),
        ("S20_Era_2023_2026_Recent", lambda: df_primary[df_primary["year"] >= 2023], False),
        ("S21_Era_2024_2026_CM9DW_Overlap", lambda: df_primary[df_primary["year"] >= 2024], False),
        ("S22_Age_lt65", lambda: df_primary[df_primary["age_cat"] == "lt65"], False),
        ("S23_Age_ge65", lambda: df_primary[df_primary["age_cat"].isin(["65_74", "ge75"])], False),
        ("S24_Age_ge75_Elderly", lambda: df_primary[df_primary["age_cat"] == "ge75"], False),
        ("S25_Male_Only", lambda: df_primary[df_primary["sex_cat"] == "M"], False),
        ("S26_Female_Only", lambda: df_primary[df_primary["sex_cat"] == "F"], False),
        ("S27_Complete_Demographics", lambda: df_primary[(df_primary["age_cat"] != "Missing") & (df_primary["sex_cat"] != "Missing")], False),
        ("S28_TTO_Complete_Only", lambda: df_primary[df_primary["has_tto"] == 1], False),
        ("S29_Cirrhosis_Proxy_Absent", lambda: df_primary[df_primary["c_cirrhosis_proxy"] == 0], False),
        ("S30_Cirrhosis_Proxy_Present", lambda: df_primary[df_primary["c_cirrhosis_proxy"] == 1], False),
        ("S31_Antithromb_NSAID_Free", lambda: df_primary[df_primary["c_antithromb_nsaid"] == 0], False),
        ("S32_No_Concomitant_Steroid", lambda: df_primary[df_primary["c_steroid"] == 0], False),
    ]

    MV_TARGETS = [
        ("AtezoBev_vs_DurvaTreme__GI_Bleed", "Atezo+Bev", "Durva+Treme", "GI_VARICEAL_BLEED", ">1"),
        ("DurvaTreme_vs_AtezoBev__IMH", "Durva+Treme", "Atezo+Bev", "IMH_NARROW", ">1"),
        ("Lenvatinib_vs_Sorafenib__HE", "Lenvatinib", "Sorafenib", "HEPATIC_ENCEPH", ">1"),
        ("Lenvatinib_vs_AtezoBev__HE", "Lenvatinib", "Atezo+Bev", "HEPATIC_ENCEPH", ">1"),
        ("DurvaTreme_vs_AtezoBev__IRAE_Spectrum", "Durva+Treme", "Atezo+Bev", "IRAE_ANY_COMPONENT", ">1"),
    ]

    multiverse_out = {}
    mv_csv_rows = []
    for tname, r1, r2, ocol, exp_dir in MV_TARGETS:
        spec_results = []
        for sname, df_fn, use_adj in SPECS_32:
            sdf = df_fn()
            sub = sdf[sdf["regimen"].isin([r1, r2])].copy()
            sub["is_exp"] = (sub["regimen"] == r1).astype(int)
            d1 = sub[sub["is_exp"] == 1]; d0 = sub[sub["is_exp"] == 0]
            if len(d1) < 10 or len(d0) < 10:
                spec_results.append({"spec": sname, "n_exp": len(d1), "n_comp": len(d0), "est": None, "ci_lo": None, "ci_hi": None, "same_dir": None, "sig": None})
                continue
            if use_adj:
                adj = fit_adjusted_logit(sub, ocol, "is_exp", include_year=True)
                est, lo, hi = adj.get("aOR"), adj.get("ci_lo"), adj.get("ci_hi")
            else:
                st = calc_2x2(int(d1[ocol].sum()), len(d1) - int(d1[ocol].sum()), int(d0[ocol].sum()), len(d0) - int(d0[ocol].sum()))
                est, lo, hi = st["ror"], st["ci_lo"], st["ci_hi"]
            same_dir = bool(est > 1.0) if (est is not None and exp_dir == ">1") else (bool(est < 1.0) if est is not None else None)
            sig = bool(lo > 1.0) if (lo is not None and exp_dir == ">1") else (bool(hi < 1.0) if hi is not None else None)
            rec = {"spec": sname, "n_exp": int(len(d1)), "n_comp": int(len(d0)),
                   "est": round(est, 3) if est else None, "ci_lo": round(lo, 3) if lo else None,
                   "ci_hi": round(hi, 3) if hi else None, "same_dir": same_dir, "sig": sig}
            spec_results.append(rec)
            mv_csv_rows.append({"target": tname, **rec})

        valid = [x for x in spec_results if x["est"] is not None]
        ests = [x["est"] for x in valid]
        n_same = sum(1 for x in valid if x["same_dir"])
        n_sig = sum(1 for x in valid if x["sig"])
        multiverse_out[tname] = {
            "n_specs_total": len(SPECS_32),
            "n_specs_evaluable": len(valid),
            "n_same_direction": n_same,
            "n_statistically_sig": n_sig,
            "median_est": round(float(np.median(ests)), 3) if ests else None,
            "min_est": round(float(min(ests)), 3) if ests else None,
            "max_est": round(float(max(ests)), 3) if ests else None,
            "specs": spec_results,
        }
        print(f"  Multiverse {tname:36s}: {n_same}/{len(valid)} same dir, {n_sig}/{len(valid)} p<0.05, med={multiverse_out[tname]['median_est']} (range {multiverse_out[tname]['min_est']}-{multiverse_out[tname]['max_est']})", flush=True)
    pd.DataFrame(mv_csv_rows).to_csv(TAB / "TableS6_multiverse_32specs.csv", index=False)

    # -----------------------------------------------------------------------
    # H. External Calibration: 7+1 Pivotal Phase III HCC RCTs (CT.gov v2) + FDA USPI Labels
    # -----------------------------------------------------------------------
    print("=== STEP 8: External Calibration vs Pivotal Phase III HCC RCTs & FDA USPI Labels ===", flush=True)
    rct_studies = json.loads((VAL / "ctgov_7_1l_hcc_rcts.json").read_text(encoding="utf-8"))
    r301 = json.loads((VAL / "ctgov_rationale301_NCT03412773.json").read_text(encoding="utf-8"))
    all_8_rcts = rct_studies + [r301]

    TRIAL_NAMES = {
        "NCT03434379": "IMbrave150",
        "NCT03298451": "HIMALAYA",
        "NCT04039607": "CheckMate 9DW",
        "NCT01761266": "REFLECT",
        "NCT03764293": "CARES-310",
        "NCT03755791": "COSMIC-312",
        "NCT03713593": "LEAP-002",
        "NCT03412773": "RATIONALE-301",
    }

    # Map trial arms cleanly to FAERS regimen equivalents for quantitative correlation
    def map_arm_to_faers(nct: str, title: str) -> str | None:
        tl = title.lower()
        if "screening" in tl or "safety run-in" in tl:
            return None
        if nct == "NCT03434379":
            return "Atezo+Bev" if "atezolizumab" in tl else "Sorafenib"
        if nct == "NCT03298451":
            if "300" in tl:
                return "Durva+Treme"
            if "sora" in tl:
                return "Sorafenib"
            if "durva 1500" in tl and "treme" not in tl:
                return "Durva_mono"
            return "T75_Durva"
        if nct == "NCT01761266":
            return "Lenvatinib" if "lenvatinib" in tl else "Sorafenib"
        if nct == "NCT03764293":
            return "Camrel+Rivoc" if "camrelizumab" in tl else "Sorafenib"
        if nct == "NCT03755791":
            if "atezolizumab" in tl:
                return "Cabo+Atezo"
            if "cabozantinib" in tl:
                return "Cabozantinib"
            return "Sorafenib"
        if nct == "NCT03713593":
            return "Lenva+Pembro" if "pembrolizumab" in tl else "Lenvatinib"
        if nct == "NCT03412773":
            return "Tislelizumab" if "tislelizumab" in tl else "Sorafenib"
        return None

    rct_arm_rows = []
    rct_summary_by_trial = []
    tot_7_enrolled = 0
    tot_8_enrolled = 0
    tot_safety_at_risk = 0

    for st in all_8_rcts:
        ps = st["protocolSection"]
        nct = ps["identificationModule"]["nctId"]
        tname = TRIAL_NAMES.get(nct, nct)
        n_enr = int((ps["designModule"].get("enrollmentInfo") or {}).get("count") or 0)
        tot_8_enrolled += n_enr
        if nct != "NCT03412773":
            tot_7_enrolled += n_enr
        ae = st.get("resultsSection", {}).get("adverseEventsModule", {})
        has_ae = bool(ae and ae.get("eventGroups"))
        rct_summary_by_trial.append({
            "nct": nct, "trial": tname, "enrollment": n_enr, "has_ctgov_ae": has_ae,
            "in_core_7": nct != "NCT03412773",
        })
        if not has_ae:
            continue

        # Keep one non-overlapping safety population per arm. IMbrave150 Global and China
        # cohorts are not added together, because their sum exceeds enrollment.
        def _keep_groups(event_groups, enrollment):
            by_arm = defaultdict(list)
            for g in event_groups:
                arm = map_arm_to_faers(nct, g.get("title", ""))
                if arm:
                    by_arm[arm].append(g)
            kept_g = []
            for gs in by_arm.values():
                global_gs = [g for g in gs if "global" in str(g.get("title", "")).lower()]
                kept_g.extend(global_gs if (len(gs) > 1 and global_gs) else gs)
            if enrollment and sum(int(g.get("seriousNumAtRisk") or 0) for g in kept_g) > enrollment * 1.05:
                best = {}
                for g in kept_g:
                    arm = map_arm_to_faers(nct, g.get("title", ""))
                    nr_g = int(g.get("seriousNumAtRisk") or 0)
                    if arm not in best or nr_g > int(best[arm].get("seriousNumAtRisk") or 0):
                        best[arm] = g
                kept_g = list(best.values())
            return {g["id"]: g for g in kept_g}

        groups = _keep_groups(ae.get("eventGroups", []), n_enr)
        arm_acc = defaultdict(lambda: {
            "n_risk": 0, "sae_any": 0, "deaths": 0,
            "gi_bleed_sae_sum": 0, "variceal_sae_sum": 0, "imh_sae_sum": 0,
            "decomp_sae_sum": 0, "he_sae_sum": 0, "hep_fail_sae_sum": 0,
            "gi_bleed_terms": [], "imh_terms": [], "he_terms": [],
        })

        for gid, g in groups.items():
            arm_mapped = map_arm_to_faers(nct, g.get("title", ""))
            if not arm_mapped:
                continue
            nr = int(g.get("seriousNumAtRisk") or 0)
            sa = int(g.get("seriousNumAffected") or 0)
            dt_n = int(g.get("deathsNumAffected") or 0)
            key = (nct, tname, arm_mapped)
            arm_acc[key]["n_risk"] += nr
            arm_acc[key]["sae_any"] += sa
            arm_acc[key]["deaths"] += dt_n

        for ev in ae.get("seriousEvents", []):
            term = str(ev.get("term") or "").strip()
            tl = term.lower()
            # One preferred term per endpoint. Counts are not summed across terms.
            is_gib = tl == "upper gastrointestinal haemorrhage"
            is_var = tl == "oesophageal varices haemorrhage"
            is_imh = tl == "immune-mediated hepatitis"
            is_dec = tl == "ascites"
            is_he = tl == "hepatic encephalopathy"
            is_hf = tl == "hepatic failure"
            if not (is_gib or is_var or is_imh or is_dec or is_he or is_hf):
                continue
            for st_g in ev.get("stats", []):
                gid = st_g.get("groupId")
                if gid not in groups:
                    continue
                arm_mapped = map_arm_to_faers(nct, groups[gid].get("title", ""))
                if not arm_mapped:
                    continue
                aff = int(st_g.get("numAffected") or 0)
                if aff <= 0:
                    continue
                key = (nct, tname, arm_mapped)
                if is_gib:
                    arm_acc[key]["gi_bleed_sae_sum"] += aff
                    arm_acc[key]["gi_bleed_terms"].append((term, aff))
                if is_var:
                    arm_acc[key]["variceal_sae_sum"] += aff
                if is_imh:
                    arm_acc[key]["imh_sae_sum"] += aff
                    arm_acc[key]["imh_terms"].append((term, aff))
                if is_dec:
                    arm_acc[key]["decomp_sae_sum"] += aff
                if is_he:
                    arm_acc[key]["he_sae_sum"] += aff
                    arm_acc[key]["he_terms"].append((term, aff))
                if is_hf:
                    arm_acc[key]["hep_fail_sae_sum"] += aff

        for (nct_k, tname_k, arm_k), v in arm_acc.items():
            nr = v["n_risk"]
            if nr <= 0:
                continue
            tot_safety_at_risk += nr
            rct_arm_rows.append({
                "nct": nct_k, "trial": tname_k, "arm_regimen": arm_k, "n_at_risk": nr,
                "any_sae_n": v["sae_any"], "any_sae_pct": round(100.0 * v["sae_any"] / nr, 2),
                "gi_bleed_sae_n": v["gi_bleed_sae_sum"], "gi_bleed_sae_pct": round(100.0 * v["gi_bleed_sae_sum"] / nr, 2),
                "variceal_sae_n": v["variceal_sae_sum"], "variceal_sae_pct": round(100.0 * v["variceal_sae_sum"] / nr, 2),
                "imh_sae_n": v["imh_sae_sum"], "imh_sae_pct": round(100.0 * v["imh_sae_sum"] / nr, 2),
                "decomp_sae_n": v["decomp_sae_sum"], "decomp_sae_pct": round(100.0 * v["decomp_sae_sum"] / nr, 2),
                "he_sae_n": v["he_sae_sum"], "he_sae_pct": round(100.0 * v["he_sae_sum"] / nr, 2),
                "hep_fail_sae_n": v["hep_fail_sae_sum"], "hep_fail_sae_pct": round(100.0 * v["hep_fail_sae_sum"] / nr, 2),
            })

    # Exact single-anchor-PT unique patient-level CT.gov SAE extraction (zero multi-PT double-counting)
    anchor_pt_rows = []
    for st in all_8_rcts:
        nct = st["protocolSection"]["identificationModule"]["nctId"]
        tname = TRIAL_NAMES.get(nct, nct)
        ae = st.get("resultsSection", {}).get("adverseEventsModule", {})
        if not (ae and ae.get("eventGroups")):
            continue
        groups = _keep_groups(ae.get("eventGroups", []), int((st["protocolSection"]["designModule"].get("enrollmentInfo") or {}).get("count") or 0))
        arm_den = defaultdict(int)
        for gid, g in groups.items():
            am = map_arm_to_faers(nct, g.get("title", ""))
            if am:
                arm_den[am] += int(g.get("seriousNumAtRisk") or 0)
        ev_map = defaultdict(lambda: defaultdict(int))
        for ev in ae.get("seriousEvents", []):
            tl = str(ev.get("term") or "").strip().lower()
            if tl in ("oesophageal varices haemorrhage", "hepatic encephalopathy", "hepatic failure", "immune-mediated hepatitis", "upper gastrointestinal haemorrhage"):
                for sg in ev.get("stats", []):
                    gid = sg.get("groupId")
                    if gid in groups:
                        am = map_arm_to_faers(nct, groups[gid].get("title", ""))
                        if am:
                            ev_map[am][tl] += int(sg.get("numAffected") or 0)
        for am, nr in arm_den.items():
            if nr <= 0:
                continue
            anchor_pt_rows.append({
                "nct": nct, "trial": tname, "arm": am, "n_at_risk": nr,
                "ovh_n": ev_map[am]["oesophageal varices haemorrhage"],
                "ovh_pct": round(100.0 * ev_map[am]["oesophageal varices haemorrhage"] / nr, 2),
                "he_pt_n": ev_map[am]["hepatic encephalopathy"],
                "he_pt_pct": round(100.0 * ev_map[am]["hepatic encephalopathy"] / nr, 2),
                "hf_pt_n": ev_map[am]["hepatic failure"],
                "hf_pt_pct": round(100.0 * ev_map[am]["hepatic failure"] / nr, 2),
                "imh_pt_n": ev_map[am]["immune-mediated hepatitis"],
                "imh_pt_pct": round(100.0 * ev_map[am]["immune-mediated hepatitis"] / nr, 2),
            })

    df_rct = pd.DataFrame(rct_arm_rows)
    # One pivotal randomized arm per regimen. Sorafenib is the REFLECT control, not a sum across trials.
    faers_by_reg = {r["regimen"]: r for r in regimen_summary}
    pivotal_arm = {
        "Atezo+Bev": "IMbrave150",
        "Durva+Treme": "HIMALAYA",
        "Lenvatinib": "REFLECT",
        "Sorafenib": "REFLECT",
        "Cabozantinib": "COSMIC-312",
        "Tislelizumab": "RATIONALE-301",
    }
    pooled_rct_by_reg = []
    for reg, trial_name in pivotal_arm.items():
        sr = df_rct[(df_rct["arm_regimen"] == reg) & (df_rct["trial"] == trial_name)]
        if len(sr) != 1:
            continue
        row_r = sr.iloc[0]
        f = faers_by_reg[reg]
        nr = int(row_r["n_at_risk"])
        pooled_rct_by_reg.append({
            "regimen": reg,
            "rct_trials": trial_name,
            "rct_n_at_risk": nr,
            "rct_gi_bleed_sae_n": int(row_r["gi_bleed_sae_n"]),
            "rct_gi_bleed_sae_pct": float(row_r["gi_bleed_sae_pct"]),
            "rct_variceal_sae_n": int(row_r["variceal_sae_n"]),
            "rct_variceal_sae_pct": float(row_r["variceal_sae_pct"]),
            "rct_imh_sae_n": int(row_r["imh_sae_n"]),
            "rct_imh_sae_pct": float(row_r["imh_sae_pct"]),
            "rct_decomp_sae_n": int(row_r["decomp_sae_n"]),
            "rct_decomp_sae_pct": float(row_r["decomp_sae_pct"]),
            "rct_he_sae_n": int(row_r["he_sae_n"]),
            "rct_he_sae_pct": float(row_r["he_sae_pct"]),
            "faers_n": f["n"],
            "faers_gi_bleed_pct": f["ugh_pt_pct"],
            "faers_variceal_pct": f["ovh_pt_pct"],
            "faers_imh_pct": f["imh_explicit_pct"],
            "faers_decomp_pct": f["decomp_pct"],
            "faers_he_pct": f["he_pt_pct"],
            "endpoint_note": "single preferred term; non-overlapping safety population",
        })

    # Correlate RCT SAE incidence (%) vs FAERS reporting proportion (%) across matched regimens & domains
    df_pr = pd.DataFrame(pooled_rct_by_reg)
    # 1. Per-domain correlations across 6 matched regimens (and across 18 regimen x 3-axis pairs!)
    rct_vec_18, faers_vec_18, pair_labels_18 = [], [], []
    for _, r in df_pr.iterrows():
        for d_lbl, rc, fc in [
            ("Oesophageal varices haemorrhage", "rct_variceal_sae_pct", "faers_variceal_pct"),
            ("Immune-mediated hepatitis", "rct_imh_sae_pct", "faers_imh_pct"),
            ("Hepatic encephalopathy", "rct_he_sae_pct", "faers_he_pct"),
        ]:
            rct_vec_18.append(float(r[rc]))
            faers_vec_18.append(float(r[fc]))
            pair_labels_18.append(f"{r['regimen']}::{d_lbl}")

    def _exact_spearman(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        rho = float(stats.spearmanr(x, y).correlation)
        if len(x) < 4 or not np.isfinite(rho):
            return rho, None
        hits = total = 0
        for perm in permutations(y.tolist()):
            total += 1
            r = float(stats.spearmanr(x, perm).correlation)
            if np.isfinite(r) and abs(r) + 1e-9 >= abs(rho):
                hits += 1
        return rho, hits / total

    r_all18, p_r18 = stats.pearsonr(rct_vec_18, faers_vec_18)
    n_reg = len(df_pr)
    rct_m = np.asarray(rct_vec_18, dtype=float).reshape(n_reg, 3)
    faers_m = np.asarray(faers_vec_18, dtype=float).reshape(n_reg, 3)
    rho_all18 = float(stats.spearmanr(rct_m.ravel(), faers_m.ravel()).correlation)
    hits18 = total18 = 0
    for perm in permutations(range(n_reg)):
        total18 += 1
        r = float(stats.spearmanr(rct_m.ravel(), faers_m[list(perm)].ravel()).correlation)
        if np.isfinite(r) and abs(r) + 1e-9 >= abs(rho_all18):
            hits18 += 1
    p_rho18 = hits18 / total18
    rho_gib, p_gib = _exact_spearman(df_pr["rct_variceal_sae_pct"], df_pr["faers_variceal_pct"])
    rho_he, p_he = _exact_spearman(df_pr["rct_he_sae_pct"], df_pr["faers_he_pct"])
    rho_imh, p_imh = _exact_spearman(df_pr["rct_imh_sae_pct"], df_pr["faers_imh_pct"])

    # Direct Trial-Arm Relative Risk vs FAERS ROR benchmarks (IMbrave150, HIMALAYA, REFLECT)
    def rct_rr_pair(trial_name, arm1, arm0, col_n):
        a1 = df_rct[(df_rct["trial"] == trial_name) & (df_rct["arm_regimen"] == arm1)].iloc[0]
        a0 = df_rct[(df_rct["trial"] == trial_name) & (df_rct["arm_regimen"] == arm0)].iloc[0]
        x1, n1 = int(a1[col_n]), int(a1["n_at_risk"])
        x0, n0 = int(a0[col_n]), int(a0["n_at_risk"])
        x1a, x0a = (x1 + 0.5, x0 + 0.5) if (x1 == 0 or x0 == 0) else (float(x1), float(x0))
        rr = (x1a / n1) / (x0a / n0)
        se = math.sqrt(max(1.0 / x1a - 1.0 / n1, 0.0) + max(1.0 / x0a - 1.0 / n0, 0.0))
        return {
            "trial": trial_name, "arm1": arm1, "arm0": arm0,
            "x1": x1, "n1": n1, "pct1": round(100.0 * x1 / n1, 2),
            "x0": x0, "n0": n0, "pct0": round(100.0 * x0 / n0, 2),
            "rct_rr": round(rr, 2),
            "rct_rr_lo": round(math.exp(math.log(rr) - 1.96 * se), 2),
            "rct_rr_hi": round(math.exp(math.log(rr) + 1.96 * se), 2),
            "endpoint": {
                "gi_bleed_sae_n": "upper gastrointestinal haemorrhage",
                "variceal_sae_n": "oesophageal varices haemorrhage",
                "imh_sae_n": "immune-mediated hepatitis",
                "he_sae_n": "hepatic encephalopathy",
            }[col_n],
            "counting": "single_preferred_term_nonoverlapping_population",
            "randomized_within_trial": True,
        }

    rct_direct_benchmarks = {
        "IMbrave150_GI_Bleed": rct_rr_pair("IMbrave150", "Atezo+Bev", "Sorafenib", "gi_bleed_sae_n"),
        "IMbrave150_Variceal": rct_rr_pair("IMbrave150", "Atezo+Bev", "Sorafenib", "variceal_sae_n"),
        "HIMALAYA_GI_Bleed": rct_rr_pair("HIMALAYA", "Durva+Treme", "Sorafenib", "gi_bleed_sae_n"),
        "HIMALAYA_IMH": rct_rr_pair("HIMALAYA", "Durva+Treme", "Sorafenib", "imh_sae_n"),
        "REFLECT_HE": rct_rr_pair("REFLECT", "Lenvatinib", "Sorafenib", "he_sae_n"),
        "REFLECT_GI_Bleed": rct_rr_pair("REFLECT", "Lenvatinib", "Sorafenib", "gi_bleed_sae_n"),
        "RATIONALE301_IMH": rct_rr_pair("RATIONALE-301", "Tislelizumab", "Sorafenib", "imh_sae_n"),
    }

    # Parse verbatim FDA Drugs@FDA USPI safety benchmarks from downloaded JSON
    uspi_raw = json.loads((VAL / "fda_uspi_labels_11_products.json").read_text(encoding="utf-8"))
    uspi_benchmarks = {}
    for l in uspi_raw:
        if not l.get("found"):
            continue
        uspi_benchmarks[l["brand"]] = {
            "generic": l["generic"],
            "effective_time": l.get("effective_time"),
            "application_number": l.get("application_number", []),
            "has_boxed_warning": bool(l.get("boxed_warning")),
        }

    # Exact verbatim figures verified directly in fda_uspi_labels_11_products.json:
    uspi_verified_rates = {
        "TECENTRIQ_IMbrave150": {"effective_time": uspi_benchmarks["TECENTRIQ"]["effective_time"], "imh_mono_pct": 1.8, "imh_mono_n": "48/2616", "hypertension_ab_pct": 30.0, "hypertension_g34_ab_pct": 15.0},
        "IMJUDO_HIMALAYA_STRIDE": {"effective_time": uspi_benchmarks["IMJUDO"]["effective_time"], "imh_stride_pct": 7.5, "imh_stride_n": "29/388", "gi_perf_stride_pct": 0.1},
        "OPDIVO_YERVOY_1_3": {"effective_time": uspi_benchmarks["OPDIVO"]["effective_time"], "imh_combo_pct": 15.0, "imh_combo_n": "70/456", "imh_g3_pct": 11.0, "imh_g4_pct": 2.4, "colitis_combo_pct": 25.0, "colitis_combo_n": "115/456"},
        "LENVIMA_REFLECT": {"effective_time": uspi_benchmarks["LENVIMA"]["effective_time"], "he_lenva_pct": 8.0, "he_sora_pct": 3.0, "he_g35_lenva_pct": 5.0, "he_g35_sora_pct": 2.0, "hep_fail_g35_lenva_pct": 3.0, "hemorrhage_g35_lenva_pct": 5.0},
        "NEXAVAR_SHARP": {"effective_time": uspi_benchmarks["NEXAVAR"]["effective_time"], "variceal_bleed_pct": 2.4, "fatal_bleed_pct": 2.4},
        "CABOMETYX_POOLED": {"effective_time": uspi_benchmarks["CABOMETYX"]["effective_time"], "hemorrhage_g35_pct": 5.0},
        "STIVARGA_POOLED": {"effective_time": uspi_benchmarks["STIVARGA"]["effective_time"], "hemorrhage_all_pct": 18.2, "hemorrhage_g35_pct": 3.0},
        "TEVIMBRA_MONO": {"effective_time": uspi_benchmarks["TEVIMBRA"]["effective_time"], "imh_mono_pct": 1.3, "imh_mono_n": "30/2390"},
    }

    df_rct.to_csv(TAB / "Table3_rct_uspi_calibration.csv", index=False)

    print(f"  RCT 7-core N={tot_7_enrolled:,}, 8-expanded N={tot_8_enrolled:,}, Safety-at-risk N={tot_safety_at_risk:,}", flush=True)
    print(f"  Pooled RCT vs FAERS (18 regimen x axis pairs): Spearman rho={rho_all18:.3f} (p={p_rho18:.4g}), Pearson r={r_all18:.3f} (p={p_r18:.4g})", flush=True)
    print(f"  Direct RCT benchmarks: {json.dumps(rct_direct_benchmarks, indent=2)}", flush=True)

    # -----------------------------------------------------------------------
    # I. Freeze Complete Master Truth File (master_results.json)
    # -----------------------------------------------------------------------
    master = {
        "topic_id": "study",
        "article": "Study",
        "generated_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "faers_last_updated": bg_global.get("faers_last_updated"),
        "cohort_flow": flow,
        "regimen_summary": regimen_summary,
        "annual_trend": yr_trend,
        "whole_faers_empirical_null": whole_faers_null,
        "active_comparator_contrasts": contrasts_out,
        "contemporaneous_overlap_checks": overlap_checks,
        "tto_missingness_audit": miss_audit,
        "weibull_tto": weibull_out,
        "tto_day0_sensitivity": day0_sens,
        "tto_comparison_tests": tto_tests,
        "ddi_interactions": ddi_out,
        "channeling_bias_stratification": channeling,
        "regional_replication": regional_rep,
        "multiverse_32specs": multiverse_out,
        "rct_calibration": {
            "core_7_trials_enrolled_n": tot_7_enrolled,
            "expanded_8_trials_enrolled_n": tot_8_enrolled,
            "ctgov_posted_ae_trials_core7": "6/7",
            "ctgov_posted_ae_trials_all8": "7/8",
            "total_safety_at_risk_n": tot_safety_at_risk,
            "trial_inventory": rct_summary_by_trial,
            "arm_level_sae_rates": rct_arm_rows,
            "anchor_single_pt_rates": anchor_pt_rows,
            "pooled_by_regimen": pooled_rct_by_reg,
            "correlation_18_pairs": {
                "n_pairs": len(rct_vec_18),
                "spearman_rho": round(float(rho_all18), 3),
                "spearman_p": float(p_rho18),
                "spearman_p_method": "regimen_cluster_permutation",
                "pearson_r": round(float(r_all18), 3),
                "pearson_p": float(p_r18),
                "note": "Pairs are three single preferred terms across pivotal arms. The P value permutes regimens, not the 18 pairs independently.",
            },
            "per_domain_spearman_6regimens": {
                "ovh_rho": round(float(rho_gib), 3), "ovh_p_exact": None if p_gib is None else float(p_gib),
                "imh_rho": round(float(rho_imh), 3), "imh_p_exact": None if p_imh is None else float(p_imh),
                "he_rho": round(float(rho_he), 3), "he_p_exact": None if p_he is None else float(p_he),
                "p_method": "exact_permutation",
            },
            "direct_trial_benchmarks": rct_direct_benchmarks,
            "uspi_11_labels_metadata": uspi_benchmarks,
            "uspi_verified_safety_rates": uspi_verified_rates,
        },
        "external_database_access_audit": json.loads((VAL / "EXTERNAL_DATABASE_ACCESS_AUDIT.json").read_text(encoding="utf-8")),
    }

    (RES / "master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n[DONE] Frozen master_results.json ({(RES / 'master_results.json').stat().st_size / 1e3:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
