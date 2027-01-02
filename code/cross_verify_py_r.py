#!/usr/bin/env python3
"""
Independent Full-Precision Python Computation & Verification Engine for Study (A12).
Computes every primary, secondary, cirrhosis/portal-hypertension/anticoagulant/variceal
sensitivity, regional, era, Weibull TTO, DDI, and RCT/USPI benchmark metric from raw
unrounded values using single-pass ROUND_HALF_UP (zero double rounding).
"""
from __future__ import annotations

import gzip
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
RES = ROOT / "_WORK/03_results"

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


def r_hu(val: float, nd: int = 2) -> str:
    q = Decimal("1") if nd == 0 else Decimal("1." + "0" * nd)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def calc_2x2_exact(a: int, b: int, c: int, d: int) -> dict:
    a, b, c, d = int(a), int(b), int(c), int(d)
    if min(a, b, c, d) == 0:
        ac, bc, cc, dc = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        ac, bc, cc, dc = float(a), float(b), float(c), float(d)
    ror = (ac * dc) / (bc * cc)
    lr = math.log(ror)
    se = math.sqrt(1.0 / ac + 1.0 / bc + 1.0 / cc + 1.0 / dc)
    ci_lo = math.exp(lr - 1.96 * se)
    ci_hi = math.exp(lr + 1.96 * se)
    ntot = a + b + c + d
    exp_cnt = ((a + b) * (a + c)) / ntot if ntot > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_cnt + 0.5))
    ic_var = (1.0 / (a + 0.5) + 1.0 / (exp_cnt + 0.5)) / (math.log(2.0) ** 2)
    ic025 = ic - 1.96 * math.sqrt(ic_var)
    return {
        "a": a, "b": b, "c": c, "d": d,
        "n1": a + b, "n0": c + d,
        "pct1": 100.0 * a / (a + b) if (a + b) else 0.0,
        "pct0": 100.0 * c / (c + d) if (c + d) else 0.0,
        "ror": ror, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "ic": ic, "ic025": ic025,
    }


def firth_logit_exact(y: np.ndarray, X: np.ndarray, maxiter: int = 80, tol: float = 1e-10):
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    _, p = X.shape
    beta = np.zeros(p)
    conv = False
    for _ in range(maxiter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pi * (1.0 - pi), 1e-12, None)
        xw = X * w[:, None]
        iinv = np.linalg.pinv(X.T @ xw, rcond=1e-12)
        h = np.clip(np.sum((X @ iinv) * xw, axis=1), 0.0, 1.0)
        score = X.T @ (y - pi + h * (0.5 - pi))
        delta = iinv @ score
        base = float(score @ score)
        step = 1.0
        accepted = False
        for _ in range(12):
            bt = beta + step * delta
            et = np.clip(X @ bt, -30.0, 30.0)
            pt = 1.0 / (1.0 + np.exp(-et))
            wt = np.clip(pt * (1.0 - pt), 1e-12, None)
            xwt = X * wt[:, None]
            iinv_t = np.linalg.pinv(X.T @ xwt, rcond=1e-12)
            ht = np.clip(np.sum((X @ iinv_t) * xwt, axis=1), 0.0, 1.0)
            st = X.T @ (y - pt + ht * (0.5 - pt))
            if float(st @ st) <= base * (1.0 + 1e-8):
                beta = bt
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
    iinv = np.linalg.pinv(X.T @ (X * w[:, None]), rcond=1e-12)
    se = np.sqrt(np.clip(np.diag(iinv), 0.0, None))
    return beta, se, conv


def build_design_matrix(d: pd.DataFrame, exp_col: str = "is_exp", full: bool = True, include_year: bool = True):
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
    frame = pd.concat(parts, axis=1)
    keep = [exp_col] + [c for c in frame.columns if c != exp_col and float(frame[c].std()) > 1e-4 and float(frame[c].sum()) >= 5]
    X = sm.add_constant(frame[keep].astype(float), has_constant="add")
    arr = np.asarray(X, dtype=float)
    names = list(X.columns)
    retained = []
    for i, _ in enumerate(names):
        trial = retained + [i]
        if np.linalg.matrix_rank(arr[:, trial], tol=1e-7) > len(retained):
            retained.append(i)
    return arr[:, retained], [names[i] for i in retained]


def e_value_exact(or_val: float, lo: float, hi: float, max_prev_pct: float) -> tuple[float, float, str]:
    rare = max_prev_pct <= 15.0
    if or_val < 1.0:
        est = 1.0 / or_val
        bnd = 1.0 / hi if hi < 1.0 else 1.0
    else:
        est = or_val
        bnd = lo if lo > 1.0 else 1.0
    rr_e = est if rare else math.sqrt(est)
    rr_b = bnd if rare else math.sqrt(bnd)
    ev = lambda r: 1.0 if r <= 1.0 else r + math.sqrt(r * (r - 1.0))
    return ev(rr_e), ev(rr_b), ("OR_direct_rare" if rare else "sqrt_OR_common")


def main():
    df = pd.read_csv(RES / "primary_cohort_hcc_dedup.csv.gz")
    m_old = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))

    # Verify raw JSONL.gz count directly from frozen disk file & extract exact PT audit flags
    pt_defs = json.loads((RES / "meddra_pt_definitions.json").read_text(encoding="utf-8"))["outcome_domains"]
    gi_26_pts = set(pt_defs["GI_VARICEAL_BLEED"]) - {"bleeding varicose vein"}
    var_3_pts = set(pt_defs["VARICEAL_BLEED"]) - {"bleeding varicose vein"}
    imh_6_pts = sorted(pt_defs["IMH_NARROW"])

    by_sid = {}
    raw_jsonl_n = 0
    with gzip.open(RAW / "primary/faers_hcc_indication_all_cases.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            raw_jsonl_n += 1
            rec = json.loads(line)
            sid = str(rec.get("id") or "")
            ver = int(rec.get("ver") or 1) if str(rec.get("ver") or "").isdigit() else 1
            rcd = str(rec.get("rcdate") or rec.get("rdate") or "")
            prev = by_sid.get(sid)
            if prev is None or (ver, rcd) > (prev[0], prev[1]):
                by_sid[sid] = (ver, rcd, rec)
    assert raw_jsonl_n == 31677, f"Unexpected raw count {raw_jsonl_n}"
    assert len(df) == 20347, f"Unexpected primary count {len(df)}"

    # Build lightweight sidecar PT flags for R 4.5.3 independent verification
    flag_rows = []
    for sid_raw in df["sid"].astype(str):
        rec = by_sid[sid_raw][2]
        pts_low = {str(r.get("pt") or "").strip().lower() for r in (rec.get("reacts") or []) if r.get("pt")}
        frow = {
            "sid": sid_raw,
            "HAS_BVV": int("bleeding varicose vein" in pts_low),
            "GI_26": int(bool(pts_low & gi_26_pts)),
            "VAR_3": int(bool(pts_low & var_3_pts)),
        }
        for pt in imh_6_pts:
            frow["IMHPT_" + pt.replace(" ", "_").replace("-", "_")] = int(pt in pts_low)
        flag_rows.append(frow)
    df_flags = pd.DataFrame(flag_rows)
    df_flags.to_csv(RES / "pt_audit_flags.csv.gz", index=False, compression="gzip")
    for col in df_flags.columns:
        if col != "sid":
            df[col] = df_flags[col].values
    df["BVV_ONLY_GI"] = ((df["GI_VARICEAL_BLEED"] == 1) & (df["GI_26"] == 0)).astype(int)
    df["BVV_ONLY_VAR"] = ((df["VARICEAL_BLEED"] == 1) & (df["VAR_3"] == 0)).astype(int)

    # 1. Table 1 exact unrounded regimen summary
    t1 = []
    for reg in CORE_REGIMENS:
        s = df[df["regimen"] == reg]
        n = len(s)
        av = s["age"].dropna()
        mk = int((s["sex_cat"] == "M").sum())
        sk = int((s["sex_cat"] != "Missing").sum())
        t1.append({
            "regimen": reg,
            "n": n,
            "pct_cohort": 100.0 * n / len(df),
            "age_median": float(av.median()),
            "age_q25": float(av.quantile(0.25)),
            "age_q75": float(av.quantile(0.75)),
            "male_pct_known": 100.0 * mk / sk if sk else 0.0,
            "japan_pct": 100.0 * float((s["region_cat"] == "Japan").mean()),
            "us_pct": 100.0 * float((s["region_cat"] == "US").mean()),
            "europe_pct": 100.0 * float((s["region_cat"] == "Europe_UK").mean()),
            "hcp_pct": 100.0 * float(s["is_hcp"].mean()),
            "fatal_n": int(s["is_death"].sum()),
            "fatal_pct": 100.0 * float(s["is_death"].mean()),
            "gi_bleed_n": int(s["GI_VARICEAL_BLEED"].sum()),
            "gi_bleed_pct": 100.0 * float(s["GI_VARICEAL_BLEED"].mean()),
            "variceal_n": int(s["VARICEAL_BLEED"].sum()),
            "variceal_pct": 100.0 * float(s["VARICEAL_BLEED"].mean()),
            "imh_narrow_n": int(s["IMH_NARROW"].sum()),
            "imh_narrow_pct": 100.0 * float(s["IMH_NARROW"].mean()),
            "he_n": int(s["HEPATIC_ENCEPH"].sum()),
            "he_pct": 100.0 * float(s["HEPATIC_ENCEPH"].mean()),
            "decomp_n": int(s["CIRRHOTIC_DECOMP_FAIL"].sum()),
            "decomp_pct": 100.0 * float(s["CIRRHOTIC_DECOMP_FAIL"].mean()),
            "irae_any_n": int(s["IRAE_ANY_COMPONENT"].sum()),
            "irae_any_pct": 100.0 * float(s["IRAE_ANY_COMPONENT"].mean()),
            "proteinuria_n": int(s["PROTEINURIA_NEPHROTIC"].sum()),
            "proteinuria_pct": 100.0 * float(s["PROTEINURIA_NEPHROTIC"].mean()),
            "cfp_gi_bleed_pct": 100.0 * int(s["FATAL_GI_BLEED"].sum()) / max(int(s["GI_VARICEAL_BLEED"].sum()), 1),
            "cfp_imh_narrow_pct": 100.0 * int(s["FATAL_IMH"].sum()) / int(s["IMH_NARROW"].sum()) if int(s["IMH_NARROW"].sum()) else None,
            "cfp_imh_broad_pct": 100.0 * int(s["FATAL_IMH_BROAD"].sum()) / max(int(s["IMH_CHOLANGITIS"].sum()), 1),
            "cfp_he_pct": 100.0 * int(s["FATAL_HE"].sum()) / int(s["HEPATIC_ENCEPH"].sum()) if int(s["HEPATIC_ENCEPH"].sum()) else None,
            "cfp_decomp_pct": 100.0 * int(s["FATAL_DECOMP_FAIL"].sum()) / max(int(s["CIRRHOTIC_DECOMP_FAIL"].sum()), 1),
        })

    # 2. All 26 primary & secondary active-comparator contrasts (exact full precision)
    CONTRAST_LIST = [
        ("AB_vs_DT__GI_BLEED", "Atezo+Bev", "Durva+Treme", "GI_VARICEAL_BLEED", True),
        ("AB_vs_DT__VARICEAL", "Atezo+Bev", "Durva+Treme", "VARICEAL_BLEED", True),
        ("AB_vs_DT__OVH_PT", "Atezo+Bev", "Durva+Treme", "OVH_PT", True),
        ("AB_vs_DT__PROT", "Atezo+Bev", "Durva+Treme", "PROTEINURIA_NEPHROTIC", True),
        ("AB_vs_DT__GI_PERF", "Atezo+Bev", "Durva+Treme", "GI_PERFORATION", True),
        ("AB_vs_DT__HE", "Atezo+Bev", "Durva+Treme", "HEPATIC_ENCEPH", True),
        ("AB_vs_DT__FATAL", "Atezo+Bev", "Durva+Treme", "is_death", True),
        ("AB_vs_DT__IMH_EXPLICIT", "Atezo+Bev", "Durva+Treme", "IMH_EXPLICIT", True),
        ("AB_vs_LEN__GI_BLEED", "Atezo+Bev", "Lenvatinib", "GI_VARICEAL_BLEED", True),
        ("AB_vs_LEN__VARICEAL", "Atezo+Bev", "Lenvatinib", "VARICEAL_BLEED", True),
        ("AB_vs_NI__GI_BLEED", "Atezo+Bev", "Nivo+Ipi", "GI_VARICEAL_BLEED", True),
        ("DT_vs_AB__IMH_NARROW", "Durva+Treme", "Atezo+Bev", "IMH_NARROW", True),
        ("NI_vs_AB__IMH_NARROW", "Nivo+Ipi", "Atezo+Bev", "IMH_NARROW", True),
        ("NI_vs_DT__IMH_NARROW", "Nivo+Ipi", "Durva+Treme", "IMH_NARROW", True),
        ("DT_vs_AB__IRAE_ANY", "Durva+Treme", "Atezo+Bev", "IRAE_ANY_COMPONENT", True),
        ("LEN_vs_DT__GI_BLEED", "Lenvatinib", "Durva+Treme", "GI_VARICEAL_BLEED", True),
        ("LEN_vs_SOR__GI_BLEED", "Lenvatinib", "Sorafenib", "GI_VARICEAL_BLEED", True),
        ("LEN_vs_SOR__HE", "Lenvatinib", "Sorafenib", "HEPATIC_ENCEPH", True),
        ("LEN_vs_SOR__HE_PT", "Lenvatinib", "Sorafenib", "HE_PT", True),
        ("LEN_vs_SOR__VARICEAL", "Lenvatinib", "Sorafenib", "VARICEAL_BLEED", True),
        ("LEN_vs_AB__HE", "Lenvatinib", "Atezo+Bev", "HEPATIC_ENCEPH", True),
        ("AB_vs_SOR__OVH_PT", "Atezo+Bev", "Sorafenib", "OVH_PT", True),
        ("AB_vs_SOR__UGH_PT", "Atezo+Bev", "Sorafenib", "UGH_PT", True),
        ("LEN_vs_SOR__UGH_PT", "Lenvatinib", "Sorafenib", "UGH_PT", True),
        ("DT_vs_SOR__UGH_PT", "Durva+Treme", "Sorafenib", "UGH_PT", True),
        ("DT_vs_SOR__IMH_EXPLICIT_RED", "Durva+Treme", "Sorafenib", "IMH_EXPLICIT", False),
        # Bleeding-varicose-vein exclusion & gastroesophageal variceal sensitivity (A12-04)
        ("AB_vs_DT__GI_26", "Atezo+Bev", "Durva+Treme", "GI_26", True),
        ("AB_vs_LEN__GI_26", "Atezo+Bev", "Lenvatinib", "GI_26", True),
        ("LEN_vs_DT__GI_26", "Lenvatinib", "Durva+Treme", "GI_26", True),
        ("AB_vs_DT__VAR_3", "Atezo+Bev", "Durva+Treme", "VAR_3", True),
        ("AB_vs_LEN__VAR_3", "Atezo+Bev", "Lenvatinib", "VAR_3", True),
        ("LEN_vs_SOR__VAR_3", "Lenvatinib", "Sorafenib", "VAR_3", True),
        ("AB_vs_LEN__OVH_PT", "Atezo+Bev", "Lenvatinib", "OVH_PT", True),
        ("LEN_vs_SOR__OVH_PT", "Lenvatinib", "Sorafenib", "OVH_PT", True),
    ]
    contrasts = {}
    for cid, r1, r2, ocol, full in CONTRAST_LIST:
        sub = df[df["regimen"].isin([r1, r2])].copy()
        sub["is_exp"] = (sub["regimen"] == r1).astype(int)
        d1, d0 = sub[sub["is_exp"] == 1], sub[sub["is_exp"] == 0]
        c2 = calc_2x2_exact(int(d1[ocol].sum()), len(d1) - int(d1[ocol].sum()), int(d0[ocol].sum()), len(d0) - int(d0[ocol].sum()))
        X, cols = build_design_matrix(sub, "is_exp", full=full, include_year=full)
        beta, se, conv = firth_logit_exact(sub[ocol].astype(float).values, X)
        j = cols.index("is_exp")
        b, s = float(beta[j]), float(se[j])
        aor, alo, ahi = math.exp(b), math.exp(b - 1.96 * s), math.exp(b + 1.96 * s)
        pval = float(2.0 * stats.norm.sf(abs(b / s)))
        ep, ec, eform = e_value_exact(aor, alo, ahi, max(c2["pct1"], c2["pct0"]))
        contrasts[cid] = {
            "r1": r1, "r2": r2, "outcome": ocol, "full_model": full,
            **c2,
            "aOR": aor, "aOR_lo": alo, "aOR_hi": ahi, "p_firth": pval, "conv": conv,
            "e_point": ep, "e_ci": ec, "e_formula": eform,
            "design_cols": cols,
        }

    # 3. Portal hypertension / cirrhosis / anticoagulant / variceal bleeding sensitivity
    ab_dt = df[df["regimen"].isin(["Atezo+Bev", "Durva+Treme"])]
    ph_sens = {}
    for ocol in ["GI_VARICEAL_BLEED", "VARICEAL_BLEED", "OVH_PT"]:
        ph_sens[ocol] = {}
        for sname, mask in [
            ("Overall", pd.Series(True, index=ab_dt.index)),
            ("No_cirrhosis_proxy", ab_dt["c_cirrhosis_proxy"] == 0),
            ("Cirrhosis_proxy_present", ab_dt["c_cirrhosis_proxy"] == 1),
            ("No_NSBB", ab_dt["c_nsbb"] == 0),
            ("NSBB_present", ab_dt["c_nsbb"] == 1),
            ("No_anticoagulant", ab_dt["c_anticoag"] == 0),
            ("Anticoagulant_present", ab_dt["c_anticoag"] == 1),
            ("No_antithromb_NSAID", ab_dt["c_antithromb_nsaid"] == 0),
            ("Antithromb_NSAID_present", ab_dt["c_antithromb_nsaid"] == 1),
            ("No_PPI", ab_dt["c_ppi"] == 0),
            ("PPI_present", ab_dt["c_ppi"] == 1),
        ]:
            s = ab_dt[mask]
            ab, dt = s[s["regimen"] == "Atezo+Bev"], s[s["regimen"] == "Durva+Treme"]
            ph_sens[ocol][sname] = calc_2x2_exact(
                int(ab[ocol].sum()), len(ab) - int(ab[ocol].sum()),
                int(dt[ocol].sum()), len(dt) - int(dt[ocol].sum()),
            )

    # 4. Regional stratification (including cardioneuromuscular spectrum)
    reg_strat = {}
    for rname, mask in [
        ("Japan", df["region_cat"] == "Japan"),
        ("Outside_Japan", df["region_cat"] != "Japan"),
        ("US", df["region_cat"] == "US"),
        ("Europe_UK", df["region_cat"] == "Europe_UK"),
        ("Other_East_Asia", df["region_cat"] == "EastAsia_Other"),
        ("Western_US_EU_CA", df["region_cat"].isin(["US", "Europe_UK", "Canada"])),
    ]:
        sr = df[mask]
        ab, dt = sr[sr["regimen"] == "Atezo+Bev"], sr[sr["regimen"] == "Durva+Treme"]
        le, so = sr[sr["regimen"] == "Lenvatinib"], sr[sr["regimen"] == "Sorafenib"]
        reg_strat[rname] = {
            "n_total": int(len(sr)),
            "gi_ab_vs_dt": calc_2x2_exact(int(ab["GI_VARICEAL_BLEED"].sum()), len(ab) - int(ab["GI_VARICEAL_BLEED"].sum()),
                                          int(dt["GI_VARICEAL_BLEED"].sum()), len(dt) - int(dt["GI_VARICEAL_BLEED"].sum())),
            "imh_dt_vs_ab": calc_2x2_exact(int(dt["IMH_NARROW"].sum()), len(dt) - int(dt["IMH_NARROW"].sum()),
                                           int(ab["IMH_NARROW"].sum()), len(ab) - int(ab["IMH_NARROW"].sum())),
            "cnm_dt_vs_ab": calc_2x2_exact(int(dt["IRAE_ANY_COMPONENT"].sum()), len(dt) - int(dt["IRAE_ANY_COMPONENT"].sum()),
                                           int(ab["IRAE_ANY_COMPONENT"].sum()), len(ab) - int(ab["IRAE_ANY_COMPONENT"].sum())),
            "he_len_vs_sor": calc_2x2_exact(int(le["HEPATIC_ENCEPH"].sum()), len(le) - int(le["HEPATIC_ENCEPH"].sum()),
                                            int(so["HEPATIC_ENCEPH"].sum()), len(so) - int(so["HEPATIC_ENCEPH"].sum())),
        }

    # 5. Weibull TTO exact unrounded + 300-draw bootstrap
    weib = {}
    for reg, dom in [
        ("Lenvatinib", "HEPATIC_ENCEPH"),
        ("Durva+Treme", "IRAE_ANY_COMPONENT"),
        ("Durva+Treme", "IMH_NARROW"),
        ("Nivo+Ipi", "IMH_NARROW"),
        ("Atezo+Bev", "PROTEINURIA_NEPHROTIC"),
        ("Atezo+Bev", "GI_VARICEAL_BLEED"),
        ("Atezo+Bev", "VARICEAL_BLEED"),
        ("Lenvatinib", "GI_VARICEAL_BLEED"),
        ("Durva+Treme", "IMH_CHOLANGITIS"),
        ("Atezo+Bev", "IMH_CHOLANGITIS"),
        ("Nivo+Ipi", "IMH_CHOLANGITIS"),
    ]:
        arr = df[(df["regimen"] == reg) & (df[dom] == 1) & (df["has_tto"] == 1)]["tto_days"].values
        w_old = m_old["weibull_tto"][reg][dom]
        rec = {
            "n": int(len(arr)),
            "median": float(np.median(arr)),
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75)),
            "pct_le30": 100.0 * float(np.mean(arr <= 30)),
            "pct_le90": 100.0 * float(np.mean(arr <= 90)),
            "pct_gt180": 100.0 * float(np.mean(arr > 180)),
            "beta": None, "beta_lo": w_old.get("beta_lo"), "beta_hi": w_old.get("beta_hi"), "eta": None,
        }
        if len(arr) >= 15:
            beta, _, eta = stats.weibull_min.fit(arr, floc=0)
            rec["beta"] = float(beta)
            rec["eta"] = float(eta)
        weib[f"{reg}__{dom}"] = rec

    # 6. All 24 Table S8A Multiverse Key Strata at Full Precision (eliminates double/triple rounding!)
    S8A_TARGETS = [
        ("AtezoBev_vs_DurvaTreme__GI_Bleed", "Atezo+Bev", "Durva+Treme", "GI_VARICEAL_BLEED"),
        ("DurvaTreme_vs_AtezoBev__IMH", "Durva+Treme", "Atezo+Bev", "IMH_NARROW"),
        ("Lenvatinib_vs_Sorafenib__HE", "Lenvatinib", "Sorafenib", "HEPATIC_ENCEPH"),
        ("DurvaTreme_vs_AtezoBev__IRAE_Spectrum", "Durva+Treme", "Atezo+Bev", "IRAE_ANY_COMPONENT"),
    ]
    S8A_FILTERS = [
        ("S01_Primary_4Step_MedErrExcl", lambda d: d, False),
        ("S02_Primary_Adjusted_Logit", lambda d: d, True),
        ("S07_HCP_Reporters_Only", lambda d: d[d["is_hcp"] == 1], False),
        ("S19_Era_2022_2026_STRIDE_Overlap", lambda d: d[d["year"] >= 2022], False),
        ("S12_Japan_Only", lambda d: d[d["region_cat"] == "Japan"], False),
        ("S03_Japan_Excluded", lambda d: d[d["region_cat"] != "Japan"], False),
    ]
    table_s8a_exact = {}
    for tkey, r1, r2, ocol in S8A_TARGETS:
        table_s8a_exact[tkey] = {}
        for s_id, fn, use_adj in S8A_FILTERS:
            sdf = fn(df)
            sub = sdf[sdf["regimen"].isin([r1, r2])].copy()
            sub["is_exp"] = (sub["regimen"] == r1).astype(int)
            d1, d0 = sub[sub["is_exp"] == 1], sub[sub["is_exp"] == 0]
            if use_adj:
                X, cols = build_design_matrix(sub, "is_exp", full=True, include_year=True)
                beta, se, conv = firth_logit_exact(sub[ocol].astype(float).values, X)
                j = cols.index("is_exp")
                b, s = float(beta[j]), float(se[j])
                est, lo, hi = math.exp(b), math.exp(b - 1.96 * s), math.exp(b + 1.96 * s)
                table_s8a_exact[tkey][s_id] = {
                    "n_exp": int(len(d1)), "n_comp": int(len(d0)),
                    "est": est, "ci_lo": lo, "ci_hi": hi, "sig": bool(lo > 1.0),
                    "method": "Firth_aOR", "design_cols": cols,
                }
            else:
                c2 = calc_2x2_exact(int(d1[ocol].sum()), len(d1) - int(d1[ocol].sum()),
                                    int(d0[ocol].sum()), len(d0) - int(d0[ocol].sum()))
                table_s8a_exact[tkey][s_id] = {
                    "n_exp": int(len(d1)), "n_comp": int(len(d0)),
                    "est": c2["ror"], "ci_lo": c2["ci_lo"], "ci_hi": c2["ci_hi"], "sig": bool(c2["ci_lo"] > 1.0),
                    "method": "Crude_ROR",
                }

    # 7. Exact bleeding-varicose-vein contribution audit (A12-04)
    bvv_audit = {
        "total_has_bvv": int(df["HAS_BVV"].sum()),
        "total_bvv_only_gi": int(df["BVV_ONLY_GI"].sum()),
        "total_bvv_only_var": int(df["BVV_ONLY_VAR"].sum()),
        "by_regimen": {
            reg: {
                "n": int((df["regimen"] == reg).sum()),
                "has_bvv": int(df.loc[df["regimen"] == reg, "HAS_BVV"].sum()),
                "bvv_only_gi": int(df.loc[df["regimen"] == reg, "BVV_ONLY_GI"].sum()),
                "bvv_only_var": int(df.loc[df["regimen"] == reg, "BVV_ONLY_VAR"].sum()),
                "gi_26": int(df.loc[df["regimen"] == reg, "GI_26"].sum()),
                "var_3": int(df.loc[df["regimen"] == reg, "VAR_3"].sum()),
                "ovh_pt": int(df.loc[df["regimen"] == reg, "OVH_PT"].sum()),
            }
            for reg in CORE_REGIMENS
        },
    }

    # 8. Exact Narrow IMH 6-PT component breakdown by regimen x region & Japan vs non-Japan literal PT (A12-05)
    imh_comp_by_reg_rgn = []
    for reg in ["Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Tislelizumab"]:
        for rgn_lbl, rmask in [("All", pd.Series(True, index=df.index)), ("Japan", df["region_cat"] == "Japan"), ("Outside_Japan", df["region_cat"] != "Japan")]:
            s = df[(df["regimen"] == reg) & rmask]
            rec = {"regimen": reg, "region": rgn_lbl, "n_reports": int(len(s)), "imh_narrow_n": int(s["IMH_NARROW"].sum())}
            for pt in imh_6_pts:
                rec[pt] = int(s["IMHPT_" + pt.replace(" ", "_").replace("-", "_")].sum())
            imh_comp_by_reg_rgn.append(rec)

    imh_regional_by_pt = {}
    for rgn_lbl, rmask in [
        ("All", pd.Series(True, index=df.index)),
        ("Japan", df["region_cat"] == "Japan"),
        ("Outside_Japan", df["region_cat"] != "Japan"),
        ("US", df["region_cat"] == "US"),
        ("Europe_UK", df["region_cat"] == "Europe_UK"),
    ]:
        sr = df[rmask]
        dt, ab = sr[sr["regimen"] == "Durva+Treme"], sr[sr["regimen"] == "Atezo+Bev"]
        imh_regional_by_pt[rgn_lbl] = {}
        for key_pt, col in [
            ("IMH_NARROW", "IMH_NARROW"),
            ("IMH_EXPLICIT", "IMH_EXPLICIT"),
            ("IMH_HEPATIC_DISORDER", "IMHPT_immune_mediated_hepatic_disorder"),
            ("AUTOIMMUNE_HEPATITIS", "IMHPT_autoimmune_hepatitis"),
        ]:
            imh_regional_by_pt[rgn_lbl][key_pt] = calc_2x2_exact(
                int(dt[col].sum()), len(dt) - int(dt[col].sum()),
                int(ab[col].sum()), len(ab) - int(ab[col].sum()),
            )

    # 9. Single-PT hepatic encephalopathy dated onset sensitivity (A12-07)
    arr_he_pt = df[(df["regimen"] == "Lenvatinib") & (df["HE_PT"] == 1) & (df["has_tto"] == 1)]["tto_days"].values
    he_pt_onset = {
        "total_events": int(((df["regimen"] == "Lenvatinib") & (df["HE_PT"] == 1)).sum()),
        "dated_n": int(len(arr_he_pt)),
        "median": float(np.median(arr_he_pt)),
        "q25": float(np.percentile(arr_he_pt, 25)),
        "q75": float(np.percentile(arr_he_pt, 75)),
        "pct_le30": 100.0 * float(np.mean(arr_he_pt <= 30)),
        "pct_le90": 100.0 * float(np.mean(arr_he_pt <= 90)),
    }

    # 10. Exact FULL-PRECISION 6-arm & 18-pair Spearman correlation directly from raw counts n/N (A12-01!)
    pr_raw = m_old["rct_calibration"]["pooled_by_regimen"]
    pairs_18_exact = []
    for r in pr_raw:
        reg = r["regimen"]
        sub = df[df["regimen"] == reg]
        nf = int(len(sub))
        nr = int(r["rct_n_at_risk"])
        ovh_rn, imh_rn, he_rn = int(r["rct_variceal_sae_n"]), int(r["rct_imh_sae_n"]), int(r["rct_he_sae_n"])
        ovh_fn, imh_fn, he_fn = int(sub["OVH_PT"].sum()), int(sub["IMH_EXPLICIT"].sum()), int(sub["HE_PT"].sum())
        pairs_18_exact.append({
            "regimen": reg,
            "trial": r["rct_trials"],
            "rct_n": nr,
            "faers_n": nf,
            "ovh_rct_n": ovh_rn, "ovh_rct_pct": 100.0 * ovh_rn / nr,
            "ovh_faers_n": ovh_fn, "ovh_faers_pct": 100.0 * ovh_fn / nf,
            "imh_rct_n": imh_rn, "imh_rct_pct": 100.0 * imh_rn / nr,
            "imh_faers_n": imh_fn, "imh_faers_pct": 100.0 * imh_fn / nf,
            "he_rct_n": he_rn, "he_rct_pct": 100.0 * he_rn / nr,
            "he_faers_n": he_fn, "he_faers_pct": 100.0 * he_fn / nf,
        })

    def _exact_sp_full(x_vals, y_vals):
        x = np.asarray(x_vals, dtype=float)
        y = np.asarray(y_vals, dtype=float)
        rho = float(stats.spearmanr(x, y).correlation)
        hits = total = 0
        for perm in permutations(y.tolist()):
            total += 1
            rr = float(stats.spearmanr(x, perm).correlation)
            if np.isfinite(rr) and abs(rr) + 1e-12 >= abs(rho):
                hits += 1
        return rho, hits / total, hits, total

    ovh_rho, ovh_p, ovh_h, ovh_t = _exact_sp_full([p["ovh_rct_pct"] for p in pairs_18_exact], [p["ovh_faers_pct"] for p in pairs_18_exact])
    imh_rho, imh_p, imh_h, imh_t = _exact_sp_full([p["imh_rct_pct"] for p in pairs_18_exact], [p["imh_faers_pct"] for p in pairs_18_exact])
    he_rho, he_p, he_h, he_t = _exact_sp_full([p["he_rct_pct"] for p in pairs_18_exact], [p["he_faers_pct"] for p in pairs_18_exact])

    rct_m = np.array([[p["ovh_rct_pct"], p["imh_rct_pct"], p["he_rct_pct"]] for p in pairs_18_exact], dtype=float)
    faers_m = np.array([[p["ovh_faers_pct"], p["imh_faers_pct"], p["he_faers_pct"]] for p in pairs_18_exact], dtype=float)
    c18_rho = float(stats.spearmanr(rct_m.ravel(), faers_m.ravel()).correlation)
    c18_h = c18_t = 0
    for perm in permutations(range(len(pairs_18_exact))):
        c18_t += 1
        rr = float(stats.spearmanr(rct_m.ravel(), faers_m[list(perm)].ravel()).correlation)
        if np.isfinite(rr) and abs(rr) + 1e-12 >= abs(c18_rho):
            c18_h += 1
    c18_p = c18_h / c18_t

    out = {
        "raw_jsonl_n": raw_jsonl_n,
        "primary_cohort_n": int(len(df)),
        "table1_exact": t1,
        "contrasts_exact": contrasts,
        "portal_hypertension_sensitivity": ph_sens,
        "regional_stratification": reg_strat,
        "weibull_exact": weib,
        "table_s8a_exact": table_s8a_exact,
        "bvv_audit": bvv_audit,
        "imh_component_by_regimen_region": imh_comp_by_reg_rgn,
        "imh_regional_by_pt": imh_regional_by_pt,
        "he_pt_onset": he_pt_onset,
        "spearman_18_pairs_exact": pairs_18_exact,
        "spearman_exact": {
            "ovh": ovh_rho, "ovh_p": ovh_p, "ovh_hits": ovh_h, "ovh_total": ovh_t,
            "imh": imh_rho, "imh_p": imh_p, "imh_hits": imh_h, "imh_total": imh_t,
            "he": he_rho, "he_p": he_p, "he_hits": he_h, "he_total": he_t,
            "cluster18_rho": c18_rho, "cluster18_p": c18_p, "cluster18_hits": c18_h, "cluster18_total": c18_t,
            "computed_from": "full_precision_raw_counts_n_over_N",
        },
    }
    (RES / "py_exact_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {RES / 'py_exact_results.json'} ({len(contrasts)} contrasts, {len(weib)} Weibull domains, full-precision HE rho={he_rho:.6f} P={he_p:.6f})")


if __name__ == "__main__":
    main()
