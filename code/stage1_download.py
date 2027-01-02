#!/usr/bin/env python3
"""Stage 1 — complete real public data pull for Study (H01).

Sources (all instant-open, no login, no WAF/CAPTCHA bypass):
  1. openFDA FAERS: 100% of case-level reports carrying a drug indication of
     "HEPATOCELLULAR CARCINOMA" (limit=500 + Link-header search_after paging).
  2. openFDA Drug Labeling (USPI) for the 11 HCC systemic products.
  3. ClinicalTrials.gov v2: RATIONALE-301 (tislelizumab) added as a supplementary
     benchmark to the 7 pivotal first-line RCTs already frozen in Step 0.
Boundaries honestly recorded (not bypassed): PMDA JADER bulk CSV is gated by a
character-entry CAPTCHA; the Health Canada Vigilance bulk extract returned an
upstream 502 stream reset to non-browser clients.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
PRI = RAW / "primary"
VAL = RAW / "validation"
for d in (PRI, VAL):
    d.mkdir(parents=True, exist_ok=True)

HDR = {"User-Agent": "Mozilla/5.0 (academic pharmacovigilance research; H01)", "Accept-Encoding": "gzip"}
SAFE = ':+[]"()'


def fetch_json(url: str, timeout: int = 180, retries: int = 6):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8")), dict(r.headers.items())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, {}
            time.sleep(4.0 * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(4.0 * (attempt + 1))
    return None, {}


def slim(rec: dict) -> dict:
    pat = rec.get("patient", {}) or {}
    drugs = []
    for d in pat.get("drug", []) or []:
        ofda = d.get("openfda", {}) or {}
        drugs.append({
            "mp": d.get("medicinalproduct"),
            "ch": d.get("drugcharacterization"),
            "sd": d.get("drugstartdate"),
            "ed": d.get("drugenddate"),
            "ind": d.get("drugindication"),
            "act": (d.get("activesubstance") or {}).get("activesubstancename"),
            "gen": (ofda.get("generic_name") or [])[:3],
            "actd": d.get("actiondrug"),
        })
    ps = rec.get("primarysource") or {}
    return {
        "id": rec.get("safetyreportid"),
        "ver": rec.get("safetyreportversion"),
        "rdate": rec.get("receivedate"),
        "rcdate": rec.get("receiptdate"),
        "ctry": rec.get("occurcountry"),
        "psctry": rec.get("primarysourcecountry"),
        "qual": ps.get("qualification"),
        "rpttype": rec.get("reporttype"),
        "comp": rec.get("companynumb"),
        "ser": rec.get("serious"),
        "death": rec.get("seriousnessdeath"),
        "hosp": rec.get("seriousnesshospitalization"),
        "lt": rec.get("seriousnesslifethreatening"),
        "age": pat.get("patientonsetage"),
        "ageu": pat.get("patientonsetageunit"),
        "sex": pat.get("patientsex"),
        "narr": (pat.get("summary") or {}).get("narrativeincludeclinical"),
        "drugs": drugs,
        "reacts": [{"pt": r.get("reactionmeddrapt"), "out": r.get("reactionoutcome")} for r in pat.get("reaction", []) or []],
    }


def download_hcc_cohort():
    dest = PRI / "faers_hcc_indication_all_cases.jsonl.gz"
    meta_p = PRI / "faers_hcc_indication_download_audit.json"
    if dest.exists() and meta_p.exists() and json.loads(meta_p.read_text()).get("complete"):
        print("[CACHED] HCC cohort", flush=True)
        return
    q = 'patient.drug.drugindication:"HEPATOCELLULAR CARCINOMA"'
    url = "https://api.fda.gov/drug/event.json?search=" + urllib.parse.quote(q, safe=SAFE) + "&limit=500"
    tmp = dest.with_suffix(".tmp")
    total, got, pages, upd = 0, 0, 0, None
    seen = set()
    t0 = time.time()
    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        while url:
            res, hdrs = fetch_json(url)
            if not res:
                break
            if pages == 0:
                total = int(res["meta"]["results"]["total"])
                upd = res["meta"].get("last_updated")
            batch = res.get("results", [])
            if not batch:
                break
            for rec in batch:
                sid = rec.get("safetyreportid")
                if sid in seen:
                    continue
                seen.add(sid)
                gz.write(json.dumps(slim(rec), separators=(",", ":")) + "\n")
                got += 1
            pages += 1
            link = ""
            for k, v in hdrs.items():
                if k.lower() == "link":
                    link = v
            m = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = m.group(1) if (m and got < total) else None
            print(f"  page {pages}: {got}/{total} ({time.time() - t0:.0f}s)", flush=True)
            time.sleep(0.5)
    tmp.rename(dest)
    meta = {"query": q, "api_total": total, "downloaded_unique": got, "pages": pages,
            "faers_last_updated": upd, "complete": got >= total and total > 0,
            "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("HCC cohort:", meta, flush=True)


LABELS = [("atezolizumab", "TECENTRIQ"), ("bevacizumab", "AVASTIN"), ("durvalumab", "IMFINZI"),
          ("tremelimumab", "IMJUDO"), ("nivolumab", "OPDIVO"), ("ipilimumab", "YERVOY"),
          ("lenvatinib", "LENVIMA"), ("sorafenib", "NEXAVAR"), ("cabozantinib", "CABOMETYX"),
          ("regorafenib", "STIVARGA"), ("tislelizumab", "TEVIMBRA")]


def download_labels():
    out = VAL / "fda_uspi_labels_11_products.json"
    if out.exists():
        print("[CACHED] labels", flush=True)
        return
    labels = []
    for gen, brand in LABELS:
        rec = None
        for q in (f'openfda.brand_name:"{brand}"', f'openfda.generic_name:"{gen.upper()}"'):
            u = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(q, safe=SAFE) + "&limit=10"
            res, _ = fetch_json(u, timeout=60)
            if res and res.get("results"):
                cands = [r for r in res["results"] if brand.lower() in " ".join((r.get("openfda") or {}).get("brand_name", [])).lower()] or res["results"]
                rec = sorted(cands, key=lambda x: x.get("effective_time", ""), reverse=True)[0]
                break
            time.sleep(0.3)
        if rec is None:
            labels.append({"generic": gen, "brand": brand, "found": False})
            continue
        o = rec.get("openfda", {}) or {}
        labels.append({
            "generic": gen, "brand": brand, "found": True, "effective_time": rec.get("effective_time"),
            "set_id": rec.get("set_id"), "application_number": o.get("application_number", []),
            "boxed_warning": rec.get("boxed_warning", []),
            "indications_and_usage": rec.get("indications_and_usage", []),
            "warnings_and_cautions": rec.get("warnings_and_cautions", []) or rec.get("warnings_and_precautions", []),
            "adverse_reactions": rec.get("adverse_reactions", []),
        })
        print(f"  USPI {brand}: {rec.get('effective_time')}", flush=True)
        time.sleep(0.3)
    out.write_text(json.dumps(labels, indent=2), encoding="utf-8")


def download_rationale301():
    out = VAL / "ctgov_rationale301_NCT03412773.json"
    if out.exists():
        return
    st, _ = fetch_json("https://clinicaltrials.gov/api/v2/studies/NCT03412773", timeout=60)
    out.write_text(json.dumps(st, indent=2), encoding="utf-8")


def write_boundary_notes():
    p = VAL / "EXTERNAL_DATABASE_ACCESS_AUDIT.json"
    p.write_text(json.dumps({
        "audit_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pmda_jader": {"portal": "https://www.info.pmda.go.jp/fukusayoudb/CsvDownload.jsp",
                       "status": "Bulk CSV download gated by a character-entry CAPTCHA; not bypassed; not used."},
        "health_canada_vigilance": {"portal": "https://www.canada.ca/en/health-canada/services/drugs-health-products/medeffect-canada/adverse-reaction-database/canada-vigilance-online-database-data-extract.html",
                                    "zip": "https://www.canada.ca/content/dam/hc-sc/migration/hc-sc/dhp-mps/alt_formats/zip/medeff/databasdon/extract_extrait.zip",
                                    "status": "Non-browser GET returned HTTP 502 upstream stream reset; not bypassed; not used."},
        "consequence": "Regional replication performed within FAERS (US, Japan, Europe, other occurrence countries) plus randomized-trial and label benchmarks.",
    }, indent=2), encoding="utf-8")


def update_manifest():
    files = []
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt") and not p.name.endswith(".tmp") and p.name != ".DS_Store":
            files.append({"rel_path": str(p.relative_to(RAW)), "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    tb = sum(f["bytes"] for f in files)
    (RAW / "DATA_MANIFEST.json").write_text(json.dumps({"topic_id": "H01", "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                        "file_count": len(files), "total_mb": round(tb / 1e6, 2), "files": files}, indent=2), encoding="utf-8")
    (RAW / "SHA256SUMS.txt").write_text("\n".join(f"{f['sha256']}  {f['rel_path']}" for f in files) + "\n", encoding="utf-8")
    print(f"MANIFEST: {len(files)} files {tb / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    download_labels()
    download_rationale301()
    write_boundary_notes()
    download_hcc_cohort()
    update_manifest()
