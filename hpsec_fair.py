# -*- coding: utf-8 -*-
"""
HPSEC Suite — FAIR open-data export (Frictionless Data Package)
================================================================

Generates a self-describing, machine-readable open dataset from a processed
sequence, following the Frictionless "Tabular Data Package" spec:

    RESULTATS/
    ├── results_SEC.csv            one row per sample: identity + ppm + DOC/DAD fractions
    │                              + processing provenance (injection, smoothing, baseline,
    │                              delay, calibration, volume, anomalies)
    ├── traces/{sample}_{date}_SEC.csv
    │                              time-resolved chromatogram. COLUMN: time + DOC + DAD
    │                              wavelengths. BP: DAD spectrum at the peak maximum.
    ├── datapackage.json           Frictionless descriptor: resources + field schema
    │                              (name/type/unit/description) + provenance + metadata
    └── README.txt                 human-readable overview (English)

All identifiers, column names, descriptions and documentation are in ENGLISH, as
required for internationally reusable open data. Encoding UTF-8, decimal point
'.', dates ISO 8601, CSV delimiter ','.
"""
import os
import csv
import glob
import json
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hpsec_version import SUITE_VERSION

TECHNIQUE = "HPSEC"                # High-Performance Size-Exclusion Chromatography
FRACTIONS = ["BioP", "HS", "BB", "SB", "LMW"]   # LC-OCD-style DOC fractions
FRACTION_LABEL = {
    "BioP": "Biopolymers", "HS": "Humic substances", "BB": "Building blocks",
    "SB": "Low-MW acids", "LMW": "Low-MW neutrals",
}
CSV_SEP = ","


# --------------------------------------------------------------------------- #
def _atomic_write(path, text):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _num(v, nd=None):
    """Return a JSON/CSV-safe number or empty string (never text-in-number)."""
    if v is None:
        return ""
    try:
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return ""
        return round(f, nd) if nd is not None else f
    except (TypeError, ValueError):
        return ""


def _sel_doc_replica(sample):
    from hpsec_results import selected_doc
    return selected_doc(sample)[1]


def _dad_columns(df_dad):
    """Return (columns_list, is_dataframe) for a df_dad that may be a DataFrame or dict."""
    if df_dad is None:
        return None, False
    if hasattr(df_dad, "columns"):
        return list(df_dad.columns), True
    if isinstance(df_dad, dict):
        return list(df_dad.keys()), False
    return None, False


def _col_series(df_dad, col, is_df):
    return np.asarray(df_dad[col] if is_df else df_dad[col], dtype=float)


def _find_time_col(cols):
    return next((c for c in cols if "time" in str(c).lower()), None)


def _find_wl_col(cols, wl):
    for c in cols:
        cs = str(c)
        if cs == str(wl) or cs == f"A{wl}" or cs == f"{wl}.0":
            return c
    for c in cols:
        try:
            if abs(float(str(c)) - wl) < 1.0:
                return c
        except (ValueError, TypeError):
            pass
    return None


# --------------------------------------------------------------------------- #
# Provenance (per-sample processing recipe)
# --------------------------------------------------------------------------- #
def _provenance(sample, config, net_delay_min):
    rep = _sel_doc_replica(sample)
    sel = sample.get("selected") or {}
    q = sample.get("quantification") or {}
    chrom = {}
    try:
        chrom = config.get_section("chromatogram") if hasattr(config, "get_section") else {}
    except Exception:
        chrom = {}
    anomalies = rep.get("anomalies") or []
    anom_codes = ";".join(
        (a.get("code", "") if isinstance(a, dict) else str(a)) for a in anomalies)
    # Bloc de procedència persistit per mostra (font única, v2.3)
    prov = rep.get("provenance") or {}
    align = prov.get("alignment") or {}
    base = prov.get("baseline") or {}
    smooth = prov.get("smoothing") or {}
    repair = prov.get("repair") or {}
    pbound = prov.get("peak_boundaries") or {}
    rep_d = repair.get("direct") or {}
    bd = base.get("direct") or {}
    _nd = align.get("net_delay_min")
    ret = prov.get("retention_align") or {}
    _ret_applied = bool(ret.get("applied"))
    _req = prov.get("repesca_equivalence") or {}
    return {
        "injection_index": rep.get("injection_index"),
        "doc_replica": q.get("selected_replica") if q.get("decision") else sel.get("doc"),
        "doc_decision": q.get("decision"),
        "doc_reason": q.get("reason"),
        "doc_contributors": "|".join((q.get("composition") or {}).get("source_replicas") or q.get("contributors") or []),
        "doc_repairs": "|".join(q.get("repaired_replicas") or []),
        "doc_composition": json.dumps(q.get("composition") or {},default=str),
        "doc_area_method": q.get("area_method") or "",
        "doc_trace_replica": _trace_key(sample),
        "doc_replica_values": json.dumps({k: v.get("ppm_direct") for k, v in
                                         (q.get("per_replica") or {}).items()}),
        "doc_exclusions": json.dumps(q.get("excluded_replicas") or {}),
        "calibration_status": (q.get("curve") or {}).get("status"),
        "calibration_reason": (q.get("curve") or {}).get("reason"),
        "provisional_ppm": _num(q.get("provisional_ppm"), 6),
        "dad_replica": sel.get("dad"),
        # Alineació temporal (abans no quedava registrada enlloc)
        "shift_direct_min": _num(align.get("shift_direct_min"), 4),
        # Alineació de retenció entre seqüències (ancorada al KHP a 254 nm): el
        # temps de les traces ja ve desplaçat per aquest delta; aquí es documenta.
        "retention_shift_min": _num(ret.get("delta_t"), 4) if _ret_applied else 0,
        "retention_khp_obs_min": _num(ret.get("t_khp_obs"), 3) if _ret_applied else None,
        "retention_khp_ref_min": _num(ret.get("t_khp_ref"), 3) if _ret_applied else None,
        "net_delay_min": _num(_nd if _nd is not None else net_delay_min, 3),
        "smoothing_method": smooth.get("method") or "Savitzky-Golay",
        "smoothing_window": smooth.get("window") or chrom.get("smoothing_window"),
        "smoothing_order": smooth.get("polyorder") or chrom.get("smoothing_order"),
        "baseline_method": base.get("method") or "statistical-mode",
        "baseline_value_direct": (_num(bd.get("value"), 4)
                                  if bd.get("type") == "scalar" else None),
        "peak_boundary_method": pbound.get("method"),
        "rf_mass_cal_doc": q.get("rf_mass_cal_used"),
        "intercept_doc": q.get("intercept"),
        "volume_uL": q.get("volume_uL") or rep.get("inj_volume"),
        "volume_source": q.get("volume_source") or (prov.get("volume") or {}).get("source_import"),
        "calibration_source": q.get("calibration_source"),
        # QUINA recta i QUIN règim (abans només un fingerprint de seqüència)
        "calibration_id_doc": q.get("calibration_id_direct"),
        "regime_id": q.get("regime_id"),
        "repaired": bool(sample.get("repaired") or rep_d.get("applied")),
        "repaired_direct": bool(rep_d.get("applied")),
        # Repesca: el DOC d'aquesta mostra no és una mesura Direct real sinó una
        # recuperació estimada des del senyal UIB (mostra sense DOC Direct).
        "doc_recovered_from_uib": bool(rep.get("recovered_from_uib")
                                       or sample.get("recovered_from_uib")),
        # Guardià de la repesca: equivalència Direct↔UIB MESURADA dins la seq, per
        # validar el factor nominal (sens/1000) amb què s'ha recuperat el Direct.
        "doc_repesca_factor_nominal": _num(_req.get("nominal_factor"), 4),
        "doc_repesca_factor_reference": _num(_req.get("k_reference"), 4),
        "doc_repesca_reference_source": _req.get("reference_source"),
        "doc_repesca_r2": _num(_req.get("r2"), 4),
        "doc_repesca_n_reference": _req.get("n_reference"),
        "doc_repesca_validated": (bool(_req.get("validated"))
                                  if _req.get("k_reference") is not None else None),
        "anomalies": anom_codes,
    }


# --------------------------------------------------------------------------- #
# results_SEC.csv  (one row per sample)
# --------------------------------------------------------------------------- #
def _results_columns(target_wls):
    """Ordered list of (name, type, unit, description) for the results resource."""
    cols = [
        ("sequence", "string", "", "Sequence (run) identifier"),
        ("analysis_date", "date", "", "Date of instrumental analysis (ISO 8601)"),
        ("technique", "string", "", "Analytical technique"),
        ("mode", "string", "", "Chromatographic mode: COLUMN (size separation) or BP (bypass)"),
        ("sample", "string", "", "Sample name"),
        ("sample_type", "string", "", "SAMPLE, BLANK, CONTROL or KHP (standard)"),
        ("doc_decision", "string", "", "mean, composed, single, excluded or pending"),
        ("doc_reason", "string", "", "Reason for the DOC decision"),
        ("doc_contributors", "string", "", "Replica keys contributing to the result"),
        ("doc_repairs", "string", "", "Replicas with a repaired DOC peak"),
        ("doc_composition", "string", "", "Composition method, source order and requested segments"),
        ("doc_area_method", "string", "", "Integration method for the selected signal"),
        ("doc_trace_replica", "string", "", "Single DOC trace shown, even when the result is a mean"),
        ("doc_replica_values", "string", "", "Diagnostic ppm by replicate, not final results"),
        ("doc_exclusions", "string", "", "Excluded replicates and reasons"),
        ("calibration_status", "string", "", "applicable, retrospective, review or blocked"),
        ("calibration_reason", "string", "", "Justification for applying or holding the curve"),
        ("provisional_ppm", "number", "mg C/L", "Preview only, not a released concentration"),
        ("valid", "boolean", "", "Whether the selected replica passed quality checks"),
        ("conc_ppm_doc", "number", "mg C/L", "DOC concentration from the direct TOC signal"),
        ("doc_area_total", "number", "a.u.*min", "Total integrated DOC peak area"),
    ]
    for fr in FRACTIONS:
        cols.append((f"doc_{fr.lower()}_area", "number", "a.u.*min",
                     f"DOC area of the {FRACTION_LABEL[fr]} fraction"))
        cols.append((f"doc_{fr.lower()}_pct", "number", "%",
                     f"DOC {FRACTION_LABEL[fr]} as percent of total DOC area"))
    cols += [
        ("salt_area", "number", "a.u.*min",
         "Baseline step (salt de linia base) of the sequence: mean DOC area 32-77 min above the "
         "pre-injection baseline in the valid blanks. It is INCLUDED in doc_area_total, "
         "doc_lmw_area and conc_ppm_doc (COLUMN only; BioP/HS/BB/SB end before 32 min)"),
        ("salt_ppm_eq", "number", "mg C/L",
         "salt_area expressed as equivalent DOC: salt_area / KHP area per ppm of the sequence "
         "(or of the active calibration if the sequence has no KHP)"),
        ("flag_salt_linia_base", "boolean", "",
         "True if a baseline step was detected and salt_ppm_eq exceeds the configured threshold: "
         "LMW and total DOC include that background"),
        ("salt_note", "string", "", "Baseline-step note (minutes measured in this sequence)"),
    ]
    for fr in FRACTIONS:
        cols.append((f"a254_{fr.lower()}_area", "number", "mAU*min",
                     f"UV254 area of the {FRACTION_LABEL[fr]} fraction"))
    for wl in target_wls:
        cols.append((f"a{wl}_total", "number", "mAU*min",
                     f"Total integrated UV{wl} nm peak area"))
    # provenance
    prov = [
        ("injection_index", "integer", "", "Index of the injection used"),
        ("doc_replica", "string", "", "Selected DOC replica"),
        ("dad_replica", "string", "", "Selected DAD (UV) replica"),
        ("doc_rows", "string", "", "Source of the DOC-Direct trace: MasterFile sheet and row range (from the import manifest)"),
        ("uib_file", "string", "", "UIB (DOC) raw file assigned at import to the selected DOC replica (path relative to the sequence)"),
        ("dad_file", "string", "", "DAD raw file (Export3d or DAD1A) assigned at import to the selected DAD replica (path relative to the sequence)"),
        ("shift_direct_min", "number", "min", "Time-shift applied to the DOC-Direct signal during alignment"),
        ("retention_shift_min", "number", "min", "KHP-anchored retention shift added to the trace time axis so all sequences share a common KHP position across the column lifetime (COLUMN only; 0 if not applied)"),
        ("retention_khp_obs_min", "number", "min", "Observed KHP apex (254 nm) in this sequence before alignment"),
        ("retention_khp_ref_min", "number", "min", "Reference KHP apex (254 nm) all sequences are aligned to"),
        ("net_delay_min", "number", "min", "Applied HPLC-to-TOC time offset"),
        ("smoothing_method", "string", "", "Signal smoothing method"),
        ("smoothing_window", "integer", "points", "Savitzky-Golay window length"),
        ("smoothing_order", "integer", "", "Savitzky-Golay polynomial order"),
        ("baseline_method", "string", "", "Baseline estimation method"),
        ("baseline_value_direct", "number", "a.u.", "DOC-Direct baseline offset subtracted (if scalar)"),
        ("peak_boundary_method", "string", "", "Peak integration-limit method"),
        ("rf_mass_cal_doc", "number", "a.u.*min/ug", "Response factor used for DOC quantification"),
        ("intercept_doc", "number", "a.u.*min", "Calibration intercept used for DOC"),
        ("volume_uL", "number", "uL", "Injection volume used for quantification"),
        ("volume_source", "string", "", "Origin of the injection volume (manifest/0-INFO/calibration/assumed)"),
        ("calibration_source", "string", "", "Origin of the calibration applied"),
        ("calibration_id_doc", "string", "", "Identifier of the DOC calibration curve applied"),
        ("regime_id", "string", "", "Instrumental regime (comparability block) of the sequence"),
        ("repaired", "boolean", "", "Whether any peak apex was repaired"),
        ("repaired_direct", "boolean", "", "Whether the DOC-Direct peak apex was repaired"),
        ("doc_recovered_from_uib", "boolean", "", "Whether conc_ppm_doc was recovered (estimated) from the UIB signal because the sample had no direct DOC signal"),
        ("doc_repesca_factor_nominal", "number", "", "Nominal Direct/UIB factor used by the recovery (UIB sensitivity / 1000); the recovered value always uses this"),
        ("doc_repesca_factor_reference", "number", "", "Measured Direct/UIB equivalence used only to VALIDATE the nominal factor (never to correct it)"),
        ("doc_repesca_reference_source", "string", "", "Source of the validation reference: khp, dual_samples, prev_seq_khp:<seq>, or none"),
        ("doc_repesca_r2", "number", "", "R-squared of the Direct=k*UIB fit when the reference is a multi-point consensus"),
        ("doc_repesca_n_reference", "integer", "", "Number of points backing the validation reference"),
        ("doc_repesca_validated", "boolean", "", "Whether the nominal recovery factor agrees with the measured equivalence (validation only; no correction applied)"),
        ("anomalies", "string", "", "Semicolon-separated quality anomaly codes"),
    ]
    return cols + prov


def _trace_key(sample):
    from hpsec_results import selected_doc
    key, _ = selected_doc(sample)
    # El manifest pot identificar la injecció encara que no hi hagi arrays carregats.
    return key if key in (sample.get("replicas") or {}) and key.lower() not in ("none", "comp", "cap") else None


def _results_row(sample_name, sample, seq_name, seq_date, mode, target_wls,
                 config, net_delay_min, seq_path=None):
    is_light = sample.get("analysis_type") == "light"
    rep = _sel_doc_replica(sample)
    q = sample.get("quantification") or {}
    sel = sample.get("selected") or {}
    is_invalid = (not q or q.get("valid") is False or sel.get("doc") == "none"
                  or sample.get("sample_valid") is False
                  or sample.get("skip_quantification", False))
    from hpsec_results import final_doc
    dad_key = sel.get("dad", sel.get("doc"))
    areas = ((sample.get("replicas") or {}).get(dad_key) or {}).get("areas") or {}
    doc = final_doc(sample)
    a254 = areas.get("A254") or {}
    stype = (sample.get("sample_type")
             or rep.get("sample_type", "BLANK" if is_light else "SAMPLE"))

    row = {
        "sequence": seq_name, "analysis_date": seq_date, "technique": TECHNIQUE,
        "mode": mode, "sample": sample_name, "sample_type": stype,
        "valid": ("" if is_light else (not is_invalid)),
        "conc_ppm_doc": None if is_invalid else _num(
            q.get("concentration_ppm_direct", q.get("concentration_ppm")), 6),
        "doc_area_total": _num(doc.get("total"), 3),
    }
    total_doc = doc.get("total") or 0
    for fr in FRACTIONS:
        row[f"doc_{fr.lower()}_area"] = _num(doc.get(fr), 3)
        pct = doc.get(f"{fr}_pct")
        if pct is None and total_doc and doc.get(fr) is not None:
            pct = 100.0 * doc.get(fr) / total_doc
        row[f"doc_{fr.lower()}_pct"] = _num(pct, 2)
    st = sample.get("baseline_step") or {}
    row["salt_area"] = _num(st.get("salt_area"), 1)
    row["salt_ppm_eq"] = _num(st.get("salt_ppm_eq"), 3)
    row["flag_salt_linia_base"] = "" if not st else bool(st.get("flag_salt_linia_base"))
    row["salt_note"] = st.get("note") or ""
    for fr in FRACTIONS:
        row[f"a254_{fr.lower()}_area"] = _num(a254.get(fr), 3)
    for wl in target_wls:
        row[f"a{wl}_total"] = _num((areas.get(f"A{wl}") or {}).get("total"), 3)
    row.update(_provenance(sample, config, net_delay_min))
    row.update(_file_provenance(seq_path, sample_name, dict(sel, doc=_trace_key(sample))))
    return row


# --------------------------------------------------------------------------- #
# Per-sample trace CSV
# --------------------------------------------------------------------------- #
_MANIFEST_CACHE = {}


def _load_manifest(seq_path):
    """import_manifest.json de la SEQ (cache per execució); {} si no n'hi ha."""
    if not seq_path:
        return {}
    man_path = os.path.join(seq_path, "CHECK", "data", "import_manifest.json")
    if man_path not in _MANIFEST_CACHE:
        try:
            with open(man_path, encoding="utf-8") as fh:
                _MANIFEST_CACHE[man_path] = json.load(fh)
        except Exception:
            _MANIFEST_CACHE[man_path] = None
    return _MANIFEST_CACHE.get(man_path) or {}


def _file_provenance(seq_path, sample_name, sel):
    """doc_rows / uib_file (rèplica DOC) i dad_file (rèplica DAD) del manifest."""
    out = {"doc_rows": "", "uib_file": "", "dad_file": ""}
    man = _load_manifest(seq_path)
    if not man:
        return out
    from hpsec_import import manifest_provenance_rows
    key = ("_prov", seq_path)
    if key not in _MANIFEST_CACHE:
        _MANIFEST_CACHE[key] = manifest_provenance_rows(man, seq_path, changes=[])
    rows = {(r["sample"], r["replica"]): r for r in _MANIFEST_CACHE[key]}
    doc_rep, dad_rep = str(sel.get("doc", "1")), str(sel.get("dad", sel.get("doc", "1")))
    rd = rows.get((sample_name, doc_rep))
    if rd and doc_rep != "none":
        out["doc_rows"] = rd["doc_rows"]
        out["uib_file"] = rd["uib_file"]
    ra = rows.get((sample_name, dad_rep))
    if ra and dad_rep != "none":
        out["dad_file"] = ra["dad_file"]
    return out


def _assigned_dad_path(seq_path, sample_name, replica, rep=None):
    """Path of the DAD file ASSIGNED to (sample, replica) at import.

    Source of truth: the replica's 'dad_export3d_path' if present, else the import
    manifest (CHECK/data/import_manifest.json, single matcher). No search."""
    p = (rep or {}).get("dad_export3d_path")
    if p:
        return p
    if not seq_path:
        return None
    man = _load_manifest(seq_path)
    for s in man.get("samples", []):
        if s.get("name") != sample_name:
            continue
        for r in s.get("replicas", []):
            if str(r.get("replica")) != str(replica):
                continue
            d = r.get("dad") or {}
            if d.get("source") == "export3d" and d.get("file"):
                return os.path.join(seq_path, "Export3d", d["file"])
    return None


def _read_export3d_full(dad_path):
    """Read the full DAD spectrum (all acquired wavelengths) from the raw Export3d
    CSV ASSIGNED to the injection at import (single matcher; path carried in the
    replica as 'dad_export3d_path'). Returns (t, [(wl_int, y_array), ...]) or None.

    No file search here (no wildcard): without an assigned Export3d path (e.g. the
    DAD came from DAD1A, single wavelength) the caller falls back to the in-memory
    wavelengths. Export3d files: UTF-16, first column = time, rest = wavelengths."""
    if not dad_path or not os.path.isfile(dad_path):
        return None
    if os.path.basename(os.path.dirname(dad_path)).lower() != "export3d":
        return None
    cands = [dad_path]
    df = None
    for enc in ("utf-16", "utf-16-le", "utf-8"):
        try:
            df = pd.read_csv(cands[0], encoding=enc)
            break
        except Exception:
            continue
    if df is None or df.shape[1] < 2:
        return None
    cols = list(df.columns)
    try:
        t = np.asarray(df[cols[0]], dtype=float)
    except (ValueError, TypeError):
        return None
    wls = []
    for c in cols[1:]:
        try:
            wl = int(round(float(str(c))))
        except (ValueError, TypeError):
            continue
        try:
            wls.append((wl, np.asarray(df[c], dtype=float)))
        except (ValueError, TypeError):
            continue
    return (t, wls) if wls else None


def _write_trace(path, sample_name, sample, mode, target_wls, seq_path):
    """COLUMN: one CSV with time + DOC + ALL DAD wavelengths, downsampled onto the
    DOC time grid (interp). Falls back to the 6 in-memory wavelengths if the raw
    Export3d is unavailable. BP: the full UV spectrum at the peak maximum.

    Returns the sorted list of wavelength integers written (for the schema)."""
    rep = _sel_doc_replica(sample)
    sel = sample.get("selected") or {}
    dad_rep = (sample.get("replicas") or {}).get(sel.get("dad", sel.get("doc", "1")), {}) or {}
    _dad_rep_key = sel.get("dad", sel.get("doc", "1"))
    ex = _read_export3d_full(_assigned_dad_path(seq_path, sample_name, _dad_rep_key, dad_rep))

    if mode == "BP":
        rows = [["wavelength_nm", "absorbance_mAU"]]
        pk = rep.get("peak_info") or {}
        tmax = pk.get("t_max")
        wl_out = []
        if ex:
            t_dad, wls = ex
            imax = int(np.argmin(np.abs(t_dad - tmax))) if tmax is not None else len(t_dad) // 2
            for wl, y in wls:
                rows.append([wl, _num(y[imax], 5)])
                wl_out.append(wl)
        _write_rows(path, rows)
        return wl_out

    # COLUMN
    from hpsec_native import doc_axis
    t_doc = doc_axis(rep)
    y_doc = rep.get("y_doc_net")
    if t_doc is None or y_doc is None:
        return []
    t_doc = np.asarray(t_doc, dtype=float)
    # Alineacio de retencio (ancorada al KHP): si la seq te desplaçament aplicat,
    # el temps EXPORTAT s'alinea (t + delta_t) perque tots els cromatogrames de
    # la vida de la columna quedin a la mateixa posicio. La interpolacio DAD es
    # fa sobre el t_doc CRU; nomes es desplaça l'etiqueta de temps (desplaçament
    # rigid). delta_t i la referencia queden documentats a results_SEC/datapackage.
    _ra = (rep.get("provenance") or {}).get("retention_align") or {}
    _dt = float(_ra.get("delta_t") or 0.0) if _ra.get("applied") else 0.0
    t_out = (t_doc + _dt) if _dt else t_doc
    header = ["time_min", "doc"]
    data = [t_out, np.asarray(y_doc, dtype=float)]
    wl_out = []
    if ex:
        t_dad, wls = ex
        for wl, y in wls:
            data.append(np.interp(t_doc, t_dad, y, left=np.nan, right=np.nan))
            header.append(f"a{wl}")
            wl_out.append(wl)
    else:
        # Fallback: the 6 wavelengths kept in memory (df_dad)
        df_dad = dad_rep.get("df_dad")
        cols, is_df = _dad_columns(df_dad)
        if cols:
            tcol = _find_time_col(cols)
            t_dad = _col_series(df_dad, tcol, is_df) if tcol is not None else None
            for wl in target_wls:
                wc = _find_wl_col(cols, wl)
                if wc is not None and t_dad is not None:
                    data.append(np.interp(t_doc, t_dad, _col_series(df_dad, wc, is_df),
                                          left=np.nan, right=np.nan))
                    header.append(f"a{wl}")
                    wl_out.append(wl)
    rows = [header]
    for i in range(len(t_doc)):
        rows.append([_num(col[i], 5) for col in data])
    _write_rows(path, rows)
    return wl_out


_SIGNAL_FIELDS = [
    ("sample","string","","Sample name"),
    ("decision","string","","DOC selection"),
    ("segment","integer","","Integrate separately within each sample and segment"),
    ("time_min","number","min","Time used for integration, before export alignment"),
    ("doc","number","a.u.","Selected net DOC signal"),
]


def _signal_rows(groups):
    from hpsec_results import selected_doc
    yield [c[0] for c in _SIGNAL_FIELDS]
    for name,group in sorted(groups.items()):
        q = group.get("quantification") or {}
        kind = q.get("decision")
        if kind not in ("mean","single","composed") or not q.get("valid"):
            continue
        _,rep = selected_doc(group)
        trace = q.get("mean_trace") if kind=="mean" else q.get("single_trace")
        if kind=="composed":
            comp = rep.get("timeout_composition")
            trace = comp.get("trace") if isinstance(comp,dict) else None
        if not trace and kind=="single" and rep.get("t_doc") is not None and rep.get("y_doc_net") is not None:
            from hpsec_native import doc_axis
            trace = {"segments":[dict(t_min=doc_axis(rep),doc=rep["y_doc_net"])]}
        for i,part in enumerate((trace or {}).get("segments",[]),1):
            for t,y in zip(part["t_min"],part["doc"],strict=True):
                yield [name,kind,i,float(t),float(y)]


def _write_rows(path, rows):
    import io
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=CSV_SEP, lineterminator="\n")
    w.writerows(rows)
    _atomic_write(path, buf.getvalue())


# --------------------------------------------------------------------------- #
# datapackage.json + README
# --------------------------------------------------------------------------- #
def _iso_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _slug(s):
    return "".join(c.lower() if c.isalnum() else "-" for c in str(s)).strip("-")


def _build_datapackage(seq_name, seq_date, mode, target_wls, results_cols,
                       trace_resources, calibration_data, config, regime=None):
    def fields(colspec):
        out = []
        for name, typ, unit, desc in colspec:
            f = {"name": name, "type": typ, "description": desc}
            if unit:
                f["unit"] = unit
            out.append(f)
        return out

    trace_field_spec = [("time_min", "number", "min", "Elution time")]
    trace_field_spec.append(("doc", "number", "a.u.", "Baseline-corrected DOC signal"))
    for wl in target_wls:
        trace_field_spec.append((f"a{wl}", "number", "mAU", f"UV absorbance at {wl} nm"))
    bp_field_spec = [
        ("wavelength_nm", "integer", "nm", "UV wavelength"),
        ("absorbance_mAU", "number", "mAU", "UV absorbance at the peak maximum"),
    ]

    resources = [{
        "name": "results",
        "path": "results_SEC.csv",
        "format": "csv", "mediatype": "text/csv", "encoding": "utf-8",
        "dialect": {"delimiter": CSV_SEP},
        "schema": {"fields": fields(results_cols),
                   "primaryKey": ["sample"]},
        "description": ("One row per sample: identity, DOC concentration, DOC and "
                        "UV fraction areas, and full processing provenance."),
    }]
    resources.append({
        "name":"selected-doc","path":"signals/doc_selected.csv","format":"csv",
        "mediatype":"text/csv","encoding":"utf-8","dialect":{"delimiter":CSV_SEP},
        "schema":{"fields":fields(_SIGNAL_FIELDS)},
        "description":"Selected DOC segments for released concentrations, in integration coordinates."
    })
    for res in trace_resources:
        resources.append({
            "name": res["name"], "path": res["path"],
            "format": "csv", "mediatype": "text/csv", "encoding": "utf-8",
            "dialect": {"delimiter": CSV_SEP},
            "schema": {"fields": fields(bp_field_spec if mode == "BP" else trace_field_spec)},
            "description": res["description"],
        })

    cal = {}
    if calibration_data:
        for k in ("rf_mass_cal", "intercept", "r2", "n_points", "calibration_date"):
            if k in calibration_data:
                cal[k] = calibration_data[k]

    return {
        "name": _slug(f"hpsec-sec-{seq_name}-{seq_date}"),
        "title": f"HPSEC-SEC dataset — {seq_name}",
        "description": (
            "Open dataset of a High-Performance Size-Exclusion Chromatography (HPSEC) "
            "run with DOC (TOC) and DAD (UV) detection. Contains per-sample DOC/UV "
            "concentrations and fraction areas, time-resolved chromatograms, and the "
            "full processing provenance for each sample."),
        "created": _iso_now(),
        "keywords": ["HPSEC", "SEC", "DOC", "TOC", "DAD", "UV", "chromatography",
                     "dissolved organic carbon", "water"],
        "licenses": [{"name": "CC-BY-4.0",
                      "title": "Creative Commons Attribution 4.0",
                      "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "hpsec": {
            "suite_version": SUITE_VERSION,
            "sequence": seq_name,
            "analysis_date": seq_date,
            "mode": mode,
            "calibration": calibration_data if (calibration_data or {}).get("status") else cal,
            **({"regime": regime} if regime else {}),
        },
        "resources": resources,
    }


def _readme_text(seq_name, seq_date, mode, n_samples):
    return f"""HPSEC-SEC OPEN DATASET
======================

Sequence : {seq_name}
Date     : {seq_date}
Mode     : {mode}
Samples  : {n_samples}
Generated: {_iso_now()} by HPSEC Suite v{SUITE_VERSION}

WHAT THIS IS
------------
An open, machine-readable dataset from a High-Performance Size-Exclusion
Chromatography (HPSEC) analysis with DOC (TOC) and DAD (UV) detection.
It follows the Frictionless "Tabular Data Package" specification: every table
is a plain CSV and 'datapackage.json' describes each column (name, type, unit,
description) plus the processing provenance and calibration used.

FILES
-----
  results_SEC.csv        One row per sample. Sample identity, DOC
                         concentration (mg C/L), DOC and UV fraction areas,
                         and the processing recipe (injection, smoothing,
                         baseline, delay, calibration, volume, anomalies).
                         Reported concentration = conc_ppm_doc (direct TOC
                         signal).
  signals/doc_selected.csv
                         Net DOC used for quantification in COLUMN and BP.
                         Integrate each segment separately. Never join gaps.
  traces/                Diagnostic trace for one replica per sample.
                         COLUMN mode: columns are time_min, doc and one column
                         per UV wavelength (a220 ... a362).
                         BP mode: the UV spectrum at the peak maximum
                         (wavelength_nm, absorbance_mAU).
  datapackage.json       Frictionless descriptor: field schema, units, provenance
                         and dataset metadata (license, version, calibration).
  README.txt             This file.

CONVENTIONS
-----------
  Encoding UTF-8 . Decimal separator '.' . CSV delimiter ',' . Dates ISO 8601.
  Empty cell = not available / not applicable (never a text placeholder).

HOW TO LOAD
-----------
  Python : import pandas as pd; pd.read_csv("results_SEC.csv")
           # or, with the descriptor:
           from frictionless import Package; Package("datapackage.json")
  R      : read.csv("results_SEC.csv")

LICENSE
-------
  CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
"""


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def generate_data_package(samples_grouped, output_dir, mode="COLUMN",
                          calibration_data=None, config=None, seq_name="",
                          seq_date="", net_delay_min=None, seq_path=None):
    """Write the Frictionless Data Package (results + traces + datapackage.json + README).

    Returns a dict with the paths written and counts.
    """
    from hpsec_config import get_config
    config = config or get_config()
    try:
        target_wls = config.get("chromatogram", "target_wavelengths")
    except Exception:
        target_wls = None
    if not target_wls:
        target_wls = [220, 252, 254, 272, 290, 362]

    from hpsec_results import checked_groups
    samples_grouped = checked_groups(samples_grouped, seq_path, mode)
    ctx = next(((g.get("quantification") or {}).get("curve") for g in samples_grouped.values()
                if (g.get("quantification") or {}).get("curve")), None)
    if ctx:
        seq_date = ctx.get("acquired") or seq_date
        calibration_data = ctx
    _MANIFEST_CACHE.clear()
    os.makedirs(output_dir, exist_ok=True)
    traces_dir = os.path.join(output_dir, "traces")

    # normalise date for filenames (YYYYMMDD)
    date_tag = "".join(ch for ch in str(seq_date)[:10] if ch.isdigit()) or "NA"

    # --- results_SEC.csv ---
    results_cols = _results_columns(target_wls)
    col_names = [c[0] for c in results_cols]
    rows = [col_names]
    trace_resources = []
    trace_wls = []          # wavelengths actually written (full DAD from Export3d)
    n = 0
    for name in sorted(samples_grouped.keys()):
        sample = samples_grouped[name]
        r = _results_row(name, sample, seq_name, seq_date, mode, target_wls,
                         config, net_delay_min, seq_path=seq_path)
        rows.append([r.get(c, "") for c in col_names])
        n += 1
        fname = f"{name}_{date_tag}_SEC.csv"
        tpath = os.path.join(traces_dir, fname)
        wl_written = _write_trace(tpath, name, sample, mode, target_wls, seq_path)
        if wl_written:
            if len(wl_written) > len(trace_wls):
                trace_wls = wl_written
            trace_resources.append({
                "name": _slug(f"trace-{name}"),
                "path": f"traces/{fname}",
                "description": f"Time-resolved chromatogram for sample {name}.",
            })
    _write_rows(os.path.join(output_dir, "results_SEC.csv"), rows)

    signals = os.path.join(output_dir,"signals")
    os.makedirs(signals,exist_ok=True)
    _write_rows(os.path.join(signals,"doc_selected.csv"),_signal_rows(samples_grouped))

    # --- datapackage.json ---
    # Règim instrumental (bloc de comparabilitat) — per data d'ADQUISICIÓ
    regime = None
    try:
        from hpsec_calibrate import get_regime_traceability, get_seq_acquisition_date
        _acq = get_seq_acquisition_date(seq_path) if seq_path else None
        regime = get_regime_traceability(_acq or seq_date)
    except Exception:
        regime = None

    dp = _build_datapackage(seq_name, seq_date, mode, trace_wls or target_wls,
                            results_cols, trace_resources, calibration_data, config,
                            regime=regime)
    _atomic_write(os.path.join(output_dir, "datapackage.json"),
                  json.dumps(dp, indent=2, ensure_ascii=False))

    # --- README.txt ---
    _atomic_write(os.path.join(output_dir, "README.txt"),
                  _readme_text(seq_name, seq_date, mode, n))

    return {
        "success": True,
        "results": os.path.join(output_dir, "results_SEC.csv"),
        "datapackage": os.path.join(output_dir, "datapackage.json"),
        "readme": os.path.join(output_dir, "README.txt"),
        "n_samples": n,
        "n_traces": len(trace_resources),
    }
