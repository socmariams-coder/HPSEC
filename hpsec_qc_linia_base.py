# -*- coding: utf-8 -*-
"""QC de línia base i carboni inorgànic per seqüència (Verificar; encàrrec 15/12/2026).

NOMÉS LECTURA: cap àrea ni cap ppm de la Suite canvia; no s'escriu res excepte
`register_history()`, que només crida el botó Verificar (regla 3).

Font única del càlcul que fa servir `_verificacio/qc_linia_base_totes.py` (dades de totes
les SEQ) i el recuadre «Línia base i carboni inorgànic» de Verificar.

Per injecció (eix: DOC del Sievers encaixat al 254, min 0 = injecció):
  - hpsec_baseline_checks: base (mediana [−2, 0)), soroll, arrissat, final − base, ...;
  - tall del camí nou (hpsec_continuum) amb les dues regles de línia base:
      regla d'avui (get_baseline_value sobre el tall) i mediana del tram previ;
    en BP, medianes de la zona d'inici i de final del tall que compara la regla;
  - ppm amb cada regla (mateixa recta);
  - incertesa (ppm eq.) = |b_regla − b_mediana| × D ÷ k
  - deriva (ppm eq.)    = |final − base| × D ÷ 2 ÷ k                  (definició revisora)
  - deriva del tall     = |zona final − zona inici del tall| × D ÷ 2 ÷ k
  - deriva QC           = BP: deriva del tall; COLUMN: deriva
    D = durada del tall; k = àrea del PIC del KHP per ppm de la SEQ (camí nou, regla
    d'avui; pendent si ≥ 2 concentracions); sense KHP, la recta (rf × vol ÷ 1000); sense
    recta, Δàrea ÷ Δppm entre les dues regles; si res, «sense referència» (no s'inventa).
  - avís (config 'baseline_qc'): incertesa o deriva QC > max(ppm_eq_min; pct_ppm % ppm);
  - salt de nivell del Sievers: base_i ÷ base_(i−1) fora de [1/r, r];
  - carboni inorgànic (2-TOC, per nom de capçalera): IC al tram previ i màxim al tall.
Per SEQ: medianes i màxims, nombre d'avisos, salts, IC/TC i cabals d'àcid/oxidant/flush.
"""
import copy
import json
import os
import threading
from datetime import datetime

import numpy as np

_PATCH_LOCK = threading.Lock()


# --------------------------------------------------------------------------- utilitats
def _f(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _rd(x, n=4):
    v = _f(x)
    return None if v is None else round(v, n)


def _stats(v):
    v = [x for x in v if x is not None]
    return (None, None) if not v else (round(float(np.median(v)), 4), round(float(np.max(v)), 4))


def qc_params(config=None):
    """Secció 'baseline_qc' de hpsec_config.json (únic lloc). Falta → KeyError."""
    if config is None:
        from hpsec_config import get_config
        config = get_config()
    sec = config.get("baseline_qc", default=None)
    if not sec:
        raise KeyError("hpsec_config.json: falta la secció 'baseline_qc'")
    out = {"bp": dict(sec["bp"]), "column": dict(sec["column"]),
           "salt_nivell_ratio": float(sec["salt_nivell_ratio"]),
           "ic_columns": dict(sec["ic_columns"]), "history_filename": sec["history_filename"]}
    return out


def _no_shift(cal):
    c = copy.copy(cal)
    for k in ("shift_direct", "shift_uib", "shift_min", "shift_min_u", "shift"):
        if k in c:
            c[k] = 0.0
    return c


def zones(t, y, config=None):
    """Medianes de la zona d'inici i de final que compara get_baseline_value en BP."""
    if config is None:
        from hpsec_config import get_config
        config = get_config()
    pct = config.get("baseline", default={}).get("bp_start_pct", 15)
    n = len(y)
    k = max(10, int(n * pct / 100))
    return (float(np.median(y[:k])), float(np.median(y[-k:])),
            (float(t[0]), float(t[k - 1])), (float(t[-k]), float(t[-1])))


# --------------------------------------------------------------------------- carboni inorgànic
def read_toc_extra(imported, config=None):
    """Columnes del 2-TOC que la Suite no fa servir (IC, TC, cabals), per NOM de capçalera.
    Retorna {'t': rellotge (min, mateix origen que bp_alignment), 'ic', 'tc', 'acid',
    'oxidizer', 'flush' (arrays o None si la capçalera no hi és), 'falten': [...]}, o None
    si no hi ha 2-TOC. Només lectura (mateixa lectura que hpsec_continuum._toc_raw)."""
    import pandas as pd
    cols = qc_params(config)["ic_columns"]
    toc_df = (imported.get("master_data") or {}).get("toc")
    if toc_df is None or getattr(toc_df, "empty", True):
        toc_df = imported.get("_continuum_toc_df")
    if toc_df is None or getattr(toc_df, "empty", True):
        import hpsec_import as hi
        mp = hi.resolve_master_path(imported.get("seq_path"), imported.get("master_file"))
        if not mp:
            return None
        try:
            toc_df = pd.read_excel(mp, sheet_name="2-TOC", header=6)
        except (OSError, ValueError):
            return None
    if toc_df is None or getattr(toc_df, "empty", True):
        return None
    hdr = {str(c).strip(): c for c in toc_df.columns}
    date_col = next((c for c in toc_df.columns if "started" in str(c).lower()), None)
    toc_col = next((c for c in toc_df.columns if "toc" in str(c).lower()), None)
    if date_col is None or toc_col is None:
        return None
    dates = pd.to_datetime(toc_df[date_col], errors="coerce")
    t0 = dates.dropna().iloc[0]
    t = (dates - t0).dt.total_seconds().values / 60.0
    y = pd.to_numeric(toc_df[toc_col], errors="coerce").values.astype(float)
    ok = ~(np.isnan(t) | np.isnan(y))      # mateixes files que _toc_raw (alineació)
    out = {"t": t[ok], "falten": []}
    for key in ("ic", "tc", "acid", "oxidizer", "flush"):
        name = cols[key]
        c = hdr.get(name)
        if c is None:
            out[key] = None
            out["falten"].append(name)
        else:
            out[key] = pd.to_numeric(toc_df[c], errors="coerce").values.astype(float)[ok]
    return out


def _vals_summary(a):
    a = None if a is None else a[~np.isnan(a)]
    if a is None or not len(a):
        return None
    u = np.unique(a)
    return {"mediana": round(float(np.median(a)), 3), "min": round(float(np.min(a)), 3),
            "max": round(float(np.max(a)), 3), "n_valors": int(len(u)),
            "valors": [round(float(x), 3) for x in u[:6]]}


def ic_sequence_summary(extra):
    """IC i TC (mediana, mín, màx), IC/TC i els cabals (valor o els que canvien)."""
    if extra is None:
        return {"disponible": False, "motiu": "sense 2-TOC"}
    out = {"disponible": extra.get("ic") is not None, "falten": list(extra.get("falten") or [])}
    for key in ("ic", "tc", "acid", "oxidizer", "flush"):
        out[key] = _vals_summary(extra.get(key))
    ic, tc = extra.get("ic"), extra.get("tc")
    if ic is not None and tc is not None:
        m = ~(np.isnan(ic) | np.isnan(tc)) & (tc > 0)
        out["ic_tc_mediana"] = round(float(np.median(ic[m] / tc[m])), 5) if m.any() else None
        out["ic_tc_max"] = round(float(np.max(ic[m] / tc[m])), 5) if m.any() else None
    for key in ("acid", "oxidizer", "flush"):
        s = out.get(key)
        out[key + "_canvia"] = bool(s and s["n_valors"] > 1)
    out["n_punts"] = int(len(extra["t"]))
    return out


# --------------------------------------------------------------------------- per injecció
def cut_fields(dn, mode, config=None):
    """Camps del tall del camí nou (regla d'avui) d'una rèplica, o {} si no n'hi ha."""
    if dn.get("t") is None or len(dn["t"]) < 10:
        return {}
    t = np.asarray(dn["t"], float)
    y = np.asarray(dn["y"], float)
    D = float(t[-1] - t[0])
    b1, b2 = _f(dn.get("baseline")), _f(dn.get("baseline_alt"))
    zi, zf, ti_, tf_ = zones(t, y, config)
    return {"tall_ini_min": _rd(t[0], 3), "tall_fi_min": _rd(t[-1], 3), "D_min": _rd(D, 3),
            "base_regla_avui": _rd(b1, 3), "base_mediana_previ": _rd(b2, 3),
            "dif_bases": None if (b1 is None or b2 is None) else round(b1 - b2, 3),
            "zona_inici_mediana": _rd(zi, 3), "zona_final_mediana": _rd(zf, 3),
            "zona_inici_min": "%.2f–%.2f" % ti_, "zona_final_min": "%.2f–%.2f" % tf_,
            "regla_tria": ("inici" if zi <= zf else "final") if mode == "BP" else "inici",
            "timeouts_al_tall": int((dn.get("timeout_info") or {}).get("n_timeouts") or 0)}


def khp_points(res_n):
    """KHP amb pic vàlid del camí nou (regla d'avui): [{'conc','area' (total),'area_pic'}]."""
    import hpsec_import as hi
    g = res_n.get("samples_grouped") or {}
    pts = []
    for s in g:
        c = hi.extract_khp_conc(s) if hi._is_khp_name(s) else 0.0
        if not c or c <= 0:
            continue
        for rk, rr in ((g[s].get("replicas") or {}).items()):
            pi = (rr.get("peak_info") or {}) if isinstance(rr, dict) else {}
            at = _f((((rr.get("areas") or {}).get("DOC") or {}).get("total"))) if isinstance(rr, dict) else None
            if pi.get("valid") and (pi.get("area") or 0) > 0 and at:
                pts.append({"conc": c, "area": at, "area_pic": float(pi["area"])})
    return pts


def _rep(res, s, r):
    g = res.get("samples_grouped") or {}
    reps = ((g.get(s) or {}).get("replicas") or {})
    return reps.get(r) or reps.get(str(r)) or {}


def build_rows(meta, al, bc_rows, cont, cont_alt, res_n, res_alt, cal, mode, seq_date, config=None, curve=None):
    """Una fila per injecció (ordre de t_hplc). Mateixes definicions que l'anàlisi de totes
    les SEQ. Les ppm (quantify_sample) són de lectura: no es desen enlloc."""
    import hpsec_analyze as ha
    import hpsec_import as hi
    from hpsec_baseline_checks import get_params
    k_val = meta.get("k_area_per_ppm")
    per = sorted([x for x in (al.get("per_injection") or []) if x.get("t_hplc") is not None],
                 key=lambda x: x["t_hplc"])
    bcx = {(str(r.get("name")), str(r.get("replica")), _rd(r.get("t_inj_min"), 3)): r for r in bc_rows}
    has_toc = bool(len(((al.get("toc_continuous") or {}).get("t") or [])))
    p_bl = get_params(config=config)
    rows, prev_base = [], None
    nper = len(per)
    for i, x in enumerate(per):
        name, rk = x.get("sample") or x.get("name"), x.get("replica", x.get("rep"))
        r = bcx.get((str(x.get("name")), str(rk), round(float(x["t_hplc"]), 3))) or {}
        parada = x.get("is_sample_line") is False or rk is None
        row = dict(meta)
        for k in ("k_font", "cami_nou_error", "salt_columna_flag", "salt_columna_ppm_eq"):
            row.pop(k, None)
        tipus = ("PARADA" if parada else "KHP" if hi._is_khp_name(str(name or "")) else
                 "blanc" if r.get("is_blank") or hi.is_blank_injection(str(name or "")) else "mostra")
        row.update({"ordre": i + 1, "n_injeccions": nper, "linia": x.get("line"), "mostra": name,
                    "replica": rk, "tipus": tipus, "primera": i == 0, "ultima": i == nper - 1,
                    "t_inj_min": _rd(x["t_hplc"], 3)})
        motiu = None
        if not has_toc:
            motiu = "sense Sievers al continu"
        elif meta.get("delay_min") is None:
            motiu = "sense delay DOC"
        elif not r:
            motiu = "tram previ [−2, 0) amb < 5 punts (Sievers tallat o inici de seqüència)"
        for k in ("duration_min", "base", "noise", "ripple_p95_p5", "pre_slope_per_min",
                  "tail_minus_base", "end_minus_base", "post_minus_base", "tol", "frac_near_base",
                  "longest_far_run_min", "area_total", "area_far", "khp_ref_area", "blank_area_pct_khp",
                  "warn_blank_area", "warn_end", "warn_prepost"):
            row["bc_" + k] = r.get(k)
        base = _f(r.get("base"))
        row["canvi_base_vs_anterior"] = None if (base is None or prev_base is None) else round(base - prev_base, 2)
        row["ratio_base_vs_anterior"] = (None if (base is None or not prev_base) else
                                         round(base / prev_base, 3))
        if base is not None:
            prev_base = base
        row["llindar_avui_final"] = (None if base is None else
                                     round(max(p_bl["end_abs"], p_bl["end_rel"] * abs(base)), 2))

        dn = (((cont or {}).get("replicas") or {}).get((name, str(rk))) or {}).get("direct") or {}
        cf = cut_fields(dn, mode, config)
        if cf:
            row.update(cf)
        elif not motiu:
            motiu = "sense tall al camí nou" + (" (%s)" % meta["cami_nou_error"]
                                                if meta.get("cami_nou_error") else "")

        if not parada:
            a1, a2 = _rep(res_n, name, rk), _rep(res_alt, name, rk)
            q1 = (ha.quantify_sample(a1, cal, mode=mode, curve=curve) if curve and curve["status"] in ("applicable","retrospective") and not hi._is_khp_name(name) and a1.get("processed") else {}) or {}
            q2 = (ha.quantify_sample(a2, cal, mode=mode, curve=curve) if curve and curve["status"] in ("applicable","retrospective") and not hi._is_khp_name(name) and a2.get("processed") else {}) or {}
            p1, p2 = _f(q1.get("concentration_ppm_direct")), _f(q2.get("concentration_ppm_direct"))
            at1 = _f((((a1.get("areas") or {}).get("DOC") or {}).get("total")))
            at2 = _f((((a2.get("areas") or {}).get("DOC") or {}).get("total")))
            row.update({"ppm_regla_avui": _rd(p1), "ppm_mediana_previ": _rd(p2),
                        "dif_ppm": None if (p1 is None or p2 is None) else round(p2 - p1, 4),
                        "dif_ppm_pct": (None if (p1 is None or p2 is None or not p1) else
                                        round(100.0 * (p2 - p1) / abs(p1), 2)),
                        "area_total_regla_avui": _rd(at1, 2), "area_total_mediana_previ": _rd(at2, 2),
                        "dif_area_ppm_eq": (None if (at1 is None or at2 is None or not k_val) else
                                            round((at2 - at1) / k_val, 4)),
                        "recta_rf": _rd(q1.get("rf_mass_cal_used"), 3)})
        row["motiu_sense_indicador"] = motiu
        rows.append(row)
    return rows


def fill_k(m, rows):
    """k (àrea per ppm) de la SEQ i indicadors de cada fila (incertesa, deriva, deriva del
    tall, deriva QC). k = ÀREA DEL PIC dels KHP vàlids; sense KHP, la recta que ha fet servir
    la quantificació (rf × volum / 1000); sense recta exposada, Δàrea ÷ Δppm entre les dues
    regles (mateixa recta: l'intercept s'anul·la). Res → «sense referència»."""
    rfs = [r.get("recta_rf") for r in rows if r.get("recta_rf")]
    vol = m.get("inj_volume_uL")
    k_recta = float(np.median(rfs)) * vol / 1000.0 if (rfs and vol) else None
    if k_recta is None:
        q = [(r["area_total_mediana_previ"] - r["area_total_regla_avui"]) / r["dif_ppm"] for r in rows
             if r.get("dif_ppm") and abs(r["dif_ppm"]) > 1e-3 and r.get("area_total_regla_avui") is not None
             and r.get("area_total_mediana_previ") is not None]
        q = [x for x in q if x > 0]
        k_recta = float(np.median(q)) if q else None
        rfs = [k_recta * 1000.0 / vol] if (k_recta and vol) else []
    m.setdefault("k_area_total_per_ppm",None)
    m["k_recta"] = None if k_recta is None else round(k_recta, 2)
    k = m.get("k_area_pic_per_ppm")
    if k:
        m["k_font"] = "pic Direct de Verificar · %s nivells KHP" % m.get("n_khp_punts")
    elif k_recta:
        k = k_recta
        m["k_font"] = ("recta de la quantificació (rf %.1f × %g µL / 1000): sense KHP vàlid a la SEQ"
                       % (float(np.median(rfs)), vol))
    else:
        k = None
        m["k_font"] = "sense referència: ni KHP vàlid ni recta"
    m["k_area_per_ppm"] = None if k is None else round(k, 2)
    for r in rows:
        r["k_area_per_ppm"] = m["k_area_per_ppm"]
        for f in ("incertesa_ppm_eq", "deriva_ppm_eq", "deriva_tall_ppm_eq", "deriva_qc_ppm_eq",
                  "ppm_eq_per_ppb", "dif_area_ppm_eq"):
            r[f] = None
        D = r.get("D_min")
        if not k or not D:
            continue
        if r.get("dif_bases") is not None:
            r["incertesa_ppm_eq"] = round(abs(r["dif_bases"]) * D / k, 4)
        if r.get("bc_end_minus_base") is not None:
            r["deriva_ppm_eq"] = round(abs(r["bc_end_minus_base"]) * D / 2.0 / k, 4)
        if r.get("zona_final_mediana") is not None and r.get("zona_inici_mediana") is not None:
            r["deriva_tall_ppm_eq"] = round(abs(r["zona_final_mediana"] - r["zona_inici_mediana"]) * D / 2.0 / k, 4)
        r["ppm_eq_per_ppb"] = round(D / k, 4)
        r["deriva_qc_ppm_eq"] = r["deriva_tall_ppm_eq"] if r.get("mode") == "BP" else r["deriva_ppm_eq"]
        if r.get("area_total_regla_avui") is not None and r.get("area_total_mediana_previ") is not None:
            r["dif_area_ppm_eq"] = round((r["area_total_mediana_previ"] - r["area_total_regla_avui"]) / k, 4)


def level_jumps(rows, ratio):
    """Files amb salt de nivell del Sievers respecte a l'anterior (fora de [1/r, r])."""
    return [r for r in rows if r.get("ratio_base_vs_anterior") is not None
            and (r["ratio_base_vs_anterior"] > ratio or r["ratio_base_vs_anterior"] < 1.0 / ratio)]


def flag_rows(rows, qcp):
    """Avís per injecció segons 'baseline_qc' (avisa, no exclou). PARADA: sense avís."""
    for r in rows:
        th = qcp["bp" if r.get("mode") == "BP" else "column"]
        ppm = _f(r.get("ppm_regla_avui"))
        lim = max(th["ppm_eq_min"], th["pct_ppm"] / 100.0 * abs(ppm)) if ppm is not None else th["ppm_eq_min"]
        inc, der = _f(r.get("incertesa_ppm_eq")), _f(r.get("deriva_qc_ppm_eq"))
        r["llindar_qc_ppm_eq"] = round(lim, 4)
        r["avis_incertesa"] = bool(inc is not None and inc > lim and r.get("tipus") != "PARADA")
        r["avis_deriva"] = bool(der is not None and der > lim and r.get("tipus") != "PARADA")
        r["avis_linia_base"] = r["avis_incertesa"] or r["avis_deriva"]
        r["salt_nivell"] = bool(r.get("ratio_base_vs_anterior") is not None and (
            r["ratio_base_vs_anterior"] > qcp["salt_nivell_ratio"]
            or r["ratio_base_vs_anterior"] < 1.0 / qcp["salt_nivell_ratio"]))


def ic_per_injection(rows, extra, al, bc_params):
    """IC al tram previ [pre_from, pre_to) (mediana) i màxim d'IC dins el tall, per fila."""
    for r in rows:
        r["ic_tram_previ_ppb"] = r["ic_max_tall_ppb"] = None
    if extra is None or extra.get("ic") is None:
        return
    t, ic = extra["t"], extra["ic"]
    for r in rows:
        d = _f(r.get("delay_min"))
        ti = _f(r.get("t_inj_min"))
        if d is None or ti is None:
            continue
        trel = t - d - ti
        m = (trel >= bc_params["pre_from_min"]) & (trel < bc_params["pre_to_min"]) & ~np.isnan(ic)
        if m.sum() >= 1:
            r["ic_tram_previ_ppb"] = round(float(np.median(ic[m])), 3)
        a, b = _f(r.get("tall_ini_min")), _f(r.get("tall_fi_min"))
        if a is not None and b is not None:
            m2 = (trel >= a) & (trel <= b) & ~np.isnan(ic)
            if m2.any():
                r["ic_max_tall_ppb"] = round(float(np.max(ic[m2])), 3)


def coverage(rows):
    """Una comprovació parcial no és equivalent a tenir tots dos indicadors."""
    counts = [sum(_f(r.get(k)) is not None for k in ('deriva_qc_ppm_eq','incertesa_ppm_eq'))
              for r in rows if r.get('tipus')!='PARADA']
    return dict(n_sense_indicador=counts.count(0), n_parcial=counts.count(1),
                n_complet=counts.count(2), n_amb_indicador=len(counts)-counts.count(0))


def summarize(meta, rows, ic_seq, qcp):
    """Resum per SEQ (línia del recuadre i entrada de l'històric)."""
    valid = [r for r in rows if r.get("tipus") != "PARADA"]
    s = {"seq": meta.get("seq"), "mode": meta.get("mode"), "data": meta.get("data"),
         "regim": meta.get("regim"), "k_area_per_ppm": meta.get("k_area_per_ppm"),
         "k_font": meta.get("k_font"), "n_injeccions": len(valid),
         **coverage(valid)}
    for k in ("bc_base", "incertesa_ppm_eq", "deriva_qc_ppm_eq", "bc_noise", "bc_ripple_p95_p5"):
        vals = [abs(r[k]) if r.get(k) is not None else None for r in valid]
        s[k + "_mediana"], s[k + "_max"] = _stats(vals)
    s["n_avis"] = sum(1 for r in valid if r.get("avis_linia_base"))
    s["n_avis_incertesa"] = sum(1 for r in valid if r.get("avis_incertesa"))
    s["n_avis_deriva"] = sum(1 for r in valid if r.get("avis_deriva"))
    salts = level_jumps(rows, qcp["salt_nivell_ratio"])
    s["n_salts_nivell"] = len(salts)
    s["salts_nivell"] = ["%s R%s (inj. %d): %+.1f (×%.2f)" % (r["mostra"], r["replica"], r["ordre"],
                                                             r["canvi_base_vs_anterior"],
                                                             r["ratio_base_vs_anterior"]) for r in salts]
    th = qcp["bp" if meta.get("mode") == "BP" else "column"]
    s["llindar"] = "max(%g ppm eq.; %g %% del ppm)" % (th["ppm_eq_min"], th["pct_ppm"])
    ic = (ic_seq or {}).get("ic") or {}
    tc = (ic_seq or {}).get("tc") or {}
    s["ic_mediana_ppb"], s["ic_min_ppb"], s["ic_max_ppb"] = ic.get("mediana"), ic.get("min"), ic.get("max")
    s["tc_mediana_ppb"], s["tc_min_ppb"], s["tc_max_ppb"] = tc.get("mediana"), tc.get("min"), tc.get("max")
    s["ic_tc_mediana"] = (ic_seq or {}).get("ic_tc_mediana")
    for key in ("acid", "oxidizer", "flush"):
        v = (ic_seq or {}).get(key) or {}
        s[key] = v.get("valors")
        s[key + "_canvia"] = (ic_seq or {}).get(key + "_canvia")
    return s


# --------------------------------------------------------------------------- SEQ sencera
def seq_meta(imported, seq_path):
    from hpsec_calibrate import get_seq_acquisition_date, get_regime_for_date
    mode = "BP" if imported.get("method") == "BP" else "COLUMN"
    info = (imported.get("master_data") or {}).get("info") or {}
    seq_date = get_seq_acquisition_date(seq_path)
    reg = get_regime_for_date(seq_date) or {}
    meta = {"seq": os.path.basename(str(seq_path).rstrip("\\/")), "mode": mode,
            "data": str(seq_date)[:10] if seq_date else None,
            "regim": reg.get("regime_id") or "abans del primer règim",
            "metode_hplc": info.get("Method"), "data_mode": imported.get("data_mode"),
            "inj_volume_uL": _f(info.get("Inj_Volume (uL)"))}
    return meta, mode, seq_date


def new_path(imported, cal):
    """Camí nou amb les dues regles i les seves anàlisis (sense shift, com el continu).
    Retorna (cont, cont_alt, res_n, res_alt, error)."""
    import hpsec_analyze as ha
    import hpsec_continuum as hc
    raw = hc._toc_raw(imported)
    if raw is None or raw[0] is None or not len(raw[0]):
        return None, None, {}, {}, "sense Sievers (2-TOC) al continu"
    cont = cont_alt = None
    res_n = res_alt = {}
    err = None
    try:
        d = hc.measure_sequence_delays(imported, toc_raw=raw)
        cont = hc.build_injections_from_continuum(imported, delays=d, baseline_rule="regla_actual")
        cont_alt = hc.build_injections_from_continuum(imported, delays=d, baseline_rule="mediana_tram_previ")
        if cont.get("error"):
            err = cont["error"]
        cal_n = _no_shift(cal or {})
        with _PATCH_LOCK:
            _orig = ha.get_all_active_calibrations
            ha.get_all_active_calibrations = lambda *a, **k: [_no_shift(c) for c in _orig(*a, **k)]
            try:
                res_n = ha.analyze_sequence(hc.imported_with_continuum(imported, cont), cal_n, do_quantify=False)
                res_alt = ha.analyze_sequence(hc.imported_with_continuum(imported, cont_alt), cal_n,
                                              do_quantify=False)
            finally:
                ha.get_all_active_calibrations = _orig
    except Exception as e:  # el camí nou no ha de tapar les dades d'avui
        err = "camí nou: %s" % e
    return cont, cont_alt, res_n, res_alt, err


def k_meta(meta, res_n, res_ref, mode, seq_date, curve=None, controls=None):
    """k de la SEQ (abans de fill_k) a partir dels KHP del camí nou i la calibració."""
    from hpsec_baseline_checks import khp_area_per_ppm
    from hpsec_calibrate import get_rf_mass_cal
    pts = [dict(conc=c["nominal_ppm"],area=c["peak_area"],area_pic=c["peak_area"])
           for c in (controls or {}).values() if not c["review"] and c["nominal_ppm"] and c["peak_area"]]
    vols = [_f(rr.get("inj_volume")) for sg in (res_ref.get("samples_grouped") or {}).values()
            for rr in (sg.get("replicas") or {}).values() if isinstance(rr, dict)]
    vols = [v for v in vols if v]
    vol = float(np.median(vols)) if vols else meta["inj_volume_uL"]
    try:
        rf = curve["rf"] if curve and curve["status"] in ("applicable","retrospective") else None
    except Exception:
        rf = None
    k_cal = float(rf) * vol / 1000.0 if (rf and vol) else None
    k_val, k_src = khp_area_per_ppm(pts, None)
    k_pic, _ = khp_area_per_ppm([{"conc": x["conc"], "area": x["area_pic"]} for x in pts], None)
    if k_val:
        k_src = "pic KHP Direct, " + k_src
    if not k_val:
        k_val, k_src = (k_cal, "calibració (rf %.1f × %g µL / 1000): sense KHP vàlid a la SEQ"
                        % (float(rf), vol)) if k_cal else (None, "sense referència (sense KHP ni calibració)")
    meta.update({"k_area_per_ppm": _rd(k_val, 2), "k_font": k_src,
                 "k_calibracio": _rd(k_cal, 2), "k_area_pic_per_ppm": _rd(k_pic, 2),
                 "n_khp_punts": len(pts)})


def delay_meta(meta, bc_rows, al):
    import hpsec_import as hi
    meta["delay_min"] = meta["delay_mesurat"] = None
    if bc_rows:
        meta["delay_min"] = bc_rows[0].get("delay_min")
        meta["delay_mesurat"] = bc_rows[0].get("delay_measured")
    if meta["delay_min"] is None:
        dl = hi.measure_doc_delay(al) if al else {}
        meta["delay_min"] = _rd(dl.get("delay_min"), 3)
        meta["delay_mesurat"] = dl.get("measured")


def pick_calibration(cals):
    """Calibració local principal d'una SEQ ja desada (sense recalcular): la mateixa que tria
    calibrate_from_import (activa, no outlier; més concentració i després més volum)."""
    act = [c for c in (cals or []) if c.get("is_active", False) and not c.get("is_outlier", False)]
    act = act or list(cals or [])
    if not act:
        return None
    return sorted(act, key=lambda c: (-(c.get("conc_ppm") or 0), -(c.get("volume_uL") or 0)))[0]


def compute_sequence(imported, calibration, seq_path=None, config=None, progress=None):
    """QC de línia base + IC d'una SEQ importada, per al recuadre de Verificar.

    imported: dades importades amb senyals carregades (bp_alignment, samples).
    calibration: calibració local ja desada (no es recalcula).
    No escriu res. Retorna {'seq': meta, 'rows': [...], 'resum': {...}, 'ic': {...}}."""
    from hpsec_baseline_checks import baseline_checks, get_params
    seq_path = seq_path or imported.get("seq_path")
    qcp = qc_params(config)
    meta, mode, seq_date = seq_meta(imported, seq_path)
    al = imported.get("bp_alignment") or {}

    def _p(pct, msg):
        if progress:
            progress(pct, msg)

    _p(5, "Comprovacions de línia base…")
    bc = baseline_checks(al, imported.get("method", "COLUMN"), meta["seq"]) if al else {}
    bc_rows = (bc or {}).get("rows") or []
    _p(20, "Camí nou (dues regles)…")
    cont, cont_alt, res_n, res_alt, err = new_path(imported, calibration)
    _p(80, "Indicadors…")
    from hpsec_results import curve_context
    from hpsec_calibrate import load_local_calibrations, calibrate_from_import
    from hpsec_khp import controls
    curve = curve_context(seq_path,mode,seq_date)
    peaks = controls(load_local_calibrations(seq_path))
    if not peaks and imported.get("samples"):
        preview = calibrate_from_import(imported,preview=True)
        peaks = controls(preview.get("registered_calibrations") or [])
    k_meta(meta, res_n, res_n, mode, seq_date, curve, peaks)
    meta["cami_nou_error"] = err
    delay_meta(meta, bc_rows, al)
    rows = build_rows(meta, al, bc_rows, cont, cont_alt, res_n, res_alt, calibration, mode, seq_date, config, curve)
    # La base local elimina una constant. No reintegrar amb el detector de mostres.
    for row in rows:
        if row.get('tipus')=='KHP':
            ctrl = peaks.get(row['mostra'],{})
            peak = next((p for p in ctrl.get('peaks',[]) if p['replica']==str(row['replica'])),{})
            area = _rd(peak.get('area'),2)
            row['khp_area_pic_regla_avui'] = area
            row['khp_area_pic_mediana_previ'] = area if peak.get('local_khp') else None
            row['khp_control_pendent'] = ctrl.get('review',True)
    fill_k(meta, rows)
    flag_rows(rows, qcp)
    _p(90, "Carboni inorgànic…")
    extra = read_toc_extra(imported, config)
    ic_per_injection(rows, extra, al, get_params(config=config))
    ic_seq = ic_sequence_summary(extra)
    resum = summarize(meta, rows, ic_seq, qcp)
    _p(100, "Fet")
    return {"seq": meta, "rows": rows, "resum": resum, "ic": ic_seq}


# --------------------------------------------------------------------------- històric
def history_path(config=None):
    """REGISTRY/<baseline_qc.history_filename> (la mateixa carpeta que QC_History.json)."""
    from hpsec_calibrate import get_registry_path
    reg = get_registry_path()
    return os.path.join(reg, qc_params(config)["history_filename"]) if reg else None


HISTORY_FIELDS = ("seq", "mode", "data", "regim", "n_injeccions", "n_amb_indicador", "n_avis",
                  "n_avis_incertesa", "n_avis_deriva", "n_salts_nivell", "k_area_per_ppm", "k_font",
                  "bc_base_mediana", "bc_base_max", "incertesa_ppm_eq_mediana", "incertesa_ppm_eq_max",
                  "deriva_qc_ppm_eq_mediana", "deriva_qc_ppm_eq_max", "bc_noise_mediana",
                  "ic_mediana_ppb", "ic_min_ppb", "ic_max_ppb", "tc_mediana_ppb", "ic_tc_mediana",
                  "acid", "oxidizer", "flush", "acid_canvia", "oxidizer_canvia", "flush_canvia", "llindar")


def history_entry(resum, origen="Verificar"):
    e = {k: resum.get(k) for k in HISTORY_FIELDS}
    e["timestamp"] = datetime.now().isoformat(timespec="seconds")
    e["origen"] = origen
    return e


def load_history(path):
    if not path or not os.path.exists(path):
        return {"version": "1.0", "entries": {}}
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d.setdefault("entries", {})
    return d


def register_history(entry, path):
    """Escriu/substitueix l'entrada de la SEQ (una per SEQ). NOMÉS per acció explícita
    (botó Verificar) o per la càrrega inicial amb permís. Escriptura atòmica."""
    if not path:
        return False
    d = load_history(path)
    d["entries"][entry["seq"]] = entry
    d["updated"] = datetime.now().isoformat(timespec="seconds")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)
    return True
