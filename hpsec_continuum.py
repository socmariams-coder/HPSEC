# -*- coding: utf-8 -*-
"""Continu únic encaixat pel KHP — FASE 1: camí nou EN PARAL·LEL (PLAN_CONTINUO_UNICO.md).

No substitueix res. Llegeix el que la importació ja ha muntat (`bp_alignment`: hores
d'injecció, Sievers en rellotge; fitxers 254/UIB assignats per l'emparellador únic) i
genera, en una clau a part, les traces DOC directe i UIB de cada injecció:

1. Identitat del KHP: el pic de 254 es busca dins una finestra de retenció i amb una
   amplada màxima (mai el màxim de tota la traça). Sense pic a la finestra → la rèplica
   no mesura el retard.
2. Retard DOC de la seqüència = mediana, sobre els KHP amb pic de 254, de
   (pic DOC − pic 254) en rellotge. El pic DOC es busca en una finestra acotada al
   voltant d'on ha de caure (pic 254 + retard per hores). Igual per a la UIB (pic UIB −
   pic 254, temps relatiu del seu CSV).
3. Tall: t_rel = t_rellotge − retard − t_injecció. Es resta el retard a l'eix; els punts
   són els del Sievers (regla 5: ni remostreig ni suavitzat). COLUMN: de l'inici del
   tram previ (baseline_checks.pre_from_min, −2) fins a l'inici de la injecció següent.
   BP (fase 1b): finestra fixa `bp_window_min`, igual per a totes les injeccions.
   Línia base (fase 1b): la regla d'avui (get_baseline_value sobre el tall); la mediana
   del tram previ queda com a alternativa (`baseline_rule`, `baseline_alt`).
4. KHP (fase 1b): el tall porta la posició del 254 identificat (khp_peak_target_min) i
   l'anàlisi integra el pic DOC que hi cau a sobre; sense pic de 254, khp_no_peak (sense
   àrea, pendent de decisió). Sense aquestes claus l'anàlisi no canvia.

Res d'aquest mòdul escriu a disc. Els llindars viuen a hpsec_config.json, secció
`continuum` (regla 1).
"""
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

PARALLEL_KEY = "continuum_v1"   # clau paral·lela a imported_data (fase 1)


# ---------------------------------------------------------------------------
# Configuració
# ---------------------------------------------------------------------------
def _cfg(config=None):
    if config is None:
        from hpsec_config import get_config
        config = get_config()
    c = config.get("continuum", default=None)
    if not c:
        raise KeyError("hpsec_config.json: falta la secció 'continuum'")
    return c


def _mode_key(imported):
    return "bp" if str(imported.get("method") or "").upper() == "BP" else "column"


# ---------------------------------------------------------------------------
# Lectura de senyals (fitxers que ja ha assignat la importació)
# ---------------------------------------------------------------------------
def _read_254(rep_data):
    """(t_rel, y_254) de la rèplica: Export3d (columna 254) o DAD1A. None si no n'hi ha."""
    import hpsec_import as hi
    d = rep_data.get("dad") or {}
    src = rep_data.get("dad_source")
    path = d.get("path") if isinstance(d, dict) else None
    if not path or src not in ("export3d", "csv", "dad1a") or not os.path.exists(path):
        return None
    t, y = hi._read_export3d_254(path) if src == "export3d" else hi._read_tab_signal(path)
    if len(t) < 5:
        return None
    return np.asarray(t, float), np.asarray(y, float)


def _read_uib(rep_data):
    import hpsec_import as hi
    u = rep_data.get("uib") or {}
    path = u.get("path") if isinstance(u, dict) else None
    if not path or not os.path.exists(path):
        return None
    t, y = hi._read_tab_signal(path)
    if len(t) < 5:
        return None
    return np.asarray(t, float), np.asarray(y, float)


# ---------------------------------------------------------------------------
# 1. Identitat del KHP al 254
# ---------------------------------------------------------------------------
def _fwhm(t, y, k, base):
    """Amplada a mitja alçada (min) del pic k sobre `base`, amb interpolació lineal
    als creuaments (només per mesurar; el senyal no es modifica)."""
    half = base + (y[k] - base) / 2.0
    i = k
    while i > 0 and y[i] > half:
        i -= 1
    j = k
    while j < len(y) - 1 and y[j] > half:
        j += 1
    if y[i] > half or y[j] > half:
        return None
    tl = t[i] + (half - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i]) if y[i + 1] != y[i] else t[i]
    tr = t[j - 1] + (half - y[j - 1]) * (t[j] - t[j - 1]) / (y[j] - y[j - 1]) if y[j] != y[j - 1] else t[j]
    return float(tr - tl)


def _peak_area(t, y, k, fwhm, n_fwhm):
    """Àrea (unitats·s, com la taula de pics de l'HPLC) del pic k: senyal cru menys una
    base lineal entre els mínims a banda i banda, dins ±n_fwhm·FWHM."""
    lo_t, hi_t = t[k] - n_fwhm * fwhm, t[k] + n_fwhm * fwhm
    il = int(np.searchsorted(t, lo_t))
    ir = int(np.searchsorted(t, hi_t))
    il = max(0, min(il, k - 1))
    ir = min(len(t) - 1, max(ir, k + 1))
    left = il + int(np.argmin(y[il:k + 1]))
    right = k + int(np.argmin(y[k:ir + 1]))
    if right - left < 2:
        return None
    tt, yy = t[left:right + 1], y[left:right + 1]
    base = np.interp(tt, [tt[0], tt[-1]], [yy[0], yy[-1]])
    return float(np.trapezoid(yy - base, tt) * 60.0)


def locate_khp_254(t, y, conc_ppm, mode, config=None):
    """Pic de 254 del KHP dins la finestra de retenció i amb amplada màxima.

    Candidats = màxims locals dins la finestra; es queda el més alt que compleix
    l'amplada. Retorna dict amb t_peak, fwhm, height, area (·s), area_per_ppm, i
    'found'/'reason'. Mai mira fora de la finestra."""
    c = _cfg(config)["khp_254"][mode]
    lo, hi = c["rt_window_min"]
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    m = (t >= lo) & (t <= hi)
    out = {"found": False, "reason": "", "window": [lo, hi]}
    if m.sum() < 5:
        out["reason"] = "sense dades a la finestra %.2f–%.2f min" % (lo, hi)
        return out
    idx = np.where(m)[0]
    # base local: percentil baix de la zona finestra ± 2 min (per a la FWHM)
    zone = (t >= lo - 2.0) & (t <= hi + 2.0)
    base = float(np.percentile(y[zone], 10))
    cands = [i for i in idx[1:-1] if y[i] >= y[i - 1] and y[i] >= y[i + 1]]
    cands.sort(key=lambda i: y[i], reverse=True)
    best = None
    rejected = []
    for i in cands:
        h = y[i] - base
        if h <= c["min_height"]:
            break
        w = _fwhm(t, y, i, base)
        if w is None or w > c["max_fwhm_min"]:
            rejected.append((float(t[i]), w))
            continue
        best = (i, w, h)
        break
    if best is None:
        out["reason"] = ("cap pic de 254 a %.2f–%.2f min amb FWHM ≤ %.2f"
                         % (lo, hi, c["max_fwhm_min"]))
        if rejected:
            out["reason"] += " (descartats per amplada: %s)" % ", ".join(
                "%.2f min/%s" % (tt, "?" if ww is None else "%.2f" % ww) for tt, ww in rejected[:3])
        return out
    i, w, h = best
    area = _peak_area(t, y, i, w, c["area_half_width_fwhm"])
    out.update(found=True, t_peak=float(t[i]), fwhm=w, height=float(h), area=area,
               area_per_ppm=(area / conc_ppm) if (area is not None and conc_ppm) else None)
    lo_a, hi_a = c["area_per_ppm_range"]
    out["area_flag"] = (out["area_per_ppm"] is not None
                        and not (lo_a <= out["area_per_ppm"] <= hi_a))
    return out


def all_254_maxima(t, y, min_rel=0.1):
    """Màxims locals destacats de tota la traça (només per a la taula de localització)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    from scipy.signal import find_peaks
    base = float(np.percentile(y, 10))
    amp = float(np.max(y) - base)
    if amp <= 0:
        return []
    pk, _ = find_peaks(y - base, prominence=min_rel * amp)
    return [(float(t[i]), float(y[i] - base)) for i in pk]


# ---------------------------------------------------------------------------
# Sievers en cru (rellotge) i retards de referència
# ---------------------------------------------------------------------------
def _toc_raw(imported):
    """(t_rellotge_min, y_cru, idx_df) del 2-TOC, en el mateix origen que
    bp_alignment (primer registre). Files sense valor numèric fora (no s'omplen)."""
    import pandas as pd
    toc_df = (imported.get("master_data") or {}).get("toc")
    if toc_df is None or getattr(toc_df, "empty", True):
        # La importació allibera el 2-TOC en acabar: es rellegeix (només lectura) amb
        # la mateixa crida que fa import_sequence.
        cached = imported.get("_continuum_toc_df")
        if cached is not None:
            toc_df = cached
        else:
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
    toc_col = next((c for c in toc_df.columns if "toc" in str(c).lower()), None)
    date_col = next((c for c in toc_df.columns if "started" in str(c).lower()), None)
    if toc_col is None or date_col is None:
        return None
    dates = pd.to_datetime(toc_df[date_col], errors="coerce")
    t0 = dates.dropna().iloc[0]
    t = (dates - t0).dt.total_seconds().values / 60.0
    y = pd.to_numeric(toc_df[toc_col], errors="coerce").values.astype(float)
    ok = ~(np.isnan(t) | np.isnan(y))
    idx = np.arange(len(toc_df))[ok]
    return t[ok], y[ok], idx


def reference_delays(imported):
    """Retards de referència (min, rellotge): per hores (flush − (hora HPLC − hora TOC)),
    el del 0-INFO 'Net delay (min)' i la fila 'Net delay (Suite)' si existeix. Només
    lectura de master_data['info']."""
    info = (imported.get("master_data") or {}).get("info") or {}
    out = {"hours": None, "info_net": None, "info_suite": None, "flush": None}

    def _num(v):
        try:
            v = float(v)
            return None if np.isnan(v) else v
        except (TypeError, ValueError):
            return None

    def _to_min(v):
        if hasattr(v, "hour"):
            return v.hour * 60 + v.minute + v.second / 60.0
        parts = str(v).split(":")
        return sum(int(p) * m for p, m in zip(parts, [60, 1, 1 / 60.0]))
    h_hplc = h_toc = None
    for k, v in info.items():
        kl = str(k).lower()
        if "net delay" in kl and "suite" in kl:
            out["info_suite"] = _num(v)
        elif "net delay" in kl:
            out["info_net"] = _num(v)
        elif "flush" in kl:
            out["flush"] = _num(v)
        elif "hora hplc" in kl:
            h_hplc = v
        elif "hora toc" in kl:
            h_toc = v
    if out["flush"] is not None:
        flush = out["flush"]
    else:
        from hpsec_config import get_default_flush_min
        flush = get_default_flush_min()
    if h_hplc is not None and h_toc is not None:
        try:
            out["hours"] = flush - (_to_min(h_hplc) - _to_min(h_toc))
        except (TypeError, ValueError):
            pass
    return out


def _window_peak(t, y, lo, hi, min_height):
    """Màxim de (y − percentil 20) dins [lo, hi]. 'edge' si el màxim toca la vora
    (el pic real és fora de la finestra)."""
    m = (t >= lo) & (t <= hi)
    if m.sum() < 5:
        return None, "sense dades a la finestra"
    ii = np.where(m)[0]
    yy = y[ii]
    base = float(np.percentile(yy, 20))
    k = int(np.argmax(yy - base))
    if yy[k] - base <= min_height:
        return None, "cap pic a la finestra (alçada %.1f)" % (yy[k] - base)
    if k == 0 or k == len(ii) - 1:
        return None, "el màxim toca la vora de la finestra (%.2f min): el pic és fora" % t[ii[k]]
    return {"i": int(ii[k]), "t": float(t[ii[k]]), "height": float(yy[k] - base), "base": base}, ""


# ---------------------------------------------------------------------------
# 2. Retard DOC i UIB de la seqüència, mesurat amb els KHP
# ---------------------------------------------------------------------------
def measure_sequence_delays(imported, config=None, toc_raw=None):
    """Un retard DOC i un retard UIB per seqüència, amb el detall per rèplica KHP.

    Per rèplica: pic de 254 (locate_khp_254); pic DOC a [pic 254 + retard de
    referència ± doc_search_half_width_min] en rellotge; pic UIB a [pic 254 + esperat
    ± uib_search_half_width_min] en el temps del CSV. Sense pic de 254 → no mesura i no
    entra a la mediana. L'àrea per ppm i el quocient DOC/254 només marquen."""
    import hpsec_import as hi
    cfg = _cfg(config)
    mode = _mode_key(imported)
    al = imported.get("bp_alignment") or {}
    raw = toc_raw if toc_raw is not None else _toc_raw(imported)
    if raw is not None and al.get("toc_continuous"):
        # mateix eix que el continu de la importació (comprovació, no correcció)
        t_imp = np.asarray(al["toc_continuous"]["t"], float)
        if len(t_imp) > raw[2][-1] and not np.allclose(t_imp[raw[2]], raw[0], atol=1e-6):
            raise ValueError("continu: l'eix del 2-TOC rellegit no coincideix amb el de la importació")
    refs = reference_delays(imported)
    ref = al.get("delay_expected")
    ref_src = al.get("delay_expected_source")
    if ref is None:
        ref, ref_src = refs["hours"], "hores"
    per = {(p.get("sample"), str(p.get("replica"))): p for p in al.get("per_injection") or []
           if p.get("sample")}
    uib_t0s = [p["uib_t0"] for p in al.get("per_injection") or [] if p.get("uib_t0") is not None]
    uib_exp = None
    if uib_t0s:
        uib_exp = hi.UIB_FLUSH_EXPECTED_MIN if float(np.median(uib_t0s)) > -1.0 else 0.0

    reps = []
    for sn, sd in (imported.get("samples") or {}).items():
        if not hi._is_khp_name(sn):
            continue
        conc = hi.extract_khp_conc(sn)
        for rk, rd in (sd.get("replicas") or {}).items():
            p = per.get((sn, str(rk))) or {}
            r = {"sample": sn, "replica": str(rk), "conc_ppm": conc, "t_hplc": p.get("t_hplc"),
                 "line": p.get("line"), "valid_doc": False, "valid_uib": False,
                 "reason_doc": "", "reason_uib": "", "flags": []}
            reps.append(r)
            s254 = _read_254(rd)
            if s254 is None or p.get("t_hplc") is None:
                r["reason_doc"] = r["reason_uib"] = "sense traça de 254"
                continue
            loc = locate_khp_254(s254[0], s254[1], conc, mode, config)
            r["k254"] = loc
            if not loc["found"]:
                r["reason_doc"] = r["reason_uib"] = loc["reason"]
                continue
            if loc.get("area_flag"):
                r["flags"].append("àrea 254 per ppm %.0f fora de %s" % (
                    loc["area_per_ppm"], cfg["khp_254"][mode]["area_per_ppm_range"]))
            t254_abs = p["t_hplc"] + loc["t_peak"]
            # DOC
            if raw is None or ref is None:
                r["reason_doc"] = "sense Sievers o sense retard de referència"
            else:
                t_toc, y_toc, _ = raw
                hw = cfg["doc_search_half_width_min"]
                pk, why = _window_peak(t_toc, y_toc, t254_abs + ref - hw, t254_abs + ref + hw,
                                       cfg["doc_min_height"])
                if pk is None:
                    r["reason_doc"] = why
                else:
                    r["doc_peak_clock"] = pk["t"]
                    r["delay_doc"] = pk["t"] - t254_abs
                    w = _fwhm(t_toc, y_toc, pk["i"], pk["base"])
                    a = _peak_area(t_toc, y_toc, pk["i"], w, cfg["khp_254"][mode]["area_half_width_fwhm"]) if w else None
                    r["doc_area_raw"] = a
                    r["doc_254_ratio"] = (a / loc["area"]) if (a and loc.get("area")) else None
                    r["valid_doc"] = True
            # UIB
            u = _read_uib(rd)
            if u is None or uib_exp is None:
                r["reason_uib"] = "sense UIB"
            else:
                hw = cfg["uib_search_half_width_min"]
                pk, why = _window_peak(u[0], u[1], loc["t_peak"] + uib_exp - hw,
                                       loc["t_peak"] + uib_exp + hw, cfg["uib_min_height"])
                if pk is None:
                    r["reason_uib"] = why
                else:
                    r["delay_uib"] = pk["t"] - loc["t_peak"]
                    r["valid_uib"] = True

    def _agg(key, valid_key, fallback, fallback_src):
        vals = [r[key] for r in reps if r[valid_key]]
        if not vals:
            return {"delay_min": fallback, "measured": False, "n": 0,
                    "source": "%s — alineació no mesurada" % fallback_src, "disagree": []}
        med = float(np.median(vals))
        tol = cfg["replica_agreement_min"]
        dis = [(r["sample"], r["replica"], round(r[key], 3)) for r in reps
               if r[valid_key] and abs(r[key] - med) > tol]
        return {"delay_min": med, "measured": True, "n": len(vals),
                "source": "KHP (mediana de %d)" % len(vals), "disagree": dis,
                "spread_min": float(max(vals) - min(vals))}

    doc = _agg("delay_doc", "valid_doc", ref, "per hores/0-INFO (%s)" % ref_src)
    uib = _agg("delay_uib", "valid_uib", uib_exp, "esperat per l'origen del CSV")
    if doc["measured"] and ref is not None and abs(doc["delay_min"] - ref) > cfg["hours_tolerance_min"]:
        doc["warning"] = ("retard KHP %.2f a %.2f min de la referència (%s): mana el KHP"
                          % (doc["delay_min"], doc["delay_min"] - ref, ref_src))
    # Quocient DOC/254: marca la rèplica que s'aparta de la mediana de la seqüència
    rat = [r["doc_254_ratio"] for r in reps if r.get("doc_254_ratio")]
    if rat:
        mr = float(np.median(rat))
        for r in reps:
            q = r.get("doc_254_ratio")
            if q and abs(q / mr - 1) > cfg["doc_254_ratio_tol_frac"]:
                r["flags"].append("DOC/254 %.1f vs mediana %.1f" % (q, mr))
    return {"mode": mode, "doc": doc, "uib": uib, "uib_expected_min": uib_exp,
            "reference_min": ref, "reference_source": ref_src, "refs": refs,
            "replicas": reps, "drift_min": al.get("delay_drift"),
            "delay_std_min": al.get("delay_std")}


# ---------------------------------------------------------------------------
# 3. Tall de cada injecció des del continu encaixat
# ---------------------------------------------------------------------------
def build_injections_from_continuum(imported, delays=None, config=None, baseline_rule=None):
    """Traces DOC directe i UIB per rèplica, tallades del continu ja encaixat.

    Retorna {'delays': ..., 'replicas': {(mostra, rèp): {'direct': {...}, 'uib': {...}}}}.
    DOC: t_rel = t_rellotge − retard_DOC − t_injecció. Tram: COLUMN, des de l'inici del
    tram previ fins a l'inici de la injecció següent (l'última: durada de mostra de la
    config); BP, la finestra fixa `continuum.bp_window_min`, igual per a totes. Punts del
    Sievers tal qual. UIB: t_CSV − retard_UIB, mateix tram. Línia base: `baseline_rule`
    (per defecte `continuum.baseline_rule`): 'regla_actual' = get_baseline_value sobre el
    tall, com avui; 'mediana_tram_previ' = mediana de [pre_from, pre_to) de baseline_checks.
    Les dues es guarden (baseline_alt). KHP: posa la posició del 254 identificat
    (khp_peak_target_min) o, si no n'hi ha, khp_no_peak. No toca `imported`."""
    from hpsec_core import get_baseline_value, map_timeouts_to_injection
    from hpsec_config import get_config
    cfg = _cfg(config)
    config = config or get_config()
    rule = baseline_rule or cfg["baseline_rule"]
    if rule not in ("regla_actual", "mediana_tram_previ"):
        raise ValueError("continuum.baseline_rule desconeguda: %r" % rule)
    raw = _toc_raw(imported)
    if delays is None:
        delays = measure_sequence_delays(imported, config, toc_raw=raw)
    mode = delays["mode"]
    is_bp = mode == "bp"
    base_mode = "BP" if is_bp else "COLUMN"
    al = imported.get("bp_alignment") or {}
    if raw is None:
        return {"delays": delays, "replicas": {}, "error": "sense Sievers"}
    t_toc, y_toc, idx_df = raw
    d_doc = delays["doc"]["delay_min"]
    d_uib = delays["uib"]["delay_min"]
    from hpsec_baseline_checks import get_params as _bl_params
    blp = _bl_params()
    pre_from, pre_to = blp["pre_from_min"], blp["pre_to_min"]
    bp_win = cfg["bp_window_min"]

    def _bases(t, y):
        """(valor, origen) de cada regla: regla d'avui sobre el tall i mediana del tram
        previ (si no n'hi ha, None)."""
        cur = (float(get_baseline_value(t, y, mode=base_mode)),
               "regla actual: get_baseline_value %s sobre el tall" % base_mode)
        m_ = (t >= pre_from) & (t < pre_to)
        pre = ((float(np.median(y[m_])), "mediana tram previ [%g, %g)" % (pre_from, pre_to))
               if m_.sum() >= 3 else (None, "sense tram previ"))
        if rule == "regla_actual":
            return cur, pre
        return (pre if pre[0] is not None else
                (cur[0], "sense tram previ: " + cur[1])), cur

    khp = {(r["sample"], r["replica"]): r for r in delays.get("replicas") or []}
    tol = cfg["khp_doc_peak_tol_min"]
    dur = config.get("sequence", "sample_duration_bp" if is_bp else "sample_duration_column")
    injs = sorted((p for p in al.get("per_injection") or []), key=lambda p: p["inj_idx"])
    out = {}
    for j, p in enumerate(injs):
        if not p.get("sample") or p.get("t_hplc") is None:
            continue
        t_inj = p["t_hplc"]
        nxt = next((q["t_hplc"] for q in injs[j + 1:] if q.get("t_hplc") is not None), None)
        if is_bp:
            start_rel, end_rel = float(bp_win[0]), float(bp_win[1])
            cad = (nxt - t_inj) if nxt is not None else None
        else:
            start_rel, end_rel = pre_from, ((nxt - t_inj) if nxt is not None else dur)
            cad = None
        t_rel_all = t_toc - d_doc - t_inj
        m = (t_rel_all >= start_rel) & (t_rel_all < end_rel)
        entry = {}
        kr = khp.get((p["sample"], str(p["replica"])))
        khp_keys = {}
        if kr is not None:
            k = kr.get("k254") or {}
            if k.get("found"):
                khp_keys = {"khp_peak_target_min": float(k["t_peak"]), "khp_peak_tol_min": float(tol)}
            else:
                khp_keys = {"khp_no_peak": "sense pic de KHP al 254: " + (
                    k.get("reason") or kr.get("reason_doc") or "sense traça de 254")}
        if m.sum() > 10:
            t = t_rel_all[m]
            y = y_toc[m]
            rows = idx_df[m]
            (bl, bl_src), (bl_alt, bl_alt_src) = _bases(t, y)
            rs, re_ = int(rows[0]) + 8, int(rows[-1]) + 8   # convenció TOC_Row (fila Excel)
            ti = map_timeouts_to_injection(imported.get("seq_timeouts") or [], rs, re_,
                                           t_rel=t, is_bp=is_bp)
            entry["direct"] = dict({
                "path": "continu:2-TOC", "t": t, "y": y, "y_net": y - bl, "baseline": bl,
                "baseline_source": bl_src, "baseline_alt": bl_alt, "baseline_alt_source": bl_alt_src,
                "row_start": rs, "row_end": re_, "timeout_info": ti,
                "timeout_at_boundary": ti.get("timeout_at_boundary", False),
                "boundary_timeout": ti.get("boundary_timeout"),
                "delay_doc_min": d_doc, "t_injection_clock": t_inj,
                "window_rel_min": (start_rel, end_rel), "cadence_min": cad,
                "window_overlaps_next": bool(cad is not None and end_rel - start_rel > cad),
                "end_rel_min": end_rel}, **khp_keys)
        rd = (((imported.get("samples") or {}).get(p["sample"]) or {}).get("replicas") or {}).get(
            str(p["replica"])) or {}
        u = _read_uib(rd) if d_uib is not None else None
        if u is not None:
            tu = u[0] - d_uib
            yu = u[1]
            if is_bp:
                mu = (tu >= start_rel) & (tu < end_rel)
                tu, yu = tu[mu], yu[mu]
            if len(tu) > 10:
                (blu, blu_src), (blu_alt, blu_alt_src) = _bases(tu, yu)
                old_u = rd.get("uib") or {}
                entry["uib"] = {"path": old_u.get("path"), "df": old_u.get("df"), "t": tu, "y": yu,
                                "y_net": yu - blu, "baseline": blu, "baseline_source": blu_src,
                                "baseline_alt": blu_alt, "baseline_alt_source": blu_alt_src,
                                "timeout_info": old_u.get("timeout_info"),
                                "timeout_at_boundary": old_u.get("timeout_at_boundary", False),
                                "delay_uib_min": d_uib}
        if khp_keys and "direct" not in entry:
            entry["khp_keys"] = khp_keys
        out[(p["sample"], str(p["replica"]))] = entry
    return {"delays": delays, "replicas": out, "baseline_rule": rule}


def imported_with_continuum(imported, continuum):
    """Còpia de `imported` (rèpliques noves, la resta compartida i sense tocar) amb les
    traces del continu en lloc de les actuals. Per comparar; l'original no canvia."""
    import copy
    new = dict(imported)
    new["samples"] = {}
    for sn, sd in (imported.get("samples") or {}).items():
        sd2 = dict(sd)
        sd2["replicas"] = {}
        for rk, rd in (sd.get("replicas") or {}).items():
            rd2 = dict(rd)
            c = (continuum.get("replicas") or {}).get((sn, str(rk))) or {}
            if c.get("direct"):
                rd2["direct"] = c["direct"]
            if c.get("uib"):
                rd2["uib"] = c["uib"]
            sd2["replicas"][rk] = rd2
        new["samples"][sn] = sd2
    new[PARALLEL_KEY] = {"delays": copy.deepcopy(continuum.get("delays"))}
    return new
