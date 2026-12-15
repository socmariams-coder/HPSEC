# -*- coding: utf-8 -*-
"""Continu únic, fase 1b: taula camí actual vs camí nou (hpsec_continuum).

Canvis respecte a la fase 1 (encàrrec de la revisora, 15/12/2026):
- la línia base del camí nou és la regla d'avui (get_baseline_value sobre el tall); la
  mediana de [−2, 0) passa a la columna alternativa;
- el pic DOC del KHP és el que cau sobre el 254 identificat; sense pic de KHP, sense àrea;
- BP: finestra fixa d'integració `continuum.bp_window_min`, igual per a totes.

Sobre còpies (_SandboxSeq). Res s'escriu a Dades3. Mateixa estructura de taula que la
fase 1; columnes afegides al final per separar causes (vegeu `HEADER`).

Ús: python _verificacio/continuo_unico_fase1b.py [SEQ ...]
Sortida: _verificacio/continuo_unico_fase1b.csv (separador ';').
"""
import copy
import csv
import os
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import logging  # noqa: E402
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402

SEQS = ["292_SEQ_CAL_BP", "300_SEQ_BP", "308_SEQ_BP", "309_SEQ", "303_SEQ", "288_SEQ"]
KHP_ONLY = ["306_SEQ_CAL"]              # localització i àrea dels KHP
FRACS = ["BioP", "HS", "BB", "SB", "LMW", "total"]
OUT = os.path.join(HERE, "continuo_unico_fase1b.csv")

HEADER = ["nivell", "seq", "mostra", "replica", "concepte", "actual", "nou", "dif", "dif_pct",
          "nou_mediana_tram_previ", "dif_pct_mediana_tram_previ", "nota",
          # columnes per separar causes (només àrees/ppm de mostres i KHP)
          "nou_valor_baseline_actual", "dif_pct_valor_baseline_actual",
          "aux", "dif_pct_aux", "aux_descripcio"]


def _r(x, n=4):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        return "" if np.isnan(x) else round(float(x), n)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _pct(a, b):
    if not isinstance(a, float) or not isinstance(b, float) or a == 0:
        return ""
    return round(100.0 * (b - a) / abs(a), 3)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _clock(al, t_min):
    try:
        t0 = datetime.fromisoformat(al["t0_clock"])
        return (t0 + timedelta(minutes=float(t_min))).strftime("%d/%m %H:%M")
    except (KeyError, TypeError, ValueError):
        return ""


def _no_shift(cal):
    c = copy.copy(cal)
    for k in ("shift_direct", "shift_uib", "shift_min", "shift_min_u", "shift"):
        if k in c:
            c[k] = 0.0
    return c


def _areas(rep):
    v = (rep.get("areas") or {}).get("DOC") or {}
    return {f: v.get(f) for f in FRACS if isinstance(v.get(f), (int, float))}


def _doc_arrays(rep):
    t = rep.get("t_doc")
    y = rep.get("y_doc_direct_net")
    if y is None:
        y = rep.get("y_doc_net")
    if t is None or y is None or len(t) != len(y):
        return None
    return np.asarray(t, float), np.asarray(y, float)


def _peak_in_limits(rep):
    """Temps del màxim del senyal analitzat DINS els límits d'integració del pic."""
    pi = rep.get("peak_info") or {}
    arr = _doc_arrays(rep)
    if not pi.get("valid") or arr is None or pi.get("t_start") is None:
        return None
    t, y = arr
    m = (t >= pi["t_start"]) & (t <= pi["t_end"])
    if not m.any():
        return None
    return float(t[np.where(m)[0][int(np.nanargmax(y[m]))]])


def _exact_fraction(t, y, a, b, dt_shift=0.0):
    """Àrea de max(y, 0) entre a i b amb les vores interpolades (no només els punts
    interiors, com fa l'anàlisi). dt_shift: desplaça l'eix del senyal (t + dt_shift)."""
    t = np.asarray(t, float) + dt_shift
    y = np.maximum(y, 0)
    if a < t[0]:
        a = t[0]
    if b > t[-1]:
        b = t[-1]
    if b <= a:
        return 0.0
    m = (t > a) & (t < b)
    tt = np.concatenate([[a], t[m], [b]])
    yy = np.concatenate([[np.interp(a, t, y)], y[m], [np.interp(b, t, y)]])
    return float(np.trapezoid(yy, tt))


def _local_linear_area(t, y, tp, left=3.0, right=4.0):
    """Àrea sobre una base lineal local entre tp−left i tp+right (mesura de contrast,
    la de la revisora per a la 303)."""
    a, b = tp - left, tp + right
    m = (t >= a) & (t <= b)
    if m.sum() < 5:
        return None
    tt, yy = t[m], y[m]
    ya = float(np.median(yy[tt <= a + 0.1]))
    yb = float(np.median(yy[tt >= b - 0.1]))
    base = ya + (yb - ya) * (tt - tt[0]) / (tt[-1] - tt[0])
    return float(np.trapezoid(yy - base, tt))


def _baseline_zone(t, y, mode):
    """Zona que fa servir get_baseline_value (replica la selecció, per explicar-la)."""
    from hpsec_config import get_config
    bc = get_config().get("baseline", default={})
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    n = len(y)
    if mode == "BP":
        k = max(10, int(n * bc.get("bp_start_pct", 15) / 100))
        if np.median(y[:k]) <= np.median(y[-k:]):
            return "inici %.2f–%.2f" % (t[0], t[k - 1])
        return "final %.2f–%.2f" % (t[-k], t[-1])
    k = max(10, int(n * bc.get("column_start_pct", 15) / 100))
    return "inici %.2f–%.2f" % (t[0], t[k - 1])


def _variant(imp, cont, raw, build):
    """Còpia del camí nou on `build(sname, rk, dn, do)` pot substituir el directe."""
    import hpsec_continuum as hc
    v = hc.imported_with_continuum(imp, cont)
    for sname, sd in v["samples"].items():
        for rk, rd in sd["replicas"].items():
            dn = rd.get("direct") or {}
            do = ((imp["samples"][sname]["replicas"].get(rk) or {}).get("direct") or {})
            if dn.get("path") != "continu:2-TOC":
                continue
            nd = build(sname, rk, dn, do)
            if nd is not None:
                rd["direct"] = nd
    return v


def run_seq(seq_name, rows, khp_only=False):
    from test_robustesa_audit import _SandboxSeq
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_continuum as hc
    from hpsec_core import map_timeouts_to_injection, apply_shift
    from hpsec_calibrate import calibrate_from_import, get_seq_acquisition_date
    from hpsec_delay import read_current_delay
    from hpsec_config import get_config

    def add(nivell, mostra, rep, concepte, actual="", nou="", nota="", dif=None, alt="",
            nbl="", aux="", aux_desc=""):
        a, b = _r(actual), _r(nou)
        if dif is None and isinstance(a, float) and isinstance(b, float):
            dif = round(b - a, 4)
        c, e, g = _r(alt), _r(nbl), _r(aux)
        rows.append([nivell, seq_name, mostra, rep, concepte, a, b, "" if dif is None else dif,
                     _pct(a, b), c, _pct(a, c), nota, e, _pct(a, e), g, _pct(a, g), aux_desc])

    print("==", seq_name, flush=True)
    with _SandboxSeq(seq_name) as seq:
        imp = hi.import_sequence(seq)
        al = imp["bp_alignment"]
        mode = "BP" if imp.get("method") == "BP" else "COLUMN"
        raw = hc._toc_raw(imp)
        t_toc, y_toc, idx_df = raw
        pos = {int(i): k for k, i in enumerate(idx_df)}
        d = hc.measure_sequence_delays(imp, toc_raw=raw)
        cont = hc.build_injections_from_continuum(imp, delays=d)                       # regla d'avui
        cont_alt = hc.build_injections_from_continuum(imp, delays=d, baseline_rule="mediana_tram_previ")
        d_doc = d["doc"]["delay_min"]
        per = {(p.get("sample"), str(p.get("replica"))): p for p in al["per_injection"]}
        cfgc = hc._cfg()

        cal = calibrate_from_import(imp)
        res_a = ha.analyze_sequence(imp, cal, do_quantify=False)
        cal_n = _no_shift(cal)
        sh_cal = float(cal.get("shift_direct") or 0.0)

        # Variants del camí nou
        def _with_bl(dn, bl):
            return dict(dn, y_net=np.asarray(dn["y"], float) - bl, baseline=bl)

        def b_blcur(sname, rk, dn, do):          # tall nou + VALOR de la línia base actual
            return _with_bl(dn, do["baseline"]) if do.get("baseline") is not None else None

        def b_aux(sname, rk, dn, do):
            if do.get("baseline") is None:
                return None
            if mode == "BP":
                # inici nou, final actual, valor de línia base actual
                i0 = pos.get(int(dn["row_start"]) - 8)
                i1 = pos.get(int(do["row_end"]) - 8) if do.get("row_end") else None
                if i0 is None or i1 is None or i1 - i0 < 10:
                    return None
                t = t_toc[i0:i1 + 1] - d_doc - dn["t_injection_clock"]
                y = y_toc[i0:i1 + 1]
                ti = map_timeouts_to_injection(imp.get("seq_timeouts") or [], int(dn["row_start"]),
                                               int(do["row_end"]), t_rel=t, is_bp=True)
                return dict(dn, t=t, y=y, y_net=y - do["baseline"], baseline=do["baseline"],
                            row_end=int(do["row_end"]), timeout_info=ti)
            # COLUMN: remostreig del shift actual (part fraccionària respecte al pas del Sievers)
            rd = imp["samples"][sname]["replicas"].get(rk) or {}
            if (rd.get("uib") or {}).get("t") is None or abs(sh_cal) <= 0.001:   # sense shift (no DUAL)
                return None
            t = np.asarray(dn["t"], float)
            dt = float(np.median(np.diff(t)))
            frac = sh_cal - round(sh_cal / dt) * dt
            yn = apply_shift(t, t, np.asarray(dn["y"], float) - do["baseline"], frac)
            return dict(dn, y_net=yn, baseline=do["baseline"], _resample_frac_min=frac)

        def b_nokhp(sname, rk, dn, do):           # sense identitat del KHP (àrea com fins ara)
            if "khp_peak_target_min" not in dn and "khp_no_peak" not in dn:
                return None
            nd = dict(dn)
            for k in ("khp_peak_target_min", "khp_peak_tol_min", "khp_no_peak"):
                nd.pop(k, None)
            return nd

        imp_n = hc.imported_with_continuum(imp, cont)
        imp_alt = hc.imported_with_continuum(imp, cont_alt)
        imp_bl = _variant(imp, cont, raw, b_blcur)
        imp_aux = _variant(imp, cont, raw, b_aux)
        imp_nk = _variant(imp, cont, raw, b_nokhp)
        _orig = ha.get_all_active_calibrations
        ha.get_all_active_calibrations = lambda *a, **k: [_no_shift(c) for c in _orig(*a, **k)]
        try:
            res_n = ha.analyze_sequence(imp_n, cal_n, do_quantify=False)
            res_nk = ha.analyze_sequence(imp_nk, cal_n, do_quantify=False)
            res_bl = ha.analyze_sequence(imp_bl, cal_n, do_quantify=False)
            if not khp_only:
                res_alt = ha.analyze_sequence(imp_alt, cal_n, do_quantify=False)
                res_aux = ha.analyze_sequence(imp_aux, cal_n, do_quantify=False)
        finally:
            ha.get_all_active_calibrations = _orig
        if khp_only:
            res_alt = res_aux = {}
        seq_date = get_seq_acquisition_date(seq)
        aux_desc = ("inici nou, final actual, valor de línia base actual" if mode == "BP" else
                    "tall nou + valor de línia base actual + remostreig del shift actual "
                    "(part fraccionària, %+.4f min)" % sh_cal)

        # --- nivell seqüència ---
        md = hi.measure_doc_delay(al)
        refs = d["refs"]
        add("SEQ", "", "", "retard DOC (min)", md["delay_min"], d_doc,
            "actual: %s | nou: %s" % (md["source"], d["doc"]["source"]))
        add("SEQ", "", "", "retard UIB (min)", (al.get("uib_alignment") or {}).get("offset_min"),
            d["uib"]["delay_min"], "nou: %s" % d["uib"]["source"])
        add("SEQ", "", "", "retard per hores (min)", "", refs["hours"], "",
            dif="" if refs["hours"] is None else round(d_doc - refs["hours"], 4))
        if not khp_only:
            mf = hi.resolve_master_path(seq, imp.get("master_file"))
            vig = read_current_delay(mf) if mf else None
            add("SEQ", "", "", "0-INFO Net delay (Suite) (min)", "", refs["info_suite"],
                "fila escrita per la Suite" if refs["info_suite"] is not None else "no hi és")
            add("SEQ", "", "", "retard vigent MasterFile (read_current_delay)", "", vig, "dif = nou − vigent",
                dif="" if vig is None else round(d_doc - vig, 4))
            add("SEQ", "", "", "shift DOC aplicat a l'anàlisi (min)", cal.get("shift_direct"), 0.0,
                "BP: no s'aplica (finestres reassignades)" if mode == "BP" else
                "només a les rèpliques amb UIB (DUAL)")
        add("SEQ", "", "", "regla de línia base del camí nou", "get_baseline_value (finestra actual)",
            cont["baseline_rule"], "alternativa: mediana_tram_previ")
        if mode == "BP":
            add("SEQ", "", "", "finestra BP (min rel. a la injecció)", "reassignada per injecció",
                "%g – %g" % tuple(cfgc["bp_window_min"]), "continuum.bp_window_min; igual per a totes")

        # --- per rèplica ---
        kr_ = {(r["sample"], r["replica"]): r for r in d["replicas"]}
        g = lambda res: res.get("samples_grouped") or {}  # noqa: E731
        sa, sn_, snk, salt, sbl, saux = g(res_a), g(res_n), g(res_nk), g(res_alt), g(res_bl), g(res_aux)
        tf = get_config().get("time_fractions")
        for sname in sorted(set(sa) | set(sn_)):
            is_khp = hi._is_khp_name(sname)
            if khp_only and not is_khp:
                continue
            rep_of = lambda grp, rk: (((grp.get(sname) or {}).get("replicas") or {}).get(rk) or {})  # noqa: E731
            rks = set(((sa.get(sname) or {}).get("replicas") or {})) | set(((sn_.get(sname) or {}).get("replicas") or {}))
            for rk in sorted(rks, key=str):
                a, b = rep_of(sa, rk), rep_of(sn_, rk)
                b_nk, b_alt, b_bl, b_aux = rep_of(snk, rk), rep_of(salt, rk), rep_of(sbl, rk), rep_of(saux, rk)
                bla = ((imp["samples"].get(sname) or {}).get("replicas") or {}).get(rk, {}).get("direct") or {}
                bln = ((cont["replicas"].get((sname, str(rk))) or {}).get("direct") or {})
                tcl = np.asarray(al["toc_continuous"]["t"], float)
                mis = None
                sh = 0.0 if mode == "BP" else sh_cal
                if bla.get("row_start") and bln.get("row_start") and bln.get("t") is not None:
                    i_a, i_n = int(bla["row_start"]) - 8, int(bln["row_start"]) - 8
                    if 0 <= i_a < len(tcl) and 0 <= i_n < len(tcl):
                        mis = float(tcl[i_n] - tcl[i_a] + sh - np.asarray(bln["t"], float)[0])
                if is_khp:
                    kr = kr_.get((sname, str(rk))) or {}
                    k = kr.get("k254") or {}
                    t254 = k.get("t_peak")
                    add("KHP", sname, rk, "pic 254 (min)", per.get((sname, str(rk)), {}).get("t_dad_peak_rel"),
                        t254, "" if k.get("found") else "nou: " + str(k.get("reason", "")))
                    pia, pib, pik = a.get("peak_info") or {}, b.get("peak_info") or {}, b_nk.get("peak_info") or {}
                    tmb = _peak_in_limits(b)
                    nota = ("sense pic de KHP: no dona àrea per a la recta; pendent de decisió (regla 6) — %s"
                            % b.get("khp_no_peak")) if b.get("khp_no_peak") else ""
                    pibl = b_bl.get("peak_info") or {}
                    add("KHP", sname, rk, "àrea pic DOC (peak_info)", pia.get("area"),
                        pib.get("area") if pib.get("valid") else None, nota,
                        alt=((b_alt.get("peak_info") or {}).get("area")),
                        nbl=pibl.get("area") if pibl.get("valid") else None,
                        aux=pik.get("area"), aux_desc="aux = mateix tall nou sense identitat del KHP (pic més prominent)")
                    add("KHP", sname, rk, "límits integració (min)",
                        "%s–%s" % (_r(pia.get("t_start"), 2), _r(pia.get("t_end"), 2)),
                        ("%s–%s" % (_r(pib.get("t_start"), 2), _r(pib.get("t_end"), 2))) if pib.get("valid") else "",
                        "sense identitat: %s–%s; amb el valor de línia base actual: %s–%s" % (
                            _r(pik.get("t_start"), 2), _r(pik.get("t_end"), 2),
                            _r(pibl.get("t_start"), 2), _r(pibl.get("t_end"), 2)))
                    arr_kb = _doc_arrays(b_bl)
                    if arr_kb is not None and pia.get("t_start") is not None and mis is not None and abs(mis) < 1.0:
                        from hpsec_core import apply_smoothing
                        tk, yk = arr_kb[0], apply_smoothing(arr_kb[1])
                        lo, hi_ = pia["t_start"] - mis, pia["t_end"] - mis
                        mk = (tk >= lo) & (tk <= hi_)
                        add("KHP", sname, rk, "àrea pic DOC entre els límits actuals (tall nou, valor de línia base actual)",
                            pia.get("area"), float(np.trapezoid(yk[mk], tk[mk])) if mk.sum() > 2 else None,
                            "límits actuals %.2f–%.2f situats al tall nou (desalineació %+.4f min); "
                            "si aquí no canvia, la diferència són els límits del pic" % (lo, hi_, mis))
                    add("KHP", sname, rk, "màxim dins els límits − pic 254 (min)",
                        None, (tmb - t254) if (tmb is not None and t254 is not None) else None,
                        "nou: retard de la rèplica %s" % _r(kr.get("delay_doc"), 4))
                    if mode == "COLUMN" and t254 is not None and bln.get("t") is not None:
                        tt = np.asarray(bln["t"], float)
                        yy = np.asarray(bln["y"], float)
                        add("KHP", sname, rk, "àrea pic DOC base lineal local (−3/+4 min del 254)",
                            "", _local_linear_area(tt, yy, t254), "contrast (mesura de la revisora per a la 303)")
                    qa = ha.quantify_sample(a, cal, mode=mode, seq_date=seq_date) if a.get("processed") else {}
                    qb = ha.quantify_sample(b, cal, mode=mode, seq_date=seq_date) if b.get("processed") else {}
                    add("KHP", sname, rk, "ppm DOC (mateixa recta)", (qa or {}).get("concentration_ppm_direct"),
                        (qb or {}).get("concentration_ppm_direct"))
                    if khp_only:
                        continue
                fa, fb = _areas(a), _areas(b)
                fal, fbl, fax = _areas(b_alt), _areas(b_bl), _areas(b_aux)
                for f in FRACS:
                    if f in fa or f in fb:
                        add("MOSTRA", sname, rk, "àrea DOC %s" % f, fa.get(f), fb.get(f), alt=fal.get(f),
                            nbl=fbl.get(f), aux=fax.get(f), aux_desc=aux_desc)
                # Vores de fracció: mateixa traça, vores interpolades (COLUMN)
                arr_a, arr_bl = _doc_arrays(a), _doc_arrays(b_bl)
                if mode == "COLUMN" and arr_a is not None and arr_bl is not None and mis is not None \
                        and abs(mis) < 1.0 and "total" in fa:
                    lo, hi_ = arr_a[0][0] - mis, arr_a[0][-1] - mis
                    mt = (arr_bl[0] >= lo) & (arr_bl[0] <= hi_)
                    add("MOSTRA", sname, rk, "àrea DOC total dins el tram actual (tall nou, valor de línia base actual)",
                        fa.get("total"), float(np.trapezoid(np.maximum(arr_bl[1][mt], 0), arr_bl[0][mt])),
                        "tram actual %.2f–%.2f situat al tall nou; el nou integra també %.2f–%.2f i %.2f–%.2f"
                        % (lo, hi_, arr_bl[0][0], lo, hi_, arr_bl[0][-1]))
                if mode == "COLUMN" and arr_a is not None and arr_bl is not None:
                    for f in FRACS[:-1]:
                        w = tf.get(f)
                        if not w:
                            continue
                        add("MOSTRA", sname, rk, "àrea DOC %s amb vores interpolades" % f,
                            _exact_fraction(arr_a[0], arr_a[1], w["start"], w["end"]),
                            _exact_fraction(arr_bl[0], arr_bl[1], w["start"], w["end"]),
                            "les dues amb el valor de línia base actual; si aquí no canvia, la "
                            "diferència és quins punts cauen dins la fracció")
                        if mis is not None:
                            add("MOSTRA", sname, rk, "àrea DOC %s amb vores interpolades i el nou desplaçat %+.4f min" % (f, mis),
                                _exact_fraction(arr_a[0], arr_a[1], w["start"], w["end"]),
                                _exact_fraction(arr_bl[0], arr_bl[1], w["start"], w["end"], dt_shift=mis),
                                "el nou situat on el té el camí actual (desalineació residual)")
                qs = {}
                for nm, rr in (("a", a), ("b", b), ("alt", b_alt), ("bl", b_bl), ("aux", b_aux)):
                    qs[nm] = (ha.quantify_sample(rr, cal, mode=mode, seq_date=seq_date)
                              if rr.get("processed") else {}) or {}
                pp = {k_: v.get("concentration_ppm_direct") for k_, v in qs.items()}
                add("MOSTRA", sname, rk, "ppm DOC (mateixa recta)", pp["a"], pp["b"], alt=pp["alt"],
                    nbl=pp["bl"], aux=pp["aux"], aux_desc=aux_desc,
                    nota="recta: %s (rf %s, intercept %s)" % (qs["b"].get("calibration_source"),
                                                             _r(qs["b"].get("rf_mass_cal_used"), 3),
                                                             _r(qs["b"].get("intercept"), 3)))
                if mode == "BP" and all(isinstance(pp[k_], float) for k_ in ("a", "aux", "bl", "b")) and pp["a"]:
                    p0 = abs(pp["a"])
                    add("MOSTRA", sname, rk, "desglossament ppm: inici / final / línia base (% de l'actual)",
                        "", "%+.2f / %+.2f / %+.2f" % (100 * (pp["aux"] - pp["a"]) / p0,
                                                       100 * (pp["bl"] - pp["aux"]) / p0,
                                                       100 * (pp["b"] - pp["bl"]) / p0),
                        "inici = finestra amb l'inici nou i el final actual; final = finestra nova "
                        "sencera; línia base = regla sobre la finestra nova en lloc del valor actual "
                        "(l'ordre importa poc: vegeu RESPOSTA)")
                # Línia base: valor actual, regla sobre el tall nou, zona usada
                zone_a = _baseline_zone(bla["t"], bla["y"], mode) if bla.get("t") is not None and len(bla["t"]) > 10 else ""
                zone_n = _baseline_zone(bln["t"], bln["y"], mode) if bln.get("t") is not None and len(bln["t"]) > 10 else ""
                rule_on_cur = None
                if bla.get("t") is not None and len(bla["t"]) > 10:
                    from hpsec_core import get_baseline_value
                    rule_on_cur = get_baseline_value(bla["t"], bla["y"], mode=mode)
                bl_a, bl_n = _f(bla.get("baseline")), _f(bln.get("baseline"))
                why = ""
                if bl_a is not None and bl_n is not None and abs(bl_n - bl_a) > 0.005 * max(abs(bl_a), 1e-9):
                    why = "no coincideix: zona actual %s, nova %s (min rel.)" % (zone_a, zone_n)
                    if rule_on_cur is not None and abs(rule_on_cur - bl_a) > 1e-6:
                        why += "; la regla sobre la finestra actual dona %.4g (el valor actual és d'una altra finestra)" % rule_on_cur
                add("MOSTRA", sname, rk, "baseline DOC", bl_a, bl_n,
                    why or ("coincideix (zona %s)" % zone_n if zone_n else ""),
                    alt=bln.get("baseline_alt"))
                to_n = [round(x, 2) for x in ((bln.get("timeout_info") or {}).get("t_positions") or [])]
                add("MOSTRA", sname, rk, "timeouts Sievers (min, on els situa l'anàlisi)",
                    " ".join(str(round(x, 2)) for x in ((bla.get("timeout_info") or {}).get("t_positions") or [])),
                    " ".join(map(str, to_n)),
                    ("al senyal desplaçat el timeout és a %s" % " ".join(
                        str(round(x + sh_cal, 2)) for x in ((bla.get("timeout_info") or {}).get("t_positions") or [])))
                    if (mode == "COLUMN" and abs(sh_cal) > 0.001 and (bla.get("timeout_info") or {}).get("t_positions")) else "")
                add("MOSTRA", sname, rk, "DOC directe del Sievers", "sí" if bla.get("t") is not None else "no",
                    "sí" if bln.get("t") is not None else "no",
                    "" if bln.get("t") is not None else
                    "sense lectures del Sievers per a aquesta injecció: l'anàlisi estima el DOC des de la UIB")
                add("MOSTRA", sname, rk, "desalineació del camí actual (min)", "", mis,
                    "posició al camí actual − posició al nou d'una mateixa lectura del Sievers")
                add("MOSTRA", sname, rk, "files 2-TOC (inici–fi)",
                    "%s–%s" % (bla.get("row_start"), bla.get("row_end")) if bla.get("row_start") else "",
                    "%s–%s" % (bln.get("row_start"), bln.get("row_end")) if bln.get("row_start") else "",
                    ("inici %+d files, final %+d files" % (bln["row_start"] - bla["row_start"],
                                                           bln["row_end"] - bla["row_end"]))
                    if bla.get("row_start") and bln.get("row_start") else "")
                add("MOSTRA", sname, rk, "tram DOC (min rel.)",
                    "%s–%s" % (_r(np.asarray(bla["t"])[0], 2), _r(np.asarray(bla["t"])[-1], 2)) if bla.get("t") is not None and len(bla.get("t")) else "",
                    "%s–%s" % (_r(np.asarray(bln["t"])[0], 2), _r(np.asarray(bln["t"])[-1], 2)) if bln.get("t") is not None and len(bln.get("t")) else "",
                    ("cadència %.2f min%s" % (bln["cadence_min"], "; la finestra SOLAPA la injecció següent"
                                              if bln.get("window_overlaps_next") else ""))
                    if bln.get("cadence_min") else "")


def _span(txt):
    try:
        a, b = str(txt).replace("–", " ").split()
        return float(a), float(b)
    except ValueError:
        return None


def classify(rows, llindar_pct=1.0):
    """Columna 'causa' per a cada àrea o ppm que canvia > llindar_pct %. Criteris mesurats,
    en ordre; s'apunten tots els que es compleixen:
      sense Sievers  DOC estimat des de la UIB.
      desalineat     el camí actual situa les lectures > 0,2 min lluny del nou.
      zeros          COLUMN: apply_shift omple de zeros un tram que toca la fracció.
      timeout        hi ha un timeout dins la fracció (o a 0,1 min de la vora).
      línia base     amb el VALOR de línia base actual sobre el tall nou, el canvi baixa a
                     ≤ 1 % (o a menys de la meitat: «en part»).
      vores          (COLUMN, fraccions) la fracció amb vores interpolades no canvia (≤ 1 %)
                     amb el mateix valor de línia base: la diferència és quins punts del
                     Sievers cauen dins la fracció (fase de la graella de temps).
      remostreig     (COLUMN) el tall nou remostrejat com el shift actual reprodueix l'actual
                     (≤ 1 %) i sense remostreig no.
      finestra BP    canvia l'inici o el final de la finestra.
      pic KHP        el pic integrat és un altre (identitat del 254).
    Sense cap criteri: 'per explicar'."""
    from hpsec_config import get_config
    tf = get_config().get("time_fractions")
    win = {k: (v["start"], v["end"]) for k, v in tf.items()}
    mode_bp, info, vores = {}, {}, {}
    for r in rows[1:]:
        if r[0] == "SEQ" and r[4] == "finestra BP (min rel. a la injecció)":
            mode_bp[r[1]] = True
        if r[0] == "SEQ" and r[4] == "shift DOC aplicat a l'anàlisi (min)":
            info[(r[1], "shift")] = _f(r[5]) or 0.0
        if r[0] == "MOSTRA" and r[4] in ("tram DOC (min rel.)", "files 2-TOC (inici–fi)",
                                         "timeouts Sievers (min, on els situa l'anàlisi)",
                                         "desalineació del camí actual (min)", "DOC directe del Sievers"):
            info.setdefault((r[1], r[2], r[3]), {})[r[4]] = (r[5], r[6], r[11])
        if r[0] == "MOSTRA" and r[4].endswith("amb vores interpolades"):
            vores[(r[1], r[2], r[3], r[4].split()[2])] = _f(r[8])
        if r[4].startswith("àrea pic DOC entre els límits actuals"):
            vores[(r[1], r[2], r[3], "limits")] = _f(r[8])
        if r[4].startswith("àrea DOC total dins el tram actual"):
            vores[(r[1], r[2], r[3], "tram")] = (_f(r[8]), r[11])
        if r[0] == "MOSTRA" and "i el nou desplaçat" in r[4]:
            vores[(r[1], r[2], r[3], r[4].split()[2], "mis")] = (_f(r[8]), r[4].split()[-2])
    for r in rows[1:]:
        r.append("")
        if r[0] not in ("MOSTRA", "KHP") or not (r[4].startswith("àrea") or r[4].startswith("ppm")):
            continue
        if "vores interpolades" in r[4] or "base lineal local" in r[4] or "entre els límits actuals" in r[4] \
                or "dins el tram actual" in r[4]:
            continue
        pct = _f(r[8])
        if pct is None or abs(pct) <= llindar_pct:
            continue
        key = (r[1], r[2], r[3])
        inf = info.get(key, {})
        bp = mode_bp.get(r[1], False)
        sh = 0.0 if bp else (info.get((r[1], "shift")) or 0.0)
        frac = r[4].replace("àrea DOC ", "")
        w = win.get(frac, (-1e9, 1e9))
        tr_a = _span((inf.get("tram DOC (min rel.)") or ("", "", ""))[0])
        causes = []
        if r[4].startswith("àrea pic DOC"):
            aux = _f(r[15])
            if aux is not None and abs(aux - pct) > 0.5:
                causes.append("pic KHP: sense la identitat del 254 el canvi seria %+.2f %%" % aux)
        sv = inf.get("DOC directe del Sievers")
        if sv and sv[1] == "no":
            causes.append("sense Sievers: DOC estimat des de la UIB (%s)" %
                          ("tampoc al camí actual" if sv[0] == "no" else "el camí actual sí que en té"))
        mis = _f((inf.get("desalineació del camí actual (min)") or ("", "", ""))[1])
        if mis is not None and abs(mis) > 0.2:
            causes.append("camí actual desalineat %+.2f min" % mis)
        if abs(sh) > 0.05 and tr_a:
            z = (tr_a[0], tr_a[0] + sh) if sh > 0 else (tr_a[1] + sh, tr_a[1])
            if z[0] < w[1] and z[1] > w[0]:
                causes.append("zeros d'apply_shift a %.2f–%.2f min (shift %+.2f)" % (z[0], z[1], sh))
        tos = (inf.get("timeouts Sievers (min, on els situa l'anàlisi)") or ("", "", ""))
        t_new = [float(x) for x in str(tos[1]).split()] if tos[1] else []
        t_cur = [float(x) for x in str(tos[0]).split()] if tos[0] else []
        near = [t for t in t_new + t_cur if w[0] - 0.1 <= t <= w[1] + 0.1]
        if near and (frac in win or abs(sh) > 0.05):
            causes.append("timeout dins la fracció: l'actual el situa a %s, al senyal és a %s"
                          % (" ".join("%.2f" % t for t in t_cur), " ".join("%.2f" % t for t in t_new)))
        pbl = _f(r[13])
        if pbl is not None:
            if abs(pbl) <= llindar_pct:
                causes.append("línia base: regla sobre una altra finestra (amb el valor actual: %+.2f %%)" % pbl)
            elif abs(pbl) < abs(pct) / 2:
                causes.append("línia base en part (amb el valor actual: %+.2f %%)" % pbl)
        if not bp and frac in win and pbl is not None and abs(pbl) > llindar_pct:
            v = vores.get((r[1], r[2], r[3], frac))
            vm = vores.get((r[1], r[2], r[3], frac, "mis"))
            if v is not None and abs(v) <= llindar_pct:
                causes.append("vores de la fracció: amb vores interpolades i el mateix valor de "
                              "línia base, %+.2f %%" % v)
            elif vm is not None and vm[0] is not None and abs(vm[0]) <= llindar_pct:
                causes.append("desalineació residual %s min en una vora amb pendent + punts dins la "
                              "fracció: amb vores interpolades, el mateix valor de línia base i el nou "
                              "situat on el té el camí actual, %+.2f %%" % (vm[1], vm[0]))
        if r[4].startswith("àrea pic DOC"):
            vl = vores.get((r[1], r[2], r[3], "limits"))
            if vl is not None and abs(vl) <= llindar_pct:
                causes.append("límits del pic: entre els límits actuals, el mateix senyal dona %+.2f %%" % vl)
        if not bp and (frac == "total" or r[4].startswith("ppm")):
            vt = vores.get((r[1], r[2], r[3], "tram"))
            if vt is not None and vt[0] is not None and abs(vt[0]) <= llindar_pct and abs(pct) > llindar_pct:
                causes.append("tram: dins el tram actual i amb el valor de línia base actual, %+.2f %% (%s)"
                              % (vt[0], vt[1].split("; ")[-1]))
        pax = _f(r[15])
        if not bp and pax is not None and pbl is not None and abs(pbl) > llindar_pct and \
                abs(pax) <= llindar_pct and not r[4].startswith("àrea pic"):
            causes.append("remostreig del shift actual: remostrejat igual, %+.2f %%" % pax)
        if bp:
            rs = (inf.get("files 2-TOC (inici–fi)") or ("", "", ""))[2]
            if rs:
                causes.append("finestra BP: " + rs)
        r[-1] = "; ".join(causes) if causes else "per explicar"
    rows[0].append("causa (> %g %%)" % llindar_pct)


def main(argv):
    seqs = argv or SEQS + KHP_ONLY
    rows = [list(HEADER)]
    for s in seqs:
        run_seq(s, rows, khp_only=s in KHP_ONLY)
    classify(rows)
    out = OUT if not argv else OUT.replace(".csv", "_%s.csv" % "_".join(argv))
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, delimiter=";").writerows(rows)
    print("escrit", out, len(rows) - 1, "files")


if __name__ == "__main__":
    main(sys.argv[1:])
