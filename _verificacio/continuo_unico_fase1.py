# -*- coding: utf-8 -*-
"""Continu únic, fase 1: taula camí actual vs camí nou (hpsec_continuum).

Sobre còpies (_SandboxSeq): importa, calibra i analitza pel camí actual; després
talla les injeccions del continu encaixat pel KHP i analitza les mateixes dades amb
la mateixa recta (quantify_sample amb la mateixa calibració i data) i sense
desplaçaments (les senyals ja arriben alineades). Res s'escriu a Dades3.

Ús: python _verificacio/continuo_unico_fase1.py [SEQ ...]
Sortida: _verificacio/continuo_unico_fase1.csv (separador ';').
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
LOCATE_ONLY = ["306_SEQ_CAL"]           # només la taula de localització dels KHP
FRACS = ["BioP", "HS", "BB", "SB", "LMW", "total"]


def _r(x, n=4):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        return "" if np.isnan(x) else round(float(x), n)
    return x


def _pct(a, b):
    if a is None or b is None or a == 0:
        return ""
    return round(100.0 * (b - a) / abs(a), 3)


def _clock(al, t_min):
    try:
        t0 = datetime.fromisoformat(al["t0_clock"])
        return (t0 + timedelta(minutes=float(t_min))).strftime("%d/%m %H:%M")
    except (KeyError, TypeError, ValueError):
        return ""


def _peak_pos(rep, t254, offset=None):
    """Posició del màxim DOC (y_doc_direct_net, ja desplaçat si toca) menys el 254."""
    if t254 is None:
        return None
    t = rep.get("t_doc")
    y = rep.get("y_doc_direct_net")
    if y is None:
        y = rep.get("y_doc_net")
    if t is None or y is None or len(t) != len(y):
        return None
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    m = (t >= t254 - 3.0) & (t <= t254 + 3.0) if offset is None else np.ones(len(t), bool)
    if offset is not None:
        tt = t + offset
        m = (tt >= t254 - 3.0) & (tt <= t254 + 3.0)
        if not m.any():
            return None
        i = np.where(m)[0][int(np.nanargmax(y[m]))]
        return float(tt[i] - t254)
    if not m.any():
        return None
    i = np.where(m)[0][int(np.nanargmax(y[m]))]
    return float(t[i] - t254)


def _no_shift(cal):
    """Mateixa calibració (mateixa recta) sense cap desplaçament d'alineació."""
    c = copy.copy(cal)
    for k in ("shift_direct", "shift_uib", "shift_min", "shift_min_u", "shift"):
        if k in c:
            c[k] = 0.0
    return c


def _areas(rep, block):
    v = (rep.get(block) or {}).get("DOC") or {}
    return {f: v.get(f) for f in FRACS if isinstance(v.get(f), (int, float))}


def run_seq(seq_name, rows, locate_only=False):
    from test_robustesa_audit import _SandboxSeq
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_continuum as hc
    from hpsec_calibrate import calibrate_from_import, get_seq_acquisition_date
    from hpsec_delay import read_current_delay

    def add(nivell, mostra, rep, concepte, actual="", nou="", nota="", dif=None, nou_bl=""):
        a, b = _r(actual), _r(nou)
        if dif is None and isinstance(a, float) and isinstance(b, float):
            dif = round(b - a, 4)
        pct = _pct(a, b) if isinstance(a, float) and isinstance(b, float) else ""
        c = _r(nou_bl)
        pct_bl = _pct(a, c) if isinstance(a, float) and isinstance(c, float) else ""
        rows.append([nivell, seq_name, mostra, rep, concepte, a, b, "" if dif is None else dif, pct,
                     c, pct_bl, nota])

    print("==", seq_name, flush=True)
    with _SandboxSeq(seq_name) as seq:
        imp = hi.import_sequence(seq)
        al = imp["bp_alignment"]
        mode = "BP" if imp.get("method") == "BP" else "COLUMN"
        cont = hc.build_injections_from_continuum(imp)
        d = cont["delays"]
        per = {(p.get("sample"), str(p.get("replica"))): p for p in al["per_injection"]}

        # --- localització dels KHP (també la 306) ---
        for r in d["replicas"]:
            k = r.get("k254") or {}
            p = per.get((r["sample"], r["replica"])) or {}
            nota = "; ".join(r["flags"])
            add("KHP", r["sample"], r["replica"], "hora d'injecció", "", _clock(al, r["t_hplc"]) if r["t_hplc"] is not None else "")
            add("KHP", r["sample"], r["replica"], "pic 254 (min)", p.get("t_dad_peak_rel"), k.get("t_peak"),
                "actual = màxim de tota la traça" + ("" if k.get("found") else "; nou: " + k.get("reason", "")))
            if k.get("found"):
                add("KHP", r["sample"], r["replica"], "pic 254 FWHM (min)", "", k.get("fwhm"))
                add("KHP", r["sample"], r["replica"], "pic 254 àrea (·s)", "", k.get("area"))
                add("KHP", r["sample"], r["replica"], "pic 254 àrea per ppm", "", k.get("area_per_ppm"), nota)
            add("KHP", r["sample"], r["replica"], "retard DOC de la rèplica (min)",
                p.get("delay_clock") if p.get("delay_clock") is not None else p.get("delay_real"),
                r.get("delay_doc"), "nou: " + ("compta" if r["valid_doc"] else "no compta — " + r["reason_doc"]))
            add("KHP", r["sample"], r["replica"], "retard UIB de la rèplica (min)",
                (p["uib_peak_rel"] - p["t_dad_peak_rel"]) if p.get("uib_peak_rel") is not None and p.get("t_dad_peak_rel") is not None else None,
                r.get("delay_uib"), "nou: " + ("compta" if r["valid_uib"] else "no compta — " + r["reason_uib"]))
        if locate_only:
            md = hi.measure_doc_delay(al)
            add("SEQ", "", "", "retard DOC (min)", md["delay_min"], d["doc"]["delay_min"],
                "actual: %s | nou: %s" % (md["source"], d["doc"]["source"]))
            return

        # --- camí actual ---
        cal = calibrate_from_import(imp)
        res_a = ha.analyze_sequence(imp, cal, do_quantify=False)
        # --- camí nou: mateixes dades, traces del continu, sense desplaçaments ---
        imp_n = hc.imported_with_continuum(imp, cont)
        cal_n = _no_shift(cal)
        # analyze_sequence carrega del disc les calibracions actives de la SEQ (per
        # volum) i en fa servir el shift: per al camí nou, les mateixes amb shift 0.
        _orig = ha.get_all_active_calibrations
        ha.get_all_active_calibrations = lambda *a, **k: [_no_shift(c) for c in _orig(*a, **k)]
        # Descomposició: el mateix tall nou amb la baseline del camí actual (separa
        # l'efecte de la baseline del de l'alineació i el tram).
        imp_nb = hc.imported_with_continuum(imp, cont)
        for sname_, sd_ in imp_nb["samples"].items():
            for rk_, rd_ in sd_["replicas"].items():
                dn_, do_ = rd_.get("direct") or {}, ((imp["samples"][sname_]["replicas"].get(rk_) or {}).get("direct") or {})
                if dn_.get("path") == "continu:2-TOC" and do_.get("baseline") is not None:
                    rd_["direct"] = dict(dn_, y_net=np.asarray(dn_["y"], float) - do_["baseline"],
                                         baseline=do_["baseline"])
        try:
            res_n = ha.analyze_sequence(imp_n, cal_n, do_quantify=False)
            res_nb = ha.analyze_sequence(imp_nb, cal_n, do_quantify=False)
        finally:
            ha.get_all_active_calibrations = _orig
        seq_date = get_seq_acquisition_date(seq)

        # --- nivell seqüència ---
        md = hi.measure_doc_delay(al)
        refs = d["refs"]
        mf = hi.resolve_master_path(seq, imp.get("master_file"))
        vig = read_current_delay(mf) if mf else None
        dn = d["doc"]["delay_min"]
        add("SEQ", "", "", "retard DOC (min)", md["delay_min"], dn,
            "actual: %s | nou: %s" % (md["source"], d["doc"]["source"]))
        add("SEQ", "", "", "retard UIB (min)", (al.get("uib_alignment") or {}).get("offset_min"),
            d["uib"]["delay_min"], "nou: %s" % d["uib"]["source"])
        add("SEQ", "", "", "retard per hores (min)", "", refs["hours"], "", dif="" if refs["hours"] is None else round(dn - refs["hours"], 4))
        add("SEQ", "", "", "0-INFO Net delay (min)", "", refs["info_net"], "dif = nou − 0-INFO",
            dif="" if refs["info_net"] is None else round(dn - refs["info_net"], 4))
        add("SEQ", "", "", "0-INFO Net delay (Suite) (min)", "", refs["info_suite"],
            "fila escrita per la Suite" if refs["info_suite"] is not None else "no hi és",
            dif="" if refs["info_suite"] is None else round(dn - refs["info_suite"], 4))
        add("SEQ", "", "", "retard vigent MasterFile (read_current_delay)", "", vig, "dif = nou − vigent",
            dif="" if vig is None else round(dn - vig, 4))
        add("SEQ", "", "", "shift DOC aplicat a l'anàlisi (min)", cal.get("shift_direct"), 0.0,
            "BP: no s'aplica (finestres reassignades)" if mode == "BP" else "")
        add("SEQ", "", "", "shift UIB aplicat a l'anàlisi (min)", cal.get("shift_uib"), 0.0)
        used = ["%s R%s" % (r["sample"], r["replica"]) for r in d["replicas"] if r["valid_doc"]]
        unused = ["%s R%s (%s)" % (r["sample"], r["replica"], r["reason_doc"]) for r in d["replicas"] if not r["valid_doc"]]
        add("SEQ", "", "", "KHP usats (DOC)", "", len(used), ", ".join(used))
        add("SEQ", "", "", "KHP no usats (DOC)", "", len(unused), "; ".join(unused))
        add("SEQ", "", "", "rang dels retards KHP (max−min, min)", "", d["doc"].get("spread_min"),
            ("en desacord > %.1f: %s" % (hc._cfg()["replica_agreement_min"], d["doc"]["disagree"])) if d["doc"]["disagree"] else "")
        add("SEQ", "", "", "deriva del continu (delay_drift, min)", "", al.get("delay_drift"),
            "build_bp_continuous_dad254: últim − primer retard mesurat (KHP i mostres)")
        add("SEQ", "", "", "dispersió del continu (delay_std, min)", "", al.get("delay_std"))
        if d["doc"].get("warning"):
            add("SEQ", "", "", "avís retard", "", "", d["doc"]["warning"])

        # --- per rèplica: KHP (posició, àrea) i totes les mostres (fraccions, ppm) ---
        k254 = {(r["sample"], r["replica"]): (r.get("k254") or {}) for r in d["replicas"]}
        offs = hi.bp_time_offsets(imp) if mode == "BP" else {}
        sa, sn_ = res_a.get("samples_grouped") or {}, res_n.get("samples_grouped") or {}
        snb = res_nb.get("samples_grouped") or {}
        for sname in sorted(set(sa) | set(sn_)):
            ra = (sa.get(sname) or {}).get("replicas") or {}
            rn = (sn_.get(sname) or {}).get("replicas") or {}
            for rk in sorted(set(ra) | set(rn), key=str):
                a, b = ra.get(rk) or {}, rn.get(rk) or {}
                is_khp = hi._is_khp_name(sname)
                if is_khp:
                    k = k254.get((sname, str(rk))) or {}
                    t254 = k.get("t_peak")
                    off = ((offs.get("per_replica") or {}).get((sname, str(rk))) or {}).get("t_offset_direct_min") if mode == "BP" else None
                    pa = _peak_pos(a, t254, offset=off) if (mode != "BP" or off is not None) else None
                    add("KHP", sname, rk, "pic DOC − pic 254 (min)", pa, _peak_pos(b, t254),
                        ("actual BP amb etiqueta t_offset_direct" if off is not None else
                         "actual BP sense etiqueta (delay no mesurat o finestra sense el pic)") if mode == "BP" else "")
                    c_ = ((snb.get(sname) or {}).get("replicas") or {}).get(rk) or {}
                    add("KHP", sname, rk, "àrea pic DOC (peak_info)", (a.get("peak_info") or {}).get("area"),
                        (b.get("peak_info") or {}).get("area"), nou_bl=(c_.get("peak_info") or {}).get("area"))
                    add("KHP", sname, rk, "DOC/254 total (anàlisi)", (a.get("doc_254_ratio") or {}).get("total"),
                        (b.get("doc_254_ratio") or {}).get("total"))
                    rr = next((x for x in d["replicas"] if x["sample"] == sname and x["replica"] == str(rk)), {})
                    add("KHP", sname, rk, "DOC/254 pic a pic (àrea cru, mesura del retard)", "", rr.get("doc_254_ratio"),
                        "; ".join(f for f in rr.get("flags", []) if "DOC/254" in f))
                    pia, pib = a.get("peak_info") or {}, b.get("peak_info") or {}
                    add("KHP", sname, rk, "límits integració (min)",
                        "%s–%s" % (_r(pia.get("t_start"), 2), _r(pia.get("t_end"), 2)),
                        "%s–%s" % (_r(pib.get("t_start"), 2), _r(pib.get("t_end"), 2)))
                c_ = ((snb.get(sname) or {}).get("replicas") or {}).get(rk) or {}
                fa, fb, fc = _areas(a, "areas"), _areas(b, "areas"), _areas(c_, "areas")
                for f in FRACS:
                    if f in fa or f in fb:
                        add("MOSTRA", sname, rk, "àrea DOC %s" % f, fa.get(f), fb.get(f), nou_bl=fc.get(f))
                qa = ha.quantify_sample(a, cal, mode=mode, seq_date=seq_date) if a.get("processed") else {}
                qb = ha.quantify_sample(b, cal, mode=mode, seq_date=seq_date) if b.get("processed") else {}
                qc = ha.quantify_sample(c_, cal, mode=mode, seq_date=seq_date) if c_.get("processed") else {}
                add("MOSTRA", sname, rk, "ppm DOC (mateixa recta)",
                    (qa or {}).get("concentration_ppm_direct"), (qb or {}).get("concentration_ppm_direct"),
                    nou_bl=(qc or {}).get("concentration_ppm_direct"), nota=
                    "recta: %s (rf %s, intercept %s)" % ((qb or {}).get("calibration_source"),
                                                         _r((qb or {}).get("rf_mass_cal_used"), 3),
                                                         _r((qb or {}).get("intercept"), 3)))
                bla = ((imp["samples"].get(sname) or {}).get("replicas") or {}).get(rk, {}).get("direct") or {}
                bln = ((cont["replicas"].get((sname, str(rk))) or {}).get("direct") or {})
                add("MOSTRA", sname, rk, "baseline DOC", bla.get("baseline"), bln.get("baseline"),
                    "actual: get_baseline_value (%s) | nou: %s" % ("BP: inici/final 15 %" if mode == "BP" else "COLUMN: inici",
                                                                  bln.get("baseline_source", "")))
                sh = 0.0 if mode == "BP" else float(cal.get("shift_direct") or 0.0)
                to_a = [round(x + sh, 2) for x in ((bla.get("timeout_info") or {}).get("t_positions") or [])]
                to_n = [round(x, 2) for x in ((bln.get("timeout_info") or {}).get("t_positions") or [])]
                add("MOSTRA", sname, rk, "timeouts Sievers (min, on els situa l'anàlisi)",
                    " ".join(str(round(x, 2)) for x in ((bla.get("timeout_info") or {}).get("t_positions") or [])),
                    " ".join(map(str, to_n)),
                    ("al senyal desplaçat el timeout és a %s" % " ".join(map(str, to_a))) if sh and to_a else "")
                # Desalineació del camí actual respecte al nou, en el mateix eix: una mateixa
                # fila del Sievers cau a t_actual = rellotge − rellotge(inici actual) + s, i al
                # nou a rellotge − rellotge(inici nou) + t_nou[0].
                tcl = np.asarray(al["toc_continuous"]["t"], float)
                mis = None
                if bla.get("row_start") and bln.get("row_start") and bln.get("t") is not None:
                    i_a, i_n = int(bla["row_start"]) - 8, int(bln["row_start"]) - 8
                    if 0 <= i_a < len(tcl) and 0 <= i_n < len(tcl):
                        mis = float(tcl[i_n] - tcl[i_a] + sh - np.asarray(bln["t"], float)[0])
                add("MOSTRA", sname, rk, "DOC directe del Sievers", "sí" if bla.get("t") is not None else "no",
                    "sí" if bln.get("t") is not None else "no",
                    "" if bln.get("t") is not None else
                    "el tall nou no té lectures del Sievers per a aquesta injecció: l'anàlisi estima el DOC des de la UIB")
                add("MOSTRA", sname, rk, "desalineació del camí actual (min)", "", mis,
                    "posició al camí actual − posició al nou d'una mateixa lectura del Sievers")
                add("MOSTRA", sname, rk, "files 2-TOC (inici–fi)",
                    "%s–%s" % (bla.get("row_start"), bla.get("row_end")) if bla.get("row_start") else "",
                    "%s–%s" % (bln.get("row_start"), bln.get("row_end")) if bln.get("row_start") else "",
                    ("inici desplaçat %+d files" % (bln["row_start"] - bla["row_start"]))
                    if bla.get("row_start") and bln.get("row_start") else "")
                add("MOSTRA", sname, rk, "tram DOC (min rel.)",
                    "%s–%s" % (_r(np.asarray(bla["t"])[0], 2), _r(np.asarray(bla["t"])[-1], 2)) if bla.get("t") is not None and len(bla.get("t")) else "",
                    "%s–%s" % (_r(np.asarray(bln["t"])[0], 2), _r(np.asarray(bln["t"])[-1], 2)) if bln.get("t") is not None and len(bln.get("t")) else "")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _span(txt):
    try:
        a, b = str(txt).replace("–", " ").split()
        return float(a), float(b)
    except ValueError:
        return None


def classify(rows, llindar_pct=1.0):
    """Columna 'causa' per a cada àrea o ppm que canvia > llindar_pct %. Criteris
    mesurables, en ordre; se n'apunten tots els que es compleixen:
      zeros    COLUMN: apply_shift desplaça el senyal |s| min i omple de zeros el tram
               [inici, inici+s) (s > 0) o (final−|s|, final] (s < 0); la fracció el toca.
      timeout  COLUMN amb shift: hi ha un timeout del Sievers dins la fracció i l'anàlisi
               actual el situa |s| min lluny d'on és al senyal desplaçat.
      baseline amb la baseline del camí actual sobre el tall nou, el canvi baixa a ≤ 1 %
               (o a menys de la meitat: «en part»).
      finestra el tram del camí actual i el del nou difereixen > 0,5 min en llargada, o
               (BP) l'inici es desplaça.
    Sense cap criteri: 'per explicar'."""
    from hpsec_config import get_config
    tf = get_config().get("time_fractions")
    win = {k: (v["start"], v["end"]) for k, v in tf.items()}
    seq_shift, mode_bp, info = {}, {}, {}
    for r in rows[1:]:
        if r[0] == "SEQ" and r[4] == "shift DOC aplicat a l'anàlisi (min)":
            seq_shift[r[1]] = _f(r[5]) or 0.0
            mode_bp[r[1]] = "BP:" in r[-1]
        if r[0] == "MOSTRA" and r[4] in ("tram DOC (min rel.)", "files 2-TOC (inici–fi)",
                                         "timeouts Sievers (min, on els situa l'anàlisi)",
                                         "desalineació del camí actual (min)", "DOC directe del Sievers"):
            info.setdefault((r[1], r[2], r[3]), {})[r[4]] = (r[5], r[6], r[-1])
    for r in rows[1:]:
        r.append("")
        if r[0] not in ("MOSTRA", "KHP") or not (r[4].startswith("àrea") or r[4].startswith("ppm")):
            continue
        pct = _f(r[8])
        if pct is None or abs(pct) <= llindar_pct:
            continue
        key = (r[1], r[2], r[3])
        inf = info.get(key, {})
        bp = mode_bp.get(r[1], False)
        sh = 0.0 if bp else seq_shift.get(r[1], 0.0)
        frac = r[4].replace("àrea DOC ", "")
        tr_a = _span((inf.get("tram DOC (min rel.)") or ("", "", ""))[0])
        tr_n = _span((inf.get("tram DOC (min rel.)") or ("", "", ""))[1])
        if frac in win:
            w = win[frac]
        else:   # total, pic, ppm: tota la traça
            w = (-1e9, 1e9)
        causes = []
        sv = inf.get("DOC directe del Sievers")
        if sv and sv[1] == "no":
            causes.append("sense Sievers (%s): DOC estimat des de la UIB; canvia l'alineació UIB "
                          "(retard mesurat en lloc del shift) i la seva baseline" %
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
        pbl = _f(r[10])
        if pbl is not None:
            if abs(pbl) <= llindar_pct:
                causes.append("baseline (amb la baseline actual: %+.2f %%)" % pbl)
            elif abs(pbl) < abs(pct) / 2:
                causes.append("baseline en part (amb la baseline actual: %+.2f %%)" % pbl)
        if tr_a and tr_n and abs((tr_a[1] - tr_a[0]) - (tr_n[1] - tr_n[0])) > 2.5:
            causes.append("tram: actual %.2f–%.2f, nou %.2f–%.2f min" % (tr_a + tr_n))
        rs = (inf.get("files 2-TOC (inici–fi)") or ("", "", ""))[2]
        if bp and rs:
            causes.append("finestra BP: " + rs)
        if not causes and abs(sh) > 0.05:
            causes.append("cap dels criteris; candidat: remostreig d'apply_shift (shift %+.2f min, "
                          "no múltiple de la cadència del Sievers)" % sh)
        r[-1] = "; ".join(causes) if causes else "per explicar"
    rows[0].append("causa (> %g %%)" % llindar_pct)


def main(argv):
    seqs = argv or SEQS + LOCATE_ONLY
    rows = [["nivell", "seq", "mostra", "replica", "concepte", "actual", "nou", "dif", "dif_pct",
             "nou_amb_baseline_actual", "dif_pct_baseline_actual", "nota"]]
    for s in seqs:
        run_seq(s, rows, locate_only=s in LOCATE_ONLY)
    classify(rows)
    out = os.path.join(HERE, "continuo_unico_fase1.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, delimiter=";").writerows(rows)
    print("escrit", out, len(rows) - 1, "files")


if __name__ == "__main__":
    main(sys.argv[1:])
