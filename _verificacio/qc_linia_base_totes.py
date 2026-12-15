# -*- coding: utf-8 -*-
"""QC de línia base: dades de TOTES les seqüències de Dades3 (encàrrec 15/12/2026, 14:00).

Només dades: cap càlcul de la Suite canvia. Sobre còpies (_SandboxSeq); guarda de mtimes
de Dades3 al final.

Per seqüència: import, calibració (còpia), anàlisi pel camí actual (per als avisos de
línia base d'avui) i pel camí nou (hpsec_continuum) amb les dues regles de línia base:
  regla d'avui  = get_baseline_value sobre el tall nou ('regla_actual');
  alternativa   = mediana del tram previ [−2, 0) ('mediana_tram_previ').
Mateixa recta (calibració activa per data) per a les dues ppm.

Per injecció (una fila; PARADA i injeccions sense dades també, amb el motiu):
  - columnes de hpsec_baseline_checks (base, soroll, arrissat, pendent, cua, final−base,
    posterior−base, avisos d'avui);
  - règim, mode, mètode HPLC; primera/última; canvi de base respecte a l'anterior;
  - línia base amb les dues regles; en BP, medianes de la zona d'inici i de final del tall
    que compara la regla (15 % dels punts a cada extrem);
  - ppm amb cada regla (recta) i diferència; diferència d'àrea total ÷ àrea del KHP per ppm;
  - incertesa de línia base (ppm eq.) = |b_regla − b_mediana| × D ÷ k
  - deriva (ppm eq., definició de la revisora) = |final − base| × D ÷ 2 ÷ k
  - deriva del tall (ppm eq., proposta) = |mediana zona final − mediana zona inici del tall| × D ÷ 2 ÷ k
  D = durada del tall integrat (t_fi − t_ini del tall nou); k = àrea del KHP per ppm de la
  SEQ (pendent dels KHP vàlids del camí nou; sense KHP: calibració rf·vol/1000, i es diu).

Ús: python _verificacio/qc_linia_base_totes.py [SEQ ...]   (sense arguments: totes)
    python _verificacio/qc_linia_base_totes.py --nomes-taules (refà els CSV de la memòria cau)
Sortida: _verificacio/qc_linia_base_totes.csv (per injecció), qc_linia_base_resum.csv (per SEQ),
         qc_linia_base_no_importades.csv; memòria cau per SEQ a _verificacio/_cache_qc_lb/.
"""
import copy
import csv
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import logging  # noqa: E402
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402

CACHE = os.path.join(HERE, "_cache_qc_lb")
OUT_INJ = os.path.join(HERE, "qc_linia_base_totes.csv")
OUT_SEQ = os.path.join(HERE, "qc_linia_base_resum.csv")
OUT_FAIL = os.path.join(HERE, "qc_linia_base_no_importades.csv")
# Salt de nivell del Sievers entre injeccions consecutives (dada, no un llindar de la Suite):
# base_i / base_{i−1} fora de [1/SALT_RATIO, SALT_RATIO]
SALT_RATIO = 1.5


def _f(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _rd(x, n=4):
    v = _f(x)
    return None if v is None else round(v, n)


def _no_shift(cal):
    c = copy.copy(cal)
    for k in ("shift_direct", "shift_uib", "shift_min", "shift_min_u", "shift"):
        if k in c:
            c[k] = 0.0
    return c


def _zones(t, y):
    """Medianes de la zona d'inici i de final que compara get_baseline_value en BP."""
    from hpsec_config import get_config
    pct = get_config().get("baseline", default={}).get("bp_start_pct", 15)
    n = len(y)
    k = max(10, int(n * pct / 100))
    return (float(np.median(y[:k])), float(np.median(y[-k:])),
            (float(t[0]), float(t[k - 1])), (float(t[-k]), float(t[-1])))


def seq_names():
    from test_robustesa_audit import DADES3
    out = []
    for n in sorted(os.listdir(DADES3)):
        p = os.path.join(DADES3, n)
        if os.path.isdir(p) and "SEQ" in n.upper() and n not in ("REGISTRY", "CHECK"):
            out.append(n)
    return out


def run_seq(seq_name):
    """Retorna {'seq': {...}, 'rows': [...]} o llança excepció (es llista com a no importada)."""
    from test_robustesa_audit import _SandboxSeq
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_continuum as hc
    from hpsec_calibrate import (calibrate_from_import, get_seq_acquisition_date,
                                 get_regime_for_date, get_rf_mass_cal)
    from hpsec_baseline_checks import khp_area_per_ppm, get_params

    with _SandboxSeq(seq_name) as seq:
        imp = hi.import_sequence(seq)
        if not imp.get("success", True) or not imp.get("samples"):
            raise RuntimeError("import sense èxit: %s" % "; ".join(map(str, (imp.get("errors") or [])[:3])))
        al = imp.get("bp_alignment") or {}
        mode = "BP" if imp.get("method") == "BP" else "COLUMN"
        info = (imp.get("master_data") or {}).get("info") or {}
        seq_date = get_seq_acquisition_date(seq)
        reg = get_regime_for_date(seq_date) or {}
        meta = {"seq": seq_name, "mode": mode, "data": str(seq_date)[:10] if seq_date else None,
                "regim": reg.get("regime_id") or "abans del primer règim",
                "metode_hplc": info.get("Method"), "data_mode": imp.get("data_mode"),
                "inj_volume_uL": _f(info.get("Inj_Volume (uL)"))}

        cal = calibrate_from_import(imp)
        res_a = ha.analyze_sequence(imp, cal, do_quantify=False)
        bc_rows = (res_a.get("baseline_checks") or {}).get("rows") or []
        step = res_a.get("baseline_step") or {}

        # Camí nou, dues regles
        raw = hc._toc_raw(imp)
        cont = cont_alt = None
        res_n = res_alt = {}
        new_err = None
        if raw is None or raw[0] is None or not len(raw[0]):
            new_err = "sense Sievers (2-TOC) al continu"
        else:
            try:
                d = hc.measure_sequence_delays(imp, toc_raw=raw)
                cont = hc.build_injections_from_continuum(imp, delays=d, baseline_rule="regla_actual")
                cont_alt = hc.build_injections_from_continuum(imp, delays=d, baseline_rule="mediana_tram_previ")
                if cont.get("error"):
                    new_err = cont["error"]
                cal_n = _no_shift(cal)
                _orig = ha.get_all_active_calibrations
                ha.get_all_active_calibrations = lambda *a, **k: [_no_shift(c) for c in _orig(*a, **k)]
                try:
                    res_n = ha.analyze_sequence(hc.imported_with_continuum(imp, cont), cal_n, do_quantify=False)
                    res_alt = ha.analyze_sequence(hc.imported_with_continuum(imp, cont_alt), cal_n,
                                                  do_quantify=False)
                finally:
                    ha.get_all_active_calibrations = _orig
            except Exception as e:  # el camí nou no ha de tapar les dades d'avui
                new_err = "camí nou: %s" % e

        g = lambda res: res.get("samples_grouped") or {}  # noqa: E731

        def rep(res, s, r):
            return (((g(res).get(s) or {}).get("replicas") or {}).get(r)
                    or ((g(res).get(s) or {}).get("replicas") or {}).get(str(r)) or {})

        # Àrea del KHP per ppm de la SEQ: KHP amb pic vàlid del camí nou (regla d'avui)
        pts = []
        for s in g(res_n):
            c = hi.extract_khp_conc(s) if hi._is_khp_name(s) else 0.0
            if not c or c <= 0:
                continue
            for rk, rr in ((g(res_n)[s].get("replicas") or {}).items()):
                pi = (rr.get("peak_info") or {}) if isinstance(rr, dict) else {}
                at = _f((((rr.get("areas") or {}).get("DOC") or {}).get("total"))) if isinstance(rr, dict) else None
                if pi.get("valid") and (pi.get("area") or 0) > 0 and at:
                    pts.append({"conc": c, "area": at, "area_pic": float(pi["area"])})
        vols = [_f(rr.get("inj_volume")) for sg in g(res_a).values()
                for rr in (sg.get("replicas") or {}).values() if isinstance(rr, dict)]
        vols = [v for v in vols if v]
        vol = float(np.median(vols)) if vols else meta["inj_volume_uL"]
        try:
            rf = get_rf_mass_cal(signal="direct", mode=mode.lower(), seq_date=seq_date)
        except Exception:
            rf = None
        k_cal = float(rf) * vol / 1000.0 if (rf and vol) else None
        rf_src = "rf %s" % rf
        # k = àrea TOTAL del KHP per ppm (la mateixa àrea que passa a ppm); la del pic, a part
        k_val, k_src = khp_area_per_ppm(pts, None)
        k_pic, _ = khp_area_per_ppm([{"conc": x["conc"], "area": x["area_pic"]} for x in pts], None)
        if k_val:
            k_src = "àrea total, " + k_src
        if not k_val:
            k_val, k_src = (k_cal, "calibració (rf %.1f × %g µL / 1000): sense KHP vàlid a la SEQ"
                            % (float(rf), vol)) if k_cal else (None, "sense referència (sense KHP ni calibració)")
        meta.update({"k_area_per_ppm": _rd(k_val, 2), "k_font": k_src,
                     "k_calibracio": _rd(k_cal, 2), "k_area_pic_per_ppm": _rd(k_pic, 2),
                     "n_khp_punts": len(pts),
                     "cami_nou_error": new_err,
                     "delay_min": None, "delay_mesurat": None,
                     "salt_columna_flag": step.get("flag"), "salt_columna_ppm_eq": step.get("salt_ppm_eq")})

        per = sorted([x for x in (al.get("per_injection") or []) if x.get("t_hplc") is not None],
                     key=lambda x: x["t_hplc"])
        bcx = {}
        for r in bc_rows:
            bcx[(str(r.get("name")), str(r.get("replica")), _rd(r.get("t_inj_min"), 3))] = r
        if bc_rows:
            meta["delay_min"] = bc_rows[0].get("delay_min")
            meta["delay_mesurat"] = bc_rows[0].get("delay_measured")
        dl = hi.measure_doc_delay(al) if al else {}
        if meta["delay_min"] is None:
            meta["delay_min"] = _rd(dl.get("delay_min"), 3)
            meta["delay_mesurat"] = dl.get("measured")
        has_toc = bool(len(((al.get("toc_continuous") or {}).get("t") or [])))
        p_bl = get_params()

        rows, prev_base = [], None
        nper = len(per)
        for i, x in enumerate(per):
            name, rk = x.get("sample") or x.get("name"), x.get("replica", x.get("rep"))
            r = bcx.get((str(x.get("name")), str(rk), round(float(x["t_hplc"]), 3))) or {}
            parada = x.get("is_sample_line") is False or rk is None
            row = dict(meta)
            for k in ("k_font", "cami_nou_error", "salt_columna_flag", "salt_columna_ppm_eq"):
                row.pop(k, None)
            nm_up = str(name or "").upper()
            tipus = ("PARADA" if parada else "KHP" if hi._is_khp_name(str(name or "")) else
                     "blanc" if r.get("is_blank") or hi.is_blank_injection(str(name or "")) else "mostra")
            row.update({"ordre": i + 1, "n_injeccions": nper, "linia": x.get("line"), "mostra": name,
                        "replica": rk, "tipus": tipus, "primera": i == 0, "ultima": i == nper - 1,
                        "t_inj_min": _rd(x["t_hplc"], 3)})
            motiu = None
            if not has_toc:
                motiu = "sense Sievers al continu"
            elif meta["delay_min"] is None:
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
            # Llindar d'avui de l'avís final−base (per veure'l al costat)
            row["llindar_avui_final"] = (None if base is None else
                                         round(max(p_bl["end_abs"], p_bl["end_rel"] * abs(base)), 2))

            # Camí nou
            dn = (((cont or {}).get("replicas") or {}).get((name, str(rk))) or {}).get("direct") or {}
            dalt = (((cont_alt or {}).get("replicas") or {}).get((name, str(rk))) or {}).get("direct") or {}
            if dn.get("t") is not None and len(dn["t"]) >= 10:
                t = np.asarray(dn["t"], float)
                y = np.asarray(dn["y"], float)
                D = float(t[-1] - t[0])
                b1, b2 = _f(dn.get("baseline")), _f(dn.get("baseline_alt"))
                zi, zf, ti_, tf_ = _zones(t, y)
                row.update({"tall_ini_min": _rd(t[0], 3), "tall_fi_min": _rd(t[-1], 3), "D_min": _rd(D, 3),
                            "base_regla_avui": _rd(b1, 3), "base_mediana_previ": _rd(b2, 3),
                            "dif_bases": None if (b1 is None or b2 is None) else round(b1 - b2, 3),
                            "zona_inici_mediana": _rd(zi, 3), "zona_final_mediana": _rd(zf, 3),
                            "zona_inici_min": "%.2f–%.2f" % ti_, "zona_final_min": "%.2f–%.2f" % tf_,
                            "regla_tria": ("inici" if zi <= zf else "final") if mode == "BP" else "inici",
                            "timeouts_al_tall": int((dn.get("timeout_info") or {}).get("n_timeouts") or 0)})
                k = k_val
                if k:
                    if b1 is not None and b2 is not None:
                        row["incertesa_ppm_eq"] = round(abs(b1 - b2) * D / k, 4)
                    e = _f(r.get("end_minus_base"))
                    row["deriva_ppm_eq"] = None if e is None else round(abs(e) * D / 2.0 / k, 4)
                    row["deriva_tall_ppm_eq"] = round(abs(zf - zi) * D / 2.0 / k, 4)
                    row["ppm_eq_per_ppb"] = round(D / k, 4)
            elif not motiu:
                motiu = "sense tall al camí nou" + (" (%s)" % new_err if new_err else "")

            # ppm amb les dues regles (mateixa recta) i àrea total
            if not parada:
                a1, a2 = rep(res_n, name, rk), rep(res_alt, name, rk)
                q1 = (ha.quantify_sample(a1, cal, mode=mode, seq_date=seq_date) if a1.get("processed") else {}) or {}
                q2 = (ha.quantify_sample(a2, cal, mode=mode, seq_date=seq_date) if a2.get("processed") else {}) or {}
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
                if tipus == "KHP":
                    pi = (a1.get("peak_info") or {})
                    pi2 = (a2.get("peak_info") or {})
                    row["khp_area_pic_regla_avui"] = _rd(pi.get("area"), 2) if pi.get("valid") else None
                    row["khp_area_pic_mediana_previ"] = _rd(pi2.get("area"), 2) if pi2.get("valid") else None
            row["motiu_sense_indicador"] = motiu
            rows.append(row)
        return {"seq": meta, "rows": rows,
                "warnings_avui": [w for w in res_a.get("warnings", []) if str(w).startswith("Línia base")]}


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def collect(names):
    import test_robustesa_audit as T
    os.makedirs(CACHE, exist_ok=True)
    m0 = T._mtimes_dades3()
    for s in names:
        t0 = time.time()
        try:
            out = run_seq(s)
            out["temps_s"] = round(time.time() - t0, 1)
            print("%-18s OK  %3d injeccions  %.0f s" % (s, len(out["rows"]), out["temps_s"]), flush=True)
        except Exception as e:
            out = {"error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-1500:]}
            print("%-18s NO IMPORTADA: %s" % (s, out["error"]), flush=True)
        with open(os.path.join(CACHE, s + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, default=_json_default, ensure_ascii=False)
    m1 = T._mtimes_dades3()
    canv = [p for p in set(m0) | set(m1) if m0.get(p) != m1.get(p)]
    print("Dades3: %d fitxers canviats" % len(canv))
    return canv


def _stats(v):
    v = [x for x in v if x is not None]
    return (None, None) if not v else (round(float(np.median(v)), 4), round(float(np.max(v)), 4))


def _fill_k(m, rows):
    """k (àrea per ppm) de la SEQ i indicadors de cada fila, a partir de la memòria cau.
    k = ÀREA DEL PIC dels KHP vàlids (pendent si hi ha ≥ 2 concentracions; si no, mediana ÷
    conc.). L'àrea total del KHP no: amb una sola concentració porta el fons de la seqüència
    (COLUMN: total/pic = 1,4–2,4; 303: 5,4). Sense KHP: la recta que ha fet servir la
    quantificació (rf × volum / 1000), i es diu. També k_recta (la recta, per comparar)."""
    rfs = [r.get("recta_rf") for r in rows if r.get("recta_rf")]
    vol = m.get("inj_volume_uL")
    k_recta = float(np.median(rfs)) * vol / 1000.0 if (rfs and vol) else None
    if k_recta is None:
        # La quantificació no exposa rf (recta de la SEQ): àrea per ppm = Δàrea ÷ Δppm entre
        # les dues regles (la mateixa recta: l'intercept s'anul·la)
        q = [(r["area_total_mediana_previ"] - r["area_total_regla_avui"]) / r["dif_ppm"] for r in rows
             if r.get("dif_ppm") and abs(r["dif_ppm"]) > 1e-3 and r.get("area_total_regla_avui") is not None
             and r.get("area_total_mediana_previ") is not None]
        q = [x for x in q if x > 0]
        k_recta = float(np.median(q)) if q else None
        rfs = [k_recta * 1000.0 / vol] if (k_recta and vol) else []
    m["k_area_total_per_ppm"] = m.get("k_area_per_ppm") if "k_area_total_per_ppm" not in m else m["k_area_total_per_ppm"]
    m["k_recta"] = None if k_recta is None else round(k_recta, 2)
    k = m.get("k_area_pic_per_ppm")
    if k:
        n = m.get("n_khp_punts")
        m["k_font"] = "àrea del pic de %s KHP vàlids (camí nou, regla d'avui)" % n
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
        # Deriva proposada per al QC: BP = dins la finestra integrada (zona final − zona
        # inici del tall, les que compara la regla); COLUMN = la de la revisora (el tall
        # acaba a la injecció següent, on es mesura el final)
        r["deriva_qc_ppm_eq"] = r["deriva_tall_ppm_eq"] if r.get("mode") == "BP" else r["deriva_ppm_eq"]
        if r.get("area_total_regla_avui") is not None and r.get("area_total_mediana_previ") is not None:
            r["dif_area_ppm_eq"] = round((r["area_total_mediana_previ"] - r["area_total_regla_avui"]) / k, 4)


def tables():
    files = sorted(f for f in os.listdir(CACHE) if f.endswith(".json"))
    inj, seqs, fails = [], [], []
    for fn in files:
        with open(os.path.join(CACHE, fn), encoding="utf-8") as f:
            d = json.load(f)
        s = fn[:-5]
        if d.get("error"):
            fails.append({"seq": s, "motiu": d["error"].split("; Traceback")[0]})
            continue
        rows = d["rows"]
        m = dict(d["seq"])
        _fill_k(m, rows)
        inj += rows
        valid = [r for r in rows if r["tipus"] != "PARADA"]
        m["n_injeccions"] = len(rows)
        m["n_sense_indicador"] = sum(1 for r in valid if r.get("motiu_sense_indicador"))
        for k in ("incertesa_ppm_eq", "deriva_ppm_eq", "deriva_tall_ppm_eq", "bc_noise", "bc_ripple_p95_p5",
                  "bc_end_minus_base"):
            vals = [abs(r[k]) if r.get(k) is not None else None for r in valid]
            m[k + "_mediana"], m[k + "_max"] = _stats(vals)
        dp = [abs(r["dif_ppm_pct"]) if r.get("dif_ppm_pct") is not None else None for r in valid]
        m["dif_ppm_pct_abs_mediana"], m["dif_ppm_pct_abs_max"] = _stats(dp)
        m["n_avis_final_avui"] = sum(1 for r in valid if r.get("bc_warn_end"))
        m["n_avis_blanc_avui"] = sum(1 for r in valid if r.get("bc_warn_blank_area"))
        m["n_avis_prepost_avui"] = sum(1 for r in valid if r.get("bc_warn_prepost"))
        salts = [r for r in rows if r.get("ratio_base_vs_anterior") is not None
                 and (r["ratio_base_vs_anterior"] > SALT_RATIO or r["ratio_base_vs_anterior"] < 1.0 / SALT_RATIO)]
        m["n_salts_nivell"] = len(salts)
        m["salts_nivell"] = " | ".join("%s R%s (inj. %d): %+.1f (×%.2f)" % (r["mostra"], r["replica"], r["ordre"],
                                                                         r["canvi_base_vs_anterior"],
                                                                         r["ratio_base_vs_anterior"]) for r in salts)
        cb = [abs(r["canvi_base_vs_anterior"]) for r in rows if r.get("canvi_base_vs_anterior") is not None]
        m["max_canvi_base"] = round(max(cb), 2) if cb else None
        m["temps_s"] = d.get("temps_s")
        seqs.append(m)
    keys_i = []
    for r in inj:
        for k in r:
            if k not in keys_i:
                keys_i.append(k)
    keys_s = []
    for r in seqs:
        for k in r:
            if k not in keys_s:
                keys_s.append(k)
    for path, keys, data in ((OUT_INJ, keys_i, inj), (OUT_SEQ, keys_s, seqs), (OUT_FAIL, ["seq", "motiu"], fails)):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys, delimiter=";", extrasaction="ignore")
            w.writeheader()
            for r in data:
                w.writerow({k: r.get(k) for k in keys})
    print("%d injeccions, %d SEQ, %d no importades" % (len(inj), len(seqs), len(fails)))
    return inj, seqs, fails


BINS = [0.0, 0.01, 0.03, 0.1, 0.3, float("inf")]   # trams de l'indicador de deriva (ppm eq.)
LLINDARS = [0.02, 0.05, 0.1, 0.2, 0.3]              # llindars candidats del QC (ppm eq.)
OUT_AN = os.path.join(HERE, "qc_linia_base_analisi.md")


def _num(r, k):
    v = r.get(k)
    if v in (None, "", "None"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _spearman(a, b):
    from scipy.stats import spearmanr
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pr) < 5:
        return None, len(pr)
    return round(float(spearmanr([x for x, _ in pr], [y for _, y in pr])[0]), 3), len(pr)


def analisi(inj, seqs, fails):
    """Respostes 1–3 de l'encàrrec en markdown (OUT_AN). Canvi entre regles = |Δ àrea total|
    ÷ k (ppm eq.) i |Δ ppm| en % de la ppm amb la regla d'avui (mateixa recta)."""
    L = []
    rows = [r for r in inj if r.get("tipus") != "PARADA"]
    for r in rows:
        r["_grup"] = "%s · %s" % (r.get("mode"), r.get("regim"))
        r["_dif"] = None if _num(r, "dif_area_ppm_eq") is None else abs(_num(r, "dif_area_ppm_eq"))
        r["_pct"] = None if _num(r, "dif_ppm_pct") is None else abs(_num(r, "dif_ppm_pct"))
    calc = [r for r in rows if r["_dif"] is not None and _num(r, "deriva_ppm_eq") is not None]
    L.append("Injeccions (sense PARADA): %d; amb indicador i canvi calculables: %d.\n" % (len(rows), len(calc)))

    def bin_of(v):
        for a, b in zip(BINS[:-1], BINS[1:]):
            if a <= v < b:
                return "%g–%s" % (a, "∞" if b == float("inf") else "%g" % b)

    def taula(sel, ind, titol):
        L.append("\n#### %s — tram de %s\n" % (titol, ind))
        L.append("| tram (ppm eq.) | n | canvi mediana (ppm eq.) | canvi màx. | canvi mediana (%) | canvi màx. (%) |")
        L.append("|---|---|---|---|---|---|")
        for a, b in zip(BINS[:-1], BINS[1:]):
            g = [r for r in sel if _num(r, ind) is not None and a <= _num(r, ind) < b]
            if not g:
                continue
            d = [r["_dif"] for r in g]
            pc = [r["_pct"] for r in g if r["_pct"] is not None]
            L.append("| %s | %d | %.4f | %.4f | %s | %s |" % (
                bin_of(a), len(g), np.median(d), max(d),
                "%.1f" % np.median(pc) if pc else "—", "%.1f" % max(pc) if pc else "—"))

    L.append("### 1. Canvi de ppm entre regles per trams de deriva\n")
    for ind in ("deriva_ppm_eq", "deriva_tall_ppm_eq", "deriva_qc_ppm_eq", "incertesa_ppm_eq"):
        rho, n = _spearman([_num(r, ind) for r in rows], [r["_dif"] for r in rows])
        L.append("- Spearman entre |canvi| i `%s`: %s (n = %d)" % (ind, rho, n))
    # D'on surt la diferència de bases: zona que fa servir la regla − mediana del tram previ
    L.append("\n| mode | zona de la regla | n | |Δb| mediana | |Δb| p90 | r(Δb, zona − previ) | r(Δb, final − base) |")
    L.append("|---|---|---|---|---|---|---|")
    for mode in ("BP", "COLUMN"):
        for tria in ("inici", "final"):
            s = [r for r in rows if r.get("mode") == mode and r.get("regla_tria") == tria
                 and _num(r, "dif_bases") is not None and _num(r, "zona_%s_mediana" % tria) is not None]
            if len(s) < 5:
                continue
            db = np.array([_num(r, "dif_bases") for r in s])
            zn = np.array([_num(r, "zona_%s_mediana" % tria) - _num(r, "base_mediana_previ") for r in s])
            e = [(_num(r, "bc_end_minus_base"), _num(r, "dif_bases")) for r in s if _num(r, "bc_end_minus_base") is not None]
            L.append("| %s | %s | %d | %.3f | %.3f | %.2f | %.2f |" % (
                mode, tria, len(s), np.median(abs(db)), np.percentile(abs(db), 90),
                np.corrcoef(db, zn)[0, 1], np.corrcoef([x for x, _ in e], [y for _, y in e])[0, 1]))
    grups = sorted({r["_grup"] for r in calc})
    for gname in grups:
        sel = [r for r in calc if r["_grup"] == gname]
        rho, n = _spearman([_num(r, "deriva_ppm_eq") for r in sel], [r["_dif"] for r in sel])
        rho2, _ = _spearman([_num(r, "deriva_qc_ppm_eq") for r in sel], [r["_dif"] for r in sel])
        L.append("\n**%s** — n = %d; Spearman |canvi| amb deriva (revisora) %s, amb deriva proposada %s"
                 % (gname, n, rho, rho2))
        taula(sel, "deriva_ppm_eq", gname)
        if gname.startswith("BP"):
            taula(sel, "deriva_qc_ppm_eq", gname)
    for tip in ("blanc", "KHP", "mostra"):
        sel = [r for r in calc if r.get("tipus") == tip]
        taula(sel, "deriva_qc_ppm_eq", "tipus " + tip)

    L.append("\n### 2. Regles > 5 %% i deriva proposada baixa (< %g ppm eq.)\n" % BINS[2])
    low = [r for r in rows if r["_pct"] is not None and r["_pct"] > 5
           and _num(r, "deriva_qc_ppm_eq") is not None and _num(r, "deriva_qc_ppm_eq") < BINS[2]]
    L.append("n = %d\n" % len(low))
    L.append("| SEQ | mostra | R | tipus | ppm avui | ppm mediana | Δ % | Δ ppm eq. | deriva | deriva tall | incertesa | zona | primera/última |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(low, key=lambda r: -r["_pct"]):
        L.append("| %s | %s | %s | %s | %s | %s | %.1f | %.4f | %s | %s | %s | %s | %s |" % (
            r["seq"], r["mostra"], r["replica"], r["tipus"], r.get("ppm_regla_avui"), r.get("ppm_mediana_previ"),
            _num(r, "dif_ppm_pct"), _num(r, "dif_area_ppm_eq"), r.get("deriva_ppm_eq"), r.get("deriva_tall_ppm_eq"),
            r.get("incertesa_ppm_eq"), r.get("regla_tria"),
            "primera" if str(r.get("primera")) == "True" else "última" if str(r.get("ultima")) == "True" else ""))

    L.append("\n### 3. Llindars candidats (ppm eq.): injeccions marcades\n")
    L.append("| grup | n | avís d'avui (final) | " + " | ".join("deriva > %g" % x for x in LLINDARS)
             + " | " + " | ".join("incertesa > %g" % x for x in LLINDARS) + " |")
    L.append("|---" * (3 + 2 * len(LLINDARS)) + "|")
    grups_all = sorted({r["_grup"] for r in rows})
    for gname in grups_all + ["TOTAL"]:
        sel = [r for r in rows if (gname == "TOTAL" or r["_grup"] == gname)]
        c1 = [sum(1 for r in sel if (_num(r, "deriva_qc_ppm_eq") or 0) > x) for x in LLINDARS]
        c2 = [sum(1 for r in sel if (_num(r, "incertesa_ppm_eq") or 0) > x) for x in LLINDARS]
        L.append("| %s | %d | %d | %s | %s |" % (gname, len(sel),
                                                sum(1 for r in sel if str(r.get("bc_warn_end")) == "True"),
                                                " | ".join(map(str, c1)), " | ".join(map(str, c2))))
    L.append("\n#### Combinat: incertesa > max(llindar, 5 % de la ppm de la injecció, regla d'avui)\n")
    L.append("| grup | n | " + " | ".join("max(%g, 5 %%)" % x for x in LLINDARS) + " |")
    L.append("|---" * (2 + len(LLINDARS)) + "|")
    for gname in grups_all + ["TOTAL"]:
        sel = [r for r in rows if (gname == "TOTAL" or r["_grup"] == gname)]
        c = [sum(1 for r in sel if (_num(r, "incertesa_ppm_eq") or 0) >
                 max(x, 0.05 * abs(_num(r, "ppm_regla_avui") or 0))) for x in LLINDARS]
        L.append("| %s | %d | %s |" % (gname, len(sel), " | ".join(map(str, c))))
    with open(OUT_AN, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("Anàlisi:", OUT_AN)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--nomes-taules" not in args:
        collect(args or seq_names())
    analisi(*tables())
