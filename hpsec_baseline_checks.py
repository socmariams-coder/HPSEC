"""Comprovacions de línia base del DOC directe per injecció (10/12/2026).

Només lectura: treballa sobre el continu DOC del Sievers (bp_alignment.toc_continuous,
temps de rellotge) encaixat a l'eix del 254 amb el delay de seqüència
(measure_doc_delay: KHP; sense KHP, esperat per hores i marca "no mesurada").
Eix per injecció: t_rel = t_rellotge − delay − t_injecció (min 0 = injecció).

Per injecció:
  base      = mediana del tram previ [pre_from, pre_to)           (−2 a 0 min)
  soroll    = 1,4826·MAD del tram previ
  arrissat  = p95 − p5 del tram previ  (rellevant als blancs: 3–10 % del seu pic en BP)
  pendent   = pendent lineal del tram previ (ppb/min; cua d'un KHP anterior)
  cua       = mediana [tail_from, pre_from) − base               (cua del pic anterior)
  final     = mediana dels darrers end_window min abans de la injecció següent
  posterior = mediana [post_from, post_to)  (només COLUMN; en BP el tram el ocupa el pic)
  tol       = max(tol_abs, tol_k_noise·soroll, tol_rel·base)
  frac_a_prop, tram_lluny_max_min: temps sobre [0, fi) amb |y − base| > tol

Àrees (unitats del 2-TOC × min, com les de la Suite), sobre y − base:
  area_total = [0, fi);  area_32_77 = [32, 77) (només COLUMN: el replà/escaló GRAD)
  area_lluny = només on |y − base| > tol

Comprovacions (avís; llindars a config 'baseline_checks'):
  (1) blancs: |area_lluny| > blank_area_max_pct % de l'àrea del KHP de menor
      concentració de la seqüència (khp_ref; sense KHP: la de la calibració per a
      blank_ref_ppm_fallback ppm). Sense referència: no s'avisa (es reporta el tram).
  (2) totes: |final − base| > max(end_abs, end_rel·base)
  (3) COLUMN: |posterior − base| > max(prepost_abs, prepost_rel·base)
"""
import csv
import os

import numpy as np

_DEFAULTS = {
    "pre_from_min": -2.0, "pre_to_min": 0.0, "tail_from_min": -4.0,
    "post_from_min": 2.0, "post_to_min": 8.0, "end_window_min": 2.0,
    "tol_abs": 2.0, "tol_k_noise": 5.0, "tol_rel": 0.03,
    "area_win_from_min": 32.0, "area_win_to_min": 77.0, "blank_area_max_pct": 25.0,
    "blank_ref_ppm_fallback": 1.0, "blank_max_run_min": 5.0,
    "end_abs": 20.0, "end_rel": 0.05, "prepost_abs": 20.0, "prepost_rel": 0.03,
}

CSV_FIELDS = ["seq", "mode", "line", "name", "replica", "is_blank", "is_parada", "t_inj_min", "duration_min",
              "delay_min", "delay_measured", "base", "noise", "ripple_p95_p5", "pre_slope_per_min",
              "tail_minus_base", "end_minus_base", "post_minus_base", "tol", "frac_near_base",
              "longest_far_run_min", "area_total", "area_32_77", "area_far", "khp_ref_area",
              "blank_area_pct_khp", "warn_blank_area", "warn_end", "warn_prepost"]


def get_params(overrides=None):
    p = dict(_DEFAULTS)
    try:
        from hpsec_config import get_config
        cfg = get_config()
        for k in p:
            v = cfg.get("baseline_checks", k, default=None)
            if v is not None:
                p[k] = float(v)
    except Exception:
        pass
    p.update(overrides or {})
    return p


def _median(y):
    return float(np.median(y)) if len(y) else None


def _longest_run(t, mask):
    """Durada (min) del tram seguit més llarg on mask és True."""
    best = cur = 0.0
    for i in range(1, len(t)):
        if mask[i] and mask[i - 1]:
            cur += t[i] - t[i - 1]
            best = max(best, cur)
        elif not mask[i]:
            cur = 0.0
    return float(best)


def baseline_checks(alignment, method="COLUMN", seq_name="", params=None, is_blank=None,
                    khp_ref=None):
    """khp_ref: {'area': float, 'label': str} (àrea de referència per als blancs).
    Retorna {'rows': [...], 'warnings': [...], 'params': {...}, 'delay': {...}}."""
    from hpsec_import import measure_doc_delay, is_blank_injection
    p = get_params(params)
    out = {"rows": [], "warnings": [], "params": p, "delay": None}
    al = alignment or {}
    tc = al.get("toc_continuous") or {}
    t_toc = np.asarray(tc.get("t", []), float)
    y_toc = np.asarray(tc.get("y", []), float)
    per = sorted([x for x in (al.get("per_injection") or []) if x.get("t_hplc") is not None],
                 key=lambda x: x["t_hplc"])
    if not len(t_toc) or not per:
        return out
    dl = measure_doc_delay(al)
    out["delay"] = dl
    delay = dl.get("delay_min")
    if delay is None:
        return out
    is_bp = str(method).upper() == "BP"
    blank_fn = is_blank or (lambda n: is_blank_injection(str(n or "")))
    t_inj = np.array([x["t_hplc"] for x in per], float)
    cad = float(np.median(np.diff(t_inj))) if len(t_inj) > 1 else None
    for i, x in enumerate(per):
        dur = (t_inj[i + 1] - t_inj[i]) if i + 1 < len(per) else cad
        if not dur:
            continue
        tr = t_toc - delay - t_inj[i]

        def seg(a, b):
            m = (tr >= a) & (tr < b)
            return tr[m], y_toc[m]
        tp, yp = seg(p["pre_from_min"], p["pre_to_min"])
        if len(yp) < 5:
            continue
        base = _median(yp)
        noise = 1.4826 * float(np.median(np.abs(yp - base)))
        ripple = float(np.percentile(yp, 95) - np.percentile(yp, 5))
        slope = float(np.polyfit(tp, yp, 1)[0]) if len(tp) >= 3 else None
        _, ytl = seg(p["tail_from_min"], p["pre_from_min"])
        tail = (_median(ytl) - base) if len(ytl) >= 3 else None
        _, ye = seg(dur - p["end_window_min"], dur)
        end = (_median(ye) - base) if len(ye) >= 3 else None
        post = None
        if not is_bp:
            _, ypo = seg(p["post_from_min"], p["post_to_min"])
            post = (_median(ypo) - base) if len(ypo) >= 3 else None
        tol = max(p["tol_abs"], p["tol_k_noise"] * noise, p["tol_rel"] * abs(base))
        ti, yi = seg(0.0, dur)
        far = np.abs(yi - base) > tol
        frac_near = float(1.0 - far.mean()) if len(far) else None
        run = _longest_run(ti, far) if len(ti) > 1 else None
        _trap = getattr(np, "trapezoid", None) or np.trapz
        dy = yi - base
        a_tot = float(_trap(dy, ti)) if len(ti) > 1 else None
        a_far = float(_trap(np.where(far, dy, 0.0), ti)) if len(ti) > 1 else None
        a_win = None
        if not is_bp:
            tw, yw = seg(p["area_win_from_min"], min(p["area_win_to_min"], dur))
            a_win = float(_trap(yw - base, tw)) if len(tw) > 1 else None
        ref = (khp_ref or {}).get("area")
        blank = bool(blank_fn(x.get("name")))
        # Línies PARADA / no-mostra (sense rèplica): es registren, no avisen.
        parada = x.get("is_sample_line") is False or x.get("replica", x.get("rep")) is None
        pct = (100.0 * abs(a_far) / ref) if (blank and ref and a_far is not None) else None
        w_blank = bool(not parada and pct is not None and pct > p["blank_area_max_pct"])
        w_end = bool(not parada and end is not None and abs(end) > max(p["end_abs"], p["end_rel"] * abs(base)))
        w_pp = bool(not parada and post is not None and abs(post) > max(p["prepost_abs"], p["prepost_rel"] * abs(base)))
        lab = "%s R%s (línia %s)" % (x.get("name"), x.get("replica", x.get("rep")), x.get("line", "?"))
        if w_blank:
            out["warnings"].append("Línia base: el blanc %s té %.0f d'àrea lluny de la base = %.0f %% "
                                   "de %s (> %.0f %%): revisar la seqüència."
                                   % (lab, a_far, pct, (khp_ref or {}).get("label", "KHP"),
                                      p["blank_area_max_pct"]))
        if w_end:
            out["warnings"].append("Línia base: %s acaba %+.0f sobre el nivell inicial (%.0f): "
                                   "el senyal no torna a la base." % (lab, end, base))
        if w_pp:
            out["warnings"].append("Línia base: %s, tram posterior %+.0f respecte al previ (%.0f): "
                                   "alguna cosa entre injeccions." % (lab, post, base))
        out["rows"].append({
            "seq": seq_name, "mode": "BP" if is_bp else "COLUMN", "line": x.get("line"),
            "name": x.get("name"), "replica": x.get("replica", x.get("rep")), "is_blank": blank,
            "is_parada": bool(parada),
            "t_inj_min": round(float(t_inj[i]), 3), "duration_min": round(float(dur), 2),
            "delay_min": round(float(delay), 3), "delay_measured": bool(dl.get("measured")),
            "base": round(base, 2), "noise": round(noise, 3), "ripple_p95_p5": round(ripple, 2),
            "pre_slope_per_min": None if slope is None else round(slope, 2),
            "tail_minus_base": None if tail is None else round(tail, 2),
            "end_minus_base": None if end is None else round(end, 2),
            "post_minus_base": None if post is None else round(post, 2),
            "tol": round(tol, 2), "frac_near_base": None if frac_near is None else round(frac_near, 3),
            "longest_far_run_min": None if run is None else round(run, 2),
            "area_total": None if a_tot is None else round(a_tot, 1),
            "area_32_77": None if a_win is None else round(a_win, 1),
            "area_far": None if a_far is None else round(a_far, 1),
            "khp_ref_area": None if not ref else round(float(ref), 1),
            "blank_area_pct_khp": None if pct is None else round(pct, 1),
            "warn_blank_area": w_blank, "warn_end": w_end, "warn_prepost": w_pp,
        })
    if not dl.get("measured"):
        out["warnings"].append("Línia base: eix encaixat amb el delay ESPERAT (sense KHP): "
                               "alineació no mesurada.")
    return out


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})
    return path
