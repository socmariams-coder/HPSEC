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

Salt de línia base (measure_baseline_step, COLUMN; afecta LMW i DOC total, no BioP/HS/BB/SB):
  blancs vàlids = blancs (no PARADA) amb àrea 32–77 a ≤ salt_blank_agree_pct % de la mediana
  dels blancs de la SEQ; sense blancs vàlids, els KHP (zona 32–77, fora del pic).
  salt_area   = mitjana de l'àrea 32–77 sobre la base dels vàlids (None si no hi ha salt;
                l'àrea es reporta igualment com a ref_area_32_77 / ref_ppm_eq)
  minuts X–Y  = tram seguit més llarg (≥ salt_min_run_min) del perfil mitjà suavitzat per sobre
                del punt mig entre el p10 i el p90 de la finestra; salt detectat si p90 − p10 > tol
  salt_ppm_eq = salt_area / àrea del KHP per ppm (SEQ: pendent dels KHP vàlids; sense KHP:
                calibració rf·vol/1000)
  flag_salt_linia_base = salt detectat i salt_ppm_eq > salt_ppm_eq_max
"""
import csv
import os

import numpy as np

# Paràmetres i llindars: NOMÉS a hpsec_config.json, secció 'baseline_checks' (regla 1).
# Abans eren aquí i a hpsec_config.DEFAULT_CONFIG (duplicats); mateixos valors.
PARAM_KEYS = ("pre_from_min", "pre_to_min", "tail_from_min", "post_from_min", "post_to_min",
              "end_window_min", "tol_abs", "tol_k_noise", "tol_rel", "area_win_from_min",
              "area_win_to_min", "blank_area_max_pct", "blank_ref_ppm_fallback", "blank_max_run_min",
              "end_abs", "end_rel", "prepost_abs", "prepost_rel", "salt_ppm_eq_max",
              "salt_blank_agree_pct", "salt_min_run_min", "salt_smooth_min",
              "khp_local_before_min", "khp_local_after_min")

CSV_FIELDS = ["seq", "mode", "line", "name", "replica", "is_blank", "is_parada", "t_inj_min", "duration_min",
              "delay_min", "delay_measured", "base", "noise", "ripple_p95_p5", "pre_slope_per_min",
              "tail_minus_base", "end_minus_base", "post_minus_base", "tol", "frac_near_base",
              "longest_far_run_min", "area_total", "area_32_77", "area_far", "khp_ref_area",
              "blank_area_pct_khp", "warn_blank_area", "warn_end", "warn_prepost"]


def get_params(overrides=None, config=None):
    """Paràmetres de hpsec_config.json['baseline_checks'] (únic lloc). Falta la secció o
    una clau → KeyError (no hi ha valors per defecte al codi)."""
    if config is None:
        from hpsec_config import get_config
        config = get_config()
    sec = config.get("baseline_checks", default=None)
    if not sec:
        raise KeyError("hpsec_config.json: falta la secció 'baseline_checks'")
    falten = [k for k in PARAM_KEYS if k not in sec]
    if falten:
        raise KeyError("hpsec_config.json['baseline_checks']: falten %s" % ", ".join(falten))
    p = {k: float(sec[k]) for k in PARAM_KEYS}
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


def _runs(t, mask):
    """Trams seguits [(t_ini, t_fi)] on mask és True."""
    out, start = [], None
    for i in range(len(t)):
        if mask[i] and start is None:
            start = t[i]
        if (not mask[i] or i == len(t) - 1) and start is not None:
            out.append((start, t[i] if mask[i] else t[i - 1]))
            start = None
    return out


def khp_peak_area_local(alignment, injection, delay, params=None):
    """Àrea del pic KHP integrada al continu DOC (no a la traça de l'anàlisi), amb base
    local lineal entre els dos extrems de [t254 − before, t254 + after]. Per als KHP amb
    avís de línia base: a la 303 l'anàlisi va desplaçar la traça del KHP2 R2 +15,2 min
    (shift_direct_min) i va integrar un altre pic (11.969 en lloc de ~5.400)."""
    p = get_params(params)
    tc = (alignment or {}).get("toc_continuous") or {}
    t_toc = np.asarray(tc.get("t", []), float)
    y_toc = np.asarray(tc.get("y", []), float)
    t254 = injection.get("t_dad_peak_rel")
    if not len(t_toc) or t254 is None or injection.get("t_hplc") is None or delay is None:
        return None
    tr = t_toc - delay - injection["t_hplc"]
    a, b = t254 - p["khp_local_before_min"], t254 + p["khp_local_after_min"]
    m = (tr >= a) & (tr <= b)
    ml, mr = (tr >= a - 0.5) & (tr < a), (tr > b) & (tr <= b + 0.5)
    if m.sum() < 10 or not ml.any() or not mr.any():
        return None
    tt, yy = tr[m], y_toc[m]
    bl = np.interp(tt, [a, b], [float(np.median(y_toc[ml])), float(np.median(y_toc[mr]))])
    _trap = getattr(np, "trapezoid", None) or np.trapz
    return float(_trap(yy - bl, tt))


def khp_area_per_ppm(points, cal_area_per_ppm=None):
    """points: [{'conc', 'area'}] de KHP vàlids. ≥ 2 concentracions → pendent (mínims
    quadrats); 1 → mediana(àrea)/conc; cap → calibració. Retorna (valor, font)."""
    pts = [(float(x["conc"]), float(x["area"])) for x in points or []
           if x.get("conc") and x.get("area") and x["area"] > 0]
    concs = sorted({c for c, _ in pts})
    if len(concs) >= 2:
        sl = float(np.polyfit([c for c, _ in pts], [a for _, a in pts], 1)[0])
        if sl > 0:
            return sl, "pendent de %d KHP (%s ppm)" % (len(pts), "/".join("%g" % c for c in concs))
    if len(concs) == 1:
        c = concs[0]
        return (float(np.median([a for cc, a in pts if cc == c])) / c,
                "KHP %g ppm (mediana de %d)" % (c, len(pts)))
    if cal_area_per_ppm:
        return float(cal_area_per_ppm), "calibració activa"
    return None, "sense referència"


def measure_baseline_step(alignment, rows, method="COLUMN", params=None, khp_points=None,
                          cal_area_per_ppm=None, khp_unreliable=False):
    """Salt de línia base de la SEQ (COLUMN) mesurat als blancs. Veure capçalera."""
    p = get_params(params)
    out = {"applicable": False, "detected": False, "flag": False, "salt_area": None,
           "ref_area_32_77": None, "ref_ppm_eq": None,
           "salt_ppm_eq": None, "from_min": None, "to_min": None, "height": None,
           "source": None, "n_ref": 0, "ref_injections": [], "khp_area_per_ppm": None,
           "khp_area_per_ppm_source": None, "note": None, "params": {
               k: p[k] for k in ("salt_ppm_eq_max", "salt_blank_agree_pct", "salt_min_run_min",
                                 "area_win_from_min", "area_win_to_min")}}
    if str(method).upper() == "BP" or not rows:
        return out
    out["applicable"] = True

    def _agree(cands):
        if not cands:
            return []
        med = float(np.median([r["area_32_77"] for r in cands]))
        lim = p["salt_blank_agree_pct"] / 100.0 * abs(med)
        return [r for r in cands if abs(r["area_32_77"] - med) <= lim]
    usable = [r for r in rows if not r.get("is_parada") and r.get("area_32_77") is not None]
    ref = _agree([r for r in usable if r.get("is_blank")])
    out["source"] = "blancs"
    if not ref:
        ref = _agree([r for r in usable if str(r.get("name", "")).upper().startswith("KHP")])
        out["source"] = "KHP (zona 32–77, fora del pic)"
    if not ref:
        out["source"] = None
        return out
    out["n_ref"] = len(ref)
    out["ref_injections"] = ["%s R%s" % (r["name"], r["replica"]) for r in ref]
    # Àrea 32–77 dels de referència (diagnòstic); és «salt» només si hi ha salt detectat
    out["ref_area_32_77"] = round(float(np.mean([r["area_32_77"] for r in ref])), 1)
    # Perfil mitjà (y − base) dels de referència, per situar el salt
    tc = (alignment or {}).get("toc_continuous") or {}
    t_toc = np.asarray(tc.get("t", []), float)
    y_toc = np.asarray(tc.get("y", []), float)
    dur = min(r["duration_min"] for r in ref)
    grid = np.arange(0.0, dur, 0.05)
    profs = []
    for r in ref:
        tr = t_toc - r["delay_min"] - r["t_inj_min"]
        m = (tr >= -1) & (tr <= dur + 1)
        if m.sum() > 10:
            profs.append(np.interp(grid, tr[m], y_toc[m] - r["base"]))
    if profs:
        z = np.mean(profs, axis=0)
        k = max(1, int(round(p["salt_smooth_min"] / 0.05)))
        zs = np.array([np.median(z[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(z))])
        w = (grid >= p["area_win_from_min"]) & (grid < min(p["area_win_to_min"], dur - p["end_window_min"]))
        lo, hi = float(np.percentile(zs[w], 10)), float(np.percentile(zs[w], 90))
        tol = float(np.median([r["tol"] for r in ref]))
        runs = [(a, b) for a, b in _runs(grid[w], zs[w] > (lo + hi) / 2.0)
                if b - a >= p["salt_min_run_min"]]
        if hi - lo > tol and runs:
            a, b = max(runs, key=lambda ab: ab[1] - ab[0])
            out.update(detected=True, from_min=round(float(a), 1), to_min=round(float(b), 1),
                       height=round(hi - lo, 2))
    v, src = khp_area_per_ppm(khp_points, cal_area_per_ppm)
    if v and khp_points and any(x.get("marked") for x in khp_points):
        src += " — KHP amb avís de línia base: pic reintegrat al continu amb base local"
    if khp_unreliable:
        v, src = None, "KHP no fiable (avís de línia base, pic no reintegrable)"
    out["khp_area_per_ppm"] = None if v is None else round(v, 1)
    out["khp_area_per_ppm_source"] = src
    if v:
        out["ref_ppm_eq"] = round(out["ref_area_32_77"] / v, 3)
    if out["detected"]:
        out["salt_area"] = out["ref_area_32_77"]
        out["salt_ppm_eq"] = out.get("ref_ppm_eq")
    # Salt detectat però sense divisor fiable → marca igualment (no es pot descartar)
    out["flag"] = bool(out["detected"] and (
        (out["salt_ppm_eq"] is not None and out["salt_ppm_eq"] > p["salt_ppm_eq_max"])
        or (out["salt_ppm_eq"] is None and khp_unreliable)))
    if out["flag"] and out["salt_ppm_eq"] is None:
        out["note"] = ("Salt de línia base entre els minuts %.0f i %.0f (canvi de cabal del mètode): "
                       "LMW i DOC total inclouen un fons d'àrea %.0f; KHP no fiable, sense ppm "
                       "equivalents." % (out["from_min"], out["to_min"], out["salt_area"]))
    elif out["flag"]:
        out["note"] = ("Salt de línia base entre els minuts %.0f i %.0f (canvi de cabal del mètode): "
                       "LMW i DOC total inclouen un fons equivalent a %.2f ppm."
                       % (out["from_min"], out["to_min"], out["salt_ppm_eq"]))
        if out["source"] != "blancs":
            out["note"] += " Mesurat als KHP (sense blancs vàlids)."
    return out
