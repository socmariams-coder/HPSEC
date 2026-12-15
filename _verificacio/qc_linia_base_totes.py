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


def seq_names():
    from test_robustesa_audit import DADES3
    out = []
    for n in sorted(os.listdir(DADES3)):
        p = os.path.join(DADES3, n)
        if os.path.isdir(p) and "SEQ" in n.upper() and n not in ("REGISTRY", "CHECK"):
            out.append(n)
    return out


def run_seq(seq_name):
    """Retorna {'seq': {...}, 'rows': [...]} o llança excepció (es llista com a no importada).
    El càlcul per injecció és el de hpsec_qc_linia_base (font única, també per a Verificar);
    aquí s'hi afegeix l'anàlisi pel camí actual, d'on surten les files de baseline_checks
    (amb la referència de KHP per als blancs) i els avisos d'avui."""
    from test_robustesa_audit import _SandboxSeq
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_qc_linia_base as ql
    from hpsec_calibrate import calibrate_from_import

    with _SandboxSeq(seq_name) as seq:
        imp = hi.import_sequence(seq)
        if not imp.get("success", True) or not imp.get("samples"):
            raise RuntimeError("import sense èxit: %s" % "; ".join(map(str, (imp.get("errors") or [])[:3])))
        al = imp.get("bp_alignment") or {}
        meta, mode, seq_date = ql.seq_meta(imp, seq)
        meta["seq"] = seq_name

        cal = calibrate_from_import(imp)
        res_a = ha.analyze_sequence(imp, cal, do_quantify=False)
        bc_rows = (res_a.get("baseline_checks") or {}).get("rows") or []
        step = res_a.get("baseline_step") or {}

        cont, cont_alt, res_n, res_alt, new_err = ql.new_path(imp, cal)
        ql.k_meta(meta, res_n, res_a, mode, seq_date)
        meta.update({"cami_nou_error": new_err,
                     "salt_columna_flag": step.get("flag"), "salt_columna_ppm_eq": step.get("salt_ppm_eq")})
        ql.delay_meta(meta, bc_rows, al)
        rows = ql.build_rows(meta, al, bc_rows, cont, cont_alt, res_n, res_alt, cal, mode, seq_date)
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


def _fill_k(m, rows):
    """k de la SEQ i indicadors: hpsec_qc_linia_base.fill_k (font única)."""
    import hpsec_qc_linia_base as ql
    ql.fill_k(m, rows)


def tables():
    import hpsec_qc_linia_base as ql
    _stats = ql._stats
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
        salts = ql.level_jumps(rows, ql.qc_params()["salt_nivell_ratio"])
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
