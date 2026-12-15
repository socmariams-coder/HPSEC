# -*- coding: utf-8 -*-
"""Verificar: recuadre «Línia base i carboni inorgànic» abans/després (encàrrec 15/12/2026, B5.1).

Còpies (_SandboxSeq) de 292, 288, 308 i 309; GUI real offscreen (_GuiSession):
  - «abans»: el recuadre desactivat (com el codi anterior); «després»: el codi actual;
  - temps: obrir la SEQ i anar a Verificar fins que la UI respon, i fins que el recuadre s'omple;
  - fitxers escrits a la SEQ i al REGISTRY (còpies) en obrir i recórrer totes les pestanyes;
  - valors del recuadre (base, soroll, arrissat, deriva, incertesa, ppm, llindar, avís, salt,
    primera/última) contra _verificacio/qc_linia_base_totes.csv, injecció a injecció;
  - àrees, posicions de pic i ppm de KHP i mostres: qc_verificar_arees_abans.json (codi a
    f88d82c) contra qc_verificar_arees_despres.json (actual), de qc_verificar_arees.py;
  - captures PNG del recuadre i de l'històric (292 i 309) a _verificacio/captures/, amb
    l'històric de la càrrega inicial (còpia).
Sortida: _verificacio/qc_verificar_abans_despres.csv (una fila per SEQ) i
         _verificacio/qc_verificar_diferencies.csv (detall de les diferències).
"""
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import logging  # noqa: E402
logging.disable(logging.WARNING)
# Qt offscreen no troba les fonts del sistema: sense això, el text de les captures surt en quadrets
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

SEQS = ("292_SEQ_CAL_BP", "288_SEQ", "308_SEQ_BP", "309_SEQ")
OUT = os.path.join(HERE, "qc_verificar_abans_despres.csv")
OUT_D = os.path.join(HERE, "qc_verificar_diferencies.csv")
CAPT = os.path.join(HERE, "captures")
HIST = os.path.join(HERE, "QC_LiniaBase_History_carrega_inicial.json")
CMP = ("bc_base", "bc_noise", "bc_ripple_p95_p5", "deriva_qc_ppm_eq", "incertesa_ppm_eq",
       "ppm_regla_avui", "llindar_qc_ppm_eq", "avis_linia_base", "salt_nivell", "ratio_base_vs_anterior",
       "primera", "ultima", "k_area_per_ppm")


def _norm(v):
    if v in (None, "", "None"):
        return None
    if isinstance(v, bool) or v in ("True", "False"):
        return v in (True, "True")
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return v


def table_rows():
    """Files de la taula amb l'avís i el salt calculats amb la mateixa config (flag_rows)."""
    import hpsec_qc_linia_base as ql
    qcp = ql.qc_params()
    by = {}
    for r in csv.DictReader(open(os.path.join(HERE, "qc_linia_base_totes.csv"), encoding="utf-8-sig"),
                            delimiter=";"):
        if r["seq"] not in SEQS:
            continue
        x = {k: _norm(v) for k, v in r.items()}
        x["mode"] = r["mode"]
        x["tipus"] = r["tipus"]
        by.setdefault(r["seq"], []).append(x)
    for rows in by.values():
        ql.flag_rows(rows, qcp)
    return by


def gui_open(name, on, capture=False):
    """Obre la SEQ a la GUI (còpia), va a Verificar i recorre les pestanyes."""
    import test_robustesa_audit as T
    from gui.widgets.calibrate_panel.panel import CalibratePanel
    from gui.widgets.calibrate_panel import baseline_qc_view as V
    orig_start = CalibratePanel._start_baseline_qc
    orig_sr = V.BaselineQCBox.set_result
    tb = {}

    def _sr(self, res):
        tb["t"] = time.time()
        return orig_sr(self, res)
    V.BaselineQCBox.set_result = _sr
    if not on:
        CalibratePanel._start_baseline_qc = lambda self, register=False: None
    out = {}
    try:
        with T._SandboxSeq(name) as seq:
            reg = os.path.join(os.path.dirname(seq), "REGISTRY")
            before = T._sha_tree(seq, reg)
            with T._GuiSession(seq) as g:
                t0 = time.time()
                g.win.load_sequence(g.seq)
                g.win._show_wizard()
                pp = g.win.process_panel
                pp.tab_widget.setCurrentIndex(1)
                g.app.processEvents()
                out["t_ui_s"] = round(time.time() - t0, 1)
                g.pump()
                out["t_calma_s"] = round(time.time() - t0, 1)
                out["t_recuadre_s"] = round(tb["t"] - t0, 1) if "t" in tb else None
                cp = pp.calibrate_panel
                if on:
                    out["result"] = cp.qc_lb_box.result
                    out["summary"] = cp.qc_lb_box.summary.text()
                    tbl = cp.qc_lb_box.table
                    out["table_text"] = [[tbl.item(i, j).text() for j in range(tbl.columnCount())]
                                         for i in range(tbl.rowCount())]
                    if capture:
                        import hpsec_qc_linia_base as ql
                        os.makedirs(CAPT, exist_ok=True)
                        cp._qc_lb_history_override = HIST
                        res = cp.qc_lb_box.result
                        cp.qc_lb_history.load(ql.load_history(HIST)["entries"], res["resum"],
                                              source=os.path.basename(HIST))
                        g.app.processEvents()
                        cp.qc_lb_box.resize(1500, 520)
                        cp.qc_lb_box.grab().save(os.path.join(CAPT, "verificar_recuadre_%s.png" % name))
                        cp.qc_lb_history.resize(1500, 520)
                        cp.qc_lb_history.grab().save(os.path.join(CAPT, "verificar_historic_%s.png" % name))
                        out["historic_info"] = cp.qc_lb_history.info.text()
                for i in range(pp.tab_widget.count()):
                    pp.tab_widget.setCurrentIndex(i)
                    g.pump()
                for j in range(1, g.win.tab_widget.count()):
                    g.win.tab_widget.setCurrentIndex(j)
                    g.pump()
            out["escrits"] = T._diff(before, T._sha_tree(seq, reg))
    finally:
        CalibratePanel._start_baseline_qc = orig_start
        V.BaselineQCBox.set_result = orig_sr
    return out


def compare(name, res, ref):
    """Valors del recuadre contra la taula; clau = (mostra, rèplica, t_inj)."""
    def _rk(v):
        if v in (None, "", "None"):
            return ""
        try:
            return str(int(float(v)))
        except (TypeError, ValueError):
            return str(v)

    def key(r):
        t = _norm(r.get("t_inj_min"))
        return (str(r.get("mostra")), _rk(r.get("replica")), None if t is None else round(t, 3))
    rb = {key(r): r for r in (res or {}).get("rows") or []}
    rt = {key(r): r for r in ref}
    n = eq = 0
    diffs = []
    for k in sorted(set(rb) | set(rt), key=str):
        a, b = rb.get(k), rt.get(k)
        if a is None or b is None:
            diffs.append({"seq": name, "mostra": k[0], "replica": k[1], "t_inj_min": k[2], "camp": "(fila)",
                          "verificar": "present" if a else "absent", "taula": "present" if b else "absent"})
            continue
        for c in CMP:
            n += 1
            va, vb = _norm(a.get(c)), _norm(b.get(c))
            if va == vb:
                eq += 1
            else:
                diffs.append({"seq": name, "mostra": k[0], "replica": k[1], "t_inj_min": k[2], "camp": c,
                              "verificar": va, "taula": vb})
    return n, eq, diffs


def areas_cmp(name):
    pa = os.path.join(HERE, "qc_verificar_arees_abans.json")
    pd_ = os.path.join(HERE, "qc_verificar_arees_despres.json")
    if not (os.path.exists(pa) and os.path.exists(pd_)):
        return None, None
    a, b = json.load(open(pa, encoding="utf-8"))[name], json.load(open(pd_, encoding="utf-8"))[name]
    c = {"n": 0, "d": 0}

    def walk(x, y):
        if isinstance(x, dict):
            for k in set(x) | set(y or {}):
                walk(x.get(k), (y or {}).get(k))
        elif isinstance(x, list):
            for p, q in zip(x, y or []):
                walk(p, q)
        else:
            c["n"] += 1
            c["d"] += x != y
    walk(a, b)
    return c["n"], c["d"]


def captures_only():
    """Només les captures (292 i 309) i el text del recuadre."""
    detail = {}
    for name in ("292_SEQ_CAL_BP", "309_SEQ"):
        on = gui_open(name, on=True, capture=True)
        detail[name] = {"summary": on.get("summary"), "table": on.get("table_text"),
                        "historic": on.get("historic_info"), "escrits": on["escrits"]}
    with open(os.path.join(CAPT, "verificar_text_recuadre.json"), "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=1, default=str)


def main():
    ref = table_rows()
    rows, alld = [], []
    detail = {}
    for name in SEQS:
        off = gui_open(name, on=False)
        on = gui_open(name, on=True, capture=name in ("292_SEQ_CAL_BP", "309_SEQ"))
        n, eq, diffs = compare(name, on.get("result"), ref.get(name) or [])
        na, da = areas_cmp(name)
        alld += diffs
        rs = (on.get("result") or {}).get("resum") or {}
        rows.append({"seq": name, "valors_comparats": n, "iguals": eq, "diferents": n - eq,
                     "files_nomes_en_un_costat": sum(1 for d in diffs if d["camp"] == "(fila)"),
                     "fitxers_escrits_abans": len(off["escrits"]), "fitxers_escrits_despres": len(on["escrits"]),
                     "arees_ppm_valors": na, "arees_ppm_diferents": da,
                     "obrir_ui_abans_s": off["t_ui_s"], "obrir_ui_despres_s": on["t_ui_s"],
                     "recuadre_omplert_s": on["t_recuadre_s"],
                     "fins_a_calma_abans_s": off["t_calma_s"], "fins_a_calma_despres_s": on["t_calma_s"],
                     "n_injeccions": rs.get("n_injeccions"), "n_avis": rs.get("n_avis"),
                     "resum": on.get("summary")})
        detail[name] = {"summary": on.get("summary"), "table": on.get("table_text"),
                        "historic": on.get("historic_info")}
        print(name, rows[-1], flush=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    with open(OUT_D, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["seq", "mostra", "replica", "t_inj_min", "camp", "verificar", "taula"],
                           delimiter=";")
        w.writeheader()
        w.writerows(alld)
    with open(os.path.join(CAPT, "verificar_text_recuadre.json"), "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=1, default=str)
    print("→", OUT, OUT_D)


if __name__ == "__main__":
    captures_only() if "--captures" in sys.argv else main()
