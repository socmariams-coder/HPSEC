# -*- coding: utf-8 -*-
"""Carboni inorgànic (IC) i TC del 2-TOC de totes les SEQ que s'importen (encàrrec 15/12/2026, 18:30).

Només lectura: llegeix el full 2-TOC del MasterFile de cada SEQ (pandas, sense escriure) amb
hpsec_qc_linia_base.read_toc_extra (columnes per NOM de capçalera, config baseline_qc.ic_columns).
Guarda de mtimes de Dades3 al final. SEQ = les de _verificacio/qc_linia_base_resum.csv (importades),
amb la seva data, règim i mode.

Ús: python _verificacio/ic_totes.py   → _verificacio/ic_totes.csv
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import logging  # noqa: E402
logging.disable(logging.WARNING)

OUT = os.path.join(HERE, "ic_totes.csv")
RESUM = os.path.join(HERE, "qc_linia_base_resum.csv")


def main():
    import test_robustesa_audit as T
    import hpsec_qc_linia_base as ql
    seqs = list(csv.DictReader(open(RESUM, encoding="utf-8-sig"), delimiter=";"))
    m0 = T._mtimes_dades3()
    rows = []
    for m in sorted(seqs, key=lambda r: (r.get("data") or "", r["seq"])):
        p = os.path.join(T.DADES3, m["seq"])
        extra = ql.read_toc_extra({"seq_path": p, "master_file": None})
        ic = ql.ic_sequence_summary(extra)
        r = {"seq": m["seq"], "data": m.get("data"), "regim": m.get("regim"), "mode": m.get("mode"),
             "n_punts_2toc": ic.get("n_punts"), "columnes_absents": ", ".join(ic.get("falten") or [])}
        for key in ("ic", "tc"):
            s = ic.get(key) or {}
            for st in ("mediana", "min", "max"):
                r["%s_%s_ppb" % (key, st)] = s.get(st)
        r["ic_tc_mediana"] = ic.get("ic_tc_mediana")
        r["ic_tc_max"] = ic.get("ic_tc_max")
        r["n_punts_ic_gt0"] = (int((extra["ic"] > 0).sum()) if extra and extra.get("ic") is not None else None)
        for key in ("acid", "oxidizer", "flush"):
            s = ic.get(key) or {}
            r[key] = "/".join("%g" % x for x in (s.get("valors") or []))
            r[key + "_canvia"] = ic.get(key + "_canvia")
        rows.append(r)
        print("%-18s %s IC med %s max %s" % (m["seq"], m.get("data"), r["ic_mediana_ppb"], r["ic_max_ppb"]),
              flush=True)
    m1 = T._mtimes_dades3()
    canv = [x for x in set(m0) | set(m1) if m0.get(x) != m1.get(x)]
    keys = list(rows[0].keys())
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print("%d SEQ → %s; Dades3: %d fitxers canviats" % (len(rows), OUT, len(canv)))
    return rows, canv


if __name__ == "__main__":
    main()
