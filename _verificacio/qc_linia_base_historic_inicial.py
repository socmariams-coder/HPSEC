# -*- coding: utf-8 -*-
"""Càrrega inicial de l'històric de línia base i carboni inorgànic (encàrrec 15/12/2026, B3).

Sobre CÒPIA: escriu _verificacio/QC_LiniaBase_History_carrega_inicial.json, amb el format de
REGISTRY/<baseline_qc.history_filename> (una entrada per SEQ). NO escriu a REGISTRY: posar-lo al
REGISTRY real necessita el permís de la usuària (es copia tal qual).

Fonts: memòria cau de qc_linia_base_totes.py (_verificacio/_cache_qc_lb/, totes les SEQ
importades) + IC/TC del 2-TOC (lectura). Mateix càlcul que el recuadre de Verificar
(hpsec_qc_linia_base: fill_k, flag_rows, summarize).

Ús: python _verificacio/qc_linia_base_historic_inicial.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import logging  # noqa: E402
logging.disable(logging.WARNING)

CACHE = os.path.join(HERE, "_cache_qc_lb")
OUT = os.path.join(HERE, "QC_LiniaBase_History_carrega_inicial.json")


def build():
    import test_robustesa_audit as T
    import hpsec_qc_linia_base as ql
    qcp = ql.qc_params()
    m0 = T._mtimes_dades3()
    entries = {}
    for fn in sorted(f for f in os.listdir(CACHE) if f.endswith(".json")):
        with open(os.path.join(CACHE, fn), encoding="utf-8") as f:
            d = json.load(f)
        if d.get("error"):
            continue
        meta, rows = dict(d["seq"]), d["rows"]
        ql.fill_k(meta, rows)
        ql.flag_rows(rows, qcp)
        extra = ql.read_toc_extra({"seq_path": os.path.join(T.DADES3, meta["seq"]), "master_file": None})
        resum = ql.summarize(meta, rows, ql.ic_sequence_summary(extra), qcp)
        entries[meta["seq"]] = ql.history_entry(resum, origen="càrrega inicial (còpia, 15/12/2026)")
    m1 = T._mtimes_dades3()
    canv = [x for x in set(m0) | set(m1) if m0.get(x) != m1.get(x)]
    from datetime import datetime
    doc = {"version": "1.0", "entries": entries, "updated": datetime.now().isoformat(timespec="seconds"),
           "_nota": "Càrrega inicial sobre còpia; no és al REGISTRY fins que la usuària ho autoritzi."}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
    print("%d SEQ → %s; Dades3: %d fitxers canviats" % (len(entries), OUT, len(canv)))
    return doc, canv


if __name__ == "__main__":
    build()
