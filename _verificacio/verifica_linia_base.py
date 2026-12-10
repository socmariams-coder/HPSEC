"""Comprovacions de línia base DOC per injecció, sobre CÒPIES temporals de les SEQ.

Ús:  python _verificacio/verifica_linia_base.py [SEQ ...]
Sortida: _verificacio/linia_base.csv (una fila per injecció) + resum per pantalla.
Mai escriu a Dades3: import i anàlisi sobre _SandboxSeq; guarda de mtimes al final.
"""
import os
import sys
import logging

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import test_robustesa_audit as T  # noqa: E402
import hpsec_import as hi  # noqa: E402
from hpsec_baseline_checks import baseline_checks, write_csv  # noqa: E402

SEQS = sys.argv[1:] or ["303_SEQ", "306_SEQ_CAL", "309_SEQ", "298_SEQ",
                        "292_SEQ_CAL_BP", "300_SEQ_BP", "308_SEQ_BP"]


def _q(v):
    v = [x for x in v if x is not None]
    return "—" if not v else "%.1f" % float(np.median(v))


def main():
    m0 = T._mtimes_dades3()
    rows = []
    for s in SEQS:
        try:
            with T._SandboxSeq(s) as seq:
                imp = hi.import_sequence(seq)
                r = baseline_checks(imp.get("bp_alignment"), imp.get("method", "COLUMN"), s)
        except Exception as e:  # una SEQ no ha d'aturar les altres
            print("%-16s ERROR %s" % (s, e))
            continue
        rows += r["rows"]
        rr = r["rows"]
        dl = r["delay"] or {}
        print("%-16s %-6s n=%2d delay %s (%s)  base %s  arrissat %s  cua %s  final %s  post %s  "
              "a prop %s  tram lluny %s min  avisos %d"
              % (s, rr[0]["mode"] if rr else "?", len(rr),
                 "—" if dl.get("delay_min") is None else "%.2f" % dl["delay_min"],
                 "KHP" if dl.get("measured") else "esperat",
                 _q([x["base"] for x in rr]), _q([x["ripple_p95_p5"] for x in rr]),
                 _q([x["tail_minus_base"] for x in rr]), _q([x["end_minus_base"] for x in rr]),
                 _q([x["post_minus_base"] for x in rr]),
                 _q([x["frac_near_base"] for x in rr]), _q([x["longest_far_run_min"] for x in rr]),
                 len(r["warnings"])))
        for w in r["warnings"]:
            print("      ! " + w)
    out = write_csv(rows, os.path.join(HERE, "linia_base.csv"))
    changed = [k for k, v in T._mtimes_dades3().items() if m0.get(k) != v]
    print("\nCSV: %s (%d injeccions)   Dades3 canviats: %s" % (out, len(rows), changed or "cap"))


if __name__ == "__main__":
    main()
