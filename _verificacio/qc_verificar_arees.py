"""Àrees, posicions de pic i ppm (camí actual: import, calibració, anàlisi, quantificació) de
292, 288, 308 i 309, sobre còpies (_SandboxSeq), amb el codi d'una arrel donada.
Encàrrec 15/12/2026 (B5.1): s'executa amb el codi d'abans de la tasca B (worktree a f88d82c)
i amb l'actual, i qc_verificar_abans_despres.py compara els dos JSON.
Ús: python _verificacio/qc_verificar_arees.py <arrel_codi> <sortida.json>"""
import os, sys, json
root = sys.argv[1]
OUTP = os.path.abspath(sys.argv[2])
sys.path.insert(0, root); os.chdir(root)
import logging; logging.disable(logging.WARNING)
import test_robustesa_audit as T
import hpsec_import as hi, hpsec_analyze as ha
from hpsec_calibrate import calibrate_from_import
out = {}
m0 = T._mtimes_dades3()
for s in ("292_SEQ_CAL_BP", "288_SEQ", "308_SEQ_BP", "309_SEQ"):
    with T._SandboxSeq(s) as seq:
        imp = hi.import_sequence(seq)
        cal = calibrate_from_import(imp)
        res = ha.analyze_sequence(imp, cal, do_quantify=True)
        from hpsec_calibrate import get_seq_acquisition_date
        sd = get_seq_acquisition_date(seq)
        mode = "BP" if imp.get("method") == "BP" else "COLUMN"
        rows = {}
        for sn, sg in (res.get("samples_grouped") or {}).items():
            for rk, r in (sg.get("replicas") or {}).items():
                if not isinstance(r, dict):
                    continue
                ar = ((r.get("areas") or {}).get("DOC") or {})
                q = r.get("quantification") or r.get("quant") or {}
                pi = r.get("peak_info") or {}
                qs = (ha.quantify_sample(r, cal, mode=mode, seq_date=sd) if r.get("processed") else {}) or {}
                rows["%s|%s" % (sn, rk)] = {
                    "areas_DOC": {k: v for k, v in ar.items() if isinstance(v, (int, float))},
                    "ppm": qs.get("concentration_ppm_direct"),
                    "ppm_frac": qs.get("fractions"),
                    "t_pic": pi.get("t_max") or pi.get("t_peak"), "area_pic": pi.get("area")}
        k = cal.get("khp_data_direct") or {}
        out[s] = {"rows": rows, "khp": {"area": k.get("area"), "rf": cal.get("rf"),
                                        "t254": [x.get("t_dad_max") for x in k.get("replicas") or []]},
                  "warnings_n": len(res.get("warnings") or [])}
m1 = T._mtimes_dades3()
out["_dades3_canviats"] = [p for p in set(m0) | set(m1) if m0.get(p) != m1.get(p)]
json.dump(out, open(OUTP, "w", encoding="utf-8"), default=str, indent=0)
print("ok", {s: len(v["rows"]) for s, v in out.items() if not s.startswith("_")})
