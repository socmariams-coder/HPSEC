"""Encàrrec 15/12 19:50, B2. Amb el codi d'una arrel donada, sobre còpies (_SandboxSeq):
- totes les SEQ de Dades3 amb manifest: càrrega des del manifest (com en obrir Verificar) i
  posicions t_hplc de cada injecció al continu + data d'adquisició de l'instrument;
- 287_SEQ_BP, 288_SEQ, 291_SEQ (full 1-HPLC-SEQ desplaçat): a més, calibració, anàlisi i
  quantificació des d'aquesta càrrega: àrees DOC, pic, ppm, KHP.
Ús: python _verificacio/seq288_abans_despres.py <arrel_codi> <sortida.json>"""
import os, sys, json, glob, time
root = sys.argv[1]
OUTP = os.path.abspath(sys.argv[2])
sys.path.insert(0, root); os.chdir(root)
import logging; logging.disable(logging.WARNING)
import test_robustesa_audit as T
import hpsec_import as hi, hpsec_analyze as ha
from hpsec_calibrate import calibrate_from_import, get_seq_acquisition_date
AFECT = ("287_SEQ_BP", "288_SEQ", "291_SEQ")
seqs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(T.DADES3, "*SEQ*"))
              if os.path.isdir(os.path.join(p, "CHECK", "data")))
if len(sys.argv) > 3:
    seqs = [s for s in seqs if s in sys.argv[3].split(",")]
out = {}
m0 = T._mtimes_dades3()
for s in seqs:
    t0 = time.time()
    try:
        with T._SandboxSeq(s) as seq:
            m = hi.import_from_manifest(seq, load_data=False)
            if not m or not m.get("success", True) and not m.get("samples"):
                out[s] = {"error": "sense manifest"}; continue
            if m.get("data_deferred"):
                hi.ensure_data_loaded(m)
            pos = [(x.get("sample") or x.get("name"), x.get("t_hplc"))
                   for x in (m.get("bp_alignment") or {}).get("per_injection") or []]
            d = {"n_inj": len(pos), "n_situades": sum(p[1] is not None for p in pos),
                 "pos": pos, "data_instr": hi.read_master_acquisition_start(seq)}
            if s in AFECT:
                cal = calibrate_from_import(m)
                res = ha.analyze_sequence(m, cal, do_quantify=True)
                sd = get_seq_acquisition_date(seq)
                mode = "BP" if m.get("method") == "BP" else "COLUMN"
                rows = {}
                for sn, sg in (res.get("samples_grouped") or {}).items():
                    for rk, r in (sg.get("replicas") or {}).items():
                        if not isinstance(r, dict):
                            continue
                        ar = ((r.get("areas") or {}).get("DOC") or {})
                        pi = r.get("peak_info") or {}
                        qs = (ha.quantify_sample(r, cal, mode=mode, seq_date=sd) if r.get("processed") else {}) or {}
                        rows["%s|%s" % (sn, rk)] = {
                            "areas_DOC": {k: v for k, v in ar.items() if isinstance(v, (int, float))},
                            "ppm": qs.get("concentration_ppm_direct"), "ppm_frac": qs.get("fractions"),
                            "t_pic": pi.get("t_max") or pi.get("t_peak"), "area_pic": pi.get("area")}
                k = cal.get("khp_data_direct") or {}
                d["rows"] = rows
                d["khp"] = {"conc": k.get("conc_ppm"), "area": k.get("area"), "rf": cal.get("rf"),
                            "rep": [(x.get("t_dad_max"), x.get("t_doc_max"), x.get("area")) for x in k.get("replicas") or []]}
            out[s] = d
    except Exception as e:
        out[s] = {"error": "%s: %s" % (type(e).__name__, e)}
    print(s, out[s].get("n_situades"), "/", out[s].get("n_inj"), out[s].get("error", ""), "%.0fs" % (time.time() - t0), flush=True)
m1 = T._mtimes_dades3()
out["_dades3_canviats"] = [p for p in set(m0) | set(m1) if m0.get(p) != m1.get(p)]
json.dump(out, open(OUTP, "w", encoding="utf-8"), default=str, indent=0)
print("fet", len(seqs), "canviats Dades3:", out["_dades3_canviats"])
