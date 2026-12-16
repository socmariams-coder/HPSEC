"""Encàrrec 15/12 19:50, B1: quantes SEQ de Dades3 tenen el full 1-HPLC-SEQ amb A-F buides i
les dades a les columnes '.1' (G-L). Només lectura. Sortida: _verificacio/seq288_patro_full.csv"""
import os, glob, csv, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from hpsec_import import _autofix_shifted_columns
D3 = r"C:\Users\maria\Proyectos\Dades3"
rows = []
for seq in sorted(glob.glob(os.path.join(D3, "*SEQ*"))):
    if not os.path.isdir(seq):
        continue
    mfs = [f for f in glob.glob(os.path.join(seq, "*MasterFile*.xlsx")) if not os.path.basename(f).startswith("~$")]
    if not mfs:
        rows.append((os.path.basename(seq), "", "sense MasterFile", "", "")); continue
    for mf in mfs:
        try:
            with pd.ExcelFile(mf, engine="openpyxl") as xl:
                sn = next((s for s in xl.sheet_names if "hplc" in s.lower() and "seq" in s.lower()), None)
                if sn is None:
                    rows.append((os.path.basename(seq), os.path.basename(mf), "sense full HPLC-SEQ", "", "")); continue
                df = pd.read_excel(xl, sheet_name=sn, header=0, engine="openpyxl")
        except Exception as e:
            rows.append((os.path.basename(seq), os.path.basename(mf), "error: %s" % type(e).__name__, "", "")); continue
        _, fixed = _autofix_shifted_columns(df)
        dup = [str(c) for c in df.columns if str(c).endswith(".1")]
        rows.append((os.path.basename(seq), os.path.basename(mf), "DESPLACAT" if fixed else "ok", len(df), ";".join(dup)))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seq288_patro_full.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["seq", "masterfile", "estat", "files", "columnes_.1"]); w.writerows(rows)
from collections import Counter
print(Counter(r[2] if not r[2].startswith("error") else "error" for r in rows))
for r in rows:
    if r[2] != "ok": print(r)
