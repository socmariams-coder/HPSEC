"""Compara seq288_abans.json i seq288_despres.json -> seq288_abans_despres.csv (encàrrec 15/12 19:50)."""
import json, csv, os, math
H = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(H, "seq288_abans.json"), encoding="utf-8"))
D = json.load(open(os.path.join(H, "seq288_despres.json"), encoding="utf-8"))
def flat(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, "%s.%s" % (pre, k) if pre else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from flat(v, "%s[%d]" % (pre, i))
    else:
        yield pre, x
def eq(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b
out = []
diffs = {}
for s in sorted(k for k in set(A) | set(D) if not k.startswith("_")):
    a, d = A.get(s, {}), D.get(s, {})
    pos_igual = a.get("pos") == d.get("pos")
    out.append(["situades", s, "", a.get("n_situades"), d.get("n_situades"), a.get("n_inj"), d.get("n_inj"),
                a.get("data_instr"), d.get("data_instr"), "igual" if pos_igual else "DIFERENT", a.get("error", "") or d.get("error", "")])
    if "rows" in a or "rows" in d:
        fa, fd = dict(flat({"rows": a.get("rows"), "khp": a.get("khp")})), dict(flat({"rows": d.get("rows"), "khp": d.get("khp")}))
        nd = 0
        for k in sorted(set(fa) | set(fd)):
            if not eq(fa.get(k), fd.get(k)):
                nd += 1
                out.append(["valor_diferent", s, k, fa.get(k), fd.get(k), "", "", "", "", "", ""])
        diffs[s] = (len(set(fa) | set(fd)), nd)
        for k in sorted(fd):
            if k.startswith("khp") or ("ppm" in k and not k.endswith("]") and ".ppm_frac." not in k):
                out.append(["valor", s, k, fa.get(k), fd.get(k), "", "", "", "", "", ""])
with open(os.path.join(H, "seq288_abans_despres.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["tipus", "seq", "camp", "abans", "despres", "n_inj_abans", "n_inj_despres",
                "data_instr_abans", "data_instr_despres", "posicions", "error"])
    w.writerows(out)
for r in out:
    if r[0] == "situades" and (r[3] != r[4] or r[9] != "igual" or r[7] != r[8] or r[10]): print(r)
print("valors (total, diferents):", diffs)
