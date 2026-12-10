"""
Comprovacions de línia base del DOC Direct per injecció (només lectura).

La línia base de cada injecció és el TRAM PREVI: la mediana del DOC entre
-2 i 0 min respecte a la injecció, igual a COLUMN i a BP. Sobre aquesta
referència es calculen tres comprovacions, cadascuna amb avís:

  1. Blancs: tram seguit més llarg amb el DOC lluny de la línia base.
  2. Totes les injeccions: nivell al final de la injecció vs línia base.
  3. Totes les injeccions: tram previ vs línia base posterior (finestra
     sense pic just després de la injecció).

Fonts: 2-TOC (DOC Direct, rellotge del TOC), 1-HPLC-SEQ (hora de cada
injecció) i el delay per hores del 0-INFO (B12, o hores HPLC/TOC + flush).
La fila "Net delay (Suite)" s'ignora. No s'escriu res al MasterFile.

Ús:
    python hpsec_baseline_checks.py <MasterFile.xlsx> [...] --out _verificacio
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BaselineCheckParams:
    """Paràmetres de les comprovacions (minuts relatius a la injecció, ppb)."""
    pre_window: tuple = (-2.0, 0.0)     # tram previ = línia base
    post_window: tuple = (2.0, 8.0)     # línia base posterior (check 3)
    end_window_min: float = 3.0         # últims N min abans de la injecció següent
    # Tolerància "lluny de la línia base":
    #   tol = max(tol_abs_ppb, tol_rel * |base|, k_noise * soroll_tram_previ)
    # Relativa a la base: el guany del DOC canvia ×13-20 entre règims (298 a
    # 32 ppb, 303/309 a ~600), i un llindar absolut no serveix per a tots dos.
    # 5 %: 309 (cabal constant) 77 % del temps a prop de la base; 303/306/298
    # 28-38 % (escaló). Mesurat al desembre 2026.
    tol_abs_ppb: float = 2.0
    tol_rel: float = 0.05
    k_noise: float = 4.0
    # Llindars d'avís
    blank_run_max_min: float = 10.0     # check 1
    end_delta_max_ppb: float | None = None   # check 2 (None = tol de la injecció)
    prepost_delta_max_ppb: float | None = None  # check 3 (None = tol)


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------

def _delay_per_hores(info: dict, default_flush: float = 3.637):
    """Delay HPLC→TOC per hores: B12 'Net delay (min)' o hores + flush.

    Retorna (delay_min, font). Ignora 'Net delay (Suite)'."""
    def _num(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if np.isfinite(f) else None

    def _to_min(t):
        if hasattr(t, "hour"):
            return t.hour * 60 + t.minute + t.second / 60
        p = str(t).split(":")
        return int(p[0]) * 60 + int(p[1]) + (int(p[2]) / 60 if len(p) > 2 else 0)

    keys = {str(k).strip().lower(): v for k, v in info.items()}
    d = _num(keys.get("net delay (min)"))
    if d is not None:
        return d, "B12"
    flush = _num(keys.get("flush time (min)")) or default_flush
    h_hplc, h_toc = keys.get("hora hplc"), keys.get("hora toc")
    if h_hplc is not None and h_toc is not None:
        try:
            return flush - (_to_min(h_hplc) - _to_min(h_toc)), "hores+flush"
        except Exception:
            pass
    return None, "sense delay"


def load_sequence(mf_path: str) -> dict:
    """Llegeix injeccions i DOC Direct d'un MasterFile (només lectura)."""
    with pd.ExcelFile(mf_path, engine="openpyxl") as xl:
        info_df = pd.read_excel(xl, sheet_name="0-INFO", header=None)
        seq = pd.read_excel(xl, sheet_name="1-HPLC-SEQ")
        toc = pd.read_excel(xl, sheet_name="2-TOC", header=6)

    info = {}
    for _, r in info_df.iterrows():
        if pd.notna(r.iloc[0]):
            info[str(r.iloc[0]).strip()] = r.iloc[1] if len(r) > 1 else None

    delay, font = _delay_per_hores(info)
    if delay is None:
        raise ValueError(f"{os.path.basename(mf_path)}: sense delay per hores")

    date_col = next(c for c in seq.columns
                    if "acquired date" in str(c).lower()
                    or ("injection" in str(c).lower() and "date" in str(c).lower()))
    name_col = next(c for c in seq.columns
                    if "sample" in str(c).lower() and "name" in str(c).lower())
    rep_col = next((c for c in seq.columns if str(c).strip().lower() == "inj#"), None)

    inj = seq[[name_col, date_col] + ([rep_col] if rep_col else [])].copy()
    inj = inj[inj[date_col].notna()]
    inj["t_inj"] = pd.to_datetime(inj[date_col], errors="coerce")
    inj = inj[inj["t_inj"].notna()].drop_duplicates("t_inj").sort_values("t_inj")
    inj = inj.reset_index(drop=True)
    inj["sample"] = inj[name_col].astype(str).str.strip()
    inj["rep"] = inj[rep_col].astype("Int64") if rep_col else pd.NA

    tcol = next(c for c in toc.columns
                if "date" in str(c).lower() and "start" in str(c).lower())
    vcol = next(c for c in toc.columns if str(c).lower().startswith("toc"))
    doc = toc[[tcol, vcol]].dropna()
    doc = doc.assign(t=pd.to_datetime(doc[tcol]) - pd.Timedelta(minutes=delay),
                     doc=pd.to_numeric(doc[vcol], errors="coerce")).dropna()

    return {
        "seq": str(info.get("SEQ-ID", os.path.basename(mf_path))),
        "method": str(info.get("Method", "")),
        "delay_min": float(delay),
        "delay_font": font,
        "injections": inj[["sample", "rep", "t_inj"]],
        "doc_t": doc["t"].values.astype("datetime64[ns]"),
        "doc": doc["doc"].values.astype(float),
    }


def _is_blank(name: str) -> bool:
    try:
        from hpsec_import import is_blank_injection
        return bool(is_blank_injection(name))
    except Exception:
        n = name.upper()
        return n.startswith("MQ") or "BLANK" in n or "BLANC" in n


# ---------------------------------------------------------------------------
# Comprovacions
# ---------------------------------------------------------------------------

def _longest_run_min(t_min: np.ndarray, far: np.ndarray) -> float:
    """Durada (min) del tram seguit més llarg amb far=True."""
    best, start = 0.0, None
    for i, f in enumerate(far):
        if f and start is None:
            start = i
        if start is not None and (not f or i == len(far) - 1):
            end = i if f else i - 1
            best = max(best, float(t_min[end] - t_min[start]))
            start = None
    return best


def check_sequence(data: dict, p: BaselineCheckParams | None = None) -> pd.DataFrame:
    """Valors per injecció de les tres comprovacions."""
    p = p or BaselineCheckParams()
    inj = data["injections"]
    t_doc, doc = data["doc_t"], data["doc"]
    rows = []
    for i, r in inj.iterrows():
        t0 = np.datetime64(r["t_inj"], "ns")
        t1 = (np.datetime64(inj.loc[i + 1, "t_inj"], "ns") if i + 1 < len(inj)
              else t0 + np.timedelta64(int(_median_duration(inj) * 60e9), "ns"))
        dur = float((t1 - t0) / np.timedelta64(1, "s")) / 60.0
        t_rel = (t_doc - t0) / np.timedelta64(1, "s") / 60.0

        def win(a, b):
            m = (t_rel >= a) & (t_rel < b)
            return doc[m]

        pre = win(*p.pre_window)
        post = win(p.post_window[0], min(p.post_window[1], dur))
        end = win(dur - p.end_window_min, dur)
        inside = (t_rel >= 0) & (t_rel < dur)

        base = float(np.median(pre)) if len(pre) else np.nan
        noise = float(1.4826 * np.median(np.abs(pre - base))) if len(pre) > 2 else np.nan
        tol = np.nanmax([p.tol_abs_ppb, p.tol_rel * abs(base) if np.isfinite(base) else 0,
                         p.k_noise * noise if np.isfinite(noise) else 0])
        post_med = float(np.median(post)) if len(post) else np.nan
        end_med = float(np.median(end)) if len(end) else np.nan

        if np.isfinite(base) and inside.any():
            far = np.abs(doc[inside] - base) > tol
            run = _longest_run_min(t_rel[inside], far)
            pct_near = 100.0 * float((~far).mean())
        else:
            run, pct_near = np.nan, np.nan

        blank = _is_blank(r["sample"])
        d_end = end_med - base
        d_prepost = base - post_med
        lim_end = p.end_delta_max_ppb if p.end_delta_max_ppb is not None else tol
        lim_pp = p.prepost_delta_max_ppb if p.prepost_delta_max_ppb is not None else tol

        avisos = []
        if blank and np.isfinite(run) and run > p.blank_run_max_min:
            avisos.append("BLANC_LLUNY_BASE")
        if np.isfinite(d_end) and abs(d_end) > lim_end:
            avisos.append("FINAL_NO_TORNA")
        if np.isfinite(d_prepost) and abs(d_prepost) > lim_pp:
            avisos.append("PREVI_NE_POSTERIOR")
        if len(pre) == 0:
            avisos.append("SENSE_TRAM_PREVI")

        rows.append({
            "seq": data["seq"], "inj_idx": i + 1, "sample": r["sample"],
            "rep": r["rep"], "blanc": blank,
            "t_inj": pd.Timestamp(r["t_inj"]), "durada_min": round(dur, 2),
            "n_previ": len(pre), "base_previ_ppb": base, "soroll_previ_ppb": noise,
            "tol_ppb": tol,
            "post_ppb": post_med, "dif_previ_menys_post_ppb": d_prepost,
            "final_ppb": end_med, "dif_final_menys_base_ppb": d_end,
            "pct_temps_a_prop_base": pct_near, "tram_lluny_max_min": run,
            "avisos": ";".join(avisos),
            "delay_min": data["delay_min"], "delay_font": data["delay_font"],
        })
    return pd.DataFrame(rows)


def _median_duration(inj: pd.DataFrame) -> float:
    d = inj["t_inj"].diff().dt.total_seconds().dropna() / 60.0
    return float(d.median()) if len(d) else 60.0


def summarize(df: pd.DataFrame) -> dict:
    """Resum per seqüència (medianes i recompte d'avisos)."""
    bl = df[df["blanc"]]
    return {
        "seq": df["seq"].iloc[0], "n_inj": len(df),
        "base_mediana_ppb": df["base_previ_ppb"].median(),
        "tol_mediana_ppb": df["tol_ppb"].median(),
        "dif_previ_post_mediana": df["dif_previ_menys_post_ppb"].median(),
        "dif_final_mediana": df["dif_final_menys_base_ppb"].median(),
        "pct_a_prop_mediana": df["pct_temps_a_prop_base"].median(),
        "tram_lluny_mediana_min": df["tram_lluny_max_min"].median(),
        "blancs_tram_lluny_mediana_min": bl["tram_lluny_max_min"].median() if len(bl) else np.nan,
        "avis_blanc": int(df["avisos"].str.contains("BLANC_LLUNY_BASE").sum()),
        "avis_final": int(df["avisos"].str.contains("FINAL_NO_TORNA").sum()),
        "avis_previ_post": int(df["avisos"].str.contains("PREVI_NE_POSTERIOR").sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("masterfiles", nargs="+")
    ap.add_argument("--out", default="_verificacio")
    for f, v in asdict(BaselineCheckParams()).items():
        if not isinstance(v, tuple):
            ap.add_argument(f"--{f}", type=float, default=v)
    a = ap.parse_args(argv)
    p = BaselineCheckParams(**{k: getattr(a, k) for k in asdict(BaselineCheckParams())
                               if hasattr(a, k)})
    os.makedirs(a.out, exist_ok=True)
    summ = []
    for mf in a.masterfiles:
        data = load_sequence(mf)
        df = check_sequence(data, p)
        out = os.path.join(a.out, f"linia_base_{data['seq']}.csv")
        df.to_csv(out, index=False, sep=";", decimal=",", float_format="%.2f")
        summ.append(summarize(df))
        print(f"{data['seq']}: {len(df)} inj -> {out}")
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(a.out, "linia_base_resum.csv"), index=False, sep=";",
             decimal=",", float_format="%.2f")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
