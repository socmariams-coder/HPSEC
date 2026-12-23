"""Comparació descriptiva dels patrons Direct. No escriu ni aprova resultats."""
from collections import Counter
from datetime import date
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import numpy as np

from hpsec_incidents import holds

INDEX = "KHP_Comparison.json"
KEYS = ("background", "retention", "width", "height", "ratio", "recovery")


def number(v):
    return isinstance(v, (float, int)) and isfinite(v)


def positive(v):
    return number(v) and v > 0


def backgrounds(entry, alignment):
    """Mediana crua per rèplica. En BP es pren el flanc previ del pic local."""
    from hpsec_config import get_config
    cfg = get_config()
    rules = cfg.get("khp_local")
    clock = (alignment or {}).get("toc_continuous") or {}
    if clock.get("t") is None or clock.get("y") is None:
        return {}
    times = np.asarray(clock["t"], float)
    values = np.asarray(clock["y"], float)
    if times.ndim != 1 or times.shape != values.shape or not len(times):
        return {}
    starts = {p["inj_idx"]: p.get("t_hplc") for p in alignment.get("per_injection", [])
              if "inj_idx" in p}
    before, after = rules["timeout_margin"]
    intervals = np.diff(times)
    gaps = np.flatnonzero(intervals * 60 > cfg.get("toc_shape", "gap_s"))
    out = {}
    for p in entry.get("direct_peaks") or []:
        m = p.get("local_khp") or {}
        doc = m.get("doc") or {}
        start = starts.get(m.get("line"))
        if m.get("blocked") or not all(number(v) for v in (start, m.get("origin_s"), doc.get("maximum"))):
            continue
        if entry["mode"] == "COLUMN":
            a, b = [doc["maximum"]+x for x in rules["history_background_min"]]
        elif entry["mode"] == "BP" and positive(doc.get("flank")) and number(doc.get("start")):
            a, b = doc["start"]-doc["flank"], doc["start"]
        else:
            continue
        t = times - (start + m["origin_s"]/60)
        if (a < 0 or t[0] > a or t[-1] < b or
                np.any((t[gaps]-before < b) & (t[gaps+1]+after > a))):
            continue
        ix = np.flatnonzero((t > a) & (t < b))
        if (len(ix) >= 2 and np.isfinite(values[ix]).all()
                and np.all(intervals[ix[0]:ix[-1]] > 0)):
            out[str(p["replica"])] = float(np.median(values[ix]))
    return out


def day(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


def regime(when, ref):
    if not when:
        return None
    ids = [r.get("regime_id") for r in ref.get("regimes", [])
           if r.get("start_date") and r["start_date"] <= when
           and (not r.get("end_date") or when <= r["end_date"])]
    return ids[0] if len(ids) == 1 else None


def point(e, extra=None):
    """No fer mitjanes parcials ni reutilitzar l'àrea del cromatograma sencer."""
    chosen = [str(n) for n in (e.get("selection") or {}).get("selected_replicas") or []]
    peaks = {str(p.get("replica")): p.get("local_khp") or {} for p in e.get("direct_peaks") or []}
    reps = {str(r.get("replica_num")): r for r in e.get("replicas_info") or []}
    if not chosen or len(set(chosen)) != len(chosen) or not all(k in peaks for k in chosen):
        return None
    if any(peaks[k].get("blocked") for k in chosen) or e.get("peak_blocked"):
        return None
    def avg(vals):
        return mean(vals) if all(positive(v) for v in vals) else None
    bg = e.get("khp_background") or extra or {}
    levels = [bg.get(k) for k in chosen]
    uv = [(peaks[k].get("uv") or {}) for k in chosen]
    docs = [(peaks[k].get("doc") or {}) for k in chosen]
    area = avg([p.get("area") for p in docs])
    optical = avg([p.get("area") for p in uv])
    if not area or not positive(e.get("area")) or not isclose(area, e["area"]):
        return None
    width = avg([reps.get(k, {}).get("fwhm_doc") for k in chosen])
    height = avg([p.get("height") for p in docs])
    sources = {peaks[k].get("dad_source") for k in chosen}
    source = next(iter(sources)) if len(sources) == 1 else None
    return dict(seq=e.get("seq_name"), date=day(e.get("seq_date")), mode=e.get("mode"),
                ppm=e.get("conc_ppm"), volume=e.get("volume_uL"), replicas=chosen,
                source=source, area=area,
                background=mean(levels) if all(number(v) for v in levels) else None,
                retention=avg([p.get("maximum") for p in uv]),
                width=60*width if width else None,
                height=height/optical if optical and height else None,
                ratio=area/optical if optical else None, recovery=None)


def usable(e):
    return (e.get("decision") in ("auto","acceptada") and e.get("valid_for_calibration")
            and e.get("is_active") and not e.get("is_outlier") and not e.get("peak_blocked")
            and e.get("doc_source","direct") == "direct")


def history(path):
    """Les verificacions noves i les exclusions prevalen sobre l'estudi de suport."""
    import hpsec_calibrate as hc
    live = hc.load_khp_history(path)
    seen = set()
    points = []
    for e in live:
        name = e.get("seq_name")
        if not name:
            continue
        if e.get("direct_peaks") or e.get("decision") or e.get("manual_override") or not usable_legacy(e):
            seen.add((name.casefold(), e.get("mode"), e.get("conc_ppm")))
        if usable(e):
            p = point(e)
            if p:
                points.append(p)
    folder = hc.get_registry_folder(path)
    file = Path(folder)/INDEX if folder else None
    warning = ""
    if file and file.is_file():
        try:
            index = json.loads(file.read_text(encoding="utf-8-sig"))
            if index.get("version") != 1:
                raise ValueError()
            supplement = []
            for p in index["points"]:
                if (not positive(p["volume"]) or not positive(p["ppm"]) or
                        p["mode"] not in ("COLUMN", "BP") or not day(p["date"])):
                    raise ValueError()
                if (p["seq"].casefold(),p["mode"],p["ppm"]) not in seen:
                    supplement.append(dict(p, study=True))
            points.extend(supplement)
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            warning = "No s’ha pogut llegir la referència de l’estudi."
    return points, warning


def usable_legacy(e):
    return e.get("is_active", True) and e.get("valid_for_calibration", True) and not e.get("is_outlier")


def comparison(entry, qc, current, previous, ref):
    from hpsec_results import curve_context
    from hpsec_core import area_to_ppm
    ctx = qc.get("curve") or {}
    when = day(ctx.get("acquired") or entry.get("seq_date"))
    rid = regime(when, ref)
    name = entry.get("seq_name") or ""
    current = dict(current, recovery=None) if current else None
    result = dict(current=current, regime=rid, date=when, rows=[], other=[], stats={}, reason="")
    if not rid or ctx.get("regime_id", rid) != rid:
        result["reason"] = "Sense un règim únic assignat a la data d’adquisició."
        return result
    if not current:
        result["reason"] = "Cal una selecció de rèpliques amb pic Direct vàlid."
        return result
    if not positive(current["ppm"]) or not positive(current["volume"]):
        result["reason"] = "Falten la concentració o el volum del patró."
        return result
    valid_curve = (usable(entry) and ctx.get("status") in ("applicable","retrospective")
                   and ctx.get("id") and not holds(ref,name))
    if valid_curve:
        current["recovery"] = qc.get("recovery_pct")
    if current["source"] in (None, "", "sense identificar"):
        result["reason"] = "Cal identificar una font A254 comuna."
        return result
    def key(p):
        return p["seq"].casefold(), p["ppm"], p["volume"], p["mode"]
    counts = Counter(key(p) for p in previous)
    for p in previous:
        dt = day(p.get("date"))
        if (not dt or dt >= when or regime(dt,ref) != rid or p["seq"].casefold()==name.casefold()
                or p["mode"] != current["mode"] or p["volume"] != current["volume"]
                or p.get("source") != current["source"] or not positive(p["ppm"])
                or holds(ref,p["seq"]) or counts[key(p)] != 1):
            continue
        row = dict(p, recovery=None)
        if p["ppm"] != current["ppm"]:
            result["other"].append(row)
            continue
        if valid_curve and positive(p.get("area")):
            old = curve_context(p["seq"],p["mode"],dt,recorded=True,reference=ref)
            if (old["status"]=="applicable" and old.get("id")==ctx["id"]
                    and p["seq"].casefold() not in {n.casefold() for n in old.get("sources", [])}):
                row["recovery"] = 100*area_to_ppm(p["area"],old["rf"],p["volume"],
                                                 intercept=old["intercept"])/p["ppm"]
        result["rows"].append(row)
    for group in ("rows","other"):
        result[group].sort(key=lambda p:(p["date"],p["ppm"]))
    for k in KEYS:
        values = [p[k] for p in result["rows"] if number(p.get(k))]
        if values:
            result["stats"][k] = (median(values),min(values),max(values),len(values))
    if not result["rows"]:
        result["reason"] = "Cap seqüència anterior comparable a aquesta concentració."
    return result



def read_comparisons(path, entries, checks, alignment):
    import hpsec_calibrate as hc
    previous, warning = history(path)
    ref = hc.load_calibration_reference() or {}
    results = []
    for e,qc in zip(entries,checks):
        extra = None if e.get("khp_background") else backgrounds(e,alignment)
        row = comparison(e,qc,point(e,extra),previous,ref)
        row["warning"] = warning
        ctx = qc.get("curve") or {}
        from hpsec_results import source_control
        if source_control(ctx):
            note = "Origen de la recta. Sense recuperació independent."
        elif number((row["current"] or {}).get("recovery")):
            note = "Recuperació amb "+str(ctx["id"])+". Només es comparen controls amb aquesta recta aplicable."
            if e["seq_name"] in ctx.get("sources", []):
                note += " El patró forma part de la recta."
        else:
            note = "Sense recuperació. "+(ctx.get("reason","Sense recta aplicable.") if usable(e)
                                          else "Cal una selecció vàlida del patró.")
        row["curve_note"] = note
        results.append(row)
    return results
