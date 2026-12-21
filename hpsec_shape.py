"""Diagnòstic sobre lectures TOC Direct. No edita senyals ni integra àrees."""
import numpy as np
from hpsec_config import get_config
from hpsec_warnings import create_anomaly


def regime(imported):
    from hpsec_calibrate import get_regime_traceability
    day = imported.get("seq_date") or imported.get("date")
    return get_regime_traceability(day).get("regime_id")


def detect(raw, regime_id=None, bounds=None):
    """Temps en minuts locals. Nivell descriptiu, sense llindar absolut entre règims."""
    out = dict(state="unavailable", regime_id=regime_id, review=False)
    if not raw or raw.get("toc_minute_precision"):
        return out
    t = np.asarray(raw.get("t"), float)
    y = np.asarray(raw.get("y"), float)
    if (t.ndim != 1 or t.shape != y.shape or len(t) < 7 or
            not np.isfinite(t).all() or not np.isfinite(y).all()):
        return out
    c = get_config().get("toc_shape")
    dt = np.diff(t*60)
    if np.any(dt <= 0):
        return out
    valid = dt < c["gap_s"]
    for gap in (raw.get("timeout_info") or {}).get("timeouts") or []:
        a = gap.get("affected_start_min", gap.get("t_start_min"))
        b = gap.get("affected_end_min", gap.get("t_end_min"))
        if a is not None and b is not None:
            valid &= (t[1:] < a) | (t[:-1] > b)
    k = int(y.argmax())
    if bounds is not None and not bounds[0] <= t[k] <= bounds[1]:
        return dict(out, state="off_peak")
    if k < 3 or k > len(y)-4 or not valid[k-3:k+3].all():
        return dict(out, state="interrupted")
    height = y[k]-np.percentile(y, c["base_percentile"])
    q = np.diff(y)*c["step_s"]/np.where(valid, dt, 1)
    loss = (q[2:]+q[:-2])/2-q[1:-1]
    ok = valid[2:] & valid[:-2] & valid[1:-1]
    noise = 1.4826*np.median(abs(loss[ok]))
    cut = max(c["noise_multiplier"]*noise, c["height_fraction"]*height, c["floor"])
    band = c["top_fraction"]*height
    out.update(state="none", cut=float(cut), apex_min=float(t[k]))

    # Cims estrets. Amb pocs punts interiors, exigir inversió a tots dos
    # costats i suport extern complet abans d'acceptar el patró curt.
    for n in c["short_steps"]:
        for i in (k, k-n-1):
            j = i+n
            if i < 2 or j+3 >= len(y) or not valid[i-2:j+3].all():
                continue
            if min(y[i],y[j+1]) < y[k]-band:
                continue
            if min(y[i]-y[i+1],y[j+1]-y[j]) < c["valley_fraction"]*height:
                continue
            if min(loss[i-1],-loss[j-1]) < cut:
                continue
            if min(q[i-2],q[i-1],-q[j+1],-q[j+2],q[i+1],-q[j-1]) <= 0:
                continue
            a, b = (y[i]+y[i+1])/2, (y[j]+y[j+1])/2
            if abs(a-b) <= c["level_difference"]*max(a,b):
                return dict(out, state="top", review=True, short=True, level=float((a+b)/2),
                            left_min=float(t[i]), right_min=float(t[j+1]))

    def candidates(direction):
        for i in np.flatnonzero(ok & (loss*direction >= cut))+1:
            if i < 2 or i+3 >= len(y) or not valid[min(k,i-2):max(k,i+3)].all():
                continue
            if min(q[i-1]*direction, q[i+1]*direction) <= 0:
                continue
            if min(q[i-2]*direction, q[i+2]*direction) < 0:
                continue
            value = (y[i]+y[i+1])/2
            if value >= y[k]-height+band:
                yield int(i), value

    left, right = list(candidates(1)), list(candidates(-1))
    pairs = []
    for i, a in left:
        for j, b in right:
            if j-i < c["min_steps"]:
                continue
            reversal = bool(q[i] < 0 and q[j] > 0)
            lower = min(y[i], y[j+1])
            top = (lower >= y[k]-band and reversal and i <= k <= j+1
                   and lower-min(y[i+1:j+1]) >= c["valley_fraction"]*height)
            flank = i < k-2 and j >= k+2 and max(a,b) < y[k]-band
            uncertainty = (abs(y[i+1]-y[i])+abs(y[j+1]-y[j]))/2
            if (top or flank) and abs(a-b) <= max(c["level_difference"]*max(a,b), uncertainty):
                pairs.append((min(abs(loss[i-1]),abs(loss[j-1])),i,j,a,b,top,reversal))
    if not pairs:
        return dict(out, state="isolated" if left or right else "none")
    _, i, j, a, b, top, reversal = max(pairs)
    return dict(out, state="top" if top else "flank", review=reversal,
                level=float((a+b)/2), left_min=float(t[i]), right_min=float(t[j+1]))


def annotate(imported, groups):
    """Combinar evidència abans de puntuar rèpliques. Conservar els altres avisos."""
    rid = regime(imported)
    for name, reps in groups.items():
        src = imported.get("samples", {}).get(name, {}).get("replicas", {})
        for rk, rep in reps.items():
            if rep.get("sample_type") != "SAMPLE" or not rep.get("processed"):
                continue
            raw = (src.get(str(rk)) or {}).get("direct")
            stamp = (rep.get("provenance") or {}).get("timeline") or {}
            d = detect(raw if stamp and not stamp.get("issues") else None, rid)
            rep["toc_shape"] = d
        usable = [r for r in reps.values() if (r.get("toc_shape") or {}).get("state")
                  in ("none","isolated","top","flank")]
        for rep in reps.values():
            d = rep.get("toc_shape")
            if not d:
                continue
            repeated = d["review"] and len(usable)>1 and all(r["toc_shape"]["review"] and
                r["toc_shape"]["state"] == d["state"] for r in usable)
            if repeated:
                levels = [r["toc_shape"]["level"] for r in usable]
                tolerance = get_config().get("toc_shape","replica_difference")
                repeated = max(levels)-min(levels) <= tolerance*sum(levels)/len(levels)
            d["repeated"] = repeated
            rep["irregular_top_direct"] = d["state"] == "top" and d["review"]
            rep["anomalies"] = [a for a in rep.get("anomalies", [])
                if (a.get("code") if isinstance(a,dict) else a) not in ("IRREGULAR_TOP_DIRECT","DOC_FLANK")]
            if d["review"]:
                code = "IRREGULAR_TOP_DIRECT" if d["state"] == "top" else "DOC_FLANK"
                flag = create_anomaly(code, details=d)
                if not repeated:
                    flag["severity"] = "warning"
                rep["anomalies"].append(flag)
            elif rep.get("irregular_top_direct_info"):
                rep["irregular_top_false_positive"] = True

