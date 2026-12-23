"""Finestra del pic Direct en el rellotge natiu i decisió compartida de KHP."""
import numpy as np
from hpsec_temporal import limits


def peak_gaps(t, left, right, info=None):
    """Intersecció exacta amb intervals invàlids. Sense desplaçar el rellotge."""
    t = np.asarray(t, float)
    dt = np.diff(t)
    if not (0 <= left < right < len(t) and np.isfinite(t).all() and (dt > 0).all()):
        raise ValueError("Eix KHP no vàlid")
    intervals = [(float(t[k]), float(t[k+1])) for k in
                 np.flatnonzero(dt > limits()["gap_factor"] * np.median(dt))]
    for item in (info or {}).get("timeouts") or []:
        a = item.get("affected_start_min", item.get("t_start_min"))
        b = item.get("affected_end_min", item.get("t_end_min"))
        if a is not None and b is not None:
            intervals.append((float(a),float(b)))
    merged = []
    for a,b in sorted(intervals):
        a,b = max(a,float(t[left])),min(b,float(t[right]))
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b,merged[-1][1])
        else:
            merged.append([a,b])
    return merged


def clock_targets(imported):
    """Projectar el màxim del continu al rellotge original de cada injecció KHP."""
    import hpsec_continuum as co
    clock = ((imported.get("bp_alignment") or {}).get("toc_continuous") or {}).get("t")
    if clock is None or not len(clock):
        return {}
    found = {}
    for measurement in co.measure_sequence_delays(imported).get("replicas",[]):
        name, rk = measurement["sample"], measurement["replica"]
        direct = imported["samples"][name]["replicas"][rk].get("direct") or {}
        first = direct.get("row_start")
        t = direct.get("t")
        if first is None or t is None or not len(t) or not 0 <= int(first)-8 < len(clock):
            continue
        pk = measurement.get("doc_peak_clock")
        k = measurement.get("k254") or {}
        if pk is not None and k.get("found"):
            found[name,rk] = dict(target=float(pk-clock[int(first)-8]+t[0]),
                                   tolerance=co._cfg()["khp_doc_peak_tol_min"],dad=float(k["t_peak"]))
        elif k and not k.get("found"):
            found[name,rk] = dict(missing=measurement["reason_doc"])
    return found


def evidence(rep):
    peak = rep["peak_info"]
    return dict(name=rep["name"], local_khp=rep.get("local_khp"), replica=str(rep["replica_num"]),
                start=peak["t_start"], end=peak["t_end"], maximum=peak.get("t_max"),
                anchor=rep.get("anchor"), shift_sec=rep.get("shift_sec"),
                gaps=rep.get("peak_gaps", []), repaired=bool(
                    rep.get("manual_repair") or rep.get("irregular_top_repaired")),
                area=None if rep.get("peak_gaps") or rep.get("anchor_invalid") else rep["area"],
                anomalies=[a["code"] for a in rep.get("calibration_anomalies", []) if isinstance(a,dict)])


def controls(entries):
    """Mateixa selecció de Verificar. Cap aproximació pel nom o per l'àrea total."""
    by_name = {}
    for entry in entries:
        peaks = entry.get("direct_peaks") or []
        names = {p["name"] for p in peaks}
        if len(names) != 1:
            continue
        name = names.pop()
        selected = [str(n) for n in entry["selection"]["selected_replicas"]]
        chosen = [p for p in peaks if p["replica"] in selected]
        valid = (entry.get("decision") not in ("pendent","rebutjada") and selected and len(chosen)==len(selected) and all(p["area"] for p in chosen)
                 and entry.get("valid_for_calibration") and entry.get("is_active")
                 and not entry.get("is_outlier") and not entry.get("peak_blocked"))
        area = entry.get("area") if valid else None
        by_name.setdefault(name, []).append(dict(cal_id=entry["cal_id"], peaks=peaks,
            contributors=selected if valid else [], peak_area=area, volume_uL=entry.get("volume_uL"),
            nominal_ppm=entry.get("conc_ppm"), decision=entry.get("decision"),
            review=not valid or entry.get("decision") in ("pendent","rebutjada")))
    return {name:items[0] for name,items in by_name.items() if len(items)==1}


def control_result(group, ctx, skip):
    item = group.get("khp_control") or {}
    pending = item.get("review",True)
    reason = "Control KHP · pic Direct de Verificar"
    if pending:
        reason = "KHP pendent · revisa la selecció a Verificar"
    q = dict(decision="excluded" if skip else "pending" if pending else "control",
             valid=False, concentration_ppm_direct=None, concentration_ppm=None,
             reason=reason, signal_reason=reason, curve=ctx, regime_id=ctx["regime_id"],
             contributors=item.get("contributors",[]), khp_control=item, per_replica={},
             doc_areas={}, fractions={}, selected_replica=None, excluded_replicas={},
             statistics={"direct":dict(n=0,mean=None,sd=None,rsd_pct=None)})
    from hpsec_results import source_control
    if not pending and not skip and source_control(ctx):
        q["reason"]=q["signal_reason"]="Origen de la recta. Sense recuperació independent."
        return q
    if not pending and not skip and ctx["status"] in ("applicable","retrospective"):
        from hpsec_core import area_to_ppm
        if item["nominal_ppm"] and item["volume_uL"]:
            q["recovery_pct"] = 100 * area_to_ppm(item["peak_area"],ctx["rf"],
                item["volume_uL"],intercept=ctx["intercept"]) / item["nominal_ppm"]
    return q
