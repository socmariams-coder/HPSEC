"""Correcció manual local del DOC. No resol automàticament cap alerta."""
from copy import deepcopy
from datetime import datetime
import numpy as np
from scipy.signal import find_peaks
from hpsec_temporal import issues, limits
from hpsec_native import source, areas as native_areas


def valley_evidence(rep):
    """Profunditat global del detector i contrast amb els dos màxims veïns."""
    top = rep.get("irregular_top_direct_info") or {}
    y = np.asarray(top.get("y_top", []))
    t = np.asarray(top.get("t_top", []))
    if not len(y) or len(t)!=len(y):
        return []
    peaks = find_peaks(y, distance=2)[0]
    rows = []
    for v,d in zip(top.get("valleys", []),top.get("valley_depths", [])):
        left,right = peaks[peaks<v],peaks[peaks>v]
        if len(left) and len(right) and max(y)>y[v]:
            smaller = min(y[left[-1]],y[right[0]])
            rows.append((float(t[v]),float(d),float(d*(smaller-y[v])/(max(y)-y[v]))))
    return rows


def flank_applied(rep):
    return bool((rep.get("repair_backup") or {}).get("flank"))


def preview(rep, left, right, mode, *, smooth=False, second=None):
    if issues(rep):
        raise ValueError("Revisa el rellotge de la rèplica.")
    if rep.get("timeout_composition") or rep.get("y_doc_net_original") is not None:
        raise ValueError("Desfés primer la composició o la reparació anterior.")
    if rep.get("is_uib_only") or rep.get("direct_estimated_from_uib"):
        raise ValueError("Cal una traça DOC Direct mesurada.")
    # Fer servir els mateixos punts de la rèplica que modifica l'editor.
    t,y = source(rep)
    seconds=t*60
    gap=limits()["gap_factor"]*np.median(np.diff(seconds))
    if not (t[0]<=left<right<=t[-1]):
        raise ValueError("Marca dos extrems ordenats dins la traça.")
    i,j = [int(np.argmin(abs(t-v))) for v in (left,right)]
    if j-i<2:
        raise ValueError("Cal almenys un punt interior.")
    a,b = float(t[i]),float(t[j])
    invalid = [(seconds[k]/60,seconds[k+1]/60) for k in np.flatnonzero(np.diff(seconds)>gap)]
    for event in (rep.get("timeout_info") or {}).get("timeouts",[]):
        for prefix in ("t","affected"):
            lo,hi = (event.get(f"{prefix}_{edge}_min") for edge in ("start","end"))
            if lo is not None and hi is not None:
                invalid.append((lo,hi))
    support = [i,j]
    if smooth:
        if i==0 or j+1>=len(t):
            raise ValueError("Cal un punt exterior mesurat a cada costat.")
        support = [i-1,i,j,j+1]
    lo_t,hi_t = t[support[0]],t[support[-1]]
    if any(lo < hi_t and hi > lo_t for lo,hi in invalid):
        raise ValueError("El tram o el suport creua un buit o una recàrrega.")
    result = y.copy()
    if smooth:
        from scipy.interpolate import PchipInterpolator
        # Només punts sans. La interpolació conserva la monotonia entre ancores.
        result[i+1:j] = PchipInterpolator(t[support],y[support])(t[i+1:j])
    else:
        result[i+1:j] = np.interp(t[i+1:j], [a,b], [y[i],y[j]])
    extra = None
    if second is not None:
        other,_,extra = preview(rep,*second,mode,smooth=smooth)
        u,v = extra["support_indices"][0],extra["support_indices"][-1]
        if not (v<support[0] or u>support[-1]):
            raise ValueError("Tria dos trams separats amb punts de suport independents.")
        result[u:v+1] = other[u:v+1]
    if np.array_equal(result,y):
        raise ValueError("La selecció no modifica el senyal.")
    def areas(values):
        return native_areas(rep,t,values,mode)
    original, edited = areas(y),areas(result)
    if not np.isfinite(edited["total"]) or edited["total"]<=0:
        raise ValueError("Àrea DOC no vàlida.")
    geometry = dict(method="flank_pchip" if smooth else "flank_linear",mode="manual",
                    support_indices=support,support=[[float(t[k]),float(y[k])] for k in support],
                    anchor_left=[a,float(y[i])],
                    anchor_right=[b,float(y[j])],points=j-i-1,
                    area_before=original["total"],area_after=edited["total"])
    if extra:
        geometry["second"] = {k:v for k,v in extra.items() if not k.startswith("area_")}
        geometry["points"] += extra["points"]
    return result,edited,geometry


def edit(group, key, mode, anchors=None, reason="", *, smooth=False, second=None):
    if group.get("sample_type")!="SAMPLE" or any(
            r.get("timeout_composition") for r in group["replicas"].values()):
        raise ValueError("Cal una mostra sense composició activa.")
    original = group["replicas"][key]
    candidate = dict(group,replicas=dict(group["replicas"]),repair_history=list(group.get("repair_history") or []))
    candidate["replicas"][key] = deepcopy(original)
    info = _apply(candidate,key,mode,anchors,reason,smooth,second)
    original.update(candidate["replicas"][key])
    if anchors is None:
        original.pop("y_doc_net_original",None)
    candidate["replicas"][key] = original
    group.update(candidate)
    return info


def _apply(group,key,mode,anchors,reason,smooth,second):
    rep = group["replicas"][key]
    if anchors is None:
        if not flank_applied(rep):
            raise ValueError("No hi ha reparació de flanc.")
        backup = rep["repair_backup"].pop("flank")
        rep["y_doc_net"] = rep.pop("y_doc_net_original")
        rep["areas"]["DOC"] = backup["areas"]
        rep["provenance"]["repair"]["direct"] = backup["provenance"]
        for a in rep.get("anomalies", []):
            if isinstance(a,dict) and a.pop("by_flank_edit", False):
                a["repaired"] = False
        info = dict(method="undo_flank")
    else:
        if not reason.strip():
            raise ValueError("Indica el motiu de la correcció.")
        result,areas,info = preview(rep,*anchors,mode,smooth=smooth,second=second)
        info["reason"] = reason.strip()
        prov = rep["provenance"].setdefault("repair",{})
        rep.setdefault("repair_backup",{})["flank"] = dict(native_doc=True,
            areas=deepcopy(rep["areas"]["DOC"]),provenance=deepcopy(prov.get("direct",{})))
        rep["y_doc_net_original"] = np.asarray(rep["y_doc_net"]).tolist()
        rep["y_doc_net"] = result.tolist()
        rep["areas"]["DOC"] = areas
        prov["direct"] = dict(applied=True,geometry=info)
        for a in rep.get("anomalies", []):
            if not isinstance(a,dict) or a.get("code")!="DOC_FLANK" or a.get("repaired") or a.get("dismissed"):
                continue
            d = a.get("details") or {}
            spans = [anchors] + ([second] if second else [])
            if all(x is not None and any(lo <= x <= hi for lo,hi in spans)
                   for x in (d.get("left_min"), d.get("right_min"))):
                a.update(repaired=True, by_flank_edit=True)
    group.setdefault("repair_history",[]).append(dict(replica=key,signal="direct",
        repair_info=info,timestamp=datetime.now().astimezone().isoformat()))
    refresh_comparison(group,mode)
    return info


def refresh_comparison(group,mode):
    from hpsec_analyze import compare_replicas
    from itertools import combinations
    reps = group["replicas"]
    group["repaired"] = any(flank_applied(r) or r.get("irregular_top_direct_repaired")
                            or r.get("irregular_top_uib_repaired") for r in reps.values())
    pairs = {(a,b):compare_replicas(reps[a],reps[b],mode=mode)
             for a,b in combinations(sorted(reps),2)}
    group["comparison"] = next(iter(pairs.values()),None)
    if len(pairs)>1:
        group["pairwise_comparisons"] = pairs
    group["quantification"] = None
