"""DOC Direct de mostra. Edició en temps local, integració en temps alineat."""
import numpy as np


def stamp(rep):
    return (rep.get("provenance") or {}).get("timeline") or {}


def is_native(rep):
    return bool(stamp(rep).get("native_doc") or any(
        item.get("native_doc") for item in (rep.get("repair_backup") or {}).values()
        if isinstance(item, dict)))


def source(rep, *, original=False):
    """Retorna els nusos abans de la interpolació. No inferir-los d'un senyal editat."""
    axis = stamp(rep)
    if rep.get("timeout_composition") or any(rep.get(k) for k in (
            "is_uib_only", "direct_estimated_from_uib", "recovered_from_uib")):
        raise ValueError("Cal una rèplica DOC Direct mesurada sense composició.")
    if not axis or axis.get("issues") or axis.get("origin_s") is None:
        raise ValueError("Revisa el rellotge de la rèplica abans de reparar.")
    al = (rep.get("provenance") or {}).get("alignment") or {}
    shift = axis.get("shift_s")
    if shift is None or not np.isfinite(shift):
        raise ValueError("Falta el rellotge DOC. Torna a analitzar.")
    if not shift and abs(al.get("shift_direct_min" if rep.get("is_dual") else "shift_min") or 0) > .001:
        raise ValueError("Retard DOC inconsistent. Torna a analitzar.")
    if rep.get("t_doc") is None or rep.get("y_doc_net") is None:
        raise ValueError("Falta el DOC de la rèplica.")
    t = np.asarray(rep["t_doc"],float)
    backup = rep.get("y_doc_net_original")
    values = rep["y_doc_net"]
    if original and backup is not None:
        values = backup
    if shift:
        native = rep.get("y_doc_clock")
        if native is None:
            raise ValueError("Falta el DOC net natiu. Torna a analitzar.")
        native = np.asarray(native,float)
        if native.shape!=t.shape or not np.isfinite(native).all():
            raise ValueError("DOC natiu incompatible.")
        if is_native(rep):
            if backup is None and not np.array_equal(native,values):
                raise ValueError("El senyal no correspon al DOC net natiu.")
            if original:
                values = native
        else:
            if backup is not None or not np.allclose(
                    np.interp(t*60,t*60+shift,native,left=0,right=0), values):
                raise ValueError("No es pot verificar el DOC natiu. Torna a analitzar.")
            values = native
    y = np.asarray(values,float)
    if t.ndim!=1 or t.shape!=y.shape or len(t)<2 or not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t)<=0):
        raise ValueError("Traça DOC invàlida.")
    return t,y


def projected(rep, t):
    shift = stamp(rep).get("shift_s") or 0.
    return (np.asarray(t,float)*60+shift)/60 if shift else np.asarray(t,float)


def doc_axis(rep):
    """Eix DOC per a gràfics i exportació. No moure els altres canals."""
    t = rep.get("t_doc")
    if t is not None and is_native(rep) and not rep.get("timeout_composition"):
        return projected(rep,t)
    return t


def areas(rep,t,y,mode):
    from hpsec_analyze import calcular_fraccions_temps
    times = projected(rep,t)
    if mode.upper()=="BP" and len(times)>1:
        from hpsec_temporal import limits, integrate_mean
        dt = np.diff(times)
        cuts = np.flatnonzero(dt>limits()["gap_factor"]*np.median(dt))+1
        if len(cuts):
            parts = [dict(t_min=times[i],doc=np.asarray(y)[i])
                     for i in np.split(np.arange(len(times)),cuts) if len(i)>1]
            if not parts:
                raise ValueError("Sense trams vàlids per integrar.")
            return integrate_mean(dict(segments=parts),mode)
    return calcular_fraccions_temps(times,y,mode=mode)


def segment(rep,t,y,bp):
    """No fer servir com a suport l'altre costat d'un buit o d'una recàrrega."""
    from hpsec_temporal import limits
    k = int(np.argmax(y))
    half = 3. if bp else 5.
    valid = (t>=t[k]-half)&(t<=t[k]+half)
    for event in (rep.get("timeout_info") or {}).get("timeouts",[]):
        lo,hi = event.get("t_start_min"),event.get("t_end_min")
        if lo is not None and hi is not None:
            valid &= (t<lo)|(t>hi)
    dt = np.diff(t)
    breaks = (dt>limits()["gap_factor"]*np.median(dt)) | ~valid[:-1] | ~valid[1:]
    run = np.r_[0,np.cumsum(breaks)]
    return valid & (run==run[k])


def fit(rep,t,y,bp,factor=None,left=None,right=None):
    from hpsec_core import repair_with_parabola, REPAIR_FACTOR
    mask = segment(rep,t,y,bp)
    x=t[mask]
    if len(x)<7 or (left is not None and not x[0]<=left<=x[-1]) or (
            right is not None and not x[0]<=right<=x[-1]):
        return y.copy(),{"error":"Falta suport continu per als ancoratges."},False
    fixed,info,done = repair_with_parabola(x,y[mask],force=True,
        factor=REPAIR_FACTOR if factor is None else factor,
        anchor_left_t=left,anchor_right_t=right)
    if not done or info["t_anchor_left"]>=info["t_anchor_right"]:
        return y.copy(),info,False
    out=y.copy()
    out[mask]=fixed
    return out,info,True
