"""Adaptador de lectura i edició de la revisió DOC. Cap fórmula analítica pròpia."""
from copy import deepcopy
from datetime import datetime
from hpsec_results import resolve_signal, choose_doc, stale
from hpsec_review import queue, Task
from hpsec_workflow import same_sequence, persist_analysis

ORIGIN = {"mean":"Mitjana","composed":"Composta","pending":"Pendent",
          "excluded":"Exclosa","control":"Patró","single":"Individual"}
STAGES = {"verify":"Verificar","analyze":"Editor","quantify":"Quantificar"}


def check(data,path):
    from hpsec_version import is_analysis_stale
    if not data or not data.get("samples_grouped"):
        raise ValueError("Primer cal analitzar la seqüència.")
    if not same_sequence(data.get("seq_path"),path):
        raise ValueError("Obre de nou la seqüència activa.")
    if is_analysis_stale(data.get("analysis_engine_version")):
        raise ValueError("L’anàlisi correspon a una altra versió. Cal tornar a analitzar.")


def snapshot(data,path):
    check(data,path)
    invalid = data.get("quantification_pending") or stale(data,path)
    if invalid:
        return dict(data,quantification_pending=True,curve_context=None,
                    samples_grouped={n:dict(g,quantification=None) for n,g in data["samples_grouped"].items()})
    return data


def tasks(data):
    pending=queue(data)
    seen={t.sample for t in pending}
    rest=[]
    for name,g in data["samples_grouped"].items():
        if name in seen:
            continue
        kind=g.get("sample_type")
        if kind in ("KHP","SAMPLE"):
            q=g.get("quantification") or {}
            rest.append(Task("verify" if kind=="KHP" else "analyze",name,q.get("signal_reason") or ""))
    return pending,rest


def candidate(data,name,choice):
    group=deepcopy(data["samples_grouped"][name])
    if group.get("sample_type")!="SAMPLE":
        raise ValueError("Cal seleccionar una mostra.")
    choose_doc(group,choice)
    return group,resolve_signal(group,data["method"])


def commit(data,path,name,choice,reason):
    """No publicar cap canvi en memòria fins a confirmar l'escriptura atòmica."""
    check(data,path)
    if data.get("is_sibling_merge"):
        raise ValueError("Desa la decisió a la seqüència d’origen.")
    if not reason.strip():
        raise ValueError("Indica el motiu de la decisió.")
    group,plan=candidate(data,name,choice)
    if choice not in ("auto","none") and plan["decision"]=="pending":
        raise ValueError(plan["reason"])
    sel=group["selected"]
    prior=data["samples_grouped"][name].get("selected") or {}
    sel.setdefault("doc_history",[]).append(dict(
        previous=prior.get("doc") if prior.get("doc_manual") else "auto",
        choice=choice,reason=reason.strip(),time=datetime.now().astimezone().isoformat(timespec="seconds")))
    groups={n:dict(g,quantification=None) for n,g in data["samples_grouped"].items()}
    groups[name]=dict(group,quantification=None)
    updated=dict(data,samples_grouped=groups,needs_review=True,quantification_pending=True)
    persist_analysis(updated)
    return updated


def display_trace(rep,first):
    """Mateixos segments i mateix origen que a l'integrador. Cap pont als buits."""
    from hpsec_temporal import single_trace,display_delta,issues
    from hpsec_native import doc_axis
    if issues(rep):
        raise ValueError(" · ".join(issues(rep)))
    delta=0. if rep is first else display_delta(first,rep)
    if delta is None:
        raise ValueError("Rellotges incompatibles")
    comp=rep.get("timeout_composition")
    trace=(comp.get("trace") if isinstance(comp,dict) else single_trace(rep))
    if comp and not trace:
        raise ValueError("Composició sense segments")
    parts=trace["segments"] if trace else [dict(t_min=doc_axis(rep),doc=rep["y_doc_net"])]
    return parts,delta

