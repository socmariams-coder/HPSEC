"""Model de lectura de la cua. Sense Qt, accés a disc ni escriptures."""
from dataclasses import dataclass

from hpsec_results import resolve_signal
from hpsec_warnings import ANOMALY_CATALOG, classify_anomalies


def reason_text(reason):
    # Els codis es conserven al resultat i al text d'ajuda.
    import re
    reason=re.sub(r"(?i)\s*\(batman\)", "", reason)
    reason=re.sub(r"(?i)\bbatman(?=_)","IRREGULAR_TOP",reason)
    reason=re.sub(r"(?i)\bbatman\b","cim irregular",reason).replace("a Analitzar","a Revisar")
    def title(m):
        code = m.group()
        if code == "IRREGULAR_TOP_DIRECT":
            return "cim irregular del DOC Direct"
        if code == "TIMEOUT_IN_PEAK":
            return "recàrrega de xeringues durant el pic"
        return ANOMALY_CATALOG.get(code, {}).get("label", code)
    return re.sub(r"\b[A-Z]+(?:_[A-Z0-9]+)+\b", title, reason)



@dataclass(frozen=True)
class Task:
    stage: str
    sample: str
    reason: str
    advisory: bool = False


def queue(data):
    """Una decisió per mostra i una per recta, fins i tot si afecta moltes ppm."""
    groups = data.get("samples_grouped") or {}
    if not groups:
        return [Task("analyze", "", "Cal analitzar la seqüència")]
    tasks = []
    mode = (data.get("method") or data.get("mode") or "COLUMN").upper()
    pending = data.get("quantification_pending", False)
    ctx = data.get("curve_context") or {}
    ready = False
    has_control = False
    for name, group in groups.items():
        kind = group.get("sample_type", "SAMPLE")
        q = {} if pending else group.get("quantification") or {}
        if kind == "KHP":
            control = group.get("khp_control") or {}
            if control.get("decision") == "rebutjada":
                continue
            has_control |= q.get("decision") == "control"
            if q.get("decision") == "pending" or (control.get("review") and q.get("decision") != "excluded"):
                tasks.append(Task("verify", name, q.get("reason") or "Revisar el patró KHP"))
            continue
        if kind != "SAMPLE" or q.get("decision") == "excluded":
            continue
        plan = resolve_signal(group, mode)
        if plan["decision"] == "excluded":
            continue
        if plan["decision"] == "pending":
            tasks.append(Task("analyze", name, plan["reason"]))
            continue
        ready = True
        if q.get("decision") == "pending" and ctx.get("status") != "blocked":
            tasks.append(Task("quantify", name, q.get("reason") or "Revisar el càlcul"))
            continue
        notes = []
        for rk in plan["contributors"]:
            rep = group["replicas"][rk]
            for a in classify_anomalies(rep.get("anomalies") or [])["warning"]:
                if isinstance(a,dict) and a.get("code") in ("DOC_FLANK", "IRREGULAR_TOP_DIRECT"):
                    notes.append(f"R{rk} · {reason_text(a['code'])}")
        if notes:
            tasks.append(Task("analyze", name, " · ".join(notes), True))
    if ready or has_control:
        if pending or not ctx:
            tasks.append(Task("quantify", "", "Actualitzar la quantificació"))
        elif ctx.get("status") in ("review", "blocked"):
            tasks.append(Task("quantify", "", ctx["reason"]))
    return sorted(tasks, key=lambda x: (x.advisory, ("verify","analyze","quantify").index(x.stage), x.sample))

