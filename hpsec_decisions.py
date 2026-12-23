"""Diari independent de les decisions. Llegir no crea fitxers."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import getpass
import hashlib
import json
from pathlib import Path
import uuid
import os
import tempfile
from hpsec_utils import before_publish

from hpsec_utils import NumpyEncoder, _atomic_write_json


def folder(seq):
    return Path(seq) / "CHECK" / "data"


def read(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(obj):
    def canonical(v):
        if isinstance(v, dict):
            return {str(k): canonical(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [canonical(x) for x in v]
        if hasattr(v, "to_dict"):
            return canonical(v.to_dict(orient="list"))
        return v
    return hashlib.sha256(json.dumps(canonical(obj), cls=NumpyEncoder,
                                     sort_keys=True).encode()).hexdigest()


def file_hash(path):
    if not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(stage):
    """Punt de prova per simular la terminació abrupta sense capturar excepcions."""


def journal(directory, *, recover=False):
    """El canvi de fitxer de resultats és el punt de confirmació.
    Només una escriptura sota exclusió pot finalitzar la recuperació.
    """
    directory = Path(directory)
    pending = directory/".decisions.pending"
    path = directory/"user_decisions.json"
    tx = read(pending)
    doc = None
    if tx is not None:
        target = (directory/tx["file"]).resolve()
        allowed = [directory.resolve()]
        if directory.name=="data" and directory.parent.name=="CHECK":
            allowed.extend([directory.parent.resolve(),directory.parent.parent.resolve()])
        if target.parent not in allowed:
            raise ValueError("Ruta de recuperació incorrecta")
        actual = file_hash(target)
        if actual == tx["after"]:
            doc = tx["journal"]
        elif actual != tx["before"]:
            raise ValueError("No es pot recuperar la decisió. Ha canviat el fitxer de destí.")
    if doc is None:
        doc = read(path, {"schema":1,"events":[]})
    if doc.get("schema")!=1 or not isinstance(doc.get("events"),list):
        raise ValueError("Format desconegut del registre de decisions")
    if tx is not None and recover:
        if actual == tx["after"]:
            _atomic_write_json(path,doc,cls=NumpyEncoder,ensure_ascii=False)
        pending.unlink()
    return doc


def save_workbook(book,target):
    """Desar el llibre complet abans de substituir el destí."""
    dest = Path(target)
    fd,tmp = tempfile.mkstemp(dir=dest.parent,suffix=".xlsx",prefix=".pending-")
    os.close(fd)
    try:
        book.save(tmp)
        with open(tmp,"rb+") as f:
            os.fsync(f.fileno())
        hook = before_publish.get()
        if hook:
            hook(tmp,dest)
        os.replace(tmp,dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


def current(doc, kind):
    return {e["key"]: e for e in doc["events"] if e["kind"] == kind}


def record(doc, kind, key, value, source=None, author=None):
    last = current(doc, kind).get(key)
    if last and last["source"] == source and digest(last["value"]) == digest(value):
        return
    from hpsec_version import SUITE_VERSION
    doc["events"].append(dict(suite_version=SUITE_VERSION, id=uuid.uuid4().hex, kind=kind, key=key,
        time=datetime.now().astimezone().isoformat(), author=author or getpass.getuser(),
        source=source, value=deepcopy(value)))


@contextmanager
def exclusive(directory):
    """El SO allibera l'exclusió també si es tanca el procés a la força."""
    if os.name == "nt":
        lock = directory/".decisions.lock"
        try:
            fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_TEMPORARY)
        except PermissionError as exc:
            raise FileExistsError("Hi ha un altre desat en curs") from exc
    else:
        import fcntl
        fd = os.open(directory,os.O_RDONLY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise FileExistsError("Hi ha un altre desat en curs") from exc
    try:
        yield
    finally:
        os.close(fd)


@contextmanager
def edit(directory,*,stage=None):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/"user_decisions.json"
    pending = directory/".decisions.pending"
    with exclusive(directory):
        doc = journal(directory,recover=True)
        size = len(doc["events"])
        def publish(writer):
            if size == len(doc["events"]):
                return writer()
            def arm(tmp,target):
                token = before_publish.set(None)
                try:
                    checkpoint("staged")
                    tx = dict(file=os.path.relpath(target,directory),before=file_hash(target),
                              after=file_hash(tmp),journal=doc)
                    _atomic_write_json(pending,tx,cls=NumpyEncoder,ensure_ascii=False)
                    checkpoint("prepared")
                finally:
                    before_publish.reset(token)
            token = before_publish.set(arm)
            try:
                result = writer()
            except Exception:
                pending.unlink(missing_ok=True)
                raise
            finally:
                before_publish.reset(token)
            checkpoint("published")
            _atomic_write_json(path,doc,cls=NumpyEncoder,ensure_ascii=False)
            checkpoint("journal")
            pending.unlink(missing_ok=True)
            return result
        yield doc,publish
        if stage or len(doc["events"])!=size:
            from hpsec_sequence_report import refresh
            refresh(directory,stage)


def pick(obj, fields):
    return {k: obj[k] for k in fields.split() if k in obj}


def signature(data, group):
    signals = {}
    for key, r in group.get("replicas", {}).items():
        signals[key] = {k: r.get(k) for k in (
            "t_doc", "y_doc_clock", "y_doc_net", "y_doc_uib_net", "df_dad",
            "inj_volume", "injection_index", "timeout_info", "timeout_info_uib")}
        # Al JSON compacte el serialitzador representa camps absents amb {}.
        for field in ("timeout_info","timeout_info_uib"):
            signals[key][field] = signals[key][field] or {}
    return digest([data.get("method"), data.get("config_fingerprint"), signals])


def decision(g):
    result = pick(g, "selected sample_valid skip_quantification exclude_from_quantification repaired repair_history")
    reps = result["replicas"] = {}
    for key, rep in g.get("replicas", {}).items():
        patch = reps[key] = dict(is_outlier=bool(rep.get("is_outlier")))
        if any(rep.get(k) for k in ("timeout_composition","irregular_top_direct_repaired",
                                    "irregular_top_uib_repaired","repair_backup")):
            patch.update(deepcopy(pick(rep, "timeout_in_peak anomalies timeout_composition "
                "y_doc_net y_doc_net_original y_doc_net_pre_composition y_doc_uib_net "
                "y_doc_uib_net_original irregular_top_direct_repaired irregular_top_uib_repaired "
                "irregular_top_direct_repair_info irregular_top_uib_repair_info repair_backup")))
            patch["repair"] = (rep.get("provenance") or {}).get("repair")
            for backup in (patch.get("repair_backup") or {}).values():
                if isinstance(backup, dict):
                    backup.pop("areas", None)
            if patch.get("timeout_composition"):
                patch["timeout_composition"]["before"].pop("areas", None)
    return result


def apply(g, value, mode):
    from hpsec_native import areas, source
    from hpsec_temporal import integrate_mean
    from hpsec_flank import refresh_comparison
    value = deepcopy(value)
    patches = value.pop("replicas")
    g.update(value)
    for key, patch in patches.items():
        rep = g["replicas"][key]
        if "repair" not in patch:
            rep.update(patch)
            continue
        repair = patch.pop("repair")
        if repair is not None:
            rep.setdefault("provenance", {})["repair"] = repair
        for name, backup in (patch.get("repair_backup") or {}).items():
            if isinstance(backup, dict):
                backup["areas"] = deepcopy(rep.get("areas_uib") if name=="uib" else rep["areas"]["DOC"])
        comp = patch.get("timeout_composition")
        if comp:
            comp["before"]["areas"] = deepcopy(rep["areas"]["DOC"])
        rep.update(patch)
        if comp:
            rep["areas"]["DOC"] = integrate_mean(comp["trace"], mode)
        elif rep.get("irregular_top_direct_repaired") or (rep.get("repair_backup") or {}).get("flank"):
            rep["areas"]["DOC"] = areas(rep, *source(rep), mode)
        if rep.get("irregular_top_uib_repaired"):
            from hpsec_analyze import calcular_fraccions_temps
            rep["areas_uib"] = calcular_fraccions_temps(rep["t_doc"],rep["y_doc_uib_net"],mode=mode)
    if any("y_doc_net" in p for p in patches.values()):
        refresh_comparison(g, mode)
        g.update(value)


def version(seq):
    if not seq:
        return None
    return (read(folder(seq)/"analysis_result.json", {}) or {}).get("analysis_revision")


def prepare(data, seq, fresh=False):
    doc = journal(folder(seq))
    saved = current(doc, "sample")
    sources = data.setdefault("_decision_sources", {})
    baseline = data["_decision_before"] = {}
    if fresh:
        data["_decision_sources"] = sources = {}
    for name, group in data.get("samples_grouped", {}).items():
        if group.get("sample_type", "SAMPLE") != "SAMPLE":
            continue
        event = saved.get(name)
        if name not in sources:
            sources[name] = signature(data, group)
        if event:
            mismatch = event["source"] != sources[name]
            if not fresh and group.get("_decision_signal"):
                mismatch |= group["_decision_signal"] != signature(data, group)
            if mismatch:
                group["decision_conflict"] = True
                sources[name] = signature(data,group)
                group["quantification"] = None
                data.update(needs_review=True, quantification_pending=True)
            elif fresh or digest(decision(group)) != digest(event["value"]):
                apply(group, event["value"], data["method"])
                group["quantification"] = None
                data["quantification_pending"] = True
        baseline[name] = digest(decision(group))
    approval = current(doc, "curve").get("approval")
    if approval:
        data["_user_approval"] = approval["value"]


def publish_analysis(path, data, compact, writer, quant=False):
    dest = Path(path)
    with edit(dest.parent,stage=3 if data.get("quantification_pending",True) else 4) as (doc, publish):
        prev = read(dest, {})
        if prev.get("analysis_revision") != data.get("analysis_revision"):
            raise ValueError("Una altra sessió ha desat canvis. Torna a obrir la seqüència.")
        if quant:
            if any(g.get("decision_conflict") and (g.get("quantification") or {}).get("valid")
                   for g in data["samples_grouped"].values()):
                raise ValueError("Revisa les decisions incompatibles abans de quantificar")
            compact = prev
            groups = compact.get("samples_grouped")
            if not groups or groups.keys() != data["samples_grouped"].keys():
                raise ValueError("Han canviat les mostres")
            for name, g in groups.items():
                source=data["samples_grouped"][name]
                g["quantification"] = source.get("quantification")
                if source.get("sample_type")=="KHP":
                    g["khp_control"]=source.get("khp_control")
            compact.update(pick(data, "quantification_version curve_context needs_review calibration_fingerprint quantification_pending"))
        else:
            before = data.get("_decision_before", {})
            sources = data.get("_decision_sources", {})
            compact["_decision_sources"] = sources
            for name, group in data.get("samples_grouped", {}).items():
                if name not in before:
                    continue
                value = decision(group)
                target = compact["samples_grouped"][name]
                if group.get("decision_conflict"):
                    target["decision_conflict"] = True
                elif digest(value) != before[name] or (prev.get("samples_grouped",{}).get(name) or {}).get("decision_conflict"):
                    record(doc, "sample", name, value, sources[name])
                if name in current(doc,"sample"):
                    target["_decision_signal"] = signature(compact, target)
            if prev:
                for key in ("user_notes","warnings_reviews","warnings_confirmed","warnings_confirmed_by"):
                    if key in prev:
                        compact[key] = prev[key]
        carry_reviews(doc,dest,compact)
        approval = (data.get("curve_context") or {}).get("approval")
        if approval:
            record(doc,"curve","approval",approval)
        compact["analysis_revision"] = uuid.uuid4().hex
        publish(lambda: writer(compact))
        data["analysis_revision"] = compact["analysis_revision"]
        if not quant:
            for name in before:
                before[name] = digest(decision(data["samples_grouped"][name]))


def project(directory, kind, key, value, writer, author=None):
    with edit(directory) as (doc,publish):
        record(doc,kind,key,value,author=author)
        return publish(writer)


def choice(seq,kind,key,default=None):
    return current(journal(folder(seq)),kind).get(key,{}).get("value",default)


def khp_key(entry):
    names = sorted({p["name"] for p in entry.get("direct_peaks") or []})
    return "|".join([entry.get("mode",""), ",".join(names) or entry.get("khp_name",""),
                     str(float(entry.get("conc_ppm") or 0)),str(float(entry.get("volume_uL") or 0))])


def khp_source(entry):
    return digest([pick(rep,"replica_num filename t_doc y_doc y_doc_repaired t_dad y_dad_254 t_start t_end")
                   for rep in entry.get("replicas_info",[])])


def khp_value(entry):
    v = pick(entry,"decision decision_by decision_date manual_override manual_override_reason "
                   "manual_override_by manual_override_date is_outlier outlier_reason")
    if (entry.get("selection") or {}).get("is_manual"):
        v["selection"] = entry["selection"]
    v["excluded"] = [rep["replica_num"] for rep in entry.get("replicas_info",[]) if rep.get("is_outlier")]
    return v


def restore_khp(seq,entry):
    event = current(journal(folder(seq)),"khp").get(khp_key(entry))
    if not event:
        return
    if event["source"] != khp_source(entry):
        entry.update(decision="pendent",is_active=False,decision_conflict=True)
        return
    v = deepcopy(event["value"])
    exclude = v.pop("excluded")
    selection = v.pop("selection",None)
    for rep in entry.get("replicas_info",[]):
        rep["is_outlier"] = rep["replica_num"] in exclude
    if selection:
        from hpsec_calibrate import _select_entry
        if not _select_entry(entry,selection["method"],selection["changed_by"])["success"]:
            entry.update(decision="pendent",is_active=False,decision_conflict=True)
            return
        entry["selection"] = selection
    entry.update(v)
    if entry.get("manual_override") is not None:
        entry["is_active"] = entry["manual_override"]
    if entry.get("is_outlier") or entry.get("peak_blocked"):
        entry["is_active"] = False


def save_khp(path,data,writer):
    path = Path(path)
    with edit(path.parent,stage=2) as (doc,publish):
        old = read(path,{})
        previous = {c.get("cal_id"): c for c in old.get("calibrations",[])}
        for entry in data["calibrations"]:
            prior = previous.get(entry.get("cal_id"))
            if prior and khp_value(prior) != khp_value(entry):
                record(doc,"khp",khp_key(entry),khp_value(entry),khp_source(entry),
                       entry.get("decision_by") or (entry.get("selection") or {}).get("changed_by"))
        carry_reviews(doc,path,data)
        return publish(writer)


def review_source(data):
    return digest(pick(data,"warnings warnings_structured orphan_files khp_warnings anomalies"))


def carry_reviews(doc,path,data):
    event = current(doc,"warnings").get(Path(path).name)
    if event:
        for key in ("warnings_confirmed","warnings_confirmed_by","warnings_reviews"):
            data.pop(key,None)
        if event["source"] == review_source(data):
            data.update(event["value"])


def save_review(path,data,**kwargs):
    path = Path(path)
    with edit(path.parent) as (doc,publish):
        disk = read(path,{})
        if path.name != "user_notes.json":
            if digest({k:v for k,v in disk.items() if not k.startswith("warnings_") and k!="user_notes"}) != digest(
                    {k:v for k,v in data.items() if not k.startswith("warnings_") and k!="user_notes"}):
                raise ValueError("Ha canviat el resultat. Torna a obrir la seqüència.")
            v = pick(data,"warnings_confirmed warnings_confirmed_by warnings_reviews")
            info = v.get("warnings_confirmed") or {}
            who = info.get("reviewer") if isinstance(info,dict) else None
            record(doc,"warnings",path.name,v,review_source(data),who or data.get("warnings_confirmed_by"))
        return publish(lambda: _atomic_write_json(path,data,**kwargs))

def change_note(directory, reviewer, *, entry=None, remove=None):
    """Llegir sota el mateix bloqueig que l'escriptura per conservar notes simultànies."""
    dest = Path(directory)/"user_notes.json"
    with edit(directory) as (doc,publish):
        saved = current(doc,"notes").get("sequence")
        notes = list(saved["value"] if saved else read(dest,{}).get("notes",[]))
        if entry:
            notes.append(entry)
        else:
            notes = [n for n in notes if (n.get("timestamp"),n.get("reviewer"))!=(remove,reviewer)]
        record(doc,"notes","sequence",notes,author=reviewer)
        publish(lambda: _atomic_write_json(dest,{"notes":notes},indent=2,ensure_ascii=False))


def history_lines(seq):
    labels = {"sample":"Mostra","khp":"Patró","files":"Fitxers","curve":"Recta",
              "anchors":"Ancoratges","delay":"Retard","notes":"Notes","warnings":"Avisos"}
    for e in reversed(journal(folder(seq))["events"]):
        v = e["value"]
        kind = e["kind"]
        detail = ""
        if kind=="sample":
            sel = v.get("selected") or {}
            reason = (sel.get("doc_history") or [{}])[-1].get("reason","")
            detail = f" DOC {sel.get('doc')} · DAD {sel.get('dad')} · {reason}"
            if v.get("repaired"):
                detail += " · senyal editat"
        elif kind=="khp":
            detail = f" {v.get('decision')} · R {(v.get('selection') or {}).get('selected_replicas',[])}"
        elif kind=="warnings":
            ack = v.get("warnings_confirmed") or {}
            detail = " "+(ack.get("user_note","") if isinstance(ack,dict) else "")
        elif kind=="notes":
            detail = f" · {len(v)}"
        yield f"{e['time'][:19].replace('T',' ')}   {e['author']}   {labels.get(kind,kind)} · {e['key']}{detail}"
