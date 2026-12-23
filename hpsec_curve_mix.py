"""Propostes DOC Direct amb traçabilitat per condició de Verificar."""
from pathlib import Path
import json
from collections import Counter
from datetime import datetime
import hpsec_calibrate as hc
from hpsec_khp_history import point, positive, usable, day, regime, INDEX
from hpsec_utils import _atomic_write_json


def key(p):
    return p["seq"].casefold(), p["ppm"], p["volume"]


def compatible(p, mode, rid, ref):
    from hpsec_incidents import holds
    return (rid and mode in ("COLUMN","BP") and p.get("mode")==mode
            and isinstance(p.get("seq"),str) and p["seq"] and p.get("replicas")
            and all(positive(p.get(k)) for k in ("ppm","volume","area"))
            and regime(day(p.get("date")),ref)==rid and not holds(ref,p["seq"]))


def folders():
    from hpsec_config import get_config
    return [Path(p) for p in get_config().get("paths","data_folders") or []]


def verified(folder, entries=None):
    """Una sola selecció Direct inequívoca per condició."""
    if entries is None:
        entries = hc.load_local_calibrations(str(folder))
    counts = Counter((e.get("mode"),e.get("conc_ppm"),e.get("volume_uL")) for e in entries)
    global_rows={e.get("cal_id"): e for e in hc.load_khp_history(None)
                 if e.get("seq_name")==folder.name and e.get("cal_id")}
    for e in entries:
        stored=global_rows.get(e.get("cal_id"))
        if stored and (not usable(stored) or (stored.get("direct_peaks") and point(stored)!=point(e))):
            continue
        if (e.get("seq_name")!=folder.name or not e.get("cal_id") or not usable(e)
                or counts[e.get("mode"),e.get("conc_ppm"),e.get("volume_uL")] != 1):
            continue
        p = point(e)
        if p:
            yield dict(p,cal_id=e["cal_id"],decision=e["decision"])


def catalog(mode,rid,ref):
    if not rid:
        return []
    seen, rows = set(), []
    dirs = {f.resolve() for base in folders() if base.is_dir()
            for f in base.glob("*SEQ*") if f.is_dir()}
    counts = Counter(f.name.casefold() for f in dirs)
    for folder in dirs:
        name = folder.name.casefold()
        if counts[name]>1:
            seen.add(name)
            continue
        file=Path(hc.get_local_data_path(str(folder)))/hc.CALIBRATION_FILENAME
        if not file.exists():
            continue
        entries=json.loads(file.read_text(encoding="utf-8-sig")).get("calibrations",[])
        if not entries or any(e.get("direct_peaks") or e.get("decision") for e in entries):
            seen.add(name)
        rows.extend(p for p in verified(folder,entries) if compatible(p,mode,rid,ref))
    # Les dades de l'estudi permeten simulacions. Mai autoritzen una alta.
    file=Path(hc.get_registry_folder())/INDEX
    if file.exists():
        index=json.loads(file.read_text(encoding="utf-8-sig"))
        if index.get("version")!=1:
            raise ValueError("Format desconegut de l’estudi històric.")
        from hpsec_khp_history import history
        points,warning=history(None)
        if warning:
            raise ValueError(warning)
        rows.extend(dict(p,study=True) for p in points if p.get("study")
                    and compatible(p,mode,rid,ref) and p["seq"].casefold() not in seen)
    unique=Counter(map(key,rows))
    return sorted((p for p in rows if unique[key(p)]==1),
                  key=lambda p:(p["date"],p["seq"],p["ppm"],p["volume"]))


def proposal(rows,mode,rid,ref):
    rows=list(rows)
    if not all(compatible(p,mode,rid,ref) for p in rows):
        raise ValueError("Revisa el règim, el mètode i les incidències dels patrons.")
    if len(set(map(key,rows)))!=len(rows):
        raise ValueError("Una condició està repetida.")
    dates={p["seq"]:p["date"] for p in rows}
    if any(p["date"]!=dates[p["seq"]] for p in rows):
        raise ValueError("Dates d’adquisició incompatibles.")
    from gui.models.calibration_review import draft
    groups={str(i):dict(sample_type="KHP",khp_control=dict(nominal_ppm=p["ppm"],
            volume_uL=p["volume"],peak_area=p["area"],contributors=p["replicas"],review=False))
            for i,p in enumerate(rows)}
    details,fit=draft(groups,mode)
    if not fit:
        raise ValueError("Calen dues masses diferents i un pendent positiu.")
    fit.update(mode=mode,signal="direct",model="intercept")
    for idx,d in enumerate(details):
        row=rows[int(d["name"])]
        fit["points"][idx].update(seq_name=row["seq"],date=row["date"],
                    selection=row["replicas"],decision=row.get("decision"))
    fit["source"]=dict(type="khp_selection",mode=mode.lower(),seq_references=sorted(dates),
                       source_dates=dates,acquired=max(dates.values()),khp_points=rows)
    fit["diagnostics"]={key(rows[int(d["name"])]):d for d in details}
    return fit


def valid_sources(source,ref,rid):
    """No reutilitzar una recta després de canviar o retirar una tria d'origen."""
    points=source.get("khp_points")
    if source.get("type")!="khp_selection":
        return True
    if (not points or not source.get("seq_references") or not source.get("mode")
            or any(not isinstance(p,dict) or not p.get("seq") or not p.get("date") for p in points)
            or {p["seq"]:p["date"] for p in points}!=source.get("source_dates")
            or set(source["seq_references"])!=set(source["source_dates"])):
        return False
    mode=source["mode"].upper()
    from hpsec_results import _origins
    if _origins(source["seq_references"]) != source["source_dates"]:
        return False
    for seq in source["seq_references"]:
        if Path(seq).name!=seq or seq in (".",".."):
            return False
        paths={root/seq for root in folders() if (root/seq).is_dir()}
        if len(paths)!=1:
            return False
        candidates=list(verified(paths.pop()))
        for p in points:
            if p["seq"]==seq and (not compatible(p,mode,rid,ref) or p not in candidates):
                return False
    return True


def simulated_recovery(p,fit):
    """Diagnòstic extern a la selecció. No es desa com a resultat de la seqüència."""
    if not fit or p["seq"] in fit["source"]["seq_references"]:
        return None
    masses=[r["ug_doc"] for r in fit["points"]]
    if not min(masses)<=p["volume"]*p["ppm"]/1000<=max(masses):
        return None
    from hpsec_core import area_to_ppm
    return 100*area_to_ppm(p["area"],fit["rf_mass_cal"],p["volume"],intercept=fit["intercept"])/p["ppm"]


def restrictions(fit,ref):
    qc=ref.get("qc_thresholds") or {}
    reasons=[]
    if any(p.get("study") for p in fit["source"]["khp_points"]):
        reasons.append("Cal verificar els punts de l’estudi abans d’activar.")
    if fit["n_points"] < qc.get("min_points_new_calibration",0):
        reasons.append(f"El registre demana {qc['min_points_new_calibration']} punts.")
    if fit["r2"] < qc.get("min_r2_new_calibration",0):
        reasons.append(f"R² inferior al mínim del registre ({qc['min_r2_new_calibration']}).")
    return reasons


def publish(rows,mode,rid,start,reason):
    ref=hc.load_calibration_reference() or {}
    fit=proposal(rows,mode,rid,ref)
    source=fit["source"]
    problems=restrictions(fit,ref)
    if problems:
        raise ValueError(" ".join(problems))
    if (not reason.strip() or day(start)!=start or not start or start<source["acquired"]
            or regime(start,ref)!=rid):
        raise ValueError("Indica el motiu i una data del règim a partir de l’última injecció. Per a dates anteriors cal la confirmació retrospectiva.")
    if not valid_sources(source,ref,rid):
        raise ValueError("Cal tornar a verificar els punts de l’estudi o les seleccions modificades.")
    m=mode.lower()
    result=hc.add_calibration({m:fit["rf_mass_cal"]},source,start,r2=fit["r2"],
        n_points=fit["n_points"],reason=reason.strip(),intercept_values={m:fit["intercept"]},
        regression_data={k:v for k,v in fit.items() if k not in ("source","diagnostics")})
    if not result:
        raise ValueError("No s’ha desat la recta. Comprova la vigència de les rectes existents i el registre.")
    return result


def draft_file(mode,rid):
    if not rid or mode not in ("BP","COLUMN"):
        raise ValueError("Falta règim o mètode.")
    import hashlib
    token=hashlib.sha256(rid.encode()).hexdigest()[:16]
    return Path(hc.get_registry_folder())/"KHP_drafts"/f"{mode}_{token}.json"


def save_selection(rows,mode,rid):
    _atomic_write_json(str(draft_file(mode,rid)),dict(version=1,mode=mode,regime=rid,
        saved=datetime.now().isoformat(),points=list(rows)),ensure_ascii=False,allow_nan=False)


def restore_selection(rows,mode,rid):
    saved=json.loads(draft_file(mode,rid).read_text(encoding="utf8"))
    if (saved.get("version")!=1 or saved.get("regime")!=rid or saved.get("mode")!=mode
            or not isinstance(saved.get("points"),list) or any(p not in rows for p in saved["points"])):
        raise ValueError("La selecció ha canviat o ja no és vàlida. Revisa els punts de nou.")
    return saved["points"]
