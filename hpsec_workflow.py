"""Contractes comuns del procés. Sense dependències de Qt ni fórmules analítiques."""
from dataclasses import dataclass
from math import isfinite
import os


def same_sequence(left, right):
    def canonical(p):
        return os.path.normcase(os.path.realpath(p))
    return bool(left and right and canonical(left) == canonical(right))


def set_uib(result, value, source):
    """Metadada de treball. El llibre original és sempre de només lectura."""
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError("La sensibilitat UIB ha de ser positiva i finita")
    result.update(uib_sensitivity=value, uib_sensitivity_source=source)


def analyze_stage(imported, calibration, **kwargs):
    """Cap ruta d'Analitzar no ha d'aplicar una recta de manera implícita."""
    from hpsec_analyze import analyze_sequence
    if not imported or not imported.get("success") or imported.get("data_deferred"):
        raise ValueError("Importació incompleta. Revisa Importar abans d'analitzar.")
    if not calibration or calibration.get("success") is False:
        raise ValueError("Cal verificar la seqüència abans d'analitzar.")
    return analyze_sequence(imported, calibration, do_quantify=False, **kwargs)


def persist_analysis(result):
    from hpsec_analyze import save_analysis_result
    if not save_analysis_result(result):
        raise OSError("No s'ha pogut desar l'anàlisi. Revisa permisos i espai lliure.")


def persist_quantification(result, active_path):
    """Conservar camps del JSON compacte i rebutjar resultats d'una altra SEQ."""
    from hpsec_utils import NumpyEncoder, _atomic_write_json
    from hpsec_analyze import strip_flat_sample_arrays
    path = result.get("seq_path")
    if not same_sequence(path, active_path):
        raise ValueError("La seqüència activa ha canviat")
    if result.get("quantification_pending", True) or not result.get("samples_grouped"):
        raise ValueError("La quantificació encara és pendent")
    import json
    from pathlib import Path
    dest = Path(path) / "CHECK" / "data" / "analysis_result.json"
    # L'editor pot haver desat notes o revisions mentre es calculaven les ppm.
    # Incorporar només el canvi de Quantificar a la versió compacta de disc.
    from hpsec_decisions import publish_analysis
    publish_analysis(dest, result, None, lambda saved: _atomic_write_json(
        str(dest),strip_flat_sample_arrays(saved),indent=None,ensure_ascii=False,cls=NumpyEncoder),quant=True)


def export_groups(data):
    """Les ppm anteriors no formen part d'una exportació pendent."""
    groups = data.get("samples_grouped") or {}
    pending = data.get("quantification_pending")
    if not pending and data.get("seq_path"):
        from hpsec_results import stale
        pending = stale(data, data["seq_path"])
    return {name: (dict(group, quantification=None)
                   if pending or ((group.get("quantification") or {}).get("valid") is False
                                  and not (group.get("quantification") or {}).get("decision"))
                   else group) for name, group in groups.items()}


def stop_reason(data):
    """El mateix criteri de bloqueig al lot i a l'assistent."""
    if not isinstance(data, dict):
        return "Sense resultat de l'etapa"
    if data.get("needs_review") and data.get("quantification_pending") is False:
        return "Quantificació pendent de revisió"
    if data.get("success") is False:
        return data.get("error") or "; ".join(map(str, data.get("errors") or [])) or "Error de l'etapa"
    from hpsec_warnings import collect_sample_issues, max_severity_of_issues
    issues = collect_sample_issues(data, blockers_only=True)
    if max_severity_of_issues(issues) == "blocker":
        details = [f"{issue['sample']} ({', '.join(issue['codes'])})"
                   for issue in issues if issue["severity"] == "blocker"]
        return "Cal revisar els bloquejos de l'etapa. " + " · ".join(details)
    return ""


@dataclass(frozen=True)
class Outcome:
    name: str
    stage: str
    state: str
    reason: str


def run_steps(name, steps, stopped, notify):
    """Una incidència només atura la SEQ actual. No comptar una etapa com a lot."""
    stage = ""
    for stage, execute in steps:
        if stopped():
            return Outcome(name, stage, "cancelled", "Aturat abans de l'etapa")
        try:
            ok, msg, data = execute()
            if not ok:
                notify(stage, False, msg)
                return Outcome(name, stage, "failed", msg)
            reason = stop_reason(data)
            if reason:
                notify(stage, False, reason)
                return Outcome(name, stage, "review", reason)
            notify(stage, True, msg)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).exception("Error a %s · %s", name, stage)
            reason = str(exc) or type(exc).__name__
            notify(stage, False, reason)
            return Outcome(name, stage, "failed", reason)
    return Outcome(name, stage, "done", "Etapes sol·licitades acabades")


def persisted_calibration(seq_path):
    """La mateixa reconstrucció per a Analitzar individual i en lot."""
    import json
    from pathlib import Path
    path = Path(seq_path) / "CHECK" / "data" / "calibration_result.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        cal_file = json.load(f)
    calibrations = cal_file.get("calibrations", [])
    if calibrations:
        active_cal = None
        for cal in calibrations:
            if cal.get("is_active", False):
                active_cal = cal
                break
        if not active_cal:
            if any("is_active" in entry for entry in calibrations):
                raise ValueError("No hi ha cap verificació activa. Revisa Verificar.")
            active_cal = calibrations[0]

        area = active_cal.get("area", 0)
        conc = active_cal.get("conc_ppm", 5)
        volume = active_cal.get("volume_uL", 0)
        rf = active_cal.get("rf", 0)
        if rf == 0 and conc > 0 and area > 0:
            rf = area / conc
        rf_direct = active_cal.get("rf_direct", rf)
        rf_uib = active_cal.get("rf_uib", 0)
        rf_mass = active_cal.get("rf_mass", 0)

        calibration_data = {
            "success": True,
            "mode": active_cal.get("mode", "DUAL"),
            "rf_direct": rf_direct,
            "rf_uib": rf_uib,
            "rf": rf,
            "rf_mass": rf_mass,
            "shift_direct": active_cal.get("shift_direct") or active_cal.get("shift_min", 0),
            "shift_uib": active_cal.get("shift_uib") or active_cal.get("shift_min_u", 0),
            "khp_area_direct": area,
            "khp_area_uib": active_cal.get("area_u", 0),
            "khp_area": area,
            "khp_conc": conc,
            "volume_uL": volume,
            "khp_source": active_cal.get("khp_source", "LOCAL"),
            "calibration": active_cal,
            "errors": [],
            "loaded_from_json": True,
        }
        return calibration_data
    return None


def current_job(window, worker):
    return (worker is not None and getattr(window, "_quant_job", None) is worker
            and window.processed_data is worker.source
            and same_sequence(worker.source.get("seq_path"), window.seq_path))


def commit_job(window, worker, result):
    """Publicar només els camps calculats, preservant referències de l'editor."""
    if not current_job(window, worker):
        return None
    target = worker.source
    if target["samples_grouped"].keys() != result["samples_grouped"].keys():
        raise ValueError("Han canviat les mostres")
    from hpsec_results import stale
    if result.get("curve_context") and stale(result, window.seq_path):
        raise ValueError("Ha canviat el règim o la recta. Torna a quantificar.")
    persist_quantification(result, window.seq_path)
    for name, group in result["samples_grouped"].items():
        target["samples_grouped"][name]["quantification"] = group.get("quantification")
        if group.get("sample_type")=="KHP":
            target["samples_grouped"][name]["khp_control"]=group.get("khp_control")
    target["analysis_revision"] = result.get("analysis_revision")
    target["quantification_pending"] = False
    for field in ("quantification_version", "curve_context", "needs_review", "calibration_fingerprint"):
        if field in result:
            target[field] = result[field]
    window._quant_job = None
    return target


_STAGE_FILES = ("import_manifest.json", "calibration_result.json", "analysis_result.json",
                None, "review_result.json")


def preserve_results(seq_path):
    """Còpia comprovada dels JSON abans de refer o restablir una seqüència."""
    from pathlib import Path
    from datetime import datetime
    import shutil
    import filecmp
    data = Path(seq_path) / "CHECK" / "data"
    files = [data / name for name in _STAGE_FILES if name and (data / name).is_file()]
    if not files:
        return None
    target = data.parent / "history" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target.mkdir(parents=True)
    for source in files:
        copy = target / source.name
        shutil.copy2(source, copy)
        if not filecmp.cmp(source, copy, shallow=False):
            raise OSError(f"No s'ha pogut verificar la còpia de {source.name}")
    return target


def retire_after(snapshot, stage):
    """Retirar els marcadors antics només després de desar l'etapa nova."""
    import filecmp
    if not snapshot:
        return
    data = snapshot.parent.parent / "data"
    retiring = []
    for name in _STAGE_FILES[stage + 1:]:
        if not name or not (snapshot / name).is_file():
            continue
        current = data / name
        if current.exists():
            if not filecmp.cmp(current, snapshot / name, shallow=False):
                raise OSError(f"{name} ha canviat durant el procés. Revisa la seqüència.")
            retiring.append(current)
    for current in retiring:
        current.unlink()
    # L'informe generat en desar l'etapa encara incloïa les empremtes
    # de la calibració o l'anàlisi que s'acaben de retirar.
    if stage in (0,1) and any(f.name in _STAGE_FILES[1:3] for f in retiring):
        from hpsec_sequence_report import refresh
        refresh(data,stage+1)
