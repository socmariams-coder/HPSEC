# -*- coding: utf-8 -*-
"""
HPSEC Suite - Reset per etapa amb cascade
==========================================

Mòdul core reutilitzable (sense dependències GUI).
Esborra JSONs i outputs downstream des d'una etapa concreta.

Marcadors de fase (font: gui/models/sequence_state.py):
- Importar  (0) → import_manifest.json
- Verificar (1) → calibration_result.json  (+ khp_measured_delay.json, khp_plots/)
- Analitzar (2) → analysis_result.json
- Resultats (3) → review_result.json  (+ RESULTATS/, CHECK/SUMMARY.xlsx)

Cascade:
- Reset Importar (0)  → esborra 0+1+2+3
- Reset Verificar (1) → esborra 1+2+3
- Reset Analitzar (2) → esborra 2+3
- Reset Resultats (3) → esborra 3 (RESULTATS/ + SUMMARY)

user_notes.json es MANTÉ sempre (no s'esborra mai).
"""

import os
import shutil
from pathlib import Path

# Fitxers associats a cada etapa.
#   json       → fitxer únic a CHECK/data/ (marcador de fase)
#   plots      → glob a CHECK/ (PDFs/carpetes de plots)
#   data_extra → fitxers o carpetes addicionals dins CHECK/data/
#   extra      → paths addicionals relatius a l'arrel de la SEQ
STAGE_FILES = {
    0: {"json": "import_manifest.json",    "plots": "PLOTS_Import_*"},
    1: {"json": "calibration_result.json", "plots": "PLOTS_Calibration_*",
        "data_extra": ["khp_measured_delay.json", "khp_plots"]},
    2: {"json": "analysis_result.json",    "plots": "PLOTS_Analysis_*"},
    3: {"json": "review_result.json",      "extra": ["RESULTATS/Informe.html", "CHECK/SUMMARY.xlsx"]},
}

STAGE_NAMES = {0: "Importar", 1: "Verificar", 2: "Analitzar", 3: "Resultats"}


def _remove(path, deleted, errors, dry_run):
    """Esborra un fitxer o carpeta de forma segura, registrant el resultat."""
    if not path.exists():
        return
    if dry_run:
        deleted.append(str(path))
        return
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        deleted.append(str(path))
    except Exception as e:
        errors.append(f"{path}: {e}")


def reset_stage(seq_path, from_stage, dry_run=False):
    """Reset des de from_stage fins a 3 (cascade).

    Args:
        seq_path: Path de la seqüència (ex: .../283_SEQ)
        from_stage: Etapa des de la qual resetejar (0-3)
        dry_run: Si True, només llista què s'esborraria

    Returns:
        {"deleted": [...], "errors": [...], "dry_run": bool}
    """
    seq_path = Path(seq_path)
    data_path = seq_path / "CHECK" / "data"
    check_path = seq_path / "CHECK"

    deleted = []
    errors = []

    # Normalitza: només etapes definides, de from_stage endavant
    stages = [s for s in sorted(STAGE_FILES) if s >= from_stage]

    if stages and not dry_run:
        from hpsec_workflow import preserve_results
        try:
            preserve_results(seq_path)
        except OSError as exc:
            return {"deleted": [], "errors": [str(exc)], "dry_run": False}

    for stage in stages:
        stage_info = STAGE_FILES.get(stage, {})

        # JSON marcador de fase (CHECK/data/)
        json_name = stage_info.get("json")
        if json_name:
            _remove(data_path / json_name, deleted, errors, dry_run)

        # Fitxers/carpetes addicionals a CHECK/data/
        for extra in stage_info.get("data_extra", []):
            _remove(data_path / extra, deleted, errors, dry_run)

        # PDFs/plots de CHECK/ (glob pattern)
        plots_pattern = stage_info.get("plots")
        if plots_pattern and check_path.exists():
            for f in check_path.glob(plots_pattern):
                _remove(f, deleted, errors, dry_run)

        # Extras relatius a l'arrel de la SEQ (RESULTATS/, SUMMARY)
        for extra in stage_info.get("extra", []):
            _remove(seq_path / extra, deleted, errors, dry_run)

    if stages and not dry_run and not errors and from_stage>0:
        from hpsec_sequence_report import refresh
        refresh(data_path,from_stage)
    return {"deleted": deleted, "errors": errors, "dry_run": dry_run}


def reset_batch(seq_paths, from_stage, progress_cb=None, dry_run=False):
    """Reset per múltiples seqüències amb callback de progrés.

    Args:
        seq_paths: Llista de paths de seqüències
        from_stage: Etapa des de la qual resetejar (0-3)
        progress_cb: Callable(current, total, seq_name) o None
        dry_run: Si True, només llista què s'esborraria

    Returns:
        {"total": N, "ok": N, "fail": N, "details": {seq_name: result}}
    """
    total = len(seq_paths)
    ok_count = 0
    fail_count = 0
    details = {}

    for i, sp in enumerate(seq_paths):
        seq_name = os.path.basename(sp)
        if progress_cb:
            progress_cb(i + 1, total, seq_name)

        result = reset_stage(sp, from_stage, dry_run=dry_run)
        details[seq_name] = result

        if result["errors"]:
            fail_count += 1
        else:
            ok_count += 1

    return {"total": total, "ok": ok_count, "fail": fail_count, "details": details}
