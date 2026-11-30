"""
hpsec_export.py - Utilitats d'exportació HPSEC
==============================================

El lliurament és el paquet FAIR (hpsec_fair.py) + l'informe PDF. Aquest mòdul
només conserva les utilitats que l'Export tab encara fa servir:
- DEFAULT_EXPORT_CONFIG: longituds d'ona i fraccions de temps per defecte.
- create_export_zip: empaqueta una carpeta de resultats en un ZIP.

NOTA: el model antic (Excels + CSV raw/processed + SUMMARY) s'ha retirat; el
dataset FAIR el substitueix.
"""

__version__ = "3.0.0"
__version_date__ = "2026-11-30"

import os
import logging
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)


def _load_export_config():
    """Carrega configuració d'exportació des de hpsec_config.json.

    Retorna dict amb target_wavelengths i time_fractions en format [start, end].
    Fallback a valors hardcoded si la config no està disponible.
    """
    fallback = {
        "target_wavelengths": [220, 252, 254, 272, 290, 362],
        "time_fractions": {
            "BioP": [0, 18],
            "HS": [18, 23],
            "BB": [23, 30],
            "SB": [30, 40],
            "LMW": [40, 70],
        },
    }
    try:
        from hpsec_config import get_config
        cfg = get_config()

        # Wavelengths
        wls = cfg.get("wavelengths", "selected", default=None)
        if wls:
            fallback["target_wavelengths"] = wls

        # Time fractions: config format {"BioP": {"start": 10.8, "end": 18}} → [start, end]
        fractions_raw = cfg.get("time_fractions", default={})
        if fractions_raw:
            fractions = {}
            for name, info in fractions_raw.items():
                if isinstance(info, dict) and "start" in info and "end" in info:
                    fractions[name] = [info["start"], info["end"]]
                elif isinstance(info, (list, tuple)) and len(info) == 2:
                    fractions[name] = list(info)
            if fractions:
                fallback["time_fractions"] = fractions

    except Exception as e:
        logger.warning("Could not load export fractions from config: %s", e)

    return fallback


# Configuració per defecte (carregada dinàmicament)
DEFAULT_EXPORT_CONFIG = _load_export_config()


# =============================================================================
# ZIP PACKAGING
# =============================================================================

def create_export_zip(source_dir: str, zip_path: str = None):
    """
    Empaqueta tot el contingut d'exportació en un ZIP.

    Args:
        source_dir: Directori arrel a empaquetar (conté RAW/, PROCESSED/, SUMMARY, metadata)
        zip_path: Camí del ZIP. Si None, usa {source_dir}.zip

    Returns:
        str path del ZIP creat
    """
    source = Path(source_dir)
    if zip_path is None:
        zip_path = str(source) + ".zip"

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(source.rglob("*")):
            if fpath.is_file():
                arcname = fpath.relative_to(source)
                zf.write(fpath, arcname)

    logger.info(f"ZIP creat: {zip_path} ({os.path.getsize(zip_path) / 1024 / 1024:.1f} MB)")
    return zip_path


# =============================================================================
# EXPORTS
# =============================================================================
__all__ = [
    "create_export_zip",
    "DEFAULT_EXPORT_CONFIG",
]
