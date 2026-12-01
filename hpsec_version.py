# -*- coding: utf-8 -*-
"""
Versió centralitzada de l'HPSEC Suite.
=============================================

Tots els mòduls, informes i metadades importen d'aquí.
"""

SUITE_VERSION = "2.1.0"
SUITE_NAME = "HPSEC Suite"
SUITE_FULL = f"{SUITE_NAME} v{SUITE_VERSION}"

# =============================================================================
# VERSIÓ DE LA LÒGICA D'ANÀLISI (independent de SUITE_VERSION)
# =============================================================================
# SUITE_VERSION és la versió "de màrqueting" i NO es mou a cada fix de codi.
# ANALYSIS_ENGINE_VERSION puja a CADA canvi de la lògica d'anàlisi que afecti els
# RESULTATS (nova detecció, canvi de classificació d'anomalia, fórmula, etc.).
# Es desa a cada analysis_result.json; si la versió desada < l'actual, les dades
# són OBSOLETES i cal reanalitzar (el dashboard i els informes ho avisen).
#
# REGLA: cada cop que es canvia alguna cosa que faria sortir un resultat diferent
# sobre les MATEIXES dades crues, s'incrementa aquest número i s'afegeix una
# entrada al changelog de sota.
ANALYSIS_ENGINE_VERSION = 2

# Historial de canvis que invaliden anàlisis desades (versió → què va canviar).
ANALYSIS_ENGINE_CHANGELOG = [
    {"version": 2, "date": "2026-12-01",
     "change": "Separació BATMAN (doble pic real, valls) vs ROUGH_TOP (cim rugós "
               "sense vall, informatiu). Abans un cim rugós disparava el blocker "
               "'doble pic' (fals positiu). Reclassifica anomalies IRREGULAR_TOP.",
     "invalidates": True},
    {"version": 1, "date": "pre-2026-12",
     "change": "Línia base (lògica anterior a la separació BATMAN/ROUGH_TOP).",
     "invalidates": False},
]


def is_analysis_stale(saved_engine_version):
    """True si una anàlisi desada (amb aquesta ANALYSIS_ENGINE_VERSION) és obsoleta
    respecte a la lògica actual. Dades sense versió (None) → obsoletes."""
    try:
        return int(saved_engine_version) < ANALYSIS_ENGINE_VERSION
    except (TypeError, ValueError):
        return True
