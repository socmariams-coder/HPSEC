"""
HPSEC Suite - Sistema d'Avisos Estructurats
============================================

Mòdul centralitzat per gestionar avisos amb nivells jeràrquics.
Font única: ANOMALY_CATALOG.

Nivells:
- BLOCKER: No es pot continuar. Cal resoldre primer.
- WARNING: Es pot continuar AMB nota obligatòria.
- INFO: Es pot continuar sense acció. Només informatiu.

Ús:
    from hpsec_warnings import create_anomaly, get_max_anomaly_severity, WarningLevel

    # Crear un avís
    warning = create_anomaly("CAL_NO_KHP")

    # Amb detalls
    warning = create_anomaly("IMP_ORPHAN_FILES", details={"n": 3, "files": "a.csv, b.csv"})

    # Obtenir nivell màxim
    max_level = get_max_anomaly_severity(warnings_list)
"""

from enum import Enum
from typing import Optional, Any


class WarningLevel(str, Enum):
    """Nivells d'avís ordenats per gravetat."""
    BLOCKER = "blocker"
    WARNING = "warning"
    INFO = "info"
    NONE = "none"

    def __lt__(self, other):
        order = {self.BLOCKER: 3, self.WARNING: 2, self.INFO: 1, self.NONE: 0}
        return order.get(self, 0) < order.get(other, 0)

    def __gt__(self, other):
        order = {self.BLOCKER: 3, self.WARNING: 2, self.INFO: 1, self.NONE: 0}
        return order.get(self, 0) > order.get(other, 0)


# =============================================================================
# CATÀLEG D'ANOMALIES (Single Source of Truth)
# =============================================================================

ANOMALY_CATALOG = {
    # === Avisos d'importació (nivell seqüència) ===
    "IMP_TOC_CALC_OUTDATED": {
        "severity": WarningLevel.WARNING,
        "label": "4-TOC_CALC desactualitzada",
        "icon": "⚠",
        "description": "La fulla 4-TOC_CALC no reflecteix l’assignació de punts DOC. Revisa els límits abans de sincronitzar-la.",
        "action": "Importar → «Actualitzar 4-TOC_CALC» (còpia de seguretat + escriptura)",
    },
    "IMP_NO_DATA": {
        "severity": WarningLevel.BLOCKER,
        "label": "Sense dades",
        "icon": "!",
        "description": "Carpeta buida o sense CSV",
        "stage": "import",
        "repairable": False,
        "invalidates": True,
        "action": "Verificar carpeta i MasterFile",
    },
    "IMP_MISSING_UIB": {
        "severity": WarningLevel.BLOCKER,
        "label": "Falta UIB",
        "icon": "!",
        "description": "Falten dades UIB (mode DUAL)",
        "stage": "import",
        "repairable": False,
        "invalidates": True,
        "action": "Afegir CSV UIB a la carpeta",
    },
    "IMP_MISSING_DAD": {
        "severity": WarningLevel.BLOCKER,
        "label": "Falta DAD",
        "icon": "!",
        "description": "Falten dades DAD (mode DUAL)",
        "stage": "import",
        "repairable": False,
        "invalidates": True,
        "action": "Afegir Export3D o CSV DAD a la carpeta",
    },
    "IMP_AMBIGUOUS_FILE": {
        "severity": WarningLevel.BLOCKER,
        "label": "Fitxer ambigu",
        "icon": "!",
        "description": "Un fitxer encaixa igual de bé amb més d'una injecció (o una injecció amb més d'un fitxer); no s'ha assignat",
        "stage": "import",
        "repairable": False,
        "invalidates": False,
        "action": "Assignar el fitxer a mà a Importar (columnes Fitxer UIB/DAD) o corregir el MasterFile",
    },
    "IMP_KHP_DELAY_DISAGREE": {
        "severity": WarningLevel.BLOCKER,
        "label": "Delay DOC no fiable (KHP)",
        "icon": "!",
        "description": "El delay DOC dels KHP vàlids s'aparta > 2 min del delay per hores, o els KHP vàlids no coincideixen fora d'aquest marge; no es promitgen",
        "stage": "import",
        "repairable": False,
        "invalidates": False,
        "action": "Triar a Verificar la rèplica KHP vàlida (vista crua); es desa a CHECK/khp_delay_choice.json",
    },
    "IMP_FILE_CHANGED": {
        "severity": WarningLevel.WARNING,
        "label": "Fitxer canviat després d'importar",
        "icon": "!",
        "description": "Un fitxer de dades (MasterFile, UIB o DAD) té una empremta (mida/sha256) diferent de la de la importació, o ha desaparegut",
        "stage": "import",
        "repairable": False,
        "invalidates": False,
        "action": "Reimportar la seqüència (les etapes posteriors es van calcular amb el fitxer anterior)",
    },
    "IMP_ORPHAN_FILES": {
        "severity": WarningLevel.WARNING,
        "label": "Fitxers orfes",
        "icon": "?",
        "description": "Fitxers sense assignar detectats",
        "stage": "import",
        "repairable": False,
        "invalidates": False,
        "action": "Assignar fitxers a Importar",
    },
    "IMP_INCOMPLETE": {
        "severity": WarningLevel.WARNING,
        "label": "Importació incompleta",
        "icon": "!",
        "description": "Importació amb injeccions duplicades o dades parcials",
        "stage": "import",
        "repairable": False,
        "invalidates": False,
        "action": "Corregir MasterFile (Inj# duplicat)",
    },
    "IMP_SHORT_CHROMATOGRAM": {
        "severity": WarningLevel.BLOCKER,
        "label": "Cromatograma truncat",
        "icon": "✂",
        "description": "Cromatograma DOC amb menys de 30 min de dades",
        "stage": "import",
        "repairable": False,
        "invalidates": True,
        "action": "Excloure mostra (dades insuficients)",
    },
    "IMP_TOC_MINUTE_PRECISION": {
        "severity": WarningLevel.INFO,
        "label": "Timestamps TOC arrodonits",
        "icon": "⏱",
        "description": "2-TOC amb timestamps al minut (sense segons). Cadència 4s reconstruïda automàticament.",
        "stage": "import",
        "repairable": True,
        "invalidates": False,
        "action": "Automàtic — verificar cromatograma DOC visualment",
    },
    "IMP_NOTICE": {
        # Avís genèric d'importació: recull els missatges de text del backend que
        # no tenen un codi propi (abans es descartaven silenciosament). INFO per
        # no alarmar; el text real es conserva al camp message.
        "severity": WarningLevel.INFO,
        "label": "Avís d'importació",
        "icon": "ℹ",
        "description": "Avís del procés d'importació.",
        "stage": "import",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar el detall",
    },

    # === Avisos de calibració (nivell seqüència) ===
    "CAL_NO_KHP": {
        "severity": WarningLevel.BLOCKER,
        "label": "Sense KHP",
        "icon": "!",
        "description": "No s'ha trobat cap KHP a la seqüència",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "Afegir KHP o usar calibració global",
    },
    "CAL_ALL_REPLICAS_INVALID": {
        "severity": WarningLevel.BLOCKER,
        "label": "Totes rèpliques invàlides",
        "icon": "!",
        "description": "Totes les rèpliques KHP són invàlides",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar cromatogrames KHP",
    },
    "CAL_GLOBAL_ONLY": {
        "severity": WarningLevel.INFO,
        "label": "Calibració global",
        "icon": "ℹ",
        "description": "Sense KHP local — usant calibració global",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "Informatiu — shift no verificable",
    },
    "CAL_REPLICA_OUTLIER": {
        "severity": WarningLevel.WARNING,
        "label": "Rèplica outlier",
        "icon": "⚠",
        "description": "Rèplica KHP marcada com outlier",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar rèplica marcada",
    },
    "CAL_DELAY_IMPLAUSIBLE": {
        "severity": WarningLevel.BLOCKER,
        "label": "Delay implausible",
        "icon": "!",
        "description": "Desfàs DOC↔254 nm del KHP físicament implausible en columna",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "No corregir el delay: revisar import/MasterFile (finestres TOC, 0-INFO)",
    },

    # === Avisos d'anàlisi (nivell seqüència) ===
    "ANA_NO_CALIBRATION": {
        "severity": WarningLevel.BLOCKER,
        "label": "Sense calibració",
        "icon": "!",
        "description": "No hi ha calibració disponible",
        "stage": "analyze",
        "repairable": False,
        "invalidates": True,
        "action": "Executar Verificar primer",
    },
    "ANA_EMPTY_SAMPLES": {
        "severity": WarningLevel.WARNING,
        "label": "Mostres buides",
        "icon": "⚠",
        "description": "Mostres sense dades processades",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar mostres sense dades",
    },
    "ANA_SAMPLES_WITH_ISSUES": {
        "severity": WarningLevel.WARNING,
        "label": "Mostres amb anomalies",
        "icon": "\u26a0",
        "description": "Mostres amb anomalies detectades (veure taula)",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar la taula d'an\u00e0lisi",
    },
    "ANA_VOLUME_ASSUMED": {
        "severity": WarningLevel.WARNING,
        "label": "Volum d'injecci\u00f3 assumit",
        "icon": "\u26a0",
        "description": "No s'ha trobat el volum d'injecci\u00f3; s'ha usat un valor "
                       "per defecte. La ppm en dep\u00e8n directament.",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Indicar el volum real al MasterFile (cap\u00e7alera o 0-INFO) i reimportar",
    },
    "ANA_SENSITIVITY_ASSUMED": {
        "severity": WarningLevel.WARNING,
        "label": "Sensibilitat UIB assumida",
        "icon": "\u26a0",
        "description": "No s'ha trobat la sensibilitat UIB; s'ha assumit un valor "
                       "per estimar el Direct des de l'UIB. L'estimaci\u00f3 en dep\u00e8n.",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Indicar la sensibilitat UIB al MasterFile (0-INFO) i reimportar",
    },
    "ANA_RECOVERED_FROM_UIB": {
        "severity": WarningLevel.WARNING,
        "label": "Recuperat des d'UIB",
        "icon": "U",
        "description": "La mostra no té DOC Direct; el Direct s'ha recuperat "
                       "(repesca) estimant-lo des del senyal UIB (factor "
                       "sensibilitat/1000). Dada utilitzable però distingible "
                       "d'una mesura Direct real.",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Interpretar com a valor recuperat; si cal exactitud, repetir amb DOC Direct",
    },
    "ANA_REPESCA_FACTOR_UNVALIDATED": {
        "severity": WarningLevel.WARNING,
        "label": "Factor repesca no validat",
        "icon": "U",
        "description": "El factor nominal de la repesca (sensibilitat/1000) no s'ha "
                       "pogut validar amb l'equivalència Direct↔UIB mesurada dins "
                       "la seq: o bé divergeix del factor nominal, o no hi ha prou "
                       "mostres duals amb Direct real per ancorar-la. El valor recuperat "
                       "es manté, però el factor no queda confirmat per les dades.",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar la sensibilitat UIB de la seq i, si cal, confirmar amb mostres duals Direct+UIB",
    },

    # === Anomalies d'anàlisi (per rèplica) ===
    "DOC_FLANK": {
        "severity": WarningLevel.WARNING, "label": "Orelles als flancs",
        "description": "Retrocediments als dos flancs del TOC",
        "stage": "analyze", "icon": "F", "action": "Revisar els flancs",
    },
    "KHP_SHAPE": {
        "severity": WarningLevel.WARNING, "label": "Forma del patró",
        "description": "Revisar el cim o els flancs del KHP Direct",
        "stage": "calibrate", "icon": "B", "action": "Revisar a Verificar",
    },
    "IRREGULAR_TOP_DIRECT": {  # formerly BATMAN_DIRECT — jagged/batman artifact
        "severity": WarningLevel.BLOCKER,
        "label": "Irregular Top Direct",
        "icon": "B",
        "description": "Doble pic detectat en senyal DOC Direct",
        "stage": "analyze",
        "repairable": True,
        "invalidates": False,
        "action": "Revisar reparació paràbola al detall",
    },
    "IRREGULAR_TOP_UIB": {  # formerly BATMAN_UIB — jagged/batman artifact
        "severity": WarningLevel.BLOCKER,
        "label": "Irregular Top UIB",
        "icon": "B",
        "description": "Doble pic detectat en senyal DOC UIB",
        "stage": "analyze",
        "repairable": True,
        "invalidates": False,
        "action": "Revisar reparació paràbola al detall",
    },
    "IRREGULAR_TOP": {  # formerly BATMAN — jagged/batman artifact
        "severity": WarningLevel.BLOCKER,
        "label": "Irregular Top",
        "icon": "B",
        "description": "Doble pic detectat",
        "stage": "analyze",
        "repairable": True,
        "invalidates": False,
        "action": "Revisar reparació paràbola al detall",
    },
    "ROUGH_TOP_DIRECT": {  # cim rugós SENSE vall — NO és doble pic
        "severity": WarningLevel.INFO,
        "label": "Cim rugós Direct",
        "icon": "~",
        "description": "Cim rugós al senyal DOC Direct (soroll al cim, NO és doble pic)",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Informatiu; en mostres DOM pot ser heterogeneïtat real",
    },
    "NO_PEAK": {
        "severity": WarningLevel.BLOCKER,
        "label": "Sense pic",
        "icon": "!",
        "description": "No s'ha detectat el pic DOC principal",
        "stage": "analyze",
        "repairable": False,
        "invalidates": True,
        "action": "Verificar que la injecció s'ha realitzat correctament",
    },
    "TIMEOUT_IN_PEAK": {
        "severity": WarningLevel.BLOCKER,
        "label": "Timeout al pic",
        "icon": "T!",
        "description": "Timeout del detector dins la zona del pic principal",
        "stage": "analyze",
        "repairable": False,
        "invalidates": True,
        "action": "Mostra invàlida — repetir injecció si possible",
    },
    "TIMEOUT_AT_BOUNDARY": {
        "severity": WarningLevel.BLOCKER,
        "label": "Timeout al límit d'injecció",
        "icon": "T↕",
        "description": "Timeout del detector just abans de la injecció — pre-margin reduït",
        "stage": "import",
        "repairable": False,
        "invalidates": True,
        "action": "Pre-margin insuficient per absorbir shift DOC — triar l'altra rèplica",
    },
    "LOW_SNR": {
        "severity": WarningLevel.WARNING,
        "label": "SNR baix",
        "icon": "SNR",
        "description": "Relació senyal-soroll per sota del llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Considerar concentrar la mostra o augmentar volum injecció",
    },
    "BELOW_LOD": {
        "severity": WarningLevel.WARNING,
        "label": "Sota LOD",
        "icon": "<LOD",
        "description": "SNR < 3: senyal no distingible del soroll",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Senyal no fiable — reportar com <LOD",
    },
    "BELOW_LOQ": {
        "severity": WarningLevel.WARNING,
        "label": "Sota LOQ",
        "icon": "<LOQ",
        "description": "SNR < 10: quantificació poc fiable",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Quantificació orientativa — reportar com <LOQ",
    },
    "UIB_SATURATED": {
        "severity": WarningLevel.BLOCKER,
        "label": "UIB saturat",
        "icon": "SAT",
        "description": "Senyal UIB saturat (y_max >= 95% sensibilitat)",
        "stage": "analyze",
        "repairable": False,
        "invalidates": True,
        "action": "Usar només senyal DOC Direct per aquesta mostra",
    },
    "UIB_NO_BASELINE": {
        "severity": WarningLevel.INFO,
        "label": "UIB sense baseline",
        "icon": "",
        "description": "Senyal UIB sense correcció de baseline precomputada",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Informatiu — baseline estimada automàticament",
    },

    # === Timeout composició ===
    "TIMEOUT_COMPOSABLE": {
        "severity": WarningLevel.INFO,
        "label": "Timeouts composables",
        "icon": "TC",
        "description": "Les 2 rèpliques tenen timeouts a posicions diferents — composició possible",
        "stage": "analyze",
        "repairable": True,
        "invalidates": False,
        "action": "Composar rèpliques per obtenir un cromatograma net",
    },
    "TIMEOUT_COMPOSED": {
        "severity": WarningLevel.INFO,
        "label": "Timeout reparat (composició)",
        "icon": "TC✓",
        "description": "Cromatograma composat a partir de segments de les dues rèpliques",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Informatiu — verificar visualment el resultat",
    },

    # === Comparació de rèpliques ===
    "DOC_CLOCK_REVIEW": {
        "severity": WarningLevel.WARNING,
        "label": "Revisar el temps DOC",
        "icon": "Δt",
        "description": "Cal validar el rellotge i la cobertura abans de fer la mitjana",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Comprovar origen, files TOC, interrupcions i referència KHP",
    },
    "LOW_CORRELATION": {
        "severity": WarningLevel.WARNING,
        "label": "Correlació baixa DOC",
        "icon": "r↓",
        "description": "Pearson entre rèpliques DOC per sota del llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar rèpliques i seleccionar la més representativa",
    },
    "AREA_DIFF_HIGH": {
        "severity": WarningLevel.WARNING,
        "label": "Diferència àrea alta",
        "icon": "ΔA",
        "description": "Diferència d'àrea total entre rèpliques supera el llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar rèpliques — possible problema d'injecció",
    },
    "FRACTION_DIFF_HIGH": {
        "severity": WarningLevel.WARNING,
        "label": "Diferència fracció alta",
        "icon": "ΔF",
        "description": "Diferència d'àrea per fracció entre rèpliques supera el llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar distribució per fraccions de cada rèplica",
    },
    "REPLICA_NOT_PROCESSED": {
        "severity": WarningLevel.BLOCKER,
        "label": "Rèplica no processada",
        "icon": "!",
        "description": "Una o ambdues rèpliques no s'han processat",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Tornar a executar l'anàlisi",
    },
    "LOW_CORRELATION_DAD": {
        "severity": WarningLevel.WARNING,
        "label": "Correlació baixa DAD",
        "icon": "r↓",
        "description": "Pearson entre rèpliques DAD per sota del llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar perfils DAD de les rèpliques",
    },
    # Backward compat alias
    "LOW_CORRELATION_254": {
        "severity": WarningLevel.WARNING,
        "label": "Correlació baixa DAD",
        "icon": "r↓",
        "description": "Pearson entre rèpliques DAD per sota del llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar perfils DAD de les rèpliques",
    },
    "AREA_DIFF_HIGH_DAD": {
        "severity": WarningLevel.WARNING,
        "label": "Diferència àrea alta DAD",
        "icon": "ΔA",
        "description": "Diferència d'àrea DAD entre rèpliques supera el llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar perfils DAD — possible interferència",
    },
    # Backward compat alias
    "AREA_DIFF_HIGH_254": {
        "severity": WarningLevel.WARNING,
        "label": "Diferència àrea alta DAD",
        "icon": "ΔA",
        "description": "Diferència d'àrea DAD entre rèpliques supera el llindar",
        "stage": "analyze",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar perfils DAD — possible interferència",
    },

    # === Anomalies de calibració KHP (per rèplica KHP) ===
    "KHP_ANCHOR_CONFLICT": {
        "severity": WarningLevel.BLOCKER,
        "label": "KHP sense ancoratge",
        "icon": "!",
        "description": "El rellotge del detector i el 254 no confirmen aquest pic",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": True,
        "action": "Revisar el continu i la correspondència de la injecció",
    },
    "KHP_TIMEOUT_PEAK": {
        "severity": WarningLevel.BLOCKER,
        "label": "KHP timeout al pic",
        "icon": "T!",
        "description": "Timeout del detector afecta el pic KHP",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": True,
        "action": "Excloure rèplica — àrea compromesa",
    },
    "KHP_BIGAUSSIAN_LOW": {
        "severity": WarningLevel.WARNING,
        "label": "KHP forma pic anòmala",
        "icon": "R²",
        "description": "R² bigaussiana del pic KHP < 0.95 — forma no gaussiana",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar cromatograma — possible interferència o pic deformat",
    },
    "KHP_PEAK_NON_GAUSSIAN": {
        "severity": WarningLevel.BLOCKER,
        "label": "KHP pic NO gaussià",
        "icon": "≠G",
        "description": "Pic clarament no gaussià: R² < 0.85, status INVALID o asimetria > 3",
        "stage": "calibrate",
        "repairable": True,
        "invalidates": True,
        "action": "Excloure rèplica de la calibració — pic deformat (saturació, contaminació, mostra defectuosa)",
    },
    "KHP_DOC_SATURATED": {
        "severity": WarningLevel.BLOCKER,
        "label": "KHP DOC saturat",
        "icon": "SAT",
        "description": "Pic DOC amb plateau aparent (clipping detector)",
        "stage": "calibrate",
        "repairable": True,
        "invalidates": True,
        "action": "Excloure rèplica — saturació detector. Provar reparació amb paràbola.",
    },
    "KHP_REPLICA_OUTLIER": {
        "severity": WarningLevel.BLOCKER,
        "label": "KHP rèplica anòmala",
        "icon": "Δ",
        "description": "Àrea difereix > 25% respecte l'altra rèplica de la mateixa condició",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": True,
        "action": "Excloure aquesta rèplica — l'altra serà l'usada per la calibració",
    },
    "KHP_RSD_HIGH": {
        "severity": WarningLevel.WARNING,
        "label": "KHP variabilitat alta entre rèpliques",
        "icon": "RSD",
        "description": "Desviació relativa (RSD) entre rèpliques KHP > 10%",
        "stage": "calibrate",
        "repairable": False,
        "invalidates": False,
        "action": "Revisar cromatogrames — possible error de preparació o injecció",
    },
}

# Codis KHP eliminats — presents en JSONs antics, ignorats en lectura
IGNORED_KHP_CODES = {
    'KHP_MULTI_PEAK', 'KHP_ASYMMETRY', 'KHP_SNR_LOW',
    'KHP_IRREGULAR_TOP', 'KHP_BASELINE_DRIFT', 'KHP_NO_DAD',
    'KHP_DOC_GUIDED_BY_254', 'KHP_FWHM_HIGH',
    'KHP_CR_LOW',
}

# Sets derivats del catàleg
CRITICAL_ANOMALIES = {code for code, e in ANOMALY_CATALOG.items()
                      if e.get("severity") == WarningLevel.BLOCKER}
WARNING_ANOMALIES = {code for code, e in ANOMALY_CATALOG.items()
                     if e.get("severity") == WarningLevel.WARNING}


def create_anomaly(code: str, details: dict = None, replica: str = None,
                   sample: str = None, override_label: str = None) -> dict:
    """Crea un dict d'anomalia estructurat des del catàleg.

    Args:
        override_label: Si donat, substitueix el label del catàleg
            (útil per anomalies dinàmiques com "Correlació baixa A220").
    """
    entry = ANOMALY_CATALOG.get(code, {})
    return {
        "code": code,
        "severity": entry.get("severity", WarningLevel.INFO).value,
        "label": override_label or entry.get("label", code),
        "icon": entry.get("icon", ""),
        "message": entry.get("description", code),
        "action": entry.get("action", ""),
        "repairable": entry.get("repairable", False),
        "repaired": False,
        "repair_info": None,
        "details": details or {},
        "replica": replica,
        "sample": sample,
    }


def get_anomaly_codes(anomalies: list) -> set:
    """Extreu codis d'una llista mixta (strings + dicts)."""
    codes = set()
    for a in anomalies:
        if isinstance(a, str):
            codes.add(a.replace("_REPAIRED", ""))
        elif isinstance(a, dict):
            codes.add(a.get("code", ""))
    return codes


def has_anomaly(anomalies: list, code: str) -> bool:
    """Comprova si un codi existeix a la llista (suporta strings i dicts)."""
    return code in get_anomaly_codes(anomalies)


def classify_anomalies(anomalies: list) -> dict:
    """Classifica per severitat: {blocker: [...], warning: [...], info: [...], repaired: [...], dismissed: [...]}."""
    result = {"blocker": [], "warning": [], "info": [], "repaired": [], "dismissed": []}
    for a in anomalies:
        if isinstance(a, dict):
            code = a.get("code", "")
            repaired = a.get("repaired", False)
            dismissed = a.get("dismissed", False)
        else:
            repaired = "_REPAIRED" in str(a)
            dismissed = False
            code = str(a).replace("_REPAIRED", "")
        if dismissed:
            result["dismissed"].append(a)
            continue
        if repaired:
            result["repaired"].append(a)
            continue
        key = _anomaly_active_severity(a)
        if key == "blocker":
            result["blocker"].append(a)
        elif key == "warning":
            result["warning"].append(a)
        else:
            result["info"].append(a)
    return result


def normalize_anomalies(raw_list: list) -> list:
    """Converteix llista mixta (strings + dicts) a dicts estructurats. Per backward compat JSON."""
    result = []
    for item in raw_list:
        if isinstance(item, str):
            repaired = "_REPAIRED" in item
            code = item.replace("_REPAIRED", "")
            anomaly = create_anomaly(code)
            if repaired:
                anomaly["repaired"] = True
            result.append(anomaly)
        elif isinstance(item, dict) and "code" in item:
            result.append(item)
    return result


def mark_repaired(anomalies: list, code: str, repair_info: dict = None) -> bool:
    """Marca anomalia com a reparada. Retorna True si trobada."""
    for a in anomalies:
        if isinstance(a, dict) and a.get("code") == code and not a.get("repaired"):
            a.pop("dismissed",None)
            a["repaired"] = True
            a["repair_info"] = repair_info
            return True
    return False


def mark_dismissed(anomalies: list, code: str) -> bool:
    """Marca anomalia com a fals positiu (dismissed). Retorna True si trobada."""
    for a in anomalies:
        if isinstance(a, dict) and a.get("code") == code and not a.get("dismissed"):
            a["dismissed"] = True
            return True
    return False


def unmark_dismissed(anomalies: list, code: str) -> bool:
    """Reactiva anomalia dismissed. Retorna True si trobada."""
    for a in anomalies:
        if isinstance(a, dict) and a.get("code") == code and a.get("dismissed"):
            a.pop("dismissed", None)
            return True
    return False


def get_max_anomaly_severity(anomalies: list) -> str:
    """Retorna severitat màxima (ignorant repaired). Returns 'blocker'/'warning'/'info'/'none'."""
    classified = classify_anomalies(anomalies)
    if classified["blocker"]:
        return "blocker"
    if classified["warning"]:
        return "warning"
    if classified["info"] or classified["repaired"]:
        return "info"
    return "none"


# Backward compat alias — consumidors antics que llegeixen w.get("level")
# ara haurien de llegir w.get("severity"), però aquest wrapper manté compatibilitat
def get_max_warning_level(warnings: list) -> str:
    """Alias de get_max_anomaly_severity per backward compat.

    Suporta dicts amb clau "level" (antic) o "severity" (nou).
    """
    if not warnings:
        return "none"

    levels = {"blocker": 3, "warning": 2, "info": 1, "none": 0}
    max_level = "none"

    for w in warnings:
        if w.get("repaired", False) or w.get("dismissed", False):
            continue
        # Suporta ambdós formats
        level = w.get("severity", w.get("level", "info"))
        if levels.get(level, 0) > levels.get(max_level, 0):
            max_level = level

    return max_level


# =============================================================================
# ROLL-UP PER MOSTRA — FONT ÚNICA per al header, el bloqueig i el filtre GUI
# =============================================================================
# Tota la senyalització visual (semàfor de fila, resum del header, botó Següent,
# filtre "només amb avisos") deriva d'AQUÍ. Abans cada capa recalculava la
# severitat pel seu compte (barra vs botó vs taula) i divergien. Ara la veritat
# és la mostra: aquesta funció recull les anomalies REALS per mostra de qualsevol
# fase i la resta n'és un resum fidel.

_SEVERITY_RANK = {"blocker": 3, "warning": 2, "info": 1, "none": 0}

# Codis-resum que NO representen una mostra concreta (evitar doble comptatge):
# el placeholder col·lapsat de l'anàlisi es substitueix pel detall per rèplica.
_SUMMARY_CODES = {"ANA_SAMPLES_WITH_ISSUES"}


def _anomaly_active_severity(anomaly) -> str:
    """Severitat efectiva d'una anomalia (dict o string), o 'none' si reparada/descartada."""
    if isinstance(anomaly, dict):
        if anomaly.get("repaired") or anomaly.get("dismissed"):
            return "none"
        sev = anomaly.get("severity")
        if sev in ("blocker", "warning", "info"):
            return sev
        code = anomaly.get("code", "")
    else:
        if "_REPAIRED" in str(anomaly):
            return "none"
        code = str(anomaly)
    entry = ANOMALY_CATALOG.get(code, {})
    sev = entry.get("severity", WarningLevel.INFO)
    return sev.value if isinstance(sev, WarningLevel) else sev


def collect_sample_issues(data: dict, *, blockers_only=False) -> list:
    """Recull les mostres amb avisos d'un resultat de fase (import/calibrate/analyze).

    Font única per a la GUI: llegeix les anomalies REALS per mostra
    (samples_grouped→replicas per a l'anàlisi) i les entrades per mostra de
    warnings_structured (import/calibrate). Els avisos de seqüència (sense
    mostra) s'agrupen sota "(seqüència)".

    Returns:
        Llista de dicts {sample, severity, codes, messages}, ordenada per
        severitat descendent (blocker → warning → info). Llista buida si no
        hi ha cap avís actiu.
    """
    if not data:
        return []

    by_sample = {}

    def _add(sample, anomaly):
        code = anomaly.get("code", "") if isinstance(anomaly, dict) else str(anomaly)
        if code in _SUMMARY_CODES:
            return
        sev = _anomaly_active_severity(anomaly)
        if sev == "none" or (blockers_only and sev != "blocker"):
            return
        entry = by_sample.setdefault(sample, {
            "sample": sample, "severity": "none", "codes": [], "messages": [],
        })
        if code and code not in entry["codes"]:
            entry["codes"].append(code)
            if isinstance(anomaly, dict):
                msg = anomaly.get("message") or anomaly.get("label") or code
            else:
                msg = code
            entry["messages"].append(msg)
        if _SEVERITY_RANK.get(sev, 0) > _SEVERITY_RANK.get(entry["severity"], 0):
            entry["severity"] = sev

    # Anàlisi: anomalies per rèplica + avisos de comparació de rèpliques.
    # Els blancs i controls (MQ, NaOH...) tenen senyal baix per naturalesa: les
    # seves anomalies (BELOW_LOD...) són esperades i NO es marquen a la taula,
    # així que tampoc compten aquí (coherència amb el semàfor de la fila).
    for name, sg in (data.get("samples_grouped") or {}).items():
        if (sg.get("sample_type") or "").upper() in ("BLANK", "CONTROL"):
            continue
        for rep in (sg.get("replicas") or {}).values():
            for a in (rep.get("anomalies") or []):
                _add(name, a)
        comp = sg.get("comparison") or {}
        for domain in ("doc", "dad"):
            for w in ((comp.get(domain) or {}).get("warnings") or []):
                _add(name, w)

    # Import/calibrate/export: warnings_structured amb camp "sample"
    for w in (data.get("warnings_structured") or []):
        sample = (w.get("sample") if isinstance(w, dict) else None) or "(seqüència)"
        _add(sample, w)

    issues = list(by_sample.values())
    issues.sort(key=lambda it: -_SEVERITY_RANK.get(it["severity"], 0))
    return issues


def max_severity_of_issues(issues: list) -> str:
    """Severitat màxima d'una llista de mostres amb avisos (de collect_sample_issues)."""
    out, rank = "none", 0
    for it in issues:
        r = _SEVERITY_RANK.get(it.get("severity", "none"), 0)
        if r > rank:
            rank, out = r, it["severity"]
    return out


def samples_with_issues(issues: list, min_severity: str = "warning") -> set:
    """Noms de mostra amb severitat >= min_severity (per al filtre de les taules)."""
    floor = _SEVERITY_RANK.get(min_severity, 2)
    return {
        it["sample"] for it in issues
        if _SEVERITY_RANK.get(it.get("severity", "none"), 0) >= floor
        and it["sample"] != "(seqüència)"
    }


# Blocatge DUR: condicions de seqüència on continuar no té sentit (Següent
# desactivat de veritat, sense opció de nota). La resta de blockers són per
# mostra: es poden superar deixant una nota obligatòria (traçabilitat).
HARD_BLOCK_CODES = {
    "IMP_NO_DATA", "IMP_MISSING_UIB", "IMP_MISSING_DAD",
    "ANA_NO_CALIBRATION", "CAL_NO_KHP", "CAL_ALL_REPLICAS_INVALID",
}


def has_hard_block(data: dict) -> bool:
    """True si el resultat conté una condició de seqüència que impedeix continuar."""
    if not data:
        return False
    for w in (data.get("warnings_structured") or []):
        if not isinstance(w, dict):
            continue
        if w.get("repaired") or w.get("dismissed"):
            continue
        if w.get("code") in HARD_BLOCK_CODES:
            return True
    return False
