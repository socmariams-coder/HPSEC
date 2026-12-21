# -*- coding: utf-8 -*-
"""
hpsec_planner.py - Planificador de Seqüències HPSEC
===================================================

Predicció i optimització de timeouts TOC per seqüències HPLC.

Model basat en:
- Cicle recàrrega xeringa TOC: 77.2 min
- Timeout: 74 segons
- Deriva = Duració_mostra - 77.2 min

API:
    predict_timeouts(n_samples, sample_duration, t0, mode) -> list[dict]
    optimize_sequence(n_samples, sample_duration, mode) -> dict
    get_critical_zone(mode) -> tuple

Autor: HPSEC Suite
Versió: 1.0
"""

import numpy as np
from typing import List, Dict, Tuple, Optional

# =============================================================================
# CONSTANTS
# =============================================================================

# Paràmetres del sistema TOC — font única: hpsec_config (secció "sequence")
from hpsec_config import get_config, get_sample_duration, get_toc_cycle_min, get_toc_timeout_sec

TOC_CYCLE_MIN = get_toc_cycle_min()        # Cicle recàrrega xeringa (minuts)
TOC_TIMEOUT_SEC = get_toc_timeout_sec()    # Duració del timeout (segons)
TOC_TIMEOUT_MIN = TOC_TIMEOUT_SEC / 60     # ~1.23 min

# Durades típiques de mostra
SAMPLE_DURATION_CURRENT = get_sample_duration("COLUMN")  # Duració actual (min)
SAMPLE_DURATION_OPTIMAL = TOC_CYCLE_MIN    # Duració òptima = cicle TOC (deriva 0)

# Zones cromatograma per mode
ZONES = {
    "COLUMN": {
        "EARLY":    {"start": 0,  "end": 5,  "severity": "WARNING",  "name": "Pre-pic"},
        "BioP":     {"start": 5,  "end": 18, "severity": "CRITICAL", "name": "Biopolimers"},
        "HS":       {"start": 18, "end": 23, "severity": "CRITICAL", "name": "Acids Humics"},
        "BB":       {"start": 23, "end": 30, "severity": "CRITICAL", "name": "Building Blocks"},
        "SB":       {"start": 30, "end": 40, "severity": "WARNING",  "name": "Small BB"},
        "LMW":      {"start": 40, "end": 70, "severity": "INFO",     "name": "Low MW"},
        "POST_RUN": {"start": 70, "end": 999,"severity": "OK",       "name": "Post-run"},
    },
    "BP": {
        "MAIN":     {"start": 0,  "end": 4,  "severity": "CRITICAL", "name": "Pic Principal"},
        "TAIL":     {"start": 4,  "end": 8,  "severity": "WARNING",  "name": "Cua"},
        "POST_RUN": {"start": 8,  "end": 999,"severity": "OK",       "name": "Post-run"},
    }
}

# Rang crític per mode (zona on NO volem timeouts)
CRITICAL_ZONE = {mode: tuple(get_config().get("planner", mode, "zone_min"))
                 for mode in ZONES}


# =============================================================================
# FUNCIONS PÚBLIQUES
# =============================================================================

def injection_names(count, mode, controls=True, duplicates=True):
    """Plantilles de treball basades en 303 i 307–308. El recompte exclou els controls."""
    cfg = get_config().get("planner")
    if mode not in ("COLUMN", "BP") or not isinstance(count, int) or count < 1:
        raise ValueError("Revisa el mètode i el nombre de mostres")
    prefix = list(cfg["prefix"]) if controls else []
    suffix = (["NaOH"] if mode == "COLUMN" else []) + cfg["suffix"] if controls else []
    reps = cfg["replicates"] if duplicates else 1
    limit = (cfg["max_lines"] - len(prefix) - len(suffix)) // reps
    if count > limit:
        raise ValueError(f"Màxim de {limit} mostres amb aquesta plantilla")
    samples = [f"Mostra {i} · R{r}" for i in range(1, count + 1)
               for r in range(1, reps + 1)]
    return prefix + samples + suffix


def plan(lines, first, period, duration, before, after, uncertainty, *, startup=False, protect=None):
    """Segons enters. first és l'inici de la recàrrega referit al zero DOC de la primera injecció.
    Cada línia conté nom, interval entre injeccions i finestra sensible en segons.
    En arrencada no existeix cap recàrrega anterior a la primera.
    """
    cfg=get_config().get("planner")
    values=(first,period,duration,before,after,uncertainty)
    if (not all(isinstance(v,int) for v in values) or not 0<len(lines)<=cfg["max_lines"]
            or not cfg["min_period_s"]<=period<=cfg["max_period_s"]
            or not 0<duration<period or min(before,after,uncertainty)<0):
        raise ValueError("Revisa el cicle, la durada i el nombre d'injeccions")
    pre,post=before+uncertainty,duration+after+uncertainty
    # Fer una volta completa. En cas d'empat, triar la primera hora possible.
    waits=np.arange(period,dtype=np.int64)
    risks=np.zeros(period,dtype=int)
    rows=[]
    start=0
    for i,(name,step,left,right) in enumerate(lines,1):
        if not name or not 0<step<=cfg["max_interval_s"] or not 0<=left<right<=step:
            raise ValueError(f"Línia {i} · revisa la durada i la zona sensible")
        # Intervals semioberts. Una recàrrega iniciada abans també pot afectar la finestra.
        limit=start+left+waits-post
        k=(limit-first)//period+1
        if startup:
            k=np.maximum(k,0)
        hits=first+k*period < start+right+waits+pre
        if protect is None or protect(name):
            risks+=hits
        j=(start-post-first)//period+1
        if startup:
            j=max(0,j)
        events=list(range(first+j*period,start+step+pre,period))
        collisions=[t for t in events if t+post>start+left and t-pre<start+right]
        assert bool(hits[0])==bool(collisions)
        rows.append(dict(name=name,start=start,step=step,zone=(left,right),
                         events=events,collisions=collisions))
        start+=step
    wait=int(risks.argmin())
    return dict(rows=rows,risks=int(risks[0]),wait=wait,best_risks=int(risks[wait]),end=start)


def sequence_plan(lines, first, period, duration, before, after, uncertainty, *,
                  startup, insert_blanks):
    """Protegir les mostres i el KHP. Els controls afectats continuen marcats."""
    def protected(name):
        return name.startswith(("Mostra ", "KHP"))

    def evaluate(items):
        return plan(items, first, period, duration, before, after, uncertainty,
                    startup=startup, protect=protected)

    base = evaluate(lines)
    base.update(initial_risks=base["risks"], blanks=[], feasible=True)
    if not insert_blanks or not base["risks"]:
        return base

    # Amb una cadència única, ocupar el primer lloc vàlid de cada injecció
    # minimitza els blancs. Cap solució no pot avançar aquest prefix.
    step = lines[0][1]
    if any(line[1] != step for line in lines):
        raise ValueError("Els blancs requereixen un interval HPLC uniforme")
    limit = get_config().get("planner")["max_lines"]
    blanks, scheduled = [], []
    for name, _, left, right in lines:
        if protected(name):
            while True:
                start = len(scheduled) * step
                lower = start + left - duration - after - uncertainty
                k = (lower - first) // period + 1
                if startup:
                    k = max(0, k)
                if first + k * period >= start + right + before + uncertainty:
                    break
                if len(lines) + len(blanks) >= limit:
                    base["feasible"] = False
                    return base
                blanks.append((len(scheduled) + 1, name))
                scheduled.append(("MQ extra", step, left, right))
        scheduled.append((name, step, left, right))
    result = evaluate(scheduled)
    result.update(initial_risks=base["risks"], blanks=blanks, feasible=True,
                  wait=base["wait"], best_risks=base["best_risks"])
    return result


def get_zones(mode: str = "COLUMN") -> Dict:
    """Retorna les zones per al mode especificat."""
    return ZONES.get(mode.upper(), ZONES["COLUMN"])


def get_critical_zone(mode: str = "COLUMN") -> Tuple[float, float]:
    """Retorna el rang crític (start, end) per al mode."""
    return CRITICAL_ZONE.get(mode.upper(), CRITICAL_ZONE["COLUMN"])


def predict_timeout_position(sample_num: int, t0: float,
                              sample_duration: float = SAMPLE_DURATION_CURRENT) -> Optional[float]:
    """
    Prediu la posició del timeout dins d'una mostra.

    Mètode: Calcula temps absoluts i troba si algun timeout cau dins la mostra.

    Args:
        sample_num: Número de mostra (1, 2, 3...)
        t0: Temps del primer timeout (min des de l'inici de la seqüència)
        sample_duration: Duració de cada mostra (min)

    Returns:
        Posició del timeout dins la mostra (min), o None si no hi ha timeout
    """
    # Temps d'inici i final d'aquesta mostra
    sample_start = (sample_num - 1) * sample_duration
    sample_end = sample_num * sample_duration

    # Buscar si algun timeout cau dins aquest rang
    # Els timeouts ocorren a: t0, t0 + 77.2, t0 + 2*77.2, ...
    # Primer timeout després de sample_start
    if t0 >= sample_start:
        first_timeout_after_start = t0
    else:
        # Quants cicles complets han passat?
        cycles = np.ceil(round((sample_start - t0) / TOC_CYCLE_MIN, 10))
        first_timeout_after_start = max(sample_start, t0 + cycles * TOC_CYCLE_MIN)

    # Si aquest timeout cau dins la mostra, retornar la posició relativa
    if first_timeout_after_start < sample_end:
        pos_in_sample = first_timeout_after_start - sample_start
        return pos_in_sample

    return None


def predict_timeouts(n_samples: int, sample_duration: float = SAMPLE_DURATION_CURRENT,
                     t0: float = 40.0, mode: str = "COLUMN") -> List[Dict]:
    """
    Prediu els timeouts per a tota una seqüència.

    Args:
        n_samples: Nombre de mostres a la seqüència
        sample_duration: Duració de cada mostra (min)
        t0: Temps del primer timeout dins la primera mostra (min)
        mode: "COLUMN" o "BP"

    Returns:
        Llista de dicts amb info de cada mostra:
        - sample: número de mostra
        - timeout_pos: posició del timeout (min) o None
        - zone: zona afectada
        - severity: severitat (CRITICAL, WARNING, INFO, OK)
        - in_critical: bool si està en zona crítica
    """
    results = []
    zones = get_zones(mode)
    critical_start, critical_end = get_critical_zone(mode)

    for i in range(1, n_samples + 1):
        pos = predict_timeout_position(i, t0, sample_duration)

        # Determinar zona
        zone_name = "POST_RUN"
        severity = "OK"

        if pos is not None:
            for zname, zdata in zones.items():
                if zdata["start"] <= pos < zdata["end"]:
                    zone_name = zname
                    severity = zdata["severity"]
                    break

        in_critical = pos is not None and critical_start <= pos < critical_end

        results.append({
            "sample": i,
            "timeout_pos": pos,
            "zone": zone_name,
            "severity": severity,
            "in_critical": in_critical,
        })

    return results


def calculate_statistics(predictions: List[Dict]) -> Dict:
    """
    Calcula estadístiques d'una predicció.

    Returns:
        Dict amb: total, critical_count, critical_pct, by_zone, by_severity
    """
    total = len(predictions)
    critical = sum(1 for p in predictions if p["in_critical"])

    by_zone = {}
    by_severity = {"CRITICAL": 0, "WARNING": 0, "INFO": 0, "OK": 0}

    for p in predictions:
        zone = p["zone"]
        by_zone[zone] = by_zone.get(zone, 0) + 1
        by_severity[p["severity"]] += 1

    return {
        "total": total,
        "critical_count": critical,
        "critical_pct": (critical / total * 100) if total > 0 else 0,
        "ok_count": total - critical,
        "ok_pct": ((total - critical) / total * 100) if total > 0 else 0,
        "by_zone": by_zone,
        "by_severity": by_severity,
    }


def recommend_blank_injections(predictions: List[Dict], mode: str = "COLUMN") -> List[Dict]:
    """
    Recomana injeccions de MQ/NaOH per evitar timeouts en zona crítica.

    La idea és: si el timeout cau en zona crítica a la mostra X,
    inserir un blanc (MQ o NaOH) abans desplaça el timeout.

    Returns:
        Llista de recomanacions amb: sample_before, reason, action
    """
    recommendations = []
    critical_samples = [p for p in predictions if p["in_critical"]]

    if not critical_samples:
        return recommendations

    # Agrupar consecutius
    groups = []
    current_group = []

    for p in critical_samples:
        if not current_group or p["sample"] == current_group[-1]["sample"] + 1:
            current_group.append(p)
        else:
            if current_group:
                groups.append(current_group)
            current_group = [p]
    if current_group:
        groups.append(current_group)

    # Per cada grup, recomanar injecció de blanc abans del primer
    for group in groups:
        first_sample = group[0]["sample"]
        last_sample = group[-1]["sample"]

        if len(group) == 1:
            reason = f"Timeout en zona crítica a mostra {first_sample}"
        else:
            reason = f"Timeouts en zona crítica mostres {first_sample}-{last_sample}"

        recommendations.append({
            "insert_before": first_sample,
            "samples_affected": [p["sample"] for p in group],
            "reason": reason,
            "action": f"Injectar MQ o NaOH abans de mostra {first_sample}",
            "effect": "Desplaça timeout fora de zona crítica"
        })

    return recommendations


def find_optimal_t0(n_samples: int, sample_duration: float = SAMPLE_DURATION_CURRENT,
                    mode: str = "COLUMN") -> Dict:
    """
    Troba el T0 òptim que minimitza timeouts en zona crítica.

    Returns:
        Dict amb: best_t0, best_critical_pct, worst_t0, worst_critical_pct
    """
    best_t0 = 0
    best_critical = 100
    worst_t0 = 0
    worst_critical = 0

    # Escanejar tots els T0 possibles
    for t0 in np.arange(0, TOC_CYCLE_MIN, 0.5):
        predictions = predict_timeouts(n_samples, sample_duration, t0, mode)
        stats = calculate_statistics(predictions)

        if stats["critical_pct"] < best_critical:
            best_critical = stats["critical_pct"]
            best_t0 = t0

        if stats["critical_pct"] > worst_critical:
            worst_critical = stats["critical_pct"]
            worst_t0 = t0

    return {
        "best_t0": best_t0,
        "best_critical_pct": best_critical,
        "worst_t0": worst_t0,
        "worst_critical_pct": worst_critical,
    }


def optimize_sequence(n_samples: int, sample_duration: float = SAMPLE_DURATION_CURRENT,
                      mode: str = "COLUMN", current_t0: Optional[float] = None) -> Dict:
    """
    Proporciona recomanacions d'optimització per una seqüència.

    Args:
        n_samples: Nombre de mostres
        sample_duration: Duració actual de mostra (min)
        mode: "COLUMN" o "BP"
        current_t0: T0 actual (si es coneix)

    Returns:
        Dict amb recomanacions i prediccions
    """
    # Predicció amb paràmetres actuals
    current_predictions = None
    current_stats = None
    if current_t0 is not None:
        current_predictions = predict_timeouts(n_samples, sample_duration, current_t0, mode)
        current_stats = calculate_statistics(current_predictions)

    # Trobar T0 òptim amb duració actual
    optimal_current = find_optimal_t0(n_samples, sample_duration, mode)

    # Predicció amb duració òptima (77.2 min)
    optimal_duration = find_optimal_t0(n_samples, SAMPLE_DURATION_OPTIMAL, mode)

    # Calcular delay recomanat
    # Si usem 77.2 min, el timeout sempre cau a T0 (deriva = 0)
    # Volem T0 > zona_crítica
    critical_start, critical_end = get_critical_zone(mode)
    recommended_t0 = critical_end + 5  # 5 min de marge

    # Delay necessari després del flush per aconseguir T0 desitjat
    # Això depèn de quan es va fer l'últim cicle TOC

    result = {
        "mode": mode,
        "n_samples": n_samples,
        "sample_duration": sample_duration,

        # Situació actual
        "current": {
            "t0": current_t0,
            "predictions": current_predictions,
            "stats": current_stats,
        } if current_t0 is not None else None,

        # Optimització amb duració actual
        "optimal_with_current_duration": {
            "best_t0": optimal_current["best_t0"],
            "critical_pct": optimal_current["best_critical_pct"],
            "worst_t0": optimal_current["worst_t0"],
            "worst_critical_pct": optimal_current["worst_critical_pct"],
        },

        # Optimització amb duració 77.2 min
        "optimal_with_77min": {
            "duration": SAMPLE_DURATION_OPTIMAL,
            "best_t0": optimal_duration["best_t0"],
            "critical_pct": optimal_duration["best_critical_pct"],
            "recommended_t0": recommended_t0,
            "deriva": 0,  # Amb 77.2 min, la deriva és 0
        },

        # Recomanacions
        "recommendations": [],
    }

    # Generar recomanacions
    if sample_duration != SAMPLE_DURATION_OPTIMAL:
        result["recommendations"].append({
            "type": "DURATION",
            "message": f"Canviar duració de mostra de {sample_duration:.1f} a {SAMPLE_DURATION_OPTIMAL} min",
            "benefit": "Elimina la deriva - timeout sempre a la mateixa posició",
            "priority": "HIGH",
        })

    if current_t0 is not None and current_stats and current_stats["critical_pct"] > 20:
        result["recommendations"].append({
            "type": "DELAY",
            "message": f"Ajustar delay inicial per obtenir T0 ≈ {recommended_t0:.0f} min",
            "benefit": f"Reduiria timeouts crítics de {current_stats['critical_pct']:.0f}% a ~0%",
            "priority": "HIGH",
        })

    result["recommendations"].append({
        "type": "WAIT",
        "message": "Esperar 3-5 min després del flush abans d'iniciar seqüència",
        "benefit": "Permet estabilització i control del T0",
        "priority": "MEDIUM",
    })

    return result


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("PLANIFICADOR DE SEQÜÈNCIES HPSEC")
    print("=" * 60)

    # Exemple: seqüència de 29 mostres, duració actual
    n = 29
    duration = SAMPLE_DURATION_CURRENT
    t0 = 40.0

    print(f"\nSeqüència: {n} mostres, {duration} min/mostra, T0={t0} min")
    print(f"Mode: COLUMN")

    # Predicció
    predictions = predict_timeouts(n, duration, t0, "COLUMN")
    stats = calculate_statistics(predictions)

    print(f"\nResultats:")
    print(f"  Timeouts en zona crítica: {stats['critical_count']}/{stats['total']} ({stats['critical_pct']:.1f}%)")
    print(f"  Timeouts OK: {stats['ok_count']}/{stats['total']} ({stats['ok_pct']:.1f}%)")

    print(f"\nPer zona:")
    for zone, count in stats['by_zone'].items():
        print(f"  {zone}: {count}")

    # Optimització
    print("\n" + "=" * 60)
    print("OPTIMITZACIÓ")
    opt = optimize_sequence(n, duration, "COLUMN", t0)

    print(f"\nAmb duració actual ({duration} min):")
    print(f"  Millor T0: {opt['optimal_with_current_duration']['best_t0']:.1f} min → {opt['optimal_with_current_duration']['critical_pct']:.1f}% crítics")
    print(f"  Pitjor T0: {opt['optimal_with_current_duration']['worst_t0']:.1f} min → {opt['optimal_with_current_duration']['worst_critical_pct']:.1f}% crítics")

    print(f"\nAmb duració òptima ({SAMPLE_DURATION_OPTIMAL} min):")
    print(f"  Millor T0: {opt['optimal_with_77min']['best_t0']:.1f} min → {opt['optimal_with_77min']['critical_pct']:.1f}% crítics")
    print(f"  T0 recomanat: {opt['optimal_with_77min']['recommended_t0']:.1f} min")

    print("\nRecomanacions:")
    for rec in opt['recommendations']:
        print(f"  [{rec['priority']}] {rec['message']}")
