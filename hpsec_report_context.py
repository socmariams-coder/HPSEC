"""Context de lectura de l'informe. No modifica la quantificació."""
from datetime import date
import math
import re


def retrospective_note(ctx, detail=False):
    if ctx.get("status") != "review":
        return ""
    def day(value):
        return date.fromisoformat(value[:10])
    try:
        start, run = day(ctx["valid_from"]), day(ctx["acquired"])
    except (TypeError, KeyError, ValueError):
        return ""
    if run >= start:
        return ""
    msg = (f"La recta és vigent a partir del {start:%d/%m/%Y}. "
           f"Cal decidir si també és aplicable a la seqüència del {run:%d/%m/%Y}.")
    if detail:
        dates = sorted({v[:10] for v in (ctx.get("source_dates") or {}).values() if v})
        if dates:
            msg += " Els patrons es van mesurar el " + " i el ".join("/".join(x.split("-")[::-1]) for x in dates) + "."
        msg += " A Quantificar, revisa si les condicions analítiques són comparables abans de confirmar l’ús de la recta."
    return msg


def recovery(entry, q, ctx):
    from hpsec_results import source_control
    if source_control(ctx):
        return None,None,"Origen de la recta · sense recuperació independent"
    if entry.get("direct_peaks"):
        from hpsec_khp_history import point,usable
        if not usable(entry) or not point(entry):
            return None,None,"Cal revisar la selecció a Verificar"
    item = q.get("khp_control") or {}
    if (q.get("decision") != "control" or item.get("review") is not False
            or not entry.get("cal_id") or entry["cal_id"] != item.get("cal_id")
            or entry.get("is_outlier") or not item.get("contributors")
            or not ctx.get("regime_id") or q.get("regime_id") != ctx["regime_id"]
            or q.get("curve") != ctx):
        return None, None, "Pendent de revisió"
    area, volume, nominal = (item.get(k) for k in ("peak_area","volume_uL","nominal_ppm"))
    if not all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in (area, volume, nominal)):
        return None, None, "Falten dades del patró"
    selected = (entry.get("selection") or {}).get("selected_replicas") or []
    if (not ctx.get("id")
            or item.get("decision") not in ("auto","manual","acceptada")
            or entry.get("decision") != item["decision"]
            or list(map(str,selected)) != list(map(str,item["contributors"]))
            or (area,volume,nominal) != (entry.get("area"),entry.get("volume_uL"),entry.get("conc_ppm"))
            or not all(isinstance(ctx.get(k),(float,int)) and math.isfinite(ctx[k]) for k in ("rf","intercept"))
            or ctx["rf"]<=0):
        return None, None, "Sense recta confirmada o selecció pendent"
    if ctx.get("status") in ("applicable","retrospective") and q.get("recovery_pct") is not None:
        pct=q["recovery_pct"]
        return nominal*pct/100,pct,"Calculada"
    if ctx.get("status")!="review":
        return None,None,"Sense recta confirmada"
    from hpsec_core import area_to_ppm
    measured = area_to_ppm(area,ctx["rf"],volume,intercept=ctx["intercept"])
    return measured, 100*measured/nominal, "Provisional"


def explain(msg, data, groups):
    if msg.startswith("UIB orfes:"):
        name = msg.split(":",1)[1].split("→")[0].strip()
        return ("Fitxer UIB sense injecció associada", f"{name} queda fora de l’anàlisi. A Importar, comprova si existeix la injecció corresponent abans d’assignar-lo.")
    cut = re.search(r"DADES TRUNCADES:\s*(.+)_R(\d+) \((\d+)pts, ([\d.]+)min",msg)
    if cut:
        name, rep, count, duration = cut.groups()
        note = f"El registre DOC s’acaba als {duration.replace('.',',')} min ({count} punts)."
        sample = next((s for s in data.get("samples",[]) if s.get("name")==name),{})
        q = (groups.get(name) or {}).get("quantification") or {}
        for r in sample.get("replicas",[]):
            key = str(r.get("replica"))
            end = (r.get("direct") or {}).get("t_max")
            if key != rep and end and q.get("decision")=="single" and list(map(str,q.get("contributors",[])))==[key]:
                note += f" El càlcul utilitza només R{key}, que arriba als {end:.1f} min.".replace(".",",",1)
        return f"{name} · R{rep} incompleta", note+" Revisa el registre original abans d’utilitzar aquesta rèplica."
    if "4-TOC_CALC" in msg and "difereixen" in msg:
        count = (data.get("toc_calc_status") or {}).get("n_changed")
        total = sum(len(s.get("replicas",[])) for s in data.get("samples",[]))
        label = f"{count} de {total} injeccions" if count and total>=count else "algunes injeccions"
        return (f"El full 4-TOC_CALC té límits diferents en {label}",
                "La suite ha utilitzat els límits de la importació. A Importar, revisa’ls i, si són correctes, prem «Actualitzar 4-TOC_CALC» per copiar-los al MasterFile.")
    if "MASTERFILE AUTO-CORREGIT" in msg and "G-L" in msg:
        return "Columnes desplaçades al MasterFile", "La suite ha llegit el full 1-HPLC-SEQ a les columnes G–L. Comprova l’assignació de les injeccions a Importar."
    match = re.search(r"el blanc (.+?) \(línia \d+\).*?= (\d+) % de (\S+).*?\(> (\d+) %",msg)
    if match:
        name, pct, ref, limit = match.groups()
        return f"{name} · senyal elevat al blanc", f"L’àrea allunyada de la línia base equival al {pct} % de la referència de {ref} usada en aquest control (llindar {limit} %). Revisa el fons abans d’interpretar el DOC."
    match = re.search(r"Línia base: (.+?) \(línia \d+\) acaba ([+-]\d+)",msg)
    if match:
        return match[1]+" · la línia base no torna al nivell inicial", f"Diferència final respecte de l’inici de {match[2]} unitats de senyal. Revisa la deriva del blanc."
    if msg.startswith("Salt de línia base"):
        return "Línia base elevada", baseline_note(data.get("baseline_step") or {},detail=True)
    return "", msg

def baseline_note(step, detail=False):
    """Distingir el tram detectat de la finestra emprada per estimar el fons."""
    def fmt(x):
        return f"{x:g}".replace(".",",")
    refs=step.get("ref_injections") or []
    source="dels blancs" if step.get("source")=="blancs" else "de les injeccions de referència"
    start,end=step.get("from_min"),step.get("to_min")
    span=f" entre els minuts {fmt(start)} i {fmt(end)}" if start is not None and end is not None else ""
    names=" ("+", ".join(refs)+")" if refs else ""
    msg=f"El senyal mitjà {source}{names} és més alt{span}."
    if detail and step.get("salt_ppm_eq") is None:
        return msg+" No hi ha una estimació fiable del fons en ppm."
    if not detail:
        return msg+" El fons pot afectar la fracció LMW i el DOC total. No s’ha restat cap valor de blanc."
    params=step.get("params") or {}
    low,high=params.get("area_win_from_min"),params.get("area_win_to_min")
    area,ratio,eq=step.get("ref_area_32_77"),step.get("khp_area_per_ppm"),step.get("salt_ppm_eq")
    if None not in (low,high,area,ratio,eq) and ratio>0:
        msg+=(f" Entre els minuts {fmt(low)} i {fmt(high)}, l’àrea mitjana sobre la línia base és de {fmt(area)} ppb·min. "
              f"Amb la referència de {fmt(ratio)} ppb·min per ppm emprada en aquest control, equival a {fmt(round(eq,2))} ppm. "
              "Aquesta estimació correspon a tota la finestra del control. No indica quant cal restar a cada mostra.")
    return msg

def signal_note(q):
    kind=q.get("decision")
    trace=q.get("mean_trace") or q.get("single_trace") or {}
    missing=trace.get("missing_internal_s")
    if kind=="mean" and trace:
        msg="La mitjana només inclou els trams amb dades de totes les rèpliques."
    elif kind=="single" and q.get("contributors") and trace:
        msg="S’ha utilitzat només la rèplica R"+str(q["contributors"][0])+"."
    else:
        return q.get("signal_reason") or q.get("reason") or ""
    if missing:
        msg+=" S’han exclòs "+f"{missing:g}".replace(".",",")+" s sense dades vàlides."
    if q.get("repaired_replicas"):
        msg+=" Pic reparat a "+" i ".join("R"+str(x) for x in q["repaired_replicas"])+"."
    return msg
