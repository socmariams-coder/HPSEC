"""Indicadors del registre actiu. Lectura del MasterFile verificat, sense escriptura."""
from pathlib import Path
from statistics import median
from html import escape
import hashlib,math,logging


def number(x):
    return isinstance(x,(float,int)) and math.isfinite(x)


def stats(values):
    if not values:
        return "Sense dades"
    from hpsec_display import ppb
    def fmt(x):
        return ppb(x)
    if fmt(min(values))==fmt(max(values)):
        return fmt(values[0])+" ppb"
    return fmt(median(values))+" ppb · "+fmt(min(values))+"–"+fmt(max(values))


def inorganic(seq, master, spans):
    filename=master.get("filename") or master.get("path")
    expected=(master.get("fingerprint") or {}).get("sha256")
    if not filename or not expected or not spans:
        return []
    path=Path(seq)/Path(filename).name
    if not path.is_file():
        return []
    try:
        import openpyxl
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            return []
        book=openpyxl.load_workbook(path,read_only=True,data_only=True)
        try:
            rows=book["2-TOC"].iter_rows(values_only=True,max_row=max(b for a,b in spans))
            column=None
            values=[]
            for i,row in enumerate(rows,1):
                if column is None:
                    column=next((k for k,v in enumerate(row) if str(v).upper().replace(" ","")=="IC(PPB)"),None)
                elif column<len(row) and number(row[column]) and any(a<=i<=b for a,b in spans):
                    values.append(row[column])
            return values
        finally:
            book.close()
    except Exception:
        logging.getLogger(__name__).warning("No s’ha pogut llegir el carboni inorgànic",exc_info=True)
        return []


def touches(a,b,windows):
    return any(b==left or a==left-1 or left<=a and b<=right for left,right in windows)


def summary(seq,m):
    reps=[r for s in m.get("samples",[]) for r in s.get("replicas",[])]
    if not reps:return ""
    methods=list(dict.fromkeys((r.get("injection") or {}).get("method") for r in reps))
    methods=" · ".join(str(x) for x in methods if x) or "Sense mètode registrat"
    direct=[r.get("direct") or {} for r in reps if not r.get("source_seq") or r["source_seq"]==Path(seq).name]
    base=[d["baseline"] for d in direct if number(d.get("baseline"))]
    spans=[(d["row_start"],d["row_end"]) for d in direct if isinstance(d.get("row_start"),int) and isinstance(d.get("row_end"),int)]
    events=list({(e["toc_row_before"],e["toc_row_after"]):e for e in m.get("seq_timeouts") or []
                 if number(e.get("toc_row_before")) and number(e.get("toc_row_after"))}.values())
    active=[e for e in events if touches(e["toc_row_before"],e["toc_row_after"],spans)]
    duration=[e['duration_sec'] for e in active if number(e.get('duration_sec'))]
    count=str(len(active)) if spans and "seq_timeouts" in m else "Sense dades"
    if duration:count+=f" · {median(duration):g} s de mediana".replace(".",",")
    ic=inorganic(seq,m.get("master_file") or {},spans)
    fields=[("Mètode HPLC",methods),("Timeouts a les injeccions o a l’inici",count),("Línia base TOC",stats(base)),("Carboni inorgànic (IC)",stats(ic))]
    cells="".join(f"<div><small>{key}</small><br><b>{escape(value)}</b></div>" for key,value in fields)
    return ('<section id="qc"><div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:14px">'
            '<b style="color:#006e69">QA/QC</b>'+cells+'</div><details><summary>Detall dels controls</summary>'
            f'<p>Mediana i rang de la línia base de {len(base)} injeccions i de {len(ic)} lectures d’IC del full 2-TOC. '
            f'El registre complet conté {len(events)} interrupcions. N’hi ha {len(events)-len(active)} fora dels trams comptats.</p>'
            '</details></section>')
