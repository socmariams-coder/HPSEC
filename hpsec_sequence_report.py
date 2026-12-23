"""Informe únic i autònom. Llegeix les decisions publicades sense recalcular concentracions."""
from pathlib import Path
import os
import json
import math
import re
from hpsec_report_context import explain, recovery, retrospective_note, signal_note
from hpsec_report_charts import overview,chart,parts,num,METHOD
import tempfile
from html import escape
from datetime import datetime
import hashlib

from hpsec_report_audit import calibration,calibration_html,origin_html,fingerprint,inconsistent
from hpsec_decisions import folder, read, journal, current, exclusive, checkpoint

NAME = "Informe.html"
STEPS = ("Importar","Verificar","Revisar","Quantificar","Exportar")


from hpsec_version import stage_versions, processing_label

def destination(seq):
    return Path(seq)/"RESULTATS"/NAME


def text(x):
    if x is None or x=="":
        return "—"
    if isinstance(x,bool):
        return "Sí" if x else "No"
    if isinstance(x,float):
        return num(x,2)
    if isinstance(x,(dict,list)):
        x=json.dumps(x,ensure_ascii=False)
    if isinstance(x,str):
        x=re.sub(r"(\d\d:\d\d:\d\d)\.\d+",r"\1",x)
        x=re.sub(r"(?<![\w.])-?\d+[.,]\d{4,}(?![\w.])",lambda m:num(float(m.group().replace(",",".")),3),x)
        x=x.replace("IRREGULAR_TOP_DIRECT","cim irregular del DOC")
    return escape(str(x))


def table(headers,rows):
    cells = "".join("<th>"+text(h)+"</th>" for h in headers)
    def cell(header,v):
        if isinstance(v,float):
            precision=2 if "ppm" in header else 1 if "%" in header else 0 if header=="µL" else 2
            return num(v,precision)
        return text(v)
    body = "".join("<tr>"+"".join("<td>"+cell(k,v)+"</td>" for k,v in zip(headers,row))+"</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>" if body else "<p>Sense entrades.</p>"


def trace(segments,label,colour):
    series=[p for t,y in segments for p in parts(t,y)]
    if not series:return ""
    return '<figure>'+chart([(label,series)],"254 nm (mAU)" if "DAD" in label else "DOC (ppb)")+"</figure>"


def review_rows(groups,quantified):
    from hpsec_native import doc_axis
    for name,g in groups.items():
        sel=g.get("selected") or {}
        q=(g.get("quantification") or {}) if quantified else {}
        reps=g.get("replicas") or {}
        rows=[]
        images=[]
        for key,r in reps.items():
            areas=r.get("areas") or {}
            rows.append((key,(r.get("peak_info") or {}).get("t_max"),
                (areas.get("DOC") or {}).get("total"),(areas.get("A254") or {}).get("total"),
                "Sí" if r.get("is_outlier") else "—",
                "Composició" if r.get("timeout_composition") else "Reparació" if r.get("repair_backup") else "—"))
            if g.get("sample_type")!="SAMPLE" and r.get("t_doc") is not None:
                images.append(trace([(doc_axis(r),r.get("y_doc_net"))],"DOC · R"+str(key),"#126f73"))
            dad=r.get("df_dad") or {}
            if g.get("sample_type")!="SAMPLE" and "254" in dad:
                images.append(trace([(dad.get("time (min)"),dad["254"])],"DAD 254 nm · R"+str(key),"#7353a0"))
        selected = q.get("mean_trace") or q.get("single_trace") or {}
        if q.get("decision")=="composed":
            selected=((reps.get(sel.get("doc")) or {}).get("timeout_composition") or {}).get("trace") or {}
        if selected and g.get("sample_type")!="SAMPLE":
            images.insert(0,trace([(s.get("t_min"),s.get("doc")) for s in selected.get("segments",[])],"DOC seleccionat","#184875"))
        why=(sel.get("doc_history") or [{}])[-1].get("reason") or signal_note(q)
        if g.get("decision_conflict"):
            why="Senyal modificat. Cal revisar la selecció."
        decision=q.get("decision") or ("excluded" if sel.get("doc")=="none" else "manual" if sel.get("doc_manual") else "pendent")
        label={"single":"Individual","mean":"Mitjana","composed":"Composta","control":"Patró","excluded":"Exclosa","pending":"Pendent"}.get(decision,decision)
        chosen=" + ".join(str(x) for x in q.get("contributors") or []) or sel.get("doc")
        if g.get("sample_type")=="SAMPLE":
            idx=list(n for n,v in groups.items() if v.get("sample_type")=="SAMPLE").index(name)
            images=[f'<button onclick="showSample({idx})">Veure el cromatograma ↑</button>']
        yield (f'<details class="sample" id="detail-{text(name)}"><summary>{text(name)} · {text(label)} · DOC {text(chosen)} · DAD {text(sel.get("dad"))}</summary>'
               f'<p>{text(why)}</p>'+table(["R","Pic DOC (min)","Àrea DOC de rèplica","Àrea A254","Atípica","Edició"],rows)
               +"".join(images)+"</details>")


def warnings(data,groups=None):
    items=data.get("warnings") or data.get("warnings_structured") or []
    ack=data.get("warnings_confirmed") or {}
    s=""
    if items:
        s=f"<details><summary>Avisos ({len(items)})</summary><ul>"
        for w in items:
            msg=w.get("message") or w.get("label") or w.get("code") if isinstance(w,dict) else w
            title, note = explain(str(msg), data, groups or {})
            s+="<li>"+("<b>"+text(title)+"</b><br>" if title else "")+text(note)+"</li>"
        s+="</ul></details>"
    if ack:
        s+="<p>Avisos revisats · "+text(ack.get("reviewer") if isinstance(ack,dict) else None)+" · "+text(ack.get("user_note") if isinstance(ack,dict) else None)+"</p>"
    return s


STYLE="""li{margin-bottom:10px}.graphs svg{cursor:crosshair;touch-action:pan-y}.readout{display:block;color:#07605c;font-size:14px;text-align:center}.graphs button{margin:2px}.jump{display:flex;justify-content:space-between;align-items:center;margin-top:8px}body{font:16px/1.5 system-ui;background:#f1f5f6;color:#183346;margin:auto;max-width:1180px;padding:24px}
header{background:#12374a;color:white;padding:25px;border-radius:14px}h1{margin:4px 0;font-size:30px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin-top:20px}a{padding:7px 12px;border-radius:6px;background:#264d60;color:#d4e5e9;text-decoration:none}
a.on{background:#d6f3eb;color:#075854}section{margin:18px 0;padding:20px;background:white;border-radius:10px}
h2{font-size:21px;margin:0 0 12px}summary{cursor:pointer;color:#0b6366;font-weight:600;padding:9px}
details{border-top:1px solid #dfe9eb}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e1eaec;padding:9px}td:first-child,th:first-child{text-align:left}
th{background:#eef6f5}figure{margin:15px 0}figcaption,footer{font-size:13px;color:#425969}
svg{width:100%;max-height:160px;background:#f7fafb}input{font:inherit;padding:9px;margin-bottom:12px}
@media print{body{padding:0}section{break-inside:auto}nav,input{display:none}figure,tr{break-inside:avoid}}"""


STYLE+="""
*{box-sizing:border-box}body{max-width:1460px;font-family:Segoe UI,Arial,sans-serif;background:#f3f6f7;padding:18px 3%;color:#163047;font-variant-numeric:tabular-nums}
header{display:flex;align-items:center;gap:22px;background:#102e41;border-radius:12px;padding:13px 24px;color:#d4e4e9;font-size:15px}
.brand{font-weight:700;letter-spacing:1.6px;color:#78dfcd}.brand span{color:#638694;padding:0 6px}
h1{font-size:24px;color:white;margin:0 auto 0 0}h2{font-size:20px;margin:0 0 8px}
.metrics,.graphs,aside,section{background:white;border:1px solid #dce5e8;border-radius:12px}
.metrics{display:flex;margin:14px 0;padding:14px 0;justify-content:space-around;flex-wrap:wrap}
.metrics>div{padding:0 2%;flex:auto;border-left:1px solid #dce5e8}.metrics>div:first-child{border:0}
.metrics strong{display:block;font-size:23px;line-height:1.3}.metrics strong small{font-weight:400}
small{font-size:14px;color:#526b7a}.alert{background:#fff2d9;border-left:4px solid #df9228;color:#704302;padding:12px 18px;font-size:15px;border-radius:6px;margin-bottom:14px}
.desk{display:grid;grid-template-columns:minmax(0,1.73fr) minmax(406px,1fr);gap:14px}.graphs,aside{padding:18px 20px;min-width:0}
.plothead,.toolbar,.key{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.plothead{justify-content:space-between;margin-bottom:10px}
.plothead h2,aside h2{margin:0}.plothead strong{font-size:17px;color:#006c68}
button{color:#284658;cursor:pointer;font:inherit;font-size:14px;background:white;border:1px solid #cfdce1;border-radius:6px;padding:6px 12px}
button:hover{background:#e8f4f3}.mag{margin-left:auto;border-color:#94bcb9;color:#006c68}.switch[aria-pressed=true]{background:#086961;color:white;border-color:#086961}
svg{display:block;max-height:none;background:white;margin-top:12px;width:100%}svg text{font-size:14px;fill:#426071}
.key{justify-content:center;gap:8px 18px;margin:6px auto 8px;font-size:14px}.key span:before{content:'';display:inline-block;width:12px;height:9px;border-radius:2px;background:var(--ink);margin-right:5px}
.fractions{border-top:1px solid #dde6e7;padding-top:10px;font-size:13px;gap:7px 12px}.near,.zoom .full{display:none}.zoom .near{display:block}
.cols,.pick{display:grid;width:100%;grid-template-columns:1.13fr 1.15fr 1fr 1fr;align-items:center;text-align:right;font-size:14px;padding:9px 10px;gap:4px}
.cols{margin-top:12px;font-size:13px;background:#f4f7f8;color:#536976}.pick{border:0;border-bottom:1px solid #edf1f2;border-radius:0;padding:11px 10px}
.cols>*:nth-child(-n+2),.pick>*:nth-child(-n+2){text-align:left}.pick[aria-pressed=true]{background:#dcf4ef;box-shadow:inset 4px 0 #00877e;color:#00574d}
.picks{max-height:380px;overflow:auto;margin-bottom:10px}aside p{font-size:14px;color:#8a491a;margin:8px 0}
nav{margin:15px 0}nav a{font-size:14px}nav a.on{background:#e3efee}nav a:hover{background:#c9e6de}
section{margin:12px 0;scroll-margin-top:12px}section p{font-size:15px;margin:6px 0 10px}th,td{font-size:14px}
details svg{max-width:960px;margin:12px auto}summary{font-size:15px}summary:hover{background:#f2f9f8}
@media(max-width:1020px){.desk{grid-template-columns:1fr}.metrics>div{min-width:125px}.metrics strong{font-size:20px}}
@media(max-width:610px){body{padding:10px 6px}header{flex-wrap:wrap;font-size:13px;gap:8px 14px;padding:12px}.metrics>div{min-width:44%;margin:4px}h1{font-size:20px}
.graphs,aside,section{padding:12px 9px}.cols,.pick{font-size:12px;padding:9px 4px}.toolbar{gap:4px}.toolbar button{font-size:12px;padding:6px}.view{overflow-x:auto}.view svg{min-width:540px}.plothead strong{font-size:15px}}
@media print{.toolbar,nav{display:none}.picks{max-height:none;overflow:visible}.desk{display:block}article[hidden]{display:block}article{break-inside:avoid}*{print-color-adjust:exact}}
"""


STYLE+="""
.barrow{display:flex;align-items:center;font-size:14px;gap:12px;margin:6px 0}
.barrow>b{width:75px}.strip{display:flex;flex:1;background:#e1e8ea;overflow:hidden;border-radius:4px}
.strip span{font-size:13px;font-weight:600;line-height:27px;color:white;text-align:center;white-space:nowrap;overflow:hidden}
.strip span:nth-child(3){color:#0a3939}#fraccions .key{justify-content:start;padding:7px 0}
@media(max-width:610px){.barrow>b{width:54px}.strip span{font-size:11px}}
"""


def render(seq,stage):
    data=folder(seq)
    doc=journal(data)
    m=read(data/"import_manifest.json",{})
    c=read(data/"calibration_result.json",{}) if stage>=2 else {}
    a=read(data/"analysis_result.json",{}) if stage>=3 else {}
    meta=m.get("sequence") or {}
    groups=a.get("samples_grouped") or {}
    mode=meta.get("method") or a.get("method")
    if not m:
        raise ValueError("Primer cal importar la seqüència.")
    if any(v and v!=Path(seq).name for v in (meta.get("name"),c.get("seq_name"),a.get("seq_name"))):
        raise ValueError("Els fitxers desats corresponen a seqüències diferents.")
    if a.get("method") and mode!=a["method"]:
        raise ValueError("El mètode desat no coincideix amb la importació.")
    run=calibration(seq,m,c,mode)
    if run:
        groups={}
        a={}
    quantified=bool(groups and stage>=4 and a.get("quantification_pending") is False)
    invalid=False
    if quantified:
        from hpsec_results import stale
        from hpsec_version import is_analysis_stale
        invalid=(stale(a,str(seq)) or inconsistent(a)
                 or ("analysis_engine_version" in a and is_analysis_stale(a["analysis_engine_version"])))
        quantified=not invalid
    if not quantified:
        a=dict(a,curve_context=None)
        groups={n:dict(g,quantification=None) for n,g in groups.items()}
        if stage>=4 and not run:
            stage=3
    if not groups and stage>2 and not run:
        stage=2 if c else 1
    versions=stage_versions(m,c,a)
    title=text(Path(seq).name)
    day=str((a.get("curve_context") or {}).get("acquired") or meta.get("date") or "")[:10]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}",day):
        day="/".join(day.split("-")[::-1])
    out=[f'<!doctype html><html lang="ca" data-stage="{stage}"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>HPSEC · {title}</title><style>{STYLE}</style>',
         f'<header><div class="brand">{text(processing_label(versions))} <span>/</span> {text(mode)}</div><h1>{title}</h1><div>{text(day)} · {("Informe de seqüència" if stage==5 else STEPS[stage-1])}</div></header>']
    ctx=a.get("curve_context") or {}
    if invalid:
        out.append('<div class="alert">Resultats desactualitzats. Revisa els senyals i torna a quantificar abans de publicar les concentracions.</div>')
    if run:
        out.append(calibration_html(run,seq,mode,table,text))
    controls={}
    if quantified:
        for g in groups.values():
            q=g.get("quantification") or {}
            if not g.get("decision_conflict") and q.get("khp_control"):
                controls[q["khp_control"].get("cal_id")]=q
    results=[recovery(e,controls.get(e.get("cal_id"),{}),ctx) if quantified and any(p.get("local_khp") for p in e.get("direct_peaks") or []) else (None,None,"Pendent de quantificar")
             for e in c.get("calibrations",[])]
    from hpsec_report_qc import summary
    out.append(summary(seq,m))
    out.append(overview(groups,a,c,mode,quantified,results))
    from hpsec_report_navigation import SCRIPT
    out.append(SCRIPT)
    out.append("<nav>")
    sections=("Injeccions","Control KHP","Detall per mostra","Quantificació","Notes i historial")
    for i in ([4,2,1,3,5] if quantified else [2,1,3,4,5] if stage>=2 else [1,2,3,4,5]):
        name=sections[i-1]
        out.append(f'<a href="#s{i}" class="{"on" if i<=stage else ""}">{name}</a>')
    out.append("</nav>")
    def section(i):
        out.append(f'<section id="s{i}"><h2>{sections[i-1]}</h2>')
        if stage<i:
            out.append("<p>Pendent</p></section>")
            return False
        return True
    pos=len(out)
    if section(1):
        rows=[]
        for sample in m.get("samples",[]):
            for r in sample.get("replicas",[]):
                direct=r.get("direct") or {}
                rows.append([sample.get("name"),r.get("replica"),direct.get("row_start"),direct.get("row_end"),
                             direct.get("n_points"),direct.get("baseline"),(r.get("uib") or {}).get("file"),(r.get("dad") or {}).get("file")])
        out.append(f'<p>{len(rows)} injeccions · {len(m.get("seq_timeouts") or [])} interrupcions al registre complet · Retard (min) {text((m.get("toc_assignment") or {}).get("delay"))}</p>')
        out.append(warnings(m,groups if quantified else {})+"<details><summary>Assignació de senyals</summary>"+table(["Mostra","R","Fila inicial","Fila final","Punts DOC","Base","UIB","DAD"],rows)+"</details></section>")
    imports=out[pos:];del out[pos:]
    if section(2):
        rows=[]
        for entry,(measured,pct,state) in zip(c.get("calibrations",[]),results):
            if run:
                state="Ajust local · sense validació independent"
            elif not any(p.get("local_khp") for p in entry.get("direct_peaks") or []):
                state="Integració anterior · torna a Verificar"
            selection=(entry.get("selection") or {}).get("selected_replicas") or []
            from hpsec_khp_history import point,usable
            accepted=usable(entry) and point(entry) is not None
            if not accepted:
                measured=pct=None
                state="Exclòs" if entry.get("decision")=="rebutjada" or entry.get("is_outlier") else "Revisa el patró a Verificar"
            rows.append([entry.get("conc_ppm"),entry.get("volume_uL")," + ".join("R"+str(x) for x in selection) if accepted else None,entry.get("area") if accepted else None,
                         "Exclòs" if entry.get("is_outlier") else METHOD.get(entry.get("decision"),entry.get("decision")),
                         measured,pct,state])
        out.append(table(["KHP nominal (ppm)","µL","Rèpliques","Àrea de pic","Selecció","DOC (ppm)","Recuperació (%)","Estat"],rows))
        if any(state=="Provisional" for _,_,state in results):
            out.append("<p>La recuperació del KHP és provisional perquè s’ha calculat amb la mateixa recta que el DOC de les mostres. El percentatge es calcula abans d’arrodonir les concentracions.</p>")
        for i,e in enumerate(c.get("calibrations",[])):
            peaks=e.get("direct_peaks") or []
            out.append(("<details open>" if not i else "<details>")+"<summary>KHP "+text(e.get("conc_ppm"))+" ppm · rèpliques</summary>"+
                table(["R","Inici","Màxim (min)","Final","Àrea","Reparat"],[[p.get(k) for k in ("replica","start","maximum","end","area","repaired")] for p in peaks])+
                chart([("R"+str(r.get("replica_num")),parts(r.get("t_doc"),r.get("y_doc_repaired") or r.get("y_doc"))) for r in e.get("replicas_info") or []],"DOC (ppb)")+"</details>")
        evidence=[]
        for e in c.get("calibrations",[]):
            for peak in e.get("direct_peaks") or []:
                local=peak.get("local_khp") or {}
                if not local:
                    continue
                evidence.append([e.get("conc_ppm"),peak.get("replica"),local.get("line"),local.get("dad_source"),
                    (local.get("uv") or {}).get("maximum"),(local.get("doc") or {}).get("maximum"),
                    local.get("ratio"),local.get("reason") or "—",e.get("cal_id")])
        if evidence:
            out.append("<details><summary>Traçabilitat del pic KHP</summary>"+table(
                ["ppm C","R","Injecció","Font A254","t A254 (min)","t DOC (min)","DOC/A254","Observació","Identificador"],evidence)+"</details>")
        out.append(warnings(c)+"</section>")
    out.extend(imports)
    if run:
        out.append('<section id="s3"><h2>Revisió dels patrons</h2><p>La proposta local es mostra a la capçalera.</p></section>')
    elif section(3):
        out.append(warnings(a)+'<input type="search" placeholder="Cerca una mostra" aria-label="Cerca una mostra" oninput="document.querySelectorAll(\'.sample\').forEach(e=>e.hidden=!e.querySelector(\'summary\').textContent.toLowerCase().includes(this.value.toLowerCase()))">')
        out.extend(review_rows(groups,quantified))
        out.append("</section>")
    previous=out[pos:];del out[pos:]
    if run:
        out.append('<section id="s4"><h2>Quantificació</h2><p>Seqüència de calibració sense mostres ordinàries.</p></section>')
    elif section(4):
        ctx=a.get("curve_context") or {}
        status={"review":"Pendent de confirmació","retrospective":"Retrospectiva confirmada","applicable":"Vigent","blocked":"Bloquejada"}.get(ctx.get("status"),ctx.get("status"))
        out.append(f'<p>Règim {text(ctx.get("regime_id"))} · Recta {text(ctx.get("id"))} · {text(status)}</p><p>{text(retrospective_note(ctx,True) or ctx.get("reason"))}</p>')
        rows=[]
        out.append(origin_html(ctx,table,text))
        fractions=[]
        balances=[]
        windows=[]
        sources=[]
        for name,g in groups.items():
            if g.get("sample_type")!="SAMPLE":
                continue
            q=g.get("quantification") or {}
            areas=q.get("doc_areas") or {}
            reason=q.get("reason") if q.get("decision") in ("excluded","pending") else signal_note(q)
            if "IRREGULAR_TOP_DIRECT" in str(reason):
                reason="Possible irregularitat al cim del pic. Cal revisar les rèpliques i escollir el senyal DOC."
            rows.append([name,METHOD.get(q.get("decision"),q.get("decision")),areas.get("total"),q.get("concentration_ppm_direct") if q.get("valid") else None,q.get("provisional_ppm"),reason])
            info=areas.get("window_balance") or {}
            if info:
                gaps=info.get("gaps_min") or []
                windows.append([name,info.get("before"),info.get("between"),info.get("after"),
                    " · ".join(f"{l:.2f}–{r:.2f}".replace(".",",") for l,r in gaps) or "Cap"])
            sources.append([name," + ".join("R"+str(x) for x in q.get("contributors") or []),
                q.get("dad_replica") or (g.get("selected") or {}).get("dad"),q.get("volume_uL"),
                " + ".join("R"+str(x) for x in q.get("repaired_replicas") or []) or "—",{"integrated_common_segments":"Segments comuns","single":"Individual"}.get(q.get("area_method"),q.get("area_method"))])
            balance=q.get("fraction_balance") or {}
            values={**(q.get("fractions") or {}),**(balance.get("subzones") or {})}
            names=list(dict.fromkeys([k[:-4] for k in areas if k.endswith("_pct") and k[:-4] in areas]+list(values)))
            for key in names:
                fractions.append([name,key,areas.get(key),areas.get(key+"_pct"),values.get(key) if q.get("valid") else None])
            if balance:
                balances.append([name,balance.get("unassigned_area"),balance.get("unassigned_pct"),balance.get("unassigned_ppm")])
        out.append(table(["Mostra","Decisió","Àrea DOC","DOC (ppm)","Provisional (ppm)","Tractament del senyal"],rows))
        if sources:
            out.append("<details><summary>Procedència dels senyals</summary>"+table(["Mostra","DOC","Rèplica DAD","µL","Reparacions","Integració"],sources)+"</details>")
        if windows and mode!="BP":
            out.append("<details><summary>Àrea exterior i intervals sense cobertura</summary>"+table(["Mostra","Àrea anterior","Entre finestres","Àrea posterior","Sense cobertura (min)"],windows)+"</details>")
        if fractions and mode!="BP":
            out.append("<details><summary>Fraccions</summary>"+table(["Mostra","Fracció","Àrea","%","DOC (ppm)"],fractions)+"</details>")
        if balances:
            out.append("<details><summary>Àrea no assignada a fraccions</summary>"+table(["Mostra","Àrea","%","DOC (ppm)"],balances)+"</details>")
        out.append("</section>")
    if not quantified:
        previous.extend(out[pos:]);del out[pos:]
    out.extend(previous)
    notes=current(doc,"notes").get("sequence",{}).get("value",read(data/"user_notes.json",{}).get("notes",[]))
    out.append('<section id="s5"><h2>Notes i decisions</h2>'+table(["Data","Revisió","Mostra","Nota"],[[n.get(k) for k in ("timestamp","reviewer","sample","note")] for n in notes if isinstance(n,dict)]))
    from hpsec_decisions import history_lines
    out.append("<details><summary>Historial de decisions</summary><ul>"+"".join("<li>"+text(line)+"</li>" for line in history_lines(seq))+"</ul></details></section>")
    if stage==5:
        out.append("<section><p>Informe autocontingut · "+datetime.now().astimezone().strftime("%d/%m/%Y · %H:%M")+"</p></section>")
    out.append('<section><h2>Versions de processament</h2>'+table(
        ["Importar","Verificar","Anàlisi","Motor","Quantificar","Informe"],
        [list(versions.values())])+'<p>El guió indica una etapa sense versió registrada o no aplicable.</p></section>')
    out.append(f'<footer>Revisió de dades · {text(a.get("analysis_revision"))}</footer></html>')
    return "".join(out),stage


def write_report(seq,stage,*,final=False):
    from hpsec_utils import _atomic_write_json
    dest=destination(seq)
    signature=fingerprint(seq)
    content,level=render(seq,stage)
    content=content.replace('data-stage="'+str(level)+'"',f'data-stage="{level}" data-inputs="{signature}"',1)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=dest.parent,prefix=".report-",suffix=".part")
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(content.encode("utf8"))
            stream.flush()
            os.fsync(stream.fileno())
        checkpoint("html_ready")
        if fingerprint(seq)!=signature:
            raise ValueError("Les dades han canviat durant la generació. Actualitza l’informe.")
        os.replace(tmp,dest)
        checkpoint("html_published")
    finally:
        Path(tmp).unlink(missing_ok=True)
    if final:
        a=read(folder(seq)/"analysis_result.json",{})
        groups={n:g for n,g in a.get("samples_grouped",{}).items() if g.get("sample_type")=="SAMPLE"}
        final_count=sum(bool((g.get("quantification") or {}).get("valid")) for g in groups.values()) if level==5 else 0
        provisional=sum((g.get("quantification") or {}).get("provisional_ppm") is not None for g in groups.values()) if level==5 else 0
        excluded=[k for k,g in groups.items() if (g.get("selected") or {}).get("doc")=="none" or g.get("skip_quantification") or g.get("exclude_from_quantification")]
        discarded=[k for k,g in groups.items() if g.get("sample_valid") is False]
        versions=stage_versions(read(folder(seq)/"import_manifest.json",{}),
                                read(folder(seq)/"calibration_result.json",{}) if level>=2 else {},
                                a if level>=3 else {})
        status=dict(versions=versions,success=level==5,seq_name=Path(seq).name,method=a.get("method") or (read(folder(seq)/"import_manifest.json",{}).get("sequence") or {}).get("method"),timestamp=datetime.now().isoformat(),
                    n_exported=len(groups),n_confirmed=final_count,n_provisional=provisional,inputs=signature,n_skipped=len(set(excluded+discarded)),excluded_doc=excluded,
                    discarded_samples=discarded,analysis_revision=a.get("analysis_revision"),
                    report_sha256=hashlib.sha256(content.encode("utf8")).hexdigest(),report=NAME)
        _atomic_write_json(folder(seq)/"review_result.json",status,ensure_ascii=False)
    return dest,level


def level_on_disk(seq):
    path=destination(seq)
    if path.is_file():
        import re
        with path.open(encoding="utf8") as f:
            match=re.search('data-stage="([1-5])"',f.read(160))
        if match:
            return int(match.group(1))
    data=folder(seq)
    if (data/"analysis_result.json").exists():
        return 4
    return 2 if (data/"calibration_result.json").exists() else 1


def refresh(data,stage=None):
    """El derivat es pot regenerar. El desat original ja està confirmat."""
    data=Path(data)
    if data.name!="data" or data.parent.name!="CHECK" or not (data/"import_manifest.json").exists():
        return
    seq=data.parent.parent
    try:
        level=stage or level_on_disk(seq)
        if level==5 and not read(data/"review_result.json",{}).get("success"):
            level=4
        return write_report(seq,level,final=level==5)
    except Exception:
        import logging
        logging.getLogger(__name__).exception("Decisió desada. Cal regenerar l'informe HTML.")


def current_report(seq):
    """Lectura sense escriptures. El nivell d’exportació no valida el DOC."""
    try:
        path=destination(seq)
        data=folder(seq)
        if not path.is_file() or (data/".decisions.pending").exists():
            return False
        with path.open(encoding="utf8") as f:
            if f'data-inputs="{fingerprint(seq)}"' not in f.read(220):
                return False
        level=level_on_disk(seq)
        if level==5:
            status=read(data/"review_result.json",{})
            if not status.get("success") or status.get("report_sha256")!=hashlib.sha256(path.read_bytes()).hexdigest():
                return False
        if level>=4:
            a=read(data/"analysis_result.json",{})
            if a.get("curve_context") and not calibration(seq,read(data/"import_manifest.json",{}),read(data/"calibration_result.json",{}),a.get("method")):
                from hpsec_results import stale
                if stale(a,str(seq)):
                    return False
        return True
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return False


def regenerate(seq,revision=None,final=False):
    data=folder(seq)
    data.mkdir(parents=True,exist_ok=True)
    with exclusive(data):
        journal(data,recover=True)
        a=read(data/"analysis_result.json",{})
        if revision is not None and revision!=a.get("analysis_revision"):
            raise ValueError("Ha canviat l'anàlisi. Torna a obrir la seqüència.")
        level=level_on_disk(seq)
        if final:
            cal=calibration(seq,read(data/"import_manifest.json",{}),read(data/"calibration_result.json",{}),
                            (read(data/"import_manifest.json",{}).get("sequence") or {}).get("method"))
            if cal and level<2 and destination(seq).exists():
                raise ValueError("Cal tornar a verificar els patrons després de la importació.")
            if not cal and destination(seq).exists() and level<3 and a and (
                    (data/"analysis_result.json").stat().st_mtime_ns<=destination(seq).stat().st_mtime_ns):
                raise ValueError("S’ha repetit una etapa anterior. Cal tornar a revisar les mostres.")
            level=5 if level>=2 or not cal else 1
        return write_report(seq,level,final=final or level==5)
