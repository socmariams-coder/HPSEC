"""Visualització local. Cap concentració, àrea ni correcció nova."""
from hpsec_report_context import retrospective_note,baseline_note,signal_note
from html import escape
import math
import json
import re
import numpy as np
from hpsec_temporal import limits
from hpsec_native import doc_axis

COLOURS=("#5e78bd","#00847b","#63bab1","#e28a50","#8b72b5","#c5a352")
TINTS=("#007f79","#df6734","#6046ac","#2965ac")
METHOD={"acceptada":"Acceptada","pendent":"Pendent","rebutjada":"Rebutjada","single":"Individual","mean":"Mitjana","composed":"Composta","control":"Patró",
        "excluded":"Exclosa","pending":"Pendent","auto":"Automàtica","manual":"Manual"}


def num(x,digits=2):
    if x is None or not math.isfinite(float(x)):
        return "—"
    if 0<abs(x)<=.5*10**(-digits):
        return ("&lt; " if x>0 else "&gt; −")+f"{10**(-digits):.{digits}f}".replace(".",",")
    return f"{x:,.{digits}f}".replace(",","\u202f").replace(".",",")


def parts(t,y):
    if t is None or y is None or len(t)<2 or len(t)!=len(y):
        return []
    a=np.asarray([t,y],float).T
    dt=np.diff(a[:,0])
    valid=np.isfinite(a).all(axis=1)
    cuts=np.flatnonzero((dt<=0)|(dt>limits()["gap_factor"]*np.median(dt))|~valid[1:]|~valid[:-1])+1
    return [p for p in np.split(a,cuts) if len(p)>1]


def interval(span):
    unit=10**math.floor(math.log10(span))
    return next(m*unit for m in (1,2,2.5,5,10) if m*unit>=span)


def chart(series,unit,zones=None,zoom=False):
    series=[(label,curves) for label,curves in series if curves]
    if not series:
        return '<p>Sense senyal disponible.</p>'
    xy=np.concatenate([p for _,curves in series for p in curves])
    lo,ymin=xy.min(axis=0)
    hi,ymax=xy.max(axis=0)
    if hi<=lo:
        return ""
    if zoom:
        top=xy[np.argmax(xy[:,1]),0]
        width=(hi-lo)*.085
        lo,hi=max(lo,top-width),min(hi,top+width)
    dy=interval(max(ymax-min(0,ymin),.00001)/5)
    bottom=math.floor(min(0,ymin)/dy)*dy if ymin<-.12*dy else min(0,ymin)
    ceiling=max(dy,math.ceil(ymax/dy)*dy)
    X=lambda v:60+735*(v-lo)/(hi-lo)
    Y=lambda v:264-(v-bottom)*218/(ceiling-bottom)
    svg=[f'<svg data-lo="{lo}" data-hi="{hi}" data-bottom="{bottom}" data-top="{ceiling}" viewBox="0 0 810 308" role="img" aria-label="{escape(unit)}" xmlns="http://www.w3.org/2000/svg">',
         f'<text x="7" y="18" font-weight="600">{escape(unit)}</text>']
    if zones:
        for i,(name,z) in enumerate(zones.items()):
            left,right=max(lo,z["start"]),min(hi,z["end"])
            if right<=left:continue
            colour=COLOURS[i%len(COLOURS)]
            w=X(right)-X(left)
            svg.append(f'<rect x="{X(left):.2f}" width="{w:.2f}" y="29" height="235" fill="{colour}" opacity=".085"/><path d="M{X(left):.2f} 29h{w:.2f}" stroke="{colour}" stroke-width="3"/>')
            if w>len(name)*8:
                svg.append(f'<text x="{X((left+right)/2):.2f}" y="19" text-anchor="middle" style="fill:{colour};font-weight:bold">{escape(name)}</text>')
    dx=interval((hi-lo)/9)
    for x in np.arange(math.ceil(lo/dx)*dx,hi+.0000001,dx):
        tick=f"{x:.3f}".rstrip("0").rstrip(".").replace(".",",")
        svg.append(f'<text x="{X(x):.2f}" y="285" text-anchor="middle">{tick}</text>')
    for y in np.arange(math.ceil(bottom/dy)*dy,ceiling+.01*dy,dy):
        label=f"{y:.5g}".replace(".",",")
        svg.append(f'<path d="M60 {Y(y):.2f}H795" stroke="#cfdddf" stroke-dasharray="4 4"/><text x="51" y="{Y(y)+4:.2f}" text-anchor="end">{label}</text>')
    svg.append('<text x="426" y="305" text-anchor="middle">Temps (min)</text>')
    legend=[]
    for i,(name,curves) in enumerate(series):
        color=TINTS[i%len(TINTS)]
        legend.append(f'<span style="--ink:{color}">{escape(name)}</span>')
        for c in curves:
            pts=c[(c[:,0]>=lo)&(c[:,0]<=hi)]
            if len(pts)<2:continue
            coords=" ".join("%.2f,%.2f"%pt for pt in zip(X(pts[:,0]),Y(pts[:,1])))
            if len(series)==1:
                svg.append(f'<polygon points="{X(pts[0,0]):.2f},{Y(0):.2f} {coords} {X(pts[-1,0]):.2f},{Y(0):.2f}" fill="{color}" opacity=".115"/>')
            dash='stroke-dasharray="5 3"' if i==1 else ''
            svg.append(f'<polyline data-label="{escape(name)}" points="{coords}" {dash} fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>')
    return "".join(svg)+'</svg><div class="key">'+"".join(legend)+'</div>'


def inspector(name,g,q,zones,idx):
    reps=g.get("replicas") or {}
    doc=[];dad=[]
    for key,r in reps.items():
        comp=r.get("timeout_composition") or {}
        y=r.get("y_doc_net_pre_composition") if comp else r.get("y_doc_net")
        axis=doc_axis(dict(r,timeout_composition=None)) if comp else doc_axis(r)
        doc.append(("R"+str(key),parts(axis,y)))
        f=r.get("df_dad") or {}
        dad.append(("R"+str(key),parts(f.get("time (min)"),f.get("254"))))
    sel=g.get("selected") or {}
    kind=q.get("decision")
    value=q.get("concentration_ppm_direct") if q.get("valid") else q.get("provisional_ppm")
    sig=q.get("mean_trace") or q.get("single_trace") or {}
    if kind=="composed":
        sig=((reps.get(sel.get("doc")) or {}).get("timeout_composition") or {}).get("trace") or {}
    used=[p for segment in sig.get("segments",[]) for p in parts(segment.get("t_min"),segment.get("doc"))]
    def pack(curves):
        return [c.round(7).tolist() for c in curves]
    pair={"name":name,"doc":pack(used),"dad":str(sel.get("dad") or ""),
          "method":METHOD.get(kind,"Pendent")+" "+" + ".join("R"+str(x) for x in q.get("contributors",[])),
          "rep":{k:[pack(dc),pack(uv)] for (k,dc),(_,uv) in zip(doc,dad)}}
    payload=json.dumps(pair,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    views=[]
    if used and kind in ("single","mean","composed"):
        views.append(("DOC",[(METHOD[kind]+" · "+" + ".join("R"+str(k) for k in q.get("contributors",[])),used)],"DOC (ppb)",zones))
    views.append(("Rèpliques DOC",doc,"DOC (ppb)",zones))
    if any(v for _,v in dad):
        views.append(("DAD 254",dad,"254 nm (mAU)",zones))
    def distribution(title, area):
        cells=[]
        for i,key in enumerate(zones):
            pct=area.get(key+"_pct")
            if pct is not None:
                cells.append(f'<span style="--ink:{COLOURS[i%len(COLOURS)]}">{escape(key)} <b>{num(pct,1)}%</b></span>')
        if not cells:
            return ""
        return '<div class="key fractions"><b>'+escape(title)+'</b>'+"".join(cells)+'</div>'

    controls=[];plots=[]
    for j,(label,series,unit,windows) in enumerate(views):
        action="let p=this.closest('article');p.querySelectorAll('.view').forEach((v,i)=>v.hidden=i!="+str(j)+");p.querySelectorAll('.switch').forEach(b=>b.setAttribute('aria-pressed',b===this))"
        controls.append(f'<button class="switch" aria-pressed="{str(j==0).lower()}" onclick="{action}">{label}</button>')
        if label=="DOC":
            detail=distribution("Àrea DOC",q.get("doc_areas") or {})
        else:
            channel="A254" if label=="DAD 254" else "DOC"
            detail=""
            for key,curves in series:
                if not curves:
                    continue
                rep=reps.get(key[1:]) or {}
                area=(rep.get("areas") or {}).get(channel) or {}
                chosen=" · seleccionada" if channel=="A254" and str(sel.get("dad"))==key[1:] else ""
                detail+=distribution(f"{channel} · {key}{chosen}",area)
        plots.append('<div class="view" '+('hidden' if j else '')+'><div class="full">'+chart(series,unit,windows)+'</div><div class="near">'+chart(series,unit,windows,True)+'</div>'+detail+'</div>')
    controls.insert(0,'<button class="switch joint" aria-pressed="false">DOC + DAD</button>')
    plots.insert(0,f'<script type="application/json" class="signals">{payload}</script><div class="combined" hidden></div>')
    why=signal_note(q)
    why=re.sub(r"(?<![A-Za-z])(-?\d+)\.(\d+)",lambda m:num(float(m[0]),2).rstrip("0").rstrip(",") if abs(float(m[0]))>=0.005 else m[0].replace(".",","),why)
    if "IRREGULAR_TOP_DIRECT" in why:
        why="Cal revisar el cim irregular del pic DOC abans de quantificar."
    if g.get("decision_conflict"):
        why="El senyal ha canviat. Cal revisar la selecció."
    extra=""
    if kind=="pending" and (q.get("doc_areas") or {}).get("total") is None:
        readings=["R"+escape(str(k))+" · "+num(((r.get("areas") or {}).get("DOC") or {}).get("total")) for k,r in reps.items()]
        extra="<p><b>Àrees DOC de rèplica</b> &nbsp; "+" &nbsp; / &nbsp; ".join(readings)+"<br>Falta seleccionar el senyal per obtenir l’àrea de la mostra.</p>"
    result=("DOC · "+num(value,2)+" ppm"+(" provisionals" if not q.get("valid") else "")) if value is not None else "Àrea pendent" if kind=="pending" and (q.get("doc_areas") or {}).get("total") is None else "Sense concentració"
    return (f'<article id="plot{idx}"><div class="plothead"><h2>{escape(name)}</h2><strong>{result}</strong></div>'
            '<div class="toolbar">'+"".join(controls)+"""<button class="mag" onclick="this.textContent=this.closest('article').classList.toggle('zoom')?'Vista completa':'Ampliar pic'">Ampliar pic</button></div>"""
            +"".join(plots)+'<small>DOC · '+escape(why)+'</small>'+extra+
            f"""<div class="jump"><button onclick="stepSample(-1)" aria-label="Mostra anterior">← Anterior</button><button onclick="showDetails({idx})">Detall de la mostra ↓</button><button onclick="stepSample(1)">Següent →</button></div></article>""")


def overview(groups,a,c,mode,quantified,results=()):
    from hpsec_config import get_config
    zones=(get_config().config.get("time_fractions") or {}) if str(mode).upper()=="COLUMN" else {}
    samples=[(name,g,(g.get("quantification") or {}) if quantified else {}) for name,g in groups.items() if g.get("sample_type")=="SAMPLE"]
    if not samples:return ""
    if zones and quantified:
        bounds=[((q.get("doc_areas") or {}).get("window_balance") or {}).get("bounds") for _,_,q in samples]
        bounds=[b for b in bounds if b]
        if bounds:
            zones={k:dict(start=b[0],end=b[1]) for k,b in bounds[0].items()
                   if k in zones and all(z.get(k)==b for z in bounds)}
    values=[q.get("provisional_ppm") for _,_,q in samples if q.get("provisional_ppm") is not None]
    confirmed=[q.get("concentration_ppm_direct") for _,_,q in samples if q.get("valid") and q.get("concentration_ppm_direct") is not None]
    pending=[n for n,g,q in samples if g.get("decision_conflict") or (q.get("decision")=="pending" and (q.get("doc_areas") or {}).get("total") is None)]
    default=next((i for i,(_,_,q) in enumerate(samples) if (q.get("doc_areas") or {}).get("total")),0)
    stats=[]
    def metric(k,v):
        stats.append(f'<div><small>{k}</small><strong>{v}</strong></div>')
    metric("Mostres",str(len(samples)))
    if quantified:
        metric("DOC confirmat",str(len(confirmed)))
        metric("DOC provisional",str(len(values)))
    metric("Senyals pendents de revisió",str(len(pending)) if quantified else "En revisió")
    vals=values or confirmed
    if vals:
        metric("Rang provisional" if values else "Rang confirmat",f"{num(min(vals),2)} – {num(max(vals),2)} <small>ppm</small>")
    if len(results)==1 and results[0][1] is not None:
        metric("Recuperació KHP provisional" if results[0][2]=="Provisional" else "Recuperació KHP",num(results[0][1],1)+" %")
    out=['<div class="metrics">'+"".join(stats)+'</div>']
    ctx=a.get("curve_context") or {}
    baseline=a.get("baseline_step") or {}
    if quantified and ctx.get("status")=="blocked":
        out.append('<div class="alert"><b>Sense ppm</b> · '+escape(ctx.get("reason") or "Revisa la recta")+'</div>')
    if values and ctx.get("reason"):
        note=retrospective_note(ctx) or ctx["reason"]
        out.append('<div class="alert"><b>DOC provisional</b> · '+escape(note)+'</div>')
    if baseline.get("flag") and zones:
        out.append('<div class="alert" style="background:#edf5fa;color:#22465d;border-color:#528299">'
                   '<b>Línia base</b> · '+escape(baseline_note(baseline))+
                   '<details><summary>Com s’ha estimat el fons?</summary>'+escape(baseline_note(baseline,True))+'</details></div>')
    from hpsec_report_compare import widget
    out.append(widget([(k,z["start"],z["end"],COLOURS[i%len(COLOURS)]) for i,(k,z) in enumerate(zones.items())]))
    out.append('<div class="desk"><div class="graphs">')
    rows=[]
    for i,(name,g,q) in enumerate(samples):
        area=(q.get("doc_areas") or {}).get("total")
        v=q.get("concentration_ppm_direct") if q.get("valid") else q.get("provisional_ppm")
        kind=METHOD.get(q.get("decision"),"Revisió")
        action=f"let p=this.closest('.desk');p.querySelectorAll('article').forEach((a,i)=>a.hidden=i!={i});p.querySelectorAll('.pick').forEach(b=>b.setAttribute('aria-pressed',b===this))"
        tag="*" if v is not None and not q.get("valid") else ""
        strips=[]
        distribution=[(q.get("doc_areas") or {}).get(key+"_pct") for key in zones]
        if distribution and all(v is not None and math.isfinite(v) and v>=0 for v in distribution) and sum(distribution)<=100.01:
            for j,(key,value) in enumerate(zip(zones,distribution)):
                lab=escape(key)+" · "+num(value,1)+"%"
                strips.append(f'<span style="width:{value:.6f}%;background:{COLOURS[j%len(COLOURS)]}" title="{lab}" aria-label="{lab}">'+(num(value,1)+"%" if value>=13 else "")+"</span>")
        strip='<span class="strip">'+"".join(strips)+'</span>' if strips else ""
        rows.append(f'<div class="samplerow"><input class="pin" type="checkbox" aria-label="Superposa {escape(name)}" title="Superposa {escape(name)}"><button class="pick" aria-pressed="{str(i==default).lower()}" onclick="{action}"><b>{escape(name)}</b><span>{kind}</span><span>{"Pendent" if area is None and q.get("decision")=="pending" else num(area)}</span><b>{num(v,2)}{tag}</b>{strip}</button></div>')
        out.append(inspector(name,g,q,zones,i).replace("<article ", "<article hidden " if i!=default else "<article "))
    out.append('</div><aside><h2>Comparació de mostres</h2><small>Tria una fila per canviar de mostra. Marca les caselles per superposar senyals.</small>')
    if zones and quantified:
        keys="".join(f'<span style="--ink:{COLOURS[j%len(COLOURS)]}">{escape(k)}</span>' for j,k in enumerate(zones))
        out.append('<div class="key zonekey" id="fraccions">'+keys+'</div><small>Barres · % de l’àrea DOC. El gris indica àrea sense assignar.</small>')
    out.append('<div class="cols"><span>Mostra</span><span>Senyal</span><span>Àrea DOC</span><span>ppm</span></div><div class="picks">'+"".join(rows)+'</div><button id="unpin" hidden>Treure la superposició</button> ')
    if values:out.append('<small>* Valor provisional.</small>')
    if pending:out.append('<p><b>Revisió pendent</b> · '+escape(", ".join(pending))+'</p>')
    if any("IRREGULAR_TOP_DIRECT" in str(q.get("reason")) for _,_,q in samples):
        out.append("<small>Possible irregularitat al cim del pic. Selecciona la mostra per veure les àrees de cada rèplica.</small>")
    out.append('</aside></div>')
    return "".join(out)
