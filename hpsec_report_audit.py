"""Traçabilitat de l'informe i comprovació de la instantània publicada."""
import hashlib
import json
from pathlib import Path
from hpsec_decisions import folder,read,file_hash


def fingerprint(seq):
    from hpsec_config import get_config
    from hpsec_version import ANALYSIS_ENGINE_VERSION
    import hpsec_calibrate as hc
    data=folder(seq)
    inputs={k:file_hash(data/k) for k in ("import_manifest.json","calibration_result.json",
            "analysis_result.json","user_decisions.json","user_notes.json","khp_measured_delay.json")}
    inputs["windows"]=get_config().config.get("time_fractions")
    inputs["engine"]=ANALYSIS_ENGINE_VERSION
    from hpsec_version import SUITE_VERSION
    inputs["report"]=[4,SUITE_VERSION]
    inputs["registry"]=file_hash(Path(hc.get_calibration_reference_path())) if hc.get_calibration_reference_path() else None
    meta=read(data/"import_manifest.json",{}).get("master_file") or {}
    filename=meta.get("filename") or meta.get("path")
    if filename:
        inputs["master"]=file_hash(Path(seq)/Path(filename).name)
    return hashlib.sha256(json.dumps(inputs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def calibration(seq,m,c,mode):
    from gui.models.calibration_review import calibration_run,draft,local_controls
    name=Path(seq).name
    samples={p.get("name"):{"sample_type":p.get("sample_type") or p.get("type")} for p in m.get("samples",[])}
    if not calibration_run(name,samples) or not c or mode not in ("COLUMN","BP"):
        return None
    controls=local_controls(dict(seq_name=name,method=mode),str(seq))
    for k,g in samples.items():
        g["khp_control"]=controls.get(k)
    return draft(samples,mode)


def calibration_html(run,seq,mode,table,text):
    from hpsec_results import curve_context
    from hpsec_report_charts import num
    rows,fit=run
    ctx=curve_context(str(seq),mode)
    note="Sense ajust vàlid. Calen dues masses diferents i un pendent positiu."
    if fit:
        a,b=fit["rf_mass_cal"],fit["intercept"]
        levels=[r["mass"] for r in rows if r["area"]]
        quality="Només dues masses. No es pot avaluar la linealitat." if fit["n_levels"]==2 else "R² "+num(fit["r2"],5)
        note=(f"Àrea = {num(a)} × µg C {'−' if b<0 else '+'} {num(abs(b))} · {quality}"
              f"<br>Tram ajustat {num(min(levels),3)} – {num(max(levels),3)} µg C · {len(levels)} de {len(rows)} patrons")
        if any(r["mass"] and r["mass"]<min(levels) for r in rows):
            note+=" · Tram baix sense validar"
    return ('<section><h2>Calibració KHP · proposta local</h2><p>Règim '+text(ctx.get("regime_id"))+
        ' · Mínims quadrats sense ponderar amb intercept lliure</p><p><b>'+note+'</b></p>'+
        fit_plot(rows,fit)+table(["Patró","ppm C","µL","µg C","Rèpliques","Àrea DOC","Residu","ppm ajust","Error %","Decisió"],
        [[r["name"],r["control"].get("nominal_ppm"),r["control"].get("volume_uL"),r["mass"],
          " + ".join("R"+str(x) for x in r["control"].get("contributors",[])),r["area"],r["residual"],
          r["back_ppm"],r["bias_pct"],r["status"]] for r in rows])+
        '<p>L’error és intern a l’ajust. Exportar aquesta proposta no activa cap recta.</p></section>')


def origin_html(ctx,table,text):
    import hpsec_calibrate as hc
    from hpsec_report_charts import num
    if not ctx.get("id"):
        return ""
    lines=[f"<p>Pendent {num(ctx.get('rf'),4)} · Intercept {num(ctx.get('intercept'),4)} · Vigència des de {text(ctx.get('valid_from'))}</p>"]
    approval=ctx.get("approval")
    if approval:
        lines.append("<p>Confirmació retrospectiva · "+text(approval.get("timestamp"))+" · "+text(approval.get("reason"))+"</p>")
    ref=hc.load_calibration_reference() or {}
    cal=next((x for x in ref.get("calibrations",[]) if x.get("id")==ctx["id"]),{})
    points=(cal.get("source") or {}).get("khp_points",[])
    dates=ctx.get("source_dates") or {}
    if points:
        lines.append(table(["Seqüència","Data","ppm C","µL","Rèpliques","Àrea DOC","Identificador"],
                 [[p["seq"],p["date"],p["ppm"],p["volume"]," + ".join("R"+str(x) for x in p["replicas"]),
                   p["area"],p.get("cal_id")] for p in points]))
    elif ctx.get("sources"):
        lines.append(table(["Seqüència d’origen","Adquisició"],[[s,dates.get(s)] for s in ctx["sources"]]))
    return "".join(lines)



def export_data(seq,parent):
    from tempfile import TemporaryDirectory
    from hpsec_sequence_report import current_report,level_on_disk
    from hpsec_analyze import load_analysis_result
    from hpsec_fair import generate_data_package
    from hpsec_utils import _atomic_write_json
    from hpsec_workflow import same_sequence
    if not current_report(seq) or level_on_disk(seq)!=5:
        raise ValueError("Actualitza l’informe abans de desar les dades.")
    stamp=fingerprint(seq)
    a=load_analysis_result(str(seq))
    if (not a or a.get("quantification_pending",True) or not same_sequence(a.get("seq_path"),seq)
            or not any(g.get("sample_type")=="SAMPLE" for g in a["samples_grouped"].values())):
        raise ValueError("Cal revisar la quantificació de les mostres.")
    dest=Path(parent)/(Path(seq).name+"_dades")
    if dest.exists():
        raise FileExistsError("Ja existeix el paquet. Tria una altra carpeta.")
    with TemporaryDirectory(dir=parent) as tmp:
        package=Path(tmp)/"data"
        generate_data_package(a["samples_grouped"],str(package),mode=a["method"],
                              seq_path=str(seq),seq_name=Path(seq).name)
        status=read(folder(seq)/"review_result.json")
        _atomic_write_json(package/"informe.json",dict(versions=status.get("versions"), report_sha256=status["report_sha256"],
            analysis_revision=a.get("analysis_revision"),curve=a.get("curve_context"),
            provisional=status.get("n_provisional"),confirmed=status.get("n_confirmed")),ensure_ascii=False)
        if stamp!=fingerprint(seq) or not current_report(seq):
            raise ValueError("Els resultats han canviat. Torna a generar el paquet.")
        package.rename(dest)
    return dest


def fit_plot(rows,fit):
    """Representar l’ajust guardant els límits reals de les masses incloses."""
    if not fit:
        return ""
    from html import escape
    from hpsec_report_charts import num
    valid=[r for r in rows if r["area"]]
    lo,hi=valid[0]["mass"],valid[-1]["mass"]
    a,b=fit["rf_mass_cal"],fit["intercept"]
    top=max(a*hi+b,max(r["area"] for r in valid))
    bottom=min(0,a*lo+b)
    def x(v):return 90+630*v/hi
    def y(v):return 211-180*(v-bottom)/(top-bottom)
    svg=['<svg style="max-width:900px;width:100%;display:block" viewBox="0 0 780 263" role="img" aria-label="Àrea del KHP segons la massa injectada">',
         '<text x="12" y="16">Àrea DOC</text><text x="380" y="255" text-anchor="middle">Carboni injectat (µg C)</text>']
    for i in range(5):
        val=bottom+i*(top-bottom)/4
        svg.append(f'<path d="M90 {y(val)}h650" stroke="#d8e6e9"/><text x="81" y="{y(val)+4}" text-anchor="end">{num(val,0)}</text>')
    for i in range(6):
        val=i*hi/5
        svg.append(f'<text x="{x(val)}" y="232" text-anchor="middle">{num(val,2)}</text>')
    svg.append(f'<path d="M{x(lo)} {y(a*lo+b)} L{x(hi)} {y(a*hi+b)}" stroke="#153c54" stroke-width="2"/>')
    for r in valid:
        svg.append(f'<circle cx="{x(r["mass"])}" cy="{y(r["area"])}" r="5" fill="#007f79"><title>{escape(r["name"])} · {num(r["area"])}</title></circle>')
    return "".join(svg)+"</svg>"


def inconsistent(a):
    """Bloquejar una mescla de revisions, fins i tot si la recta general és vigent."""
    ctx=a.get("curve_context") or {}
    for g in a.get("samples_grouped",{}).values():
        q=g.get("quantification") or {}
        if g.get("decision_conflict"):
            return True
        final=q.get("concentration_ppm_direct")
        provisional=q.get("provisional_ppm")
        if final is None and provisional is None and q.get("recovery_pct") is None:
            continue
        if not ctx or q.get("curve")!=ctx or q.get("regime_id")!=ctx.get("regime_id"):
            return True
        if final is not None and (not q.get("valid") or ctx["status"] not in ("applicable","retrospective")):
            return True
        if provisional is not None and (q.get("valid") or ctx["status"]!="review"):
            return True
    return False
