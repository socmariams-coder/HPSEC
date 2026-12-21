"""Publicació explícita del mapa de punts DOC que ha produït la importació."""
from pathlib import Path
import json
import os
import shutil
import tempfile
from datetime import datetime
import numpy as np
import pandas as pd


def capture(data):
    if data.get("is_pack") or data.get("pack_sources"):
        return None
    traces=[]
    seen=set()
    for name,g in data.get("samples",{}).items():
        for key,rep in g.get("replicas",{}).items():
            d=rep.get("direct") or {}
            if d.get("t") is None:
                if d.get("row_start") is not None:
                    return None
                continue
            t=np.asarray(d["t"],dtype=float)
            if not len(t):
                continue
            if not np.all(np.isfinite(t)) or d.get("_toc_rows") is None:
                return None
            line=(rep.get("injection_info") or {}).get("line_num")
            if not line or int(line)<=0 or int(line) in seen:
                return None
            seen.add(int(line))
            rows=list(map(int,d["_toc_rows"][:len(t)]))
            a,b=int(d["row_start"]),int(d["row_end"])
            if len(rows)!=len(t) or rows[0]<a or rows[-1]>b or any(x>=y for x,y in zip(rows,rows[1:])):
                return None
            traces.append(dict(line=int(line),sample=str(name),replica=str(key),start=a,end=b,
                               rows=rows,t=t.tolist(),dad=bool(d.get("_reassigned_by_dad254"))))
    if not traces:
        return None
    calc=(data.get("master_data") or {}).get("toc_calc")
    attrs=getattr(calc,"attrs",{})
    return dict(traces=sorted(traces,key=lambda v:v["line"]),
                delay=attrs.get("net_delay_min"),origin=attrs.get("net_delay_source"))


def point_table(assignment):
    from hpsec_import import TOC_CALC_COLUMNS
    entries=[]
    for part in assignment["traces"]:
        name=f"{part['sample']}_R{part['replica']}"
        entries.extend((int(row),name,float(t),int(part["line"]))
                       for row,t in zip(part["rows"],part["t"],strict=True))
    df=pd.DataFrame(entries,columns=TOC_CALC_COLUMNS)
    df.attrs.update(net_delay_min=assignment.get("delay"),net_delay_source=assignment.get("origin"),
                    assignment=True,dad=sum(part.get("dad",False) for part in assignment["traces"]))
    return df


def compare(stored,assignment):
    from hpsec_import import compare_toc_calc
    table=point_table(assignment)
    n,changed=compare_toc_calc(stored,table)
    absent=stored is None or stored.empty
    return dict(status="missing" if absent else "outdated" if n else "ok",
                n_changed=n,changed=changed,net_delay_min=assignment.get("delay"),
                net_delay_source=assignment.get("origin"),basis="processed",
                message=f"4-TOC_CALC · {n} injeccions difereixen de l’assignació processada" if n else "")


def sync(seq_path,active=None):
    """No es recalcula el retard ni es dedueixen files a partir de temps arrodonits."""
    from hpsec_import import (file_fingerprint,verify_manifest_files,read_toc_calc_sheet,
                              write_toc_calc_sheet)
    from hpsec_utils import _atomic_write_json
    seq=Path(seq_path).resolve()
    mf=seq/"CHECK"/"data"/"import_manifest.json"
    if not mf.exists():
        raise ValueError("Primer cal importar i desar la seqüència.")
    original=mf.read_bytes()
    m=json.loads(original.decode("utf-8-sig"))
    a=m.get("toc_assignment")
    if not a or m.get("is_pack"):
        raise ValueError("Cal una importació individual amb el mapa final de punts DOC.")
    master=m["master_file"]
    path=(seq/master["filename"]).resolve()
    if path.parent!=seq or path.suffix.lower()!=".xlsx" or not path.is_file():
        raise ValueError("MasterFile no disponible en aquesta seqüència.")
    if not (master.get("fingerprint") or {}).get("sha256") or verify_manifest_files(m,str(seq)):
        raise ValueError("Han canviat les dades. Revisa la importació abans de sincronitzar.")
    if active is not None:
        if Path(active.get("seq_path") or "").resolve()!=seq:
            raise ValueError("La seqüència activa ha canviat.")
        if not active.get("data_deferred"):
            live=capture(active)
            def identity(mapping):
                return [dict(q,dad=None) for q in mapping["traces"]]
            if not live or identity(live)!=identity(a):
                raise ValueError("La selecció activa i el manifest difereixen. Revisa la importació.")
    saved={(str(s["name"]),str(r["replica"])):(r.get("injection",{}).get("line_num"),
           r["direct"].get("row_start"),r["direct"].get("row_end"),r["direct"].get("n_points"))
           for s in m["samples"] for r in s["replicas"] if (r.get("direct") or {}).get("row_start")}
    expected={(q["sample"],q["replica"]):(q["line"],q["start"],q["end"],len(q["rows"])) for q in a["traces"]}
    if saved!=expected:
        raise ValueError("Els límits del manifest i el mapa de punts difereixen.")
    table=point_table(a)
    prior=compare(read_toc_calc_sheet(str(path))[0],a)
    if not prior["n_changed"]:
        return dict(success=True,n_changed=0,backup_path=None,master_path=str(path))
    with tempfile.TemporaryDirectory(dir=seq,prefix=".hpsec_sync_") as folder:
        stage=Path(folder)/path.name
        shutil.copy2(path,stage)
        result=write_toc_calc_sheet(str(stage),table,backup=False)
        if not result.get("success"):
            raise OSError(result.get("error"))
        check,_=read_toc_calc_sheet(str(stage))
        if (len(check)!=len(table) or compare(check,a)["n_changed"] or
                not np.allclose(check["Temps_Relatiu (min)"],table["Temps_Relatiu (min)"],atol=1e-10,rtol=0)):
            raise ValueError("La comprovació del full temporal ha fallat.")
        if mf.read_bytes()!=original or verify_manifest_files(m,str(seq)):
            raise ValueError("La importació ha canviat durant l’operació.")
        backup=seq/(path.stem+"_backup_TOCCALC_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".xlsx")
        shutil.copy2(path,backup)
        os.replace(stage,path)
        try:
            master["fingerprint"]=file_fingerprint(str(path),str(seq))
            m["warnings_structured"]=[x for x in m.get("warnings_structured",[]) if not isinstance(x,dict) or x.get("code")!="IMP_TOC_CALC_OUTDATED"]
            m["warnings"]=[x for x in m.get("warnings",[]) if "Actualitzar 4-TOC_CALC" not in str(x)]
            m["toc_calc_status"]={"status":"ok","basis":"processed","n_changed":0}
            _atomic_write_json(str(mf),m,indent=2,ensure_ascii=False)
        except Exception:
            os.replace(backup,path)
            raise
        if active is not None:
            active.update(master_fingerprint=master["fingerprint"],toc_calc_status=m["toc_calc_status"],
                          warnings=m["warnings"],warnings_structured=m["warnings_structured"])
        return dict(success=True,n_changed=prior["n_changed"],backup_path=str(backup),master_path=str(path))

