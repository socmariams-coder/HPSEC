"""Model de lectura de la cua. L'estat desat i l'acció suggerida són independents."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from .sequence_state import Phase

STEPS = ("Importar", "Verificar", "Analitzar", "Quantificar", "Revisar", "Exportar")
STATES = ("Preparada", "Revisar", "Bloquejada", "Actualitzar", "Quantificada")
STAGE_KEYS = ("import", "calibrate", "analyze", "quantify", "review", "export")
BATCH = (Phase.IMPORT, Phase.CALIBRATE, Phase.ANALYZE)


def acquisition(seq):
    raw = (seq.seq_date or "").strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw[:10], fmt).date().isoformat()
        except ValueError:
            pass
    return ""


def inventory_notes(seq):
    seen = set()
    for n in seq.dashboard_notes:
        msg = str(n.get("content") or "").strip()
        item = (n.get("stage",""),n.get("type",""),msg)
        if msg and item not in seen:
            seen.add(item)
            yield item


@dataclass(frozen=True)
class Record:
    seq: object
    date: str
    regime: str
    state: str
    stage: int
    title: str
    reason: str

    @property
    def method(self):
        return self.seq.method.upper() or ("BP" if "_BP" in self.seq.seq_name.upper() else "COLUMN")

    @property
    def steps(self):
        if self.state != "Preparada" or self.seq.siblings:
            return ()
        return BATCH[self.stage:]


def describe(seq, reference):
    from hpsec_incidents import holds
    day = acquisition(seq)
    regimes = [r for r in reference.get("regimes",[]) if day and r.get("start_date") and
               r["start_date"] <= day and (not r.get("end_date") or day <= r["end_date"])]
    rid = regimes[0]["regime_id"] if len(regimes)==1 else "Sense assignar"
    def row(state, stage, title, reason):
        return Record(seq,day,rid,state,stage,title,reason)

    for i, key in enumerate(STAGE_KEYS):
        status = getattr(seq, key+"_status")
        if status.errors or (status.data or {}).get("success") is False:
            return row("Bloquejada",i,("Revisar importació","Revisar KHP","Revisar anàlisi","Revisar càlcul","Revisar lliurament","Revisar exportació")[i],
                       " · ".join(map(str,status.errors)) or ("L’última revisió consta com a fallida. Comprova l’anàlisi i el lliurament." if i==4 else "L’etapa va retornar un error."))
    if holds(reference,seq.seq_name):
        return row("Bloquejada",1,"Revisar incidència","Hi ha una incidència oberta que bloqueja la quantificació. Consulta Calibracions.")
    if len(regimes)>1:
        return row("Bloquejada",1,"Revisar règims","La data coincideix amb més d’un règim.")
    if not seq.import_status.completed:
        if seq.analyze_status.completed or seq.calibrate_status.completed:
            return row("Revisar",0,"Comprovar origen","Hi ha resultats sense manifest d'importació.")
        return row("Preparada",0,"Importar","Comprova la disponibilitat de dades i la sensibilitat UIB abans de verificar.")
    if seq.import_incomplete:
        return row("Revisar",0,"Revisar importació","Les injeccions importades no cobreixen l'inventari del MasterFile.")
    if not seq.calibrate_status.completed:
        return row("Preparada",1,"Verificar","Revisa l'alineació i els patrons KHP abans de l'anàlisi.")
    if seq.calibrate_state in ("warning","error"):
        return row("Revisar",1,"Revisar KHP","Comprova els patrons i el retard de la seqüència a Verificar.")
    if seq.analyze_stale:
        return row("Actualitzar",2,"Actualitzar anàlisi","Cal actualitzar el càlcul abans d’utilitzar les ppm.")
    if not seq.analyze_status.completed:
        return row("Preparada",2,"Preparar revisió","Comprova el senyal de cada mostra abans de quantificar.")
    data = seq.analyze_status.data or {}
    ctx = data.get("curve_context") or {}
    if ctx.get("status") in ("blocked","review"):
        return row("Bloquejada" if ctx["status"]=="blocked" else "Revisar",3,"Revisar recta",
                   ctx.get("reason") or "Comprova la compatibilitat de la recta.")
    if data.get("needs_review") or seq.analyze_state=="warning":
        return row("Revisar",4,"Revisar DOC","Consulta les decisions pendents de senyal i de quantificació.")
    if not seq.quantify_status.completed:
        return row("Preparada",3,"Quantificar","Revisa les àrees i la recta del règim d'adquisició.")
    return row("Quantificada",4,"Revisar resultats","Confirma les decisions i la vigència de les ppm abans d'exportar.")


def records(sequences, reference):
    return sorted((describe(s,reference) for s in sequences),
                  key=lambda r:(r.date, r.seq.seq_name),reverse=True)


def visible(rows, search="", method="", state="", regime="", channel="", folder=""):
    words=search.casefold().split()
    return [r for r in rows if (not method or r.method==method)
            and (not state or r.state==state) and (not regime or r.regime==regime)
            and (not channel or r.seq.data_mode.upper()==channel)
            and (not folder or r.seq.source_path==folder)
            and all(w in " ".join((r.seq.seq_name,r.date,r.method,r.regime,r.title,
                                   r.seq.data_mode,r.seq.notes or "")).casefold() for w in words)]


def batch_reason(row):
    if row.state!="Preparada":
        return row.title
    if row.seq.siblings:
        return "Grup vinculat · cal obrir-lo individualment"
    if not row.steps:
        return "Quantificació i exportació individuals"
    if not Path(row.seq.seq_path).is_dir():
        return "Carpeta no disponible"
    return ""



def completed_steps(seq):
    # Progrés conservador. Un registre antic no acredita la revisió actual.
    def done(phase):
        return phase.completed and not phase.errors and (phase.data or {}).get("success") is not False
    if not done(seq.import_status) or seq.import_incomplete:
        return 0
    if not done(seq.calibrate_status) or seq.calibrate_state in ("warning","error"):
        return 1
    if seq.analyze_stale or not done(seq.analyze_status):
        return 2
    data=seq.analyze_status.data or {}
    if data.get("needs_review",True) or seq.analyze_state in ("warning","error"):
        return 2
    if not done(seq.quantify_status) or data.get("quantification_pending",True):
        return 3
    return 5 if done(seq.export_status) else 4
