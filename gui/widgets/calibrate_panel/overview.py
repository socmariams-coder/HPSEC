"""Resum de Verificar. Llegeix les decisions, sense integrar ni escriure."""
from html import escape
from math import isfinite
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFrame, QGridLayout, QHeaderView, QLabel,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)
import hpsec_incidents as incidents
from hpsec_calibrate import validate_khp_qc
from .local_view import groups


def num(value, decimals=2):
    if value is None or not isfinite(float(value)):
        return '—'
    return f'{value:.{decimals}f}'.replace('.', ',')


def describe(entry, qc):
    choice = entry.get('selection') or {}
    picked = [str(x) for x in choice.get('selected_replicas', [])]
    state = entry.get('decision')
    reason = entry.get('review_reason')
    missing = not picked or choice.get('method') == 'pending'
    blocked = entry.get('peak_blocked') or not any(
        p.get('area') and not p['local_khp']['blocked'] for p in entry['direct_peaks'])
    recovery = qc.get('recovery_pct')
    if state == 'rebutjada':
        action = 'Rebutjat'
    elif blocked:
        action = 'Sense pic vàlid'
    elif missing:
        action = 'Tria les rèpliques'
    elif state == 'pendent':
        action = 'Revisa i decideix'
    elif entry.get('is_outlier') or not entry.get('is_active', True) or not entry.get('valid_for_calibration', True):
        action = 'Fora del control'
    else:
        action = {'FAIL':'Fora de criteri','WARNING':'Revisa la recuperació'}.get(
            qc.get('status'), 'Acceptat' if state=='acceptada' else 'Selecció automàtica')
    valid = action in ('Fora de criteri','Revisa la recuperació','Acceptat','Selecció automàtica')
    problems = {}
    metrics = [[],[],[]]
    reps = entry.get('replicas_info') or entry.get('replicas') or []
    for p in entry['direct_peaks']:
        m = p['local_khp']
        if m.get('reason'):
            problems.setdefault(m["reason"],[]).append("R"+p["replica"])
        rep = next((r for r in reps if str(r.get('replica_num'))==p['replica']), {})
        for column,value in zip(metrics,(p.get('maximum'),rep.get('fwhm_doc'),rep.get('symmetry'))):
            column.append('—' if m['blocked'] else num(value))
    label = f"{entry['conc_ppm']:g}".replace('.',',') + f"  ·  {entry['volume_uL']:g} µL"
    sel = ' + '.join('R'+n for n in picked) if not missing and not blocked else '—'
    fields = [label,sel,*(' / '.join(v) for v in metrics),
              num(entry.get('area')) if not missing and not blocked else '—',
              num(recovery,1)+' %' if valid and recovery is not None else '—',action]
    guidance = {'Tria les rèpliques':'Obre Integració KHP i desa la selecció abans de decidir.',
                'Revisa i decideix':'Comprova el pic i accepta o rebutja el patró.',
                'Sense pic vàlid':'Comprova l’assignació del TOC i els límits del pic.',
                'Rebutjat':'Patró rebutjat. No participa en el control.',
                'Fora de criteri':'Revisa el pic i registra la incidència si escau.'}
    explanations = [', '.join(names)+' · '+why for why,names in problems.items()]
    ratios = [num((p.get('local_khp') or {}).get('ratio')) for p in entry['direct_peaks']]
    if any(v!='—' for v in ratios):
        explanations.append('DOC/A254  '+' / '.join(ratios))
    detail = '\n'.join(filter(None,[reason,*explanations,guidance.get(action)]))
    return fields, detail, not valid or qc.get('status') in ('WARNING','FAIL')


def timeouts(imported):
    """Comptar una sola vegada cada buit que toca alguna fila DOC assignada."""
    gaps = imported.get('seq_timeouts')
    if gaps is None:
        return None, None
    windows = [p['doc_rows'] for p in (imported.get('bp_alignment') or {}).get('per_injection',[])
               if p.get('doc_rows') and None not in p['doc_rows']]
    events = {(g['toc_row_before'],g['toc_row_after']) for g in gaps}
    if not windows:
        return None,len(events)
    # Mateix criteri que map_timeouts_to_injection per als buits interiors i d’inici.
    from hpsec_report_qc import touches
    touched = sum(touches(a,b,windows) for a,b in events)
    return touched,len(events)


def incident_text(seq):
    try:
        active = [x for x in incidents.history() if x['sequence'].casefold()==seq.casefold()
                  and x['status'] in ('observed','suspected')]
    except (OSError,ValueError,KeyError,TypeError):
        return 'Registre d’incidències no disponible',True
    active.sort(key=lambda i:i['impact']!='hold')
    notes = [('Atura la quantificació' if i['impact']=='hold' else 'Seguiment')+
             ' · '+i['observation'] for i in active]
    return '\n'.join(notes) or 'Cap incidència oberta', bool(active)


class Overview(QFrame):
    def __init__(self,parent):
        super().__init__(parent)
        self.hide()
        box = QVBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        box.setSpacing(7)
        grid = QGridLayout()
        box.addLayout(grid)
        self.cards = []
        for i,title in enumerate(('Base DOC · mediana','Carboni inorgànic · mediana','Timeouts en injeccions','Avisos de base')):
            card = QLabel()
            card.setStyleSheet('background:#edf5f7; color:#20445a; padding:9px; border-radius:5px')
            card.setWordWrap(True)
            grid.addWidget(card,0,i)
            grid.setColumnStretch(i,1)
            self.cards.append((card,title))
        self.issues = QLabel()
        self.tip = QLabel()
        for label in (self.issues,self.tip):
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            box.addWidget(label)
        self.tip.setStyleSheet('color:#21475a;font-weight:600;padding:3px')
        self.table = QTableWidget(0,8)
        t = self.table
        t.setHorizontalHeaderLabels(['ppm C · volum','Selecció','t DOC (min)','FWHM (min)','Simetria','Àrea DOC','Recuperació','Estat del patró'])
        t.verticalHeader().hide()
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        t.setSelectionMode(QTableWidget.SingleSelection)
        t.setStyleSheet('QTableWidget{background:white;border:1px solid #d5e2e7;gridline-color:#e4ebee;selection-background-color:#dbeff6;selection-color:#16394b} QHeaderView::section{background:#eaf1f5;color:#20445a;padding:6px;border:0;font-weight:600}')
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        box.addWidget(t)
        t.cellDoubleClicked.connect(lambda row,col: parent.open_pattern(self.entries[row]))
        self.explanation = QLabel()
        self.explanation.setWordWrap(True)
        self.explanation.setTextFormat(Qt.PlainText)
        self.explanation.setStyleSheet('color:#244159;padding:4px 8px;background:#f6fafb')
        box.addWidget(self.explanation)
        from .history_view import HistoryBar
        self.history_bar = HistoryBar(self)
        self.comparisons = []
        box.addWidget(self.history_bar)
        t.currentCellChanged.connect(self.detail)
        self.base(None)

    def replicas(self, visible):
        self.table.setVisible(not visible and bool(self.entries))
        self.tip.setVisible(not visible)
        self.history_bar.setVisible(not visible and bool(self.entries) and bool(self.comparisons))
        self.explanation.setVisible(not visible and bool(self.entries))

    def detail(self,row,*args):
        if 0 <= row < len(self.comparisons) and row < len(self.entries):
            self.history_bar.update_row(self.entries[row],self.comparisons[row])
        cell = self.table.item(row,7) if row>=0 else None
        self.explanation.setText(cell.toolTip().replace('\n','   ·   ') if cell else '')

    def base(self, res, status='Sense dades'):
        s = (res or {}).get('resum') or {}
        n = s.get('n_injeccions')
        if res and res.get('rows'):
            from hpsec_qc_linia_base import coverage
            s = dict(s, **coverage(res['rows']))
        available = s.get('n_amb_indicador',n)
        partial = s.get('n_parcial',0)
        count,total = (res or {}).get('timeout_counts', getattr(self,'counts',(None,None)))
        from hpsec_display import ppb
        def unit(key):
            return ppb(s[key])+' ppb' if s.get(key) is not None else status
        values = [unit('bc_base_mediana'),unit('ic_mediana_ppb'),
                  f'{count} de {total} al TOC' if count is not None else 'Sense recompte',
                  f"{s['n_avis']} de {available} avaluables" if available and s.get('n_avis') is not None else
                  ('No avaluable' if n else status)]
        details = ['Màxim · '+unit('bc_base_max'),'Màxim · '+unit('ic_max_ppb'),
                   'Buits únics dins les injeccions o just al seu inici. El total inclou tot el full 2-TOC.',
                   'Revisa la deriva i la incertesa a Línia base i IC.']
        if partial:
            values[-1] += f' · {partial} amb un sol indicador'
        if s.get('n_sense_indicador'):
            values[-1] += f" · {s['n_sense_indicador']} sense indicador"
        for (card,title),v,hint in zip(self.cards,values,details):
            card.setText(f'{title}<br><span style="font-size:16px"><b>{v}</b></span>')
            card.setToolTip(hint)
        self.cards[-1][0].setStyleSheet('background:'+('#fff1da' if s.get('n_avis') or s.get('n_sense_indicador') or partial else '#edf5f7')+'; color:#20445a;padding:9px;border-radius:5px')

    def populate(self, result, path, imported, header, approval=None):
        self.path = path
        self.tip.show()
        self.entries = result.get('registered_calibrations') or groups(result)
        self.entries = [e for e in self.entries if e.get('direct_peaks') and
                        all(p.get('local_khp') for p in e['direct_peaks'])]
        first = (self.entries or [result.get('calibration') or result.get('khp_data_direct') or {}])[0]
        seq = Path(path).name if path else '—'
        mode = first.get('mode') or imported.get('method') or ('BP' if first.get('is_bp') else 'COLUMN')
        self.counts = timeouts(imported)
        self.base(None)
        checks = [validate_khp_qc(e,mode=mode,seq_date=e.get('seq_date'),seq_path=path,approval=approval)
                  for e in self.entries or [first]]
        self.comparisons = []
        if self.entries and path:
            from hpsec_khp_history import read_comparisons
            self.comparisons = read_comparisons(path,self.entries,checks,imported.get("bp_alignment"))
        self.history_bar.setVisible(bool(self.comparisons))
        ctx = checks[0]['curve']
        status = ctx['status']
        text = {'review':'Confirma la recta posterior a Quantificar',
                'blocked':'Quantificació bloquejada','applicable':'Recta aplicable',
                'retrospective':'Recta retrospectiva confirmada'}[status]
        signal = result.get('mode') if result.get('mode') not in ('COLUMN','BP') else first.get('doc_mode')
        meta = '   ·   '.join(str(x) for x in (seq,mode,ctx.get('acquired'),signal,
                    'Règim '+(ctx.get('regime_id') or 'sense assignar')) if x)
        why = ' · '.join(filter(None,[ctx.get('id'),ctx.get('reason') if status!='review' else None]))
        from gui.models.calibration_review import calibration_run
        if calibration_run(seq, imported.get('samples') or {}):
            text = 'Calibració KHP · ajust provisional a Revisar'
            why = 'Referència de comparació · '+ctx['id'] if ctx.get('id') else 'Sense recta de comparació'
        header.setStyleSheet('background:#163b51;color:white;padding:12px;border-radius:6px')
        header.setText(f'<b>{escape(meta)}</b><br><span style="color:#ffe0a6"><b>{text}</b></span>　{escape(why)}')
        message,alert = incident_text(seq)
        self.issues.setText(message if alert else 'Cap incidència oberta al registre')
        self.issues.setStyleSheet('background:'+('#fff1da;color:#814600' if alert else '#e6f4ef;color:#116354')+';padding:6px 10px;border-radius:4px')
        t=self.table
        t.setRowCount(len(self.entries))
        todo=[]
        for i,(entry,qc) in enumerate(zip(self.entries,checks)):
            fields,detail,attention = describe(entry,qc)
            if entry.get('decision')=='pendent':
                todo.append(i)
            for j,value in enumerate(fields):
                cell=QTableWidgetItem(value)
                cell.setToolTip(detail or value)
                if j==7:
                    cell.setForeground(QColor('#934700' if attention else '#09695f'))
                    if attention:
                        cell.setBackground(QColor('#fff2dd'))
                t.setItem(i,j,cell)
        t.setVisible(bool(self.entries))
        self.explanation.setVisible(bool(self.entries))
        if self.entries:
            t.resizeColumnsToContents()
            t.setFixedHeight(t.horizontalHeader().height()+min(len(self.entries),6)*t.verticalHeader().defaultSectionSize()+22)
            t.setCurrentCell(todo[0] if todo else 0,0)
            self.detail(t.currentRow())
            pending = f'{len(todo)} pendents de decisió' if todo else 'Cap decisió pendent'
            if len(todo)==1:
                pending = '1 decisió pendent'
            self.tip.setText(f'KHP Direct   ·   {pending}   ·   Doble clic per veure el pic i decidir.   Valors per rèplica en ordre d’injecció.')
        else:
            self.tip.setText('Sense integració local traçable. Verifica la seqüència abans de decidir sobre el KHP.')
        self.show()
