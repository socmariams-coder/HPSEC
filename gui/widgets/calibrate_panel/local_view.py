"""Verificar · traçabilitat per injecció sense desplaçar els eixos natius."""
import numpy as np
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QTableWidget,
    QTableWidgetItem,QPushButton,QComboBox,QMessageBox)
from PySide6.QtGui import QColor
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT


def fmt(x, digits=2):
    return '—' if x is None or not np.isfinite(x) else f'{x:.{digits}f}'.replace('.',',')


def shade(ax, rep, shift=0.):
    m = rep['local_khp']
    peak = m.get('doc')
    if not peak or m['blocked']:
        return
    t = np.asarray(rep['t_doc'])
    y = rep.get('y_doc_repaired')
    y = np.asarray(rep['y_doc'] if y is None else y)
    l,h = peak['start'],peak['end']
    x = np.r_[l,t[(t>l)&(t<h)],h]
    base = np.interp(t,peak['anchors'],peak['levels'])
    # Mateixa interpolació als extrems que en la quadratura.
    ax.fill_between(x+shift,np.interp(x,t,base),np.interp(x,t,y),
                    color='#07887f',alpha=.21,label='Àrea local')
    ax.plot(np.array(peak['anchors'])+shift,peak['levels'],'o-',ms=4,lw=1.3,
            color='#9e4c15',label='Base local')
    for limit in (l,h):
        ax.axvline(limit+shift,color='#07887f',ls='--',lw=1)
    for a,b in [(l-peak['flank'],l),(h,h+peak['flank'])]:
        ax.axvspan(a+shift,b+shift,color='#d59339',alpha=.12)


def groups(result):
    cals = result.get('calibrations_direct') or [result.get('khp_data_direct') or {}]
    return [c for c in cals if any(p.get('local_khp') for p in c.get('direct_peaks',[]))]


class LocalView(QDialog):
    def __init__(self,parent,result,path):
        super().__init__(parent)
        self.path = path
        self.setWindowTitle('Verificar · Integració local del KHP')
        self.resize(1120,730)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('<b>KHP Direct</b>　·　Selecciona una injecció per veure el pic i els dos flancs'))
        self.rows = []
        for g in groups(result):
            for p in g['direct_peaks']:
                reps = g.get('review_replicas') or g.get('replicas_info') or g.get('replicas') or []
                reps = list(reps) + g.get('excluded_traces',[])
                rep = next((r for r in reps if str(r['replica_num'])==p['replica']),None)
                self.rows.append((g,p,rep))
        headers = ['Patró','R','t DOC','t A254','Límits (min)','Àrea DOC','Àrea A254','DOC/A254','Δ límits','Δ base','Estat']
        table = self.table = QTableWidget(len(self.rows),len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.verticalHeader().hide()
        for i,(g,p,r) in enumerate(self.rows):
            m = p['local_khp']
            uv,doc = m.get('uv',{}),m.get('doc',{})
            status = 'Bloquejada' if m['blocked'] else 'Revisar' if m['reason'] else 'Integrable'
            fields = [p['name'],p['replica'],fmt(doc.get('maximum')),fmt(uv.get('maximum')),
                      fmt(m.get('start'))+' – '+fmt(m.get('end')),fmt(p['area']),fmt(uv.get('area'),3),
                      fmt(m.get('ratio')),fmt(m.get('limits_pct'),1),fmt(m.get('base_pct'),1),status]
            for j,text in enumerate(fields):
                item = QTableWidgetItem(text)
                item.setToolTip(m['reason'] or 'Integració local')
                if j==10:
                    item.setForeground(QColor('#ad3022' if m['blocked'] else '#934700' if m['reason'] else '#09695f'))
                table.setItem(i,j,item)
        table.ensurePolished()
        table.resizeColumnsToContents()
        for col, header in enumerate(headers):
            values = [header] + [table.item(row,col).text() for row in range(table.rowCount())]
            width = max(table.fontMetrics().horizontalAdvance(v) for v in values)
            table.setColumnWidth(col,max(table.columnWidth(col),width+30))
        table.horizontalHeader().setStretchLastSection(True)
        table.setMaximumHeight(210)
        layout.addWidget(table)
        self.mode = QComboBox()
        self.mode.addItems(['DOC · Àrea i flancs','A254 · Referència del patró'])
        self.mode.currentIndexChanged.connect(lambda: self.draw(table.currentRow()))
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
        toolbar = NavigationToolbar2QT(self.canvas,self)
        toolbar.addWidget(self.mode)
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas,1)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        bottom.addWidget(QLabel('Selecció del patró'))
        self.combo = QComboBox()
        bottom.addWidget(self.combo)
        self.save = QPushButton('Desar la selecció i tornar a verificar')
        bottom.addWidget(self.save)
        self.approve = QPushButton("Acceptar el patró")
        self.decline = QPushButton("Rebutjar el patró")
        for btn,decision in [(self.approve,'acceptada'),(self.decline,'rebutjada')]:
            btn.clicked.connect(lambda checked=False,d=decision:self.decide(d))
            btn.setAutoDefault(False)
            bottom.addWidget(btn)
        self.save.setAutoDefault(False)
        bottom.addStretch()
        close = QPushButton('Tancar')
        bottom.addWidget(close)
        close.clicked.connect(self.reject)
        self.save.clicked.connect(self.choose)
        self.combo.currentIndexChanged.connect(self.buttons)
        table.currentCellChanged.connect(self.draw)
        if self.rows:
            table.setCurrentCell(0,0)

    def showEvent(self,event):
        super().showEvent(event)
        item = self.table.currentItem()
        if item is not None:
            self.table.scrollToItem(item,QTableWidget.PositionAtCenter)

    def draw(self,i,*args):
        if i < 0:
            return
        g,p,r = self.rows[i]
        m = p['local_khp']
        pair = (g.get('replica_comparison') or {}).get('local') or {}
        msg = m['reason'] or 'Pic integrable'
        selection = g.get('selection') or {}
        chosen = ' + '.join('R'+str(k) for k in selection.get('selected_replicas',[]))
        if g.get('peak_blocked') or (pair.get('warnings') and not selection.get('is_manual')):
            chosen = 'pendent'
        status = {'auto':'Selecció automàtica','pendent':'Decisió pendent',
                  'acceptada':'Patró acceptat','rebutjada':'Patró rebutjat'}.get(g.get('decision'),'')
        if chosen=='pendent':
            chosen = 'tria una opció i desa-la' if not g.get('peak_blocked') else 'sense pic vàlid'
        self.note.setText(f"{msg}　·　Selecció {chosen}　·　{status}\n"
            f"Concordança DOC {fmt(pair.get('doc'),4)}　·　A254 {fmt(pair.get('dad'),4)}　·　"
            f"Diferència d’àrea DOC {fmt(pair.get('diff'),1)} %　·　Desfasament residual {fmt(pair.get('residual_s'),1)} s"
            "　·　Δ límits i Δ base en %")
        self.combo.clear()
        for peak in g['direct_peaks']:
            if peak['area'] and not peak['local_khp']['blocked'] and not g.get('peak_blocked'):
                self.combo.addItem('R'+peak['replica'],'R'+peak['replica'])
        if self.combo.count()>1:
            self.combo.addItem('Mitjana','average')
        self.combo.setPlaceholderText('Tria una opció')
        self.combo.setCurrentIndex(0 if self.combo.count()==1 else self.combo.findData(selection.get('method')))
        self.buttons()
        fig = self.canvas.figure
        fig.clear()
        ax = fig.subplots()
        if self.mode.currentIndex()==1 and r is not None and r.get('t_dad') is not None:
            u = np.asarray(r['t_dad'])
            v = np.asarray(r['y_dad_254'])
            ax.plot(u,v,color='#ae570f',lw=1.2,label='A254')
            uv = m.get('uv')
            if uv:
                shade(ax,dict(t_doc=u,y_doc=v,local_khp=dict(doc=uv,blocked=False)))
                ax.set_xlim(uv['start']-uv['flank']*2,uv['end']+uv['flank']*2)
                yy = v[(u>=ax.get_xlim()[0])&(u<=ax.get_xlim()[1])]
                delta = max(.01,np.ptp(yy)*.15)
                if np.isfinite(yy).all():
                    ax.set_ylim(yy.min()-delta,yy.max()+delta)
            ax.set_xlabel('Temps natiu DAD (min)')
            ax.set_ylabel('A254 (mAU)')
            ax.legend(loc='upper right',fontsize=8)
        elif self.mode.currentIndex()==0 and r is not None and r.get('t_doc') is not None:
            t = np.asarray(r['t_doc'])
            ax.plot(t,r['y_doc'],color='#265ab0',lw=1.2,label='DOC natiu')
            if r.get('y_doc_repaired') is not None:
                ax.plot(t,r['y_doc_repaired'],color='#07887f',label='Reparació')
            shade(ax,r)
            if 'center' in m:
                ax.set_xlim(max(t[0],m['start']-2*m['flank']),m['end']+2*m['flank'])
                inside = (t>=ax.get_xlim()[0]) & (t<=ax.get_xlim()[1])
                if inside.any():
                    y = np.asarray(r['y_doc'])[inside]
                    d = max(1,np.ptp(y)*.12)
                    if np.isfinite(y).all():
                        ax.set_ylim(y.min()-d,y.max()+2*d)
            ax.legend(loc='upper right',fontsize=8)
            ax.set_xlabel('Temps natiu DOC (min)')
            ax.set_ylabel('DOC (ppb)')
            ax.grid(alpha=.15)
        else:
            ax.text(.5,.5,'Traça no disponible. Torna a verificar la seqüència.',ha='center',transform=ax.transAxes)
        ax.set_title(f"{fmt(g.get('conc_ppm'),2)} ppm · R{p['replica']}     |     A254 · {m.get('dad_source','')}   {m.get('dad_file','')}",fontsize=10)
        self.canvas.draw_idle()

    def buttons(self,*args):
        row = self.table.currentRow()
        if row < 0:
            return
        g = self.rows[row][0]
        saved = g.get('selection') or {}
        win = getattr(self.parent(),'main_window',None)
        editable = bool(self.path and g.get('cal_id') and getattr(win,'seq_path',None)==self.path
                        and len(getattr(win,'sibling_imported',None) or {})<=1)
        method = self.combo.currentData()
        dirty = bool(method and method != saved.get('method') and
                     not (saved.get('method')=='single' and
                          [method]==['R'+str(i) for i in saved.get('selected_replicas',[])] ))
        self.save.setEnabled(bool(editable and method and (dirty or not saved.get('is_manual'))))
        self.approve.setEnabled(bool(editable and not dirty and saved.get('selected_replicas')
                                     and not g.get('peak_blocked') and saved.get('method')!='pending'
                                     and g.get('decision') in ('pendent','rebutjada')))
        self.decline.setEnabled(bool(editable and not dirty and g.get('decision')!='rebutjada'))
        tip = ('Obre la seqüència individual per decidir.' if not editable else
               'Desa la selecció abans de decidir.' if dirty else
               'La decisió afecta tot el patró a aquesta concentració i volum, no només la fila.')
        for b in (self.approve,self.decline):
            b.setToolTip(tip)

    def prepare(self,g):
        from hpsec_calibrate import load_local_calibrations
        win = self.parent().main_window
        if win.seq_path!=self.path or len(getattr(win,'sibling_imported',None) or {})>1:
            return False
        stored = [e for e in load_local_calibrations(self.path) if e['cal_id']==g['cal_id']]
        if (len(stored)!=1 or stored[0].get('decision')!=g.get('decision') or
            any((stored[0].get('selection') or {}).get(k)!=(g.get('selection') or {}).get(k)
                for k in ('selected_replicas','method')) or
            stored[0].get('direct_peaks')!=g.get('direct_peaks')):
            QMessageBox.warning(self,'Patró no disponible','Torna a obrir Verificar per consultar el resultat desat.')
            return False
        wizard = getattr(win,'process_panel',None)
        return not wizard or wizard._confirm_reprocess(1)

    def decide(self,decision):
        from hpsec_calibrate import set_khp_decision
        g = self.rows[self.table.currentRow()][0]
        action = 'Acceptar' if decision=='acceptada' else 'Rebutjar'
        selection = (g.get('selection') or {}).get('selected_replicas',[])
        used = ' + '.join('R'+str(r) for r in selection) or 'Sense selecció'
        msg = (f"{action} el KHP de {fmt(g['conc_ppm'])} ppm C i {g['volume_uL']:g} µL?\n"
               f"{used} · Es desarà la decisió al registre local i a l’històric i es repetirà Verificar. "
               "No es modifica la recta vigent.")
        if QMessageBox.question(self,'Decisió sobre el patró',msg,QMessageBox.Yes|QMessageBox.No,
                                QMessageBox.No)!=QMessageBox.Yes or not self.prepare(g):
            return
        if not set_khp_decision(self.path,g['cal_id'],decision):
            QMessageBox.warning(self,'Decisió no desada','Comprova la selecció i el registre del patró.')
            return
        self.accept()

    def choose(self):
        from hpsec_calibrate import set_replica_selection
        g = self.rows[self.table.currentRow()][0]
        method = self.combo.currentData()
        if not method or not self.prepare(g):
            return
        outcome = set_replica_selection(self.path,g['cal_id'],method)
        if not outcome['success']:
            QMessageBox.warning(self,'Selecció del KHP',outcome['message'])
            return
        self.accept()
