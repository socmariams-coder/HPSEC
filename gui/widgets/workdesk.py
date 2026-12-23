"""Cua de seqüències, resum de cobertura i previsió del lot."""
from collections import Counter
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QColor, QShortcut, QKeySequence
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QComboBox,
    QLineEdit,QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,QSplitter,
    QDialog,QMessageBox,QInputDialog,QCheckBox,QSizePolicy,QApplication)
from gui.models.worklist import (records,visible,inventory_notes,batch_reason,completed_steps,
                                 STEPS,STATES,STAGE_KEYS,BATCH)
from .studio import COLORS,GREEN,INK,MUTED,text,button,row,card,scroll
from .dashboard_panel import BatchWorker


def progress_cell(record):
    from PySide6.QtWidgets import QFrame
    n=completed_steps(record.seq)
    box=QWidget()
    box.setAttribute(Qt.WA_TransparentForMouseEvents)
    line=QHBoxLayout(box)
    line.setContentsMargins(8,3,7,3)
    line.setSpacing(3)
    for i in range(5):
        bar=QFrame()
        bar.setFixedHeight(8)
        shade=GREEN if i<n else "#d7e3e8"
        if i==n and record.state in ("Bloquejada","Revisar"):
            shade=COLORS[record.state]
        bar.setStyleSheet(f"background:{shade};border-radius:3px;border:0;")
        line.addWidget(bar,1)
    line.addWidget(text(f"  {n}/5","sub"))
    box.setAccessibleName(f"{n} de 5 · {record.title}")
    return box



def table(headers):
    t=QTableWidget(0,len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(38)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.setWordWrap(False)
    t.setShowGrid(False)
    h=t.horizontalHeader()
    h.setDefaultAlignment(Qt.AlignLeft|Qt.AlignVCenter)
    h.setSectionResizeMode(QHeaderView.ResizeToContents)
    h.setSectionResizeMode(len(headers)-1,QHeaderView.Stretch)
    return t


def cell(value, color=None, strong=False):
    item=QTableWidgetItem(str(value))
    item.setToolTip(str(value))
    if color:
        item.setForeground(QColor(color))
    if strong:
        font=item.font()
        font.setBold(True)
        item.setFont(font)
    return item


class Scan(QThread):
    def run(self):
        from hpsec_config import get_data_folders
        from hpsec_calibrate import load_calibration_reference
        from gui.models.sequence_state import get_all_sequences
        self.error=""
        try:
            self.paths=get_data_folders()
            self.rows=records(get_all_sequences(self.paths),load_calibration_reference() or {})
            from gui.models.sequence_state import _seq_status_signature
            self.signatures={r.seq.seq_path:_seq_status_signature(r.seq.seq_path) for r in self.rows}
        except Exception as exc:
            self.error=str(exc)
            self.rows=[]


class PlannedBatch(BatchWorker):
    def __init__(self, planned, sensitivity):
        super().__init__([r.seq for r in planned],[],sensitivity)
        self.planned=tuple(planned)

    def _steps(self,seq,index):
        self.phases=list(self.planned[index-1].steps)
        return super()._steps(seq,index)


class Coverage(QDialog):
    """Inventari sense inferir absència de senyal si manca el manifest."""
    def __init__(self, rows, parent):
        super().__init__(parent)
        self.setObjectName("reading")
        self.setWindowTitle("Cobertura de dades")
        self.resize(970,600)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(20,18,20,20)
        layout.addWidget(text("Cobertura de dades","heading"))
        known=sum(r.seq.import_status.completed for r in rows)
        layout.addWidget(text(f"{len(rows)} seqüències visibles   ·   {known} amb importació   ·   {sum(r.seq.n_samples for r in rows)} mostres registrades","sub"))
        self.grid=table(["Seqüència","Mètode","Mostres","KHP","Importades","Direct","UIB","DAD","Anàlisi desada"])
        layout.addWidget(self.grid)
        self.grid.setRowCount(len(rows))
        for i,r in enumerate(rows):
            seq=r.seq
            imp=seq.import_status
            stats=(imp.data or {}).get("stats") or {}
            items=[cell(seq.seq_name,INK,True),cell(r.method)]
            recorded=imp.completed or seq.n_inj_master
            items.extend(cell(n if recorded else "—") for n in (seq.n_samples,seq.n_khp))
            n=seq.n_inj_imported if imp.completed else None
            items.append(cell(n if n is not None else "—"))
            for k in ("doc_direct_count","uib_count","dad_count"):
                value=stats.get(k)
                partial=isinstance(value,int) and n is not None and value<n
                items.append(cell(value if value is not None else "—", "#985408" if partial else None,partial))
            items.append(cell("Per actualitzar" if seq.analyze_stale else
                              "Disponible" if seq.analyze_status.completed else "Pendent"))
            for j,item in enumerate(items):
                self.grid.setItem(i,j,item)
        layout.addWidget(text("Recomptes del manifest per canal. El guió indica que manca informació. L’ambre indica menys registres que injeccions importades. Pot ser normal segons el mètode.","sub",True))
        line=row()
        line.addStretch()
        line.addWidget(button("Tancar",self.reject))
        select=button("Veure a la cua",self.accept,"primary")
        line.addWidget(select)
        layout.addLayout(line)
        select.setEnabled(bool(rows))
        self.grid.itemDoubleClicked.connect(lambda _:self.accept())
        if rows:
            self.grid.setCurrentCell(max(0,parent.grid.currentRow()),0)


class Preview(QDialog):
    def __init__(self, rows, hidden, parent):
        super().__init__(parent)
        self.setObjectName("reading")
        self.setWindowTitle("Previsió del lot")
        self.resize(820,525)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(20,18,20,20)
        layout.addWidget(text("Previsió del lot","heading"))
        layout.addWidget(text(f"{len(rows)} visibles   ·   {hidden} fora del filtre   ·   Selecciona les seqüències que vols processar.","sub"))
        self.grid=table(["Inclou","Seqüència","Mètode","Etapes previstes o motiu d’exclusió"])
        self.grid.setRowCount(len(rows))
        self.rows=rows
        from hpsec_workflow import same_sequence
        active=getattr(getattr(parent,"window",None),"seq_path",None)
        for i,r in enumerate(rows):
            why=("Seqüència oberta" if active and same_sequence(r.seq.seq_path,active) else batch_reason(r))
            mark=cell("")
            mark.setFlags(Qt.ItemIsEnabled|Qt.ItemIsUserCheckable if not why else Qt.NoItemFlags)
            mark.setCheckState(Qt.Unchecked if why else Qt.Checked)
            self.grid.setItem(i,0,mark)
            self.grid.setItem(i,1,cell(r.seq.seq_name,INK,True))
            self.grid.setItem(i,2,cell(r.method))
            plan=" → ".join(STEPS[r.stage:3])
            self.grid.setItem(i,3,cell(why or plan,MUTED if why else GREEN))
        layout.addWidget(self.grid)
        layout.addWidget(text("El lot només executa les etapes indicades sobre les còpies. Desa els resultats i preserva la versió anterior. Les incidències poden aturar una seqüència. No quantifica ni exporta.","sub",True))
        line=row()
        line.addWidget(button("Cap",lambda:self.mark(False),"link"))
        line.addWidget(button("Totes les aptes",lambda:self.mark(True),"link"))
        line.addStretch()
        line.addWidget(button("Cancel·lar",self.reject))
        self.run_btn=button("Executar",self.accept,"primary")
        self.run_btn.setAutoDefault(False)
        self.run_btn.setDefault(False)
        line.addWidget(self.run_btn)
        layout.addLayout(line)
        self.grid.itemChanged.connect(self.update_count)
        self.update_count()

    def mark(self,value):
        self.grid.blockSignals(True)
        for i in range(len(self.rows)):
            item=self.grid.item(i,0)
            if item.flags() & Qt.ItemIsUserCheckable:
                item.setCheckState(Qt.Checked if value else Qt.Unchecked)
        self.grid.blockSignals(False)
        self.update_count()

    def chosen(self):
        return [r for i,r in enumerate(self.rows) if self.grid.item(i,0).checkState()==Qt.Checked]

    def update_count(self):
        n=len(self.chosen())
        self.run_btn.setText(f"Executar lot ({n})")
        self.run_btn.setEnabled(bool(n))


class Workdesk(QWidget):
    def __init__(self,window):
        super().__init__()
        self.setObjectName("desk")
        self.window=window
        self.rows=[]
        self.filtered=[]
        self.selected=None
        self.scan=None
        self.worker=None
        self.last_batch=[]
        self.state=""
        self.searches=[]
        root=QVBoxLayout(self)
        root.setContentsMargins(20,15,20,14)
        root.setSpacing(12)
        top=row()
        top.addWidget(text("Cua de treball","heading"))
        top.addStretch()
        self.refresh_btn=button("Actualitzar",self.refresh,"quiet","refresh")
        self.preview_btn=button("Previsualitza el lot",self.preview,"primary","archive")
        self.stop_btn=button("Aturar el lot",self.stop)
        self.stop_btn.hide()
        self.history=button("Últim lot",self.outcomes,"link")
        self.history.hide()
        self.coverage_btn=button("Cobertura",self.coverage)
        for b in (self.history,self.coverage_btn,self.refresh_btn,self.preview_btn,self.stop_btn):
            top.addWidget(b)
        root.addLayout(top)
        self.caption=text("Llegint les carpetes de treball…","sub")
        root.addWidget(self.caption)
        metrics=row(gap=10)
        self.metrics=[]
        for label,kind,color in [("Seqüències","",INK),("Preparades","Preparada",GREEN),
                                 ("Per revisar","Revisar","#985408"),("Reanalitzar","Actualitzar","#5352a2"),
                                 ("Bloquejades","Bloquejada","#ad3447")]:
            b=button(label,lambda _,s=kind:self.choose_state(s))
            b.setCheckable(True)
            b.setStyleSheet(f"""QPushButton#quiet {{text-align:left;background:white;color:{color};
              padding:9px 13px;border:1px solid #d6e2e8;border-left:4px solid {color};border-radius:8px;
              font-size:14px;font-weight:600;}} QPushButton#quiet:checked {{background:#deefef;border:2px solid {color};}}
              QPushButton#quiet:hover {{background:#ecf6f5;}}""")
            b.setMinimumWidth(80)
            b.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
            b.setFixedHeight(52)
            metrics.addWidget(b,1)
            self.metrics.append((b,label,kind))
        root.addLayout(metrics)
        filters=row()
        self.search=QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Cerca una seqüència…   Ctrl+F")
        self.search.setAccessibleName("Cerca per nom, data, règim o acció")
        self.search.textChanged.connect(self.apply)
        filters.addWidget(self.search,2)
        for title in ("Mètode","Estat","Règim","Canal","Carpeta"):
            combo=QComboBox()
            combo.setAccessibleName(title)
            combo.setMinimumWidth(100)
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.addItem(title,None)
            combo.currentIndexChanged.connect(self.apply)
            self.searches.append(combo)
            filters.addWidget(combo,1)
        self.searches[4].hide()
        filters.addWidget(button("Neteja",self.clear,"link"))
        root.addLayout(filters)
        main=QSplitter()
        main.setChildrenCollapsible(False)
        main.setHandleWidth(12)
        left,ll=card(0,0)
        left.setMinimumWidth(420)
        self.grid=table(["Seqüència","Data","Mètode","Estat","Progrés"])
        self.grid.horizontalHeader().setSectionResizeMode(0,QHeaderView.Stretch)
        self.grid.setAccessibleName("Seqüències disponibles")
        self.grid.currentCellChanged.connect(self.select)
        self.grid.itemActivated.connect(self.activate)
        ll.addWidget(self.grid)
        self.empty=text("","sub",True)
        self.empty.setAlignment(Qt.AlignCenter)
        ll.addWidget(self.empty)
        footer=row()
        footer.setContentsMargins(12,6,12,6)
        self.count=text("","sub")
        footer.addWidget(self.count)
        footer.addStretch()
        self.next_btn=button("Incidència següent",self.next_issue,"link","next")
        self.next_btn.setToolTip("Següent revisió o bloqueig visible  ·  F8")
        footer.addWidget(self.next_btn)
        ll.addLayout(footer)
        main.addWidget(left)
        self.detail,info=card(16,10)
        self.name=text("","heading",True)
        self.meta=text("","sub",True)
        self.badge=text("","title",True)
        self.reason=text("","sub",True)
        self.open_btn=button("Obrir seqüència",self.open,"primary","next")
        for w in (self.name,self.meta,self.badge,self.reason,self.open_btn):
            info.addWidget(w)
        info.addWidget(text("DADES DISPONIBLES","section"))
        self.facts=text("","",True)
        info.addWidget(self.facts)
        self.timeline=text("","sub",True)
        info.addWidget(self.timeline)
        tabs=row()
        self.note_title=text("AVISOS I NOTES","section")
        tabs.addWidget(self.note_title)
        tabs.addStretch()
        tabs.addWidget(button("Notes",self.notes,"link"))
        info.addLayout(tabs)
        self.messages=text("","sub",True)
        self.messages.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info.addWidget(self.messages)
        self.origin=text("","sub",True)
        self.origin.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info.addWidget(self.origin)
        info.addStretch()
        self.detail_area=scroll(self.detail)
        self.detail_area.setMinimumWidth(290)
        main.addWidget(self.detail_area)
        main.setSizes([740,340])
        main.setStretchFactor(0,3)
        main.setStretchFactor(1,1)
        root.addWidget(main,1)
        self.splitter=main
        self.shortcut=QShortcut(QKeySequence.Find,self)
        self.shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut.activated.connect(self.search.setFocus)
        self.next_shortcut=QShortcut(QKeySequence("F8"),self)
        self.next_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.next_shortcut.activated.connect(self.next_issue)
        self.apply()

    def showEvent(self,event):
        super().showEvent(event)
        QTimer.singleShot(0,self.refresh)

    def refresh(self):
        if self.scan or self.worker or not self.isVisible():
            return
        from hpsec_config import get_config
        get_config().reload()
        self.scan=Scan(self)
        self.scan.finished.connect(self.scanned)
        self.preview_btn.setEnabled(False)
        self.refresh_btn.setEnabled(False)
        self.caption.setText("Actualitzant l’inventari…")
        self.scan.start()

    def scanned(self):
        job=self.scan
        self.scan=None
        self.rows=job.rows
        self.signatures=getattr(job,"signatures",{})
        self.window.dashboard_panel.sequences=[r.seq for r in self.rows]
        self.refresh_btn.setEnabled(True)
        for combo,values in zip(self.searches,[["COLUMN","BP"],STATES,
                sorted({r.regime for r in self.rows}),sorted({r.seq.data_mode.upper() for r in self.rows if r.seq.data_mode}),
                sorted({r.seq.source_path for r in self.rows if r.seq.source_path})]):
            previous=combo.currentData()
            combo.blockSignals(True)
            title=combo.itemText(0)
            combo.clear()
            combo.addItem(title,None)
            for value in values:
                combo.addItem(Path(value).name if combo is self.searches[-1] else value,value)
            combo.setCurrentIndex(max(0,combo.findData(previous)))
            combo.blockSignals(False)
        self.searches[-1].setVisible(self.searches[-1].count()>2)
        if job.error:
            self.caption.setText("No s’ha pogut llegir l’inventari. "+job.error)
        elif not job.paths:
            self.caption.setText("Per començar, afegeix una carpeta de dades a Configuració → Sistema.")
            self.caption.setToolTip("Les rutes es desen només en aquesta instal·lació.")
        else:
            self.caption.setToolTip("\n".join(map(str,job.paths)))
            self.caption.setText("Inventari de treball    ·    "+ "    ·    ".join([
                f"{sum(r.method==k for r in self.rows)} {k}" for k in ("COLUMN","BP")]+[
                f"{sum(r.seq.n_inj_master for r in self.rows)} línies al MasterFile",
                f"{sum(r.seq.n_samples for r in self.rows)} mostres registrades"]))
        self.apply()
        job.deleteLater()

    def coverage(self):
        dlg=Coverage(self.filtered,self)
        if dlg.exec() and dlg.grid.currentRow()>=0:
            self.grid.setCurrentCell(dlg.grid.currentRow(),0)
        dlg.deleteLater()

    def choose_state(self,state):
        self.searches[1].setCurrentIndex(max(0,self.searches[1].findData(state or None)))
        self.apply()

    def clear(self):
        for w in [self.search]+self.searches:
            w.blockSignals(True)
            w.clear() if w is self.search else w.setCurrentIndex(0)
            w.blockSignals(False)
        self.apply()

    def apply(self,*args):
        method,state,regime,channel,folder=[c.currentData() for c in self.searches]
        base=visible(self.rows,self.search.text(),method,"",regime,channel,folder)
        self.filtered=[r for r in base if not state or r.state==state]
        for btn,label,key in self.metrics:
            count=sum(r.state==key for r in base) if key else len(base)
            btn.setText(f"{count}   {label}")
            btn.setToolTip(f"{label} · {count} dins dels filtres de cerca")
            btn.setChecked(key==(state or ""))
        self.grid.blockSignals(True)
        self.grid.clearContents()
        self.grid.setRowCount(len(self.filtered))
        selected=0
        for i,r in enumerate(self.filtered):
            if r.seq.seq_path==self.selected:
                selected=i
            day=".".join(r.date.split("-")[::-1]) if r.date else "—"
            for j,item in enumerate((cell(r.seq.seq_name,INK,True),cell(day,MUTED),cell(r.method),
                                     cell(r.state,COLORS[r.state],True),cell(""))):
                self.grid.setItem(i,j,item)
            self.grid.setCellWidget(i,4,progress_cell(r))
            self.grid.item(i,4).setToolTip("Importar · Verificar · Revisar · Quantificar · Exportar\n"+r.title+" · "+r.reason)
        self.grid.blockSignals(False)
        self.count.setText(f"{len(self.filtered)} de {len(self.rows)}  ·  {sum(r.seq.n_samples for r in self.filtered)} mostres registrades")
        self.next_btn.setEnabled(any(x.state in ("Revisar","Bloquejada") for x in self.filtered))
        self.coverage_btn.setEnabled(bool(self.filtered) and not self.scan)
        self.preview_btn.setEnabled(bool(self.filtered) and not self.worker and not self.scan)
        self.empty.setVisible(not self.filtered)
        self.grid.setVisible(bool(self.filtered))
        self.detail_area.setVisible(bool(self.filtered))
        if self.filtered:
            self.grid.setCurrentCell(selected,0)
            self.select(selected)
        else:
            self.empty.setText("Cap coincidència. Neteja els filtres." if self.rows else
                               "Sense seqüències. Comprova les carpetes a Configuració.")

    def select(self,i,*args):
        if not 0<=i<len(self.filtered):
            return
        r=self.filtered[i]
        s=r.seq
        self.selected=s.seq_path
        self.name.setText(s.seq_name)
        self.meta.setText("   ·   ".join([r.method,s.data_mode or "Canal pendent",r.regime]))
        self.badge.setText(r.state+"   ·   "+r.title)
        self.badge.setStyleSheet("color:"+COLORS[r.state]+";font-weight:bold;")
        self.reason.setText(r.reason)
        self.open_btn.setText("Obrir "+s.seq_name)
        recorded=s.n_inj_master or s.import_status.completed
        self.facts.setText((f"{s.n_samples} mostres   ·   {s.n_khp} KHP   ·   {s.n_blank} blancs\n"
            f"{s.n_pr} referències   ·   {s.n_control} controls\n"
            f"{s.n_inj_imported if s.import_status.completed else '—'} importades   ·   {s.n_inj_master or '—'} al MasterFile")
            if recorded else "Inventari pendent d’importació.")
        manifest=s.import_status.data or {}
        stats=manifest.get("stats") or {}
        if stats:
            coverage="   ·   ".join(f"{label} {stats.get(key,'—')}" for label,key in
                (("Direct","doc_direct_count"),("UIB","uib_count"),("DAD","dad_count")))
            self.facts.setText(self.facts.text()+"\n"+coverage)
            if manifest.get("parada_files"):
                self.facts.setText(self.facts.text()+"\nPARADA fora del recompte d’injeccions")
        done=[title for title,key in zip(STEPS,STAGE_KEYS) if getattr(s,key+"_status").completed]
        self.timeline.setText("Etapes desades\n"+("  ·  ".join(done) or "Cap resultat desat")+
                              ("\nPendent d’actualització" if s.analyze_stale else ""))
        msgs=list(inventory_notes(s))
        self.note_title.setText(f"AVISOS I NOTES  ·  {len(msgs)}")
        self.messages.setText("\n\n".join(f"{a}  ·  {m}" for a,_,m in msgs) or "Sense avisos ni notes registrats.")
        self.origin.setText("\n"+s.seq_path+("\nGrup amb "+str(len(s.siblings))+" seqüències vinculades" if s.siblings else ""))
        self.detail_area.verticalScrollBar().setValue(0)

    def current(self):
        i=self.grid.currentRow()
        return self.filtered[i] if 0<=i<len(self.filtered) else None

    def next_issue(self):
        n=len(self.filtered)
        for step in range(1,n+1):
            idx=(self.grid.currentRow()+step)%n
            if self.filtered[idx].state in ("Revisar","Bloquejada"):
                self.grid.setCurrentCell(idx,0)
                return

    def activate(self,item):
        self.open()

    def open(self,*_):
        r=self.current()
        if not r or self.worker or self.window.busy():
            return
        s=r.seq
        if not Path(s.seq_path).is_dir():
            self.window.set_status("Carpeta no disponible. Actualitza la cua.",6000)
            return
        if self.window.seq_path==s.seq_path and self.window.process_panel:
            self.window._show_wizard()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.window._on_sequence_selected(s.seq_path,"")

    def notes(self):
        if self.current() and not self.worker:
            self.window.dashboard_panel._edit_notes_popup(-1,self.current().seq)
            self.refresh()

    def preview(self):
        if self.window.busy() or self.worker or self.scan:
            return
        dlg=Preview(self.filtered,len(self.rows)-len(self.filtered),self)
        try:
            if not dlg.exec():
                return
            planned=dlg.chosen()
        finally:
            dlg.deleteLater()
        if not planned or self.window.busy():
            return
        from gui.models.sequence_state import _seq_status_signature
        from hpsec_workflow import same_sequence
        if any(same_sequence(r.seq.seq_path,self.window.seq_path) for r in planned):
            QMessageBox.information(self,"Seqüència oberta","Desmarca la seqüència activa per evitar substituir la revisió oberta.")
            return
        if any(self.signatures.get(r.seq.seq_path)!=_seq_status_signature(r.seq.seq_path) for r in planned):
            QMessageBox.warning(self,"Dades modificades","Ha canviat un resultat. Torna a revisar la previsió.")
            self.refresh()
            return
        sensitivity=None
        need=self.window.dashboard_panel._get_seqs_needing_uib_sensitivity([r.seq for r in planned])
        if need:
            sensitivity,ok=QInputDialog.getText(self,"Sensibilitat UIB","Valor per a "+", ".join(s.seq_name for s in need))
            if not ok or not sensitivity.strip():
                return
        self.worker=PlannedBatch(planned,sensitivity)
        self.worker.progress.connect(self.progress)
        self.worker.finished.connect(self.finished)
        self.preview_btn.setEnabled(False)
        self.refresh_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.stop_btn.show()
        self.stop_btn.setEnabled(True)
        self.window.rail.setEnabled(False)
        self.worker.start()

    def progress(self,current,total,message):
        self.window.show_progress(int(100*(current-1)/total))
        self.window.set_status(f"{current}/{total}  ·  {message}")

    def stop(self):
        self.worker.stop()
        self.stop_btn.setEnabled(False)
        self.window.set_status("El lot s’aturarà en acabar l’etapa en curs.")

    def finished(self,*args):
        worker=self.worker
        if worker.isRunning():
            QTimer.singleShot(50,self.finished)
            return
        self.last_batch=worker.outcomes
        self.worker=None
        worker.deleteLater()
        self.window.rail.setEnabled(True)
        self.history.show()
        self.stop_btn.hide()
        self.open_btn.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.window.show_progress(-1)
        self.refresh()
        self.outcomes()

    def outcomes(self):
        counts=Counter(r.state for r in self.last_batch)
        box=QMessageBox(self)
        box.setWindowTitle("Resultats del lot")
        box.setText(f"{counts['done']} acabades  ·  {counts['review']} per revisar  ·  {counts['failed']} errors  ·  {counts['cancelled']} aturades")
        box.setInformativeText("Sense quantificar ni exportar. El detall inclou el motiu de cada aturada.")
        box.setDetailedText("\n".join(f"{r.name} · {r.stage} · {r.reason}" for r in self.last_batch))
        box.exec()

