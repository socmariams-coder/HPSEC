"""Pas 5. Informe HTML de la seqüència. Obrir o canviar de pestanya no desa."""
from pathlib import Path
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
                                QFileDialog,QMessageBox)
from PySide6.QtCore import QUrl,Signal,Qt
from PySide6.QtGui import QDesktopServices
from hpsec_sequence_report import current_report,destination,regenerate,level_on_disk,STEPS
from hpsec_workflow import same_sequence


class ExportPanel(QWidget):
    export_completed=Signal(dict)

    def __init__(self,main_window):
        super().__init__()
        self.main_window=main_window
        self.worker=self._export_worker=None
        self._current_seq_path=""
        box=QVBoxLayout(self)
        box.setContentsMargins(30,26,30,30)
        box.setSpacing(16)
        title=QLabel("Informe de seqüència")
        title.setStyleSheet("font-size:23px;font-weight:600;color:#163750")
        box.addWidget(title)
        self.summary=QLabel()
        self.summary.setStyleSheet("background:#163b51;color:white;padding:16px;border-radius:6px;font-size:15px")
        self.balance=QLabel()
        self.balance.setWordWrap(True)
        self.balance.setStyleSheet("background:#e2f2ef;color:#07594e;padding:16px;font-size:15px")
        self.summary.setWordWrap(True)
        box.addWidget(self.summary)
        box.addWidget(self.balance)
        self.location=QLabel()
        self.location.setWordWrap(True)
        box.addWidget(self.location)
        actions=QHBoxLayout()
        self.open_btn=QPushButton("Obrir informe")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self.open_report)
        self.copy_btn=QPushButton("Desar una còpia…")
        self.copy_btn.clicked.connect(self.save_copy)
        self.generate_btn=QPushButton("Actualitzar informe")
        self.generate_btn.clicked.connect(lambda:self._run_generate())
        for btn in (self.open_btn,self.copy_btn,self.generate_btn):
            actions.addWidget(btn)
        actions.addStretch()
        box.addLayout(actions)
        self.status=QLabel()
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        for label in (self.summary,self.balance,self.location,self.status):
            label.setTextFormat(Qt.PlainText)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.fair_btn=QPushButton("Desar dades i traces…")
        self.fair_btn.clicked.connect(self.save_data)
        box.addStretch()
        box.addWidget(QLabel("Dades per a anàlisi externa · Opcional"))
        box.addWidget(self.fair_btn,0,Qt.AlignLeft)

    def showEvent(self,event):
        super().showEvent(event)
        self.populate()

    def populate(self,processed_data=None):
        seq=self.main_window.seq_path
        self._current_seq_path=seq or ""
        ready=bool(seq and current_report(seq))
        self.fair_btn.setEnabled(False)
        self.balance.setVisible(ready)
        self.open_btn.setEnabled(ready)
        self.copy_btn.setEnabled(ready)
        self.generate_btn.setEnabled(bool(seq))
        self.location.setText(str(destination(seq)) if seq else "")
        if ready:
            level=level_on_disk(seq)
            from hpsec_decisions import read,folder
            doc=read(folder(seq)/"review_result.json",{}) if level==5 else {}
            from hpsec_version import processing_label
            versions=doc.get("versions")
            label="   ·   "+processing_label(versions) if versions else ""
            self.summary.setText(f"{Path(seq).name}   ·   {STEPS[level-1]}   ·   {level}/5{label}")
            n=doc.get("n_exported",0)
            if n:
                ok,prov=doc["n_confirmed"],doc["n_provisional"]
                self.balance.setText(f"{n} mostres   ·   {ok} amb DOC final   ·   {prov} provisionals   ·   {n-ok-prov} sense ppm")
            elif level==5:
                self.balance.setText("Seqüència sense mostres ordinàries. Consulta els patrons i els controls a l’informe.")
            else:
                self.balance.setText("Informe parcial. Les concentracions pendents de confirmació són provisionals.")
            self.fair_btn.setEnabled(level==5 and n>0)
            self.status.setText("L'informe conté les etapes desades. La còpia es pot consultar sense connexió.")
        else:
            self.summary.setText("Informe pendent d'actualització")
            self.status.setText("Actualitza l'informe per incloure les darreres decisions desades.")

    def save_data(self):
        from hpsec_report_audit import export_data
        seq=self.main_window.seq_path
        if not seq or not current_report(seq):
            self.populate()
            return
        dest=QFileDialog.getExistingDirectory(self,"Carpeta on crear el paquet de dades")
        if not dest:
            return
        try:
            if not same_sequence(seq,self.main_window.seq_path):
                raise ValueError("Ha canviat la seqüència.")
            result=export_data(seq,Path(dest))
            self.status.setText("Dades desades · "+str(result))
        except Exception as exc:
            QMessageBox.warning(self,"Dades",str(exc))

    def reset(self):
        self._current_seq_path=""
        self.status.clear()

    def _run_generate(self,silent=False,seq_path=None,processed_data=None):
        seq=seq_path or self.main_window.seq_path
        if not seq or not same_sequence(seq,self.main_window.seq_path):
            return
        data=processed_data or self.main_window.processed_data or {}
        if data.get("seq_path") and not same_sequence(seq,data["seq_path"]):
            self.status.setText("La seqüència activa ha canviat.")
            return
        try:
            path,level=regenerate(seq,data.get("analysis_revision"),final=True)
        except Exception as exc:
            self.status.setText(str(exc))
            if same_sequence(seq,self.main_window.seq_path):
                self.export_completed.emit(dict(errors=[str(exc)]))
            return
        if same_sequence(seq,self.main_window.seq_path):
            self.populate()
            if not current_report(seq):
                self.status.setText("L’informe requereix una nova revisió.")
                return
            if level==5:
                self.export_completed.emit(dict(success=True,report=str(path),errors=[]))

    def open_report(self):
        seq=self.main_window.seq_path
        if not seq:
            return
        if not current_report(seq):
            if QMessageBox.question(self,"Informe","Vols actualitzar l'informe amb les dades desades?")!=QMessageBox.Yes:
                return
            try:
                regenerate(seq)
                self.populate()
            except Exception as exc:
                QMessageBox.warning(self,"Informe",str(exc))
                return
        if not same_sequence(seq,self.main_window.seq_path) or not current_report(seq):
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(destination(seq).absolute()))):
            QMessageBox.warning(self,"Informe","No s'ha pogut obrir el navegador.")

    def save_copy(self):
        seq=self.main_window.seq_path
        if not seq or not current_report(seq):
            self.populate()
            return
        filename,_=QFileDialog.getSaveFileName(self,"Desar una còpia",Path(seq).name+".html","HTML (*.html)")
        if not filename:
            return
        from PySide6.QtCore import QSaveFile,QIODevice
        try:
            if not current_report(seq):
                raise ValueError("Ha canviat l'informe. Torna a obrir-lo.")
            if Path(filename).suffix.lower()!=".html" or Path(filename).resolve()==destination(seq).resolve():
                raise ValueError("Tria un altre fitxer amb extensió .html.")
            if not same_sequence(seq,self.main_window.seq_path):
                raise ValueError("Ha canviat la seqüència.")
            content=destination(seq).read_bytes()
            out=QSaveFile(filename)
            if not out.open(QIODevice.WriteOnly) or out.write(content)!=len(content) or not out.commit():
                raise OSError(out.errorString())
            self.status.setText("Còpia desada · "+filename)
        except Exception as exc:
            QMessageBox.warning(self,"Informe",str(exc))
