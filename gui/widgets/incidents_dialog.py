"""Registre i revisió manual de la resposta analítica."""
from pathlib import Path
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QFormLayout, QLineEdit, QPlainTextEdit, QMessageBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView, QCheckBox)
from PySide6.QtCore import Qt
import hpsec_incidents as records
import hpsec_calibrate as hc
from hpsec_config import get_config


class IncidentEditor(QDialog):
    def __init__(self, parent, seq_path, record=None):
        super().__init__(parent)
        self.record = record
        self.setWindowTitle("Revisar incidència" if record else "Nova incidència")
        self.setMinimumWidth(530)
        form = QFormLayout(self)
        self.seq = QComboBox()
        self.day = QLineEdit()
        self.day.setPlaceholderText("AAAA-MM-DD")
        form.addRow("Seqüència", self.seq)
        form.addRow("Data de l'observació", self.day)
        self.note = QPlainTextEdit()
        self.note.setMaximumHeight(90)
        if record:
            self.seq.addItem(record["sequence"])
            self.day.setText(record["date"])
            self.seq.setEnabled(False)
            self.day.setReadOnly(True)
            log = QPlainTextEdit()
            log.setReadOnly(True)
            log.setPlainText(describe(record))
            form.addRow("Historial", log)
        else:
            paths = {}
            for folder in get_config().get("paths", "data_folders") or []:
                base = Path(folder)
                if base.is_dir():
                    paths.update({p.name: str(p) for p in base.iterdir()
                                  if p.is_dir() and "_SEQ" in p.name.upper()})
            if seq_path:
                paths[Path(seq_path).name] = seq_path
            self.seq.addItem("Tria una seqüència…", None)
            for name in sorted(paths, reverse=True):
                self.seq.addItem(name, paths[name])
            self.seq.currentIndexChanged.connect(self._date)
            if seq_path:
                self.seq.setCurrentText(Path(seq_path).name)
        form.addRow("Justificació" if record else "Què has observat?", self.note)
        options = records.labels()
        for key, title in [("origin","Origen"),("persistence","Persistència"),("impact","Impacte"),("status","Decisió")]:
            box = QComboBox()
            for code, text in options[key].items():
                if key != "status" or record or code in ("observed","suspected"):
                    box.addItem(text, code)
            if record:
                box.setCurrentIndex(box.findData(record[key]))
            setattr(self, key, box)
            form.addRow(title, box)
        self.boundary = QLineEdit(self.day.text())
        form.addRow("Primer dia del règim", self.boundary)
        self.boundary.setEnabled(False)
        self.status.currentIndexChanged.connect(
            lambda: self.boundary.setEnabled(self.status.currentData()=="confirmed"))
        help_text = QLabel("La revisió bloqueja les ppm finals només de la seqüència indicada. "
            "Tancar la incidència retira aquest bloqueig. Només confirmar un canvi obre un règim per a COLUMN i BP.")
        help_text.setWordWrap(True)
        form.addRow(help_text)
        buttons = QHBoxLayout()
        cancel = QPushButton("Cancel·la")
        cancel.clicked.connect(self.reject)
        self.save = QPushButton("Desa la decisió" if record else "Registra")
        self.save.clicked.connect(self._save)
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(self.save)
        form.addRow(buttons)

    def _date(self):
        path = self.seq.currentData()
        self.day.setText((hc.get_seq_acquisition_date(path) or "") if path else "")

    def _save(self):
        status, origin, impact = self.status.currentData(), self.origin.currentData(), self.impact.currentData()
        persistence = self.persistence.currentData()
        note = self.note.toPlainText().strip()
        try:
            if self.record:
                boundary = self.boundary.text().strip()
                if status == "confirmed":
                    from datetime import date
                    boundary = date.fromisoformat(boundary).isoformat()
                    if QMessageBox.question(self, "Confirma el canvi de règim de resposta analítica",
                            f"Des del {boundary}, COLUMN i BP tindran un nou règim. "
                            "Les rectes dels altres règims quedaran bloquejades. Continuar?",
                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                        return
                records.resolve(self.record, status, note, boundary, impact=impact, origin=origin, persistence=persistence)
            else:
                if not self.seq.currentData():
                    raise ValueError("Tria una seqüència")
                records.register(self.seq.currentText(), self.day.text().strip(), note, origin, status, impact, persistence)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "No s'ha desat", str(exc))
            return
        self.accept()


def describe(row):
    labels = records.labels()
    lines = [row["sequence"] + " · " + row["date"]]
    for entry in row["history"]:
        lines.append(entry["timestamp"][:16].replace("T"," ") + " · " +
                     " · ".join(labels[k][entry[k]] for k in ("status","origin","persistence","impact")))
        lines.append(entry["note"])
    if row.get("regime_id"):
        lines.append(row["regime_id"] + " · " + row["boundary"])
    return "\n".join(lines)


class IncidentsDialog(QDialog):
    def __init__(self, parent, seq_path=None):
        super().__init__(parent)
        self.seq_path = seq_path
        self.changed = False
        self.setWindowTitle("Incidències i règims de resposta analítica")
        self.resize(990, 510)
        layout = QVBoxLayout(self)
        buttons = QHBoxLayout()
        self.all_seq = QCheckBox("Totes les seqüències")
        self.all_seq.setChecked(not seq_path)
        self.all_seq.setEnabled(bool(seq_path))
        self.all_seq.toggled.connect(self.refresh)
        buttons.addWidget(self.all_seq)
        buttons.addStretch()
        self.new = QPushButton("Nova incidència…")
        self.new.clicked.connect(lambda: self.edit(None))
        self.review = QPushButton("Revisa la incidència…")
        self.review.clicked.connect(lambda: self.edit(self.rows[self.table.currentRow()]))
        buttons.addWidget(self.new)
        buttons.addWidget(self.review)
        layout.addLayout(buttons)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Data","Seqüència","Origen","Decisió","Impacte inicial o actual","Observació"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5,QHeaderView.Stretch)
        self.table.currentCellChanged.connect(self.details)
        layout.addWidget(self.table, 2)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)
        close = QPushButton("Tanca")
        close.clicked.connect(self.accept)
        layout.addWidget(close, alignment=Qt.AlignRight)
        self.refresh()

    def refresh(self):
        self.table.setRowCount(0)
        self.rows = [x for x in reversed(records.history())
                     if self.all_seq.isChecked() or x["sequence"] == Path(self.seq_path).name]
        names = records.labels()
        self.table.setRowCount(len(self.rows))
        for i, x in enumerate(self.rows):
            data = [x["date"],x["sequence"],names["origin"][x["origin"]],names["status"][x["status"]],
                    names["impact"][x["impact"]] if x["status"] in ("observed","suspected") else "Tancada",
                    x["observation"]]
            for j, value in enumerate(data):
                self.table.setItem(i,j,QTableWidgetItem(value))
        if self.rows:
            self.table.selectRow(0)
        self.details()

    def details(self):
        idx = self.table.currentRow()
        row = self.rows[idx] if idx >= 0 else None
        self.review.setEnabled(bool(row and row["status"] in ("observed","suspected")))
        self.log.setPlainText(describe(row) if row else "Sense incidències registrades.")

    def edit(self, row):
        if IncidentEditor(self,self.seq_path,row).exec():
            self.changed = True
            self.refresh()


def open_incidents(parent, window, panel=None):
    try:
        path = getattr(window, "seq_path", None)
        dialog = IncidentsDialog(parent, path if panel else None)
        dialog.exec()
        if dialog.changed:
            data = getattr(window, "processed_data", None)
            if path and data:
                from hpsec_results import invalidate_stale
                invalidate_stale(data, path)
                wizard = getattr(window, "process_panel", None)
                target = panel or getattr(wizard, "quantify_panel", None)
                if target:
                    target.reset()
                    target.load(data)
                if wizard and data.get("quantification_pending"):
                    wizard._set_tab_state(3, "pending")
                    wizard._set_tab_state(4, "pending")
    except (OSError, ValueError) as exc:
        QMessageBox.warning(parent, "Registre d'incidències", str(exc))
