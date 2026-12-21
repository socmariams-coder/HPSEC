# -*- coding: utf-8 -*-
"""
HPSEC Suite - Dashboard Panel
==============================

Vista general de totes les seqüències.
Disseny minimalista amb informació clara per columnes.
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QFrame,
    QProgressBar, QComboBox, QLineEdit, QMessageBox, QInputDialog,
    QStyledItemDelegate, QMenu
)
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QFont, QColor, QBrush

import os
import re
import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from gui.models.sequence_state import SequenceState, Phase, get_all_sequences
from gui.widgets.styles import (
    COLOR_SUCCESS, COLOR_WARNING, COLOR_ERROR,
    COLOR_PENDING, COLOR_CURRENT, COLOR_CAL_BG, COLOR_CAL_TEXT
)
from hpsec_config import get_config, get_data_folders
# NOTA: hpsec_import, hpsec_calibrate, hpsec_analyze, hpsec_reports
# s'importen lazy dins les funcions run_*() per accelerar l'arrencada.

# Paleta per a règims de resposta analítica (blocs de comparabilitat). Tons suaus que
# NO xoquen amb el blau de les SEQ_CAL ni amb els colors d'estat. S'assignen per
# ordre d'inici del règim; es reciclen si hi ha més règims que colors.
REGIME_PALETTE = ["#eaf4ea", "#fdf0e3", "#efeaf7", "#fdeaea", "#eaf0f7", "#f5f3e1"]

# Contrasenya per operacions batch i reset
BATCH_PASSWORD = "LEQUIA"


class SortableTableItem(QTableWidgetItem):
    """Item que ordena per UserRole si existeix, sinó per text."""
    def __lt__(self, other):
        my_data = self.data(Qt.UserRole)
        other_data = other.data(Qt.UserRole) if other else None

        # Si tots dos tenen UserRole numèric, ordenar per això
        if my_data is not None and other_data is not None:
            try:
                return float(my_data) < float(other_data)
            except (TypeError, ValueError):
                pass

        # Altrament, ordenar per text
        return self.text() < (other.text() if other else "")

# Constants de columna
COL_CHECK = 0
COL_NAME = 1
COL_DATE = 2
COL_MOSTRES = 3    # Nombre de mostres
COL_REF = 4        # Patrons de referència (KHP, PR)
COL_CTRL = 5       # Blancs i controls (MQ, NaOH, etc.)
COL_IMPORT = 6
COL_CAL = 7
COL_ANA = 8
COL_QUANT = 9     # Quantificar (v2.2.0)
COL_REVIEW = 10
COL_WARNINGS = 11 # Avisos de processament (recompte + tooltip)
COL_NOTES = 12    # Notes manuals
NUM_COLS = 13


# =============================================================================
# FUNCIONS CORE PER FASES INDIVIDUALS
# Cada funció executa UNA sola fase - cridem les funcions de hpsec_*.py
# =============================================================================

def run_import(seq_path, default_uib_sensitivity=None, siblings=None):
    """
    Executa IMPORT per una seqüència. Retorna (success, message, data).

    Args:
        seq_path: Path de la seqüència principal
        default_uib_sensitivity: Sensibilitat UIB per defecte (opcional)
        siblings: Llista de paths de siblings (282B_SEQ, 282C_SEQ...) o None
    """
    from hpsec_import import import_sequence, import_sequence_pack, save_import_manifest
    from hpsec_reports import generate_import_plots
    try:
        # Si hi ha siblings, usar import_sequence_pack
        if siblings:
            all_paths = [seq_path] + siblings
            result = import_sequence_pack(all_paths)
        else:
            result = import_sequence(seq_path)

        if result and result.get('success'):
            if result.get("data_mode") in ("DUAL", "UIB") and not result.get("uib_sensitivity"):
                from hpsec_workflow import set_uib
                from hpsec_import import load_manifest
                seq = ((load_manifest(seq_path) or {}).get("sequence") or {})
                if seq.get("uib_sensitivity"):
                    set_uib(result, seq["uib_sensitivity"], "manifest")
                elif default_uib_sensitivity:
                    set_uib(result, default_uib_sensitivity, "manual_batch")

            save_import_manifest(result)
            # Generar gràfics
            try:
                generate_import_plots(seq_path, result)
            except Exception:
                pass  # Continuar sense gràfics
            return True, "OK", result
        errors = result.get('errors', ['?']) if result else ['?']
        return False, f"Error: {errors[0]}", None
    except Exception as e:
        return False, str(e), None


def run_calibrate(seq_path, imported=None):
    """Executa CALIBRATE per una seqüència. Retorna (success, message, data)."""
    from hpsec_import import import_from_manifest
    from hpsec_calibrate import calibrate_from_import
    from hpsec_reports import generate_calibration_plots
    try:
        # IMPORTANT: El manifest JSON només conté metadades, no les dades reals.
        # Cal usar import_from_manifest per carregar les dades des dels fitxers.
        manifest_path = Path(seq_path) / "CHECK" / "data" / "import_manifest.json"
        if not manifest_path.exists():
            return False, "No importat", None

        # Reimportar dades usant el manifest
        if imported is None:
            imported = import_from_manifest(seq_path)
        if not imported or not imported.get("success"):
            errors = imported.get("errors", ["Error desconegut"]) if imported else ["Error importació"]
            return False, f"Error importació: {errors[0]}", None

        result = calibrate_from_import(imported)
        if result and result.get('success'):
            # Botó del dashboard (acció explícita): registrar KHP/QC
            from hpsec_calibrate import register_calibration_registry
            register_calibration_registry(seq_path, result)
            # Generar gràfics
            try:
                generate_calibration_plots(seq_path, result, imported)
            except Exception:
                pass  # Continuar sense gràfics
            return True, "OK", result
        return False, "; ".join((result or {}).get("errors") or ["Error de verificació"]), result
    except Exception as e:
        return False, str(e), None


def run_analyze(seq_path, verified=None, imported=None):
    """Executa ANALYZE per una seqüència. Retorna (success, message, data)."""
    from hpsec_import import import_from_manifest
    from hpsec_reports import generate_analysis_plots
    try:
        data_path = Path(seq_path) / "CHECK" / "data"

        # Llegir manifest i reimportar les dades completes
        # IMPORTANT: El manifest JSON només conté metadades, no les dades reals.
        # Cal usar import_from_manifest per carregar les dades des dels fitxers.
        manifest_path = data_path / "import_manifest.json"
        if not manifest_path.exists():
            return False, "No importat", None

        # Reimportar dades usant el manifest
        if imported is None:
            imported = import_from_manifest(seq_path)
        if not imported or not imported.get("success"):
            errors = imported.get("errors", ["Error desconegut"]) if imported else ["Error importació"]
            return False, f"Error importació: {errors[0]}", None

        from hpsec_workflow import analyze_stage, persisted_calibration, persist_analysis
        calibrated = verified if verified is not None else persisted_calibration(seq_path)
        result = analyze_stage(imported, calibrated)
        if result and result.get('success'):
            persist_analysis(result)
            # Regla 3: l'índex de mostres s'actualitza en executar l'etapa (botó)
            try:
                from hpsec_samples_db import register_samples_from_analysis
                register_samples_from_analysis(result)
            except Exception as _e:
                logging.getLogger(__name__).warning("Samples_Index: %s", _e)
            # Generar gràfics
            try:
                generate_analysis_plots(seq_path, result)
            except Exception:
                pass  # Continuar sense gràfics
            return True, "OK", result
        errors = result.get('errors', ['?']) if result else ['?']
        return False, f"Error: {errors[0]}", None
    except Exception as e:
        return False, str(e), None




class SingleSeqWorker(QThread):
    """
    Worker per processar UNA seqüència (cas habitual).
    Executa totes les fases pendents: Import → Calibrate → Analyze.
    """
    progress = Signal(str)
    finished = Signal(bool, str)

    def __init__(self, seq_state):
        super().__init__()
        self.seq = seq_state

    def run(self):
        """Processa una seqüència executant les fases pendents."""
        from hpsec_workflow import run_steps
        order = [(Phase.IMPORT, self.seq.import_status),
                 (Phase.CALIBRATE, self.seq.calibrate_status),
                 (Phase.ANALYZE, self.seq.analyze_status)]
        phases = []
        for phase, status in order:
            if phases or not status.completed:
                phases.append(phase)
        if not phases:
            self.finished.emit(True, "Ja analitzada. Obre l'assistent per quantificar.")
            return
        steps = sequence_steps(self.seq, phases, None, self.progress.emit)
        outcome = run_steps(self.seq.seq_name, steps, lambda: False, lambda *_: None)
        self.finished.emit(outcome.state == "done", outcome.reason)


def sequence_steps(seq, phases, sensitivity, progress):
    """Una importació compartida dins de l'execució. Només reprendre de disc si cal."""
    from functools import partial
    imported = verified = snapshot = None

    def execute(phase, title):
        nonlocal imported, verified, snapshot
        from hpsec_workflow import preserve_results, retire_after
        if phase == phases[0]:
            snapshot = preserve_results(seq.seq_path)
        progress(title)
        if phase == Phase.IMPORT:
            ok, msg, imported = run_import(seq.seq_path, sensitivity, getattr(seq, "siblings", []))
            if ok:
                retire_after(snapshot, 0)
            return ok, msg, imported
        if phase == Phase.CALIBRATE:
            ok, msg, verified = run_calibrate(seq.seq_path, imported)
            if ok:
                retire_after(snapshot, 1)
            return ok, msg, verified
        if phase == Phase.ANALYZE:
            result = run_analyze(seq.seq_path, verified, imported)
            if result[0]:
                retire_after(snapshot, 2)
            return result
        raise ValueError(f"Etapa desconeguda: {phase}")

    titles = {Phase.IMPORT: "Importar", Phase.CALIBRATE: "Verificar", Phase.ANALYZE: "Analitzar"}
    for phase in phases:
        title = titles.get(phase, str(phase))
        yield title, partial(execute, phase, title)


class BatchWorker(QThread):
    """
    Worker per processar múltiples seqüències.

    EXECUCIÓ HORITZONTAL: per cada seqüència, executa TOTES les fases.
    Això és més robust — si una SEQ falla, les següents continuen.
    """
    progress = Signal(int, int, str)  # current, total, message
    seq_completed = Signal(str, bool, str)  # seq_name, success, message
    finished = Signal(int, int)  # success_count, fail_count

    def __init__(self, sequences, phases, default_uib_sensitivity=None):
        super().__init__()
        self.sequences = sequences
        self.phases = phases
        self.default_uib_sensitivity = default_uib_sensitivity
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def _steps(self, seq, index):
        def progress(title):
            self.progress.emit(index, len(self.sequences), f"{seq.seq_name} · {title}")
        return sequence_steps(seq, self.phases, self.default_uib_sensitivity, progress)

    def run(self):
        from hpsec_workflow import run_steps
        self.outcomes = []
        for i, seq in enumerate(self.sequences, 1):
            def notify(title, ok, reason):
                self.seq_completed.emit(seq.seq_name, ok, f"{title}: {reason}")
            outcome = run_steps(seq.seq_name, self._steps(seq, i),
                                lambda: self._stop_requested, notify)
            self.outcomes.append(outcome)
        self.finished.emit(sum(x.state == "done" for x in self.outcomes),
                           sum(x.state == "failed" for x in self.outcomes))


class DashboardPanel(QWidget):
    """Dashboard - Vista general de seqüències."""

    sequence_selected = Signal(str, str)

    # Noms de les etapes
    STAGE_NAMES = ["Importar", "Verificar", "Analitzar", "Quantificar", "Exportar"]

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.sequences = []
        self.filtered_sequences = []
        self.batch_worker = None
        self.single_worker = None

        self._loading_overlay = None
        self._is_loading = False  # Evita doble-clic mentre carrega
        self._loaded_once = False
        self._setup_ui()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._is_loading:
            self.refresh_sequences()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # === HEADER: Títol ===
        header = QHBoxLayout()
        header.setSpacing(16)

        self.lbl_title = QLabel("Seqüències")
        self.lbl_title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        header.addWidget(self.lbl_title)

        header.addStretch()
        layout.addLayout(header)

        # === FILA 1: Estadístiques + Botons ===
        stats_row = QHBoxLayout()
        stats_row.setSpacing(16)

        # Estadístiques per etapa
        self.lbl_stats = QLabel()
        self.lbl_stats.setFont(QFont("Segoe UI", 10))
        stats_row.addWidget(self.lbl_stats)

        stats_row.addStretch()

        # Botons
        self.refresh_btn = QPushButton("Actualitzar")
        self.refresh_btn.clicked.connect(self.refresh_sequences)
        stats_row.addWidget(self.refresh_btn)

        layout.addLayout(stats_row)

        # === FILA 2: Filtres ===
        filter_layout = QHBoxLayout()
        filter_layout.setSpacing(12)

        # Filtre Tipus (Column/BP)
        filter_layout.addWidget(QLabel("Tipus:"))
        self.filter_tipus = QComboBox()
        self.filter_tipus.addItems(["Tots", "Column", "BP"])
        self.filter_tipus.setMinimumWidth(80)
        self.filter_tipus.currentTextChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.filter_tipus)

        # Filtre Mode (Dual/Direct/UIB)
        filter_layout.addWidget(QLabel("Mode:"))
        self.filter_mode = QComboBox()
        self.filter_mode.addItems(["Tots", "DUAL", "DIRECT", "UIB"])
        self.filter_mode.setMinimumWidth(80)
        self.filter_mode.currentTextChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.filter_mode)

        # Filtre Estat
        filter_layout.addWidget(QLabel("Estat:"))
        self.filter_estat = QComboBox()
        self.filter_estat.addItems(["Tots", "Pendent", "En curs", "Complet", "Error"])
        self.filter_estat.setMinimumWidth(90)
        self.filter_estat.currentTextChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.filter_estat)

        # Filtre Carpeta (visible només amb >1 carpeta)
        self.lbl_filter_carpeta = QLabel("Carpeta:")
        filter_layout.addWidget(self.lbl_filter_carpeta)
        self.filter_carpeta = QComboBox()
        self.filter_carpeta.addItem("Totes")
        self.filter_carpeta.setMinimumWidth(90)
        self.filter_carpeta.currentTextChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.filter_carpeta)
        # Amagar per defecte — es mostra si >1 carpeta
        self.lbl_filter_carpeta.setVisible(False)
        self.filter_carpeta.setVisible(False)

        filter_layout.addSpacing(20)

        # Cerca
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Cercar...")
        self.search_edit.setMaximumWidth(150)
        self.search_edit.textChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.search_edit)

        filter_layout.addStretch()

        layout.addLayout(filter_layout)

        # === FILA 3: Barra d'accions batch ===
        batch_bar = QHBoxLayout()
        batch_bar.setSpacing(8)

        self.btn_select_filtered = QPushButton("✓ Sel. filtrades")
        self.btn_select_filtered.clicked.connect(self._select_filtered)
        batch_bar.addWidget(self.btn_select_filtered)

        self.btn_deselect_all = QPushButton("✗ Deseleccionar")
        self.btn_deselect_all.clicked.connect(self._deselect_all)
        batch_bar.addWidget(self.btn_deselect_all)

        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #ccc;")
        batch_bar.addWidget(sep)

        self.lbl_selected = QLabel("Seleccionades: 0")
        self.lbl_selected.setFont(QFont("Segoe UI", 9))
        self.lbl_selected.setStyleSheet("color: #555;")
        batch_bar.addWidget(self.lbl_selected)

        batch_bar.addStretch()

        # Botó Processar amb menú per etapa + reset
        self.btn_batch_process = QPushButton("▶ Processar ▾")
        process_menu = QMenu(self)
        process_menu.addAction("Importar seleccionades", lambda: self._batch_process_stage(Phase.IMPORT))
        process_menu.addAction("Verificar seleccionades", lambda: self._batch_process_stage(Phase.CALIBRATE))
        process_menu.addAction("Analitzar seleccionades", lambda: self._batch_process_stage(Phase.ANALYZE))
        process_menu.addSeparator()
        process_menu.addAction("Preparar fins a Analitzar", lambda: self._batch_process_stage(None))
        self.btn_batch_process.setMenu(process_menu)
        self.btn_stop_batch = QPushButton("Atura després de l’etapa")
        self.btn_stop_batch.setVisible(False)
        self.btn_stop_batch.clicked.connect(self._stop_batch)
        batch_bar.addWidget(self.btn_stop_batch)
        self.btn_reset = QPushButton("Restableix…")
        process_menu = QMenu(self.btn_reset)
        process_menu.addAction("↺ Reset des d'Importar", lambda: self._batch_reset_stage(0))
        process_menu.addAction("↺ Reset des de Verificar", lambda: self._batch_reset_stage(1))
        process_menu.addAction("↺ Reset des d'Analitzar", lambda: self._batch_reset_stage(2))
        process_menu.addAction("↺ Reset Resultats", lambda: self._batch_reset_stage(3))
        self.btn_reset.setMenu(process_menu)
        batch_bar.addWidget(self.btn_reset)
        batch_bar.addWidget(self.btn_batch_process)

        layout.addLayout(batch_bar)

        # === TAULA DE SEQÜÈNCIES ===
        self.table = QTableWidget()
        self.table.setColumnCount(NUM_COLS)
        self.table.setHorizontalHeaderLabels([
            "", "Seqüència", "Data", "Mostres", "Ref", "Ctrl",
            "Importar", "Verificar", "Analitzar", "Quantificar", "Exportar",
            "Avisos", "Notes"
        ])

        # Tooltips per capçaleres
        self.table.horizontalHeaderItem(COL_MOSTRES).setToolTip("Nombre de mostres")
        self.table.horizontalHeaderItem(COL_REF).setToolTip("Patrons de referència (KHP, PR)")
        self.table.horizontalHeaderItem(COL_CTRL).setToolTip("Blancs i controls (MQ, NaOH, etc.)")
        self.table.horizontalHeaderItem(COL_WARNINGS).setToolTip("Avisos de processament")
        self.table.horizontalHeaderItem(COL_NOTES).setToolTip("Doble-clic per afegir notes")

        # Configurar columnes - autoajust amb mínims per capçaleres
        h = self.table.horizontalHeader()

        # Primer: ResizeToContents per totes (ajusta a contingut)
        for i in range(self.table.columnCount()):
            if i not in (COL_NOTES,):
                h.setSectionResizeMode(i, QHeaderView.ResizeToContents)

        # Notes expandeix per omplir espai restant
        h.setSectionResizeMode(COL_NOTES, QHeaderView.Stretch)

        # Checkbox columna fixa
        h.setSectionResizeMode(COL_CHECK, QHeaderView.Fixed)
        h.resizeSection(COL_CHECK, 28)

        # Mínims per assegurar que capçaleres es veuen
        self._header_min_widths = {
            COL_NAME: 110,
            COL_DATE: 70,
            COL_MOSTRES: 55,
            COL_REF: 35,
            COL_CTRL: 35,
            COL_IMPORT: 60,
            COL_CAL: 60,
            COL_ANA: 60,
            COL_QUANT: 60,
            COL_REVIEW: 55,
            COL_WARNINGS: 50,
        }

        # Estil per mantenir colors dels punts en selecció
        self.table.setStyleSheet("""
            QTableWidget {
                gridline-color: #ddd;
            }
            QTableWidget::item:selected {
                background-color: #d5e8f7;
            }
            QTableWidget::item:hover {
                background-color: #ecf0f1;
            }
        """)

        # Permetre ordenació (per data descendent — SEQs recents primer)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(COL_NAME, Qt.DescendingOrder)

        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(False)  # Treure ombrejat alternatiu
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.itemChanged.connect(self._on_item_changed)

        # Menú contextual (clic dret)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_context_menu)

        layout.addWidget(self.table)

        # Llegenda de règims de resposta analítica (només visible si n'hi ha de definits)
        self.lbl_regime_legend = QLabel()
        self.lbl_regime_legend.setTextFormat(Qt.RichText)
        self.lbl_regime_legend.setWordWrap(True)
        self.lbl_regime_legend.setStyleSheet("font-size:11px; color:#555; padding:3px 4px;")
        self.lbl_regime_legend.setVisible(False)
        layout.addWidget(self.lbl_regime_legend)

    def _update_regime_legend(self):
        """Mostra la llegenda de colors de règim (o la amaga si no n'hi ha)."""
        if not hasattr(self, "lbl_regime_legend"):
            return
        regimes = getattr(self, "_regimes_sorted", [])
        if not regimes:
            self.lbl_regime_legend.setVisible(False)
            return
        chips = []
        for rg in regimes:
            col = self._regime_color.get(rg["regime_id"])
            hexcol = col.name() if col else "#eeeeee"
            end = rg.get("end_date") or "obert"
            chips.append(
                f"<span style='background:{hexcol}; padding:1px 7px; "
                f"border:1px solid #bbb; border-radius:3px;'>&nbsp;</span> "
                f"{rg['regime_id']} ({rg.get('start_date')} → {end})")
        self.lbl_regime_legend.setText(
            "<b>Règims de resposta analítica</b> &nbsp; " + " &nbsp;&nbsp;&nbsp; ".join(chips))
        self.lbl_regime_legend.setVisible(True)

    def refresh_sequences(self):
        cfg = get_config()
        cfg.reload()
        data_folders = get_data_folders()
        self.sequences = get_all_sequences(data_folders)

        # Actualitzar títol
        if len(data_folders) == 1:
            folder_short = os.path.basename(data_folders[0]) or data_folders[0]
            self.lbl_title.setText(f"{len(self.sequences)} Seqüències ({folder_short})")
            self.lbl_title.setToolTip(data_folders[0])
        elif data_folders:
            self.lbl_title.setText(f"{len(self.sequences)} Seqüències")
            self.lbl_title.setToolTip("\n".join(data_folders))
        else:
            self.lbl_title.setText("Seqüències")
            self.lbl_title.setToolTip("Cap carpeta configurada")

        # Actualitzar combo carpeta
        folder_names = sorted(set(s.source_folder for s in self.sequences if s.source_folder))
        multi_folder = len(folder_names) > 1
        self.lbl_filter_carpeta.setVisible(multi_folder)
        self.filter_carpeta.setVisible(multi_folder)

        self.filter_carpeta.blockSignals(True)
        current = self.filter_carpeta.currentText()
        self.filter_carpeta.clear()
        self.filter_carpeta.addItem("Totes")
        self.filter_carpeta.addItems(folder_names)
        idx = self.filter_carpeta.findText(current)
        self.filter_carpeta.setCurrentIndex(max(0, idx))
        self.filter_carpeta.blockSignals(False)

        self._apply_filter()
        self._update_stats()

    def _apply_filter(self):
        filter_tipus = self.filter_tipus.currentText()
        filter_mode = self.filter_mode.currentText()
        filter_estat = self.filter_estat.currentText()
        filter_carpeta = self.filter_carpeta.currentText()
        search_text = self.search_edit.text().lower()

        self.filtered_sequences = []

        for seq in self.sequences:
            # Filtre cerca
            if search_text and search_text not in seq.seq_name.lower():
                continue

            # Filtre carpeta
            if filter_carpeta != "Totes" and seq.source_folder != filter_carpeta:
                continue

            # Filtre tipus (Column/BP)
            if filter_tipus == "Column" and "_BP" in seq.seq_name.upper():
                continue
            elif filter_tipus == "BP" and "_BP" not in seq.seq_name.upper():
                continue

            # Filtre mode (Dual/Direct/UIB)
            if filter_mode != "Tots":
                if seq.data_mode.upper() != filter_mode.upper():
                    continue

            # Filtre estat
            if filter_estat == "Pendent" and seq.progress_pct > 0:
                continue
            elif filter_estat == "En curs" and (seq.progress_pct == 0 or seq.progress_pct == 100):
                continue
            elif filter_estat == "Complet" and seq.progress_pct < 100:
                continue
            elif filter_estat == "Error":
                # Filtrar per seqüències amb errors
                has_error = (
                    seq.import_state == 'error' or
                    seq.calibrate_state == 'error' or
                    seq.analyze_state == 'error' or
                    seq.review_state == 'error'
                )
                if not has_error:
                    continue
            self.filtered_sequences.append(seq)

        self._update_table()

    def _build_name_tooltip(self, seq):
        """Construeix tooltip enriquit pel nom (Tipus + Mode + versió + origen + siblings)."""
        from hpsec_version import SUITE_VERSION
        parts = []
        # Tipus i mode
        method = seq.method if seq.method else "?"
        data_mode = seq.data_mode if seq.data_mode else "?"
        parts.append(f"{method} · {data_mode}")

        # Versió de processament
        if seq.suite_version:
            version_str = f"Processada amb v{seq.suite_version}"
            if seq.suite_version != SUITE_VERSION:
                version_str += f"  (actual: v{SUITE_VERSION})"
            parts.append(version_str)
        elif seq.import_status.completed:
            parts.append("Processada amb versió desconeguda")

        # Origen (si multi-folder)
        if seq.source_folder:
            parts.append(f"Carpeta: {seq.source_folder}")

        # Siblings
        if seq.siblings:
            sibling_names = [os.path.basename(s) for s in seq.siblings]
            parts.append(f"Pack amb {len(seq.siblings)} siblings:")
            parts.extend(f"  {s}" for s in sibling_names)

        # Twin cross-method (COLUMN <-> BP)
        if seq.twin_seq_name:
            pct = f" ({seq.twin_match_pct:.0f}%)" if seq.twin_match_pct > 0 else ""
            parts.append(f"Twin: {seq.twin_seq_name}{pct}")

        return "\n".join(parts)

    @staticmethod
    def _seq_date_iso(seq):
        """Data de la SEQ en ISO (YYYY-MM-DD), accepti el format que accepti seq_date."""
        s = (getattr(seq, "seq_date", "") or "").strip()
        if not s or s == "-":
            return ""
        if re.match(r"\d{4}-\d{2}-\d{2}", s):
            return s[:10]
        try:
            d, m, y = s.split("/")
            y = int(y)
            y = 2000 + y if y < 100 else y
            return f"{y:04d}-{int(m):02d}-{int(d):02d}"
        except Exception:
            return ""

    def _seq_regime(self, seq):
        """Règim (dict) que conté la data de la SEQ, o None. Usa l'índex cachejat."""
        iso = self._seq_date_iso(seq)
        if not iso:
            return None
        for rg in getattr(self, "_regimes_sorted", []):
            start = rg.get("start_date", "")
            end = rg.get("end_date")
            if start <= iso and (end is None or iso <= end):
                return rg
        return None

    def _update_table(self):
        # Bloquejar signals i sorting mentre actualitzem
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)

        # Índex de règims de resposta analítica (color per bloc de comparabilitat).
        self._regimes_sorted = []
        self._regime_color = {}
        open_incidents = {}
        try:
            from hpsec_incidents import history, labels
            for event in history():
                if event["status"] in ("observed","suspected"):
                    open_incidents.setdefault(event["sequence"], []).append(event)
        except OSError as exc:
            logging.getLogger(__name__).warning("Registre d'incidències no disponible: %s", exc)
        try:
            from hpsec_calibrate import get_regimes
            self._regimes_sorted = get_regimes()
            for i, rg in enumerate(self._regimes_sorted):
                self._regime_color[rg["regime_id"]] = QColor(
                    REGIME_PALETTE[i % len(REGIME_PALETTE)])
        except Exception:
            pass
        self._update_regime_legend()

        try:
            for seq in self.filtered_sequences:
                try:
                    row = self.table.rowCount()
                    self.table.insertRow(row)

                    # Seqüència de calibratge: es mostra marcada (abans se saltava amb
                    # 'continue' i passava desapercebuda). El dashboard és el punt
                    # d'ancoratge, també per les calibracions.
                    is_cal = getattr(seq, "is_cal", False)
                    cal_bg = QColor(COLOR_CAL_BG) if is_cal else None

                    # Règim de resposta analítica de la SEQ (per la franja de color a l'esquerra).
                    regime = self._seq_regime(seq)
                    regime_bg = self._regime_color.get(regime["regime_id"]) if regime else None

                    # Col CHECK: checkbox + franja de color del règim (si n'hi ha).
                    item_check = QTableWidgetItem()
                    item_check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                    item_check.setCheckState(Qt.Unchecked)
                    if regime_bg:
                        item_check.setBackground(regime_bg)
                    elif cal_bg:
                        item_check.setBackground(cal_bg)
                    self.table.setItem(row, COL_CHECK, item_check)

                    # Col NAME: Nom (marca CAL + indicador de siblings)
                    display_name = f"🔧 {seq.seq_name}" if is_cal else seq.seq_name
                    if seq.siblings:
                        display_name = f"{display_name} [+{len(seq.siblings)}]"
                    item_name = SortableTableItem(display_name)
                    # UserRole = número SEQ per ordenació numèrica descendent
                    seq_num_match = re.match(r'(\d+)', seq.seq_name)
                    item_name.setData(Qt.UserRole, int(seq_num_match.group(1)) if seq_num_match else 0)
                    item_name.setData(Qt.UserRole + 1, seq.seq_path)
                    item_name.setFlags(item_name.flags() & ~Qt.ItemIsEditable)
                    if is_cal:
                        item_name.setForeground(QColor(COLOR_CAL_TEXT))
                        font = item_name.font()
                        font.setBold(True)
                        item_name.setFont(font)
                        item_name.setBackground(cal_bg)
                    # Tooltip enriquit: Tipus + Mode + siblings (+ règim si n'hi ha)
                    tip = self._build_name_tooltip(seq)
                    if regime:
                        end = regime.get("end_date") or "obert"
                        tip += (f"\nRègim de resposta analítica: {regime['regime_id']} "
                                f"({regime.get('start_date')} → {end})")
                    for event in open_incidents.get(seq.seq_name, []):
                        item_name.setForeground(QColor("#A44816"))
                        tip += ("\n" + labels()["status"][event["status"]] + " · "
                                + labels()["impact"][event["impact"]] + " · " + event["observation"])
                    item_name.setToolTip(tip)
                    self.table.setItem(row, COL_NAME, item_name)

                    # Col DATE: Data (amb valor ordenable)
                    date_display = seq.seq_date if seq.seq_date else "-"
                    item_date = SortableTableItem(date_display)
                    item_date.setTextAlignment(Qt.AlignCenter)
                    item_date.setForeground(QColor("#666"))
                    item_date.setFlags(item_date.flags() & ~Qt.ItemIsEditable)
                    if cal_bg:
                        item_date.setBackground(cal_bg)
                    # Guardar data en format ordenable (YYYYMMDD) — sempre DD/MM/YY normalitzat
                    if seq.seq_date and seq.seq_date != "-":
                        try:
                            d, m, y = seq.seq_date.split('/')
                            y = int(y)
                            y = 2000 + y if y < 100 else y
                            item_date.setData(Qt.UserRole, y * 10000 + int(m) * 100 + int(d))
                        except Exception:
                            item_date.setData(Qt.UserRole, 0)
                    else:
                        item_date.setData(Qt.UserRole, 0)
                    self.table.setItem(row, COL_DATE, item_date)

                    # Col MOSTRES: nombre de mostres
                    n_samples = seq.n_samples or 0
                    n_imp = seq.n_inj_imported
                    n_mst = seq.n_inj_master
                    incomplete = n_mst > 0 and n_imp < n_mst and seq.import_status.completed

                    if seq.import_status.completed:
                        mostres_text = str(n_samples) if n_samples else "-"
                        mostres_tooltip = f"{n_samples} mostres"
                        if incomplete:
                            mostres_tooltip += f"\nIMPORTACIÓ INCOMPLETA: {n_imp}/{n_mst}"
                    else:
                        mostres_text = "-"
                        mostres_tooltip = "Pendent d'importar"

                    item_mostres = SortableTableItem(mostres_text)
                    item_mostres.setData(Qt.UserRole, n_samples)
                    item_mostres.setTextAlignment(Qt.AlignCenter)
                    item_mostres.setForeground(QColor(COLOR_ERROR) if incomplete else QColor("#666"))
                    item_mostres.setFlags(item_mostres.flags() & ~Qt.ItemIsEditable)
                    item_mostres.setToolTip(mostres_tooltip)
                    if cal_bg:
                        item_mostres.setBackground(cal_bg)
                    self.table.setItem(row, COL_MOSTRES, item_mostres)

                    # Col REF: patrons de referència (KHP, PR)
                    n_khp = seq.n_khp or 0
                    n_pr = seq.n_pr or 0
                    n_ref = n_khp + n_pr

                    if seq.import_status.completed:
                        ref_text = str(n_ref) if n_ref else "-"
                        ref_parts = []
                        if n_khp:
                            ref_parts.append(f"{n_khp} KHP")
                        if n_pr:
                            ref_parts.append(f"{n_pr} PR")
                        ref_tooltip = " · ".join(ref_parts) if ref_parts else "Cap patró"
                    else:
                        ref_text = "-"
                        ref_tooltip = "Pendent d'importar"

                    item_ref = SortableTableItem(ref_text)
                    item_ref.setData(Qt.UserRole, n_ref)
                    item_ref.setTextAlignment(Qt.AlignCenter)
                    item_ref.setForeground(QColor("#666"))
                    item_ref.setFlags(item_ref.flags() & ~Qt.ItemIsEditable)
                    item_ref.setToolTip(ref_tooltip)
                    if cal_bg:
                        item_ref.setBackground(cal_bg)
                    self.table.setItem(row, COL_REF, item_ref)

                    # Col CTRL: blancs i controls (MQ, NaOH, etc.)
                    n_blank = seq.n_blank or 0
                    n_control = seq.n_control or 0
                    n_ctrl = n_blank + n_control

                    if seq.import_status.completed:
                        ctrl_text = str(n_ctrl) if n_ctrl else "-"
                        ctrl_parts = []
                        if n_blank:
                            ctrl_parts.append(f"{n_blank} Blanc")
                        if n_control:
                            ctrl_parts.append(f"{n_control} Control")
                        ctrl_tooltip = " · ".join(ctrl_parts) if ctrl_parts else "Cap blanc/control"
                    else:
                        ctrl_text = "-"
                        ctrl_tooltip = "Pendent d'importar"

                    item_ctrl = SortableTableItem(ctrl_text)
                    item_ctrl.setData(Qt.UserRole, n_ctrl)
                    item_ctrl.setTextAlignment(Qt.AlignCenter)
                    item_ctrl.setForeground(QColor("#666"))
                    item_ctrl.setFlags(item_ctrl.flags() & ~Qt.ItemIsEditable)
                    item_ctrl.setToolTip(ctrl_tooltip)
                    if cal_bg:
                        item_ctrl.setBackground(cal_bg)
                    self.table.setItem(row, COL_CTRL, item_ctrl)

                    # Fases (Importar, Verificar, Analitzar, Quantificar, Exportar)
                    # Quantificar: estat reflectit segons quantify_status (cau a Exportar/Review en v2.2.0)
                    phases_data = [
                        (seq.import_status, seq.import_state, "Importar", seq.import_warnings),
                        (seq.calibrate_status, seq.calibrate_state, "Verificar", seq.calibrate_warnings),
                        (seq.analyze_status, seq.analyze_state, "Analitzar", seq.analyze_warnings),
                        (seq.quantify_status, getattr(seq, 'quantify_state', 'pending'),
                         "Quantificar", getattr(seq, 'quantify_warnings', [])),
                        (seq.review_status, seq.review_state, "Exportar", seq.review_warnings),
                    ]

                    current_phase_idx = None
                    for i, (status, _, _, _) in enumerate(phases_data):
                        if not status.completed:
                            current_phase_idx = i
                            break

                    phase_cols = [COL_IMPORT, COL_CAL, COL_ANA, COL_QUANT, COL_REVIEW]
                    for col_offset, (status, state, phase_name, phase_warnings) in enumerate(phases_data):
                        col = phase_cols[col_offset]
                        item = QTableWidgetItem()
                        item.setTextAlignment(Qt.AlignCenter)
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)

                        font = item.font()
                        font.setPointSize(11)
                        item.setFont(font)

                        if is_cal and col_offset > 0:
                            item.setText("—")
                            item.setForeground(QColor(COLOR_PENDING))
                            item.setToolTip("Flux calibració (sense wizard)")
                            if cal_bg:
                                item.setBackground(cal_bg)
                        elif state == 'ok':
                            item.setText("✔")
                            item.setForeground(QColor(COLOR_SUCCESS))
                            timestamp = status.timestamp[:16] if status.timestamp else ""
                            tooltip = f"{phase_name}: Completat"
                            if timestamp:
                                tooltip += f"\n{timestamp}"
                            item.setToolTip(tooltip)
                            if cal_bg:
                                item.setBackground(cal_bg)
                        elif state == 'warning':
                            item.setText("⚠")
                            item.setForeground(QColor(COLOR_WARNING))
                            tooltip_parts = []
                            if phase_name == "Importar" and seq.import_incomplete:
                                tooltip_parts.append(f"{seq.n_inj_imported}/{seq.n_inj_master} injeccions importades")
                            if phase_warnings:
                                tooltip_parts.extend(phase_warnings[:5])
                            elif phase_name == "Verificar":
                                tooltip_parts.append(f"KHP sibling ({seq.khp_source})")
                            if tooltip_parts:
                                tooltip = f"{phase_name}:\n" + "\n".join(tooltip_parts)
                            else:
                                tooltip = f"{phase_name}: Avisos"
                            item.setToolTip(tooltip)
                            if cal_bg:
                                item.setBackground(cal_bg)
                        elif state == 'error':
                            item.setText("×")
                            item.setForeground(QColor(COLOR_ERROR))
                            if phase_name == "Importar":
                                tooltip = f"{phase_name}: Error MasterFile"
                            elif phase_name == "Verificar" and not seq.has_khp:
                                tooltip = f"{phase_name}: Només històric!"
                            elif status.errors:
                                tooltip = f"{phase_name}: Error\n" + "\n".join(status.errors)
                            else:
                                tooltip = f"{phase_name}: Error"
                            item.setToolTip(tooltip)
                            if cal_bg:
                                item.setBackground(cal_bg)
                        else:  # pending
                            item.setText("○")
                            if current_phase_idx == col_offset:
                                item.setForeground(QColor(COLOR_CURRENT))
                                tooltip = f"{phase_name}: Pendent (següent)"
                            else:
                                item.setForeground(QColor(COLOR_PENDING))
                                tooltip = f"{phase_name}: Pendent"
                            item.setToolTip(tooltip)
                            if cal_bg:
                                item.setBackground(cal_bg)

                        self.table.setItem(row, col, item)

                    # Col WARNINGS: avisos de processament (recompte + tooltip)
                    warn_preview, warn_tooltip, warn_color = self._format_warnings_cell(seq)
                    item_warn = QTableWidgetItem(warn_preview)
                    item_warn.setToolTip(warn_tooltip)
                    item_warn.setForeground(warn_color)
                    item_warn.setFlags(item_warn.flags() & ~Qt.ItemIsEditable)
                    if cal_bg:
                        item_warn.setBackground(cal_bg)
                    self.table.setItem(row, COL_WARNINGS, item_warn)

                    # Col NOTES: notes manuals (doble-clic per editar)
                    note_preview, note_tooltip, note_color = self._format_notes_only_cell(seq)
                    item_notes = QTableWidgetItem(note_preview)
                    item_notes.setToolTip(note_tooltip)
                    item_notes.setForeground(note_color)
                    item_notes.setFlags(item_notes.flags() & ~Qt.ItemIsEditable)
                    if cal_bg:
                        item_notes.setBackground(cal_bg)
                    self.table.setItem(row, COL_NOTES, item_notes)

                except Exception:
                    logging.getLogger(__name__).exception(
                        "Error renderitzant la SEQ al dashboard; es salta la fila")
                    continue
        finally:
            # Reactivar sorting i signals
            self.table.setSortingEnabled(True)
            self.table.sortByColumn(COL_NAME, Qt.DescendingOrder)
            self.table.blockSignals(False)

        # Aplicar mínims de capçalera
        self._apply_min_widths()
        self._update_selection_count()

    def _format_warnings_cell(self, seq: SequenceState):
        """Genera text, tooltip i color per la cel·la Avisos (processament).

        Mostra recompte d'avisos amb tooltip detallat per etapa.
        """
        json_notes = seq.dashboard_notes
        n_warn = 0
        has_blocker = False
        tooltip_parts = []

        for jn in json_notes:
            ntype = jn.get("type", "")
            sev = jn.get("severity", "")
            stage = jn.get("stage", "?")
            content = jn.get("content", "")

            if ntype in ("ANOM", "WARN", "QUAL"):
                n_warn += 1
                if sev == "blocker":
                    has_blocker = True
                tooltip_parts.append(f"[{stage}] {content}")

        if n_warn:
            preview = str(n_warn)
        else:
            preview = ""

        if has_blocker:
            color = QColor("#C62828")
        elif n_warn:
            color = QColor("#E65100")
        else:
            color = QColor("#999")

        tooltip = "\n".join(tooltip_parts) if tooltip_parts else ""

        return preview, tooltip, color

    def _format_notes_only_cell(self, seq: SequenceState):
        """Genera text, tooltip i color per la cel·la Notes (manuals + info).

        Mostra preview de notes manuals i notes informatives del processament.
        """
        json_notes = seq.dashboard_notes
        manual_notes = seq.notes.strip() if seq.notes else ""

        tooltip_parts = []
        user_texts = []  # notes escrites per la usuària (NOTE/USR), en ordre

        for jn in json_notes:
            ntype = jn.get("type", "")
            stage = jn.get("stage", "?")
            content = jn.get("content", "")

            if ntype in ("NOTE", "USR"):
                user_texts.append(content)
                reviewer = jn.get("reviewer", "")
                who = f" ({reviewer})" if reviewer else ""
                tooltip_parts.append(f"[{stage}]{who} {content}")

        if manual_notes:
            tooltip_parts.insert(0, manual_notes)

        # Preview: el TEXT real de la nota més recent (abans sortia "N notes")
        latest = manual_notes or (user_texts[-1] if user_texts else "")
        if latest:
            preview = latest.split('\n')[0][:50]
            if len(latest) > 50 or '\n' in latest:
                preview += "…"
            n_total = len(user_texts) + (1 if manual_notes else 0)
            if n_total > 1:
                preview += f"  (+{n_total - 1})"
        else:
            preview = ""

        has_notes = bool(manual_notes or user_texts)
        color = QColor("#1565C0") if has_notes else QColor("#999")
        tooltip = "\n".join(tooltip_parts) if tooltip_parts else "Doble-clic per afegir notes"

        return preview, tooltip, color

    def _apply_min_widths(self):
        """Aplica amplades mínimes per assegurar capçaleres visibles."""
        h = self.table.horizontalHeader()
        for col, min_width in self._header_min_widths.items():
            if h.sectionSize(col) < min_width:
                h.resizeSection(col, min_width)

    def _update_stats(self):
        """Actualitza estadístiques per etapa (format compacte)."""
        total = len(self.sequences)
        if total == 0:
            self.lbl_stats.setText("Cap seqüència")
            self.lbl_stats.setToolTip("")
            return

        imported = sum(1 for s in self.sequences if s.import_status.completed)
        calibrated = sum(1 for s in self.sequences if s.calibrate_status.completed)
        analyzed = sum(1 for s in self.sequences if s.analyze_status.completed)
        reviewed = sum(1 for s in self.sequences if s.review_status.completed)

        errors = sum(1 for s in self.sequences if (
            s.import_state == 'error' or
            s.calibrate_state == 'error' or
            s.analyze_state == 'error'
        ))

        stats = f"Importar:{imported}  Verificar:{calibrated}  Analitzar:{analyzed}  Exportar:{reviewed}  /{total}"
        if errors:
            stats += f" · {errors} errors"

        self.lbl_stats.setText(stats)
        self.lbl_stats.setToolTip(
            f"Importades: {imported}/{total}\n"
            f"Verificades: {calibrated}/{total}\n"
            f"Analitzades: {analyzed}/{total}\n"
            f"Revisades: {reviewed}/{total}"
        )

    def _show_context_menu(self, pos):
        """Mostra menú contextual amb opcions per la seqüència."""
        row = self.table.rowAt(pos.y())
        if row < 0:
            return

        item_name = self.table.item(row, COL_NAME)
        if not item_name:
            return

        seq_path = item_name.data(Qt.UserRole + 1)
        seq = None
        for s in self.filtered_sequences:
            if s.seq_path == seq_path:
                seq = s
                break

        if not seq:
            return

        menu = QMenu(self)

        # Opció: Processar (totes les etapes pendents)
        siblings = seq.siblings if hasattr(seq, 'siblings') else []
        if siblings:
            action_text = f"▶ Processar {seq.seq_name} [pack {len(siblings)+1}]"
        else:
            action_text = f"▶ Processar {seq.seq_name}"
        action_process = menu.addAction(action_text)
        action_process.triggered.connect(lambda: self._process_single(seq))

        menu.addSeparator()

        # Opcions individuals per etapa
        if not seq.import_status.completed:
            action_import = menu.addAction("  → Importar")
            action_import.triggered.connect(lambda: self._run_single_phase(seq, "import"))
        else:
            action_reimport = menu.addAction("  → Re-importar (des de MasterFile)")
            action_reimport.triggered.connect(lambda: self._run_single_phase(seq, "import"))

        if seq.import_status.completed and not seq.calibrate_status.completed:
            action_cal = menu.addAction("  → Verificar")
            action_cal.triggered.connect(lambda: self._run_single_phase(seq, "calibrate"))

        if seq.import_status.completed and not seq.analyze_status.completed:
            action_analyze = menu.addAction("  → Analitzar")
            action_analyze.triggered.connect(lambda: self._run_single_phase(seq, "analyze"))

        menu.addSeparator()

        # Obrir al wizard
        action_wizard = menu.addAction("Obrir al Wizard...")
        action_wizard.triggered.connect(lambda: self._open_in_wizard(seq))

        # Submenu Reset per SEQ individual
        menu.addSeparator()
        reset_submenu = menu.addMenu("↺ Reset...")
        reset_submenu.addAction("Des d'Importar", lambda s=seq: self._reset_single(s, 0))
        reset_submenu.addAction("Des de Verificar", lambda s=seq: self._reset_single(s, 1))
        reset_submenu.addAction("Des d'Analitzar", lambda s=seq: self._reset_single(s, 2))
        reset_submenu.addAction("Resultats", lambda s=seq: self._reset_single(s, 3))

        menu.exec(self.table.mapToGlobal(pos))

    def _run_single_phase(self, seq, phase_name):
        """Executa una sola fase per una seqüència."""
        self._set_controls_enabled(False)

        # Mostrar si és pack
        siblings = seq.siblings if hasattr(seq, 'siblings') else []
        if phase_name == "import" and siblings:
            status_msg = f"{seq.seq_name} [pack {len(siblings)+1}]: {phase_name}..."
        else:
            status_msg = f"{seq.seq_name}: {phase_name}..."
        self.main_window.set_status(status_msg)

        from hpsec_workflow import run_steps
        phase = {"import": Phase.IMPORT, "calibrate": Phase.CALIBRATE, "analyze": Phase.ANALYZE}[phase_name]
        steps = sequence_steps(seq, [phase], None, lambda *_: None)
        outcome = run_steps(seq.seq_name, steps, lambda: False, lambda *_: None)
        self._on_single_finished(seq.seq_name, outcome.state == "done", outcome.reason)

    def _on_double_click(self, row, col):
        """Doble-clic obre directament al wizard o edita notes."""
        # Bloquejar doble-clic mentre s'està carregant
        if self._is_loading:
            return

        item_name = self.table.item(row, COL_NAME)
        if not item_name:
            return

        seq_path = item_name.data(Qt.UserRole + 1)
        seq = None
        for s in self.filtered_sequences:
            if s.seq_path == seq_path:
                seq = s
                break

        if not seq:
            return

        # Si és la columna Notes o Avisos, obrir popup per editar/veure
        if col == COL_NOTES or col == COL_WARNINGS:
            self._edit_notes_popup(row, seq)
            return

        # Altrament, obrir al wizard
        self._open_in_wizard(seq)

    def _edit_notes_popup(self, row, seq: SequenceState):
        """Diàleg de notes de la SEQ: llibreta editable (afegir/editar/esborrar).

        Les notes manuals (user_notes.json) es poden editar i esborrar
        individualment. Les observacions dels JSON d'etapa (avisos confirmats)
        es mostren a sota, en només-lectura, com a traça del processament."""
        import json as _json
        from datetime import datetime
        from PySide6.QtWidgets import (
            QDialog, QTextEdit, QScrollArea, QWidget, QFrame,
        )

        seq_path = seq.source_path
        if not seq_path:
            QMessageBox.warning(self, "Error", "No s'ha pogut trobar el path de la seqüència.")
            return

        data_path = Path(seq_path) / "CHECK" / "data"
        notes_file = data_path / "user_notes.json"

        # Carregar notes manuals (editables)
        stored_notes = []
        if notes_file.exists():
            try:
                with open(notes_file, 'r', encoding='utf-8') as f:
                    nd = _json.load(f)
                if isinstance(nd.get("notes"), list):
                    stored_notes = nd["notes"]
            except Exception:
                pass

        # Observacions dels JSON d'etapa (avisos confirmats) — només lectura
        obs_lines = []
        for stage_label, filename in (("Importar", "import_manifest.json"),
                                      ("Verificar", "calibration_result.json"),
                                      ("Analitzar", "analysis_result.json")):
            jf = data_path / filename
            if not jf.exists():
                continue
            try:
                with open(jf, 'r', encoding='utf-8') as f:
                    data = _json.load(f)
            except Exception:
                continue
            for n in data.get("user_notes", []) or []:
                if isinstance(n, dict) and n.get("note"):
                    obs_lines.append(f"[{stage_label}] ({n.get('reviewer','?')}) {n.get('note')}")
            wc = data.get("warnings_confirmed")
            if isinstance(wc, dict) and wc.get("user_note"):
                obs_lines.append(f"[{stage_label} · avisos] ({wc.get('reviewer','?')}) {wc.get('user_note')}")

        dialog = QDialog(self)
        dialog.setWindowTitle(f"Notes — {seq.seq_name}")
        dialog.setMinimumWidth(540)
        dialog.setMinimumHeight(440)
        dialog.setModal(True)
        dl = QVBoxLayout(dialog)

        # --- Notes manuals editables ---
        dl.addWidget(QLabel("<b>Notes</b> (edita el text o esborra-les):"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(180)
        holder = QWidget()
        rows_layout = QVBoxLayout(holder)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(6)
        scroll.setWidget(holder)
        dl.addWidget(scroll, 1)

        note_rows = []  # (orig_dict, QTextEdit)

        def _add_note_row(note):
            frame = QFrame()
            frame.setStyleSheet(
                "QFrame { border: 1px solid #E2E8F0; border-radius: 4px; }")
            fl = QHBoxLayout(frame)
            fl.setContentsMargins(6, 4, 6, 4)
            fl.setSpacing(6)
            if note.get("sample"):
                fl.addWidget(QLabel(str(note["sample"])))
            edit=QTextEdit()
            edit.setPlainText(note.get("note",""))
            edit.setMaximumHeight(52)
            meta = note.get("reviewer", "") or ""
            ts = (note.get("timestamp", "") or "")[:10]
            tip = f"{meta} · {ts}" if (meta or ts) else ""
            if tip:
                edit.setToolTip(tip)
            fl.addWidget(edit, 1)
            del_btn = QPushButton("🗑")
            del_btn.setFixedWidth(34)
            del_btn.setToolTip("Esborrar aquesta nota")
            fl.addWidget(del_btn)
            rows_layout.addWidget(frame)
            entry = (note, edit)
            note_rows.append(entry)

            def _del():
                if entry in note_rows:
                    note_rows.remove(entry)
                frame.setParent(None)
                frame.deleteLater()
            del_btn.clicked.connect(_del)

        for n in stored_notes:
            if isinstance(n, dict):
                _add_note_row(n)

        if not stored_notes:
            _empty = QLabel("Encara no hi ha notes. Afegeix-ne una a sota.")
            _empty.setStyleSheet("color:#94A3B8; font-size:11px;")
            rows_layout.addWidget(_empty)
        rows_layout.addStretch()

        # --- Nova nota ---
        dl.addWidget(QLabel("<b>Nova nota:</b>"))
        new_edit = QTextEdit()
        new_edit.setMaximumHeight(60)
        new_edit.setPlaceholderText("Escriu una nota nova…")
        dl.addWidget(new_edit)

        rev_row = QHBoxLayout()
        rev_row.addWidget(QLabel("Nom o inicials:"))
        reviewer_input = QLineEdit(getattr(self, "_last_note_reviewer", ""))
        reviewer_input.setPlaceholderText("Ex: MGA")
        rev_row.addWidget(reviewer_input, 1)
        dl.addLayout(rev_row)

        # --- Observacions (només lectura) ---
        if obs_lines:
            dl.addWidget(QLabel("<b>Observacions del processament</b> (només lectura):"))
            obs_text = QTextEdit()
            obs_text.setReadOnly(True)
            obs_text.setPlainText("\n".join(obs_lines))
            obs_text.setMaximumHeight(90)
            dl.addWidget(obs_text)

        btn_layout = QHBoxLayout()
        btn_cancel = QPushButton("Cancel·lar")
        btn_cancel.clicked.connect(dialog.reject)
        btn_layout.addWidget(btn_cancel)
        btn_layout.addStretch()
        btn_save = QPushButton("Desar")
        btn_save.setProperty("primary", True)
        btn_save.setStyleSheet(
            "QPushButton { background: #2563EB; color: white; border: none; "
            "border-radius: 4px; padding: 6px 16px; font-weight: bold; }")
        btn_layout.addWidget(btn_save)
        dl.addLayout(btn_layout)

        def _save():
            reviewer = reviewer_input.text().strip()
            if reviewer:
                self._last_note_reviewer = reviewer
            # Reconstruir la llista: notes editades (no buides) en ordre + nova
            out = []
            for orig, edit in note_rows:
                txt = edit.toPlainText().strip()
                if not txt:
                    continue  # esborrada (buida)
                out.append({
                    **orig,
                    "timestamp": orig.get("timestamp", "") or datetime.now().isoformat(),
                    "reviewer": orig.get("reviewer", "") or (reviewer or "?"),
                    "note": txt,
                    "stage": orig.get("stage", "manual"),
                })
            new_txt = new_edit.toPlainText().strip()
            if new_txt:
                out.append({
                    "timestamp": datetime.now().isoformat(),
                    "reviewer": reviewer or "?",
                    "note": new_txt,
                    "stage": "manual",
                })
            data_path.mkdir(parents=True, exist_ok=True)
            try:
                from hpsec_utils import _atomic_write_json
                _atomic_write_json(notes_file,{"notes":out},indent=2,ensure_ascii=False,default=str)
            except Exception as e:
                QMessageBox.warning(self, "Error", f"No s'han pogut desar les notes:\n{e}")
                return
            try:
                seq._build_dashboard_notes()
                if row >= 0:
                    self._update_table_row(row, seq)
            except Exception:
                pass
            self.main_window.set_status(f"Notes desades: {seq.seq_name}", 3000)
            dialog.accept()

        btn_save.clicked.connect(_save)
        dialog.exec()

    def _open_in_wizard(self, seq: SequenceState):
        """Obre la seqüència al wizard per processar/revisar."""
        self._is_loading = True
        self._show_loading_overlay(seq.seq_name)
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        self.sequence_selected.emit(seq.seq_path, seq.current_phase.value)

    def _show_loading_overlay(self, seq_name: str):
        """Mostra overlay 'Carregant...' sobre la taula."""
        if self._loading_overlay is None:
            self._loading_overlay = QLabel(self.table)
            self._loading_overlay.setAlignment(Qt.AlignCenter)
            self._loading_overlay.setStyleSheet(
                "background-color: rgba(255, 255, 255, 200);"
                "color: #2563EB; font-size: 16px; font-weight: bold;"
                "border-radius: 8px;"
            )
        self._loading_overlay.setText(f"⏳ Carregant {seq_name}...")
        self._loading_overlay.setGeometry(self.table.rect())
        self._loading_overlay.raise_()
        self._loading_overlay.show()

    def hide_loading_overlay(self):
        """Amaga l'overlay de càrrega i restaura cursor."""
        self._is_loading = False
        if self._loading_overlay is not None:
            self._loading_overlay.hide()
        from PySide6.QtWidgets import QApplication
        QApplication.restoreOverrideCursor()

    def _process_single(self, seq: SequenceState):
        # Construir missatge amb info de siblings
        siblings = seq.siblings if hasattr(seq, 'siblings') else []
        if siblings:
            sibling_names = [os.path.basename(s) for s in siblings]
            sibling_info = f"\n\nPack amb {len(siblings)} siblings:\n• " + "\n• ".join(sibling_names)
        else:
            sibling_info = ""

        reply = QMessageBox.question(
            self, "Processar",
            f"Processar {seq.seq_name}?{sibling_info}\n\n"
            f"Executarà: {seq.next_action} i següents",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        self._set_controls_enabled(False)
        self.main_window.set_status(f"Processant {seq.seq_name}...")

        self.single_worker = SingleSeqWorker(seq)
        self.single_worker.progress.connect(
            lambda msg: self.main_window.set_status(f"{seq.seq_name}: {msg}")
        )
        self.single_worker.finished.connect(
            lambda ok, msg: self._on_single_finished(seq.seq_name, ok, msg)
        )
        self.single_worker.start()

    def _on_single_finished(self, seq_name, success, message):
        self._set_controls_enabled(True)
        self.main_window.set_status(
            f"{seq_name}: {message}" if success else f"{seq_name}: ERROR - {message}",
            5000
        )
        self.refresh_sequences()

    def _get_checked_sequences(self):
        """Retorna les SequenceState de les files amb checkbox marcat."""
        checked = []
        for row in range(self.table.rowCount()):
            item_check = self.table.item(row, COL_CHECK)
            if item_check and item_check.checkState() == Qt.Checked:
                item_name = self.table.item(row, COL_NAME)
                if item_name:
                    seq_path = item_name.data(Qt.UserRole + 1)
                    for seq in self.filtered_sequences:
                        if seq.seq_path == seq_path:
                            checked.append(seq)
                            break
        return checked

    def _update_selection_count(self):
        """Actualitza el comptador de seqüències seleccionades."""
        count = len(self._get_checked_sequences())
        self.lbl_selected.setText(f"Seleccionades: {count}")

    def _on_item_changed(self, item):
        """Actualitza comptador quan canvia un checkbox."""
        if item and item.column() == COL_CHECK:
            self._update_selection_count()

    def _select_filtered(self):
        """Marca checkboxes de totes les files visibles."""
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            item_check = self.table.item(row, COL_CHECK)
            if item_check:
                item_check.setCheckState(Qt.Checked)
        self.table.blockSignals(False)
        self._update_selection_count()

    def _deselect_all(self):
        """Desmarca totes les checkboxes."""
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            item_check = self.table.item(row, COL_CHECK)
            if item_check:
                item_check.setCheckState(Qt.Unchecked)
        self.table.blockSignals(False)
        self._update_selection_count()

    def _batch_process_stage(self, phase):
        """Processa les seqüències seleccionades per una etapa (o pipeline complet).

        Args:
            phase: Phase enum (IMPORT, CALIBRATE, ANALYZE) o None per pipeline complet
        """
        target_seqs = self._get_checked_sequences()
        if not target_seqs:
            QMessageBox.information(self, "Info", "Cap seqüència seleccionada.\n\nMarca les seqüències amb el checkbox.")
            return

        if phase is None:
            phases = [Phase.IMPORT, Phase.CALIBRATE, Phase.ANALYZE]
            op_name = "Importar → Verificar → Analitzar (sense quantificar ni exportar)"
        else:
            phases = [phase]
            op_name = {Phase.IMPORT: "Importar", Phase.CALIBRATE: "Verificar", Phase.ANALYZE: "Analitzar"}.get(phase, str(phase))

        # Confirmació
        seq_names = [s.seq_name for s in target_seqs[:8]]
        if len(target_seqs) > 8:
            seq_names.append(f"... i {len(target_seqs) - 8} més")

        reply = QMessageBox.question(
            self, f"Processar: {op_name}",
            f"{op_name}: {len(target_seqs)} seqüències\n\n"
            + "\n".join(f"  • {n}" for n in seq_names)
            + "\n\nVols continuar?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        # Verificar sensibilitat UIB si importem
        default_uib_sensitivity = None
        if Phase.IMPORT in phases:
            seqs_need_uib = self._get_seqs_needing_uib_sensitivity(target_seqs)
            if seqs_need_uib:
                sens, ok = QInputDialog.getText(
                    self,
                    "Sensibilitat UIB",
                    f"{len(seqs_need_uib)} seqüències DUAL/UIB sense sensibilitat UIB al MasterFile.\n"
                    "Indica la sensibilitat UIB (ex: 700, 1000):\n\n"
                    "Seqüències: " + ", ".join([s.seq_name for s in seqs_need_uib[:5]]) +
                    ("..." if len(seqs_need_uib) > 5 else ""),
                )
                if ok and sens.strip():
                    default_uib_sensitivity = sens.strip()
                else:
                    QMessageBox.warning(
                        self, "Avís",
                        "No s'ha indicat la sensibilitat UIB.\n"
                        "Les seqüències DUAL/UIB no es processaran correctament "
                        "sense aquest valor."
                    )
                    return

        self._set_controls_enabled(False)

        self.batch_worker = BatchWorker(target_seqs, phases, default_uib_sensitivity)
        self.batch_worker.progress.connect(self._on_batch_progress)
        self.batch_worker.seq_completed.connect(self._on_seq_completed)
        self.batch_worker.finished.connect(self._on_batch_finished)
        self.btn_stop_batch.setEnabled(True)
        self.btn_stop_batch.setVisible(True)
        self.batch_worker.start()

    def _batch_reset_stage(self, from_stage):
        """Reset per etapa de les seqüències seleccionades (cascade).

        Args:
            from_stage: 0=Importar, 1=Verificar, 2=Analitzar, 3=Exportar
        """
        from hpsec_reset import reset_batch, STAGE_NAMES

        target_seqs = self._get_checked_sequences()
        if not target_seqs:
            QMessageBox.information(self, "Info", "Cap seqüència seleccionada.\n\nMarca les seqüències amb el checkbox.")
            return

        stages_affected = [STAGE_NAMES[s] for s in range(from_stage, 4)]

        seq_names = [s.seq_name for s in target_seqs[:8]]
        if len(target_seqs) > 8:
            seq_names.append(f"... i {len(target_seqs) - 8} més")

        reply = QMessageBox.warning(
            self, "Confirmar Reset",
            f"Reset des de '{STAGE_NAMES[from_stage]}'\n"
            f"Cascade: {' → '.join(stages_affected)}\n\n"
            f"{len(target_seqs)} seqüències:\n"
            + "\n".join(f"  • {n}" for n in seq_names)
            + "\n\nAixò esborrarà JSONs i outputs. Continuar?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        seq_paths = [s.seq_path for s in target_seqs]
        result = reset_batch(seq_paths, from_stage)

        QMessageBox.information(
            self, "Reset completat",
            f"Resetejades: {result['ok']}\nErrors: {result['fail']}"
        )

        self.refresh_sequences()

    def _reset_single(self, seq, from_stage):
        """Reset d'una sola seqüència des d'una etapa determinada."""
        from hpsec_reset import reset_batch, STAGE_NAMES

        stages_affected = [STAGE_NAMES[s] for s in range(from_stage, 4)]

        reply = QMessageBox.warning(
            self, "Confirmar Reset",
            f"Reset {seq.seq_name} des de '{STAGE_NAMES[from_stage]}'\n"
            f"Cascade: {' → '.join(stages_affected)}\n\n"
            "Això esborrarà JSONs i outputs. Continuar?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        result = reset_batch([seq.seq_path], from_stage)

        self.main_window.set_status(
            f"{seq.seq_name}: Reset completat" if result['ok'] else f"{seq.seq_name}: Reset error",
            3000
        )
        self.refresh_sequences()

    def _on_batch_progress(self, current, total, message):
        pct = int(100 * current / total) if total > 0 else 0
        self.main_window.show_progress(pct)
        self.main_window.set_status(f"[{current}/{total}] {message}")

    def _on_seq_completed(self, seq_name, success, message):
        """Actualitza la fila de la seqüència completada a la taula."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, COL_NAME)
            if not item:
                continue
            seq_path = item.data(Qt.UserRole + 1)
            # Buscar per seq_path (robust, independent del text de display)
            for seq in self.sequences:
                if seq.seq_path == seq_path and seq.seq_name == seq_name:
                    seq.refresh()
                    self._update_table_row(row, seq)
                    break
            else:
                continue
            break
        self._update_stats()

    def _update_table_row(self, row, seq: SequenceState):
        """Actualitza una sola fila de la taula amb l'estat actual de la seqüència."""
        is_cal = "_CAL" in seq.seq_name.upper()
        cal_bg = QColor(COLOR_CAL_BG) if is_cal else None

        # Actualitzar Mostres + Ref + Ctrl
        n_samples = seq.n_samples or 0
        item_mostres = self.table.item(row, COL_MOSTRES)
        if item_mostres:
            item_mostres.setText(str(n_samples) if n_samples else "-")
            item_mostres.setData(Qt.UserRole, n_samples)

        n_khp = seq.n_khp or 0
        n_pr = seq.n_pr or 0
        n_ref = n_khp + n_pr
        item_ref = self.table.item(row, COL_REF)
        if item_ref:
            item_ref.setText(str(n_ref) if n_ref else "-")
            ref_parts = []
            if n_khp:
                ref_parts.append(f"{n_khp} KHP")
            if n_pr:
                ref_parts.append(f"{n_pr} PR")
            item_ref.setToolTip(" · ".join(ref_parts) if ref_parts else "Cap patró")

        n_blank = seq.n_blank or 0
        n_control = seq.n_control or 0
        n_ctrl = n_blank + n_control
        item_ctrl = self.table.item(row, COL_CTRL)
        if item_ctrl:
            item_ctrl.setText(str(n_ctrl) if n_ctrl else "-")
            ctrl_parts = []
            if n_blank:
                ctrl_parts.append(f"{n_blank} Blanc")
            if n_control:
                ctrl_parts.append(f"{n_control} Control")
            item_ctrl.setToolTip(" · ".join(ctrl_parts) if ctrl_parts else "Cap blanc/control")

        phases_data = [
            (seq.import_status, seq.import_state, "Importar", seq.import_warnings),
            (seq.calibrate_status, seq.calibrate_state, "Verificar", seq.calibrate_warnings),
            (seq.analyze_status, seq.analyze_state, "Analitzar", seq.analyze_warnings),
            (seq.quantify_status, getattr(seq, 'quantify_state', 'pending'),
             "Quantificar", getattr(seq, 'quantify_warnings', [])),
            (seq.review_status, seq.review_state, "Exportar", seq.review_warnings),
        ]

        current_phase_idx = None
        for i, (status, _, _, _) in enumerate(phases_data):
            if not status.completed:
                current_phase_idx = i
                break

        phase_cols = [COL_IMPORT, COL_CAL, COL_ANA, COL_QUANT, COL_REVIEW]
        for col_offset, (status, state, phase_name, phase_warnings) in enumerate(phases_data):
            col = phase_cols[col_offset]
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignCenter)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)

            font = item.font()
            font.setPointSize(11)
            item.setFont(font)

            if is_cal and col_offset > 0:
                item.setText("—")
                item.setForeground(QColor(COLOR_PENDING))
                item.setToolTip("Flux calibració (sense wizard)")
            elif state == 'ok':
                item.setText("✔")
                item.setForeground(QColor(COLOR_SUCCESS))
                item.setToolTip(f"{phase_name}: Completat")
            elif state == 'warning':
                item.setText("⚠")
                item.setForeground(QColor(COLOR_WARNING))
                warns = phase_warnings[:3] if phase_warnings else []
                tooltip = f"{phase_name}: Avisos"
                if warns:
                    tooltip += "\n" + "\n".join(warns)
                item.setToolTip(tooltip)
            elif state == 'error':
                item.setText("×")
                item.setForeground(QColor(COLOR_ERROR))
                if phase_name == "Importar":
                    item.setToolTip(f"{phase_name}: Error MasterFile")
                else:
                    item.setToolTip(f"{phase_name}: Error")
            elif col_offset == current_phase_idx:
                item.setText("○")
                item.setForeground(QColor(COLOR_CURRENT))
                item.setToolTip(f"{phase_name}: En curs...")
            else:
                item.setText("○")
                item.setForeground(QColor(COLOR_PENDING))
                item.setToolTip(f"{phase_name}: Pendent")

            if cal_bg:
                item.setBackground(cal_bg)
            # Anàlisi OBSOLETA: feta amb una versió de lògica anterior a l'actual
            if (col == COL_ANA and state == 'ok'
                    and getattr(seq, 'analyze_stale', False)):
                item.setText("⟳")
                item.setForeground(QColor(COLOR_WARNING))
                item.setToolTip("Anàlisi OBSOLETA — feta amb una versió anterior de "
                                "la lògica d'anàlisi. Cal reanalitzar.")
            self.table.setItem(row, col, item)

        # Actualitzar avisos
        warn_preview, warn_tooltip, warn_color = self._format_warnings_cell(seq)
        current_warn = self.table.item(row, COL_WARNINGS)
        if current_warn:
            current_warn.setText(warn_preview)
            current_warn.setToolTip(warn_tooltip)
            current_warn.setForeground(warn_color)

        # Actualitzar notes
        note_preview, note_tooltip, note_color = self._format_notes_only_cell(seq)
        current_notes = self.table.item(row, COL_NOTES)
        if current_notes:
            current_notes.setText(note_preview)
            current_notes.setToolTip(note_tooltip)
            current_notes.setForeground(note_color)

    def _stop_batch(self):
        self.batch_worker.stop()
        self.btn_stop_batch.setEnabled(False)
        self.main_window.set_status("S'aturarà en acabar l’etapa en curs")

    def _on_batch_finished(self, success, fail):
        self.btn_stop_batch.hide()
        self.main_window.show_progress(-1)
        self._set_controls_enabled(True)
        self.refresh_sequences()
        rows = self.batch_worker.outcomes
        review = sum(r.state == "review" for r in rows)
        stopped = sum(r.state == "cancelled" for r in rows)
        summary = QMessageBox(self)
        summary.setWindowTitle("Resum del lot")
        summary.setText(f"Etapes sol·licitades acabades: {success} · Per revisar: {review}"
                        f" · Errors: {fail} · Aturades: {stopped}")
        summary.setInformativeText("El lot no quantifica ni exporta. Consulta el detall per seqüència.")
        summary.setDetailedText("\n".join(f"{r.name} · {r.stage} · {r.reason}" for r in rows))
        summary.exec()

    def _get_seqs_needing_uib_sensitivity(self, sequences):
        """
        Retorna les seqüències DUAL/UIB que no tenen sensibilitat UIB definida.
        Només verifica seqüències que encara no han estat importades.
        """
        need_uib = []
        for seq in sequences:
            # Només seqüències pendents d'importar
            if seq.import_status.completed:
                continue

            # Detectar mode pel nom del directori o estimació
            # Les seqüències entre 269-274 són DUAL (100µL)
            # Les seqüències >= 275 poden ser DUAL (400µL)
            try:
                seq_num = int(seq.seq_name.rstrip("ABCDEF_SEQ").rstrip("_BP"))
            except ValueError:
                continue

            # Heurística: seqüències modernes (>=269) poden ser DUAL
            if seq_num >= 269:
                # Verificar si té MasterFile amb sensibilitat UIB
                seq_path = Path(seq.seq_path)
                master_files = list(seq_path.glob("*MasterFile*.xlsx"))
                if master_files:
                    try:
                        import openpyxl
                        wb = openpyxl.load_workbook(master_files[0], read_only=True, data_only=True)
                        if "0-INFO" in wb.sheetnames:
                            ws = wb["0-INFO"]
                            uib_sens = ws["B5"].value
                            if uib_sens:
                                continue  # Ja té sensibilitat definida
                    except Exception:
                        pass

                # Si arribem aquí, potencialment necessita sensibilitat UIB
                need_uib.append(seq)

        return need_uib

    def _set_controls_enabled(self, enabled):
        self.refresh_btn.setEnabled(enabled)
        self.btn_batch_process.setEnabled(enabled)
        self.btn_reset.setEnabled(enabled)
        self.btn_select_filtered.setEnabled(enabled)
        self.btn_deselect_all.setEnabled(enabled)
        self.filter_tipus.setEnabled(enabled)
        self.filter_mode.setEnabled(enabled)
        self.filter_estat.setEnabled(enabled)
        self.search_edit.setEnabled(enabled)
        self.table.setEnabled(enabled)
