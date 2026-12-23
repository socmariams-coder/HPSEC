# -*- coding: utf-8 -*-
"""
HPSEC Suite - Process Wizard Panel v2.0
========================================

Panel per processar seqüències amb pestanyes per cada fase:
1. Importar - Llegir dades RAW
2. Verificar - QA/QC KHP i diagnòstic delay
3. Analitzar - Detectar anomalies i calcular àrees
4. Revisar - Resoldre la selecció de senyal
5. Quantificar - Aplicar recta de calibració
6. Exportar - Generació de resultats i exportació

Estructura visual optimitzada:
- Header mínim amb nom SEQ i botó tornar
- Pestanyes per cada fase (màxim espai per contingut)
- Icones d'estat a les pestanyes (✓/⚠/○)
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QFrame, QMessageBox, QSizePolicy, QScrollArea,
    QDialog, QLineEdit, QTextEdit, QCheckBox, QDialogButtonBox, QMenu
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont

import logging

from gui.widgets.styles import (
    COLOR_SUCCESS, COLOR_WARNING, COLOR_ERROR, COLOR_PRIMARY
)

logger = logging.getLogger(__name__)


class WarningSkipDialog(QDialog):
    """Diàleg per saltar avisos (no bloquejants) amb nota obligatòria."""

    def __init__(self, parent, warning_level="warning", last_reviewer=""):
        super().__init__(parent)
        self.setWindowTitle("Continuar amb Avisos Pendents")
        self.setMinimumWidth(450)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # Avís
        if warning_level == "blocker":
            icon = "⛔"
            color = "#721c24"
            bg = "#f8d7da"
            msg = ("Hi ha mostres amb errors. Pots continuar, però quedarà "
                   "registrat qui ho fa i per què.")
        elif warning_level == "warning":
            icon = "⚠"
            color = "#856404"
            bg = "#fff3cd"
            msg = "Hi ha avisos pendents de revisar."
        else:  # info
            icon = "ℹ"
            color = "#004085"
            bg = "#cce5ff"
            msg = "Hi ha informació disponible."

        warning_frame = QFrame()
        warning_frame.setStyleSheet(f"background-color: {bg}; border-radius: 6px; padding: 8px;")
        warning_layout = QHBoxLayout(warning_frame)

        icon_label = QLabel(icon)
        icon_label.setStyleSheet(f"font-size: 24px; color: {color};")
        warning_layout.addWidget(icon_label)

        msg_label = QLabel(f"<b>{msg}</b><br>Pots continuar afegint una nota explicativa.")
        msg_label.setStyleSheet(f"color: {color};")
        msg_label.setWordWrap(True)
        warning_layout.addWidget(msg_label, 1)

        layout.addWidget(warning_frame)

        # Qui revisa
        layout.addWidget(QLabel("Nom o inicials:"))
        self.reviewer_input = QLineEdit(last_reviewer)
        self.reviewer_input.setPlaceholderText("Ex: MGA, Joan, etc.")
        layout.addWidget(self.reviewer_input)

        # Nota obligatòria
        layout.addWidget(QLabel("Nota explicativa (obligatòria):"))
        self.note_input = QTextEdit()
        self.note_input.setPlaceholderText(
            "Explica per què continues sense revisar els avisos...\n"
            "Ex: 'Avisos de smoothness no rellevants per BP'"
        )
        self.note_input.setMaximumHeight(100)
        layout.addWidget(self.note_input)

        # Botons
        buttons = QDialogButtonBox()
        self.continue_btn = buttons.addButton("Continuar \u2192", QDialogButtonBox.AcceptRole)
        self.continue_btn.setStyleSheet("""
            QPushButton {
                background-color: #F39C12; color: white; border: none;
                border-radius: 4px; padding: 8px 16px; font-weight: bold;
            }
            QPushButton:hover { background-color: #E67E22; }
        """)
        cancel_btn = buttons.addButton("Cancel\u00b7lar", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _validate_and_accept(self):
        """Valida que hi hagi nom i nota."""
        if not self.reviewer_input.text().strip():
            QMessageBox.warning(self, "Falta informació", "Cal indicar qui ets.")
            self.reviewer_input.setFocus()
            return

        if not self.note_input.toPlainText().strip():
            QMessageBox.warning(
                self, "Falta informació",
                "Cal afegir una nota explicativa per continuar sense revisar els avisos."
            )
            self.note_input.setFocus()
            return

        self.accept()

    def get_result(self) -> dict:
        """Retorna el resultat del diàleg."""
        return {
            "reviewer": self.reviewer_input.text().strip(),
            "note": self.note_input.toPlainText().strip(),
        }


from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from gui.widgets.import_panel import ImportPanel
from gui.widgets.calibrate_panel import CalibratePanel
from gui.widgets.analyze_panel import AnalyzePanel
from gui.widgets.export_panel import ExportPanel


class ProcessWizardPanel(QWidget):
    """
    Panel per processar seqüències amb pestanyes.

    Cada fase té la seva pestanya amb tot l'espai disponible.
    """

    process_completed = Signal(dict)
    sequence_loaded = Signal(str)

    TAB_NAMES = ["1. Importar", "2. Verificar", "3. Revisar", "4. Quantificar", "5. Exportar"]
    TAB_ICONS = {
        "pending": "○",
        "current": "►",
        "ok": "✓",
        "warning": "⚠",
        "error": "✗",
    }

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.tab_states = ["pending", "pending", "pending", "pending", "pending"]
        self._opening_review=None
        self.sibling_paths = []  # Paths de siblings (sense primary)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # === HEADER MÍNIM ===
        header = self._create_minimal_header()
        self.step_header = header
        self.review_view = None
        layout.addWidget(header)

        # Nota: el banner d'avisos s'ha eliminat. Els avisos es mostren per mostra
        # a la taula de cada pantalla (semàfor + filtre); el header en dona el resum.

        # === PESTANYES ===
        self.tab_widget = QTabWidget()
        self.tab_widget.setObjectName("stagePages")
        self.tab_widget.setDocumentMode(True)
        self.tab_widget.setTabPosition(QTabWidget.North)

        # Crear panels
        self.import_panel = ImportPanel(self.main_window)
        self.calibrate_panel = CalibratePanel(self.main_window)
        self.analyze_panel = AnalyzePanel(self.main_window)
        from gui.widgets.quantify_panel import QuantifyPanel
        self.quantify_panel = QuantifyPanel(self.main_window)
        self.export_panel = ExportPanel(self.main_window)

        # Reference for ExportPanel to access AnalyzePanel's save_charts
        self.main_window._wizard_analyze_panel = self.analyze_panel

        # Afegir pestanyes
        self.tab_widget.addTab(self.import_panel, self._tab_title(0))
        self.tab_widget.addTab(self.calibrate_panel, self._tab_title(1))
        self.tab_widget.addTab(self.analyze_panel, self._tab_title(2))
        self.tab_widget.addTab(self.quantify_panel, self._tab_title(3))
        self.tab_widget.addTab(self.export_panel, self._tab_title(4))

        # Amagar botons de navegació dels panels (innecessaris amb pestanyes)
        self._hide_panel_navigation()

        # Context menu al tab bar (clic dret per reset)
        self.tab_widget.tabBar().setContextMenuPolicy(Qt.CustomContextMenu)
        self.tab_widget.tabBar().customContextMenuRequested.connect(self._on_tab_context_menu)

        # Connectar senyals
        self._connect_panel_signals()
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        from .stage_bar import StageBar
        self.tab_widget.tabBar().hide()
        self.stages=StageBar(self)
        layout.addWidget(self.stages)
        layout.addWidget(self.tab_widget,1)
        self.stages.sync()

    def _create_minimal_header(self) -> QFrame:
        """Crea header simplificat amb layout fix.

        Estructura:
        [←] SEQ_286_BP (info)  [status_indicator]  [📝 N]  [Acció]  [Següent →]

        Elements:
        - status_indicator: fusió de task_indicator + warnings_btn en un sol botó clicable
        - note_btn: sempre actiu, mostra comptador de notes si n'hi ha
        - action_btn: sempre visible (disabled quan no aplicable)
        - next_step_btn: amb tooltips contextuals
        """
        from .studio import button, text
        frame = QFrame()
        frame.setObjectName("stepHeader")
        frame.setStyleSheet("QFrame#stepHeader{background:white;border-bottom:1px solid #d5e0e6;}")
        layout=QHBoxLayout(frame)
        layout.setContentsMargins(12,9,12,9)
        layout.setSpacing(7)
        self.back_btn=button("Cua",self._go_to_dashboard,"link","back")
        self.seq_label=text()
        self.seq_label.setStyleSheet("font-weight:bold;font-size:16px;color:#15394a")
        self.seq_info=text()
        self.seq_info.setStyleSheet("color:#536b7d;font-size:11px;")
        self.status_indicator=button("Pendent",self._on_status_indicator_clicked,"status")
        self._set_status_indicator_style("pending")
        self.note_btn=button("Notes",self._on_add_note)
        self.pdf_btn=button("Informe HTML",self._on_wizard_pdf)
        self.pdf_btn.setToolTip("Obrir l’informe de la seqüència")
        self.pdf_btn.hide()
        self.action_btn=button("Executar",self._on_action_clicked,"primary")
        self.process_all_btn=button("Processar tot",self._on_process_all_clicked)
        self.process_all_btn.setToolTip("Importar, verificar, analitzar i quantificar. Aturada al primer bloqueig.")
        self._process_all=False
        self.next_step_btn=button("Següent",self._go_next_step,"quiet","next")
        self.next_step_btn.setEnabled(False)
        layout.addWidget(self.back_btn)
        context=QVBoxLayout()
        context.setSpacing(1)
        context.addWidget(self.seq_label)
        context.addWidget(self.seq_info)
        layout.addLayout(context)
        layout.addStretch()
        for b in (self.status_indicator,self.note_btn,self.pdf_btn,
                  self.process_all_btn,self.action_btn,self.next_step_btn):
            layout.addWidget(b)

        # Estat intern
        self._current_warning_level = "none"
        self._warnings_confirmed_by = None

        return frame

    def _set_status_indicator_style(self, level: str):
        """Aplica estil al status_indicator segons el nivell."""
        styles = {
            "pending": """
                QPushButton {
                    background-color: #e2e3e5; color: #383d41; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #d6d8db; }
                QPushButton:disabled { background-color: #e2e3e5; color: #383d41; }
            """,
            "executing": """
                QPushButton {
                    background-color: #cce5ff; color: #004085; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:disabled { background-color: #cce5ff; color: #004085; }
            """,
            "ok": """
                QPushButton {
                    background-color: #d4edda; color: #155724; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #c3e6cb; }
            """,
            "confirmed": """
                QPushButton {
                    background-color: #27AE60; color: white; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #1E8449; }
            """,
            "info": """
                QPushButton {
                    background-color: #cce5ff; color: #004085; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #b8daff; }
            """,
            "warning": """
                QPushButton {
                    background-color: #F39C12; color: white; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #E67E22; }
            """,
            "blocker": """
                QPushButton {
                    background-color: #E74C3C; color: white; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #EF4444; }
            """,
            "error": """
                QPushButton {
                    background-color: #f8d7da; color: #721c24; border: none;
                    border-radius: 12px; padding: 4px 14px;
                    font-size: 11px; font-weight: bold;
                }
                QPushButton:hover { background-color: #f5c6cb; }
            """,
        }
        self.status_indicator.setStyleSheet(styles.get(level, styles["pending"]))

    def _on_action_clicked(self):
        """Executa l'acció del panell actual."""
        current_idx = self.tab_widget.currentIndex()
        state = self.tab_states[current_idx]
        force_redo = state in ("ok", "warning")  # Reprocessar si ja estava fet

        # Si és reprocessament, comprovar si invalida etapes posteriors
        if current_idx==2:
            if self.pending_signals() is None:
                self.request_review()
                return
            if QMessageBox.question(self,"Reanalitzar","Es repetiran els càlculs i es poden substituir les seleccions de senyal. Vols continuar?",QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                return
            self._open_after_verification(force=True)
            return
        if force_redo:
            if not self._confirm_reprocess(current_idx):
                return  # Usuari ha cancel·lat

        if current_idx == 0:  # Importar
            # Netejar dades pre-carregades perquè reimporti realment del MasterFile
            self.main_window.imported_data = None
            self.import_panel._run_import(force_reimport=force_redo)
        elif current_idx == 1:  # Calibrar/Verificar
            # Si és refer, forçar recàrrega completa des del MasterFile
            if force_redo and self.main_window.imported_data:
                self.main_window.imported_data["data_deferred"] = True
            if hasattr(self.calibrate_panel, '_run_calibrate'):
                self.calibrate_panel._run_calibrate()
        elif current_idx == 2:  # Analitzar
            # Si és refer, forçar recàrrega completa des del MasterFile
            if force_redo and self.main_window.imported_data:
                self.main_window.imported_data["data_deferred"] = True
            if hasattr(self.analyze_panel, '_run_analyze'):
                self.analyze_panel._run_analyze()
        elif current_idx == 3:  # Quantificar
            if hasattr(self.quantify_panel, '_run_quantify'):
                self.quantify_panel._run_quantify()
        elif current_idx == 4:  # Exportar
            if hasattr(self.export_panel, '_run_generate'):
                self.export_panel._run_generate()

    def _confirm_reprocess(self, current_idx: int) -> bool:
        """
        Confirma el reprocessament si hi ha etapes posteriors completades.
        Retorna True si l'usuari confirma, False si cancel·la.
        """
        # Comprovar si hi ha etapes posteriors completades
        later_completed = []
        stage_names = {0: "Importar", 1: "Verificar", 2: "Revisar", 3: "Quantificar", 4: "Exportar"}

        for i in range(current_idx + 1, 5):
            if self.tab_states[i] in ("ok", "warning"):
                later_completed.append(stage_names[i])

        # Si no hi ha etapes posteriors completades, continuar sense preguntar
        if not later_completed:
            return current_idx == 4 or self._prepare_reprocess(current_idx)

        # Construir missatge d'avís
        current_name = stage_names[current_idx]
        stages_list = ", ".join(later_completed)

        reply = QMessageBox.warning(
            self,
            f"Reprocessar {current_name}",
            f"Si reprocesses '{current_name}', les etapes posteriors "
            f"s'invalidaran i caldrà tornar-les a executar:\n\n"
            f"  • {stages_list}\n\n"
            f"Vols continuar?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            if not self._prepare_reprocess(current_idx):
                return False
            self._invalidate_later_stages(current_idx)
            return True

        return False

    def _prepare_reprocess(self, stage):
        from hpsec_workflow import preserve_results
        self._previous_results = None
        seq = self.main_window.seq_path
        try:
            paths = [seq, *(getattr(self.main_window, "sibling_paths", None) or [])]
            snapshots = [preserve_results(path) for path in dict.fromkeys(paths)]
        except OSError as exc:
            QMessageBox.warning(self, "No es pot conservar la versió anterior", str(exc))
            return False
        self._previous_results = (seq, stage, snapshots)
        return True

    def _finish_reprocess(self, stage, data):
        previous = getattr(self, "_previous_results", None)
        if not previous or previous[:2] != (self.main_window.seq_path, stage):
            return True
        self._previous_results = None
        if not data or data.get("success") is False:
            return True
        from hpsec_workflow import retire_after
        try:
            for snapshot in previous[2]:
                retire_after(snapshot, stage)
            return True
        except OSError as exc:
            self._process_all = False
            self._set_tab_state(stage, "error")
            self.action_btn.setEnabled(True)
            self.main_window.set_status(str(exc), 15000)
            return False

    def _invalidate_later_stages(self, from_idx: int):
        """Marca les etapes posteriors com a pendents i neteja dades + JSONs."""
        for i in range(from_idx + 1, 5):  # v2.2.0: 5 fases
            if self.tab_states[i] in ("ok", "warning"):
                self.tab_states[i] = "pending"

        # Actualitzar títols de pestanyes
        self._update_tab_titles()

        # La invalidació de disc espera la confirmació de desat de l'etapa.
        self.main_window._quant_job = None
        if from_idx < 3:
            self.quantify_panel.reset()

        # Netejar dades cached dels panels posteriors i main_window
        if from_idx < 1:  # Si reimportem, netejar calibració
            self.calibrate_panel.calibration_data = None
            self.main_window.calibration_data = None
            # Reset UI del panel calibrar
            if hasattr(self.calibrate_panel, 'compact_header'):
                self.calibrate_panel._hide_all_sections()
            if hasattr(self.calibrate_panel, 'next_btn'):
                self.calibrate_panel.next_btn.setEnabled(False)

        if from_idx < 2:  # Si reimportem o recalibrem, netejar anàlisi
            if hasattr(self.analyze_panel, 'samples_grouped'):
                self.analyze_panel.samples_grouped = {}
            self.main_window.processed_data = None
            # Reset UI del panel analitzar
            if hasattr(self.analyze_panel, 'results_frame'):
                self.analyze_panel.results_frame.setVisible(False)
            if hasattr(self.analyze_panel, '_tab_widget'):
                self.analyze_panel._tab_widget.setVisible(False)
            if hasattr(self.analyze_panel, 'status_frame'):
                self.analyze_panel.status_frame.setVisible(True)
            if hasattr(self.analyze_panel, 'next_btn'):
                self.analyze_panel.next_btn.setEnabled(False)

        if from_idx < 4:  # Si reimportem, recalibrem, reanalitzem o requantifiquem, netejar exportació
            if hasattr(self.export_panel, 'reset'):
                self.export_panel.reset()

    def _on_tab_context_menu(self, pos):
        """Context menu al clicar dret sobre un tab: permet reset des d'aquí."""
        from .stage_bar import SLOTS
        idx=self.stages.tabs.tabAt(pos)
        tab_idx=SLOTS[idx] if idx>=0 else None
        if tab_idx is None or self.main_window.busy():
            return

        stage_names = {0: "Importar", 1: "Verificar", 2: "Revisar", 3: "Quantificar", 4: "Exportar"}
        menu = QMenu(self)
        action = menu.addAction(f"↺ Reset des de '{stage_names[tab_idx]}'")
        action.triggered.connect(lambda: self._reset_from_stage(tab_idx))
        menu.exec(self.stages.tabs.mapToGlobal(pos))

    @staticmethod
    def _reset_plan(stage_idx):
        """Tradueix l'índex del wizard (5 etapes) al model de hpsec_reset (4).

        hpsec_reset té 4 etapes amb fitxer (0 Importar, 1 Verificar, 2 Analitzar,
        3 Resultats). El wizard en té 5: Quantificar (3) NO té fitxer propi (els
        ppm viuen a analysis_result.json) i Exportar (4) és la 'Resultats' del
        reset. Per això Quantificar i Exportar mapegen tots dos al reset 3;
        Quantificar, a més, desfà la quantificació.

        Retorna (reset_idx, stages_affected, undo_quant). Mai llança KeyError.
        """
        names = {0: "Importar", 1: "Verificar", 2: "Revisar",
                 3: "Quantificar", 4: "Exportar"}
        wiz_to_reset = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}
        reset_idx = wiz_to_reset.get(stage_idx, min(stage_idx, 3))
        stages_affected = [names[s] for s in range(stage_idx, 5) if s in names]
        undo_quant = (stage_idx == 3)
        return reset_idx, stages_affected, undo_quant

    def _undo_quantification(self, seq_path):
        """Desfà la quantificació deixant l'anàlisi intacta: marca
        quantification_pending=True a analysis_result.json (format compacte)."""
        import json
        from pathlib import Path
        ana = Path(seq_path) / "CHECK" / "data" / "analysis_result.json"
        if not ana.exists():
            return
        try:
            with open(ana, 'r', encoding='utf-8') as f:
                data = json.load(f)
            from hpsec_utils import _atomic_write_json
            from hpsec_decisions import edit,read
            with edit(ana.parent,stage=3):
                data=read(ana)
                data.update(quantification_pending=True,curve_context=None)
                for g in data.get("samples_grouped",{}).values():
                    g["quantification"]=None
                _atomic_write_json(ana,data,ensure_ascii=False,indent=None)
        except Exception as e:
            logger.exception("No s'ha pogut desfer la quantificació")
            raise

    def _reset_from_stage(self, stage_idx):
        """Reset des d'una etapa concreta (esborra JSONs + outputs cascade)."""
        from hpsec_reset import reset_stage

        seq_path = getattr(self.main_window, 'seq_path', None)
        if not seq_path:
            QMessageBox.warning(self, "Error", "Cap seqüència carregada.")
            return

        names = {0: "Importar", 1: "Verificar", 2: "Revisar",
                 3: "Quantificar", 4: "Exportar"}
        reset_idx, stages_affected, undo_quant = self._reset_plan(stage_idx)
        extra = ("\nLa quantificació es desfarà (es manté l'anàlisi)."
                 if undo_quant else "")

        reply = QMessageBox.warning(
            self,
            f"Reset des de '{names[stage_idx]}'",
            f"Esborrarà dades de: {', '.join(stages_affected)}{extra}\n\n"
            "Vols continuar?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        result = reset_stage(seq_path, reset_idx)
        if result.get("errors"):
            QMessageBox.warning(self, "Restabliment incomplet", str(result["errors"]))
            return
        if undo_quant:
            try:
                self._undo_quantification(seq_path)
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, "Restabliment incomplet", str(exc))
                return

        # Netejar dades al main_window
        if stage_idx <= 0:
            self.main_window.imported_data = None
        if stage_idx <= 1:
            self.main_window.calibration_data = None
        if stage_idx <= 2:
            self.main_window.processed_data = None
        if stage_idx <= 3:
            self.main_window.review_data = None
            self.main_window.review_completed = False

        # Reset panels UI (invalidar des d'una etapa abans per netejar tot)
        self._invalidate_later_stages(max(0, stage_idx - 1))

        # Marcar l'etapa reseteada com a pending
        for i in range(stage_idx, 5):  # v2.2.0: 5 fases
            self.tab_states[i] = "pending"

        # Marcar primera pendent com a current
        for i, state in enumerate(self.tab_states):
            if state == "pending":
                self.tab_states[i] = "current"
                break

        self._update_tab_titles()
        self._update_header_for_tab(self.tab_widget.currentIndex())

        n_deleted = len(result.get("deleted", []))
        self.main_window.set_status(
            f"Reset: {n_deleted} fitxers esborrats des de '{names[stage_idx]}'",
            5000
        )

    def _go_next_step(self):
        """Avança al següent pas del wizard i executa l'operació automàticament.

        Si hi ha avisos WARNING (no BLOCKER), demana confirmació amb nota.
        """
        current_idx = self.tab_widget.currentIndex()
        if self.main_window.busy() or self._opening_review or self._process_all:
            return
        if current_idx==1 and not self._is_hard_blocked(1) and self.pending_signals() is not None:
            self.enter_review()
            return
        if current_idx==2:
            self.request_review()
            return
        if current_idx >= 4:  # v2.2.0: Exportar és l'última (tab 4)
            return

        state = self.tab_states[current_idx]
        warning_level = self._get_warning_level(current_idx)

        # Blocatge dur de seqüència: no es pot continuar (ja té el botó desactivat,
        # però ho reforcem aquí per si s'arriba per un altre camí)
        if self._is_hard_blocked(current_idx):
            self.main_window.set_status(
                "Cal resoldre el problema de la seqüència abans de continuar", 4000)
            return

        # Amb avisos pendents (blocker per mostra, warning o info) demanar nota
        if state == "warning" and warning_level in ("blocker", "warning", "info"):
            dialog = WarningSkipDialog(
                self,
                warning_level=warning_level,
                last_reviewer=getattr(self, '_last_reviewer', "")
            )

            if dialog.exec():
                result = dialog.get_result()
                reviewer = result["reviewer"]
                note = result["note"]

                self._last_reviewer = reviewer

                # Guardar la nota i marcar com "skip with note"
                self._save_warning_skip(current_idx, reviewer, note)

                # Marcar com OK (amb avisos reconeguts)
                self._set_tab_state(current_idx, "ok")

                # Avançar i executar
                self._advance_and_execute(current_idx + 1)
            # Si cancel·la, no avança
        else:
            # Sense avisos o ja confirmat, avança i executa
            self._advance_and_execute(current_idx + 1)

    def _advance_and_execute(self, next_idx: int):
        """Navega a la pestanya indicada i executa l'operació corresponent."""
        if next_idx==2:
            self._open_after_verification()
            return
        if next_idx == 4:
            self.tab_widget.setCurrentIndex(4)
            return
        if next_idx > 3:  # v2.2.0: Exportar (tab 4) és manual, no s'auto-avança
            return

        # Navegar a la pestanya. Regla 3: no s'executa; l'etapa queda «Pendent»
        # fins que es prem «Executar» (o «Processar tot»).
        self.tab_widget.setCurrentIndex(next_idx)

    def _execute_stage(self, stage_idx: int):
        """Executa l'operaci\u00f3 de l'etapa indicada."""
        stage_names = {0: "Importar", 1: "Calibrant", 2: "Analitzant",
                       3: "Quantificant", 4: "Exportant"}
        stage_name = stage_names.get(stage_idx, "Executant")

        self._show_executing_state(stage_name)

        try:
            if stage_idx == 0:  # Importar
                if hasattr(self.import_panel, '_run_import'):
                    self.import_panel._run_import()
            elif stage_idx == 1:  # Calibrar
                if hasattr(self.calibrate_panel, '_run_calibrate'):
                    self.calibrate_panel._run_calibrate()
            elif stage_idx == 2:  # Analitzar
                if hasattr(self.analyze_panel, '_run_analyze'):
                    self.analyze_panel._run_analyze()
            elif stage_idx == 3:  # Quantificar
                if hasattr(self.quantify_panel, '_run_quantify'):
                    self.quantify_panel._run_quantify()
            elif stage_idx == 4:  # Exportar
                self._update_header_for_tab(stage_idx)
        except Exception as e:
            logger.error(f"_execute_stage({stage_idx}): {e}")
            self._set_tab_state(stage_idx, "error")
            self._update_header_for_tab(stage_idx)

    def _show_executing_state(self, stage_name: str):
        """Mostra l'estat d'execuci\u00f3 en curs."""
        self.status_indicator.setText(f"\u25CF {stage_name}...")
        self.status_indicator.setEnabled(False)
        self._set_status_indicator_style("executing")
        self.action_btn.setEnabled(False)
        self.next_step_btn.setEnabled(False)

    def _save_warning_skip(self, stage_idx: int, reviewer: str, note: str):
        """Guarda la nota de salt d'avisos."""
        from datetime import datetime
        import json

        seq_path = self.main_window.seq_path
        if not seq_path:
            return

        data_path = Path(seq_path) / "CHECK" / "data"
        json_files = {
            0: "import_manifest.json",
            1: "calibration_result.json",
            2: "analysis_result.json",
        }

        filename = json_files.get(stage_idx)
        if not filename:
            return

        json_file = data_path / filename
        if not json_file.exists():
            return

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Guardar com a "skip amb nota"
            data["warnings_confirmed"] = {
                "timestamp": datetime.now().isoformat(),
                "reviewer": reviewer,
                "user_note": note,
                "skipped_with_note": True,
                "marked_as_ok": True,
            }

            from hpsec_decisions import save_review as _atomic_write_json
            _atomic_write_json(json_file, data, indent=2, ensure_ascii=False, default=str)

            self.main_window.set_status(f"Avisos reconeguts per {reviewer}", 2000)

        except Exception as e:
            logger.warning(f"No s'ha pogut guardar: {e}")

    def _on_confirm_warnings(self):
        """Marca avisos com a revisats (ja visibles a la barra)."""
        current_idx = self.tab_widget.currentIndex()
        if self.tab_states[current_idx] != "warning":
            return
        self._set_tab_state(current_idx, "ok")
        self.main_window.set_status("Avisos marcats com a revisats", 2000)
        self._update_warning_bar()

    def _on_revert_warnings(self):
        """Reverteix la confirmació d'avisos (torna a warning)."""
        current_idx = self.tab_widget.currentIndex()

        if self._revert_warnings_confirmation(current_idx):
            self._set_tab_state(current_idx, "warning")
            self.main_window.set_status("Confirmació revertida - revisar avisos", 2000)

    def _load_existing_notes(self, stage_idx=None):
        """Carrega totes les notes existents de totes les etapes."""
        import json

        seq_path = self.main_window.seq_path
        if not seq_path:
            return []

        data_path = Path(seq_path) / "CHECK" / "data"

        notes = []
        seen = set()  # Evitar duplicats (per timestamp+reviewer)

        # Buscar notes als JSONs de cada etapa
        json_files = {
            "import": "import_manifest.json",
            "calibrate": "calibration_result.json",
            "analyze": "analysis_result.json",
        }
        for stage, filename in json_files.items():
            json_file = data_path / filename
            if json_file.exists():
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    for n in data.get("user_notes", []):
                        key = (n.get("timestamp", ""), n.get("reviewer", ""))
                        if key not in seen:
                            if "stage" not in n:
                                n["stage"] = stage
                            notes.append(n)
                            seen.add(key)
                except Exception:
                    pass

        # Buscar notes al fitxer general
        notes_file = data_path / "user_notes.json"
        if notes_file.exists():
            try:
                with open(notes_file, 'r', encoding='utf-8') as f:
                    notes_data = json.load(f)
                for n in notes_data.get("notes", []):
                    key = (n.get("timestamp", ""), n.get("reviewer", ""))
                    if key not in seen:
                        notes.append(n)
                        seen.add(key)
            except Exception:
                pass

        # Ordenar per timestamp
        notes.sort(key=lambda n: n.get("timestamp", ""))
        return notes

    def _on_add_note(self):
        """Obre diàleg NO MODAL per veure notes existents i afegir-ne de noves.

        No-modal: permet fer scroll al panell de darrere mentre el diàleg és obert.
        """
        # Tancar diàleg anterior si existeix
        if hasattr(self, '_notes_dialog') and self._notes_dialog is not None:
            try:
                self._notes_dialog.close()
            except RuntimeError:
                pass
            self._notes_dialog = None

        from PySide6.QtWidgets import QComboBox
        from html import escape
        seq_path=self.main_window.seq_path
        if not seq_path:
            return
        current_idx=self.tab_widget.currentIndex()
        sample=""
        if self.review_view is not None and not self.review_view.isHidden():
            current_idx=2
            sample=getattr(self.review_view.current,"sample","") or ""
        elif current_idx==2:
            sample=getattr(self.analyze_panel,"_review_sample","") or ""
        elif current_idx==3:
            table=self.quantify_panel._table
            item=table.item(table.currentRow(),0)
            sample=item.text() if item else ""
        stage_labels={"import":"Importar","calibrate":"Verificar","analyze":"Revisar",
                      "review":"Revisar","quantify":"Quantificar","export":"Exportar","manual":"Seqüència"}
        stage_name=["Importar","Verificar","Revisar","Quantificar","Exportar"][current_idx]
        existing_notes=self._load_existing_notes()
        dialog = QDialog(self)
        dialog.setWindowTitle("Notes · "+Path(seq_path).name)
        dialog.setMinimumWidth(550)
        dialog.setMinimumHeight(450)
        # No-modal: permet interactuar amb la finestra principal
        dialog.setModal(False)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        self._notes_dialog = dialog

        layout = QVBoxLayout(dialog)
        layout.setSpacing(8)

        # === Notes existents (totes les etapes) ===
        if existing_notes:
            layout.addWidget(QLabel(f"<b>Notes ({len(existing_notes)}):</b>"))

            notes_scroll = QScrollArea()
            notes_scroll.setWidgetResizable(True)
            notes_scroll.setMaximumHeight(250)
            notes_widget = QWidget()
            notes_layout = QVBoxLayout(notes_widget)
            notes_layout.setSpacing(6)

            for note in existing_notes:
                ts = note.get("timestamp", "")[:16].replace("T", " ")
                reviewer = note.get("reviewer", "?")
                text = note.get("note", "")
                stage = note.get("stage", "")
                stage_display = stage_labels.get(stage, stage)
                if note.get("sample"):
                    stage_display+=" · "+str(note["sample"])
                stage_display=escape(stage_display)
                reviewer=escape(reviewer)

                note_frame = QFrame()
                note_frame.setStyleSheet(
                    "QFrame { background: #F8F9FA; border: 1px solid #DEE2E6; "
                    "border-radius: 4px; padding: 6px; }"
                )
                note_fl = QVBoxLayout(note_frame)
                note_fl.setContentsMargins(6, 4, 6, 4)
                note_fl.setSpacing(2)

                header = QLabel(
                    f"<b>{reviewer}</b> · "
                    f"<span style='color:#2563EB'>[{stage_display}]</span> · "
                    f"<span style='color:#888'>{ts}</span>"
                )
                header.setTextFormat(Qt.RichText)
                note_fl.addWidget(header)

                body = QLabel(text)
                body.setTextFormat(Qt.PlainText)
                body.setWordWrap(True)
                body.setTextInteractionFlags(Qt.TextSelectableByMouse)
                note_fl.addWidget(body)

                # Botó esborrar
                del_btn = QPushButton("Esborrar")
                del_btn.setFixedWidth(60)
                del_btn.setStyleSheet("font-size: 9px; color: #999; padding: 1px 4px;")
                note_ts = note.get("timestamp", "")
                note_rev = note.get("reviewer", "")
                del_btn.clicked.connect(
                    lambda checked=False, _ts=note_ts, _rev=note_rev, _dlg=dialog:
                        self._delete_note(_ts, _rev, _dlg))
                if note.get("timestamp"):
                    note_fl.addWidget(del_btn)

                notes_layout.addWidget(note_frame)

            notes_layout.addStretch()
            notes_scroll.setWidget(notes_widget)
            layout.addWidget(notes_scroll)

            # Separador
            sep = QFrame()
            sep.setFrameShape(QFrame.HLine)
            sep.setStyleSheet("color: #DEE2E6;")
            layout.addWidget(sep)
        else:
            layout.addWidget(QLabel("<i>No hi ha notes anteriors.</i>"))

        # === Afegir nova nota ===
        layout.addWidget(QLabel("Àmbit de la nova nota"))
        scope=QComboBox()
        scope.setObjectName("noteScope")
        if sample:
            scope.addItem(f"Mostra · {sample} · {stage_name}", "sample")
        scope.addItem("Etapa · "+stage_name,"stage")
        scope.addItem("Seqüència · "+Path(seq_path).name,"sequence")
        layout.addWidget(scope)

        # Qui afegeix la nota
        reviewer_layout = QHBoxLayout()
        reviewer_layout.addWidget(QLabel("Revisor:"))
        reviewer_input = QLineEdit(getattr(self, '_last_reviewer', ""))
        reviewer_input.setPlaceholderText("Ex: MGA, Joan, etc.")
        reviewer_layout.addWidget(reviewer_input)
        layout.addLayout(reviewer_layout)

        # Nota
        note_input = QTextEdit()
        note_input.setPlaceholderText("Escriu el teu comentari...")
        note_input.setMinimumHeight(80)
        layout.addWidget(note_input, 1)

        # Botons
        btn_layout = QHBoxLayout()
        btn_close = QPushButton("Tancar")
        btn_close.clicked.connect(dialog.close)
        btn_layout.addWidget(btn_close)
        btn_layout.addStretch()
        btn_save = QPushButton("Guardar nota")
        btn_save.setStyleSheet(
            "QPushButton { background: #3498DB; color: white; border: none; "
            "border-radius: 4px; padding: 6px 16px; font-weight: bold; }"
            "QPushButton:hover { background: #2980B9; }"
        )
        btn_layout.addWidget(btn_save)
        layout.addLayout(btn_layout)

        def _save_and_close():
            reviewer = reviewer_input.text().strip()
            note = note_input.toPlainText().strip()
            if not reviewer:
                QMessageBox.warning(dialog, "Falta informació", "Cal indicar qui afegeix la nota.")
                return
            if not note:
                dialog.close()
                return
            self._last_reviewer = reviewer
            if self.main_window.seq_path!=seq_path:
                QMessageBox.warning(dialog,"Seqüència diferent","Torna a la seqüència on vas obrir la nota.")
                return
            kind=scope.currentData()
            if not self._save_note(None if kind=="sequence" else current_idx,reviewer,note,
                                   sample if kind=="sample" else ""):
                return
            self.main_window.set_status(f"Nota afegida per {reviewer}", 2000)
            dialog.close()

        btn_save.clicked.connect(_save_and_close)

        dialog.show()

    def _save_note(self,stage_idx,reviewer,note,sample=""):
        """Notes independents dels resultats que es regeneren en reprocessar."""
        from datetime import datetime
        import json
        from hpsec_decisions import save_review as _atomic_write_json
        seq=self.main_window.seq_path
        if not seq or not reviewer.strip() or not note.strip():
            return False
        stage={0:"import",1:"calibrate",2:"review",3:"quantify",4:"export",None:"manual"}[stage_idx]
        dest=Path(seq)/"CHECK"/"data"/"user_notes.json"
        entry=dict(timestamp=datetime.now().astimezone().isoformat(),reviewer=reviewer.strip(),
                   note=note.strip(),stage=stage)
        if sample:
            entry["sample"]=sample
        try:
            from hpsec_decisions import change_note
            change_note(dest.parent,reviewer,entry=entry)
        except Exception as exc:
            QMessageBox.warning(self,"Nota no desada",str(exc))
            return False
        self._update_note_btn()
        return True

    def _delete_note(self, timestamp, reviewer, dialog=None):
        """Esborra una nota per timestamp+reviewer de tots els JSONs."""
        import json

        seq_path = self.main_window.seq_path
        if not seq_path:
            return

        data_path = Path(seq_path) / "CHECK" / "data"

        # Esborrar dels JSONs d'etapa
        for filename in ["import_manifest.json", "calibration_result.json", "analysis_result.json"]:
            json_file = data_path / filename
            if json_file.exists():
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    notes = data.get("user_notes", [])
                    original_len = len(notes)
                    notes = [n for n in notes
                             if not (n.get("timestamp") == timestamp and n.get("reviewer") == reviewer)]
                    if len(notes) < original_len:
                        data["user_notes"] = notes
                        from hpsec_decisions import save_review as _atomic_write_json
                        _atomic_write_json(json_file, data, indent=2, ensure_ascii=False, default=str)
                except Exception as exc:
                    QMessageBox.warning(self, "Nota no desada", str(exc))
                    return

        from hpsec_decisions import change_note
        try:
            change_note(data_path,reviewer,remove=timestamp)
        except Exception as exc:
            QMessageBox.warning(self,"No s'ha suprimit la nota",str(exc))
            return

        self._update_note_btn()
        # Reobrir diàleg per refrescar
        if dialog:
            try:
                dialog.close()
            except Exception:
                pass
        self._on_add_note()

    def _save_warnings_confirmation(self, stage_idx: int, reviewer: str, user_note: str = "", mark_as_ok: bool = True):
        """Guarda la revisió d'avisos al JSON corresponent."""
        from datetime import datetime
        import json

        seq_path = self.main_window.seq_path
        if not seq_path:
            return

        data_path = Path(seq_path) / "CHECK" / "data"

        # Determinar fitxer i camps de warnings segons etapa
        json_files = {
            0: ("import_manifest.json", ["warnings", "orphan_files"]),
            1: ("calibration_result.json", ["warnings", "khp_warnings"]),
            2: ("analysis_result.json", ["warnings", "anomalies"]),
        }

        filename, warning_fields = json_files.get(stage_idx, ("", []))
        json_file = data_path / filename
        if not json_file.exists():
            return

        try:
            # Llegir JSON existent
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Recollir els avisos actuals
            warnings_notes = self._collect_warnings(data, warning_fields, stage_idx)

            # Crear entrada de revisió
            review_entry = {
                "timestamp": datetime.now().isoformat(),
                "reviewer": reviewer,
                "user_note": user_note,
                "auto_notes": warnings_notes,
                "marked_as_ok": mark_as_ok,
            }

            # Si marca com OK, guardar a warnings_confirmed
            if mark_as_ok:
                data["warnings_confirmed"] = review_entry
            else:
                # Si NO marca com OK, afegir a historial de revisions (manté warning)
                if "warnings_reviews" not in data:
                    data["warnings_reviews"] = []
                data["warnings_reviews"].append(review_entry)

            # Guardar
            from hpsec_decisions import save_review as _atomic_write_json
            _atomic_write_json(json_file, data, indent=2, ensure_ascii=False, default=str)

            action = "confirmat" if mark_as_ok else "revisat (nota afegida)"
            logger.info(f"Avís {action} a {json_file.name} per {reviewer}")

        except Exception as e:
            logger.warning(f"No s'ha pogut guardar revisió: {e}")

    def _collect_warnings(self, data: dict, warning_fields: list, stage_idx: int) -> list:
        """Recull els avisos del JSON en format llegible per guardar com a notes."""
        notes = []
        stage_names = {0: "Importar", 1: "Verificar", 2: "Revisar", 3: "Quantificar", 4: "Exportar"}

        for field in warning_fields:
            value = data.get(field)
            if not value:
                continue

            if isinstance(value, list) and len(value) > 0:
                # Llista de warnings (strings)
                for w in value:
                    if isinstance(w, str):
                        notes.append(f"[{field}] {w}")
                    elif isinstance(w, dict):
                        # Warning estructurat
                        msg = w.get("message") or w.get("msg") or str(w)
                        notes.append(f"[{field}] {msg}")

            elif isinstance(value, dict):
                # Dict de warnings (com orphan_files)
                for key, items in value.items():
                    if items and isinstance(items, list) and len(items) > 0:
                        notes.append(f"[{field}.{key}] {len(items)} elements: {', '.join(str(i) for i in items[:5])}")
                        if len(items) > 5:
                            notes[-1] += f"... (+{len(items)-5} més)"

        if not notes:
            notes.append(f"Etapa {stage_names.get(stage_idx, stage_idx)} revisada sense avisos específics")

        return notes

    def _revert_warnings_confirmation(self, stage_idx: int):
        """Reverteix la confirmació d'avisos (torna a warning)."""
        from datetime import datetime
        import json

        seq_path = self.main_window.seq_path
        if not seq_path:
            return False

        data_path = Path(seq_path) / "CHECK" / "data"

        json_files = {
            0: "import_manifest.json",
            1: "calibration_result.json",
            2: "analysis_result.json",
        }

        json_file = data_path / json_files.get(stage_idx, "")
        if not json_file.exists():
            return False

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Eliminar confirmació
            if "warnings_confirmed" in data:
                del data["warnings_confirmed"]

                from hpsec_decisions import save_review as _atomic_write_json
                _atomic_write_json(json_file, data, indent=2, ensure_ascii=False, default=str)

                return True

        except Exception as e:
            logger.warning(f"No s'ha pogut revertir confirmació: {e}")

        return False

    def _update_header_for_tab(self, index):
        """Actualitza el header segons la pestanya activa.

        Layout ESTABLE: status_indicator + note_btn + action_btn + next_step_btn.
        Tots sempre visibles. Només canvien: enabled/disabled, text, color/estil, tooltip.
        """
        if hasattr(self,"stages"):
            self.stages.sync()
            if self.review_view is not None and not self.review_view.isHidden():
                return
        tab_names = {0: "Importar", 1: "Verificar", 2: "Revisar", 3: "Quantificar", 4: "Exportar"}
        base_name = tab_names.get(index, "Executar")
        state = self.tab_states[index]
        has_confirmed = self._has_confirmed_warnings(index)
        warning_level = self._get_warning_level(index)
        # Recompte de mostres amb avisos (per al text del resum)
        try:
            from hpsec_warnings import samples_with_issues
            floor="blocker" if warning_level=="blocker" else "warning"
            n_flagged = len(samples_with_issues(self._get_sample_issues(index), floor))
        except Exception:
            n_flagged = 0
        _mostres = f"{n_flagged} mostres" if n_flagged != 1 else "1 mostra"

        # === STATUS INDICATOR (un sol botó per estat + avisos) ===
        if state in ("pending", "current"):
            self.status_indicator.setText("\u25CB Pendent")
            self.status_indicator.setEnabled(False)
            self.status_indicator.setToolTip("Executa primer l'etapa")
            self._set_status_indicator_style("pending")

        elif state == "ok":
            if has_confirmed:
                self.status_indicator.setText("\u2713 Revisat")
                self.status_indicator.setEnabled(True)
                self.status_indicator.setToolTip("Avisos revisats. Clic per revertir.")
                self._set_status_indicator_style("confirmed")
            else:
                self.status_indicator.setText("\u2713 OK")
                self.status_indicator.setEnabled(False)
                self.status_indicator.setToolTip("Tot correcte")
                self._set_status_indicator_style("ok")

        elif state == "warning":
            if warning_level == "blocker":
                self.status_indicator.setText(f"\u26D4 {_mostres} amb errors")
                self.status_indicator.setEnabled(True)
                self.status_indicator.setToolTip("Clic per veure nom\u00E9s les mostres amb errors.")
                self._set_status_indicator_style("blocker")
            elif warning_level == "warning":
                self.status_indicator.setText(f"\u26A0 {_mostres} amb avisos")
                self.status_indicator.setEnabled(True)
                self.status_indicator.setToolTip("Clic per veure nom\u00E9s les mostres amb avisos.")
                self._set_status_indicator_style("warning")
            else:  # info
                self.status_indicator.setText("\u2139 Info")
                self.status_indicator.setEnabled(True)
                self.status_indicator.setToolTip("Hi ha informaci\u00f3 disponible. Clic per veure.")
                self._set_status_indicator_style("info")

        elif state == "error":
            self.status_indicator.setText("\u2717 Error")
            self.status_indicator.setEnabled(True)
            self.status_indicator.setToolTip("Clic per veure detalls de l'error")
            self._set_status_indicator_style("error")

        # === BOTÓ ACCIÓ (sempre visible, disabled quan no aplicable) ===
        self.action_btn.setVisible(index<3)
        self.next_step_btn.setVisible(index!=4)
        if state in ("ok", "warning", "error"):
            self.action_btn.setText("\u21BB Refer")
            self.action_btn.setToolTip(f"Tornar a executar {base_name.lower()}")
            self.action_btn.setEnabled(True)
        elif state in ("pending", "current") and index > 0:
            deps_ok = all(
                self.tab_states[i] in ("ok", "warning")
                for i in range(index)
            )
            self.action_btn.setText(base_name)
            self.action_btn.setToolTip(f"Executar {base_name.lower()}")
            self.action_btn.setEnabled(deps_ok)
        elif state in ("pending", "current") and index == 0:
            self.action_btn.setText(base_name)
            self.action_btn.setToolTip(f"Executar {base_name.lower()}")
            self.action_btn.setEnabled(bool(self.main_window.seq_path) and not self.main_window.busy())
        else:
            self.action_btn.setText("Executar")
            self.action_btn.setEnabled(False)

        # === BOTÓ NOTES (comptador) ===
        self._update_note_btn()

        # === BOTÓ SEG\u00dcENT (amb tooltips contextuals) ===
        # Blocatge DUR (Seg\u00fcent desactivat) nom\u00e9s per condicions de sequ\u00e8ncia
        # on continuar no t\u00e9 sentit. Els blockers per mostra deixen avan\u00e7ar amb
        # nota obligat\u00f2ria (tra\u00e7abilitat a la llibreta).
        hard_blocked = self._is_hard_blocked(index)
        can_proceed = False
        tooltip = ""
        if index >= 4:  # v2.2.0: Exportar \u00e9s l'\u00faltima (tab 4)
            tooltip = "\u00daltima etapa"
        elif state in ("ok", "warning") and hard_blocked:
            tooltip = "Cal resoldre el problema de la sequ\u00e8ncia primer"
        elif state == "ok":
            can_proceed = True
            next_name = tab_names.get(index + 1, "")
            tooltip = f"Avan\u00e7ar a {next_name}"
        elif state == "warning" and warning_level == "blocker":
            can_proceed = True
            tooltip = "Hi ha mostres amb errors \u2014 avan\u00e7ar demanar\u00e0 una nota"
        elif state == "warning":
            can_proceed = True
            tooltip = "Avan\u00e7ar (es demanar\u00e0 nota)"
        elif state == "error":
            tooltip = "Cal corregir l'error primer"
        else:
            tooltip = "Cal executar l'etapa primer"

        self.next_step_btn.setText(["Verificar","Revisar","Tornar a Revisar","Exportar",""][index])
        if index==3 and self.main_window.processed_data:
            can_proceed=not self.main_window.processed_data.get("quantification_pending",True)
            tooltip="Primer cal quantificar"
        if index==2 and can_proceed:
            tooltip="Comprovar les decisions de senyal"
        if index==3 and can_proceed:
            tooltip="Obrir la preparació del lliurament"
        if index==1 and state=="ok":
            self.status_indicator.setText("Verificació executada")
        if index==1:
            tooltip="Obrir Revisar. Si cal, es farà l’anàlisi automàticament."
        if index==2:
            self.action_btn.setText("Reanalitzar" if state in ("ok","warning") else "Reintentar")
            self.action_btn.setToolTip("Repetir l’anàlisi de la seqüència")
            tooltip="Tornar a les decisions de senyal"
        self.next_step_btn.setEnabled(can_proceed)
        self.next_step_btn.setToolTip(tooltip)

    def _on_status_indicator_clicked(self):
        """Handler pel status_indicator unificat.

        Clicar NO marca com a revisat (això es fa deixant nota en avançar).
        Amb avisos, filtra la taula per veure només les mostres afectades.
        """
        current_idx = self.tab_widget.currentIndex()
        state = self.tab_states[current_idx]
        has_confirmed = self._has_confirmed_warnings(current_idx)

        if state == "error":
            self._show_error_details(current_idx)
        elif state == "warning":
            # Filtrar la pantalla activa a les mostres amb avisos
            panel = {0: getattr(self, 'import_panel', None),
                     1: getattr(self, 'calibrate_panel', None),
                     2: getattr(self, 'analyze_panel', None),
                     3: getattr(self, 'quantify_panel', None),
                     4: getattr(self, 'export_panel', None)}.get(current_idx)
            if panel is not None and hasattr(panel, 'toggle_issue_filter'):
                panel.toggle_issue_filter()
            else:
                self.main_window.set_status(
                    "Les mostres amb avisos surten marcades a la taula", 3000)
        elif state == "ok" and has_confirmed:
            self._on_revert_warnings()

    def _update_note_btn(self):
        """Actualitza el bot\u00f3 de notes amb comptador."""
        notes = self._load_existing_notes()
        n = len(notes)
        self.note_btn.setText(f"Notes ({n})" if n else "Notes")
        self.note_btn.setToolTip("Notes i historial de la seqüència")

    def _get_stage_data(self, stage_idx: int):
        """Dades del resultat d'una etapa (per calcular avisos per mostra)."""
        if stage_idx == 0:
            return self.main_window.imported_data
        if stage_idx == 1:
            return self.main_window.calibration_data
        if stage_idx in (2, 3):
            # Analitzar i Quantificar comparteixen l'analysis_result
            return self.main_window.processed_data
        if stage_idx == 4:
            return getattr(self.main_window, 'export_data', None)
        return None

    def _get_sample_issues(self, stage_idx: int) -> list:
        """Mostres amb avisos de l'etapa (font única: collect_sample_issues)."""
        try:
            from hpsec_warnings import collect_sample_issues
            return collect_sample_issues(self._get_stage_data(stage_idx))
        except Exception:
            return []

    def _get_warning_level(self, stage_idx: int) -> str:
        """Nivell màxim d'avisos de l'etapa, derivat de les mostres (font única).

        Retorna: 'blocker', 'warning', 'info', o 'none'.
        """
        try:
            from hpsec_warnings import max_severity_of_issues
            return max_severity_of_issues(self._get_sample_issues(stage_idx))
        except Exception:
            if self.tab_states[stage_idx] == "warning":
                return "warning"
            if self.tab_states[stage_idx] == "error":
                return "blocker"
            return "none"

    def _is_hard_blocked(self, stage_idx: int) -> bool:
        """True si l'etapa té una condició de seqüència que impedeix continuar."""
        try:
            from hpsec_warnings import has_hard_block
            return has_hard_block(self._get_stage_data(stage_idx))
        except Exception:
            return False

    def _update_warning_bar(self):
        """Refresca la senyalització d'avisos de la pantalla activa.

        El banner s'ha eliminat: els avisos es veuen per mostra a la taula i el
        resum al header. Aquest mètode manté el nom pels crídors existents i
        només reactualitza el header i el filtre de la pantalla activa.
        """
        idx = self.tab_widget.currentIndex()
        self._update_header_for_tab(idx)
        self._refresh_active_panel_filter(idx)

    def _refresh_active_panel_filter(self, idx: int):
        """Passa a la taula de la pantalla activa quines mostres tenen avisos."""
        panel = {
            0: getattr(self, 'import_panel', None),
            1: getattr(self, 'calibrate_panel', None),
            2: getattr(self, 'analyze_panel', None),
            3: getattr(self, 'quantify_panel', None),
            4: getattr(self, 'export_panel', None),
        }.get(idx)
        if panel is not None and hasattr(panel, 'set_flagged_samples'):
            try:
                from hpsec_warnings import samples_with_issues
                issues = self._get_sample_issues(idx)
                panel.set_flagged_samples(samples_with_issues(issues, "warning"))
            except Exception:
                pass

    def _show_error_details(self, stage_idx: int):
        """Mostra els detalls d'un error en un diàleg."""
        stage_names = {0: "Importar", 1: "Verificar", 2: "Revisar", 3: "Quantificar", 4: "Exportar"}
        stage_name = stage_names.get(stage_idx, "Desconegut")

        # Intentar llegir errors del JSON
        import json
        error_msg = "Error desconegut"

        try:
            seq_path = self.main_window.seq_path
            if seq_path:
                data_path = Path(seq_path) / "CHECK" / "data"
                json_files = {
                    0: "import_manifest.json",
                    1: "calibration_result.json",
                    2: "analysis_result.json",
                }

                filename = json_files.get(stage_idx)
                if filename:
                    json_file = data_path / filename
                    if json_file.exists():
                        with open(json_file, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        error_msg = data.get("error", data.get("error_message", "Error no especificat"))
        except Exception:
            pass

        QMessageBox.critical(
            self,
            f"Error a {stage_name}",
            f"S'ha produït un error durant l'etapa '{stage_name}':\n\n{error_msg}\n\n"
            f"Prova a reexecutar l'etapa o revisa les dades d'entrada."
        )

    def _tab_title(self, index: int) -> str:
        """Genera títol de pestanya amb icona d'estat."""
        state = self.tab_states[index]
        icon = self.TAB_ICONS.get(state, "○")
        return f"{icon} {self.TAB_NAMES[index]}"

    def _update_tab_titles(self):
        """Actualitza els títols de totes les pestanyes."""
        if hasattr(self,"stages"):
            self.stages.sync()
        for i in range(len(self.TAB_NAMES)):
            self.tab_widget.setTabText(i, self._tab_title(i))

            # Color segons estat
            state = self.tab_states[i]
            if state == "ok":
                self.tab_widget.tabBar().setTabTextColor(i, Qt.darkCyan)
            elif state == "warning":
                self.tab_widget.tabBar().setTabTextColor(i, Qt.darkYellow)
            elif state == "error":
                self.tab_widget.tabBar().setTabTextColor(i, Qt.red)
            elif state == "current":
                self.tab_widget.tabBar().setTabTextColor(i, Qt.blue)
            else:
                self.tab_widget.tabBar().setTabTextColor(i, Qt.gray)

    def _set_tab_state(self, index: int, state: str):
        """Estableix l'estat d'una pestanya."""
        if 0 <= index < 5:
            self.tab_states[index] = state
            self._update_tab_titles()
            if self.tab_widget.currentIndex() == index:
                self._update_header_for_tab(index)

    def _hide_panel_navigation(self):
        """Amaga botons de navegació i acció dels panels (els botons són al header del wizard)."""
        for panel in [self.import_panel, self.calibrate_panel,
                      self.analyze_panel, self.export_panel]:
            if hasattr(panel, 'next_btn'):
                panel.next_btn.setVisible(False)
            if hasattr(panel, 'prev_btn'):
                panel.prev_btn.setVisible(False)
            # Amagar botons d'acció específics dels panels
            if hasattr(panel, 'calibrate_btn'):
                panel.calibrate_btn.setVisible(False)
            if hasattr(panel, 'import_btn'):
                panel.import_btn.setVisible(False)
            if hasattr(panel, 'analyze_btn'):
                panel.analyze_btn.setVisible(False)
            if hasattr(panel, 'search_btn'):
                panel.search_btn.setVisible(False)

    def _connect_panel_signals(self):
        """Connecta senyals dels panels."""
        self.import_panel.import_completed.connect(self._on_import_completed)
        self.import_panel.warnings_dismissed.connect(self._on_import_warnings_dismissed)
        self.calibrate_panel.calibration_completed.connect(self._on_calibrate_completed)
        self.calibrate_panel.delay_corrected.connect(self._on_delay_corrected)
        self.analyze_panel.analyze_completed.connect(self._on_analyze_completed)
        # v2.2.0: Quantificar
        self.quantify_panel.quantification_completed.connect(
            self._on_quantify_completed)
        self.export_panel.export_completed.connect(self._on_export_completed)

    def _on_quantify_completed(self, data):
        """Callback quan la quantificació s'aplica (pas 4).

        v2.2.0: actualitza state, refresca la barra d'avisos i el header.
        """
        if not self._finish_reprocess(3, data):
            return
        self.main_window.processed_data = data  # data és el analysis_result enriquit
        # Determinar estat segons avisos per mostra (font única)
        self._set_tab_state(3, self._state_from_data(data))
        # Marcar Exportar com a pendent si encara no està fet
        self._set_tab_state(4, "pending")
        self._update_warning_bar()
        self._update_header_for_tab(self.tab_widget.currentIndex())

        # L’informe progressiu ja s’ha actualitzat en desar Quantificar.
        if data.get("needs_review"):
            self._set_tab_state(3, "warning")
        else:
            self._auto_generate_results(data)
        self._process_all_step_done(3, data)

    # ------------------------------------------------------------------
    # «Processar tot»: mateix camí que els botons individuals (_execute_stage)
    # ------------------------------------------------------------------
    def _on_process_all_clicked(self):
        if self._opening_review or self.main_window.busy() or self._process_all:
            return
        start = next((i for i in range(4) if self.tab_states[i] not in ("ok", "warning")), None)
        from gui.models.calibration_review import is_calibration
        if start in (2,3,None) and self._is_hard_blocked(1):
            self.leave_review(1)
            self.main_window.set_status("Resol els bloquejos de Verificar.",6000)
            return
        if ((start in (2,3,None) and self.verified_calibration())
                or (start in (3,None) and (self.pending_signals() or is_calibration(self.main_window.processed_data)))):
            self.enter_review()
            return
        if start is None:
            if QMessageBox.question(
                    self, "Processar tot",
                    "Totes les etapes ja estan fetes. Tornar-les a executar totes?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            start = 0
            if self.main_window.imported_data:
                self.main_window.imported_data["data_deferred"] = True
        if start == 0:
            if not self._prepare_reprocess(0):
                return
            self._invalidate_later_stages(0)
        self._process_all = True
        self._process_all_launch_seq = self.main_window.seq_path
        # Només compta la finalització de l'etapa que «Processar tot» ha llançat: en
        # mostrar-se, Verificar pot carregar una calibració de l'historial i emetre
        # calibration_completed sense haver-se executat.
        self._process_all_expect = None
        self.tab_widget.setCurrentIndex(start)
        self._process_all_expect = start
        if start == 0:
            self.main_window.imported_data = None
            self.import_panel._run_import(force_reimport=True)
        else:
            self._execute_stage(start)

    def _process_all_step_done(self, stage_idx, data):
        """Continua «Processar tot» si no hi ha bloqueig; si n'hi ha, s'atura."""
        if not getattr(self, "_process_all", False):
            return
        if stage_idx != getattr(self, "_process_all_expect", None):
            return   # finalització que no ve de l'execució llançada (p. ex. càrrega en mostrar-se)
        if self.main_window.seq_path != getattr(self, "_process_all_launch_seq", None):
            self._process_all = False
            return
        state = self.tab_states[stage_idx]
        blocked = state == "error"
        from hpsec_workflow import stop_reason
        try:
            reason = stop_reason(data)
            blocked = blocked or bool(reason)
        except Exception:
            reason = "No s'han pogut comprovar els bloquejos"
            logger.exception(reason)
            blocked = True
            self._set_tab_state(stage_idx, "error")
        names = {0: "Importar", 1: "Verificar", 2: "Revisar", 3: "Quantificar"}
        logger.info("Processar tot: etapa %s acabada (estat=%s, bloqueig=%s)",
                    stage_idx, state, blocked)
        from gui.models.calibration_review import is_calibration
        # Les decisions per mostra es resolen a Revisar. Els bloquejos de seqüència aturen el flux.
        reviewable = (state != "error" and isinstance(data,dict) and data.get("success") is not False
                      and not self._is_hard_blocked(stage_idx))
        if reviewable and ((stage_idx==1 and state in ("ok","warning") and self.verified_calibration())
                or (stage_idx==2 and (self.pending_signals() or is_calibration(self.main_window.processed_data)))):
            self._process_all=False
            from PySide6.QtCore import QTimer
            launch=self.main_window.seq_path
            active=self.main_window.processed_data
            def show_pending():
                if self.main_window.seq_path!=launch or self.main_window.processed_data is not active:
                    return
                if self.main_window.busy():
                    QTimer.singleShot(100,show_pending)
                else:
                    self.enter_review()
            QTimer.singleShot(100,show_pending)
            return
        if blocked:
            self._process_all = False
            self.main_window.set_status(
                f"Processar tot aturat a {names[stage_idx]}. {reason or 'Decisió pendent'}", 10000)
            return
        if stage_idx >= 3:
            self._process_all = False
            self.main_window.set_status("Processar tot: etapes completades", 5000)
            return
        nxt = stage_idx + 1
        self._process_all_expect = None
        self.tab_widget.setCurrentIndex(nxt)
        from PySide6.QtCore import QTimer

        def _run_next():
            if not getattr(self, "_process_all", False):
                return
            self._process_all_expect = nxt
            self._execute_stage(nxt)
        QTimer.singleShot(100, _run_next)

    def _auto_generate_results(self, data=None):
        """Completa l'informe de la seqüència que acaba de quantificar-se."""
        try:
            if hasattr(self, 'export_panel') and hasattr(self.export_panel, '_run_generate'):
                logger.info("Auto-generant resultats a RESULTATS/ després de quantificar")
                self.export_panel._run_generate(
                    silent=True, seq_path=(data or {}).get("seq_path"), processed_data=data)
        except Exception as e:
            logger.exception("Auto-generació de resultats fallida")
            self._process_all = False
            self._set_tab_state(4, "error")
            self.main_window.set_status(f"No s'ha pogut generar el lliurament. {e}", 15000)

    def verified_calibration(self):
        if self.tab_states[1] in ("ok","warning"):
            from gui.models.calibration_review import verified_run
            return verified_run(self.main_window.imported_data,self.main_window.seq_path)

    def pending_signals(self):
        from gui.models.decisions import check
        from hpsec_review import queue
        run=self.verified_calibration()
        if run:
            from gui.models.calibration_review import with_controls
            rows=with_controls(run,self.main_window.seq_path)["samples_grouped"].values()
            return sum(g["sample_type"]=="KHP" and (g.get("khp_control") or {}).get("review",True)
                       and (g.get("khp_control") or {}).get("decision")!="rebutjada" for g in rows)
        data=self.main_window.processed_data
        try:
            check(data,self.main_window.seq_path)
        except ValueError:
            return None
        from gui.models.calibration_review import with_controls
        data=with_controls(data,self.main_window.seq_path)
        return sum(not task.advisory and task.stage in ("verify","analyze")
                   for task in queue(data))

    def request_review(self):
        """Entrada explícita des de la barra. Obrir una SEQ mai inicia el càlcul."""
        if self._opening_review or self.main_window.busy() or self._process_all:
            return
        if self._is_hard_blocked(1):
            self.main_window.set_status("Resol els bloquejos de Verificar.",6000)
            self.leave_review(1)
            return
        if self.pending_signals() is not None:
            self.enter_review()
            return
        if self.tab_states[1] not in ("ok","warning"):
            self.leave_review(1)
            self.main_window.set_status("Cal completar Verificar abans de revisar les mostres.",7000)
            return
        if self.tab_widget.currentIndex()!=1:
            self.leave_review(1)
            self.main_window.set_status("Comprova la verificació i prem Revisar per continuar.",7000)
            return
        self._go_next_step()

    def _open_after_verification(self,force=False):
        if self._opening_review or self.main_window.busy() or self._process_all:
            return
        if self.tab_states[1] not in ("ok","warning") or self._is_hard_blocked(1):
            self.main_window.set_status("Resol els bloquejos de Verificar.",6000)
            return
        if not force and self.pending_signals() is not None:
            self.enter_review()
            return
        if not self._prepare_reprocess(2):
            return
        self._opening_review=self.main_window.seq_path
        self.leave_review(2)
        self.stages.sync()
        self._execute_stage(2)
        if self.tab_states[2]=="error" and not self.main_window.busy():
            self._opening_review=None
            self.stages.sync()

    def _review_after_worker(self,launch,active):
        from PySide6.QtCore import QTimer
        if launch!=self.main_window.seq_path or active is not self.main_window.processed_data:
            return
        if self.main_window.busy():
            QTimer.singleShot(100,lambda:self._review_after_worker(launch,active))
        else:
            self.enter_review()

    def enter_review(self):
        if self.main_window.busy():
            return
        from .decision_view import DecisionView
        if self.review_view is None:
            self.review_view=DecisionView(self)
            self.layout().addWidget(self.review_view,1)
            self.review_view.hide()
        try:
            self.review_view.reload()
        except ValueError as exc:
            self.main_window.set_status(str(exc),8000)
            self.stages.sync()
            return
        for b in (self.status_indicator,self.pdf_btn,self.process_all_btn,
                  self.action_btn,self.next_step_btn):
            b.hide()
        self.tab_widget.hide()
        self.review_view.show()
        self.note_btn.show()
        self._update_note_btn()
        self.stages.sync()

    def leave_review(self,slot=None):
        active=self.review_view is not None and not self.review_view.isHidden()
        if active:
            self.review_view.hide()
            for b in (self.status_indicator,self.note_btn,self.process_all_btn,self.next_step_btn):
                b.show()
            self.pdf_btn.setVisible(self.tab_states[0] in ("ok","warning"))
        if slot is not None:
            self.tab_widget.setCurrentIndex(slot)
        if active:
            self.tab_widget.show()
            self._update_header_for_tab(self.tab_widget.currentIndex())
        self.stages.sync()

    def _go_to_dashboard(self):
        """Torna a la llista de seqüències."""
        self.main_window.show_dashboard()

    def _load_sequence(self, seq_path: str):
        """Carrega una seqüència i detecta etapes completades."""
        if not os.path.isdir(seq_path):
            QMessageBox.warning(self, "Error", f"Carpeta no vàlida:\n{seq_path}")
            return

        seq_name = os.path.basename(seq_path)

        if self.review_view is not None:
            self.leave_review()
            self.review_view.deleteLater()
            self.review_view=None
        # IMPORTANT: Reset tots els panels abans de carregar nova SEQ
        old_dialog=getattr(self,"_notes_dialog",None)
        if old_dialog is not None:
            try:
                old_dialog.close()
            except RuntimeError:
                pass
            self._notes_dialog=None
        self._opening_review=None
        self._reset_all_panels()

        # Actualitzar header (amb badge siblings si aplica)
        siblings = getattr(self, 'sibling_paths', [])
        if siblings:
            sibling_names = [os.path.basename(s) for s in siblings]
            display = f"{seq_name} [+{len(siblings)}]"
            self.seq_label.setText(display)
            self.seq_label.setToolTip(
                f"Pack: {seq_name} + {', '.join(sibling_names)}"
            )
        else:
            self.seq_label.setText(seq_name)
            self.seq_label.setToolTip("")

        # Detectar method/mode si hi ha manifest
        self._update_seq_info(seq_path)

        # Notificar main_window
        self.main_window.seq_path = seq_path

        # Detectar etapes completades (per TOTS els siblings si aplica)
        if siblings:
            self.tab_states = self._detect_completed_stages_siblings(
                [seq_path] + siblings
            )
        else:
            self.tab_states = self._detect_completed_stages(seq_path)
        self._update_tab_titles()

        # Pre-carregar dades des de JSON si etapes anteriors ja estan completades
        if siblings:
            self._preload_completed_stages_siblings([seq_path] + siblings)
        else:
            self._preload_completed_stages(seq_path)

        # L’informe es pot consultar des de la primera etapa.
        if self.tab_states[0] in ("ok", "warning"):
            self.pdf_btn.setVisible(True)

        # Anar a primera etapa que necessita atenció (warning o pending)
        # Si tot és "ok", anar a l'última etapa (Exportar)
        first_needs_attention = next(
            (i for i, s in enumerate(self.tab_states) if s in ("warning", "pending", "current")),
            4  # Tot completat → anar a Exportar
        )
        if first_needs_attention==2 and self.pending_signals() is None:
            first_needs_attention=1
        self.tab_widget.setCurrentIndex(first_needs_attention)
        self._update_header_for_tab(first_needs_attention)

        # Carregar sempre al panel d'import:
        # - "pending"/"current": auto-import (no hi ha JSON)
        # - "warning"/"ok": hi ha JSON → carregar des de manifest per mostrar taula
        self.import_panel.load_from_dashboard(seq_path)

        self.sequence_loaded.emit(seq_path)
        if first_needs_attention==2 and self.pending_signals() is not None:
            self.enter_review()


        # Regla 3: obrir una SEQ no executa cap etapa. Les pendents es mostren
        # «Pendent» fins que es prem «Executar» o «Processar tot».

    def _auto_execute_pending(self, stage_idx: int):
        """Auto-executa l'etapa pendent indicada."""
        if stage_idx == 0:  # Importar
            # Si l'import panel ja té un worker en marxa (manifest o siblings), no executar
            if self.import_panel.worker and self.import_panel.worker.isRunning():
                return
            sib_worker = getattr(self.import_panel, '_sibling_worker', None)
            if sib_worker and sib_worker.isRunning():
                return
            if hasattr(self.import_panel, '_run_import'):
                self._show_executing_state("Importar")
                self.import_panel._run_import(force_reimport=True)
        elif stage_idx == 1:  # Calibrar
            self._execute_stage(1)
        elif stage_idx == 2:  # Analitzar
            self._execute_stage(2)
        elif stage_idx == 3:  # Quantificar
            self._execute_stage(3)
        elif stage_idx == 4:  # Exportar
            # No auto-executa; l'usuari exporta des del panel
            pass

    def _reset_all_panels(self):
        """Reseteja tots els panels quan es carrega una nova SEQ."""
        self.main_window.imported_data = None
        self.main_window.calibration_data = None
        self._previous_results = None
        self._process_all = False
        self._process_all_expect = None
        self.main_window.processed_data = None
        self.main_window.review_data = None
        self.main_window.review_completed = False
        self.main_window.sibling_imported = {}
        self.main_window.sibling_calibrated = {}
        self.main_window.sibling_analyzed = {}
        self.pdf_btn.setVisible(False)



        # Usar els mètodes reset() de cada panel
        if hasattr(self.import_panel, 'reset'):
            self.import_panel.reset()

        if hasattr(self.calibrate_panel, 'reset'):
            self.calibrate_panel.reset()

        if hasattr(self.analyze_panel, 'reset'):
            self.analyze_panel.reset()

        if hasattr(self.quantify_panel, 'reset'):
            self.quantify_panel.reset()

        if hasattr(self.export_panel, 'reset'):
            self.export_panel.reset()

    def _preload_completed_stages(self, seq_path: str):
        """Pre-carrega dades des de JSON per etapes ja completades (evita reimportar)."""
        from pathlib import Path

        data_path = Path(seq_path) / "CHECK" / "data"
        if not data_path.exists():
            return

        # Import: carregar metadades del manifest
        if self.tab_states[0] in ("ok", "warning") and not self.main_window.imported_data:
            manifest_path = data_path / "import_manifest.json"
            if manifest_path.exists():
                try:
                    imported = self._build_lightweight_imported(seq_path, manifest_path)
                    if imported:
                        self.main_window.imported_data = imported
                except Exception as e:
                    logger.warning(f"Error pre-carregant import: {e}")

        # Calibració: carregar des de calibration_result.json
        if self.tab_states[1] in ("ok", "warning") and not self.main_window.calibration_data:
            cal_path = data_path / "calibration_result.json"
            if cal_path.exists():
                try:
                    cal_data = self._build_lightweight_calibrated(cal_path)
                    if cal_data:
                        self.main_window.calibration_data = cal_data
                except Exception as e:
                    logger.warning(f"Error pre-carregant calibració: {e}")

        # Anàlisi: carregar des de analysis_result.json
        if self.tab_states[2] in ("ok", "warning") and not self.main_window.processed_data:
            try:
                from hpsec_analyze import load_analysis_result
                analysis = load_analysis_result(seq_path)
                if analysis and analysis.get("success"):
                    self.main_window.processed_data = analysis
            except Exception as e:
                logger.warning(f"Error pre-carregant anàlisi: {e}")

    def _detect_completed_stages(self, seq_path: str) -> list:
        """Detecta quines etapes estan completades basant-se en fitxers existents."""
        import json
        from pathlib import Path

        # v2.2.0: 5 fases (Importar / Verificar / Analitzar / Quantificar / Exportar)
        states = ["pending"] * 5

        try:
            data_path = Path(seq_path) / "CHECK" / "data"
            if not data_path.exists():
                return states

            # IMPORTANT: incloure SEMPRE "warnings_structured" (anomalies del catàleg
            # hpsec_warnings). Si no, un blocker/warning estructurat real (p.ex.
            # IMP_ORPHAN_FILES) que NO és a la llista plana "warnings" passava
            # desapercebut i l'etapa es marcava "ok" (fals "Revisat").
            json_files = {
                0: ("import_manifest.json", ["warnings", "warnings_structured"]),
                1: ("calibration_result.json", ["warnings", "warnings_structured", "khp_warnings"]),
                2: ("analysis_result.json", ["warnings", "warnings_structured", "anomalies"]),
                4: ("review_result.json", []),  # v2.2.0: Exportar és tab 4
            }

            for idx, (filename, warning_fields) in json_files.items():
                json_path = data_path / filename
                if json_path.exists() and json_path.is_file():
                    try:
                        with open(json_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)

                        if idx==4:
                            from hpsec_sequence_report import current_report,level_on_disk
                            if not data.get("success") or not current_report(seq_path) or level_on_disk(seq_path)!=5:
                                continue
                        # Comprovar si hi ha ERRORS (prefixats amb "ERROR")
                        has_errors = False
                        for field in ["warnings", "errors"]:
                            for msg in data.get(field, []):
                                if str(msg).upper().startswith("ERROR"):
                                    has_errors = True
                                    break
                            if has_errors:
                                break

                        if has_errors:
                            # JSON amb errors = etapa NO completada
                            states[idx] = "pending"
                            continue

                        # Comprovar si hi ha warnings
                        has_warnings = self._check_has_warnings(data, warning_fields)

                        # Comprovar si els warnings estan confirmats
                        # Pot ser True (booleà) o dict amb marked_as_ok=True (des del wizard)
                        wc = data.get("warnings_confirmed")
                        warnings_confirmed = self._confirmation_is_positive(wc)

                        if has_warnings and not warnings_confirmed:
                            states[idx] = "warning"
                        else:
                            states[idx] = "ok"

                        # Importar: un fitxer de dades canviat/desaparegut després
                        # d'importar és un avís NO confirmable (cal reimportar).
                        if idx == 0:
                            try:
                                from hpsec_import import verify_manifest_files
                                if verify_manifest_files(data, seq_path):
                                    states[idx] = "warning"
                            except Exception as _e:
                                print(f"[WARN] verify_manifest_files: {_e}")

                    except Exception as e:
                        logger.warning(f"Error llegint {filename}: {e}")
                        # No assumir OK: un JSON il·legible/corrupte és un problema a
                        # revisar, NO una etapa validada. Marcar-ho visible.
                        states[idx] = "warning"

        except Exception as e:
            logger.warning(f"Error detectant etapes: {e}")

        # v2.2.0: Quantificar (idx 3) — derivat de analysis_result.quantification_pending
        if states[2] in ("ok", "warning"):
            try:
                ana_path = data_path / "analysis_result.json"
                if ana_path.exists():
                    with open(ana_path, 'r', encoding='utf-8') as f:
                        ana_data = json.load(f)
                    from hpsec_results import invalidate_stale
                    invalidate_stale(ana_data, seq_path)
                    pending = ana_data.get("quantification_pending")
                    states[3] = ("pending" if pending is not False else
                                 "warning" if ana_data.get("needs_review") else "ok")
                    # Un informe vigent pot contenir ppm provisionals.
                    if states[3] == "pending":
                        states[4] = "pending"
            except Exception as e:
                logger.warning(f"Error detectant quantify state: {e}")

        # Marcar primera etapa pendent com a "current"
        for i, state in enumerate(states):
            if state == "pending":
                states[i] = "current"
                break

        return states

    def _detect_completed_stages_siblings(self, all_paths: list) -> list:
        """Detecta etapes completades per un pack de siblings.

        Una etapa es considera completada només si TOTS els siblings la tenen.
        L'estat resultant és el "pitjor" de tots (pending > warning > ok).
        """
        # Obtenir estats individuals
        all_states = []
        for path in all_paths:
            states = self._detect_completed_stages(path)
            all_states.append(states)

        if not all_states:
            return ["pending"] * 5  # v2.2.0: 5 fases

        # Per cada etapa, agafar el pitjor estat
        priority = {"pending": 0, "current": 1, "warning": 2, "ok": 3}
        merged = []
        for stage_idx in range(len(self.TAB_NAMES)):
            worst = min(
                (priority.get(s[stage_idx], 0) for s in all_states
                 if len(s) > stage_idx),
                default=0
            )
            # Revertir priority a nom
            for name, val in priority.items():
                if val == worst:
                    merged.append(name)
                    break

        # Marcar primera etapa pendent com a "current"
        for i, state in enumerate(merged):
            if state in ("pending", "current"):
                merged[i] = "current"
                break

        return merged

    def _preload_completed_stages_siblings(self, all_paths: list):
        """Pre-carrega dades de TOTS els siblings per etapes completades."""
        import json
        from pathlib import Path

        for path in all_paths:
            data_path = Path(path) / "CHECK" / "data"
            if not data_path.exists():
                continue

            # Import: preload per cada sibling
            if self.tab_states[0] in ("ok", "warning"):
                if path not in self.main_window.sibling_imported:
                    manifest_path = data_path / "import_manifest.json"
                    if manifest_path.exists():
                        try:
                            imported = self._build_lightweight_imported(
                                path, manifest_path
                            )
                            if imported:
                                self.main_window.sibling_imported[path] = imported
                        except Exception as e:
                            logger.warning("Error pre-carregant import %s: %s",
                                           os.path.basename(path), e)

            # Calibració: preload per cada sibling
            if self.tab_states[1] in ("ok", "warning"):
                if path not in self.main_window.sibling_calibrated:
                    cal_path = data_path / "calibration_result.json"
                    if cal_path.exists():
                        try:
                            cal_data = self._build_lightweight_calibrated(cal_path)
                            if cal_data:
                                self.main_window.sibling_calibrated[path] = cal_data
                        except Exception as e:
                            logger.warning("Error pre-carregant calibració %s: %s",
                                           os.path.basename(path), e)

        # Backward compat: imported_data i calibration_data del primari
        primary = all_paths[0] if all_paths else None
        if primary:
            if primary in self.main_window.sibling_imported:
                self.main_window.imported_data = self.main_window.sibling_imported[primary]
            if primary in self.main_window.sibling_calibrated:
                self.main_window.calibration_data = self.main_window.sibling_calibrated[primary]

        # Anàlisi: preload (el merge de siblings es fa a _check_existing_analysis)
        if self.tab_states[2] in ("ok", "warning") and not self.main_window.processed_data:
            try:
                from hpsec_analyze import load_analysis_result
                analysis = load_analysis_result(primary)
                if analysis and analysis.get("success"):
                    self.main_window.processed_data = analysis
            except Exception as e:
                logger.warning(f"Error pre-carregant anàlisi: {e}")

    def _build_lightweight_imported(self, seq_path, manifest_path):
        """Construeix imported_data lleuger des d'un manifest JSON."""
        import json

        with open(manifest_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)

        if not (manifest.get("success") or manifest.get("samples")):
            return None

        seq_info = manifest.get("sequence", {})
        mf_info = manifest.get("master_file", {})
        method = manifest.get("method") or seq_info.get("method", "COLUMN")
        data_mode = manifest.get("data_mode") or seq_info.get("data_mode", "DUAL")
        from hpsec_import import resolve_master_path
        master_path = resolve_master_path(
            seq_path, manifest.get("masterfile_path") or mf_info.get("path", ""))

        manifest_samples = manifest.get("samples", [])
        samples_dict = {}
        if isinstance(manifest_samples, list):
            for s_info in manifest_samples:
                s_name = s_info.get("name", "")
                if not s_name:
                    continue
                reps_dict = {}
                for r_info in s_info.get("replicas", []):
                    r_num = str(r_info.get("replica", r_info.get("rep_num", "1")))
                    reps_dict[r_num] = {
                        "direct": r_info.get("direct"),
                        "uib": r_info.get("uib"),
                        "dad": r_info.get("dad"),
                        "dad_source": (r_info.get("dad", {}) or {}).get("source"),
                        "has_data": False,
                        "injection_info": r_info.get("injection"),
                    }
                samples_dict[s_name] = {
                    "type": s_info.get("type", "SAMPLE"),
                    "original_name": s_info.get("original_name", s_name),
                    "replicas": reps_dict,
                }
        elif isinstance(manifest_samples, dict):
            samples_dict = manifest_samples

        return {
            "success": True,
            "seq_path": seq_path,
            "seq_name": seq_info.get("name", os.path.basename(seq_path)),
            "method": method,
            "data_mode": data_mode,
            "uib_sensitivity": seq_info.get("uib_sensitivity"),
            "samples": samples_dict,
            "master_file": master_path,
            "khp_samples": [s.get("name", "") for s in manifest_samples
                            if isinstance(s, dict) and s.get("type") == "KHP"]
                           if isinstance(manifest_samples, list) else [],
            "control_samples": [s.get("name", "") for s in manifest_samples
                                if isinstance(s, dict) and s.get("type") == "CONTROL"]
                               if isinstance(manifest_samples, list) else [],
            "stats": manifest.get("stats", {}),
            "data_deferred": True,
        }

    def _build_lightweight_calibrated(self, cal_path):
        """Construeix calibration_data lleuger des d'un JSON."""
        import json

        with open(cal_path, 'r', encoding='utf-8') as f:
            cal_file = json.load(f)

        calibrations = cal_file.get("calibrations", [])
        if not calibrations:
            return None

        active_cal = next(
            (c for c in calibrations if c.get("is_active")),
            calibrations[0]
        )
        area = active_cal.get("area", 0)
        conc = active_cal.get("conc_ppm", 5)
        rf = active_cal.get("rf", 0)
        if rf == 0 and conc > 0 and area > 0:
            rf = area / conc

        return {
            "success": True,
            "mode": active_cal.get("mode", "DUAL"),
            "rf_direct": active_cal.get("rf_direct", rf),
            "rf_uib": active_cal.get("rf_uib", 0),
            "rf": rf,
            "rf_mass": active_cal.get("rf_mass", 0),
            "shift_direct": active_cal.get("shift_direct") or active_cal.get("shift_min", 0),
            "shift_uib": active_cal.get("shift_uib") or active_cal.get("shift_min_u", 0),
            "khp_area_direct": area,
            "khp_area_uib": active_cal.get("area_u", 0),
            "khp_area": area,
            "khp_conc": conc,
            "volume_uL": active_cal.get("volume_uL", 0),
            "khp_source": active_cal.get("khp_source", "LOCAL"),
            "calibration": active_cal,
            "errors": [],
            "loaded_from_json": True,
        }

    # Warnings trivials que no mostren triangle (resolts automàticament)
    _TRIVIAL_WARNINGS = {
        'importat des de manifest existent',
        '4-toc_calc no trobat al masterfile, calculant automàticament...',
    }
    # Prefixos de warnings informatius (no bloquejants)
    _INFORMATIONAL_PREFIXES = (
        'fitxers uib orfes',
        'suggerits',
        'fitxers de la parada',
    )
    # Fragments de warnings informatius (fets registrats, no cal decisió)
    _INFORMATIONAL_SUBSTRINGS = (
        'mètode parada',
        '4-toc_calc recalculat',
    )

    def _check_has_warnings(self, data: dict, warning_fields: list) -> bool:
        """Comprova si les dades tenen warnings significatius (severity blocker/warning)."""
        for field in warning_fields:
            value = data.get(field)
            if value:
                # Si és una llista, comprovar si té elements amb severity blocker/warning
                if isinstance(value, list) and len(value) > 0:
                    for w in value:
                        if isinstance(w, dict):
                            sev = w.get("severity", "info").lower()
                            if sev in ("blocker", "warning"):
                                return True
                        elif isinstance(w, str):
                            wl = w.strip().lower()
                            if wl not in self._TRIVIAL_WARNINGS and \
                               not any(wl.startswith(p) for p in self._INFORMATIONAL_PREFIXES) and \
                               not any(p in wl for p in self._INFORMATIONAL_SUBSTRINGS):
                                return True
                # Si és un dict (com orphan_files), comprovar si té contingut
                elif isinstance(value, dict):
                    for v in value.values():
                        if v and (isinstance(v, list) and len(v) > 0):
                            return True
        return False

    @staticmethod
    def _confirmation_is_positive(wc):
        """True només si els avisos s'han confirmat EXPLÍCITAMENT: wc és True o
        un dict amb marked_as_ok=True. Un False (valor per defecte que escriu
        l'import), None o dict buit NO és confirmació.

        Abans `wc is not None` tractava el False per defecte com a confirmat, i
        tota importació sortia '✓ Revisat' sense que ningú l'hagués revisat. Com
        que l'import reescriu warnings_confirmed=False, aquesta comprovació també
        fa que la marca caduqui sola en reimportar (Refer)."""
        return (wc is True) or (isinstance(wc, dict) and wc.get("marked_as_ok") is True)

    def _has_confirmed_warnings(self, stage_idx: int) -> bool:
        """Comprova si l'etapa té avisos confirmats al JSON."""
        import json

        try:
            seq_path = self.main_window.seq_path
            if not seq_path:
                return False

            data_path = Path(seq_path) / "CHECK" / "data"
            if not data_path.exists():
                return False

            json_files = {
                0: "import_manifest.json",
                1: "calibration_result.json",
                2: "analysis_result.json",
                # Tabs Quantificar i Exportar no tenen JSON d'estat
            }

            filename = json_files.get(stage_idx)
            if not filename:
                return False

            json_file = data_path / filename
            if not json_file.exists() or not json_file.is_file():
                return False

            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return self._confirmation_is_positive(data.get("warnings_confirmed"))
        except Exception as e:
            logger.warning(f"Error checking confirmed warnings: {e}")
            return False

    def _update_seq_info(self, seq_path: str):
        """Actualitza info de la seqüència des del manifest."""
        try:
            from hpsec_import import load_manifest
            manifest = load_manifest(seq_path)
            if manifest:
                seq_info = manifest.get("sequence", {})
                method = seq_info.get("method", "")
                mode = seq_info.get("data_mode", "")
                if method or mode:
                    version=manifest.get("suite_version") or "—"
                    self.seq_info.setText(f"{method} / {mode} · Importació {version}")
                    return
        except Exception:
            pass
        self.seq_info.setText("")

    def _on_tab_changed(self, index: int):
        """Quan canvia la pestanya activa."""
        if self.tab_states[index] == "pending":
            self.tab_states[index] = "current"
            self._update_tab_titles()
        self._update_header_for_tab(index)
        self._update_warning_bar()

        state = self.tab_states[index]
        if state in ("ok", "warning"):
            self._load_existing_data_for_tab(index)
        else:
            # v2.2.0: Quantificar necessita load encara que estat="current".
            # Si Analitzar està completat, podem alimentar Quantificar amb
            # processed_data.
            if index == 3 and self.main_window.processed_data:
                if hasattr(self.quantify_panel, 'load'):
                    self.quantify_panel.load(self.main_window.processed_data)

    def _load_existing_data_for_tab(self, index: int):
        """Carrega dades existents al panel quan es navega a una etapa completada."""
        if index == 1:  # Calibrar
            if hasattr(self.calibrate_panel, '_check_existing_calibration'):
                self.calibrate_panel._check_existing_calibration()
        elif index == 2:  # Analitzar
            if hasattr(self.analyze_panel, '_check_existing_analysis'):
                self.analyze_panel._check_existing_analysis()
        elif index == 3:  # Quantificar
            if hasattr(self.quantify_panel, 'load'):
                self.quantify_panel.load(self.main_window.processed_data)
        elif index == 4:  # Exportar
            # Export panel s'actualitza automàticament via showEvent
            pass

    @staticmethod
    def _state_from_data(data) -> str:
        """Estat de pestanya a partir del resultat: error (blocatge dur de
        seqüència) / warning (mostres amb warning o blocker) / ok.

        Els avisos INFO (registrats però no problemàtics) NO posen la pestanya
        en groc — es queda 'ok'."""
        from hpsec_warnings import (has_hard_block, collect_sample_issues,
                                    max_severity_of_issues)
        if has_hard_block(data):
            return "error"
        sev = max_severity_of_issues(collect_sample_issues(data))
        return "warning" if sev in ("warning", "blocker") else "ok"

    def _on_import_completed(self, data):
        """Callback quan import completa."""
        if not self._finish_reprocess(0, data):
            return
        self.action_btn.setEnabled(True)

        if data and data.get('success'):
            self._set_tab_state(0, self._state_from_data(data))
            self.pdf_btn.setVisible(True)
            if self.tab_states[1] not in ("ok", "warning"):
                self._set_tab_state(1, "pending")
            self._update_header_for_tab(self.tab_widget.currentIndex())
        else:
            self._set_tab_state(0, "error")
            self._update_header_for_tab(self.tab_widget.currentIndex())

        self._update_warning_bar()
        self._process_all_step_done(0, data)

    def _on_import_warnings_dismissed(self):
        """Callback quan els warnings d'importació es descarten des del panel."""
        if self.tab_states[0] == "warning":
            self._set_tab_state(0, "ok")
            self.main_window.set_status("Avisos d'importació marcats com a revisats", 2000)

    def _on_delay_corrected(self):
        """Delay corregit al MasterFile — tornar a Importar i reimportar."""
        if not self._prepare_reprocess(0):
            return
        self._invalidate_later_stages(0)
        self.main_window.imported_data = None
        self.main_window.set_status("Delay corregit — reimportant...", 5000)
        self.tab_widget.setCurrentIndex(0)
        self.import_panel._run_import(force_reimport=True)

    def _on_calibrate_completed(self, data):
        """Callback quan calibració completa."""
        if not self._finish_reprocess(1, data):
            return
        self.action_btn.setEnabled(True)

        if data:
            if data.get('success'):
                self._set_tab_state(1, self._state_from_data(data))
            else:
                self._set_tab_state(1, "error")

            if self.tab_states[2] not in ("ok", "warning"):
                self._set_tab_state(2, "pending")
            self._update_header_for_tab(self.tab_widget.currentIndex())
        else:
            self._set_tab_state(1, "error")
            self._update_header_for_tab(self.tab_widget.currentIndex())

        self._update_warning_bar()
        self._process_all_step_done(1, data)

    def _on_analyze_completed(self, data):
        launch=self._opening_review
        self._opening_review=None
        if launch and launch!=self.main_window.seq_path:
            return
        """Callback quan anàlisi completa."""
        if not self._finish_reprocess(2, data):
            return
        self.action_btn.setEnabled(True)

        if data and data.get('success'):
            self._set_tab_state(2, self._state_from_data(data))
            self._set_tab_state(3, "pending")
            self._set_tab_state(4, "pending")
            self._update_header_for_tab(self.tab_widget.currentIndex())
            self.pdf_btn.setVisible(True)
        else:
            self._set_tab_state(2, "error")
            self._update_header_for_tab(self.tab_widget.currentIndex())

        self._update_warning_bar()
        self._process_all_step_done(2, data)
        if launch and data and data.get("success"):
            self._review_after_worker(launch,self.main_window.processed_data)

    def _on_wizard_pdf(self):
        self.export_panel.open_report()

    def _on_export_completed(self, data):
        """Callback quan l'exportació completa."""
        if data.get("errors"):
            self._set_tab_state(4, "error")
            self.main_window.set_status("Lliurament incomplet. " + " · ".join(map(str, data["errors"])), 15000)
            return
        self._set_tab_state(4, "ok")
        self.process_completed.emit(data)
        self._update_header_for_tab(4)

    def load_sequence_from_dashboard(self, seq_path: str, siblings=None):
        """Carrega seqüència des del Dashboard."""
        self.sibling_paths = siblings or []
        self._load_sequence(seq_path)

    def load_sequence_with_state(self, seq_path: str, states: list = None):
        """
        Carrega seqüència amb estats predefinits.

        Args:
            seq_path: Path de la seqüència
            states: Llista de 5 estats ['ok', 'warning', 'pending', 'pending', 'pending']
        """
        self._load_sequence(seq_path)

        if states and len(states) >= 4:  # v2.2.0: 5 fases
            # Padding si arriba amb menys (compat)
            if len(states) < 5:
                states = list(states) + ["pending"] * (5 - len(states))
            self.tab_states = states[:5]
            self._update_tab_titles()

            # Anar a primera pestanya no completada
            for i, state in enumerate(states):
                if state in ("pending", "current"):
                    self.tab_widget.setCurrentIndex(i)
                    break
