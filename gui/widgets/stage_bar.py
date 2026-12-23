"""Cinc etapes visibles. Els índexs de persistència històrics es mantenen."""
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QTabBar, QWidget, QVBoxLayout, QHBoxLayout, QLabel
from .studio import text

STAGES = (
    ("Importar",0,"Comprova el MasterFile, les injeccions i els canals disponibles."),
    ("Verificar",1,"Revisa l’alineació temporal, els blancs i la resposta dels patrons KHP."),
    ("Revisar",2,"Confirma el senyal de cada mostra. Pots revisar també les seleccions automàtiques."),
    ("Quantificar",3,"Comprova el règim, la recta i el repartiment del DOC per fraccions."),
    ("Exportar",4,"Comprova quins resultats són finals abans de generar el lliurament."),
)
SLOTS = tuple(stage[1] for stage in STAGES)


class StageBar(QWidget):
    def __init__(self,wizard):
        super().__init__(wizard)
        self.wizard=wizard
        self.setAttribute(Qt.WA_StyledBackground,True)
        self.setObjectName("stageBar")
        layout=QVBoxLayout(self)
        layout.setContentsMargins(10,0,10,0)
        layout.setSpacing(0)
        self.tabs=QTabBar()
        self.tabs.setExpanding(True)
        self.tabs.setAccessibleName("Etapes de la seqüència")
        self.tabs.setDrawBase(False)
        self.tabs.setElideMode(Qt.ElideNone)
        for i,(name,slot,hint) in enumerate(STAGES):
            self.tabs.addTab(f"{i+1}   {name}")
            self.tabs.setTabToolTip(i,hint)
        layout.addWidget(self.tabs)
        line=QHBoxLayout()
        line.setContentsMargins(12,7,12,8)
        self.guide=text("","sub",True)
        self.state=QLabel()
        self.state.setObjectName("stageState")
        line.addWidget(self.guide,1)
        line.addWidget(self.state)
        layout.addLayout(line)
        self.tabs.currentChanged.connect(self.pick)
        self.tabs.tabBarClicked.connect(self.reopen_review)
        self.tabs.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tabs.customContextMenuRequested.connect(wizard._on_tab_context_menu)

    def reopen_review(self,index):
        w=self.wizard
        if index==2 and self.tabs.currentIndex()==2 and w.tab_widget.isVisible() and w.pending_signals() is not None and not w.main_window.busy():
            w.request_review()

    def sync(self):
        w=self.wizard
        review=w.review_view
        reviewing=review is not None and not review.isHidden()
        current=2 if reviewing else w.tab_widget.currentIndex()
        if current not in SLOTS:
            return
        i=SLOTS.index(current)
        with QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(i)
        self.guide.setText(STAGES[i][2])
        if i==1:
            self.guide.setText("Comprova l’alineació i els KHP. En avançar a Revisar, l’anàlisi es farà automàticament si cal.")
        if i==2 and not reviewing:
            self.guide.setText("Editor de senyal · Torna a Revisar per comprovar la selecció de cada mostra.")
        labels={"current":"Per executar","ok":"Completada","error":"Bloquejada","warning":"Amb avisos","pending":"Pendent"}
        from gui.models.calibration_review import is_calibration
        cal=bool(w.verified_calibration()) or is_calibration(getattr(w.main_window,"processed_data",None))
        count=w.pending_signals()
        if cal and i==2:
            self.guide.setText("Comprova la recta provisional. Selecciona un patró per revisar les rèpliques a Verificar.")
        for n,(name,slot,hint) in enumerate(STAGES):
            if slot==2:
                status="pending" if count is None else "warning" if count else "ok"
                label=("Cal analitzar" if count is None else "1 decisió de senyal" if count==1 else
                       f"{count} decisions de senyal" if count else "Senyals resolts")
                if cal and count is not None:
                    hint="Ajust del KHP de la seqüència. Cap activació automàtica."
                    label="Ajust del KHP" if not count else f"Patrons per revisar · {count}"
                    if reviewing and not count:
                        fit = getattr(w.review_view.cal,"fit",None)
                        if not fit:
                            status,label="warning","Sense recta"
                        elif fit["n_levels"]==2:
                            status,label="warning","Només dues masses"
                        else:
                            label="Recta provisional"
                if w.tab_states[2]=="error":
                    status,label="error","Error d’anàlisi"
                if getattr(w,"_opening_review",None):
                    status,label="current","Analitzant…"
            else:
                status=w.tab_states[slot]
                label="Verificació executada" if slot==1 and status=="ok" else labels.get(status,status)
            if slot==3 and cal:
                name="Quantificar"
                hint="Combina patrons i controls del mateix règim i mètode."
                if current==3:
                    self.guide.setText(hint)
            elif slot==3 and current==3 and count:
                self.guide.setText(f"{count} decisions de senyal pendents a Revisar. Només es poden quantificar les mostres resoltes.")
            symbol={"warning":" !","error":" !","ok":" ✓"}.get(status,"")
            self.tabs.setTabText(n,f"{n+1}  {name}{symbol}")
            self.tabs.setTabToolTip(n,f"{label} · {hint}")
            if n==i:
                self.state.setText(label)
                color={"warning":"#92500a","error":"#af263b","ok":"#08776e"}.get(status,"#466374")
                self.state.setStyleSheet(f"color:{color};font-weight:600;")

    def pick(self,index):
        w=self.wizard
        if index<0 or w.main_window.busy() or getattr(w,"_process_all",False):
            self.sync()
            return
        slot=SLOTS[index]
        if slot==2:
            w.request_review()
        elif slot==3 and w.verified_calibration():
            w.quantify_panel.open_curves(w.verified_calibration())
        elif w.tab_widget.isTabEnabled(slot):
            w.leave_review(slot)
        self.sync()

