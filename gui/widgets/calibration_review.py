"""Proposta de recta per a una única seqüència CAL."""
from math import isfinite
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHeaderView
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from gui.models.calibration_review import draft
from .studio import text, GREEN, INK
from .workdesk import table, cell


def number(x, digits=2):
    return "—" if not isinstance(x,(int,float)) or not isfinite(x) else f"{x:.{digits}f}".replace(".",",")


class CalibrationReview(QWidget):
    def __init__(self, visit):
        super().__init__()
        layout = QVBoxLayout(self)
        self.equation = text("", "heading", True)
        layout.addWidget(self.equation)
        self.range_note = text("", "sub", True)
        layout.addWidget(self.range_note)
        self.chart = FigureCanvasQTAgg(Figure(figsize=(6,2.5), layout="constrained"))
        layout.addWidget(self.chart, 2)
        self.table = table(["Patró", "ppm C", "µL", "µg C", "Rèpliques", "Àrea DOC", "Residu", "ppm ajust", "Error %", "Decisió"])
        self.table.cellDoubleClicked.connect(lambda *_: visit())
        self.chart.mpl_connect("pick_event", self.pick)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.horizontalHeader().setMinimumSectionSize(88)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table, 2)
        self.note = text("", "sub", True)
        self.note.setStyleSheet("background:#e5f1f4;color:#163b51;padding:8px;border-radius:5px")
        layout.addWidget(self.note)
        self.table.currentCellChanged.connect(self.explain)
        layout.addWidget(text("KHP Direct · Un punt per condició · Mínims quadrats sense ponderar amb intercept lliure. "
                              "Les ppm recalculades i el seu error descriuen l’ajust. La recuperació independent requereix un altre control.", "sub", True))

    def pick(self, event):
        if event.artist is self.points and len(event.ind):
            self.table.setCurrentCell(self.chart_rows[event.ind[0]],0)

    def explain(self, index, *_):
        if not 0 <= index < len(self.rows):
            self.note.clear()
            return
        row = self.rows[index]
        if self.marker is not None:
            self.marker.set_visible(bool(row["area"]))
            if row["area"]:
                self.marker.set_offsets([[row["mass"],row["area"]]])
            self.chart.draw_idle()
        reasons = {}
        for peak in row["control"].get("peaks", []):
            reason = (peak.get("local_khp") or {}).get("reason")
            if reason:
                reasons.setdefault(reason, []).append("R"+str(peak["replica"]))
        if row["area"]:
            message = "Àrea seleccionada a Verificar."
            if row["residual"] is not None:
                message += " Residu = àrea observada − àrea ajustada. Error respecte de la concentració nominal."
        elif row["status"] == "Rebutjat":
            message = "Patró rebutjat a Verificar."
        else:
            message = "   ·   ".join(" i ".join(reps)+" — "+why for why,reps in reasons.items())
            message = message or "Cal comprovar la selecció i la validesa del pic a Verificar."
            if row["mass"] and self.limits and row["mass"] < self.limits[0]:
                message = "Per sota del tram ajustat. " + message
        self.note.setText(row["name"]+"   ·   "+message)

    def load(self, groups, mode):
        self.rows, fit = draft(groups, mode)
        self.fit = fit
        self.marker = self.limits = None
        self.chart.figure.clear()
        ax = self.chart.figure.subplots()
        ax.set(xlabel="Carboni injectat (µg C)", ylabel="Àrea del pic DOC")
        ax.grid(axis="y", color="#deeaec")
        ax.spines[["right","top"]].set_visible(False)
        included = [r for r in self.rows if r["area"]]
        self.chart_rows = [i for i,r in enumerate(self.rows) if r["area"]]
        self.points = ax.scatter([r["mass"] for r in included], [r["area"] for r in included], color=GREEN, zorder=3, picker=6)
        self.marker = ax.scatter([],[],s=110,facecolors="none",edgecolor="#d2751d",lw=2,zorder=4)
        self.range_note.setText("Sense interval ajustat. Revisa els patrons a Verificar.")
        message = "Calen almenys dues masses diferents amb àrea vàlida per ajustar la recta."
        if not fit and len({r["mass"] for r in included}) >= 2:
            message = "Ajust invàlid. Cal comprovar el pendent i les àrees dels patrons."
        if fit:
            a,b = fit["rf_mass_cal"],fit["intercept"]
            limits = [included[0]["mass"],included[-1]["mass"]]
            self.limits=limits
            msg=f"Tram ajustat   {number(limits[0],3)} – {number(limits[1],3)} µg C"
            if len({r["control"]["volume_uL"] for r in included})==1:
                msg += "   ·   "+number(included[0]["control"]["nominal_ppm"])+" – "+number(included[-1]["control"]["nominal_ppm"])+" ppm C"
            if any(r["mass"] and r["mass"] < limits[0] for r in self.rows):
                msg += "   ·   Tram baix sense validar"
            self.range_note.setText(msg)
            ax.plot(limits, [a*x+b for x in limits], color=INK)
            message = f"Àrea = {number(a)} × µg C {'−' if b<0 else '+'} {number(abs(b))}"
            message += ("   ·   Amb dues masses no es pot avaluar la linealitat" if fit["n_levels"]==2
                        else f"   ·   R² = {number(fit['r2'],5)}")
        self.chart.draw_idle()
        self.equation.setText(message)
        self.table.setRowCount(len(self.rows))
        pending = []
        for i,r in enumerate(self.rows):
            c = r["control"]
            if r["status"] == "Pendent":
                pending.append(i)
            residual = r["residual"]
            values = [r["name"], number(c.get("nominal_ppm")), number(c.get("volume_uL"),0),
                      number(r["mass"],3), " + ".join("R"+str(k) for k in c.get("contributors",[])) or "—",
                      number(r["area"]), number(residual), number(r["back_ppm"],3), number(r["bias_pct"],1), r["status"]]
            for j,value in enumerate(values):
                self.table.setItem(i,j,cell(value, INK if j<9 else GREEN if r["area"] else "#955016"))
        self.table.setCurrentCell(pending[0] if pending else 0,0)
        self.explain(self.table.currentRow())
        return f"{len(included)} de {len(self.rows)} patrons inclosos   ·   {len(pending)} pendent{'s' if len(pending)!=1 else ''}   ·   Sense activar"
