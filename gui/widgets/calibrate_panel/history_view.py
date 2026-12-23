"""Indicadors del patró seleccionat. Vista de consulta, sense edició."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QLabel,QPushButton,QVBoxLayout,QHBoxLayout,
                               QWidget,QTableWidget,QTableWidgetItem,QHeaderView)
from PySide6.QtGui import QColor
from hpsec_khp_history import KEYS, number, usable

LABELS = ["Fons TOC · ppb","Retenció A254 · min","Amplada DOC · s",
          "Altura DOC / àrea A254","Àrea DOC / àrea A254","Recuperació · %"]
SHORT = ["Fons","t A254","Amplada","Alt./A254","DOC/A254","Rec. %"]
DIGITS = (0,3,1,2,2,1)


def fmt(v,n=2):
    return f"{v:.{n}f}".replace(".",",") if number(v) else "—"


def level(e):
    if not all(number(e.get(k)) for k in ("conc_ppm", "volume_uL")):
        return "Concentració o volum desconeguts"
    return f"{e['conc_ppm']:g} ppm C · {e['volume_uL']:g} µL".replace(".",",")


def label(value):
    out=QLabel(value)
    out.setTextFormat(Qt.PlainText)
    out.setWordWrap(True)
    return out


def table(head, rows, highlight=False):
    t=QTableWidget(len(rows),len(head))
    t.setHorizontalHeaderLabels(head)
    t.verticalHeader().hide()
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectRows)
    t.setAlternatingRowColors(True)
    t.setStyleSheet("QTableWidget{background:white;alternate-background-color:#f3f7f9;color:#1b3d51;border:0;gridline-color:#e4edf0} QHeaderView::section{background:#e2eef2;color:#23455b;border:0;padding:7px}")
    for i,values in enumerate(rows):
        for j,value in enumerate(values):
            cell=QTableWidgetItem(value)
            if j:
                cell.setTextAlignment(Qt.AlignRight|Qt.AlignVCenter)
            if highlight and j==1:
                cell.setBackground(QColor("#daf1eb"))
                cell.setForeground(QColor("#07594e"))
            t.setItem(i,j,cell)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
    t.verticalHeader().setDefaultSectionSize(34)
    return t


class HistoryDialog(QDialog):
    def __init__(self,parent,entry,result):
        super().__init__(parent)
        self.setWindowTitle("Verificar · Comparació històrica del KHP")
        self.resize(1040,712)
        self.setMinimumWidth(860)
        self.setStyleSheet("QDialog{background:white} QLabel{color:#24475b;font-size:13px}")
        box=QVBoxLayout(self)
        box.setContentsMargins(20,18,20,16)
        p=result["current"]
        title=label(f"{entry['seq_name']}    ·    {level(entry)}    ·    {entry['mode']}")
        title.setStyleSheet("color:#153b50;font-weight:bold;font-size:20px")
        box.addWidget(title)
        source=(p or {}).get("source") or "—"
        replicas=" + ".join("R"+r for r in (p or {}).get("replicas",[])) or "Sense tria"
        box.addWidget(label("   ·   ".join([result["date"] or "Sense data",result["regime"] or "Sense règim",
                                         "A254 "+source,replicas])))
        notices=[result.get("warning"),result["reason"]]
        if len(result["rows"]) == 1:
            notices.append("Una sola referència comparable. La diferència descriu el canvi entre dues seqüències. Encara no es pot estimar la variabilitat habitual.")
        if not usable(entry):
            notices.insert(0,"Patró pendent o exclòs. Valors de diagnòstic.")
        if any(notices):
            msg=label("  ".join(filter(None,notices)))
            msg.setStyleSheet("background:#fff0d9;color:#804710;padding:8px")
            box.addWidget(msg)
        rows=[]
        for k,name,n in zip(KEYS,LABELS,DIGITS):
            v=(p or {}).get(k)
            mid,lo,hi,count=result["stats"].get(k,(None,None,None,0))
            delta="—"
            if number(v) and number(mid):
                if k=="recovery":
                    delta=fmt(v-mid,1)+" p. p."
                elif k=="retention":
                    delta=fmt((v-mid)*60,1)+" s"
                elif mid:
                    delta=fmt((v/mid-1)*100,1)+" %"
                if v>mid and delta!="—":
                    delta="+"+delta
            rows.append([name,fmt(v,n),fmt(mid,n),fmt(lo,n)+" – "+fmt(hi,n) if count>1 else "—",delta,str(count)])
        self.metrics=table(["Indicador","Actual","Referència" if len(result["rows"])==1 else "Mediana","Mín. – màx.","Diferència","N seq."],rows,True)
        self.metrics.setMinimumHeight(246)
        box.addWidget(self.metrics)
        message=("Fons mesurat de 6 a 4 min abans del màxim DOC." if entry["mode"]=="COLUMN" else
                 "Fons mesurat al flanc previ de la integració BP.")
        box.addWidget(label(message+" Amplada a mitja altura."+(" Diferència respecte de la mediana." if len(result["rows"])>1 else "")))
        box.addWidget(label(result["curve_note"]))
        self.records=[]
        for key in ("rows","other"):
            for r in result[key]:
                self.records.append([r["seq"]+(" *" if r.get("study") else ""),r["date"],fmt(r["ppm"],2),
                                     *[fmt(r.get(k),n) for k,n in zip(KEYS,DIGITS)]])
        if self.records:
            box.addWidget(label("Seqüències anteriors    ·    Només es comparen patrons de la mateixa concentració."))
            self.sources=table(["Seqüència","Data","ppm C",*SHORT],self.records)
            for i in range(len(result["rows"])):
                self.sources.item(i,0).setForeground(QColor("#00796c"))
            self.sources.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeToContents)
            box.addWidget(self.sources,1)
        else:
            box.addStretch()
        foot=QHBoxLayout()
        foot.addWidget(label("* Estudi sobre còpies. Altres nivells només com a context. Sense interpolació ni canvis de calibració."),1)
        close=QPushButton("Tancar")
        close.clicked.connect(self.accept)
        foot.addWidget(close)
        box.addLayout(foot)


class HistoryBar(QWidget):
    def __init__(self,parent):
        super().__init__(parent)
        line=QHBoxLayout(self)
        line.setContentsMargins(0,0,0,0)
        self.note=label("")
        line.addWidget(self.note,1)
        self.button=QPushButton("Compara amb l’històric")
        self.button.setStyleSheet("QPushButton{background:#086f66;color:white;padding:8px 14px;border-radius:5px;font-weight:bold}")
        self.button.clicked.connect(self.open_detail)
        line.addWidget(self.button)
        self.hide()

    def update_row(self,entry,result):
        self.entry,self.result=entry,result
        n=len(result["rows"])
        text=result["reason"] or ("1 seqüència anterior comparable" if n==1 else f"{n} seqüències anteriors comparables")
        current=(result["current"] or {}).get("ratio")
        mid=result["stats"].get("ratio",(None,))[0]
        if number(current):
            text+="   ·   DOC/A254 "+fmt(current)
            if number(mid):
                text+=("   ·   Referència " if n==1 else "   ·   Mediana ")+fmt(mid)
        self.note.setText(text)

    def open_detail(self):
        dlg=HistoryDialog(self,self.entry,self.result)
        dlg.exec()
        dlg.deleteLater()
