"""Planificació local de recàrregues. Sense escriptures ni connexió a l'equip."""
from PySide6.QtCore import QDateTime, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QApplication,QComboBox,QDateTimeEdit,QDialog,
    QGridLayout,QHBoxLayout,QHeaderView,QLabel,QCheckBox,QPushButton,
    QSpinBox,QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget)
from hpsec_config import get_config, get_toc_timeout_sec, get_toc_cycle_min
from hpsec_planner import sequence_plan, injection_names


def clock(seconds):
    sign="−" if seconds<0 else ""
    return f"{sign}{abs(seconds)//60:02d}:{abs(seconds)%60:02d}"


def seconds(text):
    text=text.strip().replace(",",".")
    if ":" not in text:
        return round(float(text)*60)
    m,s=map(int,text.split(":"))
    if m<0 or not 0<=s<60:
        raise ValueError("Format mm:ss incorrecte")
    return m*60+s


class SequencePlanner(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle("HPSEC · Planificador de seqüències")
        self.resize(1100,735)
        cfg=self.cfg=get_config().get("planner")
        self.setStyleSheet("""
            QDialog {background:#f3f6f7}
            QLabel {color:#183847}
            QLabel#headline {font-size:19px;font-weight:bold}
            QTableWidget {background-color:white;color:#163143;border:1px solid #cad7db}
            QPushButton {padding:6px 12px}
            QPushButton#main {background:#006b61;border-radius:4px;color:white;font-weight:bold}
            QPushButton#main:disabled {background:#74878a}
            """)
        root=QVBoxLayout(self)
        root.setContentsMargins(18,14,18,14)
        title=QLabel("Planificar les recàrregues del TOC")
        title.setObjectName("headline")
        root.addWidget(title)
        tip=QLabel("Simulació local · No modifica la seqüència ni programa l’equip. Comprova la dosi, els rellotges i el mètode abans de començar.")
        tip.setWordWrap(True)
        root.addWidget(tip)
        basic=QHBoxLayout()
        root.addLayout(basic)
        self.count=QSpinBox()
        self.count.setRange(1,cfg["max_lines"])
        basic.addWidget(QLabel("Nombre de mostres"))
        basic.addWidget(self.count)
        self.advanced=QPushButton("Ajustos")
        self.advanced.setCheckable(True)
        self.template=QLabel()
        self.template.setWordWrap(True)
        root.addWidget(self.template)
        panel=QWidget()
        panel.hide()
        self.advanced.toggled.connect(panel.setVisible)
        root.addWidget(panel)
        grid=QGridLayout(panel)
        now=QDateTime.currentDateTime()
        now=now.addMSecs(-now.time().msec())
        def field(i,text,widget):
            if i in (0,3):
                basic.addWidget(QLabel(text))
                basic.addWidget(widget)
                return widget
            r,c=divmod(i-1 if i<3 else i-2,3)
            grid.addWidget(QLabel(text),r,2*c)
            grid.addWidget(widget,r,2*c+1)
            return widget
        def number(i,text,value,low,high):
            x=QSpinBox()
            x.setRange(low,high)
            x.setValue(value)
            x.setSuffix(" s")
            return field(i,text,x)
        def date(i,text):
            x=QDateTimeEdit(now)
            x.setCalendarPopup(True)
            x.setDisplayFormat("dd/MM/yyyy HH:mm:ss")
            return field(i,text,x)
        self.mode=field(0,"Mètode",QComboBox())
        self.mode.addItems(["COLUMN","BP"])
        self.kind=field(1,"Referència TOC",QComboBox())
        self.kind.addItems(["Primera fila TOC · recent","Inici d’una recàrrega"])
        self.anchor=date(2,"Hora TOC observada")
        self.start=date(3,"Primera injecció HPLC")
        self.offset=number(4,"Δ TOC − HPLC (s)",0,-cfg["max_offset_s"],cfg["max_offset_s"])
        self.lag=number(5,"Retard fins al DOC (s)",0,0,cfg["max_offset_s"])
        self.period=number(6,"Cicle entre inicis",round(get_toc_cycle_min()*60),cfg["min_period_s"],cfg["max_period_s"])
        self.first=number(7,"Fins a la primera",cfg["first_s"],0,cfg["max_period_s"])
        self.duration=number(8,"Durada de recàrrega",round(get_toc_timeout_sec()),1,cfg["max_period_s"])
        for i,k,label in [(9,"before_s","Marge previ"),(10,"after_s","Marge posterior"),(11,"uncertainty_s","Incertesa addicional ±")]:
            setattr(self,k,number(i,label,cfg[k],0,cfg["max_margin_s"]))
        hint=QLabel("Δ = hora TOC menys hora HPLC al mateix instant. El retard físic no inclou el desfasament dels rellotges. Si ja uses finestres referides al detector, deixa el retard a zero.")
        hint.setWordWrap(True)
        grid.addWidget(hint,5,0,1,6)
        basic.addWidget(self.advanced)
        self.controls=QCheckBox("Incloure controls")
        self.dupes=QCheckBox("Mostres per duplicat")
        for j,w in enumerate((self.controls,self.dupes)):
            w.setChecked(True)
            grid.addWidget(w,3,2+j*2,1,2)
            w.toggled.connect(self.invalidate)
        row=QHBoxLayout()
        grid.addLayout(row,4,0,1,6)
        row.addWidget(QLabel("Interval HPLC (mm:ss)"))
        from PySide6.QtWidgets import QLineEdit
        self.step=QLineEdit()
        self.left=QLineEdit()
        self.right=QLineEdit()
        row.addWidget(self.step)
        row.addWidget(QLabel("Zona sensible (mm:ss)"))
        row.addWidget(self.left)
        row.addWidget(QLabel("a"))
        row.addWidget(self.right)
        buttons=QHBoxLayout()
        root.addLayout(buttons)
        self.run=QPushButton("Simular")
        self.run.setObjectName("main")
        self.move=QPushButton("Provar l’hora proposada")
        self.copy=QPushButton("Copiar pla")
        for button in (self.run,self.move,self.copy):
            buttons.addWidget(button)
        self.insert=QCheckBox("Proposar blancs MQ")
        self.insert.setChecked(True)
        self.insert.toggled.connect(self.calculate)
        buttons.addWidget(self.insert)
        buttons.addStretch()
        self.end=QLabel()
        buttons.addWidget(self.end)
        self.summary=QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.table=QTableWidget(0,6)
        self.table.setHorizontalHeaderLabels(["Injecció","Inici HPLC","Zona sensible","Inici recàrrega TOC","Tram amb marges¹","Resultat"])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        root.addWidget(self.table,1)
        footer=QLabel("¹ Temps dins la injecció en mm:ss. S’inclouen els marges i la incertesa. El càlcul explora un cicle d’espera sense canviar l’ordre ni les durades. Cap previsió garanteix l’absència d’incidències.")
        footer.setWordWrap(True)
        root.addWidget(footer)
        self.run.clicked.connect(self.calculate)
        self.move.clicked.connect(self.apply_wait)
        self.copy.clicked.connect(self.copy_plan)
        self.mode.currentTextChanged.connect(self.defaults)
        self.kind.currentIndexChanged.connect(lambda i:self.first.setEnabled(i==0))
        for widget in self.findChildren(QSpinBox):
            widget.valueChanged.connect(self.invalidate)
        for widget in (self.anchor,self.start):
            widget.dateTimeChanged.connect(self.invalidate)
        for widget in (self.step,self.left,self.right):
            widget.textChanged.connect(self.invalidate)
        self.kind.currentIndexChanged.connect(self.invalidate)
        self.defaults()
        self.run.setDefault(True)
        self.count.valueChanged.connect(self.calculate)
        self.mode.currentTextChanged.connect(self.calculate)
        self.calculate()
        self.count.setFocus()
        self.count.selectAll()

    def defaults(self):
        self.insert.setVisible(self.mode.currentText()=="BP")
        params=self.cfg[self.mode.currentText()]
        self.step.setText(clock(params["interval_s"]))
        self.left.setText(clock(round(params["zone_min"][0]*60)))
        self.right.setText(clock(round(params["zone_min"][1]*60)))

    def invalidate(self):
        self.result=None
        self.table.setRowCount(0)
        self.summary.setText("Confirma les hores i els paràmetres de treball. Els valors inicials són orientatius.")
        self.end.clear()
        self.copy.setEnabled(False)
        self.move.setEnabled(False)
        self.template.clear()

    def lines(self):
        names=injection_names(self.count.value(),self.mode.currentText(),
                              self.controls.isChecked(),self.dupes.isChecked())
        params=[seconds(x.text()) for x in (self.step,self.left,self.right)]
        return [(name,*params) for name in names]

    def calculate(self):
        self.invalidate()
        startup=self.kind.currentIndex()==0
        self.initial=self.start.dateTime()
        self.zero=self.initial.addSecs(self.offset.value()+self.lag.value())
        first=self.zero.secsTo(self.anchor.dateTime())+(self.first.value() if startup else 0)
        try:
            if self.initial.addSecs(self.offset.value())<self.anchor.dateTime():
                raise ValueError("La referència observada ha de ser anterior a la injecció en el mateix rellotge.")
            result=sequence_plan(self.lines(),first,self.period.value(),self.duration.value(),
                        self.before_s.value(),self.after_s.value(),self.uncertainty_s.value(),startup=startup,
                        insert_blanks=self.mode.currentText()=='BP' and self.insert.isChecked())
        except (ValueError,OverflowError) as e:
            self.summary.setText("Revisa les dades · "+str(e))
            return
        self.result=result
        controls="Sense controls"
        if self.controls.isChecked():
            end="NaOH + 2 MQ2" if self.mode.currentText()=="COLUMN" else "2 MQ2"
            controls=f"Inici amb 2 MQ + 2 KHP2 + 2 MQ1 · Final amb {end}"
        reps="per duplicat" if self.dupes.isChecked() else "simples"
        self.template.setText(f"{self.count.value()} mostres {reps} · {len(result['rows'])} injeccions en total. {controls} · Interval {self.step.text()} (mm:ss)")

        self.table.setRowCount(len(result["rows"]))
        fmt="dd/MM HH:mm:ss"
        pre=self.before_s.value()+self.uncertainty_s.value()
        post=self.duration.value()+self.after_s.value()+self.uncertainty_s.value()
        for i,r in enumerate(result["rows"]):
            s=r["start"]
            events=r["events"]
            times="\n".join(self.zero.addSecs(t).toString(fmt) for t in events)
            spans="\n".join(clock(max(0,t-s-pre))+" – "+clock(min(r["step"],t-s+post)) for t in events)
            cells=[r["name"],self.initial.addSecs(s).toString(fmt)," – ".join(map(clock,r["zone"])),
                   times or "—",spans or "—","Revisar" if r["collisions"] else "Fora de zona" if events else "Sense recàrrega"]
            extra=r["name"]=="MQ extra"
            if extra:
                cells[2]="—"
                cells[-1]="Inserir blanc"
            for j,value in enumerate(cells):
                cell=QTableWidgetItem(value)
                if extra:
                    cell.setBackground(QColor("#c9f0e8"))
                    cell.setForeground(QColor("#005950"))
                elif r["collisions"]:
                    cell.setBackground(QColor("#ffe6d6"))
                    cell.setForeground(QColor("#822c09"))
                self.table.setItem(i,j,cell)
        self.table.resizeRowsToContents()
        self.proposed=self.initial.addSecs(result["wait"])
        self.move.setEnabled(result["wait"]>0)
        self.copy.setEnabled(True)
        self.end.setText("Final HPLC · "+self.initial.addSecs(result["end"]).toString(fmt))
        status=f"Mostres i KHP en risc · {result['initial_risks']} → {result['risks']} injeccions. "
        if result["blanks"]:
            positions=[f"{i} (abans de {name})" for i,name in result["blanks"]]
            status+=f"Inserir {len(positions)} blancs MQ a les posicions "+", ".join(positions[:4])
            if len(positions)>4:
                status+="… Vegeu les files «Inserir blanc»"
            status+=". "
            if any(name.endswith("R2") for i,name in result["blanks"]):
                status+="Atenció, se separen rèpliques. "
        if not result["feasible"]:
            status+="No hi ha solució dins del límit d’injeccions. Es mostra el pla original. "
        if result["wait"] or result["best_risks"]:
            status+=f"Sense blancs extra, millor inici {self.proposed.toString(fmt)} amb {result['best_risks']} en risc. "
        if any(r["collisions"] and r["name"]!="MQ extra" and
               not r["name"].startswith(("Mostra ", "KHP")) for r in result["rows"]):
            status+="Revisa els controls en taronja. "
        if self.lag.value()==0:
            status+=" Retard físic a zero. Verifica la referència de les zones."
        status+=f" Referència TOC · {self.kind.currentText()} {self.anchor.text()}."
        self.summary.setText(status)

    def apply_wait(self):
        if self.result:
            self.start.setDateTime(self.proposed)
            self.calculate()

    def copy_plan(self):
        if not self.result:
            return
        meta=[self.mode.currentText(),self.kind.currentText(),self.anchor.text(),
              "Inici HPLC "+self.start.text(),self.end.text(),self.summary.text()]
        for key in ("offset","lag","period","first","duration","before_s","after_s","uncertainty_s"):
            w=getattr(self,key)
            if w.isEnabled():
                meta.append(key+"="+w.text())
        rows=[[self.table.horizontalHeaderItem(i).text() for i in range(self.table.columnCount())]]
        for j,r in enumerate(self.result["rows"]):
            rows.append([self.table.item(j,i).text().replace("\n"," | ") for i in range(self.table.columnCount())])
        for i,row in enumerate(rows):
            row.insert(0,str(i) if i else "Posició")
        rows[0].append("Interval mm:ss")
        for r,v in zip(rows[1:],self.result["rows"]):
            r.append(clock(v["step"]))
        QApplication.clipboard().setText("\n".join(meta+["\t".join(row) for row in rows]))
