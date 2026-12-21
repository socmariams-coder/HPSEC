"""Elements visuals compartits i navegació de la Suite."""
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QWidget, QFrame, QHBoxLayout, QVBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSizePolicy)

GREEN = "#08776e"
INK = "#143448"
MUTED = "#536b7d"
COLORS = {"Preparada":GREEN, "Revisar":"#985408", "Bloquejada":"#ad3447",
          "Actualitzar":"#5352a2", "Quantificada":"#14608a"}

PATHS = {
 "queue":"M8 5h13M8 12h13M8 19h13M3 5h.3M3 12h.3M3 19h.3",
 "archive":"M3 4h18v16H3z M3 9h18M3 14h18M9 4v16",
 "chart":"M2 19h20M2 16h4c3 0 2-12 5-12s2 12 5 12l2-6 2 6h2",
 "dots":"M4 20V4m0 16h16M8 14l3-4 3 2 6-8M8 10h.2M15 7h.2M19 11h.2",
 "export":"M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6",
 "plan":"M4 5h16v16H4zM4 10h16M8 3v4m8-4v4M8 14h2m4 0h2m-8 3h2",
 "tools":"M4 6h6m4 0h6M4 12h11m4 0h1M4 18h2m4 0h10M10 4v4m5 2v4m-9 2v4",
 "lab":"M8 3h8m-6 0v7L4 20h16l-6-10V3M8 14h8",
 "refresh":"M20 5v6h-6M4 19v-6h6M20 11a8 8 0 0 0-15-3m-1 5a8 8 0 0 0 15 3",
 "open":"M3 19V5h7l3 3h8v3H6l-3 8h16l3-8",
 "repair":"M15 4a5 5 0 0 0-6 6l-6 7 4 4 7-7a5 5 0 0 0 6-6l-4 3-3-3z",
 "next":"M4 12h16m-6-6 6 6-6 6",
 "back":"M20 12H4m6-6-6 6 6 6",
 "check":"M5 12l4 4L19 6",
 "filter":"M3 5h18l-7 8v6l-4 2v-8z",
 "mark":"M1 17h4c3 0 3-13 6-13s2 13 5 13l2-6 2 6h3",
}


def icon(key, color=INK, size=18):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{PATHS[key]}" stroke="{color}" stroke-width="1.85" fill="none" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pix=QPixmap(size*2,size*2)
    pix.fill(Qt.transparent)
    painter=QPainter(pix)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def text(value="", role="", wrap=False):
    w=QLabel(value)
    w.setTextFormat(Qt.PlainText)
    w.setWordWrap(wrap)
    w.setObjectName(role)
    w.setSizePolicy(QSizePolicy.Preferred,QSizePolicy.Preferred)
    return w


def button(label, fn, role="quiet", glyph=None):
    b=QPushButton(label)
    b.setObjectName(role)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(fn)
    if role!="nav":
        b.setMinimumHeight(16)
    if glyph:
        b.setIcon(icon(glyph, "#ffffff" if role=="primary" else GREEN))
    return b


def row(parent=None, gap=8):
    layout=QHBoxLayout(parent)
    layout.setContentsMargins(0,0,0,0)
    layout.setSpacing(gap)
    return layout


def card(padding=16, gap=8):
    w=QFrame()
    w.setObjectName("surface")
    lay=QVBoxLayout(w)
    lay.setContentsMargins(padding,padding,padding,padding)
    lay.setSpacing(gap)
    return w,lay


def scroll(widget):
    s=QScrollArea()
    s.setWidgetResizable(True)
    s.setFrameShape(QFrame.NoFrame)
    s.setWidget(widget)
    return s


from pathlib import Path

STYLE="""
QWidget#studio, QWidget#desk, QWidget#reading {background:#f1f5f7;}
QWidget#desk QLabel, QWidget#reading QLabel, QFrame#surface QLabel, QFrame#rail QLabel {
 background:transparent; color:#15374a; font-size:13px;
}
QFrame#surface {border:1px solid #dce5e9;border-radius:10px;background:white;}

QFrame#rail {background:#102e41;border:none;}
QFrame#rail QLabel#brand {color:white;font-size:21px;font-weight:700;letter-spacing:1px;}
QFrame#rail QLabel#section {color:#90afbc;font-size:10px;font-weight:bold;letter-spacing:1px;padding-left:9px;}
QFrame#rail QPushButton {border:none;color:#dae9ee;background:transparent;text-align:left;
 border-radius:6px;padding:10px 9px;font-size:13px; font-weight:500;}
QFrame#rail QPushButton:hover {background:#20495c;}
QFrame#rail QPushButton:checked {background:#146963;color:white;font-weight:600;}
QFrame#rail QPushButton:disabled {color:#9db7c7;background:transparent;}
QFrame#rail QLabel#unit {color:#aac2cd;font-size:11px;padding-left:8px;}
QWidget#desk QLabel#heading, QWidget#reading QLabel#heading {font-size:23px;font-weight:700;color:#102e41;}
QFrame#surface QLabel#number {font-size:25px;font-weight:bold;color:#102e41;}
QFrame#surface QLabel#sub, QWidget#desk QLabel#sub, QWidget#reading QLabel#sub {color:#516c7c;font-size:12px;}
QFrame#surface QLabel#title, QWidget#desk QLabel#title, QWidget#reading QLabel#title {font-size:16px;font-weight:600;}
QFrame#surface QLabel#section, QWidget#desk QLabel#section, QWidget#reading QLabel#section {
 color:#376776; font-weight:600; font-size:11px;letter-spacing:.7px;}
QPushButton#primary, QPushButton#quiet, QPushButton#link {
 background:white;color:#185560;border:1px solid #cbdbe1;border-radius:6px;
 font-size:13px;font-weight:600;padding:7px 11px;}
QPushButton#primary {background:#08776e;color:white;border:1px solid #08776e;}
QPushButton#link {border:none;background:transparent;padding:5px;color:#096e68;}
QPushButton#quiet:hover, QPushButton#link:hover, QPushButton#quiet:checked {background:#dff3ef;}
QPushButton#primary:hover {background:#056059;}
QPushButton#quiet:disabled, QPushButton#primary:disabled, QPushButton#link:disabled {background:#edf1f4;color:#728492;border:1px solid #dce5ea;}
QPushButton:focus, QComboBox:focus, QLineEdit:focus {border:2px solid #24a395;}
QWidget#desk QLineEdit, QWidget#desk QComboBox, QWidget#reading QComboBox, QWidget#reading QLineEdit {
 background:white;color:#15374a; border:1px solid #d0dde4;border-radius:6px; padding:6px 9px;font-size:13px;}

QWidget#desk QTableWidget, QWidget#reading QTableWidget {background:white;border:none;gridline-color:#eef2f4;
 alternate-background-color:#f8fafc;color:#163649;selection-background-color:#d6f1ec;selection-color:#104d4a;font-size:13px;outline:none;}
QWidget#desk QTableWidget::item, QWidget#reading QTableWidget::item {border-bottom:1px solid #edf2f5;padding:3px 4px;}
QWidget#desk QTableWidget::item:selected, QWidget#reading QTableWidget::item:selected {background:#d6f1ec;color:#104d4a;}
QWidget#desk QHeaderView::section, QWidget#reading QHeaderView::section {
 background:#e9f0f3;color:#375667;border:0;text-align:left;padding:8px 5px;font-weight:600;font-size:12px;}
QSplitter::handle {background:transparent;}
QTabWidget::pane {border:0;background:#f1f5f7;}
QTabBar::tab {padding:9px 14px;background:#edf3f5;border:0;border-bottom:3px solid transparent;color:#4b6172;font-weight:600;}
QTabBar::tab:selected {background:white;color:#096d65;border-bottom:3px solid #098377;}
QTabBar::tab:hover:!selected {background:#dcf0eb;}
QHeaderView::section {background:#e6eef1;color:#294a5d;border:none;border-right:1px solid #d6e2e7;padding:6px;}
QScrollBar:vertical {width:12px;background:#f0f4f6;}
QScrollBar::handle:vertical {background:#afc3cd;min-height:26px;border-radius:5px;}
QTabWidget#stagePages QComboBox::down-arrow, QWidget#desk QComboBox::down-arrow, QWidget#reading QComboBox::down-arrow {
 image:url("__CHEVRON__");width:12px;height:8px;
}
QTabWidget#stagePages::pane {background:#f1f5f7;border:none;}
QTabWidget#stagePages QTableWidget {background:white;color:#163649;alternate-background-color:#f6fafb;
 selection-background-color:#d6f1ec;selection-color:#104d4a;gridline-color:#e4edf0;border:1px solid #dce5e9;}
QTabWidget#stagePages QGroupBox {background:white;border:1px solid #dce5e9;border-radius:6px;margin-top:12px;padding-top:8px;}
QTabWidget#stagePages QGroupBox::title {subcontrol-origin:margin;left:8px;color:#234d63;}
QWidget#stageBar {background:#fff;border-bottom:1px solid #d5e4e9;}
QWidget#stageBar QTabBar::tab {padding:10px 6px;font-size:13px;font-weight:600;background:#edf3f5;color:#345566;border:0;border-bottom:3px solid #dae7ec;}
QWidget#stageBar QTabBar::tab:hover {background:#e2f2ef;}
QWidget#stageBar QTabBar::tab:selected {background:#d9f3ee;color:#075e57;border-bottom:3px solid #08776e;}
QWidget#stageBar QLabel {color:#456176;font-size:12px;background:transparent;}
QStatusBar {background:#e5edf1;color:#385364;}
""".replace("__CHEVRON__",Path(__file__).with_name("chevron.svg").as_posix())


class Rail(QFrame):
    def __init__(self,window):
        super().__init__()
        self.setObjectName("rail")
        self.window=window
        self.links={}
        self.captions=[]
        lay=QVBoxLayout(self)
        lay.setContentsMargins(11,18,11,14)
        lay.setSpacing(4)
        line=row()
        mark=text()
        mark.setPixmap(icon("mark","#68ded0",34).pixmap(34,34))
        line.addWidget(mark)
        brand=text("HPSEC","brand")
        self.captions.append(brand)
        line.addWidget(brand,1)
        lay.addLayout(line)

        def section(name):
            lay.addSpacing(15)
            label=text(name,"section")
            self.captions.append(label)
            lay.addWidget(label)
        def add(key,name,glyph,fn):
            b=button("  "+name,fn,"nav")
            b.setFixedHeight(39)
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
            b.setIcon(icon(glyph,"#bce3e2",18))
            b.setAccessibleName(name)
            b.setToolTip(name)
            b.setCheckable(key not in ("plan","open"))
            self.links[key]=b
            lay.addWidget(b)
        section("TREBALL")
        add("home","Cua de treball","queue",window.show_dashboard)
        add("active","Seqüència","chart",window._show_wizard)
        add("archive","Inventari","archive",window.show_inventory)
        add("plan","Planificar","plan",window._plan_sequence)
        section("DADES")
        for idx,name,glyph in [(2,"Mostres","lab"),(3,"QC i KHP","dots"),(4,"Calibracions","chart")]:
            add(idx,name,glyph,lambda checked=False,i=idx:window.tab_widget.setCurrentIndex(i))
        section("SISTEMA")
        for idx,name,glyph in [(5,"Manteniment","repair"),(6,"Configuració","tools")]:
            add(idx,name,glyph,lambda checked=False,i=idx:window.tab_widget.setCurrentIndex(i))
        lay.addStretch()
        add("open","Obrir carpeta","open",window._open_sequence)
        foot=text("LEQUIA   ·   UdG\nCòpia de treball","unit")
        self.captions.append(foot)
        lay.addWidget(foot)
        self.compact(False)

    def compact(self,small):
        self.setFixedWidth(62 if small else 176)
        for label in self.captions:
            label.setVisible(not small)
        for b in self.links.values():
            b.setText("" if small else "  "+b.accessibleName())

    def sync(self,*_):
        w=self.window
        key=w.tab_widget.currentIndex() or ("home","active","archive")[w._process_stack.currentIndex()]
        for i,b in self.links.items():
            b.setChecked(i==key)
        self.links["active"].setEnabled(bool(w.seq_path))
        self.links["active"].setToolTip(w.seq_path or "Selecciona una seqüència a la cua")
        self.compact(w.width()<1280 or (w.width()<1400 and key!="home"))

