"""
HPSEC Suite — Estil compartit de gràfics (matplotlib)
=====================================================

Font única per a l'aspecte de TOTS els gràfics de la Suite: tipografia, mides,
fons i, sobretot, la PALETA DE SENYALS (un color fix per senyal a totes les
pantalles). Abans cada panell estilitzava pel seu compte i el mateix senyal
sortia de colors diferents segons la pantalla (p.ex. Direct blau #2563EB a
Analitzar però #1565C0 a Calibrar).

Ús:
    from gui.styles.charts import (CHART_FONT, CHART_BG, SIGNAL_COLORS,
                                    REPLICA_COLORS, style_ax, style_figure)
    ax.plot(t, y_doc, color=SIGNAL_COLORS["DOC"], ...)
    style_ax(ax)         # despine + tipografia + mida de ticks
    style_figure(fig)    # fons coherent
"""

# Tipografia i mides (coherents amb el tema QSS: Segoe UI)
CHART_FONT = "Segoe UI"
CHART_BG = "#FAFAFA"          # fons de figura/àrea de dibuix
CHART_TICK_SIZE = 7           # mida dels números dels eixos
CHART_LABEL_SIZE = 8          # mida de títols d'eix
CHART_TITLE_SIZE = 9          # mida del títol del gràfic
CHART_LEGEND_SIZE = 7

# PALETA DE SENYALS — un color canònic per senyal, igual a tota la Suite.
SIGNAL_COLORS = {
    "DOC": "#2563EB",         # DOC Direct — blau (= primary del tema)
    "Direct": "#2563EB",      # àlies
    "UIB": "#2E7D32",         # UIB — verd fosc
    "254": "#E67E22",         # DAD 254 nm — taronja
    "DAD": "#E67E22",         # àlies
    "KHP": "#7C3AED",         # patró KHP — lila
    "net": "#334155",         # senyal net genèric — grafit
    "baseline": "#94A3B8",    # línia de base — gris
    "repair": "#E74C3C",      # tram reparat — vermell
}

# Colors per comparar rèpliques (R1 vs R2) — NO són colors de senyal.
REPLICA_COLORS = ["#2563EB", "#A23B72"]   # blau / magenta

# Colors d'estat per a texts/anotacions dins el gràfic (coherents amb el tema).
STATUS_COLORS = {
    "ok": "#22C55E",
    "warn": "#F59E0B",
    "bad": "#EF4444",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
}


def style_ax(ax, grid=False):
    """Aplica l'estil estàndard a un eix: treu spines superior/dreta, fixa la
    mida dels ticks i la família tipogràfica de títol i etiquetes."""
    try:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    except Exception:
        pass
    ax.tick_params(axis='both', labelsize=CHART_TICK_SIZE)
    for item in (ax.title, ax.xaxis.label, ax.yaxis.label):
        try:
            item.set_fontfamily(CHART_FONT)
        except Exception:
            pass
    if grid:
        ax.grid(True, color=STATUS_COLORS["grid"], linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
    return ax


def style_figure(fig):
    """Fons coherent per a la figura."""
    try:
        fig.set_facecolor(CHART_BG)
    except Exception:
        pass
    return fig


def signal_color(name, default="#334155"):
    """Color canònic d'un senyal pel seu nom (DOC/UIB/254/…)."""
    return SIGNAL_COLORS.get(name, default)
