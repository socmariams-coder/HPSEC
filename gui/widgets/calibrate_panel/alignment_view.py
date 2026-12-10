"""Vistes del continu d'alineació DOC / DAD 254 / UIB (pas Verificar).

Funcions pures sobre una matplotlib Figure (sense Qt), perquè es puguin provar
offscreen. Dades d'entrada: el `cache` que munta CalibratePanel a partir de
`imported['bp_alignment']` (hpsec_import.build_bp_continuous_dad254).

Convencions de temps:
- `t_toc` és temps de rellotge del Sievers (min des del primer registre, t0_clock).
- `t_hplc` de cada injecció és en el mateix rellotge.
- El DOC es dibuixa desplaçat a l'eix HPLC restant `doc_display_shift` (delay del
  bloc si n'hi ha de mesurat; si no, el de la seqüència) + offset manual.
"""
from datetime import datetime, timedelta

import numpy as np

COL_DOC = '#1D4ED8'
COL_DAD = '#15803D'
COL_UIB = '#8E44AD'
COL_KHP = '#E74C3C'
COL_WIN = '#F59E0B'

_NON_SAMPLE_WORDS = ('parada', 'naoh', 'stop', 'purga', 'purge')


# ---------------------------------------------------------------- helpers

def is_khp(inj):
    return 'khp' in str(inj.get('name', '')).lower()


def counts_for_scale(inj):
    """Injeccions que entren al càlcul de l'escala Y: mostres i patrons.
    Fora: controls (MQ/NaOH/blancs), línies sense mostra (PARADA) i paraules
    de servei. Així un pic enorme d'una PARADA no aplasta la resta."""
    if inj.get('is_control'):
        return False
    if inj.get('is_sample_line') is False:
        return False
    name = str(inj.get('name', '')).lower()
    return not any(w in name for w in _NON_SAMPLE_WORDS)


def compute_shift(cache, offset):
    """Array de desplaçament del DOC (mateixa font que el gràfic: doc_display_shift)."""
    from hpsec_import import doc_display_shift
    t_toc = cache['t_toc']
    if len(t_toc) == 0:
        return np.array([])
    al = {'toc_continuous': {'t': t_toc}, 'toc_timeouts': cache.get('toc_timeouts', []),
          'delay_blocks': cache.get('delay_blocks', []),
          'delay_sequence': cache.get('delay_sequence')}
    return np.asarray(doc_display_shift(al, offset), float)


def shift_at(cache, shift, t_clock):
    """Desplaçament aplicat al DOC a l'instant de rellotge t_clock."""
    t_toc = cache['t_toc']
    if len(t_toc) == 0 or t_clock is None:
        return None
    k = int(np.clip(np.searchsorted(t_toc, t_clock), 0, len(t_toc) - 1))
    return float(shift[k])


def injection_end(inj_list, i, cadence):
    return inj_list[i + 1]['t_hplc'] if i + 1 < len(inj_list) else inj_list[i]['t_hplc'] + cadence


def doc_window_clock(cache, inj):
    """(inici, fi) en rellotge de les files 2-TOC assignades a la injecció, o None."""
    rows = inj.get('doc_rows')
    t_toc = cache['t_toc']
    if not rows or len(t_toc) == 0:
        return None
    a = int(np.clip(rows[0] - 8, 0, len(t_toc) - 1))
    b = int(np.clip(rows[1] - 8, 0, len(t_toc) - 1))
    return float(t_toc[a]), float(t_toc[b])


def delay_source_text(cache, offset=0.0):
    """Text del delay aplicat i d'on surt (títol del gràfic)."""
    d = cache.get('delay_sequence')
    src = cache.get('delay_sequence_source') or 'desconegut'
    blocks = cache.get('delay_blocks') or []
    txt = f"DOC desplaçat {d:.2f} min ({src})" if d is not None else "DOC sense delay"
    if len(blocks) > 1:
        rng = [b['delay_median'] for b in blocks]
        txt += f"; per bloc entre timeouts {min(rng):.2f}–{max(rng):.2f}"
    exp = cache.get('delay_expected')
    if exp is not None:
        txt += f" | esperat {exp:.2f} ({cache.get('delay_expected_source') or '?'})"
    if abs(offset or 0) >= 0.05:
        txt += f" | offset manual {offset:+.1f}"
    return txt


def khp_rows(cache, offset=0.0):
    """Una fila per rèplica de KHP: pic 254, pic DOC (amb el delay aplicat),
    diferència i delay mesurat. Temps en min des de la injecció."""
    shift = compute_shift(cache, offset)
    rows = []
    for inj in cache['per_injection']:
        if not is_khp(inj):
            continue
        t254 = inj.get('t_dad_peak_rel')
        tpk = inj.get('t_toc_peak')
        tdoc = None
        if tpk is not None and len(shift):
            tdoc = tpk - shift_at(cache, shift, tpk) - inj['t_hplc']
        rows.append({
            'name': inj.get('sample') or inj.get('name'),
            'rep': inj.get('replica') or inj.get('rep'),
            'line': inj.get('line'),
            't254': t254,
            'tdoc': tdoc,
            'diff': (tdoc - t254) if (tdoc is not None and t254 is not None) else None,
            'delay_meas': inj.get('delay_real'),
            # Amb el delay esperat (hores/0-INFO) en lloc del mesurat: és la
            # comparació informativa (amb el mesurat, DOC−254 ≈ 0 per construcció).
            'diff_expected': ((inj['delay_real'] - cache['delay_expected'])
                              if (inj.get('delay_real') is not None
                                  and cache.get('delay_expected') is not None) else None),
            'dad_file': inj.get('file'),
            'uib_file': inj.get('uib_file'),
        })
    return rows


def delay_summary(cache):
    """(esperat, font, mesurat_mediana_KHP, n) per a la línia sota la taula."""
    meas = [p['delay_real'] for p in cache['per_injection']
            if is_khp(p) and p.get('delay_real') is not None]
    med = float(np.median(meas)) if meas else None
    return cache.get('delay_expected'), cache.get('delay_expected_source'), med, len(meas)


def _scale_max(t, y, spans):
    """Màxim de y dins els intervals (a, b) donats; None si no n'hi ha."""
    if len(t) == 0 or not spans:
        return None
    m = np.zeros(len(t), bool)
    for a, b in spans:
        m |= (t >= a) & (t <= b)
    vals = y[m & np.isfinite(y)]
    return float(np.nanmax(vals)) if len(vals) else None


def _set_ylim_clipped(ax, ymax, y_all):
    """Escala Y fins ymax*1.1; retorna True si hi ha senyal per sobre (retallat)."""
    if ymax is None or ymax <= 0:
        return False
    fin = y_all[np.isfinite(y_all)]
    ymin = min(0.0, float(np.nanmin(fin))) if len(fin) else 0.0
    ax.set_ylim(ymin, ymax * 1.1)
    return bool(len(fin) and np.nanmax(fin) > ymax * 1.1)


# ---------------------------------------------------------------- continu

def draw_continuous(fig, cache, offset=0.0, integ_limits=None):
    """Continu de tota la seqüència. Eix X: min des de la 1a injecció; eix
    superior: hora real. integ_limits: {(sample, rep): (t0_clock, t1_clock)}."""
    inj_list = cache['per_injection']
    fig.clear()
    if not inj_list:
        return
    integ_limits = integ_limits or {}
    cadence = cache['cadence']
    t_toc, y_toc = cache['t_toc'], cache['y_toc']
    t_dad, y_dad = cache['t_dad'], cache['y_dad']
    t_uib, y_uib = cache.get('t_uib', np.array([])), cache.get('y_uib', np.array([]))

    t_first = inj_list[0]['t_hplc']
    win_start = t_first - 2
    win_end = inj_list[-1]['t_hplc'] + cadence + 10
    X = lambda t: np.asarray(t, float) - t_first  # noqa: E731

    ax = fig.add_subplot(111)
    shift = compute_shift(cache, offset)

    # Intervals (eix HPLC) de les injeccions que compten per a l'escala
    spans = [(inj['t_hplc'], injection_end(inj_list, i, cadence))
             for i, inj in enumerate(inj_list) if counts_for_scale(inj)]

    clipped = {}
    # --- DOC desplaçat
    if len(t_toc):
        ts = t_toc - shift
        yp = np.asarray(y_toc, float).copy()
        brk = np.where(np.diff(shift) != 0)[0] + 1
        if len(brk):
            ts = np.insert(ts, brk, np.nan)
            yp = np.insert(yp, brk, np.nan)
        vis = ~np.isfinite(ts) | ((ts >= win_start) & (ts <= win_end))
        ax.plot(X(ts[vis]), yp[vis], '-', color=COL_DOC, lw=0.6, alpha=0.8)
        clipped['DOC'] = _set_ylim_clipped(ax, _scale_max(ts, yp, spans), yp[vis])
        ax.set_ylabel('DOC (ppb)', color=COL_DOC)
    # --- DAD 254
    if len(t_dad):
        ax2 = ax.twinx()
        m = (t_dad >= win_start) & (t_dad <= win_end)
        ax2.plot(X(t_dad[m]), y_dad[m], '-', color=COL_DAD, lw=0.6, alpha=0.7)
        clipped['DAD'] = _set_ylim_clipped(ax2, _scale_max(t_dad, y_dad, spans), y_dad[m])
        ax2.set_ylabel('DAD 254 (mAU)', color=COL_DAD)
    # --- UIB
    if len(t_uib):
        m = (t_uib >= win_start) & (t_uib <= win_end)
        if m.any():
            ax3 = ax.twinx()
            ax3.plot(X(t_uib[m]), y_uib[m], '-', color=COL_UIB, lw=0.6, alpha=0.6)
            clipped['UIB'] = _set_ylim_clipped(ax3, _scale_max(t_uib, y_uib, spans), y_uib[m])
            ax3.set_ylabel('UIB (DOC inline)', color=COL_UIB, fontsize=7)
            ax3.tick_params(axis='y', labelsize=6, colors=COL_UIB)
            ax3.spines['right'].set_position(('outward', 38))

    # --- Timeouts
    for to in cache.get('toc_timeouts', []):
        if not len(t_toc):
            break
        x = to['t_min'] - shift_at(cache, shift, to['t_min'])
        if win_start <= x <= win_end:
            ax.axvline(x - t_first, color='#E74C3C', ls='--', lw=0.7, alpha=0.5, zorder=5)

    # --- Bandes d'injecció, etiquetes, finestra DOC i límits d'integració
    import matplotlib.transforms as mtrans
    trans = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    has_uib_seq = len(t_uib) > 0
    for i, inj in enumerate(inj_list):
        a, b = inj['t_hplc'], injection_end(inj_list, i, cadence)
        khp = is_khp(inj)
        if inj.get('is_control'):
            color, alpha = '#95A5A6', 0.05
        elif khp:
            color, alpha = COL_KHP, 0.12
        elif inj.get('is_sample_line') is False:
            color, alpha = '#111111', 0.04
        else:
            color, alpha = '#3B82F6', 0.04 if i % 2 else 0.08
        ax.axvspan(a - t_first, b - t_first, color=color, alpha=alpha, zorder=0, lw=0)

        lbl = f"{i + 1}:{str(inj.get('name', '?'))[:10]}"
        if inj.get('is_sample_line') is False:
            lbl += ' (no mostra)'
        missing = []
        if not inj.get('has_dad') and inj.get('is_sample_line', True):
            missing.append('sense DAD')
        if has_uib_seq and not inj.get('uib_file') and inj.get('is_sample_line', True):
            missing.append('sense UIB')
        ax.text((a + b) / 2 - t_first, 0.985, lbl, transform=trans, fontsize=5,
                rotation=90, va='top', ha='center',
                color=COL_KHP if khp else '#333', fontweight='bold' if khp else 'normal')
        if missing:
            ax.text((a + b) / 2 - t_first, 0.30, ' · '.join(missing), transform=trans,
                    fontsize=5, rotation=90, va='bottom', ha='center', color='#B91C1C',
                    bbox=dict(boxstyle='round,pad=0.15', fc='#FEE2E2', ec='none', alpha=0.9))

        # Finestra DOC que la Suite assigna (files 2-TOC), a l'eix HPLC
        w = doc_window_clock(cache, inj)
        if w is not None and len(shift):
            s0 = shift_at(cache, shift, w[0])
            yb = 0.015 if i % 2 == 0 else 0.04   # alternat: finestres contigues no es fonen
            ax.plot([w[0] - s0 - t_first, w[1] - s0 - t_first], [yb, yb],
                    transform=trans, color=COL_WIN, lw=2.2, solid_capstyle='butt', zorder=6)
            for xe in (w[0] - s0 - t_first, w[1] - s0 - t_first):
                ax.plot([xe, xe], [yb - 0.012, yb + 0.012], transform=trans,
                        color=COL_WIN, lw=1.0, zorder=6)
        lim = integ_limits.get((inj.get('sample'), str(inj.get('replica'))))
        if lim is not None and len(shift):
            s0 = shift_at(cache, shift, lim[0])
            for tl in lim:
                ax.axvline(tl - s0 - t_first, color=COL_DOC, ls=':', lw=0.8, alpha=0.9, zorder=6)

    ax.set_xlim(win_start - t_first, win_end - t_first)
    ax.set_xlabel('min des de la 1a injecció')

    # Eix superior: hora real
    t0 = cache.get('t0_clock')
    if t0:
        try:
            base = datetime.fromisoformat(str(t0)) + timedelta(minutes=t_first)
            sec = ax.secondary_xaxis('top')
            from matplotlib.ticker import FuncFormatter
            sec.xaxis.set_major_formatter(FuncFormatter(
                lambda v, _p: (base + timedelta(minutes=float(v))).strftime('%H:%M')))
            sec.tick_params(labelsize=6)
        except (ValueError, TypeError):
            pass

    fig.suptitle(delay_source_text(cache, offset), fontsize=7)
    ax.spines['top'].set_visible(False)
    foot = ("Blau=DOC  Verd=DAD 254  Morat=UIB  ·  barra taronja=finestra DOC assignada  ·  "
            "punts blaus=límits d'integració KHP  ·  eix superior=hora real")
    cl = [k for k, v in clipped.items() if v]
    if cl:
        foot += f"\nEscala calculada sense controls ni PARADA: {', '.join(cl)} retallat per dalt"
    fig.text(0.01, 0.005, foot, fontsize=6, color='#555', va='bottom')
    try:
        fig.tight_layout(rect=(0, 0.06 if cl else 0.035, 1, 0.95))
    except Exception:
        pass


# ---------------------------------------------------------------- per injecció

def _norm(y):
    y = np.asarray(y, float)
    fin = y[np.isfinite(y)]
    if not len(fin):
        return y
    lo, hi = float(np.nanmin(fin)), float(np.nanmax(fin))
    return (y - lo) / (hi - lo) if hi > lo else y * 0


def draw_injections(fig, cache, indices, offset=0.0, integ_limits=None, pre=2.0):
    """Un panell per injecció (índexs de per_injection). Eix X: min des de la
    injecció (0 = injecció), escala lineal. Cada senyal normalitzat al seu
    màxim dins la finestra, per comparar posicions de pic."""
    fig.clear()
    inj_list = cache['per_injection']
    indices = [i for i in indices if 0 <= i < len(inj_list)]
    if not indices:
        return
    integ_limits = integ_limits or {}
    cadence = cache['cadence']
    shift = compute_shift(cache, offset)
    t_toc, y_toc = cache['t_toc'], np.asarray(cache['y_toc'], float)
    t_dad, y_dad = cache['t_dad'], np.asarray(cache['y_dad'], float)
    t_uib, y_uib = cache.get('t_uib', np.array([])), np.asarray(cache.get('y_uib', []), float)

    n = len(indices)
    ncols = 1 if n == 1 else (2 if n <= 4 else 3)
    nrows = int(np.ceil(n / ncols))
    for k, i in enumerate(indices):
        inj = inj_list[i]
        t0 = inj['t_hplc']
        t1 = injection_end(inj_list, i, cadence)
        lo, hi = t0 - pre, t1
        ax = fig.add_subplot(nrows, ncols, k + 1)

        if len(t_toc):
            ts = t_toc - shift
            m = (ts >= lo) & (ts <= hi)
            if m.any():
                ax.plot(ts[m] - t0, _norm(y_toc[m]), '-', color=COL_DOC, lw=1.0, label='DOC')
        if len(t_dad):
            m = (t_dad >= lo) & (t_dad <= hi)
            if m.any():
                ax.plot(t_dad[m] - t0, _norm(y_dad[m]), '-', color=COL_DAD, lw=1.0, label='254')
        if len(t_uib):
            m = (t_uib >= lo) & (t_uib <= hi)
            if m.any():
                ax.plot(t_uib[m] - t0, _norm(y_uib[m]), '-', color=COL_UIB, lw=0.9,
                        alpha=0.8, label='UIB')

        # Pics (línies verticals) i diferència DOC−254
        t254 = inj.get('t_dad_peak_rel')
        tdoc = None
        if inj.get('t_toc_peak') is not None and len(shift):
            tp = inj['t_toc_peak']
            tdoc = tp - shift_at(cache, shift, tp) - t0
        if t254 is not None:
            ax.axvline(t254, color=COL_DAD, ls='--', lw=0.7)
        if tdoc is not None:
            ax.axvline(tdoc, color=COL_DOC, ls='--', lw=0.7)

        # Finestra DOC assignada i límits d'integració
        w = doc_window_clock(cache, inj)
        if w is not None and len(shift):
            s0 = shift_at(cache, shift, w[0])
            ax.axvspan(w[0] - s0 - t0, w[1] - s0 - t0, color=COL_WIN, alpha=0.10, lw=0)
        lim = integ_limits.get((inj.get('sample'), str(inj.get('replica'))))
        if lim is not None and len(shift):
            s0 = shift_at(cache, shift, lim[0])
            ax.axvspan(lim[0] - s0 - t0, lim[1] - s0 - t0, color=COL_DOC, alpha=0.10, lw=0)

        ax.axvline(0, color='#555', lw=0.6)
        ax.set_xlim(-pre, t1 - t0)
        ax.set_ylim(-0.05, 1.12)
        name = inj.get('sample') or inj.get('name', '?')
        rep = inj.get('replica') or inj.get('rep')
        head = f"#{i + 1} {name} R{rep}" + (f" · línia {inj['line']}" if inj.get('line') else '')
        if t254 is not None and tdoc is not None:
            head += f"  |  254 {t254:.2f} · DOC {tdoc:.2f} · Δ {tdoc - t254:+.2f} min"
        dad = inj.get('file') or 'SENSE DAD'
        uib = inj.get('uib_file') or ('SENSE UIB' if len(t_uib) else '—')
        ax.set_title(f"{head}\nDAD: {dad}   UIB: {uib}", fontsize=7,
                     color=COL_KHP if is_khp(inj) else '#222')
        ax.tick_params(labelsize=6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if k == 0:
            ax.legend(fontsize=6, loc='upper right', frameon=False)
        if k >= n - ncols:
            ax.set_xlabel('min des de la injecció', fontsize=7)

    fig.suptitle(delay_source_text(cache, offset) +
                 "\nNormalitzat al màxim de cada senyal dins la finestra · taronja=finestra DOC · blau=integració",
                 fontsize=7)
    try:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    except Exception:
        pass
