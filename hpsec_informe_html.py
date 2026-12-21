# -*- coding: utf-8 -*-
"""Generador d'informe HTML unificat i interactiu per a una SEQ HPSEC.
Bloc de grafiques: DOC+254 (canvas interactiu, dues repliques) + matriu DAD
(turbo 5-95%, imatge) apilats i alineats pel temps, amb zoom sincronitzat,
colorbar i export PNG.
Finestra temporal i rang lambda AUTO-detectats de les dades.
"""
import sys, io, json, base64, argparse, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
from matplotlib.figure import Figure

CMAP = 'turbo'; PLO, PHI = 5, 95   # escala 5-95%
NDS = 700                    # punts downsample traces
TMARGIN = 1.0                # marge (min) al voltant del senyal
WL_FLOOR = 200               # lambda minim (sota aixo = soroll/cutoff)

# --- traduccio anomalies (codi -> angles) ---
ANOM_EN = {
    'ANA_RECOVERED_FROM_UIB': ('Recovered from UIB', 'No direct DOC — estimated from the UIB signal (repesca). Usable but distinguishable from a real Direct measurement.'),
    'ROUGH_TOP_DIRECT': ('Rough top (DOC Direct)', 'Noise at the apex — NOT a double peak. Informative.'),
    'ROUGH_TOP_UIB': ('Rough top (UIB)', 'Noise at the apex of the UIB signal.'),
    'BATMAN_DIRECT': ('Double peak (DOC Direct)', 'Real valley at the apex — split/co-eluting peak.'),
    'IRREGULAR_TOP_DIRECT': ('Irregular top (DOC Direct)', 'Irregular apex detected.'),
    'AREA_DIFF_HIGH_DAD': ('High DAD area difference', 'Area difference between replicas exceeds threshold.'),
    'AREA_DIFF_HIGH_DOC': ('High DOC area difference', 'DOC area difference between replicas exceeds threshold.'),
    'LOW_SNR': ('Low SNR', 'Signal-to-noise below threshold.'),
    'TIMEOUT_IN_PEAK': ('Timeout inside peak', 'Acquisition gap within the integration window.'),
    'SATURATION': ('Saturation', 'Detector saturation detected.'),
    'UIB_SATURATED': ('UIB saturated', 'UIB signal clipped.'),
}
def anom_en(code, cat_label):
    if code in ANOM_EN: return ANOM_EN[code]
    return (code.replace('_', ' ').title(), cat_label or '')

def downsample(x, y, n=NDS):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) <= n: return x.tolist(), y.tolist()
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    return x[idx].tolist(), y[idx].tolist()

def signal_extent(t, y, lo_q=0.004, hi_q=0.996):
    """Finestra per MASSA de senyal (robust a pics de soroll aillats als extrems).
    Retorna (lo,hi) = temps on la suma acumulada del senyal positiu passa de
    lo_q a hi_q de la massa total. Retorna None si no hi ha senyal."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    if len(t) < 5 or len(y) < 5: return None
    yb = y - np.median(y)
    yb = np.clip(yb, 0, None)
    tot = yb.sum()
    if not np.isfinite(tot) or tot <= 0: return None
    c = np.cumsum(yb) / tot
    lo = t[min(np.searchsorted(c, lo_q), len(t) - 1)]
    hi = t[min(np.searchsorted(c, hi_q), len(t) - 1)]
    if hi <= lo: return None
    return float(lo), float(hi)

def read_wl(csv_path):
    """Llegeix nomes capcalera per saber el rang lambda adquirit."""
    df = pd.read_csv(csv_path, encoding='utf-16', sep=',', nrows=1)
    wl = np.array([float(c) for c in df.columns[1:]])
    return float(wl.min()), float(wl.max())

def render_matrix_b64(csv_path, lo, hi, wl_lo, wl_hi):
    """Matriu DAD bare (sense eixos) turbo 5-95%, extent temps=[lo,hi] lambda=[wl_lo,wl_hi]."""
    df = pd.read_csv(csv_path, encoding='utf-16', sep=',')
    t = df.iloc[:, 0].astype(float).values
    wl = np.array([float(c) for c in df.columns[1:]])
    M = df.iloc[:, 1:].astype(float).values.T
    m = (t >= lo) & (t <= hi); wm = (wl >= wl_lo) & (wl <= wl_hi)
    Mt = M[np.ix_(wm, m)]
    if Mt.size == 0: return None, None, None, None, None
    # temps REAL que cobreix la imatge (les dades DAD poden no arribar a 'hi')
    tsel = t[m]; t0_img, t1_img = float(tsel.min()), float(tsel.max())
    vmin, vmax = np.percentile(Mt, PLO), np.percentile(Mt, PHI)
    fig = Figure(figsize=(7.2, 2.4), dpi=130); fig.set_facecolor('none')
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.imshow(Mt, aspect='auto', origin='lower', cmap=CMAP,
              extent=[t0_img, t1_img, wl_lo, wl_hi], vmin=vmin, vmax=vmax, interpolation='bilinear')
    buf = io.BytesIO(); fig.savefig(buf, format='png', transparent=True,
                                    bbox_inches='tight', pad_inches=0)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return 'data:image/png;base64,' + b64, float(vmin), float(vmax), t0_img, t1_img

def build(seq_path, out_html):
    jpath = os.path.join(seq_path, 'CHECK', 'data', 'analysis_result.json')
    d = json.load(open(jpath, encoding='utf-8'))
    export3d = os.path.join(seq_path, 'Export3d')
    sg = d['samples_grouped']
    seq_name = d.get('seq_name') or os.path.basename(seq_path.rstrip('/\\'))

    def rep_of(s, which):
        sel = (s.get('selected') or {}).get(which)
        reps = s.get('replicas') or {}
        if sel and sel in reps: return sel, reps[sel]
        for rk, rv in reps.items():
            if rv.get('processed'): return rk, rv
        return None, None

    order = [k for k in sg.keys()]
    def rank(k):
        t = (sg[k].get('sample_type') or '').upper()
        return {'SAMPLE': 0, 'KHP': 1}.get(t, 2)
    order.sort(key=lambda k: (rank(k), k))

    # ---- PASS 1: recollir traces DOC de totes les repliques + extent temporal ----
    pre = {}            # name -> dict amb traces i metadades de rep
    ext_lo, ext_hi = [], []
    for name in order:
        s = sg[name]
        dock, docr = rep_of(s, 'doc')
        dadk, dadr = rep_of(s, 'dad')
        if docr is None:
            pre[name] = None; continue
        doc_traces = []
        for rk in sorted((s.get('replicas') or {}).keys()):
            rv = s['replicas'][rk]
            t = rv.get('t_doc') or []
            y = rv.get('y_doc_net') or []
            if not t or not y: continue
            e = signal_extent(t, y)
            if e: ext_lo.append(e[0]); ext_hi.append(e[1])
            doc_traces.append({'rep': rk, 't': t, 'y': y, 'sel': rk == dock})
        pre[name] = {'dock': dock, 'dadk': dadk, 'docr': docr, 'doc_traces': doc_traces}

    # zones de fraccions SEC (de la config) — defineixen la finestra analitica
    FRAC_COL = {'BioP': '#6366f1', 'HS': '#d97706', 'BB': '#0d9488', 'SB': '#db2777', 'LMW': '#65a30d'}
    FRAC_ZONES = []
    try:
        cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hpsec_config.json'), encoding='utf-8'))
        tf = cfg.get('time_fractions') or {}
        for k in ['BioP', 'HS', 'BB', 'SB', 'LMW']:
            if k in tf and tf[k].get('start') is not None:
                FRAC_ZONES.append({'k': k, 'start': float(tf[k]['start']),
                                   'end': float(tf[k]['end']), 'col': FRAC_COL[k]})
    except Exception:
        pass

    # finestra temporal = rang de fraccions SEC (tot el que s'integra); si no, per senyal
    if FRAC_ZONES:
        LO = FRAC_ZONES[0]['start'] - 0.5; HI = FRAC_ZONES[-1]['end'] + 0.5
    elif ext_lo:
        LO = max(0.0, min(ext_lo) - TMARGIN); HI = max(ext_hi) + TMARGIN
    else:
        LO, HI = 10.0, 50.0

    # rang lambda del primer CSV disponible
    WL_LO, WL_HI = WL_FLOOR, 400.0
    for name in order:
        p = pre.get(name)
        if not p: continue
        csv = os.path.join(export3d, f"{name}_{p['dock']}.CSV")
        if os.path.exists(csv):
            try:
                wmin, wmax = read_wl(csv)
                WL_LO = max(WL_FLOOR, wmin); WL_HI = wmax
                break
            except Exception:
                pass

    # ---- PASS 2: construir sortida ----
    samples_out = []
    for name in order:
        p = pre.get(name)
        if not p: continue
        s = sg[name]; stype = s.get('sample_type') or '?'
        dock, dadk, docr = p['dock'], p['dadk'], p['docr']
        # traces DOC (totes les repliques, downsample)
        doc_traces = []
        for tr in p['doc_traces']:
            td, yd = downsample(tr['t'], tr['y'])
            doc_traces.append({'rep': tr['rep'], 't': td, 'y': yd, 'sel': tr['sel']})
        # traca 254 de la rep DOC seleccionada
        dfd = docr.get('df_dad') or {}
        t254 = dfd.get('time (min)') or []
        y254 = dfd.get('254') or []
        t254d, y254d = downsample(t254, y254) if t254 else ([], [])
        # matriu DAD
        img = vmin = vmax = mt0 = mt1 = None
        csv = os.path.join(export3d, f'{name}_{dock}.CSV')
        if os.path.exists(csv):
            try: img, vmin, vmax, mt0, mt1 = render_matrix_b64(csv, LO, HI, WL_LO, WL_HI)
            except Exception: img = None
        # metriques
        areas = docr.get('areas') or {}
        def _total(x): return (x.get('total') if isinstance(x, dict) else x)
        doc_a = areas.get('DOC') or {}; a254_a = areas.get('A254') or {}
        doc_total = _total(doc_a); a254_total = _total(a254_a)
        FR = ['BioP', 'HS', 'BB', 'SB', 'LMW']
        fracs = ({k: doc_a.get(k + '_pct') for k in FR} if isinstance(doc_a, dict) else {})
        snr = (docr.get('snr_info') or {}).get('snr_direct')
        snr254 = ((docr.get('snr_info_dad') or {}).get('A254') or {}).get('snr')
        ppm = docr.get('ppm'); ppm = ppm if ppm is not None else docr.get('ppm_direct')
        comp = s.get('comparison') or {}
        r_doc = (comp.get('doc') or {}).get('pearson')
        r_dad = (comp.get('dad') or {}).get('pearson_254')
        anoms = []
        for rk, rv in (s.get('replicas') or {}).items():
            for a in (rv.get('anomalies') or []):
                lab, desc = anom_en(a.get('code', ''), a.get('label'))
                anoms.append({'code': a.get('code'), 'sev': a.get('severity', 'info'),
                              'label': lab, 'desc': desc, 'rep': rk})
        seen = set(); anoms2 = []
        for a in anoms:
            key = (a['code'], a['rep'])
            if key in seen: continue
            seen.add(key); anoms2.append(a)
        reps_detail = []
        for rk in sorted((s.get('replicas') or {}).keys()):
            rv = s['replicas'][rk]; rar = rv.get('areas') or {}
            reps_detail.append({
                'rep': rk, 'doc_area': _total(rar.get('DOC') or {}),
                'a254': _total(rar.get('A254') or {}),
                'snr': (rv.get('snr_info') or {}).get('snr_direct'),
                'snr254': ((rv.get('snr_info_dad') or {}).get('A254') or {}).get('snr'),
                'fwhm': rv.get('fwhm_doc'), 'sym': rv.get('symmetry_doc'),
                'sel_doc': rk == dock, 'sel_dad': rk == dadk,
                'n_anom': len(rv.get('anomalies') or []),
            })
        rec = s.get('recommendation') or {}
        samples_out.append({
            'name': name, 'type': stype, 'valid': s.get('sample_valid'),
            'sel_doc': dock, 'sel_dad': dadk,
            'reason_doc': (rec.get('doc') or {}).get('reason'),
            'reason_dad': (rec.get('dad') or {}).get('reason'),
            'doc_area': doc_total, 'a254': a254_total, 'ppm': ppm,
            'snr': snr, 'snr254': snr254, 'r_doc': r_doc, 'r_dad': r_dad,
            'area_diff_doc': (comp.get('doc') or {}).get('area_diff_pct'),
            'area_diff_dad': (comp.get('dad') or {}).get('area_diff_pct'),
            'fractions': fracs,
            'doc_traces': doc_traces, 't254': t254d, 'y254': y254d,
            'img': img, 'vmin': vmin, 'vmax': vmax, 'mt0': mt0, 'mt1': mt1,
            'anoms': anoms2, 'reps': reps_detail,
            'has_matrix': img is not None,
        })

    summ = d.get('summary') or {}
    meta = {
        'seq': seq_name, 'mode': d.get('data_mode') or d.get('method'),
        'date': d.get('timestamp'), 'suite': d.get('suite_version'),
        'engine': d.get('analysis_engine_version'),
        'cal_fp': (d.get('calibration_fingerprint') or '')[:12],
        'quant_pending': d.get('quantification_pending'),
        'quantified': any(so.get('ppm') is not None for so in samples_out),
        'warning_level': d.get('warning_level'),
        'LO': LO, 'HI': HI, 'WL_LO': WL_LO, 'WL_HI': WL_HI,
        'cmap': CMAP, 'plo': PLO, 'phi': PHI, 'summary': summ,
        'frac_zones': FRAC_ZONES,
    }
    stale = None
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from hpsec_version import is_analysis_stale, ANALYSIS_ENGINE_VERSION
        stale = bool(is_analysis_stale(meta['engine']))
        meta['engine_current'] = ANALYSIS_ENGINE_VERSION
    except Exception:
        pass
    meta['stale'] = stale

    def clean(o):
        import math
        if isinstance(o, float):
            return None if (math.isnan(o) or math.isinf(o)) else o
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, (np.floating,)):
            f = float(o); return None if (math.isnan(f) or math.isinf(f)) else f
        if isinstance(o, (np.integer,)): return int(o)
        return o
    payload = clean({'meta': meta, 'samples': samples_out})
    html = HTML_TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False, allow_nan=False, default=lambda x: None))
    open(out_html, 'w', encoding='utf-8').write(html)
    size = os.path.getsize(out_html) / 1024
    print(f'OK  {out_html}  ({size:.0f} KB, {len(samples_out)} samples, '
          f'{sum(1 for s in samples_out if s["has_matrix"])} with DAD matrix, '
          f'window {LO:.1f}-{HI:.1f} min, λ {WL_LO:.0f}-{WL_HI:.0f} nm)')

HTML_TEMPLATE = r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HPSEC report</title>
<style>
:root{--bg:#f7f8fa;--card:#fff;--ink:#1a2230;--mut:#5a6578;--line:#e6e9ef;--doc:#2563eb;--doc2:#93b4f0;--w254:#e07b39;
--ok:#16a34a;--warn:#d97706;--block:#dc2626;--info:#64748b;--accent:#0f766e;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:22px 18px 80px}
h1{font-size:22px;margin:0 0 2px} h2{font-size:17px;margin:26px 0 10px;color:var(--ink)}
.sub{color:var(--mut);font-size:13px;margin:0 0 14px}
.badges{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.badge{font-size:12px;padding:3px 9px;border-radius:999px;background:#eef1f6;color:var(--mut);border:1px solid var(--line)}
.badge.stale{background:#fff4e6;color:#b45309;border-color:#fed7aa;font-weight:600}
.badge.ok{background:#ecfdf5;color:#047857;border-color:#a7f3d0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0;
box-shadow:0 1px 2px rgba(16,24,40,.04)}
.pipe{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0 2px}
.stage{flex:1;min-width:120px;border:1px solid var(--line);border-radius:10px;padding:9px 11px;background:#fbfcfe}
.stage .t{font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:var(--mut)}
.stage .v{font-size:15px;font-weight:600;margin-top:2px}
.stage.pend{opacity:.6}
.stage.done{background:#ecfdf5;border-color:#a7f3d0}
.stage.done .t{color:#047857}
.stage.todo{background:#fff7ed;border-color:#fed7aa}
.stage.todo .t{color:#b45309}
.stage .st{font-size:10px;margin-top:3px;font-weight:600;letter-spacing:.3px;text-transform:uppercase}
.stage.done .st{color:#059669} .stage.todo .st{color:#d97706} .stage.pend .st{color:var(--mut)}
.flagcell{text-align:right;white-space:nowrap}
.flagbtn{cursor:pointer;border:1px solid var(--line);background:#fff;border-radius:7px;padding:1px 8px;font-size:11px;color:var(--mut)}
.flagbtn.has{background:#fef3c7;border-color:#fde68a;color:#92400e}
.flagrow td{background:#fbfcfe;font-size:12px;color:var(--mut)}
.stackmini{display:flex;height:12px;width:120px;border-radius:4px;overflow:hidden;border:1px solid var(--line);margin-left:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--mut);font-weight:600;font-size:12px;border-bottom:2px solid var(--line)}
tr:hover td{background:#fafbfe}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:6px;margin:1px 2px}
.tag.info{background:#f1f5f9;color:var(--info)} .tag.warning{background:#fef3c7;color:#92400e}
.tag.blocker{background:#fee2e2;color:#991b1b} .tag.sel{background:#dbeafe;color:#1e40af}
.muted{color:var(--mut)} .mono{font-variant-numeric:tabular-nums}
.chartbox{margin:6px 0 2px}
.ctrls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:4px 0 8px;font-size:12px}
.btn{border:1px solid var(--line);background:#fff;border-radius:8px;padding:5px 10px;cursor:pointer;font-size:12px;color:var(--ink)}
.btn:hover{background:#f3f5f9}
.btn.sel-nav{background:var(--doc);color:#fff;border-color:var(--doc);font-weight:600}
.navbar{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 10px}
canvas{display:block;width:100%;background:#fff;touch-action:none}
.cvtop{border-radius:8px 8px 0 0}
.cvbot{border-radius:0 0 8px 8px}
.cvsolo{border-radius:8px}
.cbar{display:flex;align-items:center;gap:8px;font-size:11px;color:var(--mut);margin:6px 0 2px}
.cbar .grad{height:10px;width:170px;border-radius:3px;border:1px solid var(--line)}
.legend{display:flex;gap:14px;font-size:12px;margin:2px 0 4px;flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center;gap:5px}
.sw{width:14px;height:3px;border-radius:2px;display:inline-block}
.sw.dash{background:linear-gradient(90deg,#9aa3b2 60%,transparent 0);background-size:6px 3px}
.small{font-size:12px;color:var(--mut)}
.note{font-size:12px;color:var(--mut);background:#f8fafc;border-left:3px solid var(--accent);padding:6px 10px;border-radius:0 6px 6px 0;margin:6px 0}
</style></head><body><div class="wrap" id="root"></div>
<script>
const DATA = __DATA__;
const M = DATA.meta, fmt=(x,n=1)=>x==null?'—':(+x).toLocaleString('en-US',{maximumFractionDigits:n,minimumFractionDigits:n});
const fmtE=(x)=>x==null?'—':(Math.abs(x)>=1e4||(x!=0&&Math.abs(x)<1e-2)?(+x).toExponential(2):fmt(x,2));
const el=(t,c,h)=>{const e=document.createElement(t);if(c)e.className=c;if(h!=null)e.innerHTML=h;return e;};
const root=document.getElementById('root');
const TURBO='linear-gradient(90deg,#30123b,#4145ab,#4675ed,#39a2fc,#1bcfd4,#24eca6,#61fc6c,#a4fc3b,#d2e935,#f9c932,#fb8023,#ea4f0d,#c42503,#7a0403)';

/* ---------- header ---------- */
root.appendChild(el('h1',null,'HPSEC sequence report — '+M.seq));
root.appendChild(el('p','sub',[M.mode,M.date,'Suite '+(M.suite||'?'),'engine v'+(M.engine||'?')].filter(Boolean).join('  ·  ')));
{const b=el('div','badges');
 if(M.stale)b.appendChild(el('span','badge stale','⟳ STALE — analysed with engine v'+M.engine+' (current v'+(M.engine_current||'?')+'). Re-analyse.'));
 else if(M.stale===false)b.appendChild(el('span','badge ok','✓ engine up to date (v'+M.engine+')'));
 if(M.quant_pending)b.appendChild(el('span','badge','ppm pending — peak areas available'));
 if(M.warning_level)b.appendChild(el('span','badge','max level: '+M.warning_level));
 root.appendChild(b);}

/* ---------- pipeline ---------- */
{const s=M.summary||{};const c=el('div','card');c.appendChild(el('div',null,'<b>Pipeline</b>'));
 const p=el('div','pipe');
 // state: 'done' (green), 'todo' (amber, not run/incomplete), 'pend' (grey, N/A here)
 const st=(t,v,state,lbl)=>{const d=el('div','stage '+state);d.appendChild(el('div','t',t));
   d.appendChild(el('div','v',v));d.appendChild(el('div','st',lbl));return d;};
 p.appendChild(st('Import',(s.total_samples||'?')+' samples','done','done'));
 p.appendChild(st('Verify · KHP QA/QC',(s.n_khp||0)+' KHP','done','done'));
 p.appendChild(st('Analyse',(s.valid_peaks||0)+'/'+(s.total_replicas||0)+' peaks','done','done'));
 // Quantify: honest state. ppm present -> done; else NOT done (no calibration applied).
 p.appendChild(M.quantified
   ? st('Quantify','ppm available','done','done')
   : st('Quantify','no ppm','todo','not run'));
 p.appendChild(st('Export','FAIR + PDF','pend','on demand'));
 c.appendChild(p);
 if(!M.quantified)c.appendChild(el('div','note','Quantify did not run for this sequence (no calibration applied), so ppm is <b>N/A</b>. Peak areas (DOC a.u.·min, A₂₅₄ mAU·min) are available regardless.'));
 root.appendChild(c);}

/* ---------- summary numbers ---------- */
{const s=M.summary||{};const c=el('div','card');
 c.appendChild(el('div',null,'<b>Summary</b>'));
 const g=el('div','pipe');
 const kv=(t,v)=>{const d=el('div','stage');d.appendChild(el('div','t',t));d.appendChild(el('div','v',v));return d;};
 g.appendChild(kv('Samples',s.total_samples||0));
 g.appendChild(kv('Replicas',s.total_replicas||0));
 g.appendChild(kv('Valid peaks',s.valid_peaks||0));
 g.appendChild(kv('With anomalies',s.with_anomalies||0));
 g.appendChild(kv('With timeouts',s.with_timeouts||0));
 g.appendChild(kv('KHP / Ctrl / Blank',(s.n_khp||0)+' / '+(s.n_controls||0)+' / '+(s.n_blank||0)));
 c.appendChild(g);
 c.appendChild(el('div','note','“With anomalies” counts every replica carrying any flag, informative ones (e.g. rough top, timeouts) included — not only blockers. Per-sample severity is shown below.'));
 root.appendChild(c);}

/* ---------- results table ---------- */
{const c=el('div','card');c.appendChild(el('h2',null,'Results'));
 const t=el('table');
 t.innerHTML='<thead><tr><th>Sample</th><th>Type</th><th>DOC area (a.u.·min)</th><th>ppm (DOC)</th>'+
  '<th>A₂₅₄ (mAU·min)</th><th>SNR</th><th>SNR₂₅₄</th><th>r DOC</th><th>r DAD</th><th>Valid</th><th>Flags</th></tr></thead>';
 const tb=el('tbody');
 DATA.samples.forEach((s,si)=>{const tr=el('tr');
   const ppmCell = s.ppm!=null ? `<td class="mono">${fmt(s.ppm,2)}</td>`
     : `<td class="muted" title="Not quantified — no calibration applied">N/A</td>`;
   const nf=s.anoms.length;
   const fcell = nf ? `<span class="flagbtn has">${nf} ⚑ ▾</span>` : '<span class="muted">—</span>';
   tr.innerHTML=`<td>${s.name}</td><td class="muted">${s.type}</td>`+
   `<td class="mono">${fmtE(s.doc_area)}</td>`+ppmCell+
   `<td class="mono">${fmt(s.a254,2)}</td><td class="mono">${fmt(s.snr,0)}</td><td class="mono">${fmt(s.snr254,0)}</td>`+
   `<td class="mono">${fmt(s.r_doc,3)}</td><td class="mono">${fmt(s.r_dad,3)}</td>`+
   `<td>${s.valid===false?'<span class="tag blocker">no</span>':'<span class="tag sel">yes</span>'}</td>`+
   `<td class="flagcell">${fcell}</td>`;
   tb.appendChild(tr);
   if(nf){
     const dr=el('tr','flagrow');dr.style.display='none';
     const flags=s.anoms.map(a=>`<span class="tag ${a.sev}">${a.label}</span> <span class="muted">${a.desc} (R${a.rep})</span>`).join('<br>');
     dr.innerHTML=`<td colspan="11">${flags}</td>`;
     tb.appendChild(dr);
     tr.querySelector('.flagbtn').onclick=()=>{const open=dr.style.display==='none';dr.style.display=open?'table-row':'none';
       tr.querySelector('.flagbtn').innerHTML=nf+' ⚑ '+(open?'▴':'▾');};
   }
 });
 t.appendChild(tb);c.appendChild(t);
 c.appendChild(el('div','note','Peak areas are always available: <b>DOC area</b> in a.u.·min (OCD detector response — arbitrary units) and <b>A₂₅₄</b> in mAU·min (UV absorbance — a physical unit, no calibration curve needed). <b>ppm (DOC)</b> (concentration, mg C/L) is derived from the DOC area via the calibration curve; <b>N/A</b> here because this sequence was not quantified (no calibration applied). Area and ppm are independent. “r DOC / r DAD” = replica-to-replica correlation (R1↔R2). Click a <b>⚑ flag count</b> to expand its detail.'));
 root.appendChild(c);}

/* ---------- DOC fractions comparison (exportable) ---------- */
const FRAC=[['BioP','#6366f1','Biopolymers'],['HS','#d97706','Humic subst.'],['BB','#0d9488','Building blocks'],['SB','#db2777','LMW acids'],['LMW','#65a30d','LMW neutrals']];
{const rows=DATA.samples.filter(s=>FRAC.some(([k])=>s.fractions&&s.fractions[k]!=null));
 if(rows.length){
   const c=el('div','card');
   const hd=el('div');hd.style.cssText='display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap';
   hd.appendChild(el('h2',null,'DOC fractions (SEC) — comparison'));
   const bexp=el('button','btn','⤓ Export CSV');hd.appendChild(bexp);c.appendChild(hd);
   const t=el('table');
   t.innerHTML='<thead><tr><th>Sample</th><th>Composition</th>'+
     FRAC.map(([k,,nm])=>`<th title="${nm}">${k} %</th>`).join('')+
     '<th title="Signal inside the integrated total but outside the five SEC windows (e.g. before 12 min, system peaks, baseline over the whole run)">Other %</th>'+
     '<th>DOC area (a.u.·min)</th></tr></thead>';
   const tb=el('tbody');
   const otherOf=s=>{let a=0;FRAC.forEach(([k])=>{if(s.fractions[k]!=null)a+=s.fractions[k];});return Math.max(0,100-a);};
   rows.forEach(s=>{const tr=el('tr');
     let bar='<div class="stackmini">';
     FRAC.forEach(([k,col,nm])=>{const v=s.fractions[k];if(v==null)return;bar+=`<div style="width:${v}%;background:${col}" title="${nm}: ${fmt(v,1)}%"></div>`;});
     const oth=otherOf(s);if(oth>0.05)bar+=`<div style="width:${oth}%;background:#d1d5db" title="Outside fraction windows: ${fmt(oth,1)}%"></div>`;
     bar+='</div>';
     tr.innerHTML=`<td>${s.name}</td><td>${bar}</td>`+
       FRAC.map(([k])=>`<td class="mono">${fmt(s.fractions[k],1)}</td>`).join('')+
       `<td class="mono muted">${fmt(oth,1)}</td><td class="mono">${fmtE(s.doc_area)}</td>`;
     tb.appendChild(tr);});
   t.appendChild(tb);c.appendChild(t);
   const lg=el('div','legend');lg.style.marginTop='8px';
   FRAC.forEach(([k,col,nm])=>lg.innerHTML+=`<span><span class="sw" style="height:11px;width:11px;border-radius:3px;background:${col}"></span>${k} — ${nm}</span>`);
   lg.innerHTML+='<span><span class="sw" style="height:11px;width:11px;border-radius:3px;background:#d1d5db"></span>Other — outside the five SEC windows</span>';
   c.appendChild(lg);
   c.appendChild(el('div','note','Percentages are each SEC fraction’s share of the <b>total integrated DOC area</b> (the whole chromatogram, OCD signal). The five SEC windows start at 12 min, so any positive signal outside them — injection front before 12 min, late/system peaks, baseline integrated over the whole run — falls in <b>Other</b> (grey). A large Other is itself informative (signal outside the analytical windows), not a rounding error. Export gives the full table as CSV.'));
   root.appendChild(c);
   bexp.onclick=()=>{
     const head=['Sample','Type',...FRAC.map(([k])=>k+'_pct'),'Other_pct','DOC_area_au_min'];
     const lines=[head.join(',')];
     rows.forEach(s=>{lines.push([s.name,s.type,...FRAC.map(([k])=>s.fractions[k]==null?'':(+s.fractions[k]).toFixed(2)),
       otherOf(s).toFixed(2),s.doc_area==null?'':(+s.doc_area).toFixed(3)].join(','));});
     const blob=new Blob([lines.join('\n')],{type:'text/csv'});
     const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=M.seq+'_DOC_fractions.csv';a.click();
   };
 }}

/* ---------- per-sample detail: navigator ---------- */
root.appendChild(el('h2',null,'Per-sample detail'));
const navBar=el('div','navbar'); root.appendChild(navBar);
const host=el('div'); root.appendChild(host);
let activeChart=null;

function buildCard(s,i){
  const c=el('div','card');
  c.appendChild(el('div',null,`<b>${s.name}</b> <span class="muted">· ${s.type} · DOC rep ${s.sel_doc||'?'}${s.sel_dad&&s.sel_dad!==s.sel_doc?' · DAD rep '+s.sel_dad:''}</span>`));
  // legend + controls
  const nrep=(s.doc_traces||[]).length;
  const lg=el('div','legend');
  lg.innerHTML='<span><span class="sw" style="background:#1e3a8a"></span>DOC (selected) — shaded area = SEC fraction</span>'+
   (nrep>1?'<span><span class="sw dash"></span>DOC — other replica (R'+((s.reps.find(r=>!r.sel_doc)||{}).rep||'')+')</span>':'')+
   '<span><span class="sw" style="background:var(--w254)"></span>254 nm (mAU)</span>';
  c.appendChild(lg);
  const box=el('div','chartbox');
  const cvTop=el('canvas',s.has_matrix?'cvtop':'cvsolo'); cvTop.height=300; box.appendChild(cvTop);
  let cvBot=null;
  if(s.has_matrix){cvBot=el('canvas','cvbot'); cvBot.height=300; box.appendChild(cvBot);}
  c.appendChild(box);
  // colorbar matriu
  if(s.has_matrix){
    const cb=el('div','cbar');
    cb.innerHTML='DAD response (a.u.): low'+
      '<span class="grad" style="background:'+TURBO+'"></span>high'+
      '<span class="muted">· '+M.plo+'–'+M.phi+'% clip · '+fmtE(s.vmin)+' → '+fmtE(s.vmax)+' · λ '+M.WL_LO+'–'+M.WL_HI+' nm</span>';
    c.appendChild(cb);
  }
  const ct=el('div','ctrls');
  const bReset=el('button','btn','⤢ Reset zoom');
  const bExp=el('button','btn','⤓ Export chart PNG');
  ct.appendChild(bReset);ct.appendChild(bExp);
  ct.appendChild(el('span','small','drag to zoom · double-click to reset'));
  c.appendChild(ct);

  // R1/R2 comparison
  if(s.reps&&s.reps.length){
    const t=el('table');
    t.innerHTML='<thead><tr><th>Replica</th><th>DOC area</th><th>A₂₅₄</th><th>SNR</th><th>SNR₂₅₄</th><th>FWHM</th><th>Sym</th><th>Sel</th><th>#flags</th></tr></thead>';
    const tb=el('tbody');
    s.reps.forEach(r=>{const tr=el('tr');
      const sel=[r.sel_doc?'<span class="tag sel">DOC</span>':'',r.sel_dad?'<span class="tag sel">DAD</span>':''].join('')||'—';
      tr.innerHTML=`<td>R${r.rep}</td><td class="mono">${fmtE(r.doc_area)}</td><td class="mono">${fmt(r.a254,2)}</td>`+
      `<td class="mono">${fmt(r.snr,0)}</td><td class="mono">${fmt(r.snr254,0)}</td><td class="mono">${fmt(r.fwhm,2)}</td>`+
      `<td class="mono">${fmt(r.sym,2)}</td><td>${sel}</td><td class="mono">${r.n_anom}</td>`;
      tb.appendChild(tr);});
    t.appendChild(tb);c.appendChild(t);
    const bits=[];
    if(s.r_doc!=null)bits.push('DOC R1↔R2 r='+fmt(s.r_doc,4));
    if(s.area_diff_dad!=null)bits.push('DAD area diff '+fmt(s.area_diff_dad,1)+'%');
    if(s.reason_dad)bits.push('DAD pick: '+s.reason_dad);
    if(bits.length)c.appendChild(el('div','note',bits.join(' · ')));
  }
  // DOC fractions (SEC) distribution
  if(s.fractions){
    const FR=[['BioP','#6366f1','Biopolymers'],['HS','#d97706','Humic subst.'],['BB','#0d9488','Building blocks'],['SB','#db2777','LMW acids'],['LMW','#65a30d','LMW neutrals']];
    const any=FR.some(([k])=>s.fractions[k]!=null);
    if(any){
      const fc=el('div');fc.style.margin='10px 0 2px';
      fc.appendChild(el('div','small','<b>DOC fractions (SEC) — composition result</b> · % of total DOC area · same colours as the shaded areas under the curve above'));
      const bar=el('div');bar.style.cssText='display:flex;height:16px;border-radius:5px;overflow:hidden;margin:5px 0;border:1px solid var(--line)';
      let acc=0;
      FR.forEach(([k,col,nm])=>{const v=s.fractions[k];if(v==null)return;acc+=v;const seg=el('div');seg.style.cssText=`width:${v}%;background:${col}`;seg.title=`${nm} (${k}): ${fmt(v,1)}%`;bar.appendChild(seg);});
      const oth=Math.max(0,100-acc);
      if(oth>0.05){const seg=el('div');seg.style.cssText=`width:${oth}%;background:#d1d5db`;seg.title=`Other — outside the five SEC windows: ${fmt(oth,1)}%`;bar.appendChild(seg);}
      fc.appendChild(bar);
      const lg2=el('div','legend');lg2.style.flexWrap='wrap';
      FR.forEach(([k,col,nm])=>{const v=s.fractions[k];if(v==null)return;lg2.innerHTML+=`<span><span class="sw" style="height:11px;width:11px;border-radius:3px;background:${col}"></span>${k} ${fmt(v,1)}%</span>`;});
      fc.appendChild(lg2);
      c.appendChild(fc);
    }
  }
  // anomalies
  if(s.anoms&&s.anoms.length){
    const a=el('div','small');
    a.innerHTML='<b>Flags:</b> '+s.anoms.map(x=>`<span class="tag ${x.sev}">${x.label}</span> <span class="muted">${x.desc} (R${x.rep})</span>`).join('<br>');
    const nd=el('div','note');nd.appendChild(a);c.appendChild(nd);
  }
  const ch={s,cvTop,cvBot,bReset,bExp,view:[M.LO,M.HI]};
  return {card:c,ch};
}

function showSample(i){
  host.innerHTML='';
  [...navBar.children].forEach((b,k)=>b.classList.toggle('sel-nav',k===i));
  const {card,ch}=buildCard(DATA.samples[i],i);
  host.appendChild(card);
  activeChart=ch;
  wireChart(ch);
}
DATA.samples.forEach((s,i)=>{
  const b=el('button','btn',s.name+(s.has_matrix?'':' ·'));
  b.title=s.type+(s.has_matrix?' · DAD matrix':' · no DAD matrix');
  b.onclick=()=>showSample(i);
  navBar.appendChild(b);
});

/* ---------- canvas drawing ---------- */
const PADL=58,PADR=58;            // horitzontal compartit (alineacio)
function tTicks(t0,t1){const st=(t1-t0)>22?5:((t1-t0)>8?2:1);const a=[];for(let t=Math.ceil(t0/st)*st;t<=t1+1e-6;t+=st)a.push(+t.toFixed(3));return a;}
function drawZones(ctx,x,yT,yB,t0,t1,labels,lineCol,dashed){
  const Z=M.frac_zones||[];if(!Z.length)return;
  ctx.save();ctx.font='9px sans-serif';
  const bounds=new Set();Z.forEach(z=>bounds.add(z.start));bounds.add(Z[Z.length-1].end);
  ctx.strokeStyle=lineCol||'rgba(120,130,150,.30)';ctx.lineWidth=1;ctx.setLineDash(dashed?[3,3]:[]);
  bounds.forEach(b=>{if(b<t0-1e-6||b>t1+1e-6)return;ctx.beginPath();ctx.moveTo(x(b),yT);ctx.lineTo(x(b),yB);ctx.stroke();});
  ctx.setLineDash([]);
  if(labels){ctx.textAlign='center';
    Z.forEach(z=>{const a=Math.max(z.start,t0),b=Math.min(z.end,t1);if(b<=a)return;
      ctx.fillStyle=z.col;ctx.fillText(z.k,x((a+b)/2),yT+10);});}
  ctx.restore();
}
function drawChart(ch){
  const {s,cvTop,cvBot,view}=ch;
  const dpr=window.devicePixelRatio||1;
  [cvTop,cvBot].forEach(cv=>{if(!cv)return;const w=cv.clientWidth;cv.width=w*dpr;cv.height=cv.clientHeight*dpr;});
  const W=cvTop.clientWidth,[t0,t1]=view;
  const x=t=>PADL+(t-t0)/(t1-t0)*(W-PADL-PADR);
  const hasMat=!!cvBot;
  const ticks=tTicks(t0,t1);
  // pads verticals: ajustats per stacking minim
  const T_PT=18, T_PB=hasMat?10:34;     // top chart
  const B_PT=6,  B_PB=34;               // bottom (matriu) chart
  // --- TOP: DOC (dues repliques) + 254 ---
  const g=cvTop.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);
  const H=cvTop.clientHeight;g.clearRect(0,0,W,H);
  g.strokeStyle='#e6e9ef';g.lineWidth=1;g.strokeRect(PADL,T_PT,W-PADL-PADR,H-T_PT-T_PB);
  const inW=(xs,ys)=>{const X=[],Y=[];for(let i=0;i<xs.length;i++){if(xs[i]>=t0-0.5&&xs[i]<=t1+0.5){X.push(xs[i]);Y.push(ys[i]);}}return[X,Y];};
  const traces=s.doc_traces||[];
  let dmn=Infinity,dmx=-Infinity;
  traces.forEach(tr=>{const[,Y]=inW(tr.t,tr.y);Y.forEach(v=>{if(v<dmn)dmn=v;if(v>dmx)dmx=v;});});
  let Lyp=null;
  if(isFinite(dmn)&&isFinite(dmx)){
    if(dmx-dmn<1e-9)dmx=dmn+1;const pd=(dmx-dmn)*0.08;dmn-=pd;dmx+=pd;
    Lyp=v=>T_PT+(1-(v-dmn)/(dmx-dmn))*(H-T_PT-T_PB);
    const yBot=H-T_PB, y0=Math.max(T_PT,Math.min(yBot,Lyp(0)));
    const sel=traces.find(tr=>tr.sel)||traces[0];
    // FILL: àrea sota la DOC SELECCIONADA, pintada per fracció SEC = la composició, sobre la corba
    if(sel){const[X,Y]=inW(sel.t,sel.y);
      (M.frac_zones||[]).forEach(z=>{const a=Math.max(z.start,t0),b=Math.min(z.end,t1);if(b<=a)return;
        let started=false,lastPx=null;g.beginPath();
        for(let i=0;i<X.length;i++){if(X[i]<a||X[i]>b)continue;const px=x(X[i]),py=Lyp(Y[i]);
          if(!started){g.moveTo(px,y0);g.lineTo(px,py);started=true;}else g.lineTo(px,py);lastPx=px;}
        if(started){g.lineTo(lastPx,y0);g.closePath();g.fillStyle=z.col+'38';g.fill();}});
    }
    // límits de zona (sòlid, clar) + etiquetes
    drawZones(g,x,T_PT,yBot,t0,t1,true,'rgba(100,116,139,.35)',false);
    // altra rèplica: gris prim discontinu (clarament secundària)
    traces.forEach(tr=>{if(tr.sel)return;const[X,Y]=inW(tr.t,tr.y);if(!X.length)return;
      g.strokeStyle='#9aa3b2';g.lineWidth=1;g.setLineDash([4,3]);g.beginPath();
      X.forEach((xx,i)=>{const px=x(xx),py=Lyp(Y[i]);i?g.lineTo(px,py):g.moveTo(px,py);});g.stroke();g.setLineDash([]);});
    // DOC seleccionada: sòlida al damunt
    if(sel){const[X,Y]=inW(sel.t,sel.y);g.strokeStyle='#1e3a8a';g.lineWidth=1.9;g.beginPath();
      X.forEach((xx,i)=>{const px=x(xx),py=Lyp(Y[i]);i?g.lineTo(px,py):g.moveTo(px,py);});g.stroke();}
  }
  // 254 (rep sel) eix dret
  let Ryp=null;
  if(s.t254&&s.t254.length){const[X,Y]=inW(s.t254,s.y254);
    if(X.length){let mn=Math.min(...Y),mx=Math.max(...Y);if(mx-mn<1e-9)mx=mn+1;const pd=(mx-mn)*0.08;mn-=pd;mx+=pd;
      Ryp=v=>T_PT+(1-(v-mn)/(mx-mn))*(H-T_PT-T_PB);
      g.strokeStyle='#e07b39';g.lineWidth=1.6;g.beginPath();
      X.forEach((xx,i)=>{const px=x(xx),py=Ryp(Y[i]);i?g.lineTo(px,py):g.moveTo(px,py);});g.stroke();
      Ryp.mn=mn;Ryp.mx=mx;}}
  g.font='10px sans-serif';
  g.fillStyle='#2563eb';g.textAlign='right';
  if(Lyp)for(let k=0;k<=4;k++){const v=dmn+(dmx-dmn)*k/4;g.fillText(fmt(v,0),PADL-6,Lyp(v)+3);}
  g.fillStyle='#e07b39';g.textAlign='left';
  if(Ryp)for(let k=0;k<=4;k++){const v=Ryp.mn+(Ryp.mx-Ryp.mn)*k/4;g.fillText(fmt(v,1),W-PADR+6,Ryp(v)+3);}
  g.fillStyle='#2563eb';g.textAlign='left';g.fillText('DOC a.u.',PADL+1,T_PT-6);
  g.fillStyle='#e07b39';g.textAlign='right';g.fillText('254 nm (mAU)',W-PADR-1,T_PT-6);
  if(!hasMat){
    g.fillStyle='#5a6578';g.textAlign='center';
    ticks.forEach(tt=>g.fillText(tt,x(tt),H-T_PB+16));
    g.fillText('Time (min)',PADL+(W-PADL-PADR)/2,H-6);
  } else {
    g.strokeStyle='#e6e9ef';ticks.forEach(tt=>{g.beginPath();g.moveTo(x(tt),H-T_PB);g.lineTo(x(tt),H-T_PB+4);g.stroke();});
  }
  // --- BOTTOM: matriu DAD (alineada, mateix eix x) ---
  if(hasMat){
    const gb=cvBot.getContext('2d');gb.setTransform(dpr,0,0,dpr,0,0);
    const Hb=cvBot.clientHeight;gb.clearRect(0,0,W,Hb);
    const plotW=W-PADL-PADR,plotH=Hb-B_PT-B_PB;
    if(ch.img&&s.mt0!=null){const im=ch.img,a0=s.mt0,a1=s.mt1;
      const vt0=Math.max(t0,a0),vt1=Math.min(t1,a1);
      if(vt1>vt0){const sx=(vt0-a0)/(a1-a0)*im.width,sw=Math.max(1,(vt1-vt0)/(a1-a0)*im.width);
        const dx=x(vt0),dw=x(vt1)-x(vt0);
        gb.imageSmoothingEnabled=true;gb.drawImage(im,sx,0,sw,im.height,dx,B_PT,dw,plotH);}}
    gb.strokeStyle='#e6e9ef';gb.strokeRect(PADL,B_PT,plotW,plotH);
    drawZones(gb,x,B_PT,Hb-B_PB,t0,t1,false,'rgba(255,255,255,.5)',true);
    gb.fillStyle='#5a6578';gb.font='10px sans-serif';gb.textAlign='right';
    for(let wl=Math.ceil(M.WL_LO/50)*50;wl<=M.WL_HI;wl+=50){const py=B_PT+(1-(wl-M.WL_LO)/(M.WL_HI-M.WL_LO))*plotH;gb.fillText(wl,PADL-6,py+3);}
    gb.save();gb.translate(13,B_PT+plotH/2);gb.rotate(-Math.PI/2);gb.textAlign='center';gb.fillText('Wavelength (nm)',0,0);gb.restore();
    gb.fillStyle='#5a6578';gb.textAlign='center';
    ticks.forEach(tt=>gb.fillText(tt,x(tt),Hb-18));
    gb.fillText('Time (min)',PADL+plotW/2,Hb-6);
  }
}

/* wire a single chart (navigator-driven) */
function wireChart(ch){
  if(ch.s.has_matrix&&ch.s.img){const im=new Image();im.onload=()=>{ch.img=im;drawChart(ch);};im.src=ch.s.img;}
  drawChart(ch);
  [ch.cvTop,ch.cvBot].forEach(cv=>{if(!cv)return;let sx=null;
    const W=()=>cv.clientWidth, tOf=px=>{const[t0,t1]=ch.view;return t0+(px-PADL)/(W()-PADL-PADR)*(t1-t0);};
    cv.addEventListener('pointerdown',e=>{sx=e.offsetX;cv.setPointerCapture(e.pointerId);});
    cv.addEventListener('pointerup',e=>{if(sx==null)return;const a=tOf(sx),b=tOf(e.offsetX);sx=null;
      if(Math.abs(b-a)>0.3){ch.view=[Math.max(M.LO,Math.min(a,b)),Math.min(M.HI,Math.max(a,b))];drawChart(ch);}});
    cv.addEventListener('dblclick',()=>{ch.view=[M.LO,M.HI];drawChart(ch);});
  });
  ch.bReset.onclick=()=>{ch.view=[M.LO,M.HI];drawChart(ch);};
  ch.bExp.onclick=()=>{
    const sc=2,gap=0;const w=ch.cvTop.clientWidth, hT=ch.cvTop.clientHeight, hB=ch.cvBot?ch.cvBot.clientHeight:0;
    const out=document.createElement('canvas');out.width=w*sc;out.height=(hT+(hB?gap+hB:0))*sc;
    const o=out.getContext('2d');o.fillStyle='#fff';o.fillRect(0,0,out.width,out.height);
    o.drawImage(ch.cvTop,0,0,out.width,hT*sc);
    if(ch.cvBot)o.drawImage(ch.cvBot,0,(hT+gap)*sc,out.width,hB*sc);
    const a=document.createElement('a');a.download=ch.s.name+'_HPSEC.png';a.href=out.toDataURL('image/png');a.click();
  };
}
window.addEventListener('resize',()=>{if(activeChart)drawChart(activeChart);});
showSample(0);
</script></body></html>'''

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq', help='Carpeta de la seqüència')
    ap.add_argument('-o', '--out', default=r'C:\Users\maria\Downloads\HPSEC_informes\298_informe_FULL.html')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    build(a.seq, a.out)
