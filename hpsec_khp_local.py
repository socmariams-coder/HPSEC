"""Integració local Direct de KHP en el temps natiu de cada injecció."""
import numpy as np
from hpsec_config import get_config
from hpsec_khp import peak_gaps
from hpsec_core import calculate_fwhm, calculate_symmetry, area_to_rf_mass
from hpsec_warnings import create_anomaly


def direct_input(t,y,metadata,df):
    """Preparar les entrades sense exigir que el detector genèric trobi un pic."""
    import pandas as pd
    u = v = None
    if df is not None and 'time (min)' in df:
        # Mateixa columna que _khp_integrate_254, sense alterar la font triada per Importar.
        col = next((c for c in df.columns if "254" in str(c)),None)
        if col is not None:
            u = pd.to_numeric(df['time (min)'], errors='coerce').to_numpy(float)
            v = pd.to_numeric(df[col], errors='coerce').to_numpy(float)
    name = metadata['name']
    num = int(metadata['replica'])
    filename = f'{name}_R{num}'
    anchor = metadata.get('anchor') or {}
    shape = metadata.get('toc_shape') or {}
    anomalies = []
    if shape.get('review'):
        anomalies.append(create_anomaly('KHP_SHAPE',details=shape,sample=filename))
    if metadata.get('timeout_at_boundary'):
        anomalies.append(create_anomaly('TIMEOUT_AT_BOUNDARY',sample=filename))
    return dict(name=name, replica_num=num, filename=filename, doc_source='direct',
        conc_ppm=metadata['conc_ppm'], volume_uL=metadata['volume_uL'], filepath=metadata['seq_path'],
        is_bp=metadata['method'].upper()=='BP', t_doc=np.asarray(t,float), y_doc=np.asarray(y,float),
        t_dad=u,y_dad_254=v,has_dad=u is not None, y_doc_repaired=None,has_irregular_top=bool(shape.get('review')),
        anchor=anchor,anchor_invalid=bool(anchor.get('missing')), timeout_info=metadata.get('timeout_info'),
        peak_gaps=[],calibration_anomalies=anomalies,area=0.,t_retention=0.,t_doc_max=0.,
        peak_info=dict(valid=False,area=0.,t_start=None,t_end=None,t_max=None))


def trace(t, y, label):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if (t.ndim != 1 or t.shape != y.shape or len(t) < 3 or
            not np.isfinite(t).all() or not (np.diff(t) > 0).all()):
        raise ValueError(f"{label} absent o eix temporal invàlid")
    return t, y


def apex(t, y, bounds):
    mask = (t > bounds[0]) & (t < bounds[1])
    if not mask.any() or not np.isfinite(y[mask]).all():
        raise ValueError("Sense cobertura del pic")
    return float(t[mask][y[mask].argmax()])


def integrate(t, y, l, h, w):
    left, right = (t >= l-w) & (t < l), (t > h) & (t <= h+w)
    if t[0] > l-w or t[-1] < h+w or min(left.sum(), right.sum()) < 2:
        raise ValueError("Falta cobertura dels flancs")
    levels = [float(np.median(y[side])) for side in (left, right)]
    anchors = [l-w/2, h+w/2]
    net = y - np.interp(t, anchors, levels)
    if not np.isfinite(net[(t >= l-w) & (t <= h+w)]).all():
        raise ValueError("Senyal incomplet")
    x = np.r_[l, t[(t > l) & (t < h)], h]
    area = float(np.trapezoid(np.interp(x, t, net), x))
    idx = np.flatnonzero((t >= l) & (t <= h))
    if not idx.size:
        raise ValueError("Sense punts al pic")
    k = int(idx[net[idx].argmax()])
    return dict(area=area, start=l, end=h, flank=w, anchors=anchors, levels=levels,
                maximum=float(t[k]), height=float(net[k]), peak_idx=k,
                left_idx=int(idx[0]), right_idx=int(idx[-1])), net


def issue(r, message, blocked=False):
    m = r['local_khp']
    m['reason'] = ' · '.join(filter(None, [m.get('reason'), message]))
    r['calibration_anomalies'].append(dict(code='KHP_LOCAL_BLOCK' if blocked else 'KHP_LOCAL_REVIEW',
        severity='blocker' if blocked else 'warning', label=message, message=message, description=message,
        sample=f"{r['name']}_R{r['replica_num']}", details={'reason': message}))
    if blocked:
        m['blocked'] = True
        r.update(anchor_invalid=True, area=0., shift_min=0., shift_sec=0., rf_doc=0.,
                 rf_mass_doc=0., a254_doc_ratio=0., area_original=None)
        r['peak_info'].update(valid=False,area=0.)
        r['peak_info'].setdefault('t_start',m.get('start'))
        r['peak_info'].setdefault('t_end',m.get('end'))


def prepare(r, cfg, opt):
    t, y = trace(r['t_doc'], r['y_doc'] if r.get('y_doc_repaired') is None else r['y_doc_repaired'], 'DOC')
    u, v = trace(r.get('t_dad'), r.get('y_dad_254'), 'A254')
    p = apex(u, v, opt['uv'])
    a, b = opt['uv_bounds'] if 'uv_bounds' in opt else (p-opt['uv_half'], p+opt['uv_half'])
    w = opt['uv_flank']
    if any(i < b+w and j > a-w for i,j in peak_gaps(u,0,len(u)-1)):
        raise ValueError("Discontinuïtat a A254")
    uv, uv_net = integrate(u, v, a, b, w)
    r['fwhm_254'] = calculate_fwhm(u,uv_net,uv['peak_idx'],uv['left_idx'],uv['right_idx'])
    r['local_khp']['uv'] = uv
    r.update(a254_area=uv['area'], t_dad_max=uv['maximum'],
             dad_peak_info=dict(uv, valid=uv['area'] > 0, t_max=uv['maximum']))
    gaps = peak_gaps(t, 0, len(t)-1)
    # Incloure les pauses exteriors al tall, sense retallar-les abans del marge.
    for event in (r.get('timeout_info') or {}).get('timeouts',[]):
        a,b = event.get('t_start_min'),event.get('t_end_min')
        if a is not None and b is not None:
            gaps.append((float(a),float(b)))
        elif event.get('affected_start_min') is not None and event.get('affected_end_min') is not None:
            gaps.append((event['affected_start_min'],event['affected_end_min']))
    gaps = sorted(set(map(tuple,gaps)) | set(r.pop('_clock_gaps',[])))
    before, after = cfg['timeout_margin']
    def invalid(l, h):
        return [[a,b] for a,b in gaps if a-before < h and b+after > l]
    q = apex(t, y, opt['doc'])
    margin = cfg['peak_margin']
    delay = None
    anchor = r.get('anchor') or {}
    if 'target' in anchor and abs(q-anchor['target']) > anchor['tolerance']:
        r['anchor_invalid'] = True
    if not r.get('anchor_invalid') and not invalid(q-margin, q+margin) and uv['height'] > opt['min_height'] and uv['area'] > 0:
        delay = q - uv['maximum']
    return t, y, invalid, uv, delay


def measure(r, data, cfg, opt, lag, ref):
    t, y, invalid, uv, _ = data
    m = r['local_khp']
    if r.get('anchor_invalid'):
        raise ValueError("Conflicte amb el rellotge d’injecció")
    if lag is None:
        raise ValueError("Sense referència temporal fiable a la seqüència")
    td = uv['maximum']
    reliable = abs(td-ref) < cfg['reference_tol'] and uv['height'] > cfg['COLUMN']['min_height']
    center = lag + (td if reliable else ref)
    left, right, w = opt['window']
    if center-left-w < t[0] and 'short' in opt:
        left, right, w = opt['short']
        issue(r, "Flanc inicial abreujat")
    l, h = center-left, center+right
    m.update(lag=lag, center=center, start=l, end=h, flank=w, reference='individual' if reliable else 'median')
    r['peak_gaps'] = invalid(l-w, h+w)
    r['has_timeout'] = bool(r['peak_gaps'])
    if r['peak_gaps']:
        raise ValueError("Recàrrega o buit dins el marge del pic o dels flancs")
    doc, net = integrate(t, y, l, h, w)
    override = r.pop('_manual_override',None)
    if override:
        from hpsec_calibrate import apply_manual_repair_to_khp
        r.update(peak_info=dict(doc,baseline_level=float(y[doc['peak_idx']]-net[doc['peak_idx']])),area=doc['area'])
        if not apply_manual_repair_to_khp(r,override):
            raise ValueError("No s’ha pogut reproduir la reparació manual")
        y = np.asarray(r['y_doc_repaired'])
        doc,net = integrate(t,y,l,h,w)
        r['manual_repair_info']['new_area'] = doc['area']
    m['doc'] = doc
    area, q, height = doc['area'], doc['maximum'], doc['height']
    noise = float(1.4826*np.median(abs(net[((t>l-w)&(t<l))|((t>h)&(t<h+w))])))
    e = opt['step']
    tests = [(l+e,h,w),(l-e,h,w),(l,h-e,w),(l,h+e,w),(l+e,h-e,w),(l-e,h+e,w)]
    tests.extend((l,h,w*f) for f in cfg['flank_factors'])
    variants = []
    for a,b,c in tests:
        try:
            variants.append(None if invalid(a-c,b+c) else integrate(t,y,a,b,c)[0]['area'])
        except ValueError:
            variants.append(None)
    def change(values):
        return max((100*abs(x-area)/abs(area) for x in values if x is not None and area), default=None)
    m.update(noise=noise, limits_pct=change(variants[:6]), base_pct=change(variants[6:]),
             sensitivity=change(variants), alternatives=variants, residual_s=(q-center)*60)
    i,j,k = doc['left_idx'], doc['right_idx'], doc['peak_idx']
    shift = td-q
    c = r['conc_ppm']
    r.update(area=area, height=height,peak_info=dict(doc,valid=True,t_start=l,t_end=h,t_max=q,baseline_level=float(y[k]-net[k])),
             peak_left_idx=i, peak_right_idx=j, shift_min=shift, shift_sec=shift*60,
             t_retention=q, t_doc_max=q, snr=height/noise if noise else 0.,
             fwhm_doc=calculate_fwhm(t,net,k,i,j), symmetry=calculate_symmetry(t,net,k,i,j),
             bl_left=doc['levels'][0], bl_right=doc['levels'][1],
             rf_doc=area/c if c else 0., rf_mass_doc=area_to_rf_mass(area,c,r['volume_uL']))
    if r.get('y_doc_repaired') is not None:
        r['area_original'] = integrate(t,np.asarray(r['y_doc']),l,h,w)[0]['area']
    if area <= 0 or height < cfg['noise_factor']*noise or uv['height'] < opt['min_height'] or uv['area'] <= 0:
        raise ValueError("Pic DOC o A254 poc fiable")
    r['a254_doc_ratio'] = m['ratio'] = area/uv['area']
    r['rf_254'] = uv['area']/c if c else 0.
    r['rf_mass_254'] = area_to_rf_mass(uv['area'],c,r['volume_uL'])
    if abs(td-ref) >= cfg['reference_tol']:
        issue(r, "Retenció A254 diferent de la resta de patrons")
    if abs(q-center) > opt['tolerance']:
        issue(r, "Màxim DOC fora de la tolerància temporal")
    if None in variants:
        issue(r, "Prova de sensibilitat incompleta")
    if (m['sensitivity'] or 0) > cfg['sensitivity_pct']:
        issue(r, "Àrea sensible als límits o a la línia base")


def apply_local(replicas, imported):
    if not replicas:
        return
    cfg = get_config().get('khp_local')
    al = imported.get('bp_alignment') or {}
    clock = (al.get('toc_continuous') or {}).get('t')
    injections = {(p.get('sample'),str(p.get('replica'))):p for p in al.get('per_injection') or []}
    ready = []
    if clock is not None:
        clock = np.asarray(clock,float)
        dt = np.diff(clock)
        gap_indices = np.flatnonzero(dt*60 > get_config().get('toc_shape','gap_s'))

    for r in replicas:
        opt = cfg['BP' if r['is_bp'] else 'COLUMN']
        key = r['name'], str(r['replica_num'])
        p = injections.get(key, {})
        injection = imported.get('samples',{}).get(key[0],{}).get('replicas',{}).get(key[1],{})
        direct = injection.get('direct') or {}
        row = direct.get('row_start')
        m = r['local_khp'] = dict(version=1, reason='', blocked=False,
            dad_source=injection.get('dad_source') or 'sense identificar',
            dad_file=str((injection.get('dad') or {}).get('path') or '').replace(chr(92),'/').split('/')[-1])
        if r.get('t_doc') is None or not len(r['t_doc']):
            issue(r,'Sense eix DOC',True)
            continue
        if clock is not None and row is not None and 0 <= int(row)-8 < len(clock):
            first = int(row)-8
            zero = float(clock[first]-r['t_doc'][0])
            r['_clock_gaps'] = [(float(clock[k]-zero),float(clock[k+1]-zero)) for k in gap_indices]
            segment = clock[first:first+len(r['t_doc'])]
            if not np.isfinite(segment).all() or (np.diff(segment)<=0).any():
                issue(r,"Rellotge TOC sense resolució suficient",True)
                continue
            if p.get('t_hplc') is not None and p.get('inj_idx') is not None:
                m.update(origin_s=(zero-p['t_hplc'])*60, line=p['inj_idx'])
        try:
            ready.append((r, prepare(r,cfg,opt), opt))
        except ValueError as exc:
            issue(r,str(exc),True)
    delays = [d[-1] for _,d,_ in ready if d[-1] is not None]
    lag = float(np.median(delays)) if delays else None
    ref = float(np.median([d[3]['maximum'] for _,d,_ in ready])) if ready else None
    for r,d,opt in ready:
        try:
            measure(r,d,cfg,opt,lag,ref)
        except ValueError as exc:
            issue(r,str(exc),True)


def compare_local(reps):
    import pandas as pd
    from hpsec_analyze import compare_replicas
    if len(reps) > 2:
        for r in reps:
            issue(r,'Cal revisar el grup de més de dues rèpliques')
        return dict(warnings=['Grup de més de dues rèpliques'],doc=None,diff=None)
    if len(reps) != 2 or any(r['local_khp']['blocked'] for r in reps):
        return None
    data = []
    for n,r in enumerate(reps):
        m = r['local_khp']
        def crop(t,y,peak):
            t = np.asarray(t)
            v = np.asarray(y)-np.interp(t,peak['anchors'],peak['levels'])
            idx = (t >= peak['start']) & (t <= peak['end'])
            return t[idx],v[idx]
        y = r.get('y_doc_repaired')
        t,z = crop(r['t_doc'], r['y_doc'] if y is None else y,m['doc'])
        u,v = crop(r['t_dad'],r['y_dad_254'],m['uv'])
        timeline = dict(sequence=r.get('filepath',''),line=m.get('line',n+1),origin_s=m.get('origin_s',0),shift_s=0,issues=[])
        data.append(dict(processed=True,t_doc=t,y_doc_net=z,provenance=dict(timeline=timeline),
                         df_dad=pd.DataFrame({'time (min)':u,'254':v}),
                         areas={'DOC':{'total':r['area']},'A254':{'total':r['a254_area']}}))
    pair = compare_replicas(*data,mode='BP' if reps[0]['is_bp'] else 'COLUMN')
    a,b = pair['doc'],pair['dad']
    warnings = a['warnings']+b['warnings']
    if not all('origin_s' in r['local_khp'] for r in reps):
        warnings.append('Falta el rellotge HPLC')
    if a['pearson'] is None or b['pearson_254'] is None:
        warnings.append('No es pot valorar la concordança')
    if warnings:
        for r in reps:
            issue(r,"Revisar la concordança de les rèpliques")
    return dict(doc=a['pearson'],dad=b['pearson_254'],diff=a['area_diff_pct'],
                diff_uv=b['area_diff_pct'],residual_s=a['timeline'].get('residual_s'),warnings=warnings)



def previous_selection(entries, peaks, conc, volume, usable):
    """Recupera només la tria explícita d'un conjunt d'injeccions idèntic."""
    def signature(items):
        return [(p.get('name'), p.get('replica'), p.get('area'), p.get('repaired'),
                 p.get('local_khp')) for p in items]
    matches = [e for e in entries if e.get('conc_ppm') == conc and e.get('volume_uL') == volume
               and (e.get('selection') or {}).get('is_manual')
               and signature(e.get('direct_peaks',[])) == signature(peaks)]
    if len(matches) != 1:
        return None
    choice = matches[0]['selection']
    valid = {r['replica_num'] for r in usable}
    if choice.get('method') in ['average'] + [f'R{i}' for i in valid] and set(choice['selected_replicas']) <= valid:
        return choice
    return None


def restore_decision(entry, previous):
    """No reutilitzar una aprovació si han canviat les dades o els avisos."""
    peaks = entry.get('direct_peaks') or []
    if not peaks or not all(p.get('local_khp') for p in peaks):
        return
    keys = ('seq_name', 'mode', 'conc_ppm', 'volume_uL')
    matches = [e for e in previous if all(e.get(k)==entry.get(k) for k in keys)]
    if not matches or not any(e.get('decision') in ('acceptada','rebutjada') or e.get('review_reason') or
                              (e.get('selection') or {}).get('is_manual') for e in matches):
        return
    entry['decision'] = 'pendent'
    if len(matches) != 1:
        return
    old = matches[0]
    choice = entry.get('selection') or {}
    prior = old.get('selection') or {}
    if (old.get('seq_date') != entry.get('seq_date') or old.get('direct_peaks') != peaks
            or old.get('area') != entry.get('area')
            or any(prior.get(k) != choice.get(k) for k in ('method','selected_replicas'))):
        entry['review_reason'] = "El resultat ha canviat des de la decisió anterior"
        return
    if old.get('decision')=='pendent' and old.get('review_reason'):
        entry['review_reason'] = old['review_reason']
    if choice.get('is_manual'):
        for k in ('changed_by','changed_date','previous_method'):
            if k in prior:
                choice[k] = prior[k]
    if old.get('decision')=='rebutjada' or (old.get('decision')=='acceptada'
            and entry.get('valid_for_calibration') and not entry.get('peak_blocked')
            and choice.get('selected_replicas')):
        for k in ('decision','decision_by','decision_date'):
            if k in old:
                entry[k] = old[k]
