"""Rellotges DOC. Les traces de la rèplica són immutables per a aquest mòdul."""
from datetime import datetime, timedelta
from itertools import combinations
import numpy as np
from hpsec_config import get_config
from hpsec_native import is_native, areas as native_areas


def limits():
    return get_config().get("temporal_model")


def axis(rep):
    return (rep.get("provenance") or {}).get("timeline") or {}


def attach(imported, groups, mode):
    """Enllaça la línia HPLC amb les files finals, després de les reassignacions."""
    al = imported.get("bp_alignment") or {}
    toc = np.asarray((al.get("toc_continuous") or {}).get("t", []), float)
    missing = set(al.get("missing_clock_rows", []))
    ref = al.get("t0_clock")
    index = {p["line"]: p for p in al.get("per_injection", []) if p.get("line") is not None}
    cfg = limits()
    seq = imported.get("seq_name") or imported.get("seq_path")
    spans = []
    for name, replicas in groups.items():
        for key, rep in replicas.items():
            line = rep.get("injection_index")
            inj = index.get(line, {})
            src = ((imported.get("samples", {}).get(name, {}).get("replicas") or {})
                   .get(str(key), {}))
            raw = src.get("direct") or {}
            prov = rep.setdefault("provenance", {})
            applied = prov.get("alignment") or {}
            shift = float(applied.get("shift_direct_min" if rep.get("is_dual") else "shift_min") or 0)*60
            errors = []
            item = prov["timeline"] = dict(version=1, sequence=seq, line=line, shift_s=shift,
                                           issues=errors, mode=mode, clock=ref, origin_s=None)
            if rep.get("is_uib_only") or rep.get("direct_estimated_from_uib") or rep.get("recovered_from_uib"):
                errors.append("Sense DOC Direct mesurat")
                continue
            if (not inj or inj.get("sample") != name or str(inj.get("replica")) != str(key)
                    or not ref or not seq or inj.get("t_hplc") is None):
                errors.append("Falta la correspondència HPLC")
                continue
            first, last = raw.get("row_start"), raw.get("row_end")
            if not first or not last:
                errors.append("Sense files TOC")
                continue
            start, end = int(first)-8, int(last)-8
            item.update(first=int(first), last=int(last))
            if not 0 <= start < end < len(toc):
                errors.append("Interval TOC fora del registre")
                continue
            spans.append(item)
            clock = toc[start:end+1]*60
            t = np.asarray(rep.get("t_doc"), float)*60
            inj_s = float(inj["t_hplc"])*60
            if (not np.isfinite(clock).all() or not np.isfinite(inj_s)
                    or np.any(np.diff(clock)<=0) or any(first<=i<=last for i in missing)
                    or raw.get("toc_minute_precision") or t.ndim != 1 or not t.size
                    or len(t)>len(clock) or not np.allclose(t, clock[:len(t)]-clock[0],rtol=0,
                                                           atol=cfg["clock_precision_s"])):
                errors.append("Rellotge incomplet o reconstruït")
                continue
            # Recuperar mostres natives només si reprodueixen EXACTAMENT la
            # traça actual. Una reparació o composició no es pot desfer aquí.
            native = raw.get("y_net")
            rep.pop("y_doc_clock",None)
            if shift and native is not None and rep.get("y_doc_net") is not None:
                native = np.asarray(native,float)
                if native.shape==t.shape and np.allclose(
                        np.interp(t,t+shift,native,left=0,right=0),rep["y_doc_net"]):
                    rep["y_doc_clock"] = native.copy()
                    if rep.get("sample_type")=="SAMPLE" and not rep.get("timeout_composition") and rep.get("y_doc_net_original") is None:
                        # El diagnòstic anterior és auxiliar. A partir de la selecció,
                        # conservar la intensitat i traslladar només els temps.
                        item["native_doc"] = True
                        rep["y_doc_net"] = native.copy()
                        if (rep.get("areas") or {}).get("DOC"):
                            rep["areas"]["DOC"] = native_areas(rep,t/60,native,mode)
                elif rep.get("sample_type")=="SAMPLE":
                    errors.append("DOC natiu incompatible amb el retard")
            elif shift and rep.get("sample_type")=="SAMPLE":
                errors.append("Falta el DOC natiu per al retard")
            base = datetime.fromisoformat(ref)
            item.update(origin_s=round(float(clock[0]-inj_s), 6),
                        injection=(base+timedelta(seconds=inj_s)).isoformat(),
                        window=(base+timedelta(seconds=float(clock[0]))).isoformat(),
                        stop=(base+timedelta(seconds=float(clock[len(t)-1]))).isoformat(),
                        n=len(t), cadence_s=float(np.median(np.diff(t))) if len(t)>1 else None)
            if mode == "COLUMN" and abs(shift)>cfg["anchor_review_s"]:
                errors.append("Revisar l'ancoratge KHP")
    spans.sort(key=lambda i:i["line"])
    for a,b in combinations(spans, 2):
        if max(a["first"],b["first"]) <= min(a["last"],b["last"]):
            for r in (a,b):
                if "Solapament o ordre TOC" not in r["issues"]:
                    r["issues"].append("Solapament o ordre TOC")
    # No atribuir una finestra repetida al conjunt de la seqüència.
    ordered = [i for i in spans if "Solapament o ordre TOC" not in i["issues"]]
    if any(a["first"]>=b["first"] for a,b in zip(ordered,ordered[1:])):
        for item in ordered:
            item["issues"].append("Cronologia TOC inconsistent")
    offsets = [i["origin_s"] for i in spans if i["origin_s"] is not None]
    if offsets:
        center = np.median(offsets)
        for i in spans:
            if i["origin_s"] is not None and abs(i["origin_s"]-center)>cfg["origin_review_s"]:
                i["issues"].append("Origen incompatible amb la seqüència")


def issues(rep):
    a = axis(rep)
    if not a:
        return ["Anàlisi sense rellotge. Torneu a analitzar"]
    reasons = list(a.get("issues", []))
    if a.get("origin_s") is None and not reasons:
        reasons.append("Falta l'origen")
    if (rep.get("provenance", {}).get("alignment") or {}).get("window_misses_own_peak"):
        reasons.append("Pic fora de la finestra")
    return reasons


def _inputs(reps, cfg):
    stamps = [axis(r) for r in reps]
    errors = [msg for r in reps for msg in issues(r)]
    if errors:
        raise ValueError(" · ".join(dict.fromkeys(errors)))
    if len({a["sequence"] for a in stamps}) != 1 or len({a["line"] for a in stamps}) != len(reps):
        raise ValueError("Injeccions incompatibles")
    if np.ptp([a["shift_s"] for a in stamps]) > cfg["clock_precision_s"]:
        raise ValueError("Alineacions incompatibles")
    traces = []
    for rep, stamp in zip(reps, stamps):
        t = np.asarray(rep.get("t_doc"),float)*60
        y = np.asarray(rep.get("y_doc_net"),float)
        if (t.ndim!=1 or len(t)<cfg["min_points"] or t.shape!=y.shape
                or not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t)<=0)
                or len(t)!=stamp.get("n",len(t))):
            raise ValueError("Traça temporal invàlida")
        delta = stamp["origin_s"] - stamps[0]["origin_s"]
        gap = cfg["gap_factor"] * np.median(np.diff(t))
        native = rep.get("y_doc_clock")
        shift = stamp["shift_s"]
        if is_native(rep) and not rep.get("timeout_composition"):
            t,shift = t+shift,0.
        elif native is not None and not rep.get("timeout_composition") and rep.get("y_doc_net_original") is None and not rep.get("irregular_top_direct_repaired"):
            native = np.asarray(native,float)
            if native.shape==t.shape and np.allclose(np.interp(t,t+shift,native,left=0,right=0),y):
                # Traslladar els temps, no tornar a interpolar la intensitat.
                # Els buits viatgen amb el senyal una sola vegada.
                t, y, shift = t+shift, native, 0.
        traces.append((t+delta,y,gap,shift))
    return traces


def _valid(grid, t, gap):
    ok = (grid>=t[0]) & (grid<=t[-1])
    for i in np.flatnonzero(np.diff(t)>gap):
        ok &= (grid<=t[i]) | (grid>=t[i+1])
    return ok


def _mask(grid, traces):
    ok = np.ones(grid.size, dtype=bool)
    for t,_,gap,shift in traces:
        ok &= _valid(grid,t,gap)
        if shift:
            # La calibració ja ha mogut la intensitat. Evitar el farciment de vores i buits.
            ok &= _valid(grid-shift,t,gap)
    return ok


def _corr(x,y):
    x,y = x-x.mean(),y-y.mean()
    den = np.linalg.norm(x)*np.linalg.norm(y)
    if not den:
        raise ValueError("Senyal constant")
    return float(np.clip(x@y/den,-1,1))


def compare(a,b):
    """Pearson al rellotge mesurat. El residual és només un diagnòstic."""
    cfg = limits()
    info = dict(usable=False, reason="", residual_s=None, pearson=None)
    try:
        traces = _inputs([a,b],cfg)
        (t,x,_,_), (u,y,gap,shift) = traces
        delta = axis(b)["origin_s"]-axis(a)["origin_s"]
        step = cfg["grid_s"]
        grid = np.arange(np.ceil(max(t[0],u[0])/step),np.floor(min(t[-1],u[-1])/step)+1)*step
        support = grid[_mask(grid,traces)]
        info.update(delta_s=delta, points=len(support), grid_s=step,
                    coverage=min(1.,len(support)*step/min(np.ptp(t),np.ptp(u))))
        if len(support)<cfg["min_points"] or info["coverage"]<cfg["min_coverage"]:
            raise ValueError("Cobertura comuna insuficient")
        for tx,z,_,_ in traces:
            if np.min(abs(support-tx[z.argmax()]))>step:
                raise ValueError("Màxim sense cobertura comuna")
        xx = np.interp(support,t,x)
        info["pearson"] = _corr(xx,np.interp(support,u,y))
        # Mateix suport per a tots els desplaçaments de prova.
        radius = cfg["search_s"]
        keep = _valid(support-radius,u,gap) & _valid(support+radius,u,gap)
        for base in (u,u+shift):
            keep &= (support>=base[0]+radius)&(support<=base[-1]-radius)
            for i in np.flatnonzero(np.diff(base)>gap):
                keep &= (support<=base[i]-radius)|(support>=base[i+1]+radius)
        s = support[keep]
        if len(s)<cfg["min_points"] or any(np.min(abs(s-v))>step for v in (t[x.argmax()],u[y.argmax()])):
            raise ValueError("Residual sense cobertura del pic")
        trials = range(-radius,radius+1)
        lag = max(trials,key=lambda k:(_corr(xx[keep],np.interp(s+k,u,y)),-abs(k)))
        info["residual_s"] = lag
        info["search_limit_s"] = radius
        info["edge"] = abs(lag)==radius
        if abs(lag)>cfg["reference_s"]:
            raise ValueError("Revisió temporal prioritària" if abs(lag)>cfg["review_s"] else "Revisar el residual")
        info["usable"] = True
    except ValueError as exc:
        info["reason"] = str(exc)
    return info


def mean_trace(reps):
    """Unió de nusos natius sobre suport comú. Cap extrapolació ni pont entre segments."""
    cfg = limits()
    reps = sorted(reps,key=lambda r:axis(r)["line"])
    traces = _inputs(reps,cfg)
    grid = np.unique(np.concatenate([t for t,*_ in traces]).round(9))
    grid = grid[_mask(grid,traces)]
    if len(grid)<cfg["min_points"]:
        raise ValueError("Sense suport per a la mitjana")
    cuts = np.flatnonzero(~_mask((grid[:-1]+grid[1:])/2,traces))+1
    segments = []
    for s in np.split(grid,cuts):
        if len(s)<2:
            continue
        v = np.mean([np.interp(s,t,y) for t,y,_,_ in traces],axis=0)
        segments.append(dict(t_min=(s/60).tolist(),doc=v.tolist()))
    duration = sum((p["t_min"][-1]-p["t_min"][0])*60 for p in segments)
    if duration < cfg["min_coverage"]*min(np.ptp(t) for t,*_ in traces):
        raise ValueError("Cobertura conjunta insuficient")
    if not segments:
        raise ValueError("Sense segments comuns")
    gaps = []
    fractions = list(get_config().get_all_fractions())
    for left, right in zip(segments, segments[1:]):
        start, end = left["t_min"][-1], right["t_min"][0]
        zones = [name for name, bounds in fractions
                 if bounds["start"] < end and bounds["end"] > start]
        gaps.append(dict(start_min=start, end_min=end, duration_s=(end-start)*60,
                         fractions=zones if axis(reps[0]).get("mode","").upper()=="COLUMN" else []))
    return dict(reference_line=axis(reps[0])["line"], method="union_linear",
                duration_s=duration, segments=segments, gaps=gaps,
                missing_internal_s=sum(g["duration_s"] for g in gaps))


def describe(doc):
    info = doc.get("timeline") or {}
    if not info:
        return ""
    text = info.get("reason") or "Rellotge verificat"
    if "delta_s" in info:
        text += f" · Δ inici {info['delta_s']:+g} s · cobertura {info['coverage']:.1%}"
    if info.get("residual_s") is not None:
        text += f" · residual {info['residual_s']:+g} s"
        if info.get("edge"):
            text += " (límit de cerca)"
    return text


def shifted_timeouts(rep, delta_min):
    """Projectar les marques sense editar els diagnòstics de la rèplica."""
    data = dict(rep.get("timeout_info") or {})
    events = []
    for event in data.get("timeouts") or []:
        item = dict(event)
        for key in ("affected_start_min","affected_end_min","t_start_min","t_end_min","t_min"):
            if item.get(key) is not None:
                item[key] += delta_min
        events.append(item)
    if data.get("t_positions") is not None:
        data["t_positions"] = [v+delta_min for v in data["t_positions"]]
    return dict(data, timeouts=events)


def integrate_mean(trace, mode="COLUMN"):
    """Integrar cada tram per separat, sense unir els extrems dels buits."""
    if mode.upper() == "COLUMN":
        from hpsec_windows import integrate_windows
        return integrate_windows(trace["segments"])
    from hpsec_analyze import _legacy_fractions
    parts = [_legacy_fractions(p["t_min"],p["doc"]) for p in trace["segments"]]
    result = {k:sum(p[k] for p in parts) for k in parts[0] if not k.endswith("_pct")}
    parents = {k:v[0] for k,v in get_config().get_all_subzones().items()}
    for key in parts[0]:
        if key.endswith("_pct"):
            name = key[:-4]
            base = result.get(parents.get(name,"total"), 0.)
            result[key] = 100*result[name]/base if base>0 else 0.
    return result


def display_delta(first, other):
    """Minuts respecte de la primera finestra. Una traça no verificada queda local."""
    if first is other or issues(first) or issues(other):
        return None
    a,b = axis(first),axis(other)
    if a["sequence"]!=b["sequence"] or a["shift_s"]!=b["shift_s"]:
        return None
    return (b["origin_s"]-a["origin_s"])/60


def optical_pair(t,x,u,y):
    """Comparació diagnòstica d'una mateixa longitud d'ona. Mai modificar el DAD."""
    cfg = limits()
    if any(len(v)<cfg["min_points"] or not np.isfinite(v).all() for v in (t,x,u,y)):
        return None
    s = t if len(t)<=len(u) else u
    for v in (t,u):
        if np.any(np.diff(v)<=0):
            return None
        s = s[_valid(s,v,cfg["gap_factor"]*np.median(np.diff(v)))]
    if len(s)<cfg["min_points"]:
        return None
    return np.interp(s,t,x),np.interp(s,u,y)


def view(rep, delta_min=0.):
    """Eix per a la GUI. Els buits no s'han de pintar com una mesura contínua."""
    if rep.get("t_doc") is None or rep.get("y_doc_net") is None:
        return None, None, {}
    try:
        (t,y,gap,_), = _inputs([rep],limits())
        split = np.flatnonzero(np.diff(t)>gap)+1
        t = np.insert(t,split,np.nan)/60
        y = np.insert(y,split,np.nan)
    except ValueError:
        t = np.asarray(rep["t_doc"],float)
        y = np.asarray(rep["y_doc_net"],float)
    displacement = (axis(rep).get("shift_s") or 0.)/60
    return t+delta_min, y, shifted_timeouts(rep,delta_min+displacement)


def composition_trace(first, second, t_min, intensity):
    """Trams reals del compost. Si una font falta, fer servir només l'altra."""
    cfg = limits()
    traces = _inputs([first,second],cfg)
    grid = np.asarray(t_min,float)
    y = np.array(intensity,float,copy=True)
    if grid.ndim!=1 or grid.size<2 or grid.shape!=y.shape or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):
        raise ValueError("Graella de composició incorrecta")
    # La unió de temps en minuts pot contenir dues representacions del
    # mateix instant. Convertir i normalitzar com a mean_trace.
    grid,indices = np.unique((grid*60).round(9),return_index=True)
    y = y[indices]
    a,b = [_mask(grid,[trace]) for trace in traces]
    for trace,keep in zip(traces,(a & ~b,b & ~a)):
        t,v,_,_ = trace
        y[keep] = np.interp(grid[keep],t,v)
    keep = a | b
    if not np.isfinite(y[keep]).all():
        raise ValueError("Senyal incomplet")
    grid,y = grid[keep],y[keep]
    mid = (grid[1:]+grid[:-1])/2
    valid = _mask(mid,[traces[0]]) | _mask(mid,[traces[1]])
    parts = [dict(t_min=(grid[i]/60).tolist(),doc=y[i].tolist())
             for i in np.split(np.arange(len(grid)),np.flatnonzero(~valid)+1) if len(i)>1]
    if not parts:
        raise ValueError("Sense trams vàlids")
    gaps = [[p["t_min"][-1],q["t_min"][0]] for p,q in zip(parts,parts[1:])]
    return dict(segments=parts,gaps=gaps,missing_internal_s=sum((r-l)*60 for l,r in gaps),
                only_one_points=int((a^b).sum()))


def single_trace(rep):
    """Saltar buits natius i els traslladats pel retard sense modificar la rèplica."""
    traces = _inputs([rep],limits())
    t,y,gap,shift = traces[0]
    if not np.any(np.diff(t)>gap) and not axis(rep).get("shift_s"):
        return None
    keep = _mask(t,traces)
    t,y = t[keep],y[keep]
    cuts = np.flatnonzero(~_mask((t[1:]+t[:-1])/2,traces))+1
    parts = [dict(t_min=(t[i]/60).tolist(),doc=y[i].tolist())
             for i in np.split(np.arange(len(t)),cuts) if len(i)>1]
    if not parts:
        raise ValueError("Sense trams vàlids")
    return dict(segments=parts,missing_internal_s=sum(
        (b["t_min"][0]-a["t_min"][-1])*60 for a,b in zip(parts,parts[1:])))
