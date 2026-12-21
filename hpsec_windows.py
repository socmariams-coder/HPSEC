"""Partició de la traça DOC de COLUMN sense extrapolar ni enllaçar segments."""
from math import fsum, isfinite
import numpy as np
from scipy.integrate import trapezoid
from hpsec_config import get_config


def _bounds(spec):
    if isinstance(spec, dict):
        return spec["start"], spec["end"]
    return tuple(spec)


def _check(windows, parent=None):
    prev = None
    for lo, hi in sorted(windows.values()):
        if not (isfinite(lo) and isfinite(hi) and lo < hi):
            raise ValueError("Límits de fracció no vàlids")
        if prev is not None and lo < prev:
            raise ValueError("Finestres superposades")
        if parent and (lo < parent[0] or hi > parent[1]):
            raise ValueError("Subzona fora de la fracció")
        prev = hi


def integrate_windows(segments, config=None, exclude_from_total=None):
    """Integrar la poligonal positiva. Les zones sense suport només aporten temps absent."""
    cfg = get_config()
    supplied = (config or {}).get("time_fractions")
    specs = supplied or dict(cfg.get_all_fractions())
    windows = {name: _bounds(spec) for name, spec in specs.items()}
    if not windows:
        raise ValueError("No hi ha finestres DOC configurades")
    _check(windows)
    children, parents = {}, {}
    defaults = dict(cfg.get_all_fractions())
    for name, spec in specs.items():
        if not isinstance(spec, dict):
            spec = defaults.get(name, {})
            if not spec or _bounds(spec) != windows[name]:
                continue
        sub = {k: _bounds(v) for k,v in (spec.get("subzones") or {}).items()}
        _check(sub, windows[name])
        if set(sub).intersection(windows) or set(sub).intersection(children):
            raise ValueError("Nom de subzona duplicat")
        children.update(sub)
        parents.update(dict.fromkeys(sub, name))
    intervals = {**windows, **children}
    ordered = sorted(windows.values())
    first, last = ordered[0][0], ordered[-1][1]
    between = [(a[1],b[0]) for a,b in zip(ordered,ordered[1:]) if a[1] < b[0]]
    areas = dict.fromkeys(intervals, 0.)
    minutes = dict.fromkeys(intervals, 0.)
    totals, gaps = [], []
    before = after = internal = 0.
    previous = None
    for segment in segments:
        t = np.asarray(segment["t_min"], dtype=float)
        y = np.maximum(np.asarray(segment["doc"], dtype=float), 0.)
        if (t.ndim != 1 or len(t)<2 or t.shape != y.shape or not np.isfinite(t).all()
                or not np.isfinite(y).all() or np.any(np.diff(t)<=0)
                or (previous is not None and t[0]<previous)):
            raise ValueError("Segment DOC no vàlid o superposat")
        if previous is not None and t[0]>previous:
            gaps.append((previous,float(t[0])))
        previous = float(t[-1])
        totals.append(float(trapezoid(y,t)))

        def part(lo,hi):
            left, right = max(lo,t[0]), min(hi,t[-1])
            if right <= left:
                return 0., 0.
            i,j = np.searchsorted(t,left,side="right"),np.searchsorted(t,right)
            x = np.concatenate(([left],t[i:j],[right]))
            z = np.concatenate(([np.interp(left,t,y)],y[i:j],[np.interp(right,t,y)]))
            return float(trapezoid(z,x)), float(right-left)

        for name,(lo,hi) in intervals.items():
            value,duration = part(lo,hi)
            areas[name] += value
            minutes[name] += duration
        before += part(t[0],first)[0]
        after += part(last,t[-1])[0]
        internal += fsum(part(lo,hi)[0] for lo,hi in between)

    if not totals:
        raise ValueError("Sense segments DOC")
    excluded = set(exclude_from_total or ())
    if not excluded.issubset(windows):
        raise ValueError("Exclusió fora de les fraccions principals")
    areas["total_all"] = fsum(totals)
    areas["total"] = areas["total_all"] - fsum(areas[k] for k in excluded)
    if excluded:
        areas["excluded_fractions"] = sorted(excluded)
    for name in intervals:
        base = areas[parents.get(name,"total")]
        areas[name+"_pct"] = 100. * areas[name]/base if base>0 else 0.
    areas["window_balance"] = dict(
        before=before, after=after, between=internal, bounds=intervals,
        measured_min=minutes, gaps_min=gaps,
        missing_internal_min={k:fsum(max(0.,min(b,hi)-max(a,lo)) for a,b in gaps)
                              for k,(lo,hi) in intervals.items()},
        subzone_remainder={p:max(0.,areas[p]-fsum(areas[k] for k in children if parents[k]==p))
                           for p in set(parents.values())})
    return areas
