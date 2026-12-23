"""Lectura local de Verificar. L'ajust no crea ni activa cap referència."""
from pathlib import Path
from math import isfinite

from hpsec_khp import controls


def calibration_run(name, groups):
    return ("CAL" in Path(name or "").name.upper().split("_")
            and any(g.get("sample_type",g.get("type")) == "KHP" for g in groups.values())
            and not any(g.get("sample_type",g.get("type")) == "SAMPLE" for g in groups.values()))


def is_calibration(data):
    return bool(data and not data.get("is_sibling_merge")
                and calibration_run(data.get("seq_name"), data.get("samples_grouped") or {}))


def local_controls(data, path):
    from hpsec_calibrate import load_local_calibrations
    if data.get("is_sibling_merge"):
        return {}
    entries = [e for e in load_local_calibrations(path)
               if e.get("seq_name") == data.get("seq_name") == Path(path).name
               and e.get("mode") == data.get("method") and e.get("cal_id")
               and isinstance((e.get("selection") or {}).get("selected_replicas"), list)
               and e.get("direct_peaks") and all(p.get("local_khp") for p in e["direct_peaks"])]
    from hpsec_khp_history import point, usable
    checked = []
    for e in entries:
        if (not usable(e) or not positive(e.get("conc_ppm")) or not positive(e.get("volume_uL"))
                or point(e) is None):
            e = dict(e, valid_for_calibration=False)
        checked.append(e)
    return controls(checked)


def positive(x):
    return type(x) in (float,int) and isfinite(x) and x > 0


def draft(groups, mode):
    """Un punt per condició. El retorn a ppm és intern a l’ajust."""
    from hpsec_calibrate import fit_calibration_from_history
    rows = []
    for name, group in groups.items():
        if group.get("sample_type") != "KHP":
            continue
        c = group.get("khp_control") or {}
        x, v, y = (c.get(k) for k in ("nominal_ppm", "volume_uL", "peak_area"))
        mass = x*v/1000 if positive(x) and positive(v) else None
        if not positive(mass):
            mass = None
        valid = (mode in ("COLUMN","BP") and c.get("decision","auto") in ("auto","acceptada")
                 and not c.get("review", True) and c.get("contributors") and mass and positive(y))
        status = "Inclòs" if valid else ("Rebutjat" if c.get("decision") == "rebutjada" else "Pendent")
        rows.append(dict(name=name, control=c, status=status, mass=mass, area=y if valid else None,
                         residual=None, back_ppm=None, bias_pct=None))
    rows.sort(key=lambda r:r["mass"] or 0)
    good = [r for r in rows if r["area"]]
    levels = len({r["mass"] for r in good})
    if levels < 2:
        return rows, None
    eligible = [dict(mode=mode,conc_ppm=r["control"]["nominal_ppm"],
                     volume_uL=r["control"]["volume_uL"],area=r["area"]) for r in good]
    fit = fit_calibration_from_history(eligible, mode=mode, per_replica=False, model="intercept")
    if (not fit.get("success") or fit["n_points"] != len(good)
            or not positive(fit["rf_mass_cal"]) or not isfinite(fit["intercept"])):
        return rows, None
    fit["n_levels"] = levels
    for r,p in zip(good,fit["points"]):
        c = r["control"]
        r["residual"] = p["residual"]
        # Conservar també els valors negatius per diagnosticar el tram baix.
        r["back_ppm"] = (r["area"]-fit["intercept"])*1000/(fit["rf_mass_cal"]*c["volume_uL"])
        r["bias_pct"] = 100*(r["back_ppm"]/c["nominal_ppm"]-1)
    return rows, fit


def with_controls(data,path):
    """La recuperació només acompanya la mateixa selecció que la va generar."""
    if data.get("is_sibling_merge"):
        return data
    fresh = local_controls(data,path)
    groups = dict(data["samples_grouped"])
    for n,g in groups.items():
        if g.get("sample_type")!="KHP":
            continue
        c = fresh.get(n) or dict(review=True,decision="pendent")
        q = g.get("quantification") or {}
        old = q.get("khp_control") or {}
        keys = ("cal_id","contributors","peak_area","volume_uL","nominal_ppm","decision","review")
        if not c.get("cal_id") or any(c.get(k)!=old.get(k) for k in keys):
            q = None
        groups[n]=dict(g,khp_control=c,quantification=q)
    return dict(data,samples_grouped=groups)


def verified_run(imported,path):
    """Una CAL pura es pot consultar directament des de Verificar."""
    if not imported or not path or imported.get("is_sibling_merge"):
        return None
    from gui.models.decisions import same_sequence
    if not same_sequence(imported.get("seq_path"),path):
        return None
    samples=imported.get("samples") or {}
    name=Path(path).name
    if not calibration_run(name,samples) or set(imported.get("valid_samples") or [])-set(samples):
        return None
    if imported.get("method") not in ("BP","COLUMN"):
        return None
    groups={n:{"sample_type":g.get("sample_type",g.get("type"))} for n,g in samples.items()}
    return dict(seq_name=name,seq_path=path,method=imported["method"],samples_grouped=groups)
