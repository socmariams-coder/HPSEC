"""Decisió DOC i procedència. Cap canvi al registre des d'aquest mòdul."""
from functools import lru_cache
from datetime import date
from itertools import combinations
from math import isfinite
from statistics import mean, stdev


def _parameters(cal, method):
    import hpsec_calibrate as hc
    m = hc._extract_rf_from_cal(cal, method, "direct")
    model = cal.get("model")
    b = cal.get("intercept")
    if isinstance(b, dict):
        b = b.get("direct", b)
        b = b.get(method) if isinstance(b, dict) else None
    if model == "origin" and b is None:
        b = 0
    if model not in (None, "origin", "intercept") or (model == "origin" and b != 0):
        return None
    if not all(type(v) in (int, float) and isfinite(v) for v in (m,b)) or m <= 0:
        return None
    return m, b


@lru_cache(maxsize=128)
def _origin_date(folder, stamps):
    import hpsec_calibrate as hc
    return hc.get_seq_acquisition_date(folder)


def _origins(names):
    """Dates mesurades de registres antics sense data per mode."""
    from pathlib import Path
    import hpsec_calibrate as hc
    from hpsec_config import get_config
    folders = get_config().get("paths","data_folders") or []
    dates = {}
    for name in names:
        if not name or Path(name).name != name or name in (".",".."):
            return {}
        matches = [Path(folder)/name for folder in folders if (Path(folder)/name).is_dir()]
        if len(matches) != 1:
            return {}
        folder = matches[0]
        files = [*folder.glob("*.xlsx"),folder/"CHECK"/"data"/"import_manifest.json"]
        stamps = tuple((f.name,f.stat().st_mtime_ns,f.stat().st_size) for f in files if f.is_file())
        dates[name] = _origin_date(str(folder),stamps)
    return dates


def curve_context(path, mode, seq_date=None, approval=None, *, recorded=False, reference=None):
    """Separar l'adquisició, la creació de la recta i la seva vigència."""
    import hpsec_calibrate as hc
    from pathlib import Path
    method = (mode or "").lower()
    acquired = hc.get_seq_acquisition_date(path) if path and not recorded else None
    day = str(acquired or seq_date or "")[:10]
    ref = reference if reference is not None else (hc.load_calibration_reference() or {})
    ctx = dict(sequence=Path(path).name if path else None, acquired=day, mode=method, status="blocked", regime_id=None)
    def block(reason):
        return dict(ctx, reason=reason)
    if not ctx["sequence"]:
        return block("Seqüència desconeguda")
    if method not in ("column", "bp"):
        return block("Mètode desconegut")
    try:
        date.fromisoformat(day)
    except ValueError:
        return block("Data d'adquisició desconeguda")
    matches = [r for r in ref.get("regimes", []) if r.get("start_date") and r["start_date"] <= day
               and (not r.get("end_date") or day <= r["end_date"])]
    if len(matches) > 1:
        return block("Règims solapats")
    regime = hc.get_regime_for_date(day, ref)
    if not regime:
        return block("Adquisició sense règim assignat")
    rid = ctx["regime_id"] = regime["regime_id"]
    from hpsec_incidents import holds
    pending = holds(ref, ctx["sequence"])
    # En tancar una incidència, no recuperar ppm anteriors a la revisió.
    reviews = [i["id"] for i in ref.get("incidents", [])
               if i["sequence"].casefold() == ctx["sequence"].casefold()
               and any(e["impact"] == "hold" for e in i["history"])]
    if reviews:
        ctx["reviews"] = reviews
    if pending:
        ctx["incidents"] = [i["id"] for i in pending]
        return block("Incidència oberta. " + " · ".join(i["observation"] for i in pending))
    eligible = []
    rejected = []
    for c in ref.get("calibrations", []):
        if c.get("signal_scope", "direct") != "direct" or not c.get("id"):
            continue
        if c.get("applies_to") and method not in c["applies_to"]:
            continue
        end = (c.get("end_by_mode") or {}).get(method,c.get("valid_to"))
        if c.get("is_active") is False and not end:
            continue
        try:
            date.fromisoformat(c.get("valid_from") or "")
            if end and date.fromisoformat(end) < date.fromisoformat(c["valid_from"]):
                continue
        except (ValueError, TypeError):
            continue
        src = c.get("source") or {}
        info = (src.get("per_mode") or c.get("source_per_mode") or {}).get(method) or {}
        sources = info.get("seq_references", src.get("seq_references")) or []
        if isinstance(sources, str):
            sources = [sources]
        if any(holds(ref, name) for name in sources):
            rejected.append("Incidència oberta a la calibració d’origen")
            continue
        reg = info.get("regime_id", c.get("regime_id"))
        if not reg or reg != rid:
            continue
        origin = info.get("acquired") if info else src.get("acquired")
        dates = info.get("source_dates") or src.get("source_dates") or {}
        if dates and set(dates) != set(sources):
            rejected.append("Procedència incompleta dels patrons")
            continue
        if not dates and sources and (not origin or len(sources)>1):
            dates = _origins(sources)
        if sources and (not origin or len(sources)>1) and not dates:
            rejected.append("No es pot verificar l’origen dels patrons")
            continue
        try:
            days = [date.fromisoformat(d).isoformat() for d in (dates.values() if dates else [origin] if origin else [])]
        except (ValueError,TypeError):
            rejected.append("Data del patró no vàlida")
            continue
        if origin and dates and max(days) != origin:
            rejected.append("Data de calibració incoherent")
            continue
        if any([r.get("regime_id") for r in ref.get("regimes", [])
                if r.get("start_date") and r["start_date"] <= d
                and (not r.get("end_date") or d <= r["end_date"])] != [rid] for d in days):
            rejected.append("Patró fora del règim de la mostra")
            continue
        if src.get("type")=="khp_selection":
            from hpsec_curve_mix import valid_sources
            if not valid_sources(src,ref,rid):
                rejected.append("Ha canviat un patró de la recta. Cal revisar la calibració.")
                continue
        if not isinstance(c.get("rf_mass_cal"), dict) and str(c.get("mode") or "").lower() != method:
            continue
        params = _parameters(c, method)
        if not params:
            rejected.append("Model incomplet o coeficients no vàlids")
            continue
        slope, offset = params
        source_reviews = [i for i in ref.get("incidents", [])
                          if i["sequence"].casefold() in {n.casefold() for n in sources}]
        eligible.append(dict(ctx, id=c["id"], rf=slope, intercept=offset,
                             created=(c.get("metadata") or {}).get("created_date"),
                             valid_from=c["valid_from"], valid_to=end, source_dates=dates,
                             source_date=max(days,default=None) if len(set(days))<=1 else None,
                             last_source_date=max(days,default=None), sources=sources,
                             source_reviews=source_reviews, model=c.get("model")))
    current = [c for c in eligible if max(c["valid_from"], c["last_source_date"] or "") <= day
               and (not c["valid_to"] or day <= c["valid_to"])]
    if len(current) == 1:
        return dict(current[0], status="applicable", reason="Recta vigent del règim")
    if len(current) > 1:
        return block("Més d'una recta vigent. Revisa les dates")
    later = [c for c in eligible if day < max(c["valid_from"], c["last_source_date"] or "")
             and (not c["valid_to"] or day <= c["valid_to"])]
    if not eligible and rejected:
        return block(rejected[0])
    if len(later) != 1:
        return block("Diverses rectes posteriors. Cal revisar-les" if later
                     else "Sense recta compatible amb el règim i el mètode")
    chosen = later[0]
    if approval and approval.get("curve") == chosen and str(approval.get("reason") or "").strip():
        return dict(chosen, status="retrospective", reason=approval["reason"], approval=approval)
    return dict(chosen, status="review", reason="Recta posterior del mateix règim. Cal confirmar-la")


def approval_for(ctx, reason):
    from datetime import datetime
    if ctx["status"] != "review" or not reason.strip():
        raise ValueError("Cal una recta del mateix règim i un motiu")
    signature = dict(ctx, status="blocked")
    signature.pop("reason")
    return dict(curve=signature, reason=reason.strip(), timestamp=datetime.now().isoformat())


def selected_doc(group):
    reps = group.get("replicas") or {}
    key = str((group.get("selected") or {}).get("doc", "none"))
    if key.lower() == "comp":
        matches = [k for k, r in reps.items() if r.get("timeout_composition")]
        if len(matches) != 1:
            return key, {}
        key = matches[0]
    return key, reps.get(key) or {}


def final_doc(group):
    """Àrees de la decisió DOC, inclosa la mitjana en temps comú."""
    q = group.get("quantification") or {}
    if q.get("decision"):
        return q.get("doc_areas") or {}
    return (selected_doc(group)[1].get("areas") or {}).get("DOC") or {}


def _excluded(rep):
    from hpsec_warnings import ANOMALY_CATALOG
    if rep.get("is_outlier"):
        return "outlier"
    if rep.get("processed") is False:
        return "no processada"
    for a in rep.get("anomalies") or []:
        if isinstance(a, str):
            a = {"code": a}
        if not isinstance(a, dict) or a.get("repaired") or a.get("dismissed"):
            continue
        if a.get("invalidates") or ANOMALY_CATALOG.get(a.get("code"), {}).get("invalidates"):
            return a.get("code") or "invalidada"
    return ""


def _agree(reps, mode):
    from hpsec_analyze import compare_replicas, _get_warning_thresholds
    limits = _get_warning_thresholds()
    for a, b in combinations(reps, 2):
        doc = compare_replicas(a, b, mode=mode)["doc"]
        if not ((doc.get("timeline") or {}).get("usable") and doc["pearson"] >= limits["pearson"]
                and doc["area_diff_pct"] <= limits["area_diff"]
                and all(v <= limits["frac_diff"] for v in doc["fraction_diff_pct"].values())):
            return False
    return True


def _avg(items):
    return {k: mean(d[k] for d in items) for k in set.intersection(*(set(d) for d in items))
            if all(isinstance(d[k], (float, int)) and isfinite(d[k]) for d in items)}


def choose_doc(group, choice):
    """Canvi explícit. Restaurar les fonts abans de sortir de la composició."""
    selected = group.setdefault("selected", {})
    reps = group.get("replicas") or {}
    if choice not in ("auto","none") and choice not in reps:
        raise ValueError("Rèplica DOC desconeguda")
    for rep in reps.values():
        comp = rep.get("timeout_composition")
        if not comp:
            continue
        saved = comp.get("before") if isinstance(comp,dict) else None
        if not saved or rep.get("y_doc_net_pre_composition") is None:
            raise ValueError("Composició antiga sense còpia completa. Torna a analitzar.")
        rep["y_doc_net"] = rep.pop("y_doc_net_pre_composition")
        rep["areas"]["DOC"] = saved["areas"]
        rep["anomalies"] = saved["anomalies"]
        rep["timeout_in_peak"] = saved["timeout"]
        group["sample_valid"] = saved["valid"]
        group["repaired"] = saved["repaired"]
        rep.pop("timeout_composition")
    if choice == "auto":
        selected.pop("doc_manual",None)
        selected["doc"] = selected.pop("doc_before_manual",selected.get("doc"))
    else:
        selected.setdefault("doc_before_manual",selected.get("doc"))
        selected.update(doc=choice,doc_manual=True)
    group["quantification"] = None


def resolve_signal(group, mode, skip=False):
    """Decidir la traça abans d'aplicar cap recta. No modifica la mostra."""
    from hpsec_temporal import issues, mean_trace
    selected = group.get("selected") or {}
    key, chosen = selected_doc(group)
    reps = group.get("replicas") or {}
    data, rejected = {}, {}
    q = dict(decision="pending", selected_replica=None, requested_replica=selected.get("doc"),
             dad_replica=selected.get("dad"), per_replica=data, excluded_replicas=rejected,
             doc_areas={}, contributors=[])
    def stop(reason, state="pending"):
        return dict(q, reason=reason, decision=state)
    skip = skip or group.get("skip_quantification") or group.get("exclude_from_quantification")
    if skip or group.get("analysis_type") == "light" or group.get("sample_type") == "CONTROL":
        return stop("Exclosa de la quantificació", "excluded")
    if key.lower() in ("none", "cap", ""):
        return stop("Cap rèplica DOC", "excluded" if "doc" in selected else "pending")
    for rk, r in reps.items():
        bad = _excluded(r)
        area = ((r.get("areas") or {}).get("DOC") or {}).get("total")
        vol = r.get("inj_volume")
        if bad or not area or not isfinite(area) or area <= 0 or not vol or not isfinite(vol) or vol <= 0:
            rejected[rk] = bad or "Àrea o volum no vàlid"
            continue
        if r.get("timeout_composition") and rk != key:
            rejected[rk] = "Composta no seleccionada"
            continue
        data[rk] = dict(area_total=area,volume_uL=vol,ppm_direct=None,
                        source_label=r.get("_source_label",""),injection_index=r.get("injection_index"))
    candidates = data
    if not chosen:
        return stop("Selecció absent o composta ambigua")
    if key in rejected:
        return stop("Rèplica seleccionada no admissible. " + rejected[key])
    if group.get("sample_type") == "KHP":
        return stop("Control KHP. Àrea total per rèplica, recuperació del pic a Verificar", "control")
    if group.get("sample_valid") is False or key not in candidates:
        return stop("Revisa la validesa de la mostra")
    kind, why = "single", "Única rèplica vàlida"
    use = [key]
    if chosen.get("timeout_composition"):
        kind, why = "composed", "Composició de segments"
    elif selected.get("doc_manual"):
        why = "Selecció manual"
    elif len(candidates) > 1:
        for k in candidates:
            if reps[k].get("t_doc") is not None and issues(reps[k]):
                return stop("Revisa el rellotge. " + " · ".join(issues(reps[k])))
        if (len({data[k]["volume_uL"] for k in candidates}) != 1
                or not _agree([reps[k] for k in candidates], mode)):
            return stop("Rèpliques discordants. Tria una rèplica a Analitzar")
        kind, why, use = "mean", "Rèpliques DOC concordants", list(candidates)
    from hpsec_warnings import collect_sample_issues
    contributing = dict(group, replicas={k: reps[k] for k in use})
    for issue in collect_sample_issues({"samples_grouped": {"sample": contributing}}, blockers_only=True):
        if issue["severity"] == "blocker":
            return stop("Revisa els bloquejos. " + ", ".join(issue["codes"]))
    for k in use:
        if reps[k].get("t_doc") is not None and issues(reps[k]):
            return stop("Revisa el rellotge. " + " · ".join(issues(reps[k])))
    doc = dict(chosen["areas"]["DOC"])
    if kind == "mean":
        from hpsec_temporal import integrate_mean
        from hpsec_analyze import _get_warning_thresholds
        if any(reps[k].get("t_doc") is None for k in use):
            return stop("Falta la traça temporal per calcular la mitjana")
        try:
            q["mean_trace"] = mean_trace([reps[k] for k in use])
        except ValueError as exc:
            return stop(str(exc))
        q["area_method"] = "integrated_common_segments"
        diagnostic = _avg([reps[k]["areas"]["DOC"] for k in use])
        q["mean_individual_areas"] = diagnostic
        integrated = integrate_mean(q["mean_trace"], mode)
        if not isfinite(integrated["total"]) or integrated["total"]<=0:
            return stop("Àrea de la mitjana no vàlida")
        change_pct = 100*(integrated["total"] - diagnostic["total"])/diagnostic["total"]
        q["common_area_change_pct"] = change_pct
        q["common_areas"] = integrated
        if abs(change_pct) > _get_warning_thresholds()["area_diff"]:
            q["area_method"] = "review"
            return stop(f"Revisa la cobertura de la mitjana ({change_pct:+.2f}%)")
        # L'àrea individual és diagnòstica. Només s'integra la traça escollida.
        doc = integrated
        why = "Mitjana DOC en temps comú, integrada per segments"
        trace = q["mean_trace"]
        if trace["gaps"]:
            why += (f" · {trace['missing_internal_s']:.1f} s interns sense cobertura"
                    f" · canvi d'àrea {change_pct:+.2f}%")
    if kind=="single" and chosen.get("t_doc") is not None:
        from hpsec_temporal import single_trace,integrate_mean
        try:
            trace = single_trace(chosen)
            if not trace and mode.upper()=="COLUMN" and "window_balance" not in doc:
                from hpsec_analyze import calcular_fraccions_temps
                doc = calcular_fraccions_temps(chosen["t_doc"], chosen["y_doc_net"],
                                                exclude_from_total=doc.get("excluded_fractions"))
                q["area_method"] = "integrated_single_windows"
            if trace:
                doc = integrate_mean(trace, mode)
                q["single_trace"] = trace
                q["area_method"] = "integrated_single_segments"
                why += f" · {trace['missing_internal_s']:.1f} s sense cobertura"
        except ValueError as exc:
            return stop(str(exc))
    repaired = [k for k in use if reps[k].get("irregular_top_direct_repaired") or (reps[k].get("repair_backup") or {}).get("flank")]
    if repaired:
        why += " · pic reparat " + ", ".join("R"+k for k in repaired)
    if kind == "composed":
        comp = chosen["timeout_composition"]
        if mode.upper()=="COLUMN" and chosen.get("t_doc") is not None and not (
                isinstance(comp,dict) and comp.get("trace")):
            return stop("Revisa la composició sense segments traçables")
        if isinstance(comp,dict):
            q["composition"] = {k:v for k,v in comp.items() if k not in ("before","trace")}
            if comp.get("trace"):
                from hpsec_temporal import integrate_mean
                doc = integrate_mean(comp["trace"], mode)
                q["area_method"] = "integrated_composed_segments"
                if comp["trace"]["missing_internal_s"]:
                    why += f" · {comp['trace']['missing_internal_s']:.1f} s sense cobertura"
    return dict(q,decision=kind,reason=why,contributors=use,doc_areas=doc,
                selected_replica=key if len(use)==1 else None,repaired_replicas=repaired)


def source_control(ctx):
    return bool(ctx.get("sequence") and ctx["sequence"].casefold() in
                {s.casefold() for s in ctx.get("sources") or []})


def quantify_group(group, ctx, locals_by_volume, skip=False):
    from hpsec_analyze import quantify_sample
    mode = ctx["mode"].upper()
    if group.get("sample_type") == "KHP":
        from hpsec_khp import control_result
        q = control_result(group,ctx,skip or group.get("skip_quantification")
                           or group.get("exclude_from_quantification"))
        if "khp_control" not in group and q["decision"]=="pending":
            q["decision"] = "control"  # Classificació prèvia a Verificar, sense àrea ni ppm
        return q
    q = resolve_signal(group,mode,skip)
    q.update(valid=False, concentration_ppm_direct=None, concentration_ppm=None,
             curve=ctx, regime_id=ctx["regime_id"], signal_reason=q["reason"])
    candidates = {}
    for rk,entry in q["per_replica"].items():
        r = group["replicas"][rk]
        if mode=="COLUMN" and r.get("t_doc") is not None:
            from hpsec_temporal import single_trace, integrate_mean
            from hpsec_analyze import calcular_fraccions_temps
            comp = r.get("timeout_composition")
            doc = r["areas"]["DOC"]
            try:
                trace = comp.get("trace") if isinstance(comp,dict) else single_trace(r)
                if trace:
                    doc = integrate_mean(trace)
                elif "window_balance" not in doc and not comp:
                    doc = calcular_fraccions_temps(r["t_doc"],r["y_doc_net"],
                                                   exclude_from_total=doc.get("excluded_fractions"))
                entry.update(doc_areas=doc,area_total=doc["total"])
                r = dict(r,areas={"DOC":doc})
            except ValueError as exc:
                entry["reason"] = str(exc)
                continue
        vol, area = entry["volume_uL"], entry["area_total"]
        local = locals_by_volume.get(vol, [])
        rf = local[0].get("rf") if len(local)==1 else None
        entry.update(local_ppm=area/rf if rf and rf>0 else None,
                     local_id=local[0].get("cal_id") if rf and rf>0 else None)
        if ctx["status"]=="blocked":
            continue
        calc = quantify_sample(r, {}, mode=mode, curve=ctx)
        ppm = calc["concentration_ppm_direct"]
        if ppm is not None and isfinite(ppm):
            candidates[rk] = calc
            entry.update(ppm_direct=ppm, rf_mass_cal_used=ctx["rf"], intercept=ctx["intercept"])
            if "fraction_method" in calc:
                entry["fraction_method"] = calc["fraction_method"]
            if calc.get("fraction_balance"):
                entry.update(fractions=calc["fractions"], fraction_balance=calc["fraction_balance"])
    vals = [d["concentration_ppm_direct"] for d in candidates.values()]
    m = mean(vals) if vals else None
    sd = stdev(vals) if len(vals) > 1 else None
    q["statistics"] = {"direct": dict(n=len(vals), mean=m, sd=sd,
                                       rsd_pct=100 * sd / m if m and sd is not None else None)}
    if q["decision"] not in ("single","mean","composed"):
        return q
    def stop(reason):
        return dict(q,decision="pending",reason=reason)
    if ctx["status"]=="blocked":
        return stop(ctx["reason"])
    if any(k not in candidates for k in q["contributors"]):
        return stop("Rèplica sense concentració calculable")
    key, chosen = selected_doc(group)
    doc = q["doc_areas"]
    calc = (quantify_sample(dict(chosen, areas={"DOC":doc},snr_info={}),{},mode=mode,curve=ctx)
            if q["decision"] in ("mean","composed") or q.get("single_trace") else candidates[key])
    ppm = calc["concentration_ppm_direct"]
    if ppm is None or not isfinite(ppm):
        return stop("Concentració no calculable")
    ready = ctx["status"] in ("applicable", "retrospective")
    q.update(calc)
    q.update(valid=ready, provisional_ppm=None if ready else ppm,
             concentration_ppm_direct=ppm if ready else None,
             concentration_ppm=ppm if ready else None)
    if not ready:
        q["reason"] = ctx["reason"]
        q["fractions"] = {}
        q.pop("fraction_balance", None)
    return q


def _old_mean(group):
    q = group.get("quantification") or {}
    return q.get("decision") == "mean" and (
        not q.get("mean_trace") or q.get("area_method") != "integrated_common_segments")


def _old_fractions(group, mode):
    q = group.get("quantification") or {}
    if ((mode or "COLUMN").upper()=="COLUMN" and q.get("doc_areas") and
            "window_balance" not in q["doc_areas"] and group.get("sample_type")!="KHP"
            and any(rep.get("t_doc") is not None for rep in (group.get("replicas") or {}).values())):
        return True
    return ((mode or "COLUMN").upper() == "COLUMN" and
            group.get("sample_type") != "KHP" and
            ((q.get("fractions") and q.get("fraction_method") not in ("proportional_total","proportional_windows")) or
             any(r.get("ppm_direct") is not None and "fraction_method" not in r
                 for r in (q.get("per_replica") or {}).values())))


def stale(data, path):
    if path and _changed_control(data.get("samples_grouped") or {},path):
        return True
    if any(_old_mean(g) or _old_fractions(g, data.get("method")) for g in (data.get("samples_grouped") or {}).values()):
        return True
    previous = data.get("curve_context")
    if previous and source_control(previous) and any(
            (g.get("quantification") or {}).get("recovery_pct") is not None
            for g in data.get("samples_grouped",{}).values() if g.get("sample_type")=="KHP"):
        return True
    if not previous:
        return any((sg.get("quantification") or {}).get(field) is not None
                   for sg in (data.get("samples_grouped") or {}).values()
                   for field in ("concentration_ppm_direct", "concentration_ppm"))
    current = curve_context(path, data.get("method") or "COLUMN", approval=previous.get("approval"))
    return current != previous


def invalidate_stale(data, path):
    """No reutilitzar ppm sense procedència o d'una altra versió del règim."""
    if data.get("quantification_pending") is not True and stale(data, path):
        data.update(quantification_pending=True, needs_review=True, curve_context=None)
        for group in (data.get("samples_grouped") or {}).values():
            group["quantification"] = None
        return True
    return False


def _changed_control(groups,path):
    from hpsec_khp import controls
    from hpsec_calibrate import load_local_calibrations
    old = {n:g.get("khp_control") for n,g in groups.items()
           if g.get("sample_type")=="KHP" and "khp_control" in g}
    if not old:
        return False
    current = controls(load_local_calibrations(path))
    return any(current.get(n)!=value for n,value in old.items())


def checked_groups(groups, path, mode):
    """No publicar resultats antics quan la referència ja ha canviat."""
    if not path:
        return groups
    if _changed_control(groups,path):
        return {name:dict(group,quantification=None) for name,group in groups.items()}
    known = {}
    out = {}
    for name, group in groups.items():
        q = group.get("quantification") or {}
        ctx = q.get("curve")
        if _old_mean(group) or _old_fractions(group, mode):
            group = dict(group, quantification=None)
        elif ctx:
            key = repr(ctx.get("approval"))
            if key not in known:
                known[key] = curve_context(path, mode, approval=ctx.get("approval"))
            if ctx != known[key]:
                group = dict(group, quantification=None)
        elif q.get("concentration_ppm_direct") is not None or q.get("concentration_ppm") is not None:
            group = dict(group, quantification=None)
        out[name] = group
    return out
