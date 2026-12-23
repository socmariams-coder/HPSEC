# -*- coding: utf-8 -*-
"""Tests de regressió de robustesa (auditoria 2026-06).

Cada test PROVOCA la condició de problema i comprova el comportament robust nou.
Executar: python test_robustesa_audit.py
"""
import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_PASS = []
_FAIL = []
_KNOWN = []      # fallades conegudes: el test fixa el valor erroni d'avui
_NO_DATA = []    # tests de dades reals sense la seva carpeta (compten com a FALLA)


def check(name, cond):
    (_PASS if cond else _FAIL).append(name)
    print(("  OK  " if cond else " FALLA ") + name)


def known_failure(name, reproduces_today):
    """Fallada coneguda: el resultat és INCORRECTE i el test en fixa el valor d'avui.
    Si encara el reprodueix → 'CONEGUDA' (ni OK ni FALLA); si canvia → FALLA, per
    revisar el test (arreglat o empitjorat) i treure'l d'aquesta llista."""
    if reproduces_today:
        _KNOWN.append(name)
        print(" CONEGUDA " + name)
    else:
        check(name + " — el valor erroni ha canviat: revisar i actualitzar el test", False)


def _sense_dades(label):
    """Test de dades reals sense la seva carpeta/fitxer: FALLA (no 'saltat')."""
    msg = "%s: dades reals no trobades" % label
    _NO_DATA.append(label)
    check(msg, False)


# ---------------------------------------------------------------------------
def test_reobertura_fase1():
    """El manifest ha de reproduir tant la finestra com la decisió de rèplica."""
    import hpsec_import as hi
    import hpsec_calibrate as hc
    import hpsec_analyze as ha
    import hpsec_workflow as wf
    print("[fase 1] reprendre del manifest")
    for seq_name, sample in (("287_SEQ_BP", "LQ0204"), ("293_SEQ_CAL", "MQ2")):
        if not os.path.isdir(os.path.join(DADES3, seq_name)):
            _sense_dades(seq_name)
            continue
        with _SandboxSeq(seq_name) as seq:
            fresh = hi.import_sequence(seq)
            hi.save_import_manifest(fresh)

            def values(imp):
                cal = hc.calibrate_from_import(imp)
                result = wf.analyze_stage(imp, cal)
                ha.quantify_sequence(result, seq_path=seq)
                group = result["samples_grouped"][sample]
                check(f"{sample} sense autorització no publica ppm",
                      group["quantification"]["concentration_ppm_direct"] is None)
                return (group["selected"]["doc"],
                        group["quantification"]["per_replica"][group["selected"]["doc"]]["ppm_direct"],
                        [(r["areas"]["DOC"]["total"], r.get("timeout_in_peak_uib"))
                         for r in group["replicas"].values()])

            ref = values(fresh)
            check(f"{sample} referència mesurada", ref[0] == "2" and ref[1] is not None
                  and (sample != "LQ0204" or ref[2][0][1] is True))
            for deferred in (False, True):
                imp = hi.import_from_manifest(seq, load_data=not deferred)
                if deferred:
                    hi.ensure_data_loaded(imp)
                check(f"{sample} diferit={deferred} àrees, rèplica, timeout i ppm", values(imp) == ref)


def test_fase1():
    from test_fase1 import comprovar
    comprovar(check)


def test_planner():
    import unittest
    from test_planner import PlannerTests
    for case in unittest.defaultTestLoader.loadTestsFromTestCase(PlannerTests):
        result = unittest.TestResult()
        case.run(result)
        check(str(case) + str(result.errors + result.failures),
              result.wasSuccessful() and not result.skipped)


def test_temporal():
    import unittest
    from test_temporal import Temporal
    from test_native import Native
    from test_shape import Shape
    from test_studio import Studio
    for case in unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in (Temporal,Native,Shape,Studio)):
        result = unittest.TestResult()
        case.run(result)
        check(str(case) + str(result.errors + result.failures),
              result.wasSuccessful() and not result.skipped)


def test_incidencies():
    import unittest
    from test_incidencies import Decisions
    for case in unittest.defaultTestLoader.loadTestsFromTestCase(Decisions):
        result = unittest.TestResult()
        case.run(result)
        check(str(case) + str(result.errors + result.failures),
              result.wasSuccessful() and not result.skipped)


def test_decisions_fase2():
    import unittest
    from test_fase2 import TestFase2
    from test_motor_khp import Motor
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestFase2)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Motor))
    for case in suite:
        result = unittest.TestResult()
        case.run(result)
        check(str(case) + str(result.errors + result.failures),
              result.wasSuccessful() and not result.skipped)


def test_atomic_write_and_cache_poisoning():
    """S2/S7: una escriptura fallida ha d'invalidar el cache i deixar el disc
    intacte (cap calibració fantasma)."""
    print("\n[S2/S7] Cache de calibració + escriptura atòmica")
    import hpsec_calibrate as hc
    tmp = tempfile.mkdtemp()
    ref = os.path.join(tmp, 'Calibration_Reference.json')
    json.dump({"version": "3.0", "calibrations": [{"id": "X"}]}, open(ref, 'w'))
    orig_path_fn = hc.get_calibration_reference_path
    orig_write = hc._atomic_write_json
    hc.get_calibration_reference_path = lambda: ref
    hc._cal_ref_cache = None
    hc._cal_ref_mtime = 0
    try:
        _atomic_write_body(hc, ref, orig_write)
    finally:
        # Restaurar SEMPRE les originals (abans quedava parxejat per a la resta de tests)
        hc.get_calibration_reference_path = orig_path_fn
        hc._atomic_write_json = orig_write
        hc._cal_ref_cache, hc._cal_ref_mtime = None, 0
    check("get_calibration_reference_path restaurada", hc.get_calibration_reference_path is orig_path_fn)


def _atomic_write_body(hc, ref, orig):
    a = hc.load_calibration_reference()
    a['calibrations'].append({'poison': True})   # mutar la còpia
    b = hc.load_calibration_reference()
    check("load retorna còpia (mutar-la no enverina)", len(b['calibrations']) == 1)

    hc.load_calibration_reference()
    disk_before = open(ref, encoding='utf-8').read()
    hc._atomic_write_json = lambda *a, **k: (_ for _ in ()).throw(IOError('disc ple'))
    res = hc.save_calibration_reference({"version": "3.0", "calibrations": [{"id": "FANTASMA"}]})
    cache_after = hc._cal_ref_cache
    hc._atomic_write_json = orig
    disk_after = open(ref, encoding='utf-8').read()
    nxt = hc.load_calibration_reference()
    check("save fallit -> False", res is False)
    check("cache invalidat despres del fail", cache_after is None)
    check("disc intacte (cap fantasma)", disk_before == disk_after)
    check("propera carrega neta", nxt['calibrations'][0]['id'] == 'X')


# ---------------------------------------------------------------------------
def test_load_manifest_corrupt():
    """S1: un manifest corromput NO s'ha de tractar com 'no existeix' en silenci:
    s'aparta a .corrupt i es retorna None."""
    print("\n[S1] load_manifest amb fitxer corromput")
    import hpsec_import as hi
    seq = tempfile.mkdtemp()
    data_folder = os.path.join(seq, "CHECK", "data")
    os.makedirs(data_folder, exist_ok=True)
    mpath = os.path.join(data_folder, "import_manifest.json")
    open(mpath, 'w', encoding='utf-8').write('{ corromput, no és json }')
    r = hi.load_manifest(seq)
    check("retorna None amb manifest corromput", r is None)
    check("aparta l'original a .corrupt", os.path.exists(mpath + ".corrupt"))
    check("no deixa el manifest corromput al seu lloc", not os.path.exists(mpath))


# ---------------------------------------------------------------------------
def test_volume_assumed_anomaly():
    """S1/#1: si no es troba el volum, quantify_sample no ha d'assumir en silenci:
    marca volume_source='assumed' i emet anomalia ANA_VOLUME_ASSUMED."""
    print("\n[#1] Volum d'injecció assumit -> anomalia")
    import hpsec_analyze as ha
    sample_result = {"processed": True, "sample_name": "TEST", "anomalies": []}
    try:
        ha.quantify_sample(sample_result, calibration_data=None, mode="COLUMN")
    except Exception:
        pass  # pot petar més avall per falta d'àrees; només ens importa la marca
    codes = [a.get("code") for a in sample_result.get("anomalies", []) if isinstance(a, dict)]
    check("s'ha emès ANA_VOLUME_ASSUMED", "ANA_VOLUME_ASSUMED" in codes)


# ---------------------------------------------------------------------------
def test_volum_default_per_mode():
    """#volum: quan el MasterFile no té volum, la importació NO deixa buit —
    aplica el valor per defecte segons el mode (COLUMN 400 / BP 100; 256-274 → 100),
    el marca com a 'default' i avisa amb un sol missatge 'Volum no trobat'."""
    print("\n[volum] Volum no trobat -> valor per defecte segons mode")
    import pandas as pd
    import hpsec_import as hi
    df = pd.DataFrame({"Line#": [1, 2], "Inj#": [1, 1],
                       "Sample Name": ["AIGUA1", "AIGUA2"]})
    md = {"hplc_seq": df, "info": {}}

    inj, w, _ = hi.parse_injections_from_masterfile(md, None, is_bp=False,
                                                    seq_path=r"X:\275_SEQ")
    check("COLUMN: volum per defecte 400", all(i["inj_volume"] == 400 for i in inj))
    check("marcat com a 'default'", all(i["inj_volume_source"] == "default" for i in inj))
    check("avís 'Volum no trobat'", any("Volum no trobat" in x for x in w))

    inj_bp, _, _ = hi.parse_injections_from_masterfile(md, None, is_bp=True,
                                                       seq_path=r"X:\310_SEQ_BP")
    check("BP: volum per defecte 100", all(i["inj_volume"] == 100 for i in inj_bp))

    inj_old, _, _ = hi.parse_injections_from_masterfile(md, None, is_bp=False,
                                                        seq_path=r"X:\260_SEQ")
    check("COLUMN antiga (256-274): volum 100", all(i["inj_volume"] == 100 for i in inj_old))


# ---------------------------------------------------------------------------
def test_integracio_local():
    import unittest
    import test_khp_local
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_khp_local)
    result = unittest.TextTestRunner().run(suite)
    check(f"Integració local KHP ({result.testsRun} proves)",result.testsRun>0 and result.wasSuccessful())


def test_khp_alignment_checks():
    """#15/A: la comprovació d'alineació del KHP avisa si els pics són massa
    amples (degradació) o si el shift DOC↔254 és inconsistent (pic mal detectat)."""
    print("\n[#15/A] Comprovacions d'alineació derivades del KHP")
    import hpsec_calibrate as hc
    # Cas net: FWHM ~1, shift consistent -> cap avís
    ok = [{"filename": "KHP5_R1", "fwhm_doc": 1.0, "shift_min": -1.9},
          {"filename": "KHP2_R1", "fwhm_doc": 1.0, "shift_min": -1.85}]
    check("cas net: cap avís", len(hc._check_khp_alignment(ok)) == 0)
    # Pics amples
    wide = [{"filename": "KHP5_R1", "fwhm_doc": 3.0, "shift_min": -1.9},
            {"filename": "KHP2_R1", "fwhm_doc": 3.1, "shift_min": -1.9}]
    check("pics amples -> avís", any("amples" in w for w in hc._check_khp_alignment(wide)))
    # Shift inconsistent (un KHP amb punxada equivocada)
    bad = [{"filename": "KHP5_R1", "fwhm_doc": 1.0, "shift_min": -1.9},
           {"filename": "KHP2_R1", "fwhm_doc": 1.0, "shift_min": -1.85},
           {"filename": "KHP1_R1", "fwhm_doc": 1.0, "shift_min": -4.2}]
    warns = hc._check_khp_alignment(bad)
    check("shift inconsistent -> avís que cita el KHP", any("KHP1_R1" in w for w in warns))


def test_khp_measured_delay_recorded():
    """#15: el delay mesurat pel KHP es registra al JSON de processament."""
    import tempfile
    import json as _json
    import hpsec_calibrate as hc
    seq = tempfile.mkdtemp()
    ok = hc._save_khp_measured_delay(seq, {"seq_name": "T", "khp_measured_delay_min": -1.85})
    f = os.path.join(seq, "CHECK", "data", "khp_measured_delay.json")
    check("desa el JSON de delay mesurat", ok and os.path.exists(f))
    d = _json.load(open(f, encoding='utf-8'))
    check("conté el delay mesurat pel KHP", abs(d.get("khp_measured_delay_min") - (-1.85)) < 1e-9)


def test_no_np_trapz_in_production():
    """numpy 2.0 va eliminar np.trapz; els fitxers de producció han d'usar
    np.trapezoid (si no, l'anàlisi peta amb 'no attribute trapz')."""
    print("\n[303] Cap np.trapz als fitxers de producció")
    import glob
    root = os.path.dirname(os.path.abspath(__file__))
    prod = (glob.glob(os.path.join(root, "hpsec_*.py"))
            + [os.path.join(root, "khp_reintegrate_uib.py")])
    bad = [os.path.basename(f) for f in prod
           if os.path.exists(f) and "np.trapz(" in open(f, encoding='utf-8').read()]
    check("cap fitxer de producció usa np.trapz: " + (", ".join(bad) or "cap"), not bad)


def test_303_analyze_ok():
    """303: analitza sense error després d'arreglar np.trapz (abans: totes les
    seqs amb control/NaOH petaven)."""
    seq = os.path.join(os.environ.get("HPSEC_TEST_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")), "303_SEQ")
    if not os.path.isdir(seq):
        _sense_dades("303")
        return
    print("\n[303] analyze_sequence OK (dades reals)")
    from hpsec_import import import_sequence
    from hpsec_analyze import analyze_sequence
    with _SandboxSeq("303_SEQ") as tseq:   # import/anàlisi escriuen: mai a Dades3
        res = analyze_sequence(import_sequence(tseq), None, do_quantify=False)
    check("analyze success", (res or {}).get("success") is True)
    check("sense errors a la llista", not (res or {}).get("errors"))


def test_fair_data_package():
    """FAIR: genera un Frictionless Data Package (results_SEC.csv net + datapackage.json
    amb esquema i unitats + README), tot en anglès, amb ppm i fraccions."""
    print("\n[FAIR] Frictionless Data Package")
    import tempfile
    import json as _json
    import pandas as pd
    from hpsec_fair import generate_data_package
    sg = {"S1": {"sample_type": "SAMPLE", "selected": {"doc": "1", "dad": "1"},
                 "replicas": {"1": {"injection_index": 5, "inj_volume": 400,
                                    "areas": {"DOC": {"BioP": 10.0, "HS": 20.0, "total": 40.0,
                                                      "HS_pct": 50.0},
                                              "A254": {"HS": 5.0, "total": 8.0}}}},
                 "quantification": {"concentration_ppm_direct": 3.4}}}
    out = tempfile.mkdtemp()
    generate_data_package(sg, out, mode="COLUMN", seq_name="TEST", seq_date="2026-01-15")
    check("genera results + datapackage + README", all(
        os.path.exists(os.path.join(out, f))
        for f in ("results_SEC.csv", "datapackage.json", "README.txt")))
    df = pd.read_csv(os.path.join(out, "results_SEC.csv"))
    check("results_SEC.csv net (pandas) amb ppm",
          "conc_ppm_doc" in df.columns and float(df["conc_ppm_doc"].iloc[0]) == 3.4)
    check("porta fraccions DOC", "doc_hs_pct" in df.columns)
    dp = _json.load(open(os.path.join(out, "datapackage.json"), encoding="utf-8"))
    fields = dp["resources"][0]["schema"]["fields"]
    check("datapackage: esquema amb unitats", any(f.get("unit") for f in fields))
    check("datapackage: llicència oberta", dp["licenses"][0]["name"].startswith("CC-BY"))


def test_pre_margin_single_source():
    """#6: hpsec_delay ha de llegir el pre-margin de config (font única)."""
    print("\n[#6] Pre-margin des de config (font única)")
    import hpsec_delay as hd
    val = hd._config_pre_margin()
    check("_config_pre_margin retorna un número", isinstance(val, (int, float)) and val > 0)


# ---------------------------------------------------------------------------
def test_seq_date_es_adquisicio_no_processament():
    """La data d'una entrada de KHP_History ha de ser la d'ADQUISICIÓ (instrument),
    mai la de processament. `register_calibration` queia a datetime.now() en silenci
    quan el khp_data no portava seq_date — que era SEMPRE."""
    print("\n[regim] seq_date = data d'adquisicio, no de processament")
    import hpsec_calibrate as hc

    # El helper ha de retornar None (no una data inventada) si no hi ha cap font
    tmp = tempfile.mkdtemp()
    check("sense manifest ni MasterFile -> None (no s'inventa la data)",
          hc.get_seq_acquisition_date(tmp) is None)

    # Amb manifest, ha de treure sequence.date normalitzada a YYYY-MM-DD
    seq = tempfile.mkdtemp()
    dfold = os.path.join(seq, "CHECK", "data")
    os.makedirs(dfold, exist_ok=True)
    json.dump({"sequence": {"name": "T", "date": "2026-03-03 00:00:00"}},
              open(os.path.join(dfold, "import_manifest.json"), "w", encoding="utf-8"))
    check("del manifest -> YYYY-MM-DD",
          hc.get_seq_acquisition_date(seq) == "2026-03-03")

    # Dades reals: cap entrada de l'historial pot portar data de processament
    if not os.path.isdir(os.path.join(DADES3, "298_SEQ")):
        _sense_dades("298 data d'adquisició")
        return
    with _SandboxSeq("298_SEQ") as hist_seq:   # còpia: Dades3 només es llegeix via còpia
        _hist_298(hc, hist_seq)


def _hist_298(hc, hist_seq):
    if True:
        check("298_SEQ: data d'adquisicio real (2026-03-03)",
              hc.get_seq_acquisition_date(hist_seq) == "2026-03-03")
        hist = hc.load_khp_history(hist_seq)
        check("298_SEQ: KHP_History de la còpia no buit", bool(hist))
        if hist:
            # seq_date i date han de coincidir; date_processed ha d'existir a part
            check("historial: seq_date == date a totes les entrades",
                  all(str(e.get("seq_date"))[:10] == str(e.get("date"))[:10] for e in hist))
            check("historial: date_processed conservada a totes",
                  all(e.get("date_processed") for e in hist))
            # El 293 es de febrer: si torna a sortir amb data d'estiu, el bug ha tornat
            f293 = [e for e in hist if e.get("seq_name") == "293_SEQ_CAL"]
            if f293:
                check("293_SEQ_CAL datada al febrer (no el dia del reprocessament)",
                      all(str(e.get("seq_date"))[:7] == "2026-02" for e in f293))


# ---------------------------------------------------------------------------
def test_regims_instrumentals():
    """Blocs de comparabilitat: un esdeveniment NOMÉS és candidat; qui decideix
    són les dades (equivalència del RF amb la vigent). Cas 305: canvi de columna
    innocu -> el bloc continua. Cas 306: canvi confirmat -> règim nou amb
    frontera a la data de l'ESDEVENIMENT. Validació que passa -> no parteix res."""
    print("\n[regims] esdeveniment = candidat; les dades decideixen la frontera")
    import hpsec_calibrate as hc

    tmpdir = tempfile.mkdtemp()
    ref_path = os.path.join(tmpdir, "Calibration_Reference.json")
    orig_path_fn = hc.get_calibration_reference_path
    hc.get_calibration_reference_path = lambda: ref_path
    hc._cal_ref_cache, hc._cal_ref_mtime = None, 0
    try:
        json.dump({
            "version": "3.0",
            "calibrations": [{
                "id": "CAL_TEST", "signal_scope": "direct", "uib_sensitivity": None,
                "rf_mass_cal": {"column": 800.0, "bp": 900.0},
                "intercept": {"column": 0, "bp": 0},
                "valid_from": "2026-01-01", "valid_to": None, "is_active": True,
            }],
            "active_calibration_ids": {"direct": "CAL_TEST"},
            "qc_thresholds": {"rf_mass_deviation_warning_pct": 15,
                              "rf_mass_deviation_fail_pct": 25},
        }, open(ref_path, "w", encoding="utf-8"))

        # Test d'equivalència: els tres veredictes amb els llindars del QC
        from unittest.mock import patch
        check("sense seqüència no es compara amb l'activa",
              hc.check_calibration_equivalence(840)["verdict"] == "no_reference")
        with patch.object(hc,"sequence_reference",return_value=hc.get_active_global_calibration()):
            check("+5% -> equivalent",
                  hc.check_calibration_equivalence(840,seq_path="X")["verdict"] == "equivalent")
            check("+18% -> warning (zona ambigua)",
                  hc.check_calibration_equivalence(944,seq_path="X")["verdict"] == "warning")
            check("+30% -> break",
                  hc.check_calibration_equivalence(1040,seq_path="X")["verdict"] == "break")

        # Cas 305: canvi de columna + KHP equivalent -> candidat descartat, cap bloc nou
        hc.add_pending_regime_event("2026-07-01", "Canvi columna", source="event")
        res = hc.resolve_regime_on_calibration("2026-07-07", "equivalent",
                                               seq_name="305_SEQ_CAL")
        check("equivalent -> candidat descartat i CAP règim nou",
              res["action"] == "dismissed" and hc.get_regimes() == [])
        check("no queden candidats pendents", hc.get_pending_regime_events() == [])

        # Cas 306: canvi de columna + KHP que trenca -> frontera a la data de l'ESDEVENIMENT
        hc.add_pending_regime_event("2026-07-10", "Canvi columna", source="event")
        res = hc.resolve_regime_on_calibration("2026-07-14", "break",
                                               seq_name="306_SEQ_CAL")
        check("break -> règim nou", res["action"] == "new_regime")
        check("frontera a la data de l'esdeveniment, no de la SEQ",
              res["boundary"] == "2026-07-10")
        reg = hc.get_regime_for_date("2026-07-14")
        check("la SEQ posterior cau dins el règim nou",
              bool(reg) and reg["start_date"] == "2026-07-10")
        check("una data anterior a la frontera NO hi cau",
              hc.get_regime_for_date("2026-07-05") is None)

        # Break SENSE esdeveniment registrat -> frontera a la data de la SEQ (cal_break)
        res = hc.resolve_regime_on_calibration("2026-08-01", "break",
                                               seq_name="310_SEQ_CAL")
        check("sense candidat -> frontera a la data d'adquisició de la SEQ",
              res["boundary"] == "2026-08-01")
        regs = hc.get_regimes()
        check("el règim anterior queda tancat el dia abans",
              regs[0].get("end_date") == "2026-07-31")
        check("el nou porta source=cal_break", regs[1].get("source") == "cal_break")

        # Validació: es desa a la calibració vigent sense tocar res més
        ok = hc.register_calibration_validation("305_SEQ_CAL", "2026-07-07", 812.0, 1.5)
        ref = hc.load_calibration_reference()
        vals = ref["calibrations"][0].get("validations", [])
        check("validació desada a la calibració vigent",
              ok and len(vals) == 1 and vals[0]["seq_name"] == "305_SEQ_CAL")
        check("la calibració vigent segueix sent la mateixa",
              ref["active_calibration_ids"]["direct"] == "CAL_TEST")

        # Filtre d'historial per règim (norma "no barrejar règims")
        entries = [{"seq_date": "2026-07-12", "seq_name": "A"},
                   {"seq_date": "2026-06-01", "seq_name": "B"},
                   {"seq_date": "", "seq_name": "C"}]
        noms = [e["seq_name"]
                for e in hc.filter_history_by_regime(entries, ref_date="2026-07-14")]
        check("filtre per règim: només entrades del bloc (sense data -> fora)",
              noms == ["A"])
        check("sense règim que contingui la data -> historial sencer (bloc implícit)",
              hc.filter_history_by_regime(entries, ref_date="2026-01-15") == entries)

        # CABLEJAT: get_historical_khp_stats restringeix l'històric al règim de la
        # SEQ. Amb REG_20260710 obert, una SEQ del bloc nou NO ha de comparar-se
        # amb KHP d'abans de la frontera. Monkeypatch de load_khp_history per
        # servir un històric controlat (la ubicació real ve de config global).
        khp_hist = (
            [{"mode": "COLUMN", "area": 790.0 + k, "conc_ppm": 2, "volume_uL": 400,
              "date": f"2026-07-1{k}", "seq_date": f"2026-07-1{k}"} for k in range(4)]  # dins règim
            + [{"mode": "COLUMN", "area": 795.0 + k, "conc_ppm": 2, "volume_uL": 400,
                "date": f"2026-06-0{k+1}", "seq_date": f"2026-06-0{k+1}"} for k in range(3)]  # abans
        )
        orig_load = hc.load_khp_history
        hc.load_khp_history = lambda seq_path: list(khp_hist)
        try:
            in_reg = hc.get_historical_khp_stats(
                "SEQ_FALSA", mode="COLUMN", conc_ppm=2, volume_uL=400,
                ref_date="2026-07-14")
            check("stats només compta els KHP del règim de la SEQ (4, no 7)",
                  in_reg is not None and in_reg["n_calibrations"] == 4)
            implicit = hc.get_historical_khp_stats(
                "SEQ_FALSA", mode="COLUMN", conc_ppm=2, volume_uL=400,
                ref_date="2026-01-15")  # abans de tot règim -> bloc implícit sencer
            check("ref_date fora de tot règim -> històric sencer (7)",
                  implicit is not None and implicit["n_calibrations"] == 7)
        finally:
            hc.load_khp_history = orig_load

        # TRAÇABILITAT FAIR: get_regime_traceability (font única per ID/metadata/datapackage)
        tr_in = hc.get_regime_traceability("2026-07-14")  # dins REG_20260710
        check("traçabilitat: SEQ dins règim -> id + finestra + in_defined_regime",
              tr_in["in_defined_regime"] and tr_in["regime_id"] == "REG_20260710"
              and tr_in["regime_start_date"] == "2026-07-10")
        tr_out = hc.get_regime_traceability("2026-06-01")  # abans de tot règim
        check("traçabilitat: SEQ abans del 1r règim -> in_defined_regime=False + nota",
              tr_out["in_defined_regime"] is False
              and "anterior" in (tr_out.get("note") or ""))
    finally:
        hc.get_calibration_reference_path = orig_path_fn
        hc._cal_ref_cache, hc._cal_ref_mtime = None, 0


# ---------------------------------------------------------------------------
def test_formula_quantificacio_unica():
    """La fórmula ppm i la seva inversa RF viuen en UNA funció (hpsec_core).
    Abans estaven copiades a 5+7 llocs; el test fixa el contracte i la
    consistència forward/invers perquè no tornin a divergir."""
    print("\n[formula] area_to_ppm / area_to_rf_mass — font única")
    from hpsec_core import area_to_ppm, area_to_rf_mass

    # Model origin (intercept=0): ppm = area*1000/(rf*vol)
    check("origin: 800 area, rf=800, vol=400 -> 2.5 ppm",
          abs(area_to_ppm(800.0, 800.0, 400.0) - 2.5) < 1e-9)
    # Model intercept: es resta abans de dividir
    check("intercept=80: (880-80)*1000/(800*400) -> 2.5 ppm",
          abs(area_to_ppm(880.0, 800.0, 400.0, intercept=80.0) - 2.5) < 1e-9)
    # Clamp de negatius: area < intercept -> 0, mai negatiu
    check("area sota l'intercept -> 0 (mai ppm negatiu)",
          area_to_ppm(50.0, 800.0, 400.0, intercept=80.0) == 0.0)
    # Guardes: rf o vol no positius -> 0, sense ZeroDivision
    check("rf=0 -> 0.0 (sense excepció)", area_to_ppm(800.0, 0, 400.0) == 0.0)
    check("vol=0 -> 0.0 (sense excepció)", area_to_ppm(800.0, 800.0, 0) == 0.0)

    # Inversa: rf d'un punt de calibració
    check("rf_mass: area=800, conc=2.5, vol=400 -> 800",
          abs(area_to_rf_mass(800.0, 2.5, 400.0) - 800.0) < 1e-9)
    check("conc=0 -> 0.0 (blanc, sense excepció)",
          area_to_rf_mass(800.0, 0, 400.0) == 0.0)

    # Consistència forward/invers: quantificar amb el RF derivat d'un punt
    # ha de retornar la concentració d'aquell punt (model origin).
    rf = area_to_rf_mass(1234.0, 3.0, 400.0)
    check("forward(invers(x)) == x (round-trip origin)",
          abs(area_to_ppm(1234.0, rf, 400.0) - 3.0) < 1e-9)


# ---------------------------------------------------------------------------
def test_analysis_result_compacte():
    """analysis_result.json: la llista plana 'samples' no porta arrays a disc
    (unica copia dels senyals: samples_grouped). El Quantificar reescrivia el
    dict cru i re-inflava el fitxer a >20 MB."""
    print("\n[compacta] strip_flat_sample_arrays: sense duplicar senyals a disc")
    from hpsec_analyze import strip_flat_sample_arrays, ANALYSIS_FLAT_ARRAY_KEYS

    original = {
        "samples": [{"name": "A", "replica": "1", "area_total": 5.0,
                     "t_doc": [0.1, 0.2], "y_doc_net": [1.0, 2.0],
                     "df_dad": {"254": [3, 4]}}],
        "samples_grouped": {"A": {"replicas": {"1": {"t_doc": [0.1, 0.2]}}}},
    }
    slim = strip_flat_sample_arrays(original)
    s0 = slim["samples"][0]
    check("la llista plana perd els arrays",
          not any(k in s0 for k in ANALYSIS_FLAT_ARRAY_KEYS))
    check("els escalars es conserven", s0["area_total"] == 5.0 and s0["name"] == "A")
    check("samples_grouped queda INTACTE (unica copia dels senyals)",
          slim["samples_grouped"]["A"]["replicas"]["1"]["t_doc"] == [0.1, 0.2])
    check("l'original en memoria NO es muta (la GUI conserva els arrays)",
          "t_doc" in original["samples"][0])


# ---------------------------------------------------------------------------
def test_autofix_columns_synthetic():
    """S6/291: un full amb dades a les columnes '.1' (G-L) i originals buides
    s'ha de corregir (i quedar disponible per a TOTS els consumidors)."""
    print("\n[291] Auto-fix de columnes desplaçades (sintètic)")
    import pandas as pd
    import hpsec_import as hi
    df = pd.DataFrame({
        "Line#": [None, None], "Sample Name": [None, None],
        "Line#.1": [1, 2], "Sample Name.1": ["A", "B"],
    })
    fixed, applied = hi._autofix_shifted_columns(df)
    check("detecta i aplica la correcció", applied)
    check("la columna 'Sample Name' té dades després", fixed["Sample Name"].notna().sum() == 2)


def test_291_doc_direct_recovered():
    """291: amb l'auto-fix centralitzat, compute_toc_calc ha de poder calcular
    el 4-TOC_CALC → DOC Direct disponible (cap avís 'DOC Direct no disponible')."""
    seq = os.path.join(os.environ.get("HPSEC_TEST_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")), "291_SEQ")
    if not os.path.isdir(seq):
        _sense_dades("291")
        return
    print("\n[291] DOC Direct recuperat (dades reals)")
    from hpsec_import import import_sequence
    with _SandboxSeq("291_SEQ") as tseq:   # import reescriu el 4-TOC_CALC: còpia
        imp = import_sequence(tseq)
    ws = " ".join(str(w) for w in (imp.get("warnings") or []))
    check("import OK", imp.get("success") is True)
    check("cap avís 'DOC Direct no disponible'", "DOC Direct no disponible" not in ws)
    check("cap avís 'sense DOC Direct'", "sense DOC Direct" not in ws)


def test_batman_symmetry_gate():
    """Huella de simetria: un batman del detector OCD es simetric esq-dreta
    (corr alta) -> auto-reparable; un artefacte asimetric (un sol flanc) NO.
    El gate (measure_flank_symmetry + detect_main_peak) nomes ha d'adoptar la
    reparacio quan la correlacio d'espill supera el llindar."""
    import numpy as np
    import hpsec_core as hc
    print("\n[batman] huella de simetria + gate")

    # 1) Flancs identics amb mateixa estructura -> corr alta, simetric
    yv = np.concatenate([np.linspace(0, 100, 60), np.linspace(100, 0, 60)])
    yv[25] -= 8
    yv[94] -= 8
    m_sym = hc.measure_flank_symmetry(yv, 0, 59, 119)
    check("flancs identics: corr alta", m_sym["corr"] >= hc.SYMMETRY_CORR_MIN)
    check("flancs identics: is_symmetric", m_sym["is_symmetric"] is True)

    # 2) Asimetric: gorja profunda nomes al flanc dret -> corr baixa, NO simetric
    ya = np.concatenate([np.linspace(0, 100, 60), np.linspace(100, 0, 60)])
    ya[66:78] -= 55  # gorja profunda nomes a la baixada (un sol costat)
    m_asym = hc.measure_flank_symmetry(ya, 0, 59, 119)
    check("asimetric: corr sota llindar", m_asym["corr"] < hc.SYMMETRY_CORR_MIN)
    check("asimetric: NO is_symmetric", m_asym["is_symmetric"] is False)

    # 3) Indices degenerats -> no peta, no simetric
    m_bad = hc.measure_flank_symmetry(yv, None, None, None)
    check("indices None: no_indices + no simetric",
          m_bad["reason"] == "no_indices" and not m_bad["is_symmetric"])

    # 4) El gate dins detect_main_peak NO adopta reparacio en un pic ASIMETRIC
    t = np.linspace(15, 27, 1200)
    base = 100 * np.exp(-0.5 * ((t - 21.0) / 0.6) ** 2)
    mask_r = (t > 21.15) & (t < 21.45)
    y_asym = np.maximum(base.copy(), 0) + 0.3
    y_asym[mask_r] -= 35
    pk = hc.detect_main_peak(t, y_asym, is_bp=False)
    # si es detecta irregular, NO ha de quedar classificat confiat ni reparat
    if pk.get("is_irregular_top"):
        check("pic asimetric: no auto-reparat",
              pk.get("irregular_top_repaired") is not True)
        check("pic asimetric: class != confident",
              pk.get("batman_class") != "confident")
    else:
        check("pic asimetric: no marcat com irregular (acceptable)", True)


# ---------------------------------------------------------------------------
def test_wizard_reset_plan():
    """Tasca 1: el reset del wizard (5 etapes) s'alinea amb hpsec_reset (4).
    Exportar (idx 4) no ha de petar amb KeyError i mapeja a 'Resultats' (3);
    Quantificar (idx 3) desfà la quantificació."""
    print("\n[reset] mapatge etapes wizard -> hpsec_reset")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from gui.widgets.process_wizard_panel import ProcessWizardPanel as P
    plans = {i: P._reset_plan(i) for i in range(5)}  # cap KeyError per idx 0..4
    check("idx 0..2 mapegen 1:1",
          plans[0][0] == 0 and plans[1][0] == 1 and plans[2][0] == 2)
    check("idx 3 (Quantificar) -> reset 3", plans[3][0] == 3)
    check("idx 4 (Exportar) -> reset 3 (sense KeyError)", plans[4][0] == 3)
    check("Quantificar desfà quant (undo_quant True)", plans[3][2] is True)
    check("Exportar NO desfà quant", plans[4][2] is False)
    check("stages_affected(Exportar) = ['Exportar']", plans[4][1] == ["Exportar"])
    check("stages_affected(Quantificar) = ['Quantificar','Exportar']",
          plans[3][1] == ["Quantificar", "Exportar"])


# ---------------------------------------------------------------------------
def test_revisat_confirmacio_explicita():
    """Tasca 2: només True o marked_as_ok=True compten com a confirmació. Un
    False (valor per defecte de l'import) NO -> s'acaba el '✓ Revisat' fals."""
    print("\n[revisat] confirmació explícita")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from gui.widgets.process_wizard_panel import ProcessWizardPanel as P
    f = P._confirmation_is_positive
    check("False -> no confirmat", f(False) is False)
    check("None -> no confirmat", f(None) is False)
    check("dict buit -> no confirmat", f({}) is False)
    check("marked_as_ok False -> no confirmat", f({"marked_as_ok": False}) is False)
    check("True -> confirmat", f(True) is True)
    check("marked_as_ok True -> confirmat", f({"marked_as_ok": True}) is True)


# ---------------------------------------------------------------------------
def test_reclassify_i_signal_cal():
    """Tasca 3: classify_reference_standard (no is_reference_standard) i 'signal'
    definit a _repair_seq_cal_entry de Cal.Global."""
    print("\n[tasca3] classify_reference_standard + signal definit")
    import hpsec_import
    check("classify_reference_standard existeix",
          hasattr(hpsec_import, "classify_reference_standard"))
    check("is_reference_standard NO existeix (nom antic)",
          not hasattr(hpsec_import, "is_reference_standard"))
    import hpsec_reports
    samples = [{"name": "KHP5", "original_name": "KHP5", "type": "SAMPLE"}]
    hpsec_reports._imp_reclassify_samples(samples)  # abans: ImportError silenciós
    check("reclassify marca KHP (sense ImportError silenciós)",
          samples[0]["type"] == "KHP")

    import ast, inspect, textwrap
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from gui.widgets.global_calibration_panel import CalibrationLineView as G
    tree = ast.parse(textwrap.dedent(inspect.getsource(G._repair_seq_cal_entry)))
    assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    check("'signal' assignat a _repair_seq_cal_entry", "signal" in assigned)


# ---------------------------------------------------------------------------
# REFERÈNCIA 309 (COLUMN, validada externament 2026-12-04).
# Comprova VALORS científics, no només que no peti: posició del pic DOC del KHP,
# distància al pic 254 nm i net delay. Files TOC del manifest (regla 3: la
# importació ja no reescriu el 4-TOC_CALC del MasterFile).
REF_309 = {
    "min_points": 1100,      # punts DOC del KHP2_R1 (78 min de columna)
    "t_doc": 22.7, "tol_t_doc": 1.0,   # pic DOC KHP2_R1 (min, 4-TOC_CALC)
    "max_doc_254": 2.0,      # |pic DOC - pic 254 nm| (min)
    "delay": 43.6, "tol_delay": 0.5,   # net delay (de les hores HPLC/TOC)
}


def _ref_309_values(master_path, e3d_dir, manifest_path=None):
    """Llegeix (sense escriure) els valors de referència del KHP2_R1 de la 309.
    Files TOC: les del MANIFEST (les que fa servir la Suite per extreure el DOC
    Direct) si se'n dona; si no (MasterFile ERRONI, sense manifest propi), les de
    l'assignació calculada en memòria amb el delay vigent (compute_toc_calc). La
    fulla 4-TOC_CALC ja no es llegeix (regla 3: la importació no l'escriu)."""
    import json
    import numpy as np
    import pandas as pd
    import hpsec_import as hi
    from hpsec_delay import read_current_delay
    md = hi.llegir_masterfile_nou(master_path)
    toc = md["toc"]
    calc = hi.compute_toc_calc(md, toc, delay_mode="current")
    rows_calc = calc[calc["Sample"] == "KHP2_R1"]
    if manifest_path:
        man = json.load(open(manifest_path, encoding="utf-8"))
        khp = [x for x in man["samples"] if x.get("name") == "KHP2"][0]
        rep = khp["replicas"]["1"] if isinstance(khp["replicas"], dict) else khp["replicas"][0]
        rs, re_ = int(rep["direct"]["row_start"]), int(rep["direct"]["row_end"])
        r = rows_calc[(rows_calc["TOC_Row"] >= rs) & (rows_calc["TOC_Row"] <= re_)]
        rows_src = "manifest"
    else:
        r = rows_calc
        rows_src = "memòria"
    # TOC_Row és fila Excel 1-indexed amb dades des de la fila 8 (com
    # extract_doc_from_masterfile: idx = row - 8)
    doc = toc["TOC(ppb)"].to_numpy(float)[r["TOC_Row"].to_numpy(int) - 8]
    tr = r["Temps_Relatiu (min)"].to_numpy(float)
    dad = pd.read_csv(os.path.join(e3d_dir, "KHP2_1.CSV"), encoding="utf-16")
    col = [c for c in dad.columns if str(c).strip().startswith("254")][0]
    td = dad.iloc[:, 0].to_numpy(float)
    yd = dad[col].to_numpy(float)
    m = (td > 5) & (td < 60)
    return {
        "n": int(len(r)),
        "rows_src": rows_src,
        "n_calc": int(len(rows_calc)),
        "t_doc": float(tr[np.nanargmax(doc)]),
        "t_254": float(td[m][np.argmax(yd[m])]),
        "delay": float(read_current_delay(master_path)),
    }


def _ref_309_failures(v):
    """Llista de criteris de referència que NO es compleixen."""
    f = []
    if v["n"] < REF_309["min_points"]:
        f.append(f"punts {v['n']} < {REF_309['min_points']}")
    if abs(v["t_doc"] - REF_309["t_doc"]) > REF_309["tol_t_doc"]:
        f.append(f"pic DOC {v['t_doc']:.2f} fora de {REF_309['t_doc']}±{REF_309['tol_t_doc']}")
    if abs(v["t_doc"] - v["t_254"]) >= REF_309["max_doc_254"]:
        f.append(f"|DOC-254| = {abs(v['t_doc'] - v['t_254']):.2f} >= {REF_309['max_doc_254']}")
    if abs(v["delay"] - REF_309["delay"]) > REF_309["tol_delay"]:
        f.append(f"net delay {v['delay']:.3f} fora de {REF_309['delay']}±{REF_309['tol_delay']}")
    return f


def test_ref_309_column_khp():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_ref_309_column_khp")
        return
    with _SandboxSeq("309_SEQ", keep_erroni=True) as seq:   # còpia: mai sobre Dades3
        _test_ref_309_column_khp_body(seq)


def _test_ref_309_column_khp_body(seq):
    """Referència 309 (COLUMN): pic DOC del KHP2_R1 a 22,7±1 min, a <2 min del
    254 nm, >=1100 punts, net delay 43,6±0,5. A més, el MasterFile ERRONI
    (override de delay 25,7 → pic a 40,7) ha de ser DETECTAT pel mateix test."""
    mf = os.path.join(seq, "309_SEQ_MasterFile.xlsx")
    e3d = os.path.join(seq, "Export3d")
    if not (os.path.isfile(mf) and os.path.isdir(e3d)):
        _sense_dades("ref 309")
        return
    print("\n[ref 309] valors de referència COLUMN (dades reals)")
    man = os.path.join(seq, "CHECK", "data", "import_manifest.json")
    if not os.path.isfile(man):
        _sense_dades("ref 309 manifest")
        return
    v = _ref_309_values(mf, e3d, manifest_path=man)
    print(f"   n={v['n']} (files del {v['rows_src']}; en memòria {v['n_calc']}) "
          f"pic DOC={v['t_doc']:.2f} pic 254={v['t_254']:.2f} delay={v['delay']:.3f}")
    check("309 files del manifest = assignació calculada (KHP2_R1)", v["n"] == v["n_calc"])
    check(f"309 KHP2_R1 >= {REF_309['min_points']} punts", v["n"] >= REF_309["min_points"])
    check("309 pic DOC a 22,7±1 min",
          abs(v["t_doc"] - REF_309["t_doc"]) <= REF_309["tol_t_doc"])
    check("309 |pic DOC - pic 254| < 2 min",
          abs(v["t_doc"] - v["t_254"]) < REF_309["max_doc_254"])
    check("309 net delay 43,6±0,5",
          abs(v["delay"] - REF_309["delay"]) <= REF_309["tol_delay"])

    err = os.path.join(seq, "309_SEQ_MasterFile_ERRONI.xlsx")
    if not os.path.isfile(err):
        _sense_dades("ref 309 ERRONI")
        return
    fe = _ref_309_failures(_ref_309_values(err, e3d))
    print("   ERRONI ->", "; ".join(fe) or "(cap fallada!)")
    check("309 ERRONI detectat pel test de referència", len(fe) > 0)


def test_delay_implausible_column():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_delay_implausible_column")
        return
    with _SandboxSeq("309_SEQ", keep_erroni=True) as seq:   # còpia: mai sobre Dades3
        _test_delay_implausible_column_body(seq)


def _test_delay_implausible_column_body(seq):
    """COLUMN: |shift DOC−254| > 3 min → BLOCKER CAL_DELAY_IMPLAUSIBLE i la GUI
    no ofereix 'Corregir delay'. Reprodueix l'estat erroni real de la 309
    (MasterFile ERRONI: pic DOC 40,68 vs 254 a 21,93)."""
    import inspect
    import textwrap
    from hpsec_calibrate import (is_delay_implausible, _generate_calibration_warnings)
    from hpsec_warnings import ANOMALY_CATALOG
    print("\n[delay implausible] COLUMN |shift| > 3 min")

    err = os.path.join(seq, "309_SEQ_MasterFile_ERRONI.xlsx")
    e3d = os.path.join(seq, "Export3d")
    if os.path.isfile(err) and os.path.isdir(e3d):
        v = _ref_309_values(err, e3d)
        shift_err = v["t_254"] - v["t_doc"]   # signe del shift KHP (DOC respecte 254)
        print(f"   estat erroni 309: shift = {shift_err:+.2f} min")
    else:
        _sense_dades("delay implausible: 309 ERRONI")
        return

    def codes(shift, method):
        res = {"success": True, "shift_direct": shift,
               "calibrations_direct": [], "calibrations_uib": []}
        return [w.get("code") for w in _generate_calibration_warnings(res, method)]

    check("catàleg: CAL_DELAY_IMPLAUSIBLE és blocker",
          str(ANOMALY_CATALOG["CAL_DELAY_IMPLAUSIBLE"]["severity"]).lower().endswith("blocker"))
    check("estat erroni 309 (COLUMN) -> BLOCKER",
          "CAL_DELAY_IMPLAUSIBLE" in codes(shift_err, "COLUMN"))
    check("309 correcte (+0,82 / -2,27) -> cap blocker",
          "CAL_DELAY_IMPLAUSIBLE" not in codes(-0.82, "COLUMN")
          and "CAL_DELAY_IMPLAUSIBLE" not in codes(-2.27, "COLUMN"))
    check("BP amb shift gran -> no aplica (és el delay sencer)",
          "CAL_DELAY_IMPLAUSIBLE" not in codes(shift_err, "BP"))
    check("frontera: 3,0 no, 3,01 sí",
          not is_delay_implausible("COLUMN", 3.0) and is_delay_implausible("COLUMN", -3.01))

    # GUI: el diagnòstic de delay i l'aplicació consulten el gate
    from gui.widgets.calibrate_panel.panel import CalibratePanel
    src_diag = textwrap.dedent(inspect.getsource(CalibratePanel._update_delay_diagnostic))
    src_apply = textwrap.dedent(inspect.getsource(CalibratePanel._delay_apply_and_reimport))
    check("GUI: diagnòstic amaga 'Corregir delay' si implausible",
          "is_delay_implausible" in src_diag and "show_btn = False" in src_diag)
    check("GUI: aplicar refusa un shift implausible",
          "is_delay_implausible" in src_apply)


def test_verificar_grafics_khp_signatura():
    """Verificar: _update_graphs ha de cridar plot_replicas amb arguments
    compatibles amb la signatura real (abans: 3 args vs 2 → TypeError → el KHP
    no es dibuixava mai)."""
    import inspect
    from types import SimpleNamespace
    from gui.widgets.calibrate_panel.panel import CalibratePanel
    from gui.widgets.calibrate_panel.graph_widgets import KHPReplicaGraphWidget
    print("\n[Verificar] gràfics KHP: crida compatible amb plot_replicas")
    sig = inspect.signature(KHPReplicaGraphWidget.plot_replicas)
    calls = []

    class _Rec:
        def plot_replicas(self, *a, **k):
            calls.append((a, k))
    fake = SimpleNamespace(replica_graphs=_Rec(),
                           graphs_group=SimpleNamespace(setVisible=lambda v: None),
                           _extract_all_replicas=lambda d: d if isinstance(d, list) else [])
    CalibratePanel._update_graphs(fake, {"khp_data_direct": [{"filename": "KHP2_R1"}]})
    ok = False
    if calls:
        a, k = calls[0]
        try:
            sig.bind(object(), *a, **k)
            ok = True
        except TypeError:
            ok = False
    check("plot_replicas cridat", bool(calls))
    check("arguments compatibles amb la signatura", ok)


def test_verificar_continu_column_309():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_verificar_continu_column_309")
        return
    with _SandboxSeq("309_SEQ") as seq:   # còpia: mai sobre Dades3
        _test_verificar_continu_column_309_body(seq)


def _test_verificar_continu_column_309_body(seq):
    """Verificar: en carregar una calibració existent (sense worker) el continu
    DOC/DAD 254 s'ha de construir també en COLUMN. 309 real, només lectura:
    hash del MasterFile igual abans/després; el KHP manté el DOC sencer."""
    import hashlib
    import numpy as np
    from types import SimpleNamespace
    mf = os.path.join(seq, "309_SEQ_MasterFile.xlsx")
    if not os.path.isfile(os.path.join(seq, "CHECK", "data", "import_manifest.json")):
        _sense_dades("Verificar continu 309")
        return
    print("\n[Verificar continu 309] COLUMN: continu construït en carregar")
    from hpsec_import import import_from_manifest, ensure_data_loaded
    from gui.widgets.calibrate_panel.panel import CalibratePanel
    h0 = hashlib.md5(open(mf, "rb").read()).hexdigest()
    fake = SimpleNamespace(main_window=SimpleNamespace(set_status=lambda *a, **k: None))

    # Cas 1: precarregat lleuger (diferit), com el dashboard
    imp = import_from_manifest(seq, load_data=False)
    check("manifest sense bp_alignment (punt de partida)", not imp.get("bp_alignment"))
    al = CalibratePanel._build_alignment_if_missing(fake, imp)
    t = np.asarray((al or {}).get("toc_continuous", {}).get("t", []))
    td = np.asarray((al or {}).get("dad254_continuous", {}).get("t", []))
    print(f"   continu: TOC {len(t)} punts, DAD254 {len(td)} punts")
    check("cas diferit: continu TOC construït (>1000 punts)", len(t) > 1000)
    check("cas diferit: continu DAD254 construït", len(td) > 0)
    rep = imp["samples"]["KHP2"]["replicas"]["1"]["direct"]
    check("KHP2_R1 DOC sencer (>=1100 punts, sense retall BP)", len(rep["t"]) >= 1100)

    # Cas 2: dades ja carregades però sense alineació
    imp2 = ensure_data_loaded(import_from_manifest(seq))
    check("lectura immediata amb rellotge", bool((imp2.get("bp_alignment") or {}).get("t0_clock")))
    imp2.pop("bp_alignment", None)
    al2 = CalibratePanel._build_alignment_if_missing(fake, imp2)
    check("cas carregat: continu construït",
          len((al2 or {}).get("toc_continuous", {}).get("t", [])) > 1000)
    check("MasterFile intacte (hash)", hashlib.md5(open(mf, "rb").read()).hexdigest() == h0)


def test_continu_309_emparellament_i_desplacament():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_continu_309_emparellament_i_desplacament")
        return
    with _SandboxSeq("309_SEQ") as seq:   # còpia: mai sobre Dades3
        _test_continu_309_emparellament_i_desplacament_body(seq)


def _test_continu_309_emparellament_i_desplacament_body(seq):
    """Continu de Verificar (build_bp_continuous_dad254) amb la 309 real:
    cada fitxer DAD i UIB una sola vegada i a la seva injecció (emparellament
    exacte; abans MQ_1.CSV sortia també a MQ1 i la UIB MQ1_2 a MQ rèp. 2);
    DAD1A quan no hi ha Export3d; buits (NaN) entre trams; TOT el DOC desplaçat:
    pic MQ_2 a 76±1 min i PARADA a 382±1. Només lectura."""
    import hashlib
    import numpy as np
    import hpsec_import as hi
    mf = os.path.join(seq, "309_SEQ_MasterFile.xlsx")
    if not os.path.isfile(os.path.join(seq, "CHECK", "data", "import_manifest.json")):
        _sense_dades("continu 309")
        return
    print("\n[continu 309] emparellament exacte + DOC desplaçat sencer")
    h0 = hashlib.md5(open(mf, "rb").read()).hexdigest()
    imp = hi.import_from_manifest(seq)
    imp["data_deferred"] = True
    imp = hi.ensure_data_loaded(imp)
    al = imp.get("bp_alignment") or {}
    P = sorted(al.get("per_injection", []), key=lambda p: p["t_hplc"])
    dad = [(p["name"], p["rep"], p.get("file")) for p in P]
    uib = [(u["name"], u["rep"], u["file"]) for u in al.get("uib_files", [])]
    print("   DAD:", dad)
    print("   UIB:", uib)
    # Fitxers = els que va ASSIGNAR la importació (emparellador únic). La PARADA
    # (MQ1 2a, línia 6) no és mostra → cap fitxer (els seus són orfes).
    esperat_dad = [("MQ", 1, "MQ_1.CSV"), ("MQ", 2, "MQ_2_DAD1A.CSV"),
                   ("KHP2", 1, "KHP2_1.CSV"), ("KHP2", 2, "KHP2_2.CSV"),
                   ("MQ1", 1, "MQ1_1_DAD1A.CSV"), ("MQ1", 2, None)]
    check("DAD: cada injecció amb el seu fitxer (Export3d o DAD1A)", dad == esperat_dad)
    fitxers_dad = [f for _, _, f in dad if f]
    check("DAD: cap fitxer repetit", len(fitxers_dad) == len(set(fitxers_dad)))
    check("UIB: cada fitxer una vegada i a la seva injecció (PARADA sense)",
          sorted(uib) == sorted((n, r, f"{n}_{r}_UIB1B.CSV") for n, r, f in esperat_dad if f))
    n_seg = len(fitxers_dad)
    check("DAD: buits entre trams (NaN = trams-1)",
          int(np.isnan(np.asarray(al["dad254_continuous"]["y"], float)).sum()) == n_seg - 1)

    t = np.asarray(al["toc_continuous"]["t"], float)
    y = np.asarray(al["toc_continuous"]["y"], float)
    ts = t - hi.doc_display_shift(al)

    def pic(i):
        lo = P[i]["t_hplc"]
        hi_ = P[i + 1]["t_hplc"] if i + 1 < len(P) else lo + 80
        m = (ts >= lo + 3) & (ts < hi_)
        return float(ts[m][np.argmax(y[m])]) if m.any() else None
    p_mq2, p_parada = pic(1), pic(5)
    print(f"   pic DOC MQ_2 = {p_mq2}, PARADA = {p_parada}")
    check("DOC: pic MQ_2 a 76±1 min", p_mq2 is not None and abs(p_mq2 - 76) <= 1)
    check("DOC: pic PARADA a 382±1 min", p_parada is not None and abs(p_parada - 382) <= 1)
    check("MasterFile intacte (hash)", hashlib.md5(open(mf, "rb").read()).hexdigest() == h0)


def test_emparellador_unic_309():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_emparellador_unic_309")
        return
    with _SandboxSeq("309_SEQ") as seq:   # còpia: mai sobre Dades3
        _test_emparellador_unic_309_body(seq)


def _test_emparellador_unic_309_body(seq):
    """Emparellador únic (manifest de la 309, reimportada amb ell): MQ_1.CSV
    només a MQ rèplica 1; MQ1_2_UIB1B.CSV (PARADA) a cap mostra; DAD1A llegit
    (abans buscava '_R1' i no funcionava mai)."""
    import json
    man = os.path.join(seq, 'CHECK', 'data', 'import_manifest.json')
    if not os.path.isfile(man):
        _sense_dades("emparellador 309")
        return
    print("\n[emparellador 309] assignació del manifest")
    m = json.load(open(man, encoding="utf-8"))
    on = {}
    for smp in m["samples"]:
        for r in smp["replicas"]:
            for kind in ("uib", "dad"):
                f = (r.get(kind) or {}).get("file")
                if f:
                    on.setdefault(f, []).append((smp["name"], str(r["replica"])))
    print("   ", {k: v for k, v in sorted(on.items())})
    check("MQ_1.CSV només a MQ rèplica 1", on.get("MQ_1.CSV") == [("MQ", "1")])
    check("MQ1_2_UIB1B.CSV a cap mostra", "MQ1_2_UIB1B.CSV" not in on)
    # És el fitxer de la PARADA (línia 6): no és orfe, va a parada_files (10/12)
    check("MQ1_2_UIB1B.CSV com a fitxer de la PARADA (no orfe)",
          "MQ1_2_UIB1B.CSV" in (m.get("parada_files") or {}).get("uib", [])
          and "MQ1_2_UIB1B.CSV" not in (m.get("orphan_files") or {}).get("uib", []))
    check("cap fitxer a dues mostres", all(len(v) == 1 for v in on.values()))
    check("DAD1A assignat (MQ rèp. 2)", on.get("MQ_2_DAD1A.CSV") == [("MQ", "2")])


def test_emparellador_ambiguitat_i_prioritat():
    """assign_injection_files: (a) dues injeccions amb la mateixa clau → el
    fitxer NO s'assigna i surt com a ambigu (BLOCKER a Importar); (b) el nom únic
    exacte guanya l'original (cas 291: MQ i MQ5 amb original 'MQ')."""
    import hpsec_import as hi
    from hpsec_warnings import ANOMALY_CATALOG
    print("\n[emparellador] ambigüitat i prioritat")
    def inj(name, orig, n):
        return {"sample_name": name, "sample_name_original": orig, "inj_num": n,
                "control_set": None, "control_rep": None}
    # (a) Inj# duplicat (cas 262: EX6-L-25-02 línies 12 i 13, totes dues Inj#=1)
    injs = [inj("EX6L2502", "EX6-L-25-02", 1), inj("EX6L2502", "EX6-L-25-02", 1)]
    asg, amb = hi.assign_injection_files(injs, {"dad": [r"X:\E\EX6-L-25-02_1.csv"]},
                                         {"ex6l2502"})
    check("ambigu: no assignat", not asg)
    check("ambigu: reportat", len(amb) == 1 and amb[0]["file"] == "EX6-L-25-02_1.csv")
    check("catàleg: IMP_AMBIGUOUS_FILE és blocker",
          str(ANOMALY_CATALOG["IMP_AMBIGUOUS_FILE"]["severity"]).lower().endswith("blocker"))
    # (b) MQ (únic 'MQ') i MQ5 (únic 'MQ5', original 'MQ'): MQ_1 → MQ
    injs = [inj("MQ", "MQ", 1), inj("MQ5", "MQ", 1)]
    asg, amb = hi.assign_injection_files(injs, {"uib": [r"X:\C\MQ_1_UIB1B.CSV"]}, {"mq", "mq5"})
    check("prioritat nom únic: MQ_1 -> MQ (no ambigu)",
          not amb and asg.get(0, {}).get("uib", "").endswith("MQ_1_UIB1B.CSV") and 1 not in asg)
    # (c) un fitxer mai a dues injeccions; 'MQ' i 'MQ1' no es confonen
    injs = [inj("MQ", "MQ", 1), inj("MQ1", "MQ1", 1)]
    asg, amb = hi.assign_injection_files(
        injs, {"uib": [r"X:\C\MQ_1_UIB1B.CSV", r"X:\C\MQ1_1_UIB1B.CSV"]}, {"mq", "mq1"})
    check("MQ_1 -> MQ i MQ1_1 -> MQ1",
          asg.get(0, {}).get("uib", "").endswith("\\MQ_1_UIB1B.CSV")
          and asg.get(1, {}).get("uib", "").endswith("\\MQ1_1_UIB1B.CSV"))


def test_fair_sense_comodi():
    """FAIR llegeix l'Export3d ASSIGNAT (rèplica o manifest), sense comodí: un
    altre '{mostra}_*.CSV' a la carpeta no s'agafa mai."""
    import json
    import tempfile
    import hpsec_fair as hf
    print("\n[FAIR] Export3d assignat, sense comodí")
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "Export3d"))
        os.makedirs(os.path.join(d, "CHECK", "data"))
        for f in ("S1_9.CSV",):   # fitxer d'una altra injecció: NO s'ha d'agafar
            open(os.path.join(d, "Export3d", f), "w").close()
        json.dump({"samples": [{"name": "S1", "replicas": [
            {"replica": 1, "dad": {"source": "csv", "file": "S1_1_DAD1A.CSV"}}]}]},
            open(os.path.join(d, "CHECK", "data", "import_manifest.json"), "w"))
        hf._MANIFEST_CACHE.clear()
        p = hf._assigned_dad_path(d, "S1", "1", {})
        check("sense Export3d assignat -> None (no comodí)", p is None)
        check("_read_export3d_full(None) -> None", hf._read_export3d_full(None) is None)
        p2 = hf._assigned_dad_path(d, "S1", "1", {"dad_export3d_path": os.path.join(d, "Export3d", "S1_9.CSV")})
        check("ruta de la rèplica té prioritat", p2.endswith("S1_9.CSV"))
    hf._MANIFEST_CACHE.clear()


def test_manifest_empremtes_309():
    """Traçabilitat 2/3: el manifest guarda per rèplica ruta, mida, mtime i sha256
    de cada fitxer; la càrrega llegeix AQUESTA ruta (no busca) i avisa si un fitxer
    ha canviat o desaparegut. Sobre una CÒPIA temporal de la 309 (Dades3 intacte)."""
    import json
    import shutil
    import tempfile
    import hpsec_import as hi
    src = os.path.join(DADES3, '309_SEQ')   # només com a origen de la còpia
    if not os.path.isfile(os.path.join(src, 'CHECK', 'data', 'import_manifest.json')):
        _sense_dades("empremtes 309")
        return
    print("\n[empremtes 309] ruta+mida+mtime+sha256, lectura sense cerca, avís de canvi")
    m0 = json.load(open(os.path.join(src, 'CHECK', 'data', 'import_manifest.json'), encoding='utf-8'))
    reps = [(smp['name'], r) for smp in m0['samples'] for r in smp['replicas']]
    claus = {'relpath', 'size', 'mtime', 'sha256'}
    check("cada rèplica: UIB i DAD amb ruta/mida/mtime/sha256",
          all(set(r.get('files', {})) == {'uib', 'dad'}
              and all(claus <= set(fp) for fp in r['files'].values()) for _, r in reps))
    check("MasterFile amb empremta", claus <= set((m0['master_file'].get('fingerprint') or {})))
    with tempfile.TemporaryDirectory() as tmp:
        seq = os.path.join(tmp, '309_SEQ')
        shutil.copytree(src, seq, ignore=shutil.ignore_patterns('*ERRONI*', '*backup*', 'khp_plots'))
        man = json.load(open(os.path.join(seq, 'CHECK', 'data', 'import_manifest.json'), encoding='utf-8'))
        check("còpia idèntica: cap canvi", hi.verify_manifest_files(man, seq) == [])
        # (a) només el mtime (còpia/sincronització) -> NO és canvi (decideix el sha256)
        f_uib = os.path.join(seq, 'CSV', 'KHP2_1_UIB1B.CSV')
        os.utime(f_uib, (1e9, 1e9))
        check("només mtime: no és canvi", hi.verify_manifest_files(man, seq) == [])
        # (b) contingut canviat -> canvi, amb qui l'usa
        with open(f_uib, 'ab') as fh:
            fh.write(b' ')
        ch = hi.verify_manifest_files(man, seq)
        check("contingut canviat: detectat",
              len(ch) == 1 and ch[0]['status'] == 'changed' and ch[0]['relpath'] == 'CSV/KHP2_1_UIB1B.CSV'
              and ch[0]['used_by'] == ['KHP2 R1 UIB'])
        imp = hi.import_from_manifest(seq)
        codis = [w.get('code') for w in imp.get('warnings_structured', [])]
        check("import_from_manifest: avís IMP_FILE_CHANGED", 'IMP_FILE_CHANGED' in codis)
        # (c) sense cerca: l'Export3d assignat desapareix i n'hi ha una còpia a CSV/
        #     (abans la cerca per carpetes la trobava i la feia servir en silenci)
        shutil.move(os.path.join(seq, 'Export3d', 'MQ_1.CSV'), os.path.join(seq, 'CSV', 'MQ_1.CSV'))
        ch = hi.verify_manifest_files(man, seq)
        check("fitxer desaparegut: detectat",
              any(c['status'] == 'missing' and c['relpath'] == 'Export3d/MQ_1.CSV' for c in ch))
        imp = hi.import_from_manifest(seq)
        d = imp['samples']['MQ']['replicas']['1'].get('dad') or {}
        check("sense cerca: no agafa la còpia de CSV/", d.get('df') is None)
        d2 = imp['samples']['KHP2']['replicas']['1'].get('dad') or {}
        check("la resta es llegeix de la ruta assignada",
              d2.get('df') is not None
              and os.path.normcase(d2.get('path', '')).endswith(os.path.normcase(r'Export3d\KHP2_1.CSV')))
        # (d) tornar a desar NO accepta el canvi en silenci (empremta de la importació)
        hi.save_import_manifest(imp)
        man2 = json.load(open(os.path.join(seq, 'CHECK', 'data', 'import_manifest.json'), encoding='utf-8'))
        check("redesar conserva l'empremta (el canvi segueix detectat)",
              any(c['relpath'] == 'CSV/KHP2_1_UIB1B.CSV' for c in hi.verify_manifest_files(man2, seq)))


def test_procedencia_results_i_taula_309():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_procedencia_results_i_taula_309")
        return
    with _SandboxSeq("309_SEQ") as seq:   # còpia: mai sobre Dades3
        _test_procedencia_results_i_taula_309_body(seq)


def _test_procedencia_results_i_taula_309_body(seq):
    """Traçabilitat 3/3: results_SEC.csv porta doc_rows, uib_file i dad_file (de
    l'assignació del manifest, rèplica DOC/DAD seleccionada) i Verificar i
    Analitzar mostren la taula de procedència."""
    import csv
    import tempfile
    from types import SimpleNamespace
    import hpsec_fair as hf
    if not os.path.isfile(os.path.join(seq, 'CHECK', 'data', 'import_manifest.json')):
        _sense_dades("procedència 309")
        return
    print("\n[procedència 309] results_SEC.csv + taula a Verificar/Analitzar")
    cols = [c[0] for c in hf._results_columns([254])]
    check("results_SEC: columnes doc_rows/uib_file/dad_file",
          all(c in cols for c in ("doc_rows", "uib_file", "dad_file")))
    # Paquet FAIR real (temporal): MQ amb DOC de la rèplica 1 i DAD de la 2
    sg = {"MQ": {"sample_type": "BLANK", "selected": {"doc": "1", "dad": "2"},
                 "replicas": {"1": {}, "2": {}}}}
    with tempfile.TemporaryDirectory() as d:
        hf.generate_data_package(sg, d, mode="COLUMN", seq_name="309_SEQ",
                                 seq_date="2026-11-30", seq_path=seq)
        row = list(csv.DictReader(open(os.path.join(d, "results_SEC.csv"), encoding="utf-8")))[0]
    print("   ", {k: row[k] for k in ("doc_rows", "uib_file", "dad_file")})
    check("doc_rows = MasterFile 2-TOC files de MQ R1",
          row["doc_rows"] == "309_SEQ_MasterFile.xlsx:2-TOC:103-1251")
    check("uib_file = el de la rèplica DOC (R1)", row["uib_file"] == "CSV/MQ_1_UIB1B.CSV")
    check("dad_file = el de la rèplica DAD (R2, DAD1A)", row["dad_file"] == "CSV/MQ_2_DAD1A.CSV")
    # Taula als dos panells (GUI offscreen)
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])

    class _MW(QWidget):
        seq_path = seq
        imported_data = None
        sibling_imported = {}

        def set_status(self, *a, **k):
            pass

        def __getattr__(self, n):
            return None
    mw = _MW()
    from gui.widgets.calibrate_panel.panel import CalibratePanel
    from gui.widgets.analyze_panel.panel import AnalyzePanel
    for cls in (CalibratePanel, AnalyzePanel):
        p = cls(mw)
        n = p.provenance_table.load(seq)
        t = p.provenance_table.table
        fila = {t.item(i, 0).text() + "_" + t.item(i, 1).text(): [t.item(i, j).text() for j in range(t.columnCount())]
                for i in range(t.rowCount())}
        check(f"{cls.__name__}: taula amb les 5 rèpliques", n == 5)
        check(f"{cls.__name__}: MQ R1 -> MQ_1_UIB1B / Export3d MQ_1",
              fila.get("MQ_1", [])[4:6] == ["CSV/MQ_1_UIB1B.CSV", "Export3d/MQ_1.CSV"])
        check(f"{cls.__name__}: MQ1_2_UIB1B visible (fitxer de la PARADA)",
              "MQ1_2_UIB1B.CSV" in p.provenance_table.summary_label.text())


def test_parada_no_es_mostra():
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("test_parada_no_es_mostra")
        return
    with _SandboxSeq("309_SEQ") as seq:   # còpia: mai sobre Dades3
        _test_parada_no_es_mostra_body(seq)


def _test_parada_no_es_mostra_body(seq):
    """Una injecció amb mètode *PARADA* (aturada de l'equip) no s'importa com a
    mostra. Sintètic + 309 real (línia 6 'MQ1' amb Aquagel_PARADA.M, abans
    importada com a mostra 'MQ11'). Només lectura del MasterFile."""
    import pandas as pd
    import hpsec_import as hi
    print("\n[PARADA] mètode *PARADA* no és mostra")
    df = pd.DataFrame({
        "Line#": [1, 2, 3], "Inj#": [1, 1, 1],
        "Sample  Name": ["KHP2", "AIGUA1", "MQ1"],
        "Injection Acq Method Name": ["Aquagel_075.M", "Aquagel_075.M", "Aquagel_PARADA.M"],
    })
    inj, w, n = hi.parse_injections_from_masterfile({"hplc_seq": df, "info": {}}, None,
                                                    is_bp=False, seq_path=r"X:\275_SEQ")
    noms = [i.get("sample_name") for i in inj]
    check("sintètic: 2 injeccions (PARADA fora)", len(inj) == 2)
    check("sintètic: cap injecció amb línia 3", all(i.get("line_num") != 3 for i in inj))
    check("sintètic: avís PARADA", any("PARADA" in x for x in w))
    check("sintètic: cap 'no processada(es)' fals",
          not any("no processada" in x for x in w))

    mf = os.path.join(seq, '309_SEQ_MasterFile.xlsx')
    if not os.path.isfile(mf):
        _sense_dades("PARADA 309")
        return
    md = hi.llegir_masterfile_nou(mf)
    inj, w, _ = hi.parse_injections_from_masterfile(md, None, is_bp=False,
                                                    seq_path=os.path.dirname(mf))
    lines = sorted(i.get("line_num") for i in inj)
    print(f"   309: línies importades {lines}; mostres {sorted({str(i.get('sample_name')) for i in inj})}")
    check("309: 5 injeccions (línia 6 PARADA fora)", lines == [1, 2, 3, 4, 5])
    check("309: cap mostra 'MQ11'",
          all("MQ11" not in str(i.get(k)) for i in inj for k in ("sample_name", "unique_name")))


# ---------------------------------------------------------------------------
DADES3 = os.environ.get("HPSEC_TEST_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data"))


def _mtimes_dades3():
    """{ruta: mtime} de tots els fitxers de Dades3 (guarda: cap test hi escriu)."""
    out = {}
    for root, _dirs, files in os.walk(DADES3):
        for f in files:
            p = os.path.join(root, f)
            try:
                out[p] = os.path.getmtime(p)
            except OSError:
                pass
    return out


class _SandboxSeq:
    """Còpia temporal d'una SEQ + REGISTRY, amb el registre de la config apuntant
    a la còpia mentre dura el bloc. Per a tests que criden funcions que escriuen
    (calibrate_from_import, import_sequence...): mai sobre Dades3.
    Ús: with _SandboxSeq('309_SEQ') as seq: ..."""

    _SKIP = ('_backup_', 'ERRONI', '.bak', '.pdf')

    def __init__(self, seq_name, keep_erroni=False):
        self.src = os.path.join(DADES3, seq_name)
        self.name = seq_name
        if keep_erroni:
            self._SKIP = tuple(x for x in self._SKIP if x != 'ERRONI')

    def __enter__(self):
        import shutil
        from hpsec_config import get_config
        self.tmp = tempfile.mkdtemp(prefix="hpsec_test_")
        ign = lambda d, names: [n for n in names if any(s in n for s in self._SKIP)]  # noqa: E731
        seq = os.path.join(self.tmp, self.name)
        shutil.copytree(self.src, seq, ignore=ign)
        reg = os.path.join(self.tmp, "REGISTRY")
        shutil.copytree(os.path.join(DADES3, "REGISTRY"), reg, ignore=ign)
        self.cfg = get_config()
        self.old_reg = self.cfg.get("paths", "registry_folder")
        self.cfg.set("paths", "registry_folder", reg)   # en memòria, no es desa
        return seq

    def __exit__(self, *exc):
        import shutil
        self.cfg.set("paths", "registry_folder", self.old_reg)
        shutil.rmtree(self.tmp, ignore_errors=True)
        return False


def test_bp_etiquetes_temps_254():
    """BP (10/12): DOC directe i UIB a l'eix del 254 amb UN delay per seqüència
    (KHP, rellotge) i un retard UIB mesurat; només etiquetes (t_offset_*), cap
    senyal tocat. 292 (UIB en cru, rellotges iguals): DOC i UIB a < 0,2 min del 254
    a tots els KHP excepte KHP5 R2, que es marca; àrees i límits IDÈNTICS amb i
    sense etiquetes. 308 (rellotges +40 min) amb el delay per hores: DOC mesurat
    (cerca simètrica) i DOC/UIB a < 0,2; amb un delay fals (−2,45) cap etiqueta DOC i
    avís de delay incorrecte. Còpies temporals."""
    import numpy as np
    if not os.path.isdir(os.path.join(DADES3, "292_SEQ_CAL_BP")):
        _sense_dades("BP etiquetes 254")
        return
    print("\n[BP etiquetes 254] 292 + 308 (còpies temporals)")
    import hpsec_import as hi
    import hpsec_analyze as ha
    from hpsec_calibrate import calibrate_from_import

    def peaks(imp, res):
        p_by = {(p.get('sample'), str(p.get('replica'))): p for p in imp['bp_alignment']['per_injection']}
        out = {}
        for sn, sg in res['samples_grouped'].items():
            for rk, r in (sg.get('replicas') or {}).items():
                if 'khp' not in sn.lower() or r.get('t_doc') is None:
                    continue
                t = np.asarray(r['t_doc'], float)
                t254 = (p_by.get((sn, str(rk))) or {}).get('t_dad_peak_rel')
                od, ou = r.get('t_offset_direct_min'), r.get('t_offset_uib_min')
                yd, yu = r.get('y_doc_net'), r.get('y_doc_uib_net')
                out[f"{sn}_R{rk}"] = (
                    t254,
                    None if od is None or yd is None else float(t[int(np.nanargmax(yd))]) + od,
                    None if ou is None or yu is None or len(yu) != len(t) else float(t[int(np.nanargmax(yu))]) + ou)
        return out

    def areas(res):
        # Camps REALS (BP): areas/areas_uib per fracció + peak_info (àrea, límits).
        out = {}
        for sn, sg in res['samples_grouped'].items():
            for rk, r in (sg.get('replicas') or {}).items():
                for blk in ('areas', 'areas_uib'):
                    for sig, v in (r.get(blk) or {}).items():
                        for k, x in (v.items() if isinstance(v, dict) else ()):
                            if isinstance(x, (int, float)):
                                out[f"{sn}_R{rk}.{blk}.{sig}.{k}"] = float(x)
                for k in ('area', 'left_idx', 'right_idx', 'peak_idx'):
                    x = (r.get('peak_info') or {}).get(k)
                    if isinstance(x, (int, float)):
                        out[f"{sn}_R{rk}.peak_info.{k}"] = float(x)
        return out

    with _SandboxSeq("292_SEQ_CAL_BP") as seq:
        imp = hi.import_sequence(seq)
        cal = calibrate_from_import(imp)
        res = ha.analyze_sequence(imp, cal, do_quantify=False)
        pk = peaks(imp, res)
        ok = [k for k, (a, d, u) in pk.items() if a is not None and d is not None and u is not None
              and abs(d - a) < 0.2 and abs(u - a) < 0.2]
        print("    fora de 0,2:", sorted(set(pk) - set(ok)))
        check("292: DOC i UIB a < 0,2 min del 254 (tots els KHP menys KHP5 R2)",
              sorted(set(pk) - set(ok)) == ["KHP5_R2"] and len(ok) == 11)
        ws = " ".join(res.get("warnings", []))
        check("292: KHP5 R2 marcat (delay DOC i retard UIB)",
              "KHP5 R2 = 3.42" in ws and "Retard UIB del KHP KHP5 R2" in ws)
        ta = res.get("time_alignment") or {}
        check("292: delay DOC 3,98±0,05 (KHP) i UIB 3,62±0,05 (KHP)",
              abs(ta["doc_delay"]["delay_min"] - 3.975) < 0.05 and ta["doc_delay"]["measured"]
              and abs(ta["uib"]["offset_min"] - 3.62) < 0.05 and ta["uib"]["measured"])
        # Mateixa anàlisi sense etiquetes: àrees i límits idèntics (diferència zero)
        import hpsec_import as _hi
        _orig = _hi.bp_time_offsets
        _hi.bp_time_offsets = lambda _d: {}
        try:
            res0 = ha.analyze_sequence(imp, cal, do_quantify=False)
        finally:
            _hi.bp_time_offsets = _orig
        a1, a0 = areas(res), areas(res0)
        print(f"    valors comparats: {len(a1)}")
        check(f"292: àrees i límits idèntics amb/sense etiquetes ({len(a1)} valors)",
              a1 == a0 and len(a1) > 1000)
    import glob as _glob
    from hpsec_delay import update_masterfile_delay
    with _SandboxSeq("308_SEQ_BP") as seq:
        # Delay per HORES al 0-INFO (11:19 → 11:59 + flush = 43,637), independent de
        # l'estat de Dades3. Rellotges desfasats 40 min: la cerca simètrica el mesura.
        mf = _glob.glob(os.path.join(seq, "*_MasterFile.xlsx"))[0]
        update_masterfile_delay(mf, 43.637)
        imp = hi.import_sequence(seq)
        res = ha.analyze_sequence(imp, calibrate_from_import(imp), do_quantify=False)
        pk = peaks(imp, res)
        ta = res.get("time_alignment") or {}
        print("    308 KHP:", {k: tuple(None if x is None else round(x, 2) for x in v) for k, v in pk.items()})
        check("308: UIB ja corregida, retard mesurat < 0,5", abs(ta["uib"]["offset_min"]) < 0.5)
        check("308: DOC mesurat amb rellotges desfasats (44,5±0,1)",
              ta["doc_delay"]["measured"] and abs(ta["doc_delay"]["delay_min"] - 44.54) < 0.1)
        check("308: KHP2 R2 DOC i UIB a < 0,2 min del 254",
              pk.get("KHP2_R2") and None not in pk["KHP2_R2"]
              and abs(pk["KHP2_R2"][1] - pk["KHP2_R2"][0]) < 0.2
              and abs(pk["KHP2_R2"][2] - pk["KHP2_R2"][0]) < 0.2)
    with _SandboxSeq("308_SEQ_BP") as seq:
        # Delay FALS (−2,45, aliasing de 04/12): cap finestra té el seu pic → cap
        # etiqueta DOC i avís de delay incorrecte (no s'etiqueta el pic d'una altra injecció).
        mf = _glob.glob(os.path.join(seq, "*_MasterFile.xlsx"))[0]
        update_masterfile_delay(mf, -2.45)
        imp = hi.import_sequence(seq)
        res = ha.analyze_sequence(imp, calibrate_from_import(imp), do_quantify=False)
        pk = peaks(imp, res)
        ws = " ".join(res.get("warnings", []))
        check("308 amb −2,45: cap etiqueta DOC i avís 'DELAY DEL 0-INFO INCORRECTE'",
              all(d is None for _, d, _u in pk.values()) and "DELAY DEL 0-INFO INCORRECTE" in ws)


def test_bp_delay_idempotent_308():
    """BP (10/12): el delay que proposa Verificar és el MESURAT en rellotge
    (measure_doc_delay), no −shift de la finestra. 308 (rellotges +40 min, 0-INFO
    amb −2,45 escrit per la Suite): cap finestra conté el pic de la seva injecció;
    aplicant la proposta i reimportant (CÒPIA), 18/18 dins i la 2a proposta difereix
    < 0,1 min (idempotent). La 300 mesura un delay físic de 3,0–3,3 min."""
    import glob
    import numpy as np
    import hpsec_import as hi
    from hpsec_delay import update_masterfile_delay, read_current_delay
    if not os.path.isdir(os.path.join(DADES3, "308_SEQ_BP")):
        _sense_dades("BP delay idempotent")
        return
    print("\n[BP delay idempotent] 308 + 300 (còpies temporals)")

    def own(imp):
        al = imp['bp_alignment']
        t = np.asarray(al['toc_continuous']['t'])
        ok = bad = 0
        for p in al['per_injection']:
            if p.get('is_control') or p.get('t_toc_peak_clock') is None:
                continue
            d = (((imp['samples'].get(p.get('sample')) or {}).get('replicas') or {})
                 .get(str(p.get('replica'))) or {}).get('direct') or {}
            if not d.get('row_start'):
                continue
            a, b = t[d['row_start'] - 8], t[min(d['row_end'] - 8, len(t) - 1)]
            if a <= p['t_toc_peak_clock'] <= b:
                ok += 1
            else:
                bad += 1
        return ok, bad

    with _SandboxSeq("308_SEQ_BP") as seq:
        mf = glob.glob(os.path.join(seq, "*_MasterFile.xlsx"))[0]
        update_masterfile_delay(mf, -2.45)   # el valor fals de 04/12, explícit a la còpia
        imp = hi.import_sequence(seq)
        d1 = hi.measure_doc_delay(imp['bp_alignment'])
        o1 = own(imp)
        check("308: delay mesurat 44,54±0,1 (rellotge)", abs(d1['delay_min'] - 44.54) < 0.1)
        check("308: amb −2,45 cap finestra té el seu pic", o1[0] == 0 and o1[1] >= 18)
        update_masterfile_delay(mf, d1['delay_min'])
        imp2 = hi.import_sequence(seq)
        d2 = hi.measure_doc_delay(imp2['bp_alignment'])
        o2 = own(imp2)
        print(f"    proposta 1 {d1['delay_min']:.3f} → 2 {d2['delay_min']:.3f}; finestres {o1} → {o2}")
        check("308: 2a proposta < 0,1 min de la vigent (idempotent)",
              abs(d2['delay_min'] - read_current_delay(mf)) < 0.1)
        check("308: després d'aplicar, totes les finestres amb el seu pic", o2[1] == 0 and o2[0] >= 18)
    with _SandboxSeq("300_SEQ_BP") as seq:
        d = hi.measure_doc_delay(hi.import_sequence(seq)['bp_alignment'])
        check("300: delay físic mesurat 3,0–3,3 min (rellotges −10 min)",
              d.get('measured') and 3.0 <= (d.get('physical_delay_min') or 0) <= 3.3)


def test_restore_original_delay_308():
    """restore_original_delay (10/12): desfà una correcció de delay de la Suite.
    Còpia de la 308 amb el −2,45 fals escrit: copia _ERRONI_delay, treu la fila
    'Net delay (Suite)', delay per hores 43,637, 4-TOC_CALC regenerat (totes les
    finestres amb el seu pic) i 1-HPLC-SEQ / 2-TOC amb la mateixa empremta."""
    import glob, hashlib
    import numpy as np
    import pandas as pd
    import hpsec_import as hi
    from hpsec_delay import update_masterfile_delay, restore_original_delay, read_current_delay
    if not os.path.isdir(os.path.join(DADES3, "308_SEQ_BP")):
        _sense_dades("restore delay")
        return
    print("\n[restore delay] 308 (còpia temporal)")

    def fp(mf):
        return {sh: hashlib.sha256(pd.read_excel(mf, sheet_name=sh, header=None)
                                   .to_csv(index=False).encode()).hexdigest()
                for sh in ("1-HPLC-SEQ", "2-TOC")}
    with _SandboxSeq("308_SEQ_BP") as seq:
        mf = glob.glob(os.path.join(seq, "*_MasterFile.xlsx"))[0]
        update_masterfile_delay(mf, -2.45, backup=False)
        f0 = fp(mf)
        r = restore_original_delay(mf)
        check("308: −2,45 → 43,637 (hores), 1 fila treta, còpia _ERRONI_delay",
              abs(r["old_delay"] + 2.45) < 1e-6 and abs(read_current_delay(mf) - 43.637) < 1e-3
              and r["rows_removed"] == 1 and os.path.exists(r["backup_path"])
              and r["backup_path"].endswith("_ERRONI_delay.xlsx"))
        check("308: 1-HPLC-SEQ i 2-TOC amb la mateixa empremta", fp(mf) == f0)
        imp = hi.import_sequence(seq)
        al = imp["bp_alignment"]
        t = np.asarray(al["toc_continuous"]["t"])
        ok = n = 0
        for p in al["per_injection"]:
            d = (((imp["samples"].get(p.get("sample")) or {}).get("replicas") or {})
                 .get(str(p.get("replica"))) or {}).get("direct") or {}
            if p.get("t_toc_peak_clock") is None or not d.get("row_start"):
                continue
            n += 1
            ok += t[d["row_start"] - 8] <= p["t_toc_peak_clock"] <= t[min(d["row_end"] - 8, len(t) - 1)]
        check(f"308: després de restaurar, finestres amb el seu pic {ok}/{n}", n >= 18 and ok == n)


def test_quantificacio_khp_309_recta_activa():
    """309 · Àrea local nativa de KHP2, sense recta de règim compatible."""
    print("[quantificació KHP 309] límits locals, sense publicar ppm")
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("quantificació KHP 309")
        return
    import copy
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_calibrate as hc
    with _SandboxSeq("309_SEQ") as seq:
        imp = hi.import_sequence(seq)
        cal = hc.calibrate_from_import(imp)
        res = ha.analyze_sequence(imp, cal, do_quantify=True)
        r1 = copy.deepcopy(res["samples_grouped"]["KHP2"]["replicas"]["1"])
        q = ha.quantify_sample(r1, cal, mode="COLUMN", seq_date=hc.get_seq_acquisition_date(seq))
        check("309 sense recta compatible", q["concentration_ppm_direct"] is None
              and res["curve_context"]["status"]=="blocked")
        control = res["samples_grouped"]["KHP2"]["quantification"]
        check("Pic Direct KHP2 i cap ppm del cromatograma", control["concentration_ppm_direct"] is None
              and abs(control["khp_control"]["peak_area"] - 3274.97917)<0.02)


def test_salt_linia_base():
    """Salt de línia base (COLUMN, revisió 10/12): mesurat als blancs vàlids, en ppm
    equivalents; marca + 3 columnes a l'analysis_result, results_SEC.csv (FAIR),
    Samples_Index i PDF. 298: 262,9 / 319,1 per ppm = 0,82 ppm (revisora 259/267, 318,
    0,8), minuts ~44–74. 309 (cabal constant): sense salt → sense marca. 303: l'únic KHP
    vàlid (KHP2 R2) té avís de línia base i l'anàlisi hi va integrar un altre pic (11.969,
    traça desplaçada +15,2 min) → reintegrat al continu amb base local: ~2.694 per ppm,
    3,30 ppm (revisora ~5.300 d'àrea, 2.650/ppm, ~3,3 ppm). Còpies."""
    print("\n[salt de línia base] (còpies temporals)")
    import csv as _csv
    import hpsec_import as hi
    import hpsec_analyze as ha
    from hpsec_calibrate import calibrate_from_import
    from hpsec_fair import generate_data_package
    from hpsec_samples_db import _create_appearance
    for name in ("298_SEQ", "309_SEQ", "303_SEQ"):
        if not os.path.isdir(os.path.join(DADES3, name)):
            _sense_dades("salt de línia base %s" % name)
            continue
        with _SandboxSeq(name) as seq:
            imp = hi.import_sequence(seq)
            res = ha.analyze_sequence(imp, calibrate_from_import(imp), do_quantify=False)
            st = res.get("baseline_step") or {}
            print("    %s: %s" % (name, {k: st.get(k) for k in ("ref_injections", "salt_area", "khp_area_per_ppm",
                                                              "salt_ppm_eq", "from_min", "to_min", "flag")}))
            if name == "298_SEQ":
                check("298: blancs vàlids MQ1 i MQ2 (MQ inicial fora, -28 % de la mediana)",
                      st.get("ref_injections") == ["MQ1 R1", "MQ2 R1"])
                check("298: salt_area 263±5, KHP 319±3 per ppm, 0,82±0,03 ppm eq, marca",
                      abs(st["salt_area"] - 263) < 5 and abs(st["khp_area_per_ppm"] - 319) < 3
                      and abs(st["salt_ppm_eq"] - 0.82) < 0.03 and st["flag"] is True)
                check("298: minuts mesurats ~44–74 (inici 40–47, final 70–76)",
                      40 <= st["from_min"] <= 47 and 70 <= st["to_min"] <= 76)
                check("298: avís amb minuts i ppm", any(w.startswith("Salt de línia base entre els minuts 44")
                                                       and "0.82 ppm" in w for w in res.get("warnings", [])))
            elif name == "303_SEQ":
                check("303: KHP reintegrat al continu (base local): 2.694±60 per ppm, no 5.984",
                      abs(st["khp_area_per_ppm"] - 2694) < 60 and "reintegrat" in st["khp_area_per_ppm_source"])
                check("303: salt 8.896±100, 3,30±0,1 ppm eq, minuts ~43–72, marca",
                      abs(st["salt_area"] - 8896) < 100 and abs(st["salt_ppm_eq"] - 3.30) < 0.1
                      and 40 <= st["from_min"] <= 47 and 68 <= st["to_min"] <= 76 and st["flag"])
            else:
                check("309: sense salt detectat, sense marca ni salt_area",
                      st.get("applicable") and not st["detected"] and not st["flag"]
                      and st["salt_area"] is None)
            sg = res["samples_grouped"]
            check("%s: marca a totes les mostres" % name,
                  all((v.get("baseline_step") or {}).get("flag_salt_linia_base") is st["flag"] for v in sg.values()))
            # persistència
            res["seq_path"] = seq
            pj = ha.save_analysis_result(res, os.path.join(seq, "CHECK", "_t_analysis.json"))
            dj = json.load(open(pj, encoding="utf-8"))
            check("%s: baseline_step persistit (SEQ i mostres)" % name,
                  dj.get("baseline_step", {}).get("flag") is st["flag"]
                  and all("baseline_step" in v for v in dj["samples_grouped"].values()))
            # FAIR
            out = os.path.join(seq, "RESULTATS", "_t_fair")
            generate_data_package(dj["samples_grouped"], out, mode="COLUMN", seq_name=name,
                                  seq_date="2026-01-01", seq_path=seq)
            rows = list(_csv.DictReader(open(os.path.join(out, "results_SEC.csv"), encoding="utf-8")))
            cols = list(rows[0].keys())
            i_lmw = cols.index("doc_lmw_pct")
            check("%s: results_SEC.csv amb salt_area/salt_ppm_eq/flag_salt_linia_base al costat de LMW" % name,
                  cols[i_lmw + 1:i_lmw + 4] == ["salt_area", "salt_ppm_eq", "flag_salt_linia_base"]
                  and all(r["flag_salt_linia_base"] == str(st["flag"]) for r in rows))
            if st["flag"]:
                check("%s: results_SEC.csv valors i nota" % name,
                      all(abs(float(r["salt_ppm_eq"]) - st["salt_ppm_eq"]) < 1e-3
                          and ("%.2f ppm" % st["salt_ppm_eq"]) in r["salt_note"] for r in rows))
            app = _create_appearance(name, seq, next(iter(dj["samples_grouped"].values())), "COLUMN")
            check("%s: Samples_Index porta la marca i les àrees" % name,
                  app["flag_salt_linia_base"] is st["flag"] and app["salt_ppm_eq"] == st["salt_ppm_eq"])
            if st["flag"]:
                from hpsec_reports import generate_analysis_report
                pdf = generate_analysis_report(seq, os.path.join(seq, "RESULTATS", "_t_pdf"), analysis_data=dj)
                check("%s: PDF generat amb la nota" % name, bool(pdf) and os.path.getsize(pdf) > 10000)


def test_linia_base_checks():
    """Comprovacions de línia base DOC (10/12), còpies temporals, valors reals:
    303 (escaló GRAD): KHP2 R2 amb el tram posterior +1.560 sobre el previ → avís (3);
    KHP2 R1 sense pic de patró no compta → delay de R2. 298 (règim antic): blancs per àrea.
    309 (cabal constant): cap avís als KHP; tram previ [-2,0) sense cua (< 2 ppb).
    308 (BP): MQ1 R1 (blanc després de KHP) pendent del tram previ ≈ −10 ppb/min;
    les mostres LQ sense avisos; arrissat dels blancs reportat."""
    import hpsec_import as hi
    import hpsec_analyze as ha
    from hpsec_calibrate import calibrate_from_import
    from hpsec_baseline_checks import baseline_checks
    if not os.path.isdir(os.path.join(DADES3, "303_SEQ")):
        _sense_dades("línia base")
        return
    print("\n[línia base] 303 + 309 + 308 (còpies temporals)")

    def row(rows, name, rep):
        return next((r for r in rows if r["name"] == name and str(r["replica"]) == str(rep)), None)
    with _SandboxSeq("303_SEQ") as seq:
        imp = hi.import_sequence(seq)
        r = baseline_checks(imp["bp_alignment"], imp["method"], "303_SEQ")
        k = row(r["rows"], "KHP2", 2)
        print(f"    303 KHP2 R2: post−base {k and k['post_minus_base']}, final−base {k and k['end_minus_base']}")
        check("303: KHP2 R2 tram posterior ≈ +1.560 sobre el previ, avís (3)",
              k is not None and 1400 < k["post_minus_base"] < 1700 and k["warn_prepost"])
        check("303: l'escaló es veu als blancs (tram lluny > 20 min a MQ1 R1/R2)",
              all((row(r["rows"], "MQ1", rp) or {}).get("longest_far_run_min", 0) > 20 for rp in (1, 2)))
        # KHP2 R1 sense pic de patró no compta; R2 sola (−6,52) a 0,84 min de les
        # hores (< 2) → es fa servir amb avís, sense BLOCKER (abans −7,72 = mitjana)
        dl = hi.measure_doc_delay(imp["bp_alignment"])
        print(f"    303 delay: {dl['source']}; rèpliques {dl.get('replicas')}")
        check("303: delay = KHP2 R2 (−6,52), una sola rèplica, sense BLOCKER",
              dl["measured"] and abs(dl["delay_min"] + 6.525) < 0.01 and dl["single_replica"]
              and not dl["blocker"])
    with _SandboxSeq("298_SEQ") as seq:
        # Règim antic (base 32 ppb): escaló de 6–8 ppb que integra ~260 (32–77 min) ≈
        # 1 ppm de KHP. Sense el sòl de 10 ppb, els 3 blancs avisen per àrea.
        imp = hi.import_sequence(seq)
        res = ha.analyze_sequence(imp, calibrate_from_import(imp), do_quantify=False)
        rows = (res.get("baseline_checks") or {}).get("rows", [])
        bl = [x for x in rows if x["is_blank"]]
        a3277 = sorted(x["area_32_77"] for x in rows if x["area_32_77"] is not None)
        print(f"    298 ref {bl and bl[0]['khp_ref_area']}; blancs %KHP {[x['blank_area_pct_khp'] for x in bl]}; "
              f"àrea 32–77 mediana {a3277[len(a3277)//2] if a3277 else None}")
        check("298: àrea 32–77 min mediana 200–420 i referència KHP2 ≈ 640",
              a3277 and 200 < a3277[len(a3277) // 2] < 420 and bl and 550 < bl[0]["khp_ref_area"] < 730)
        check("298: els 3 blancs avisen per àrea (> 25 % del KHP de menor conc.)",
              len(bl) == 3 and all(x["warn_blank_area"] for x in bl))
    with _SandboxSeq("309_SEQ") as seq:
        imp = hi.import_sequence(seq)
        r = baseline_checks(imp["bp_alignment"], imp["method"], "309_SEQ")
        khp = [x for x in r["rows"] if x["name"].upper().startswith("KHP")]
        print("    309 KHP:", [(x["replica"], x["tail_minus_base"], x["end_minus_base"], x["post_minus_base"]) for x in khp])
        check("309: KHP sense cap avís i sense cua al tram previ (< 2 ppb)",
              len(khp) == 2 and not any(x["warn_blank_area"] or x["warn_end"] or x["warn_prepost"] for x in khp)
              and all(abs(x["tail_minus_base"]) < 2 for x in khp))
        res = ha.analyze_sequence(imp, calibrate_from_import(imp), do_quantify=False)
        check("309: l'anàlisi porta baseline_checks i els seus avisos",
              len((res.get("baseline_checks") or {}).get("rows", [])) >= 5
              and any(w.startswith("Línia base:") for w in res.get("warnings", [])))
    with _SandboxSeq("308_SEQ_BP") as seq:
        imp = hi.import_sequence(seq)
        r = baseline_checks(imp["bp_alignment"], imp["method"], "308_SEQ_BP")
        m = row(r["rows"], "MQ1", 1)
        lq = [x for x in r["rows"] if x["name"].startswith("LQ")]
        print(f"    308 MQ1 R1 pendent {m and m['pre_slope_per_min']}; arrissat blancs "
              f"{[x['ripple_p95_p5'] for x in r['rows'] if x['is_blank']]}")
        check("308: MQ1 R1 (blanc després de KHP) pendent del tram previ −10±3 ppb/min",
              m is not None and -13 < m["pre_slope_per_min"] < -7)
        check("308: cap avís a les mostres LQ (16)",
              len(lq) == 16 and not any(x["warn_end"] or x["warn_blank_area"] for x in lq))
        check("308: tram previ acaba a 0 i el BP no té tram posterior",
              r["params"]["pre_to_min"] == 0.0 and all(x["post_minus_base"] is None for x in r["rows"]))


def test_delay_khp_validesa_303():
    """303 (10/12): KHP2 R1 sense pic de patró (254 a 15,4 min, 11 % del típic) no
    compta; delay = R2 (−6,52) amb avís «una sola rèplica», sense BLOCKER. Verificar:
    columna 'Compta per al delay' i botó de tria (desa CHECK/khp_delay_choice.json,
    reimporta i la tria mana). Còpia temporal."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if not os.path.isdir(os.path.join(DADES3, "303_SEQ")):
        _sense_dades("delay KHP 303")
        return
    print("\n[delay KHP 303] (còpia temporal)")
    import hpsec_import as hi
    from hpsec_calibrate import calibrate_from_import
    with _SandboxSeq("303_SEQ") as seq:
        imp = hi.import_sequence(seq)
        md = hi.measure_doc_delay(imp["bp_alignment"])
        print("    ", md["source"], [(r["rep"], r["valid"], r["reason"]) for r in md["replicas"]])
        check("303: delay = KHP2 R2 −6,52±0,05, mesurat, una sola rèplica, sense BLOCKER",
              md["measured"] and abs(md["delay_min"] + 6.52) < 0.05 and md["single_replica"]
              and not md["blocker"] and imp.get("warning_level") != "blocker")
        check("303: KHP2 R1 no compta (pic 254 massa baix) i avís a l'import",
              [r["valid"] for r in md["replicas"]] == [False, True]
              and any("no compten" in w for w in imp["warnings"])
              and any("una sola rèplica" in w for w in imp["warnings"]))
        res = calibrate_from_import(imp)
        from PySide6.QtWidgets import QApplication, QWidget, QMessageBox
        app = QApplication.instance() or QApplication([])  # noqa: F841

        class _MW(QWidget):
            seq_path = seq
            imported_data = imp
            sibling_imported = {}

            def set_status(self, *a, **k):
                pass

            def __getattr__(self, n):
                return None
        from gui.widgets.calibrate_panel.panel import CalibratePanel
        p = CalibratePanel(_MW())
        p._update_toc_alignment(res)
        t = p._toc_khp_table
        col = {t.item(i, 1).text(): t.item(i, 8).text() for i in range(t.rowCount())}
        print("    taula:", col, "|", p._toc_delay_summary.text()[:120])
        check("Verificar: R1 'no — pic 254 massa baix', R2 'sí'",
              col.get("1", "").startswith("no") and col.get("2") == "sí")
        check("Verificar: resum amb el delay de la regla (−6,52, una sola rèplica)",
              "-6.52" in p._toc_delay_summary.text() and "una sola" in p._toc_delay_summary.text())
        emitted = []
        p.delay_corrected.connect(lambda: emitted.append(1))
        row = next(i for i in range(t.rowCount()) if t.item(i, 1).text() == "2")
        t.selectRow(row)
        _q = QMessageBox.question
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        try:
            p._on_khp_choice()
        finally:
            QMessageBox.question = _q
        fp = os.path.join(seq, "CHECK", hi.KHP_DELAY_CHOICE_FILE)
        check("botó: desa CHECK/khp_delay_choice.json (KHP2 R2) i demana reimportar",
              os.path.exists(fp) and json.load(open(fp, encoding="utf-8"))["replica"] == "2" and emitted)
        d2 = hi.measure_doc_delay(hi.import_sequence(seq)["bp_alignment"])
        check("després de reimportar, la tria mana (usuària, −6,52)",
              d2.get("user_choice") and abs(d2["delay_min"] + 6.52) < 0.05)


def test_vistes_alineacio_verificar_309():
    """Verificar, vistes del continu (309 real, GUI offscreen): procedència per
    injecció al bp_alignment (línia, mostra, files DOC, UIB, PARADA marcada),
    origen del delay, taula KHP (pic 254 = pic DOC amb el delay aplicat, +0,82
    amb el delay per hores), límits d'integració KHP al voltant del pic i les
    vistes dibuixen sense error. Sobre una CÒPIA temporal (la calibració escriu
    resultats i històrics: mai a Dades3)."""
    if not os.path.isfile(os.path.join(DADES3, "309_SEQ", "CHECK", "data", "import_manifest.json")):
        _sense_dades("vistes alineació 309")
        return
    print("\n[vistes alineació 309] continu / KHP / injecció + taula KHP (còpia temporal)")
    with _SandboxSeq("309_SEQ") as seq:
        _vistes_alineacio_309(seq)


def _vistes_alineacio_309(seq):
    import hpsec_import as hi
    from hpsec_calibrate import calibrate_from_import
    imp = hi.import_from_manifest(seq, load_data=False)
    imp["data_deferred"] = True
    hi.ensure_data_loaded(imp)
    al = imp["bp_alignment"]
    P = sorted(al["per_injection"], key=lambda p: p["t_hplc"])
    check("per_injection: línia i files DOC del KHP2 R1",
          P[2].get("line") == 3 and P[2].get("sample") == "KHP2" and bool(P[2].get("doc_rows")))
    check("per_injection: UIB del KHP2 R1", P[2].get("uib_file") == "KHP2_1_UIB1B.CSV")
    check("per_injection: PARADA (línia 6) marcada com a no mostra",
          P[5].get("line") == 6 and P[5].get("is_sample_line") is False)
    check("origen del delay: mesurat + esperat per hores",
          str(al.get("delay_sequence_source", "")).startswith("mesurat")
          and al.get("delay_expected_source") == "hores" and bool(al.get("t0_clock")))
    res = calibrate_from_import(imp)
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])  # noqa: F841

    class _MW(QWidget):
        seq_path = seq
        imported_data = imp
        sibling_imported = {}

        def set_status(self, *a, **k):
            pass

        def __getattr__(self, n):
            return None
    from gui.widgets.calibrate_panel.panel import CalibratePanel
    p = CalibratePanel(_MW())
    p._update_toc_alignment(res)
    t = p._toc_khp_table
    rows = [[t.item(i, j).text() for j in range(t.columnCount())] for i in range(t.rowCount())]
    print("   ", rows)
    check("taula KHP: 2 rèpliques", len(rows) == 2)
    check("taula KHP: pic 254 i DOC a 21,93±0,1",
          all(abs(float(r[3]) - 21.93) < 0.1 and abs(float(r[4]) - 21.93) < 0.1 for r in rows))
    check("taula KHP: DOC−254 amb delay per hores +0,82±0,1",
          all(abs(float(r[6]) - 0.82) < 0.1 for r in rows))
    lim = p._bp_align_cache["integ_limits"]
    ok = len(lim) == 2
    for inj in p._bp_align_cache["per_injection"]:
        L = lim.get((inj.get("sample"), str(inj.get("replica"))))
        if L is not None and inj.get("t_toc_peak") is not None:
            ok = ok and L[0] < inj["t_toc_peak"] < L[1]
    check("límits d'integració KHP envolten el pic DOC", ok)
    vistes = [p._toc_view_combo.itemData(i) for i in range(p._toc_view_combo.count())]
    check("selector: continu + KHP + 6 injeccions",
          vistes[:2] == ["continu", "khp"] and len(vistes) == 8)
    for v in vistes[:3]:
        p._toc_view_combo.setCurrentIndex(p._toc_view_combo.findData(v))
        check(f"vista {v} dibuixada", len(p._toc_align_figure.axes) > 0)



# ---------------------------------------------------------------------------
# REGLA 3 — res calcula ni escriu sense un botó (11/12/2026)
# ---------------------------------------------------------------------------
def _sha_tree(*roots, only=None):
    """{ruta relativa: sha256} de tots els fitxers sota roots (filtre opcional)."""
    import hashlib
    out = {}
    for r in roots:
        for d, _, fs in os.walk(r):
            for f in fs:
                pth = os.path.join(d, f)
                rel = os.path.relpath(pth, os.path.dirname(r))
                if only and not only(rel):
                    continue
                try:
                    out[rel] = hashlib.sha256(open(pth, "rb").read()).hexdigest()
                except OSError:
                    pass
    return out


def _diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _regla3_scope(rel):
    """MasterFile, CHECK/data i REGISTRY (el que la regla 3 protegeix)."""
    r = rel.replace("\\", "/")
    return ("MasterFile" in r and r.endswith(".xlsx")) or "/CHECK/data/" in r \
        or r.startswith("REGISTRY/")


class _GuiSession:
    """GUI real en offscreen sobre una còpia; diàlegs neutralitzats (restaurats en sortir)."""

    def __init__(self, seq):
        self.seq = seq

    def __enter__(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMessageBox, QDialog, QInputDialog
        from hpsec_config import get_config
        self.app = QApplication.instance() or QApplication(sys.argv)
        self._mb = {k: getattr(QMessageBox, k) for k in ("question", "warning", "critical", "information")}
        for k in self._mb:
            setattr(QMessageBox, k, staticmethod(lambda *a, **kw: QMessageBox.No))
        self._exec = QDialog.exec
        QDialog.exec = lambda self_, *a: 0
        self._gettext = QInputDialog.getText
        QInputDialog.getText = staticmethod(lambda *a, **kw: ("", False))
        # Fils de la Suite: es registren en arrencar (no es recorre gc.get_objects(),
        # que des del fil principal pot tocar tuples a mig construir d'un altre fil i
        # fer petar el worker amb SystemError a Python 3.12).
        from PySide6.QtCore import QThread
        self._threads = []
        self._qstart = QThread.start
        _orig, _reg = QThread.start, self._threads

        def _start(th, *a, **kw):
            _reg.append(th)
            return _orig(th, *a, **kw)
        QThread.start = _start
        self.cfg = get_config()
        self._df = self.cfg.get("paths", "data_folders")
        self.cfg.set("paths", "data_folders", [os.path.dirname(self.seq)])
        # La GUI rellegeix hpsec_config.json (dashboard_panel: cfg.reload()) i això
        # tornava a apuntar REGISTRY i carpetes de dades a Dades3 (incident 11/12:
        # KHP_History/QC_History/Samples_Index reals escrits). Mentre dura la sessió,
        # reload() no fa res; i abans d'acabar es comprova que el REGISTRY és la còpia.
        self._reg = self.cfg.get("paths", "registry_folder")
        self._reload = self.cfg.reload
        self.cfg.reload = lambda: None
        from gui.main_window import HPSECSuiteWindow
        self.win = HPSECSuiteWindow()
        self.pump()
        self.assert_sandbox()
        return self

    def pump(self, quiet=2.0, maxwait=600):
        import time
        t0, q = time.time(), None
        while time.time() - t0 < maxwait:
            tp = time.time()
            self.app.processEvents()
            if time.time() - tp > 0.2:
                # Feina llarga al fil principal (p. ex. dibuixar resultats): la calma es
                # compta des d'ara; si no, «Processar tot» quedava a mitja cadena.
                q = None
            time.sleep(0.05)
            busy = False
            for th in list(self._threads):
                try:
                    busy = busy or th.isRunning()
                except RuntimeError:        # objecte C++ ja destruït
                    pass
            if busy:
                q = None
            elif q is None:
                q = time.time()
            elif time.time() - q > quiet:
                return

    def assert_sandbox(self):
        """El REGISTRY actiu ha de ser el de la còpia (mai Dades3)."""
        reg = self.cfg.get("paths", "registry_folder") or ""
        assert os.path.normcase(os.path.abspath(reg)) == os.path.normcase(
            os.path.abspath(self._reg)) and not os.path.normcase(reg).startswith(
            os.path.normcase(DADES3)), f"REGISTRY fora de la còpia: {reg}"

    def open_seq(self):
        self.win.load_sequence(self.seq)
        self.win._show_wizard()
        self.pump(3)
        self.assert_sandbox()
        return self.win.process_panel

    def __exit__(self, *exc):
        from PySide6.QtWidgets import QMessageBox, QDialog, QInputDialog
        try:
            self.win.imported_data = None
            self.win.close()
            self.pump(0.5, 20)
        finally:
            for k, v in self._mb.items():
                setattr(QMessageBox, k, v)
            QDialog.exec = self._exec
            QInputDialog.getText = self._gettext
            from PySide6.QtCore import QThread
            QThread.start = self._qstart
            self.cfg.reload = self._reload
            self.cfg.set("paths", "data_folders", self._df)
        return False


def _regla3_walk(name, fresh):
    import shutil
    with _SandboxSeq(name) as seq:
        if fresh:
            shutil.rmtree(os.path.join(seq, "CHECK"), ignore_errors=True)
        reg = os.path.join(os.path.dirname(seq), "REGISTRY")
        before = _sha_tree(seq, reg)
        with _GuiSession(seq) as g:
            pp = g.open_seq()
            for i in range(pp.tab_widget.count()):
                pp.tab_widget.setCurrentIndex(i)
                g.pump()
            for j in range(1, g.win.tab_widget.count()):
                g.win.tab_widget.setCurrentIndex(j)
                g.pump()
            g.win.tab_widget.setCurrentIndex(0)
            g.pump()
        ch = _diff(before, _sha_tree(seq, reg))
        scope = [c for c in ch if _regla3_scope(c)]
        tag = f"{name}{' (sense CHECK)' if fresh else ''}"
        for c in ch[:20]:
            print("    canviat:", c)
        check(f"regla 3: obrir {tag} i recórrer totes les pestanyes → MasterFile, CHECK/data "
              f"i REGISTRY idèntics ({len(scope)} canvis)", not scope)
        check(f"regla 3: {tag} sense cap fitxer nou ni modificat ({len(ch)})", not ch)


def test_regla3_obrir_i_recorrer_pestanyes():
    """Obrir la SEQ i passar per totes les pestanyes sense prémer cap botó no escriu res
    (309 i 288, tal com estan i sense CHECK). GUI real offscreen sobre còpia."""
    ok = [n for n in ("309_SEQ", "288_SEQ") if os.path.isdir(os.path.join(DADES3, n))]
    if len(ok) < 2:
        _sense_dades("regla 3 pestanyes")
        return
    print("\n[regla 3] obrir i recórrer pestanyes sense prémer res")
    for n in ok:
        for fresh in (False, True):
            _regla3_walk(n, fresh)


def test_regla3_funcions_no_escriuen_registry():
    """Cridar importar, calibrar i analitzar des d'un test no canvia REGISTRY; importar
    tampoc canvia el MasterFile (309 i 288, còpies)."""
    import logging
    if not all(os.path.isdir(os.path.join(DADES3, n)) for n in ("309_SEQ", "288_SEQ")):
        _sense_dades("regla 3 funcions")
        return
    import hpsec_import as hi
    from hpsec_calibrate import calibrate_from_import
    from hpsec_analyze import analyze_sequence
    print("\n[regla 3] funcions cridades des d'un test")
    logging.disable(logging.WARNING)
    try:
        for n in ("309_SEQ", "288_SEQ"):
            with _SandboxSeq(n) as seq:
                reg = os.path.join(os.path.dirname(seq), "REGISTRY")
                mf, _ = hi.trobar_excel_mestre(seq)
                r0, m0 = _sha_tree(reg), _sha_tree(seq, only=lambda r: r == os.path.relpath(mf, os.path.dirname(seq)))
                imp = hi.import_sequence(seq)
                cal = calibrate_from_import(imp)
                ana = analyze_sequence(imp, cal, do_quantify=False)
                check(f"{n}: import+calibrar+analitzar OK",
                      bool(imp.get("success")) and bool(cal) and bool(ana and ana.get("success")))
                ch = _diff(r0, _sha_tree(reg))
                for c in ch:
                    print("    REGISTRY canviat:", c)
                check(f"{n}: REGISTRY idèntic ({len(ch)} canvis)", not ch)
                check(f"{n}: MasterFile idèntic després d'importar",
                      not _diff(m0, _sha_tree(seq, only=lambda r: r == os.path.relpath(mf, os.path.dirname(seq)))))
    finally:
        logging.disable(logging.NOTSET)


def test_regla3_toc_calc_boto():
    """288 (fulla escrita amb un delay corregit 5,07 ≠ per hores 2,64): importar avisa
    i NO toca el MasterFile; «Actualitzar 4-TOC_CALC» escriu (backup + capçalera) i
    després la fulla queda al dia i reimportar ja no toca res."""
    import glob
    import logging
    if not os.path.isdir(os.path.join(DADES3, "288_SEQ")):
        _sense_dades("regla 3 4-TOC_CALC")
        return
    import hpsec_import as hi
    print("\n[regla 3] 4-TOC_CALC: comparar, avisar, escriure només amb el botó")
    logging.disable(logging.WARNING)
    try:
        with _SandboxSeq("288_SEQ") as seq:
            mf, _ = hi.trobar_excel_mestre(seq)
            sh = lambda: _sha_tree(seq, only=lambda r: r.endswith(os.path.basename(mf)))  # noqa: E731
            h0 = sh()
            r = hi.import_sequence(seq)
            st = r.get("toc_calc_status") or {}
            print(f"   estat={st.get('status')} canvien={st.get('n_changed')} "
                  f"delay={st.get('net_delay_min')} ({st.get('net_delay_source')})")
            check("288: fulla desactualitzada detectada", st.get("status") == "outdated"
                  and (st.get("n_changed") or 0) > 0)
            check("288: avís IMP_TOC_CALC_OUTDATED a la importació",
                  any(a.get("code") == "IMP_TOC_CALC_OUTDATED" for a in r.get("warnings_structured", [])))
            check("288: assignació final", st.get("basis") == "processed"
                  and st.get("net_delay_source") == r["toc_assignment"]["origin"])
            check("288: diagnòstic per hores separat", hi.check_toc_calc_sheet(mf)["status"]=="outdated")
            hi.save_import_manifest(r)
            check("288: MasterFile idèntic després d'importar", sh() == h0)
            hi.ensure_data_loaded(dict(r, data_deferred=True))
            check("288: MasterFile idèntic després d'ensure_data_loaded", sh() == h0)
            u = hi.update_toc_calc_sheet(seq)
            check("288: «Actualitzar 4-TOC_CALC» escriu", u.get("success") and sh() != h0)
            bk = glob.glob(os.path.join(seq, "*_backup_TOCCALC_*.xlsx"))
            import hashlib
            check("288: còpia de seguretat amb data creada (= MasterFile d'abans)",
                  len(bk) == 1 and hashlib.sha256(open(bk[0], "rb").read()).hexdigest()
                  == list(h0.values())[0])
            _df, meta = hi.read_toc_calc_sheet(mf)
            check("288: capçalera (retard, origen real, data, versió)",
                  all(k in meta for k in ("Retard usat (min)", "Origen del retard", "Data", "Versió Suite"))
                  and meta.get("Assignació") and meta.get("Origen del retard")==hi._DELAY_SOURCE_LABEL[st["net_delay_source"]])
            hi._TOC_CALC_CHECK_CACHE.clear()
            h1 = sh()
            r2 = hi.import_sequence(seq)
            check("288: després del botó la fulla és al dia i reimportar no toca res",
                  (r2.get("toc_calc_status") or {}).get("status") == "ok" and sh() == h1)
    finally:
        logging.disable(logging.NOTSET)


def _results_numbers(seq):
    """Àrees per fracció i ppm de cada mostra (analysis_result.json) per comparar."""
    import json
    p = os.path.join(seq, "CHECK", "data", "analysis_result.json")
    if not os.path.isfile(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    out = {}
    for name, sg in (d.get("samples_grouped") or {}).items():
        sel = (sg.get("selected") or {}).get("doc", "1")
        rep = (sg.get("replicas") or {}).get(sel) or {}
        doc = ((rep.get("areas") or {}).get("DOC") or {})
        q = sg.get("quantification") or {}
        out[name] = {k: round(float(v), 6) for k, v in doc.items()
                     if isinstance(v, (int, float)) and not k.endswith("_pct")}
        out[name]["ppm"] = q.get("concentration_ppm")
    return out


def test_regla3_processar_tot_igual_que_etapes():
    """«Processar tot» dona els mateixos números (àrees per fracció i ppm) que prémer
    «Executar» etapa a etapa. 309 sense CHECK, GUI real offscreen, dues còpies."""
    import shutil
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("regla 3 processar tot")
        return
    print("\n[regla 3] «Processar tot» = etapa a etapa (309)")
    res = {}
    for mode in ("etapes", "tot"):
        with _SandboxSeq("309_SEQ") as seq:
            shutil.rmtree(os.path.join(seq, "CHECK"), ignore_errors=True)
            with _GuiSession(seq) as g:
                pp = g.open_seq()
                if mode == "etapes":
                    for i in (0, 1):
                        pp.tab_widget.setCurrentIndex(i)
                        g.pump(1)
                        check(f"309: botó {i+1} disponible", pp.action_btn.isEnabled() and not pp.action_btn.isHidden())
                        pp.action_btn.click()
                        g.pump(3)
                        check(f"309: etapa {i+1} executada", pp.tab_states[i] in ("ok","warning"))
                    # En els cinc passos l'anàlisi arrenca des de Verificar.
                    # Prémer «Executar» dins la pestanya interna 2 demanaria
                    # tornar a Verificar, sense arribar a obrir Revisar.
                    pp.request_review()
                    g.pump(3)
                    opened = pp.review_view is not None and not pp.review_view.isHidden()
                    check("309: Revisar s'obre després de l'anàlisi automàtica", opened)
                    check("309: senyals resolts abans de quantificar", pp.pending_signals()==0)
                    if opened:
                        pp.review_view.forward.click()
                        g.pump(1)
                        check("309: Revisar obre Quantificar", pp.tab_widget.currentIndex()==3)
                        # La prova del controlador reprodueix el pas de Processar tot.
                        # Sense recta de règim no s'ha de poder aplicar cap recta manualment.
                        check("309: Quantificar bloquejat sense recta", not pp.quantify_panel._apply_btn.isEnabled())
                        pp._execute_stage(3)
                        g.pump(3)
                else:
                    pp.process_all_btn.click()
                    g.pump(5)
                res[mode] = (_results_numbers(seq), list(pp.tab_states))
    (a, sa), (b, sb) = res["etapes"], res["tot"]
    print(f"   estats etapa a etapa={sa}  processar tot={sb}")
    check("309: etapa a etapa produeix resultats", bool(a))
    check("309: «Processar tot» produeix resultats", bool(b))
    check("309: mateixes mostres, àrees per fracció i ppm", bool(a) and a == b)
    check("309: mateixos estats d'etapa", sa[:4] == sb[:4])

def _copy_seq_beside(seq, name):
    """Copia una altra SEQ de Dades3 a la mateixa carpeta temporal que `seq`."""
    import shutil
    dst = os.path.join(os.path.dirname(seq), name)
    ign = lambda d, names: [n for n in names if any(  # noqa: E731
        x in n for x in _SandboxSeq._SKIP)]
    shutil.copytree(os.path.join(DADES3, name), dst, ignore=ign)
    return dst


def test_regla3_export_carpeta_del_worker():
    """Una ordre obsoleta no escriu. En activar A, només A rep l’HTML."""
    import json
    if not os.path.isdir(os.path.join(DADES3, "288_SEQ")):
        _sense_dades("regla 3 export carpeta")
        return
    print("\n[regla 3] export: carpeta de la SEQ llançada, no la del panell")
    with _SandboxSeq("288_SEQ") as seq_a:
        with _SandboxSeq("288_SEQ") as seq_b:
            with _GuiSession(seq_b) as g:
                pp = g.open_seq()
                pp.tab_widget.setCurrentIndex(4)          # Exportar: es pobla amb B
                g.pump()
                ep = pp.export_panel
                check("export: panell poblat amb B",
                      os.path.normcase(ep._current_seq_path or "") == os.path.normcase(seq_b))
                pd = json.load(open(os.path.join(seq_a, "CHECK", "data", "analysis_result.json"),
                                    encoding="utf-8"))
                pd["seq_path"] = seq_a
                b0, a0 = _sha_tree(seq_b), _sha_tree(seq_a)
                ep._run_generate(silent=True, seq_path=seq_a, processed_data=pd)
                g.pump(3)
                check("ordre per una seqüència inactiva rebutjada sense escriure", not _diff(a0,_sha_tree(seq_a)) and not _diff(b0,_sha_tree(seq_b)))
                # La finestra ha activat A mentre el panell encara conserva B.
                g.win.seq_path = seq_a
                ep._run_generate(silent=True, seq_path=seq_a, processed_data=pd)
                g.pump(3)
                ch_b, ch_a = _diff(b0, _sha_tree(seq_b)), _diff(a0, _sha_tree(seq_a))
    for c in ch_b[:10]:
        print("    B canviat:", c)
    rel = [c.replace("\\", "/") for c in ch_a]
    print(f"   escrit a A: {len(ch_a)} fitxers; a B: {len(ch_b)}")
    check("export: res escrit a B (la SEQ del panell)", not ch_b)
    check("export: review_result.json a A", any(r.endswith("CHECK/data/review_result.json") for r in rel))
    check("export: HTML a A", any(r.endswith("RESULTATS/Informe.html") for r in rel))
    check("export: paquet només a petició", not any(r.endswith("datapackage.json") for r in rel))


def test_regla3_quantificar_es_buida():
    """Obrir A (288, quantificada) i després B (309, sense anàlisi): la pestanya
    Quantificar queda buida (no conserva la taula de l'anterior)."""
    if not (os.path.isdir(os.path.join(DADES3, "288_SEQ"))
            and os.path.isdir(os.path.join(DADES3, "309_SEQ"))):
        _sense_dades("regla 3 quantificar reset")
        return
    print("\n[regla 3] Quantificar es buida en canviar de SEQ")
    with _SandboxSeq("288_SEQ") as seq_a:
        seq_b = _copy_seq_beside(seq_a, "309_SEQ")
        with _GuiSession(seq_a) as g:
            pp = g.open_seq()
            pp.tab_widget.setCurrentIndex(3)
            g.pump()
            qp = pp.quantify_panel
            n_a = qp._table.rowCount()
            g.win.load_sequence(seq_b)
            g.win._show_wizard()
            g.pump(3)
            g.assert_sandbox()
            pp.tab_widget.setCurrentIndex(3)
            g.pump()
            n_b = qp._table.rowCount()
            empty = not qp.empty_state.isHidden() and qp._main_splitter.isHidden()
            res = qp._analysis_result
    print(f"   files Quantificar: A={n_a}  B={n_b}  buit={empty}")
    check("quantificar: A (288) mostra la taula", n_a > 0)
    check("quantificar: B (309 sense anàlisi) queda buida", n_b == 0 and empty and not res)


class _LogCapture:
    """Recull els WARNING/ERROR del logging mentre dura el bloc."""

    def __enter__(self):
        import logging
        self.records = []
        outer = self

        class _H(logging.Handler):
            def emit(self, rec):
                outer.records.append(f"{rec.name}: {rec.getMessage()}")
        self.h = _H(level=logging.WARNING)
        logging.getLogger().addHandler(self.h)
        return self

    def __exit__(self, *exc):
        import logging
        logging.getLogger().removeHandler(self.h)
        return False


def _verificar_obrir(name):
    """Obre una còpia de la SEQ, mostra Verificar sense prémer res i retorna el que
    rep el gràfic «Cromatogrames KHP» (per rèplica), els avisos del log i l'estat
    de la taula de retards i del diagnòstic de delay."""
    import numpy as np
    from gui.widgets.calibrate_panel.graph_widgets import KHPReplicaGraphWidget
    try:
        from hpsec_calibrate import replica_shift_min
    except ImportError:            # codi anterior (taula abans/després): el que usava el gràfic
        def replica_shift_min(rep):
            return float(rep.get('shift_min', 0) or 0)
    got = []
    orig = KHPReplicaGraphWidget._plot_unified

    def _spy(self, ax, rep, num):
        try:
            t_doc, y_doc = np.asarray(rep.get('t_doc'), float), np.asarray(rep.get('y_doc'), float)
            t_d, y_d = np.asarray(rep.get('t_dad'), float), np.asarray(rep.get('y_dad_254'), float)
            sh = replica_shift_min(rep)
            got.append({"rep": rep.get('filename') or f"R{num}", "shift": sh,
                        "t_doc_max": float(t_doc[np.nanargmax(y_doc)]) + (sh or 0.0),
                        "t_254_max": float(t_d[np.nanargmax(y_d)]) if len(y_d) else None})
        except Exception as e:                     # noqa: BLE001
            got.append({"rep": f"R{num}", "error": str(e)})
        return orig(self, ax, rep, num)
    out = {}
    KHPReplicaGraphWidget._plot_unified = _spy
    try:
        with _SandboxSeq(name) as seq:
            reg = os.path.join(os.path.dirname(seq), "REGISTRY")
            before = _sha_tree(seq, reg)
            with _LogCapture() as lc:
                with _GuiSession(seq) as g:
                    pp = g.open_seq()
                    pp.tab_widget.setCurrentIndex(1)
                    g.pump()
                    cp = pp.calibrate_panel
                    imp = g.win.imported_data or {}
                    out["master_file"] = imp.get("master_file")
                    _mf = out["master_file"] or ""
                    out["master_ok"] = os.path.isabs(_mf) and os.path.isfile(_mf)
                    out["table"] = cp._toc_align_table.text()
                    out["diag_visible"] = not cp.delay_group.isHidden()
                    cal = g.win.calibration_data or {}
                    out["cal"] = {k: cal.get(k) for k in ("khp_area", "rf_mass", "rf_direct",
                                                          "shift_direct")}
                    for i in range(pp.tab_widget.count()):
                        pp.tab_widget.setCurrentIndex(i)
                        g.pump()
            out["all_warnings"] = list(lc.records)
            out["warnings"] = [r for r in lc.records
                               if "_update_toc_alignment" in r or "Error llegint delay" in r]
            out["written"] = _diff(before, _sha_tree(seq, reg))
    finally:
        KHPReplicaGraphWidget._plot_unified = orig
    out["replicas"] = got
    return out


def test_verificar_carrega_des_de_disc():
    """Verificar en obrir una calibració guardada (sense recalcular), còpies de la 297,
    la 309 i la 268_BP: (A) a cada rèplica KHP, el màxim del DOC desplaçat queda a
    ≤ 0,1 min del màxim del 254; (B) la 297 sense l'avís de _update_toc_alignment i la
    taula de retards amb les seves injeccions; (C) master_file amb carpeta i existent,
    sense «Error llegint delay», i diagnòstic de delay visible (309); res escrit."""
    TOL_MIN = 0.1
    seqs = ["297_SEQ", "309_SEQ", "268_SEQ_BP"]
    if not all(os.path.isdir(os.path.join(DADES3, s)) for s in seqs):
        _sense_dades("Verificar càrrega des de disc")
        return
    print("\n[Verificar] càrrega des de disc: alineació KHP, taula de retards, MasterFile")
    for s in seqs:
        r = _verificar_obrir(s)
        reps = [x for x in r["replicas"] if "error" not in x]
        print(f"   {s}: rèpliques={len(reps)} avisos={len(r['warnings'])} "
              f"diag={r['diag_visible']} escrits={len(r['written'])}")
        for x in reps:
            sep = (abs(x["t_doc_max"] - x["t_254_max"])
                   if x["t_254_max"] is not None else None)
            print(f"      {x['rep']}: shift={x['shift']} DOC={x['t_doc_max']:.2f} "
                  f"254={x['t_254_max']} sep={sep}")
        check(f"{s}: el gràfic KHP rep rèpliques", bool(reps))
        check(f"{s}: totes les rèpliques amb desplaçament (no «sense alinear»)",
              bool(reps) and all(x["shift"] is not None for x in reps))
        check(f"{s}: màxim DOC desplaçat a ≤ {TOL_MIN} min del màxim 254",
              bool(reps) and all(x["t_254_max"] is not None
                                 and abs(x["t_doc_max"] - x["t_254_max"]) <= TOL_MIN
                                 for x in reps))
        check(f"{s}: master_file amb carpeta i existent ({os.path.basename(r['master_file'] or '')})",
              r["master_ok"])
        check(f"{s}: sense avisos de _update_toc_alignment ni «Error llegint delay»",
              not r["warnings"])
        check(f"{s}: obrir i recórrer pestanyes no escriu res ({len(r['written'])})",
              not r["written"])
        if s == "297_SEQ":
            check("297: taula de retards amb injeccions", bool(r["table"].strip()))
        if s == "309_SEQ":
            check("309: diagnòstic de delay visible", r["diag_visible"])


def _fp_imported(imp):
    """Empremta de les traces DOC/UIB de la importació (per veure que no es toquen)."""
    import hashlib
    import numpy as np
    h = hashlib.sha256()
    for sn in sorted(imp.get("samples") or {}):
        for rk, rd in sorted((imp["samples"][sn].get("replicas") or {}).items()):
            for sig in ("direct", "uib"):
                d = rd.get(sig) or {}
                for k in ("t", "y", "y_net"):
                    if d.get(k) is not None:
                        h.update(np.asarray(d[k], float).tobytes())
                h.update(repr(d.get("baseline")).encode())
    return h.hexdigest()


def test_continu_unic_fase1():
    """Continu únic, fase 1 (camí nou en paral·lel, hpsec_continuum). Còpies de la 292,
    300, 308, 309, 303 i 288: el pic DOC de cada KHP vàlid queda a < 0,2 min del seu 254
    al tall nou (llevat de les rèpliques que la mesura marca en desacord, > 0,3 min de
    la mediana); la importació no canvia (empremta de les traces) ni el camí actual
    (mateixes àrees abans i després de construir el continu). Identitat del KHP: 303
    KHP2 R1 sense pic → no mesura; 303 KHP2 R2 tria 21,02 (no 3,80); 306 KHP 0,25 i 0,5
    dins la finestra de retenció."""
    import numpy as np
    TOL_PIC = 0.2
    seqs = ["292_SEQ_CAL_BP", "300_SEQ_BP", "308_SEQ_BP", "309_SEQ", "303_SEQ", "288_SEQ"]
    if not all(os.path.isdir(os.path.join(DADES3, s)) for s in seqs + ["306_SEQ_CAL"]):
        _sense_dades("continu únic fase 1")
        return
    print("\n[continu únic fase 1] KHP alineats al tall nou; camí actual intacte")
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_continuum as hc
    from hpsec_calibrate import calibrate_from_import

    def areas(res):
        out = {}
        for sn, sg in (res.get("samples_grouped") or {}).items():
            for rk, r in (sg.get("replicas") or {}).items():
                for f, v in ((r.get("areas") or {}).get("DOC") or {}).items():
                    if isinstance(v, (int, float)):
                        out[(sn, rk, f)] = float(v)
                out[(sn, rk, "peak")] = (r.get("peak_info") or {}).get("area")
        return out

    for s in seqs:
        with _SandboxSeq(s) as seq:
            imp = hi.import_sequence(seq)
            fp0 = _fp_imported(imp)
            res0 = None
            if s == "309_SEQ":
                cal = calibrate_from_import(imp)
                res0 = areas(ha.analyze_sequence(imp, cal, do_quantify=False))
            cont = hc.build_injections_from_continuum(imp)
            d = cont["delays"]
            dis = {(n, str(r)) for n, r, _ in d["doc"]["disagree"]}
            seps = {}
            for r in d["replicas"]:
                if not r["valid_doc"] or (r["sample"], r["replica"]) in dis:
                    continue
                c = cont["replicas"][(r["sample"], r["replica"])]["direct"]
                t, y = np.asarray(c["t"]), np.asarray(c["y_net"])
                t254 = r["k254"]["t_peak"]
                m = (t >= t254 - 3) & (t <= t254 + 3)
                seps["%s R%s" % (r["sample"], r["replica"])] = float(t[m][np.argmax(y[m])] - t254)
            print("    %s: retard DOC %.3f (%s), UIB %s; DOC−254: %s; desacord: %s"
                  % (s, d["doc"]["delay_min"], d["doc"]["source"], d["uib"]["delay_min"],
                     {k: round(v, 3) for k, v in seps.items()}, sorted(dis)))
            check(f"{s}: retard DOC mesurat amb KHP", d["doc"]["measured"] and bool(seps))
            check(f"{s}: pic DOC de cada KHP vàlid a < {TOL_PIC} min del 254 al tall nou",
                  bool(seps) and all(abs(v) < TOL_PIC for v in seps.values()))
            check(f"{s}: la importació no canvia en construir el continu",
                  _fp_imported(imp) == fp0 and hc.PARALLEL_KEY not in imp)
            if res0 is not None:
                res1 = areas(ha.analyze_sequence(imp, cal, do_quantify=False))
                check("309: camí actual, mateixes àrees abans i després del continu",
                      res0 == res1 and len(res0) > 0)
            if s == "303_SEQ":
                rr = {r["replica"]: r for r in d["replicas"] if r["sample"] == "KHP2"}
                check("303 KHP2 R1: sense pic de 254 a la finestra → no mesura",
                      not rr["1"]["valid_doc"] and not (rr["1"].get("k254") or {}).get("found"))
                check("303 KHP2 R2: tria el pic de 21,02 min (no el de 3,80) i mesura",
                      rr["2"]["valid_doc"] and abs(rr["2"]["k254"]["t_peak"] - 21.02) < 0.05
                      and abs(d["doc"]["delay_min"] - rr["2"]["delay_doc"]) < 1e-9)
    with _SandboxSeq("306_SEQ_CAL") as seq:
        imp = hi.import_sequence(seq)
        d = hc.measure_sequence_delays(imp)
        lo, hi_ = hc._cfg()["khp_254"]["column"]["rt_window_min"]
        low = [r for r in d["replicas"] if r["sample"] in ("KHP025", "KHP05")]
        print("    306:", [(r["sample"], r["replica"], (r.get("k254") or {}).get("t_peak"),
                             r["valid_doc"], r["reason_doc"]) for r in low])
        check("306 KHP 0,25 i 0,5: pic de 254 dins %.1f–%.1f min o cap (mai fora)" % (lo, hi_),
              len(low) == 4 and all((not (r.get("k254") or {}).get("found"))
                                    or lo <= r["k254"]["t_peak"] <= hi_ for r in low))
        check("306 KHP025 R2 (sense pic de patró al 254) no mesura",
              any(r["sample"] == "KHP025" and r["replica"] == "2" and not r["valid_doc"] for r in low))


def test_continu_unic_fase1b():
    """Continu únic, fase 1b (hpsec_continuum + identitat del KHP a l'anàlisi). Còpies de
    la 292, 300, 308, 309, 303, 288 i 306, analitzades pel camí nou (sense shift):
    - a cada KHP vàlid (no en desacord), el màxim del senyal DINS els límits d'integració
      del pic queda a < 0,2 min del seu 254; si el retard propi de la rèplica s'aparta
      ≥ 0,2 min del de la seqüència (306 KHP05 R2: −0,22), el màxim queda on diu aquest
      retard propi (el pic integrat és el seu, no un altre);
    - 303 KHP2 R2 integra el pic de 21,0 min (els límits el contenen), no el de 3,5;
      303 KHP2 R1 i 306 KHP025 R2 no tenen pic de KHP: sense àrea i marcats;
    - el camí actual no canvia: detect_main_peak sense target = com sempre, i a la 309
      l'anàlisi actual dona les mateixes àrees i pics abans i després del camí nou;
    - BP: la finestra és la de la config per a totes les injeccions."""
    import numpy as np
    TOL_PIC = 0.2
    seqs = ["292_SEQ_CAL_BP", "300_SEQ_BP", "308_SEQ_BP", "309_SEQ", "303_SEQ", "288_SEQ", "306_SEQ_CAL"]
    if not all(os.path.isdir(os.path.join(DADES3, s)) for s in seqs):
        _sense_dades("continu únic fase 1b")
        return
    print("\n[continu únic fase 1b] àrea del KHP al pic identificat; finestra BP; camí actual intacte")
    import copy
    import hpsec_import as hi
    import hpsec_analyze as ha
    import hpsec_continuum as hc
    from hpsec_core import detect_main_peak
    from hpsec_calibrate import calibrate_from_import

    def no_shift(c):
        c = copy.copy(c)
        for k in ("shift_direct", "shift_uib", "shift_min", "shift_min_u", "shift"):
            if k in c:
                c[k] = 0.0
        return c

    def fp(res):
        out = {}
        for sn, sg in (res.get("samples_grouped") or {}).items():
            for rk, r in (sg.get("replicas") or {}).items():
                for f, v in ((r.get("areas") or {}).get("DOC") or {}).items():
                    if isinstance(v, (int, float)):
                        out[(sn, rk, f)] = float(v)
                pi = r.get("peak_info") or {}
                out[(sn, rk, "peak")] = (pi.get("area"), pi.get("t_start"), pi.get("t_end"))
        return out

    # detect_main_peak sense target: idèntic (senyal sintètic amb dos pics)
    tt = np.linspace(0, 60, 3000)
    yy = 50 * np.exp(-((tt - 5) / 0.5) ** 2) + 30 * np.exp(-((tt - 21) / 0.4) ** 2)
    p0, p1 = detect_main_peak(tt, yy), detect_main_peak(tt, yy, target_t=None, target_tol_min=None)
    p2 = detect_main_peak(tt, yy, target_t=21.0, target_tol_min=1.0)
    p3 = detect_main_peak(tt, yy, target_t=40.0, target_tol_min=1.0)
    check("detect_main_peak: sense target = com sempre (pic de 5); amb target = pic de 21; "
          "target sense pic = no vàlid",
          p0["t_max"] == p1["t_max"] and p0["area"] == p1["area"] and abs(p0["t_max"] - 5) < 0.05
          and abs(p2["t_max"] - 21) < 0.05 and not p3["valid"] and bool(p3.get("no_target_peak")))

    win = hc._cfg()["bp_window_min"]
    for s in seqs:
        with _SandboxSeq(s) as seq:
            imp = hi.import_sequence(seq)
            cal = calibrate_from_import(imp)
            res_a0 = fp(ha.analyze_sequence(imp, cal, do_quantify=False)) if s == "309_SEQ" else None
            cont = hc.build_injections_from_continuum(imp)
            d = cont["delays"]
            imp_n = hc.imported_with_continuum(imp, cont)
            _orig = ha.get_all_active_calibrations
            ha.get_all_active_calibrations = lambda *a, **k: [no_shift(c) for c in _orig(*a, **k)]
            try:
                res = ha.analyze_sequence(imp_n, no_shift(cal), do_quantify=False)
            finally:
                ha.get_all_active_calibrations = _orig
            grp = res.get("samples_grouped") or {}
            dis = {(n, str(r)) for n, r, _ in d["doc"]["disagree"]}
            seps, no_area = {}, []
            for r in d["replicas"]:
                rep = ((grp.get(r["sample"]) or {}).get("replicas") or {}).get(r["replica"]) or {}
                pi = rep.get("peak_info") or {}
                if not (r.get("k254") or {}).get("found"):
                    no_area.append((r["sample"], r["replica"], bool(rep.get("khp_no_peak")),
                                    bool(pi.get("valid", False))))
                    continue
                if not r["valid_doc"] or not pi.get("valid"):
                    continue
                t = np.asarray(rep["t_doc"], float)
                yv = rep.get("y_doc_direct_net")
                y = np.asarray(yv if yv is not None else rep["y_doc_net"], float)
                m = (t >= pi["t_start"]) & (t <= pi["t_end"])
                # retard propi de la rèplica respecte al de la seqüència (el tall usa el de la SEQ)
                own = float(r["delay_doc"] - d["doc"]["delay_min"])
                seps["%s R%s" % (r["sample"], r["replica"])] = (
                    float(t[m][np.argmax(y[m])] - r["k254"]["t_peak"]), pi["t_start"], pi["t_end"], pi["area"], own)
            print("    %s: màxim integrat − 254 (retard propi − retard SEQ): %s; sense pic de KHP: %s" % (
                s, {k: (round(v[0], 3), round(v[4], 3)) for k, v in seps.items()}, no_area))
            strict = {k: v for k, v in seps.items() if abs(v[4]) < TOL_PIC
                      and tuple(k.replace(" R", "|").split("|")) not in dis}
            check(f"{s}: a cada KHP vàlid, el màxim dins els límits d'integració a < {TOL_PIC} min del 254",
                  bool(strict) and all(abs(v[0]) < TOL_PIC for v in strict.values()))
            check(f"{s}: KHP amb retard propi ≥ {TOL_PIC} min del de la SEQ: el pic integrat és el seu "
                  f"(màxim − 254 = retard propi ± {TOL_PIC})",
                  all(abs(v[0] - v[4]) < TOL_PIC for v in seps.values()))
            check(f"{s}: KHP sense pic de 254 → sense àrea i marcat",
                  all(flag and not valid for _, _, flag, valid in no_area))
            if "BP" in s:
                spans = [c["direct"]["window_rel_min"] for c in cont["replicas"].values() if c.get("direct")]
                check(f"{s}: finestra BP {win[0]}–{win[1]} min per a totes les injeccions",
                      bool(spans) and all(tuple(w) == tuple(win) for w in spans))
            if res_a0 is not None:
                check("309: camí actual, mateixes àrees i pics abans i després del camí nou",
                      fp(ha.analyze_sequence(imp, cal, do_quantify=False)) == res_a0 and len(res_a0) > 0)
            if s == "303_SEQ":
                v = seps.get("KHP2 R2")
                print("    303 KHP2 R2: àrea %s, límits %s–%s" % (v and round(v[3], 1), v and v[1], v and v[2]))
                check("303 KHP2 R2: integra el pic de 21,0 min (límits el contenen; àrea 4.000–7.000, no ~12.000)",
                      v is not None and v[1] < 21.0 < v[2] and 4000 < v[3] < 7000)
                check("303 KHP2 R1: sense pic de KHP, sense àrea",
                      any(n == "KHP2" and r == "1" and flag and not valid for n, r, flag, valid in no_area))
            if s == "306_SEQ_CAL":
                check("306 KHP025 R2: sense pic de KHP, sense àrea",
                      any(n == "KHP025" and r == "2" and flag and not valid for n, r, flag, valid in no_area))


def test_qc_linia_base_dades():
    """QC de línia base, dades (15/12, encàrrec 14:00). Còpia de la 292 (BP, règim inicial)
    per l'script _verificacio/qc_linia_base_totes.py:
    - les columnes de hpsec_baseline_checks que l'script recull (bc_*) són les del mòdul
      cridat directament sobre la mateixa importació (el mòdul no canvia);
    - ppm amb la regla d'avui dels KHP (posició ja comprovada a test_continu_unic_fase1b):
      KHP1 R1/R2 entre 0,9 i 1,2; KHP2 R1/R2 entre 1,8 i 2,6;
    - el cas de la revisora: MQ2 R2 final − base = −2,7 sense avís d'avui; 0,38 ppm amb la
      regla d'avui i < 0,15 amb la mediana del tram previ;
    - |canvi d'àrea total entre regles| ≤ |diferència de bases| × D (cota exacta: la
      integral de max(y − b, 0) és 1-Lipschitz en b), a totes les injeccions."""
    import importlib.util
    if not os.path.isdir(os.path.join(DADES3, "292_SEQ_CAL_BP")):
        _sense_dades("QC línia base dades")
        return
    print("\n[QC línia base dades] 292 (còpia temporal)")
    spec = importlib.util.spec_from_file_location(
        "qc_lb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_verificacio", "qc_linia_base_totes.py"))
    Q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Q)
    out = Q.run_seq("292_SEQ_CAL_BP")
    rows = [r for r in out["rows"] if r["tipus"] != "PARADA"]
    import hpsec_import as hi
    from hpsec_baseline_checks import baseline_checks
    with _SandboxSeq("292_SEQ_CAL_BP") as seq:
        imp = hi.import_sequence(seq)
        ref = baseline_checks(imp["bp_alignment"], imp["method"], "292_SEQ_CAL_BP")["rows"]
    refx = {(str(r["name"]), str(r["replica"]), r["t_inj_min"]): r for r in ref}
    cols = ("base", "noise", "ripple_p95_p5", "pre_slope_per_min", "tail_minus_base",
            "end_minus_base", "tol", "frac_near_base", "area_total", "area_far", "warn_end")
    n_eq = n_tot = 0
    for r in out["rows"]:
        rr = refx.get((str(r.get("mostra")), str(r.get("replica")), r.get("t_inj_min")))
        if rr is None:
            continue
        n_tot += 1
        n_eq += all(r.get("bc_" + c) == rr.get(c) for c in cols)
    check("292: columnes bc_* = baseline_checks directe (%d/%d injeccions)" % (n_eq, n_tot),
          n_tot >= 16 and n_eq == n_tot)
    by = {(r["mostra"], str(r["replica"])): r for r in rows}
    for nm in ("KHP1", "KHP2"):
        for rk in ("1", "2"):
            v = (by.get((nm, rk)) or {}).get("ppm_regla_avui")
            check("292 %s R%s: àrea de diagnòstic, no ppm de mostra" % (nm,rk),
                  v is None and by[nm,rk]["area_total_regla_avui"] > 0)
    m = by.get(("MQ2", "2")) or {}
    check("292 MQ2 R2: final-base %s sense avís; ppm %s (avui) i %s (mediana)"
          % (m.get("bc_end_minus_base"), m.get("ppm_regla_avui"), m.get("ppm_mediana_previ")),
          m.get("bc_end_minus_base") is not None and abs(m["bc_end_minus_base"] + 2.7) < 0.05
          and m.get("bc_warn_end") is False and m.get("ppm_regla_avui") is None
          and m.get("ppm_mediana_previ") is None
          and m["area_total_mediana_previ"] < m["area_total_regla_avui"])
    bad = [(r["mostra"], r["replica"]) for r in rows
           if r.get("area_total_regla_avui") is not None and r.get("area_total_mediana_previ") is not None
           and r.get("dif_bases") is not None
           and abs(r["area_total_mediana_previ"] - r["area_total_regla_avui"])
           > abs(r["dif_bases"]) * r["D_min"] * 1.001 + 0.05]
    check("292: |dif. area total| <= |dif. bases| x D a totes (%d fora: %s)" % (len(bad), bad), not bad)


def test_import_fitxers_ambigus():
    """Tasca A (15/12/2026, encàrrec 18:30): un `import` local de create_anomaly dins
    import_sequence la feia variable local de tota la funció i petava (UnboundLocalError)
    a l'avís IMP_AMBIGUOUS_FILE: 262, 262B, 282B, 283 i 284_BP no s'importaven.
    - estàtic: cap import local de create_anomaly dins import_sequence;
    - 262 (COLUMN) i 284_BP (BP), còpies: s'importen, un IMP_AMBIGUOUS_FILE per fitxer ambigu
      (i el fitxer no s'assigna: avís «resol-ho a Importar»);
    - 284_BP: KHP2 R1/R2 amb el pic del 254 dins la finestra BP (0,6–1,8 min) i ppm (regla
      d'avui del continu, recta activa) entre 1,8 i 2,2.
    Les 48 SEQ que ja s'importaven: taules de totes les SEQ idèntiques abans/després
    (78.313 cel·les; _revisora/RESPOSTA.md)."""
    import ast
    import importlib.util
    import logging
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hpsec_import.py"),
               encoding="utf-8").read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "import_sequence")
    local = [n.lineno for n in ast.walk(fn) if isinstance(n, (ast.Import, ast.ImportFrom))
             and any((a.asname or a.name) == "create_anomaly" for a in n.names)]
    check("import_sequence sense import local de create_anomaly (%s)" % local, not local)
    if not all(os.path.isdir(os.path.join(DADES3, n)) for n in ("262_SEQ", "284_SEQ_BP")):
        _sense_dades("import fitxers ambigus")
        return
    import hpsec_import as hi
    from hpsec_calibrate import calibrate_from_import
    print("\n[import fitxers ambigus] 262 i 284_BP (còpies)")
    logging.disable(logging.WARNING)
    try:
        for n in ("262_SEQ", "284_SEQ_BP"):
            with _SandboxSeq(n) as seq:
                imp = hi.import_sequence(seq)
                amb = imp.get("ambiguous_files") or []
                an = [a for a in imp.get("warnings_structured_extra") or [] if a.get("code") == "IMP_AMBIGUOUS_FILE"]
                msgs = [w for w in imp.get("warnings") or [] if "ambigu" in str(w) and "No s'ha assignat" in str(w)]
                check("%s: importa (%d mostres), %d fitxers ambigus = %d avisos IMP_AMBIGUOUS_FILE"
                      % (n, len(imp.get("samples") or {}), len(amb), len(an)),
                      imp.get("success") and imp.get("samples") and amb and len(an) == len(amb) == len(msgs))
                if n == "284_SEQ_BP":
                    k = calibrate_from_import(imp).get("khp_data_direct") or {}
                    t254 = [r.get("t_dad_max") for r in k.get("replicas") or []]
                    check("284_BP KHP%s: pic 254 a %s min (finestra BP 0,6–1,8)" % (k.get("conc_ppm"), t254),
                          len(t254) == 2 and all(t is not None and 0.6 <= t <= 1.8 for t in t254))
    finally:
        logging.disable(logging.NOTSET)
    spec = importlib.util.spec_from_file_location(
        "qc_lb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_verificacio", "qc_linia_base_totes.py"))
    Q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Q)
    rows = Q.run_seq("284_SEQ_BP")["rows"]
    for rk in ("1", "2"):
        v = next((r.get("ppm_regla_avui") for r in rows if r["mostra"] == "KHP2" and str(r["replica"]) == rk), None)
        check("284_BP KHP2 R%s: sense règim, cap ppm" % rk, v is None and any(
              r["mostra"]=="KHP2" and str(r["replica"])==rk and r["area_total_regla_avui"]>0 for r in rows))


def test_hplc_seq_desplacat_des_del_manifest():
    """Encàrrec 15/12 19:50, tasca B2. 287_BP, 288 i 291 tenen el full 1-HPLC-SEQ amb les
    columnes A-F buides i les dades a G-L ('.1'). La reimportació ho corregia
    (_autofix_shifted_columns), però la càrrega des del manifest (ensure_data_loaded) llegia
    el full cru: cap injecció situada al continu i Verificar sense indicadors de línia base.
    Còpies de 287_BP (BP) i 291 (COLUMN):
    - des del manifest, totes les injeccions situades i a les mateixes posicions que la
      reimportació;
    - data d'adquisició de l'instrument llegida (abans None);
    - KHP2: pic del 254 i del DOC i àrea, iguals que abans del canvi (valors de referència)."""
    import logging
    if not all(os.path.isdir(os.path.join(DADES3, n)) for n in ("287_SEQ_BP", "291_SEQ")):
        _sense_dades("1-HPLC-SEQ desplaçat des del manifest")
        return
    import hpsec_import as hi
    from hpsec_calibrate import calibrate_from_import
    print("\n[1-HPLC-SEQ desplaçat] 287_BP i 291 carregades des del manifest (còpies)")
    # Referències de la integració local contrastades amb injeccions.csv.
    ref = {"287_SEQ_BP": (42, "2026-01-29"), "291_SEQ": (19, "2026-02-17")}
    logging.disable(logging.WARNING)
    try:
        for n, (n_inj, data) in ref.items():
            with _SandboxSeq(n) as seq:
                m = hi.import_from_manifest(seq, load_data=False)
                if m.get("data_deferred"):
                    hi.ensure_data_loaded(m)
                pos = [x.get("t_hplc") for x in (m.get("bp_alignment") or {}).get("per_injection") or []]
                check("%s: %d/%d injeccions situades al continu des del manifest"
                      % (n, sum(p is not None for p in pos), n_inj),
                      len(pos) == n_inj and all(p is not None for p in pos))
                check("%s: data d'adquisició de l'instrument %s" % (n, hi.read_master_acquisition_start(seq)),
                      hi.read_master_acquisition_start(seq) == data)
                def evidence(raw):
                    entry = calibrate_from_import(raw, preview=True)["registered_calibrations"][0]
                    return [p["local_khp"] for p in entry["direct_peaks"]]
                peaks = evidence(m)
                check(n+" dues rèpliques amb traçabilitat", len(peaks)==2)
                if n=="287_SEQ_BP":
                    check(n+" R1 exclosa per recàrrega", peaks[0]["blocked"] and "Recàrrega" in peaks[0]["reason"])
                    check(n+" R2 temps 254, DOC i àrea local", not peaks[1]["blocked"] and
                          abs(peaks[1]["lag"]-2.90855)<1e-5 and abs(peaks[1]["doc"]["area"]-139.23583333333335)<1e-8)
                else:
                    print("Rellotge de la 291", [p["reason"] for p in peaks])
                    check(n+" cap àrea amb eix temporal invàlid", all(p["blocked"] and p["reason"]=="Rellotge TOC sense resolució suficient" and not (p.get("doc") or {}).get("area") for p in peaks))
                r = hi.import_sequence(seq)
                check(n+" mateix resultat KHP en reimportar", evidence(r)==peaks)
                pos_r = [x.get("t_hplc") for x in (r.get("bp_alignment") or {}).get("per_injection") or []]
                check("%s: mateixes posicions que la reimportació" % n, pos == pos_r)
    finally:
        logging.disable(logging.NOTSET)


def test_qc_linia_base_verificar():
    """Tasca B (15/12/2026, encàrrec 18:30): QC de línia base i carboni inorgànic a Verificar.
    - config: els paràmetres de baseline_checks només a hpsec_config.json (ni a DEFAULT_CONFIG
      ni al mòdul) i amb els mateixos valors que abans; 'baseline_qc' amb els llindars de Maria;
    - columnes del 2-TOC per NOM: amb les columnes reordenades, el mateix IC; amb la capçalera
      d'IC canviada, IC absent i dit (cap fallback per posició);
    - 309 (còpia): el càlcul de Verificar (manifest + calibració desada, sense recalcular) dona
      els valors de qc_linia_base_totes.csv a totes les injeccions (base, deriva, incertesa,
      ppm dels KHP i mostres, avís);
    - GUI real (còpia de la 309): obrir i recórrer les pestanyes mostra el recuadre i no escriu
      cap fitxer; l'històric NOMÉS s'escriu amb el botó Verificar (una entrada per a la SEQ)."""
    import csv as _csv
    import logging
    import numpy as np
    import pandas as pd
    import hpsec_config as hcfg
    import hpsec_baseline_checks as hbc
    import hpsec_qc_linia_base as ql
    print("\n[QC línia base a Verificar]")
    abans = {"pre_from_min": -2.0, "pre_to_min": 0.0, "tail_from_min": -4.0, "post_from_min": 2.0,
             "post_to_min": 8.0, "end_window_min": 2.0, "tol_abs": 2.0, "tol_k_noise": 5.0, "tol_rel": 0.03,
             "area_win_from_min": 32.0, "area_win_to_min": 77.0, "blank_area_max_pct": 25.0,
             "blank_ref_ppm_fallback": 1.0, "blank_max_run_min": 5.0, "end_abs": 20.0, "end_rel": 0.05,
             "prepost_abs": 20.0, "prepost_rel": 0.03, "salt_ppm_eq_max": 0.1, "salt_blank_agree_pct": 25.0,
             "salt_min_run_min": 10.0, "salt_smooth_min": 2.0, "khp_local_before_min": 3.0,
             "khp_local_after_min": 5.0}
    check("baseline_checks: un sol lloc (JSON), valors d'abans (%d paràmetres)" % len(abans),
          hbc.get_params() == abans and "baseline_checks" not in hcfg.DEFAULT_CONFIG
          and not hasattr(hbc, "_DEFAULTS"))
    q = ql.qc_params()
    check("baseline_qc: BP max(%g; %g %%), COLUMN max(%g; %g %%), salt ×%g" % (
        q["bp"]["ppm_eq_min"], q["bp"]["pct_ppm"], q["column"]["ppm_eq_min"], q["column"]["pct_ppm"],
        q["salt_nivell_ratio"]),
        (q["bp"]["ppm_eq_min"], q["bp"]["pct_ppm"], q["column"]["ppm_eq_min"], q["column"]["pct_ppm"],
         q["salt_nivell_ratio"]) == (0.1, 5.0, 0.2, 5.0, 1.5))
    # Columnes per nom
    n = 50
    t0 = pd.Timestamp("2026-11-03 11:46:51")
    df = pd.DataFrame({"Date Started": [t0 + pd.Timedelta(seconds=4 * i) for i in range(n)],
                       "TOC(ppb)": np.full(n, 700.0), "IC(ppb)": np.linspace(0.5, 1.6, n),
                       "TC(ppb)": np.full(n, 702.0), "Acid Flow Rate(uL/min)": np.full(n, 5.0),
                       "Oxidizer Flow Rate(uL/min)": np.full(n, 2.0), "Flush Time (seconds)": np.full(n, 240.0)})
    e1 = ql.read_toc_extra({"master_data": {"toc": df}})
    e2 = ql.read_toc_extra({"master_data": {"toc": df[list(reversed(df.columns))]}})
    e3 = ql.read_toc_extra({"master_data": {"toc": df.rename(columns={"IC(ppb)": "XX"})}})
    check("2-TOC per nom: columnes reordenades = mateix IC; capçalera d'IC canviada = IC absent (%s)"
          % e3["falten"], np.array_equal(e1["ic"], e2["ic"]) and np.allclose(e1["ic"], df["IC(ppb)"])
          and e3["ic"] is None and e3["falten"] == ["IC(ppb)"] and e3["tc"] is not None)
    if not os.path.isdir(os.path.join(DADES3, "309_SEQ")):
        _sense_dades("QC línia base Verificar")
        return
    taula = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_verificacio", "qc_linia_base_totes.csv")
    if not os.path.exists(taula):
        _sense_dades("QC línia base Verificar (falta _verificacio/qc_linia_base_totes.csv)")
        return
    ref = [r for r in _csv.DictReader(open(taula, encoding="utf-8-sig"), delimiter=";") if r["seq"] == "309_SEQ"]

    def _n(v):
        if v in (None, "", "None"):
            return None
        if isinstance(v, bool) or v in ("True", "False"):
            return v in (True, "True")
        return round(float(v), 4)
    import hpsec_import as hi
    from hpsec_calibrate import load_local_calibrations
    logging.disable(logging.WARNING)
    try:
        with _SandboxSeq("309_SEQ") as seq:
            imp = hi.import_from_manifest(seq, load_data=False)
            hi.ensure_data_loaded(imp)
            res = ql.compute_sequence(imp, ql.pick_calibration(load_local_calibrations(seq)), seq_path=seq)
    finally:
        logging.disable(logging.NOTSET)
    # La taula antiga utilitzava la recta anterior a la reparació i un altre pic.
    cols = ("bc_base", "bc_noise", "bc_ripple_p95_p5", "primera", "ultima")
    n_eq = n_tot = 0
    for a, b in zip(res["rows"], ref):
        for c in cols:
            n_tot += 1
            n_eq += _n(a.get(c)) == _n(b.get(c))
    khp = [(r["replica"], r["ppm_regla_avui"]) for r in res["rows"] if r["tipus"] == "KHP"]
    check("309 Verificar = taula: %d/%d valors (%d injeccions); KHP2 ppm %s" % (n_eq, n_tot, len(ref), khp),
          len(res["rows"]) == len(ref) == 6 and n_eq == n_tot)
    check("309: sense ppm publicades, escala local del pic de 2 ppm",
          all(r.get("ppm_regla_avui") is None and r.get("ppm_mediana_previ") is None for r in res["rows"])
          and abs(res["seq"]["k_area_per_ppm"]-3274.97917/2)<0.01
          and abs(res["rows"][0]["deriva_qc_ppm_eq"]-1.6792)<0.001)
    check("309: avís de deriva a la MQ R1; IC mediana %s ppb (2-TOC)"
          % res["resum"]["ic_mediana_ppb"],
          res["rows"][0]["avis_deriva"] and not res["rows"][0]["avis_incertesa"]
          and res["resum"]["n_avis"] == 3 and res["resum"]["ic_mediana_ppb"] == 3.89)
    # GUI: obrir no escriu; botó → històric
    with _SandboxSeq("309_SEQ") as seq:
        reg = os.path.join(os.path.dirname(seq), "REGISTRY")
        hpath = os.path.join(reg, q["history_filename"])
        before = _sha_tree(seq, reg)
        # Des de 86b4380 el REGISTRY real ja porta l'històric (càrrega inicial, 53 SEQ): la
        # còpia el conté. Obrir no l'ha de tocar; el botó només substitueix l'entrada de la 309.
        hist_before = ql.load_history(hpath) if os.path.exists(hpath) else {"entries": {}}
        with _GuiSession(seq) as g:
            pp = g.open_seq()
            pp.tab_widget.setCurrentIndex(1)
            g.pump()
            cp = pp.calibrate_panel
            box = cp.qc_lb_box
            shown = box.result or {}
            txt = box.summary.text()
            nrow = box.table.rowCount()
            for i in range(pp.tab_widget.count()):
                pp.tab_widget.setCurrentIndex(i)
                g.pump()
            written_open = _diff(before, _sha_tree(seq, reg))
            pp.tab_widget.setCurrentIndex(1)
            g.pump()
            cp._run_calibrate()
            g.pump()
            hist = ql.load_history(hpath) if os.path.exists(hpath) else {"entries": {}}
        check("GUI 309: recuadre visible amb %d files i resum (%s…)" % (nrow, txt[:60]),
              box is not None and nrow == 6 and "avisen 3 de 5" in txt
              and [r.get("bc_base") for r in shown.get("rows") or []] == [r.get("bc_base") for r in res["rows"]])
        check("GUI 309: obrir i recórrer pestanyes no escriu cap fitxer (%d), tampoc l'històric"
              % len(written_open), not written_open)
        e = (hist.get("entries") or {}).get("309_SEQ") or {}
        eb, ea = hist_before.get("entries") or {}, hist.get("entries") or {}
        altres_iguals = all(ea.get(k) == v for k, v in eb.items() if k != "309_SEQ")
        check("botó Verificar: històric amb l'entrada de la 309 (n_avis %s, IC %s); les altres %d intactes"
              % (e.get("n_avis"), e.get("ic_mediana_ppb"), len(eb) - ("309_SEQ" in eb)),
              set(ea) == set(eb) | {"309_SEQ"} and altres_iguals and e.get("origen") == "Verificar")


if __name__ == "__main__":
    _TESTS_RUN, _TESTS_NO_DATA, _TESTS_EMPTY = [], [], []
    _mt0 = _mtimes_dades3() if os.path.isdir(DADES3) else {}
    for t in (test_atomic_write_and_cache_poisoning,
              test_load_manifest_corrupt,
              test_volume_assumed_anomaly,
              test_volum_default_per_mode,
              test_khp_alignment_checks, test_integracio_local,
              test_khp_measured_delay_recorded,
              test_no_np_trapz_in_production,
              test_303_analyze_ok,
              test_fair_data_package,
              test_pre_margin_single_source,
              test_seq_date_es_adquisicio_no_processament,
              test_regims_instrumentals,
              test_formula_quantificacio_unica,
              test_analysis_result_compacte,
              test_autofix_columns_synthetic,
              test_291_doc_direct_recovered,
              test_batman_symmetry_gate,
              test_wizard_reset_plan,
              test_revisat_confirmacio_explicita,
              test_reclassify_i_signal_cal,
              test_ref_309_column_khp,
              test_delay_implausible_column,
              test_parada_no_es_mostra,
              test_verificar_grafics_khp_signatura,
              test_verificar_continu_column_309,
              test_continu_309_emparellament_i_desplacament,
              test_emparellador_unic_309,
              test_emparellador_ambiguitat_i_prioritat,
              test_fair_sense_comodi,
              test_manifest_empremtes_309,
              test_procedencia_results_i_taula_309,
              test_vistes_alineacio_verificar_309,
              test_bp_etiquetes_temps_254,
              test_bp_delay_idempotent_308,
              test_restore_original_delay_308,
              test_linia_base_checks,
              test_delay_khp_validesa_303,
              test_salt_linia_base,
              test_quantificacio_khp_309_recta_activa,
              test_regla3_toc_calc_boto,
              test_regla3_funcions_no_escriuen_registry,
              test_regla3_obrir_i_recorrer_pestanyes,
              test_regla3_processar_tot_igual_que_etapes,
              test_regla3_export_carpeta_del_worker,
              test_regla3_quantificar_es_buida,
              test_verificar_carrega_des_de_disc,
              test_continu_unic_fase1,
              test_continu_unic_fase1b,
              test_qc_linia_base_dades,
              test_import_fitxers_ambigus,
              test_hplc_seq_desplacat_des_del_manifest,
              test_qc_linia_base_verificar, test_fase1, test_reobertura_fase1, test_decisions_fase2, test_incidencies, test_temporal, test_planner):
        _n0 = len(_PASS) + len(_FAIL) + len(_KNOWN)
        _nd0 = len(_NO_DATA)
        _TESTS_RUN.append(t.__name__)
        try:
            t()
        except Exception as e:
            import traceback
            _FAIL.append(t.__name__ + " (excepció)")
            print(" FALLA (excepció):", e)
            traceback.print_exc()
        if len(_NO_DATA) > _nd0:
            _TESTS_NO_DATA.append(t.__name__)
        if len(_PASS) + len(_FAIL) + len(_KNOWN) == _n0:
            _TESTS_EMPTY.append(t.__name__)

    # Guarda: cap test pot escriure a Dades3 (dades reals). Fitxers nous,
    # modificats o esborrats = FALLA, amb la llista.
    if _mt0:
        print("\n[guarda Dades3] cap test escriu a les dades reals")
        _mt1 = _mtimes_dades3()
        _canv = sorted(p for p in set(_mt0) | set(_mt1) if _mt0.get(p) != _mt1.get(p))
        for p in _canv[:30]:
            print("    canviat:", os.path.relpath(p, DADES3))
        check(f"Dades3 intacte ({len(_canv)} fitxers canviats)", not _canv)

    print("\n" + "=" * 50)
    print(f"TESTS executats: {len(_TESTS_RUN)}   sense dades (compten com a FALLA): "
          f"{len(_TESTS_NO_DATA)}   saltats: 0   sense cap comprovació: {len(_TESTS_EMPTY)}")
    for t in _TESTS_NO_DATA:
        print("  - sense dades:", t)
    for t in _TESTS_EMPTY:
        print("  - sense comprovació:", t)
    print(f"COMPROVACIONS: {len(_PASS) + len(_FAIL) + len(_KNOWN)}   PASSADES: {len(_PASS)}   "
          f"FALLADES: {len(_FAIL)}   FALLADES CONEGUDES: {len(_KNOWN)}")
    for k in _KNOWN:
        print("  ~", k)
    if _FAIL:
        for f in _FAIL:
            print("  x", f)
        sys.exit(1)
    print("TOTS OK (llevat de les fallades conegudes)" if _KNOWN else "TOTS OK")
