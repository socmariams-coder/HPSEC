# Estat de funcionalitats — HPSEC Suite

## Fase 4c · Cinc passos i assignació DOC (versió de treball)

Importar → Verificar → Revisar → Quantificar → Exportar. En avançar des de Verificar, l'anàlisi pendent s'executa en segon pla. Obrir una seqüència no la reprocessa. La cua mostra el progrés i les notes es poden associar a la mostra.
El manifest individual conserva les files i els temps finals de DOC Direct per rèplica, després del reajust BP si escau. L'actualització de 4-TOC_CALC requereix una acció explícita a Importar i crea una còpia de seguretat. Els grups i els manifestos antics sense mapa no admeten aquesta operació. No s'ha aprovat cap recta ni canvi de règim.

## Fase 4 · Revisar dins la seqüència · 2026-12-21

Sis passos dins de Seqüència. Importar → Verificar → Analitzar → Revisar → Quantificar → Exportar. Revisar mostra les decisions de senyal i de quantificació per separat. El promig es manté per a rèpliques concordants. Després d’una tria manual o una reparació cal tornar a Quantificar. El botó de la quarta etapa només obre la cinquena.

## Fase 4 · Espai de treball · 2026-12-21

Disponible a la còpia de fase 4 amb ../Fase4/Obrir_HPSEC.cmd. Cua filtrable, cobertura dels manifests, notes, incidència següent, previsió de lots i revisió en context. Revisió DOC permet triar rèplica, tornar a automàtic, consultar la mitjana i accedir als editors de cim, flancs i composició. La revisió d’exportació separa ppm finals i provisionals. L’inventari avançat i els editors especialitzats es conserven. Pendent de prova d’ús presencial.

## Fase 3 · Revisió DOC · 2026-12-21

El motor 7 incorpora el diagnòstic TOC en mostres i KHP Direct. S'ha comprovat la distinció de cim, flanc i recàrrega. La revisió d'una mostra no decideix sobre la recta. Els KHP amb avís necessiten una decisió específica. La nova opció Revisió DOC navega per mostra o etapa. La revisió global d'exportació i la renovació visual completa continuen pendents. Vegeu ARQUITECTURA_GUI.md.

## Motor 6 · DOC Direct natiu i reparació per rèplica · 2026-12-21

La còpia de desenvolupament conserva el DOC net natiu quan es compara, es repara el cim o el flanc i es tria la traça. L’editor mostra el temps local d’injecció i les àrees individuals amb el retard aplicat als temps. Cal un rellotge vàlid per editar DOC Direct. Els resultats d’anàlisi de versions anteriors s’han de regenerar en una còpia. L’estat del patró, els avisos de timeout i el canal UIB són independents. Una correcció manual invalida la quantificació anterior.

Controls amb Qt fora de pantalla sobre còpies a ../Nativa. S’ha comprovat la selecció, la composició, la reobertura i la reversió. El detector unificat experimental encara no substitueix el diagnòstic de producció.

## DOC Direct i patrons KHP · còpia de desenvolupament · 2026-12-21

En prova. Decisió de recta per règim, revisió retrospectiva, control del patró d'origen, selecció Direct compartida, protecció de recàrregues, QC per recuperació i previsualització. Comprovació en 19 seqüències i 82 rèpliques KHP. No autoritza cap sèrie nova. No hi ha canvi al model de fraccions.

Bateria final en 11 blocs aïllats. 58 proves, 456 comprovacions, 456 correctes, 0 fallades i 0 fallades conegudes.


## Selecció DOC · motor 5 · 2026-12-21

Analitzar mostra la decisió DOC prèvia a la recta, amb la traça, l’àrea i el motiu. Rèplica manual, Cap, Automàtic, composició per trams i reparació reversible. L’editor diferencia proposta i senyal aplicat. FAIR incorpora signals/doc_selected.csv amb els trams de les concentracions vàlides. Vegeu ../Seleccion/Guia.html.


## Mitjana DOC · motor 4 · 2026-12-21

Mitjana DOC amb cobertura parcial identificada. La taula de fraccions mostra les rèpliques, l’àrea seleccionada i el percentatge correcte sobre el total o la fracció pare. Sense decisió queda en blanc. No es recalculen dades històriques en obrir. Vegeu ../Areas/Informe.html.


## Planificació HPSEC · 2026-12-21

Planificar seqüència disponible a la capçalera. Mostres per duplicat, controls, proposta d’hora en COLUMN i BP i posicions de blancs addicionals en BP. Verificar rellotges, cadència i zona sensible abans de l’ús. Vegeu ../Planificador/Informe.html.


## Rellotge d'injecció i mitjana DOC · còpia experimental, motor 3

1. El manifest complet i el diferit comparteixen el constructor del rellotge. La lectura immediata respecta les files desades. No es canvien el MasterFile ni el DAD.
2. En analitzar, hpsec_temporal.attach incorpora provenance.timeline amb la línia HPLC, la referència temporal absoluta, l'interval de files TOC, les hores, la cadència, l'origen i els motius de revisió. El temps local es conserva. origin_s és la diferència entre el rellotge TOC de la finestra i el de la injecció. No és un retard físic. En BP es mantenen les etiquetes KHP de provenance.alignment. En COLUMN el shift ja aplicat només es trasllada al temps natiu quan es verifica que les intensitats originals netes reprodueixen la traça processada.
3. comparison.doc.timeline informa del Pearson, la cobertura, el desplaçament entre talls i el residual diagnòstic. El residual no s'aplica. Els paràmetres a temporal_model són provisionals. Un error d'assignació no autoritza la mitjana. Reanalitzar els resultats antics sense rellotge. No tornar a quantificar a partir d'una mitjana antiga.
4. Quantificar conserva diagnòstics individuals, decisió i contribuents. mean_trace conté segments sobre la unió dels temps natius en suport comú. Amb continuïtat, integrar la traça comuna. Amb interrupcions internes, conservar la mitjana de les àrees individuals, que poden incloure trapezis sobre buits. common_areas i common_area_change_pct són el contrast, no una imputació de carboni. Si la diferència supera el llindar d'àrea, cal revisió. No usar la coincidència global per validar fraccions ni el règim de resposta. Selecció manual, reparació i composició continuen disponibles.
5. Les taules i els diàlegs Qt utilitzen la mateixa procedència i projecten la segona traça a l'origen de la primera. Les marques de timeout es conserven, i la composició torna a la graella de destinació. No hi ha cap pas de confirmació nou. Informació del pilot a ../Temporal/Informe.html.


## Incidències i règim de resposta analítica · còpia de fase 2

Obriu Incidències a Manteniment per consultar totes les seqüències o a Quantificar per veure l'actual. Es pot registrar una observació o sospita, revisar l'origen, la persistència i l'impacte, tancar sense canvi o confirmar un règim de resposta analítica. L'impacte informatiu no bloqueja. L'opció de revisió reté les ppm de tota la SEQ indicada fins a nova decisió. Un canvi confirmat delimita per dia el bloc COLUMN i BP. La gestió manual és independent del candidat automàtic de Canvis metodològics.

Analitzar conserva Reparar pic i Desfer. Composar està disponible amb dues traces DOC del mateix volum, també sense timeout detectat. S'aplica sobre la rèplica seleccionada, es tornen a calcular només les àrees DOC i es conserva la informació DAD. Si la composició és admissible, preval sobre la mitjana.

## Fase 2 · Decisions DOC i règim instrumental (còpia de treball)

A Manteniment, «Marcar canvi de règim…» obre un bloc per data i motiu, comú a COLUMN i BP. No separa injeccions del mateix dia. Reobriu les seqüències afectades. Quantificar mostra la recta, el règim i les ppm provisionals separades de les finals. La confirmació retrospectiva requereix justificació i només afecta la seqüència seleccionada. A Analitzar, triar DOC fixa una rèplica, amb opció de tornar a automàtic. La tria DAD és independent. El KHP es comprova a Verificar. Els resultats antics sense procedència s'han de tornar a quantificar.

## 2026-12-18 · Còpia de la fase 1

- El menú Processar prepara fins a Analitzar. El lot permet aturar després de l'etapa i separa les seqüències acabades, pendents de revisió, fallides i aturades. Restableix té menú propi.
- Quantificar desa abans de notificar l'èxit. La finestra rebutja càlculs superats i torna a calcular l'última edició si coincidia amb un càlcul automàtic. El paquet FAIR omet les ppm pendents en les vies d'exportació protegides.
- Recuperació manual a partir de `CHECK/history`. La còpia conserva els JSON d'etapa, no tot el contingut de RESULTATS. No hi ha restauració automàtica ni una transacció conjunta per a tots els fitxers.
- Validació en còpies de 309, 297, 287 BP i 293 CAL. Una seqüència preparada no implica que la concentració sigui vàlida. En particular, el test de KHP2 de la 309 continua com a discrepància coneguda.

Mogut de CLAUDE.md l'11/12/2026 (sense canvis de contingut). Actualitzar després de cada
funcionalitat; no marcar DONE si el codi és un placeholder o parcial.

## Feature status

Track real implementation state. Update this section after each feature commit.
Mark features as DONE only when code is fully functional end-to-end, not when placeholders exist.

- [x] Consolidation panel (read .D, create Excel) — DONE
- [x] Calibration: rf_mass_cal per-mode (direct/uib x column/bp) — DONE
- [x] Calibration: intercept per-mode (nested dict, quantify, plot) — DONE (4f2d245)
- [x] Calibration: RF per-mode applied (COLUMN rf=628+intercept=81, BP rf=915 origin) — DONE (JSON updated)
- [x] Calibration: QC history + KHP validation — DONE
- [x] Calibration: plot recta with tolerance bands — DONE
- [x] Process wizard: batch anomaly detection — DONE
- [x] Analyze panel: chromatogram view + anomaly flags — DONE
- [x] Analyze backend: areas_uib in BP DUAL mode — DONE (v1.6.0)
- [x] Analyze backend: quantify_sample with rf_direct/rf_uib separate — DONE (v1.6.0)
- [x] Analyze backend: R² DAD per 6 wavelengths (pearson_per_wavelength) — DONE (v1.6.0)
- [x] Dashboard panel — DONE
- [x] Analyze panel: taula unificada DOC+DAD (Sel DOC, Sel DAD, SNR, SNR_254, R²_DOC, R²_DAD) — DONE (851f0b1)
- [x] Analyze panel: dropdowns rèplica independents DOC vs DAD + opció "Cap" — DONE
- [x] Analyze panel: detail dialog grid layout (DOC|UIB + DAD pairs + fraction table) — DONE (851f0b1)
- [x] Analyze panel: Batman repair button in detail dialog (repair_with_parabola) — DONE
- [x] Analyze panel: sample_valid flag (ambdues rèpliques amb anomalies no reparables) — DONE
- [~] HCI (Humic Character Index) — RETIRAT del pipeline (2026-09-08). Índex espectral
  exploratori tret de la Suite: sense càlcul (Fase 9), sense columna/detall a Analitzar,
  sense camps a SUMMARY/FAIR/PDF. `hpsec_humic.py` + `humic_lda_model.json` mòguts a
  `research/humic_exploration/`. Recuperable de l'historial de git. Motiu: simplificació
  del pipeline (l'anàlisi espectral viu com a exploració, no com a lliurable).
- [x] Analyze panel: mostrar bigaussian (R², asym, quality) — DONE (2026-11-26)
  - `_build_quality_section` (dialogs.py) afegeix "Bigauss R²: … , asim … (VALID/CHECK/INVALID)"
    amb color per qualitat, al costat de SNR/R²_DOC/R²_DAD. Es mostra sempre que
    `bigaussian_doc` existeixi (COLUMN i BP; el backend ja la pobla des del fix 2026-11-02).
  - Verificat amb fum GUI offscreen (apareix amb dades, absent sense; SNR intacte).
- [x] Analyze panel: mostrar timeouts amb icones/tooltip — DONE (rellotge ⏱ al nom de la fila quan n_timeouts>0 + tooltip amb nombre/severitat/zones i avís si cau dins el pic; _fill_sample_row)
- [x] Analyze backend: UIB timeout estimation from DOC Direct pattern — DONE (estimate_timeout_for_uib + _estimate_uib_timeouts_from_sequence)
- [ ] Analyze backend: detecció deriva baseline DAD per replica selection — PENDING (TODO a hpsec_analyze.py L1210)
- [~] Continu únic encaixat pel KHP (PLAN_CONTINUO_UNICO.md) — FASE 1 (15/12/2026): camí nou
  EN PARAL·LEL (`hpsec_continuum.py`), no connectat a la Suite ni a la GUI; taula
  `_verificacio/continuo_unico_fase1.csv`; test `test_continu_unic_fase1`. NO substitueix
  res: la decisió és de la usuària (fase 2). FASE 1b (15/12): línia base = regla d'avui,
  àrea del KHP al pic identificat al 254, finestra BP fixa; taula `continuo_unico_fase1b.csv`,
  test `test_continu_unic_fase1b`. QC de línia base (15/12): DADES de totes les SEQ
  (`_verificacio/qc_linia_base_totes.py`), proposta d'indicador en ppm eq.; NO activat.
- [x] Verificar: recuadre «Línia base i carboni inorgànic» + històric per SEQ — DONE (15/12/2026,
  tasca B). Mòdul `hpsec_qc_linia_base.py` (font única, també de l'script de totes les SEQ);
  dos indicadors en ppm eq. (incertesa i deriva), llindars provisionals a `hpsec_config.json`
  `baseline_qc` (BP max(0,1; 5 %), COLUMN max(0,2; 5 %)); avisa, no exclou. IC/TC/cabals del
  2-TOC per nom de capçalera. Obrir = càlcul en fil, sense escriure; botó Verificar = entrada a
  `REGISTRY/QC_LiniaBase_History.json`. Càrrega inicial NOMÉS sobre còpia
  (`_verificacio/QC_LiniaBase_History_carrega_inicial.json`) fins al permís de la usuària.
  Paràmetres de `baseline_checks` ara només al JSON. Test `test_qc_linia_base_verificar`.
- [x] Calibration: flux renovació calibració global (UI panel + regression) — DONE (GlobalCalibrationPanel → consulta-only)
- [x] Calibration: auto-fit rf_mass_cal + intercept from KHP history (regression) — DONE (fit_calibration_from_history)
- [x] Calibration: separació SEQ_CAL vs producció KHP al panell global — DONE
- [x] Calibration: QC Levey-Jennings chart (desviació % vs recta vigent) — DONE
- [x] Calibration: requantify_analysis_json() per recalibració retroactiva — DONE
- [x] Calibration: patch_excel_calibration() per patch Excels existents — DONE
- [x] Calibration: calibration_fingerprint per detectar canvis (is_cal_stale) — DONE
- [x] Dashboard: indicador ⟳ calibració obsoleta a columna Analitzar — DONE
- [x] Wizard SEQ_CAL: detecció automàtica (≥3 KHP, ≥2 conc) + nom _CAL — DONE
- [x] Wizard SEQ_CAL: regressió al pas 3 (AnalyzePanel) amb taula punts, scatter, comparació vigent — DONE
- [x] Wizard SEQ_CAL: botó "Aplicar com a Nova Calibració" al pas 4 (ReviewSummaryPanel) — DONE
- [x] Wizard SEQ_CAL: validació ppm_obs vs ppm_teòric al pas 3 (AnalyzePanel) — DONE
- [x] Wizard SEQ_CAL: resum regressió al pas 4 (ReviewSummaryPanel) — DONE
- [x] GlobalCalibrationPanel: convertit a consulta-only (sense aplicar/requantificar) — DONE
- [x] Calibration: v3.0 independent per signal_scope/uib_sensitivity — DONE (migració automàtica v2→v3)
- [x] Calibration: sistema de reparació de pics UNIFICAT — el diàleg d'Analitzar (JaggedPeakRepairDialog) a tot arreu (taula mètriques, detall KHP via repair_requested, Cal.Global); overrides existents carregats a les cards, sync només-modificats (no esborra reparacions en tancar), Δ% real via recompute_area_with_repair, navegació ◀▶ entre grups/punts — DONE (2026-07-15, verificat fum GUI offscreen)
- [x] Calibration: UIB intercept independent a quantify_sample — DONE
- [x] **Calibration: règims instrumentals (blocs de comparabilitat)** — DONE (2026-07-17)
  - `regimes[]` + `regime_pending_events[]` a Calibration_Reference.json (font única)
  - Esdeveniment (canvi columna/detector) = CANDIDAT pendent, no parteix bloc; el
    primer KHP posterior el confirma (règim nou, frontera a la data de l'esdeveniment)
    o el descarta (equivalent → el bloc continua)
  - `check_calibration_equivalence` (llindars QC 15/25%), `resolve_regime_on_calibration`,
    `register_calibration_validation`, `filter_history_by_regime` (hpsec_calibrate.py)
  - Aplicar SEQ_CAL (Cal.Global): equivalent→oferta VALIDACIÓ (no obre règim),
    break→règim nou abans d'add_calibration (regime_id estampat a la cal nova)
  - Manteniment: categories "Canvi columna"/"Canvi detector/guany" + checkbox candidat
  - Fronteres SEMPRE amb data d'ADQUISICIÓ (get_seq_acquisition_date)
- [x] Calibration: cablejar `filter_history_by_regime()` als consumidors de l'historial — DONE (2026-09-07)
  - Comparativa "N més recents" (`get_historical_khp_stats`): nou `ref_date` (default =
    data d'adquisició de la SEQ), filtra just després de `load_khp_history`; sense règim →
    bloc implícit sencer (cap canvi). `compare_khp_historical` reenvia `ref_date`.
  - Levey-Jennings (`history_panel` gràfic 7): filtrat pel règim de la calibració vigent
    (`regime_id` de l'activa) + suptitle amb els KHP exclosos.
  - `fit_calibration_from_history` NO s'hi toca: els call sites vius operen sobre punts del
    SEQ_CAL en curs (mateix règim), no sobre l'span històric.
  - Test a `test_regims_instrumentals` (4 dins règim vs 7 al bloc implícit). Suite 64/64.
- [x] Storage: analysis_result.json compacte — DONE (2026-07-17)
  - Regla: cap writer escriu el dict cru; sempre `strip_flat_sample_arrays()` + indent=None
  - La llista plana `samples` no porta arrays a disc (única còpia: samples_grouped)
  - 3 writers unificats (save_analysis_result, QuantifyPanel._persist_result,
    requantify_analysis_json); `migra_compacta_analysis.py` per fitxers antics (52→20 MB)
- [x] Refactor: fórmula de quantificació única — DONE (2026-07-17)
  - `hpsec_core.area_to_ppm()` i `area_to_rf_mass()` són l'ÚNICA implementació
  - Abans: forward copiada a 5 llocs + inversa a 7. NO reescriure la fórmula enlloc més
  - Substituïts 11 call sites (analyze, calibrate, composition_dialog, 2 panells)
  - Verificat: 16/16 ppm reals reproduïts exacte (sense canvi numèric)
- [x] Cleanup: codi mort eliminat (~500 línies) — DONE (2026-07-17)
  - `validate_khp_for_alignment` (calibrate, 272 l., 0 usos) + `_realign_bp_by_dad254`
    (import, 229 l., 0 usos) + import mort quantify_with_global_calibration a analyze
- [x] Export: número de SEQ als noms de fitxer de RESULTATS — DONE (2026-11-26)
  - `_sample_filename_base(sample, mode, seq_tag)` + `_seq_tag(seq_path)` (número inicial de
    la carpeta, ex. '309'): els Excels per mostra i els CSV RAW/PROCESSED surten com
    `{sample}_{SEQ}_HPSEC_{C|B}` (el sufix C/B distingeix COLUMN/BP d'un mateix número).
    `seq_tag` enfilat des de `export_sequence` (té seq_path) i als `write_csv_raw/processed`.
  - Sense seq_tag → nom clàssic `{sample}_HPSEC_{C|B}` (compatibilitat).
  - El `{SEQ}_SUMMARY.xlsx` de l'apunt original NO aplica: `generate_summary_excel/csv` són
    codi mort (sense cridadors); el resum viu és el paquet FAIR (carpeta per SEQ, no col·lisiona).
  - Test: `test_nom_fitxer_amb_seq`. Suite 81/81.
- [x] Export FAIR: regime_id + fronteres de règim a fulla ID, metadata.json i
  datapackage.json — DONE (2026-09-07)
  - Font única: `hpsec_calibrate.get_regime_traceability(seq_date)` (per data
    d'ADQUISICIÓ; retorna sempre dict amb `in_defined_regime` — mai None)
  - Fulla ID: secció `=== REGIME ===` (id/finestra/motiu/origen o "bloc únic implícit")
  - metadata.json: clau `regime` (seq_path → get_seq_acquisition_date)
  - datapackage.json: `hpsec.regime` (només si hi ha règim; absent altrament)
  - Test a `test_regims_instrumentals` (dins règim / abans del 1r). Suite 66/66
- [x] GlobalCalibrationPanel: vista resum sense SEQ_CAL (taula params, scatter, historial) — DONE
- [x] GlobalCalibrationPanel: SEQ_CAL auto-flow (Direct→UIB→resum) — DONE
- [x] Export: KHP chromatogram PNGs a CHECK/data/khp_plots/ — DONE (save_all_khp_chromatograms)
- [x] Export: PDF calibration report amb pàgines cromatogrames KHP — DONE
- [x] Export: PDF dual-signal calibration report (Direct+UIB combinat) — DONE
- [x] Wizard: Rename step 2 "Calibrar" → "Verificar" (TAB_NAMES + tab_names) — DONE
- [x] Wizard: Delay diagnostic tool at step 2 (shift indicator, slider, impact preview, reimport) — DONE
- [x] Wizard: Apply calibration at step 4 (Revisar) + retroactive requantification + SEQ list — DONE
- [x] Calibration: KHP DAD 254nm fallback from MasterFile 3-DAD_KHP in manifest loading — DONE
- [x] Calibration: clean_khp_history() to remove invalid entries (conc=0, area=0) — DONE
- [x] Export: PDF analysis report (generate_analysis_report.py) — DONE
- [~] **Informe HTML per SEQ (substitueix els PDF)** — DECIDIT 30/11 (usuària); PROTOTIP fora del
  flux d'Exportar: `hpsec_informe_html.py` (recuperat 11/12 del registre de sessió; vivia en un
  temp esborrat). analysis_result.json + Export3d → HTML autocontingut (DOC+254 interactiu,
  matriu DAD, zoom sincronitzat, export PNG). PENDENT: integrar-lo a Exportar en lloc del PDF.
  REGLA: cap eina de la Suite viu al scratchpad ni a `research/` (gitignored).
- [x] Export: PDF calibration report (generate_calibration_report in hpsec_reports.py) — DONE (e0ba6ca)
- [x] Calibration: regression_data persisted in Calibration_Reference.json — DONE (ad93a2f)
- [x] Calibration: PDF report buttons at wizard Step 4 + GlobalCalibrationPanel — DONE (6527509)
- [x] Calibration: shared comparison HTML + prediction band helpers — DONE (e0ba6ca)
- [x] Export: SUMMARY.xlsx ampliat (A_UIB, ppm_UIB, A_254, SNR_254, R²_DOC, R²_DAD, Anomalies) — DONE
- [x] Export: ID sheet with full traceability (RF, intercept, anomalies, batman repair, timeouts) — DONE
- [x] Export: skip invalid samples (sample_valid=False or "Cap") — DONE
- [x] Export: BP integration in COLUMN mode (ID_BP sheet, BP rows in RESULTS, BP cols in SUMMARY) — DONE
- [x] Export: fractions loaded from hpsec_config.json (not hardcoded) — DONE
- [x] Export: timeout zone_summary fix (dict format) — DONE
- [x] Export: noms fitxer sense rèplica — `{sample}_HPSEC_{C|B}.xlsx` amb col·lisions — DONE
- [x] Export: CSV cromatogrames + resultats (FAIR format obert, separador configurable) — DONE
- [x] Export: SUMMARY.csv amb metadades i fingerprints — DONE
- [x] Export: ID sheet reorganitzada 10 seccions + nous camps traçabilitat — DONE
- [x] Export: UI opcions CSV (checkboxes + separador combo) a ExportPanel — DONE
- [x] **Traçabilitat per mostra: bloc únic `provenance`** — DONE (2026-10-28)
  - `samples_grouped[...]["replicas"][rep]["provenance"]`: alignment (shift_direct/uib_min,
    net_delay, uib_interpolated), baseline (valor+mètode), smoothing (SG 11/3),
    peak_boundaries (mètode+threshold), repair (direct/uib amb geometria coeffs+àncores,
    auto i manual), saturation, volume (valor+origen import). Persistit per `summarize_sample`.
  - `quantify_sample` grava `calibration_id_direct/uib`, `regime_id`, `regime_window` per mostra.
  - Consumidors: `hpsec_fair` (columnes noves a results_SEC.csv) + `_build_id_sheet` (llegeix
    provenance + files Calibration_ID/Regime_ID). Canvis additius, 66/66 OK.
- [x] **Traçabilitat fitxer ↔ injecció** — DONE (2026-12-04, 3 commits)
  - Emparellador únic `assign_injection_files` (import); ambigüitat = BLOCKER `IMP_AMBIGUOUS_FILE`
  - Empremta (relpath, mida, mtime, sha256) per fitxer al manifest; etapes posteriors llegeixen
    la ruta (no busquen); `IMP_FILE_CHANGED` si canvia. Detall a `FLUX_DADES.md` §1b
  - `results_SEC.csv`: `doc_rows`, `uib_file`, `dad_file`; taula de procedència a Verificar/Analitzar
- [x] **FAIR en bloc: `hpsec_fair_batch.py`** — DONE (2026-10-28)
  - Recorre SEQ ja analitzades (load_analysis_result, sense re-importar) → paquet Frictionless
    a `<SEQ>/RESULTATS/FAIR/`. `--all`, llista de SEQ, `--into`, `--zip`. Resol data/calibració/règim.
- [x] **Export FAIR v2: RAW/PROCESSED subcarpetes + DAD full λ + ZIP** — DONE
  - RAW/: DOC_Direct_RAW, DOC_UIB_RAW, DAD 101λ downsampled dt=0.04 min
  - PROCESSED/: DOC_net (shift+baseline+smoothing+repair), 6λ DAD, fraccions, ppm
  - BP DAD RAW: 1 fila a t_max amb totes les λ
  - BP+COLUMN junts a les mateixes carpetes RAW/ i PROCESSED/
  - ZIP packaging (checkbox a ExportPanel)
  - metadata.json FAIR amb fingerprints + llista mostres
  - `dad_export3d_path` propagat a `summarize_sample()` (hpsec_analyze.py)
- [x] Wizard: Step 4 "Exportar" (ExportPanel with BP consolidation, generate button, FAIR) — DONE
- [x] Wizard: "Generar Resultats" exports to SEQ/RESULTATS/ (Excels) + SEQ/CHECK/ (SUMMARY) — DONE
- [x] Export panel redissenyat — auto-generació + export addicional — DONE
  - Part 1: results_frame (auto-generació Excels+SUMMARY a SEQ/RESULTATS/ + SEQ/CHECK/)
  - Part 2: (històric) consolidació BP — RETIRADA 2026-09-08 (veure tall 2 més avall)
  - Part 3: "Export addicional" — checkboxes contingut + destí (carpeta o ZIP)
  - Checkboxes: Excels, SUMMARY, RAW CSVs, PROCESSED CSVs, CSV SUMMARY, PDF, metadata.json
  - Destí: carpeta (SharePoint/OneDrive/local) o ZIP (amb temp dir)
  - GenerateWorker: SUMMARY a custom_output_dir quan set
  - Decimals: sempre `.` (punt), dates ISO 8601, sense separador milers
- [x] Analyze panel: Resum Visual collapsible (timeout, DOC stacked, DOC overlay, A254, DAD overlay) — DONE
- [x] Architecture refactor: Fusió Analitzar+Revisar → Analitzar+Exportar (review_summary_panel eliminat) — DONE
- [x] Analyze backend: light analysis for BLANK/CONTROL (area_total + SNR only, no fractions/quantification) — DONE
- [x] Analyze panel: BLANC/CONTROL rows at bottom with separator + grey background — DONE
- [x] Export: lightweight Excel for BLANK/CONTROL (ID + DOC sheets only) — DONE
- [x] Export: SUMMARY.xlsx Type column (SAMPLE/PR/BLANK/CONTROL) — DONE
- [x] Architecture refactor: unify anomaly system (ANOMALY_CATALOG in hpsec_warnings.py) — DONE (0d0b960)
- [x] Architecture refactor: unify warnings — single source ANOMALY_CATALOG + wizard warning bar — DONE
  - create_warning() + WARNING_DEFINITIONS eliminats (~200 línies codi mort)
  - Tots els backends usen create_anomaly() (hpsec_import, hpsec_calibrate, hpsec_analyze)
  - WarningBarWidget al wizard: barra persistent entre header i tabs
  - WarningReviewDialog eliminat (la barra mostra tot directament)
  - _update_validation() simplificada (usa warnings_structured directament)
  - get_max_warning_level() suporta severity (nou) i level (antic) keys
- [x] **Import: volum no trobat → valor per defecte per mode + avís** — DONE (2026-11-26)
  - `parse_injections_from_masterfile(..., is_bp, seq_path)`: quan cap font té volum,
    aplica el per defecte via `get_injection_volume` (COLUMN 400 / BP 100 / SEQ 256-274 → 100),
    marca `inj_volume_source='default'` i emet UN sol avís "Volum no trobat…" a l'inici del
    processament. **Igual per a tot, KHP inclòs** (decisió usuària 2026-11-26).
  - Bug latent corregit: el camí vell cridava `warnings_structured` (inexistent en aquella
    funció → NameError) quan faltava volum; ara el bloc és net.
  - Validació creuada col13 vs 0-INFO ja existent (avís "VOLUM DISCREPANT").
  - Test: `test_volum_default_per_mode` (suite 77/77).
  - Opcional no demanat: icona/tooltip a calibració quan el volum és estimat.
- [x] Memory optimization: DAD filter 6λ, TOC release, cal cache, df cleanup (~112 MB/SEQ) — DONE (f7d03d4)
- [ ] Architecture refactor: unify detection functions in hpsec_core.py — PENDING
- [x] Integration: derivative-based peak boundaries (Agilent tangent projection) — DONE (find_peak_boundaries in hpsec_core.py)
- [x] Integration: re-process all KHP data with new derivative method — DONE (batch re-calibrate 137 SEQs, KHP_History regenerated with 96 entries)
- [x] Config panel: 3 tabs per impacte (Anàlisi/Seqüència/Sistema), ~30 params editables — DONE
- [x] Config panel: badges d'impacte (retroactiu/futur), diàleg de reprocessament — DONE
- [x] Config panel: TimeFractionsEditor, TimeoutZonesEditor, WavelengthSelector, PatternListEditor — DONE
- [x] Config panel: simplificat (22 params interns eliminats del GUI) + contrasenya "LEQUIA" al guardar — DONE (7b275f7)
- [x] Warnings: ANOMALY_CATALOG unificat — 26 codis (16 analyze + 10 KHP calibrate), camp `action` a tots — DONE
- [x] Warnings: quality_issues reemplaçat per create_anomaly() a hpsec_calibrate.py — DONE
- [x] Warnings: dashboard alimenta Verificar/Revisar (calibrate_warnings, review_warnings) — DONE
- [x] Warnings: calibrate_panel badges severitat (icona+color+tooltip acció) en lloc de score numèric — DONE
- [x] Warnings: analyze_panel tooltips amb guia d'acció ("→ Excloure rèplica", etc.) — DONE
- [x] Warnings: unificació font única + barra wizard (ANOMALY_CATALOG, WarningBarWidget) — DONE
- [x] Analyze: BLANK (MQ) → anàlisi completa + quantificació (no light) — DONE
- [x] Analyze: PR exclusió quantificació configurable (no_quantification_patterns) — DONE
- [x] Analyze: menú contextual "Excloure/Incloure quantificació" per mostra — DONE
- [~] **Consolidació COLUMN↔BP — EXTRETA a programari a part** (2026-09-08, tall 2 simplificació)
  - La comparació/consolidació COLUMN↔BP surt de la Suite: la Suite processa COLUMN i BP
    com a modes independents i NO els vincula. **El mode BP (processar una SEQ BP sola) es manté.**
  - Codi mogut a `bp_consolidation_tool/bp_consolidation.py` (mòdul standalone autocontingut +
    README). Ja estava ORFE dins la Suite (desconnectat al refactor de juliol): find_bp_for_samples
    i companyia no tenien cap cridador; ID_BP ja no era a l'export; no hi ha compare_panel.
  - `hpsec_consolidate.py` aprimat a 2 utilitats vives: `extract_seq_number` + `detect_seq_type`
    (usades per history_panel, samples_db, hpsec_calibrate).
  - Vestigi net: `bp_info` (escrit sempre buit) tret d'export_panel + hpsec_export;
    `review_bp_name/mtime` + `is_bp_stale` + indicador ⟳ del dashboard eliminats (mai s'activaven).
  - Verificat: cap ref colgada, GUI offscreen OK, suite 66/66.
- [x] Config backend: config fingerprint (SHA-256 16 chars) per detectar obsolescència — DONE
- [x] Config backend: migració batman_max_sep → batman_max_sep_min — DONE
- [x] Config backend: REPROCESS_SECTIONS/FUTURE_SECTIONS/IMMEDIATE_SECTIONS constants — DONE
- [x] Wizard: Rename step 2 "Calibrar" → "Verificar" (TAB_NAMES + tab_names) — DONE
- [x] Wizard: Delay diagnostic tool at step 2 (shift indicator, slider, impact preview, reimport) — DONE
- [x] Wizard: SEQ_CAL detection at step 2 (CalibratePanel) + regression moved to step 3 (AnalyzePanel) — DONE
- [x] Wizard: Apply calibration at step 4 (Revisar) + retroactive requantification + SEQ list — DONE
- [x] Dashboard: diferenciar SEQ_CAL visualment (fons blau, [CAL] prefix, fases 2-4 = "—") — DONE (347c6b4)
- [x] **Dashboard: redisseny minimalista** — DONE
  - 15→9 columnes: eliminat #, Tipus, Mode, M, PC, PR (integrat a tooltip nom + col INJ compacta)
  - Capçaleres fases abreujades (I V A R) amb tooltip complet
  - `setFixedWidth` eliminat de tots els botons
  - Botó Reset eliminat: opcions al menú Processar + submenu context menu per SEQ individual
  - Stats compactes: `I:45 V:42 A:38 R:12 /120` amb tooltip detallat
  - Filtre Estat: opció "CAL" per filtrar SEQ_CAL
  - Header: `Seqüències (DATA_HPSEC)` amb path complet al tooltip
  - Sort default per data descendent (SEQs recents primer)
- [x] **Dashboard: múltiples carpetes de dades** — DONE
  - `hpsec_config.py`: `data_folders` (llista) substitueix `data_folder` (string)
  - Migració automàtica `data_folder` → `data_folders` a `_migrate_config()`
  - `get_data_folders()` retorna llista, `get_data_folder()` retorna la primera
  - `get_registry_path()` suporta `registry_folder` explícit o derivat de 1a carpeta
  - `SequenceState`: nous camps `source_folder`, `source_path`
  - `get_all_sequences()` accepta llista de carpetes, escaneja totes
  - Dashboard: combo filtre "Carpeta" (visible si >1 carpeta)
  - Config Panel: `QListWidget` per carpetes amb validació anti-duplicats SEQ
  - `global_calibration_panel.py`: cerca SEQ_CAL a TOTES les carpetes
- [x] **Versió centralitzada — hpsec_version.py** — DONE
  - `hpsec_version.py`: `SUITE_VERSION = "2.1.0"`, `SUITE_NAME`, `SUITE_FULL`
  - Tots els JSON outputs (8 fitxers) usen `suite_version` + `*_module` consistentment
  - PDF reports: header "HPSEC Suite v2.1.0", footer amb versió sempre present
  - Excel ID sheet: `Suite_Version` únic (sense duplicats)
  - metadata.json, import_manifest, analysis_result, calibration_result, review_result: uniformitzats
- [x] **Architecture: fusió Dashboard+Processar → tab únic "Processar"** — DONE
  - QStackedWidget: page 0 = DashboardPanel (eager), page 1 = ProcessWizardPanel (lazy)
  - 7 tabs (era 8): Processar, Exportar, Mostres, Històric, Cal.Global, Manteniment, Config
  - `show_dashboard()` / `_show_wizard()` per navegació stacked
  - Tots els índexs de tab actualitzats (Exportar 2→1, Cal.Global 5→4, etc.)
- [ ] **Anàlisi espectral DAD avançada** — EXPLORACIÓ EXTERNA (fora del pipeline)
  - Decisió 2026-09-08: l'anàlisi espectral (índexs DAD) NO va a la Suite; viu com a
    exploració a `research/`. El HCI ja s'ha retirat del pipeline (veure a dalt).
  - DAD actual: adquisició fins 400 nm. E₂/E₃, S₂₇₅₋₂₉₅, SR factibles; E₄/E₆ NO (fora rang)
  - Correlació DOC↔DAD com a exploració futura (material d'aprenentatge, no lliurable)
- [ ] **Tab Exportar: redisseny com a empaquetador standalone** — PENDING (FUTUR)
  - Actual: duplicat del wizard pas 4, depèn de `processed_data` (no funciona sol)
  - Objectiu: seleccionar SEQ ja processada → empaquetar fitxers existents → carpeta/ZIP
  - Export "net": mostres + KHP, sense blancs/controls/NaOH
  - (NO combinar COLUMN+BP: la consolidació COLUMN↔BP viu fora, a `bp_consolidation_tool/`)
  - ZIP: nom automàtic + triar carpeta (no nom fitxer)
  - Pendent definir: multi-SEQ, agrupació per campanya, relació amb inventari mostres

## Research / Exploration (not integrated into Suite)

All exploratory scripts and results live in `research/` — NOT part of the production Suite.

### Humic exploration (`research/humic_exploration/`)
- `rf_humic_lda.py` — PCA+LDA model HA/FA discrimination (LOO 93.5%, 31 refs, 242 features)
- `rf_humic_analysis.py` — RF classifier + spectral analysis of HS zone
- `rf_humic_index.py` — Humic index variants exploration
- `rf_spectral_exploration.py` — General DAD spectral exploration
- `rf_humic_std_report.py` — Standards inventory report
- Output: `rf_humic_analysis/` (10 plots + CSVs)

### BB exploration (`research/bb_exploration/`)
- `rf_bb_analysis.py` — RF (100% CV) + PCA+LDA (94.4% LOO) on BB zone, 249 features, 11 classes
- `rf_bb_fingerprint.py` — Organic/inorganic separation at BB (A254=organic, excess A210=inorganic)
  - Key finding: A210 at BB is >90% inorganic for water samples
  - PTLL/PTT ratio: 3.0x inorganic load difference
  - Organic reference ratio A210/A254 at BB: 13.1 (geometric mean HA=6.7, FA=25.8)
- `rf_bb_temporal.py` — Temporal sub-structure within BB (early/mid/late decomposition)
  - Key finding: Inorganic elution timing differs between water types (FR peaks mid-BB, LAB/LAB_T late-BB)
  - CAVEAT: Temporal alignment between chromatograms not verified — sub-window metrics may be unreliable
- Output: `rf_bb_analysis/`, `rf_bb_fingerprint/`, `rf_bb_temporal/`

### Integration status
- [~] HCI (Humic Character Index) — RETIRAT del pipeline (2026-09-08). `hpsec_humic.py` +
  model JSON tornen a `research/humic_exploration/`; l'anàlisi espectral és exploració, no Suite
- [ ] BB fingerprint integration — BLOCKED (temporal alignment not verified, no reference standards for BB)
- [ ] BB organic/inorganic metrics as single-sample report — PENDING (needs alignment verification first)

## TODO (millores menors)

- [ ] **CalibratePanel.showEvent() guard**: afegir `_initialized` flag per evitar re-executar
  `_check_existing_calibration()` cada cop que es mostra el tab (funciona, pero redundant)
- [ ] **HistoryPanel.showEvent() guard**: afegir flag per evitar recarregar tot l'historial
  cada cop que es canvia de tab (dades globals, no per-SEQ)
- [ ] **Repair review**: revisar sistema de reparació (batman/irregular_top) amb 288_SEQ com a cas de test
- [ ] **UIB saturació vs timeout**: verificar amb la tècnica si clipping a 5ppm és real
  (veure `archive/diagnostic_scripts/_verify_uib_saturation.py`)

## Known bugs (pendents de fix)

- **Import re-llegeix masterfile quan ja existeix manifest JSON**: FIXED — `import_from_manifest(load_data=False)`
  carrega metadades del manifest sense llegir MasterFile/CSV/DAD. `ensure_data_loaded()` completa les
  dades crues quan realment es necessiten (anàlisi, calibració, preview cromatograma). Speedup: 10s → 1ms.
- **072_SEQ: dades DAD KHP no detectades al carregar, però sí al refer**: FIXED — El manifest de seqs
  antigues (pre-FIX F2.2) no tenia `dad` info per KHP. Afegit fallback a 3-DAD_KHP del MasterFile quan
  el manifest no conté DAD per KHP samples.
- **Import auto-detecta columna volum erròniament en seqs BP**: FIXED — Eliminat BP guard que bloquejava
  lectura de volums per BP. Ara l'heurístic index-13 s'aplica a TOTS els modes. Si cap font té volum
  (ni capçalera, ni 0-INFO, ni index-13), warning emès i volum = None (no se suposa res).
  `get_injection_volume()` ara accepta `manifest_volume` amb prioritat absoluta. `register_calibration()`
  rebutja entrades sense volum en lloc de suposar 100µL.
- **KHP_History.json: blancs (conc=0) marcats valid_for_calibration=True**: FIXED — Guards afegits a
  `register_calibration()` per rebutjar conc=0 i area=0. Funció `clean_khp_history()` disponible
  per netejar entrades antigues invàlides.

## RC1.1

Distribució amb els dos mòduls de calibració. Rutes i preferències independents del mètode. Cua inicial amb orientació per configurar les carpetes. Les proves de distribució i les proves científiques sobre dades de laboratori es fan per separat.
