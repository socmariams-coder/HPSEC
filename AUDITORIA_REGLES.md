# Auditoria de les REGLAS DE MARIA — estat a 11/12/2026 (sense arreglar res)

Línies del commit `audit-robustesa` de l'11/12. «Test» = el que la faria complir (no existeix encara).

| # | Regla (resum) | Avui | On s'incompleix (fitxer:línia) | Test que la faria complir |
|---|---|---|---|---|
| 1 | Noms, finestres, llindars i límits només a `hpsec_config.json` | **No** | `hpsec_config.json` no té la secció `baseline_checks` (viu a `hpsec_config.py:176` + còpia a `hpsec_baseline_checks.py:46-58`); finestra LMW duplicada i diferent: `hpsec_baseline_checks.py:50` (32–77) vs config 32–78,65; `hpsec_export.py:34-38` (fallback BioP 0–18, LMW 40–70); `hpsec_viewer_build.py:96`; `hpsec_informe_html.py:131` (ruta de config fixa), `:423`, `:519` (noms de fraccions); `hpsec_fair.py:37`; constants a `hpsec_import.py:3519-3524`, `hpsec_calibrate.py:68, 124-126, 4539, 4826-4828, 5316` (RSD 25 % dins la funció), `hpsec_analyze.py:128` (`dad_subsample`), `:655-657`, `:2172-2175`, `hpsec_core.py:45-113`, `hpsec_retention.py:50, 57` | Test estàtic: cap literal numèric de llindar/finestra ni nom de fracció fora de `hpsec_config.json` (llista blanca explícita); i cada clau usada pel codi existeix al JSON |
| 2 | Informe = un HTML autocontingut; cap PDF | **No** | PDF generats a `gui/widgets/export_panel.py:120-130`, `gui/widgets/quantify_panel/panel.py:439-440`, `gui/widgets/analyze_panel/panel.py:2765-2770`, `gui/widgets/global_calibration_panel.py:1486-1490, 3584-3600` (via `hpsec_reports.py`); `hpsec_informe_html.py` no està connectat a cap panell | Test: Exportar sobre còpia produeix exactament 1 `.html` autocontingut (sense recursos externs) i cap `.pdf`; cap mòdul de producció importa `PdfPages` |
| 3 | Res escriu al MasterFile, carpetes de dades ni REGISTRY sense acció explícita; tests sobre còpia | **No** | Import reescriu el full 4-TOC_CALC del MasterFile: `hpsec_import.py:2346`; anàlisi escriu `Samples_Index.json` sola: `hpsec_analyze.py:3609`; calibració escriu `KHP_History`: `hpsec_calibrate.py:5748, 5757` (→ `4247, 4337`); carregar la referència la migra i la desa: `hpsec_calibrate.py:364`. Tests: compleixen (còpies + guarda de mtimes) | Guarda de mtimes de Dades3 (ja existeix als tests) aplicada també a import/calibrar/analitzar: cap fitxer de dades ni REGISTRY canvia sense el paràmetre d'acció explícita |
| 4 | Es mesura, no se suposa; retard mesurat amb KHP vs 254, aplicat una vegada, mai escrit al MasterFile ni acumulat; orígens no es reescriuen | **No** | Vegeu «Hallazgo de la regla 4» a sota. A més: volum suposat per defecte `hpsec_calibrate.py:124-126`, `hpsec_import.py:2253`; reescriptura del 4-TOC_CALC en importar `hpsec_import.py:2346` | Test 303/308/309: retard = KHP vs 254 (±tol), una sola translació registrada, empremta sha256 del MasterFile igual abans/després, i «Corregir delay» idempotent sense escriure al MasterFile |
| 5 | El DAD no se suavitza ni es promitja; àrees i espectres amb el senyal complet | **No** | Àrees DAD sobre DAD delmat 1 de cada 5: `hpsec_analyze.py:199-201` (cridat a `:1439`); 254 suavitzat Savitzky-Golay per al pic i la FWHM en BP: `hpsec_analyze.py:1886` | Test: àrea A254 d'un KHP real = integral de l'Export3d complet (tol < 0,5 %); cap `apply_smoothing`/`savgol` sobre columnes DAD |
| 6 | QC del KHP explícit, referència per règim i mètode; res s'elimina per QC, s'avisa | **No** | QC marca BLOCKER i exclou: `hpsec_calibrate.py:4056` (`valid_for_calibration = not has_blocker`) → `:4078` (`is_outlier`) → exclòs als consumidors `:2243, 2663, 2669, 2695, 2973`; rèplica «outlier» per RSD > 25 %: `:5316` + catàleg `hpsec_warnings.py:568` (BLOCKER) | Test: un KHP amb anomalia de QC continua a l'historial i a la recta amb el seu avís; la vista de QC mostra referència amb `regime_id` i mode |
| 7 | Réplicas: media / compuesta / una sola, con regla declarada; DAD sin promediar; en todas las salidas consta cuál, por qué y los valores de cada réplica | **No** | La pantalla de Quantificar muestra la media y el FAIR exporta la réplica elegida (`hpsec_fair.py:75, 267, 416`), sin la otra réplica ni el motivo; aplicar una composición deja la muestra sin áreas (`gui/widgets/analyze_panel/composition_dialog.py:871`); `recommend_replica` (`hpsec_analyze.py:858`) elige pero ninguna salida permite reconstruir el valor | Test sobre copia: para cada muestra, Quantificar, FAIR e informe declaran el mismo modo (media/compuesta/una), el motivo y los valores de R1 y R2, y el valor final se recalcula desde ellos; una composición conserva áreas |
| 8 | Abans de crear, buscar al repo i a `Downloads\HPSEC_informes` | **No (procés)** | 11/12: vaig negar l'informe HTML existent (exemples a `Downloads\HPSEC_informes`), el generador vivia en un temp; fraccions definides 5 vegades (veure regla 1) | No és verificable per codi; ajuda: test que cap mòdul de producció viu a `research/` o temp i inventari únic de generadors d'informe |
| 9 | Res és DONE sense test amb dades reals de posicions de pic i ppm | **No** | `ESTAT_FUNCIONALITATS.md`: 114 ítems `[x]`; a `test_robustesa_audit.py` només `test_ref_309_column_khp` comprova posicions de pic reals, i l'única ppm real (`test_quantificacio_khp_309_recta_activa`) és una fallada coneguda (11,48 vs 2) | Test que creui `ESTAT_FUNCIONALITATS.md` amb els tests: cada `[x]` cita un test amb dades reals que comprova pic i ppm |
| 10 | Una tasca per encàrrec, amb entrada a CANVIS.md; davant el dubte, preguntar | **No** | Dels darrers 40 commits, 14 sense CANVIS.md (p. ex. `a83303e`, `debb4d3`, `6f77c3b`, `d5149e3`, `88a082b`) | Hook de commit / test: tot commit que toca `.py` toca també `CANVIS.md` |


## Hallazgo de la regla 4 (alineació DOC↔254)

La alineación se hace hoy en dos pasos encadenados: el retardo del MasterFile al importar
(corta la traza DOC de cada inyección) más `shift_direct` al analizar (diferencia medida en el
KHP entre el pico DOC y el 254 sobre la traza ya cortada). Eso en sí no incumple la regla. La
incumplen dos cosas. No se arregla aquí: lo sustituye el continuo único (`PLAN_CONTINUO_UNICO.md`).

**(a) «Corregir delay» y el slider escriben el resultado en el MasterFile y reimportan; la
corrección se acumula (casos 277 y 308, restaurados el 10/12):**
- `gui/widgets/calibrate_panel/panel.py:2475` — botón «Corregir delay i reimportar».
- `gui/widgets/calibrate_panel/panel.py:3127-3133` — `_delay_apply_and_reimport`: nuevo delay =
  delay actual − shift (`_delay_new_value`), es decir, sobre el valor ya aplicado.
- `gui/widgets/calibrate_panel/panel.py:3169-3171` — `update_masterfile_delay(mf_path, new_delay)`.
- `gui/widgets/calibrate_panel/panel.py:3187` — `delay_corrected.emit()` → reimportar.
- `gui/widgets/calibrate_panel/panel.py:576-577` — slider y spin del retardo (`_on_toc_delay_slider_changed`).
- `gui/widgets/calibrate_panel/panel.py:2901-2913` — `_on_toc_delay_apply`: nuevo delay =
  delay actual + desplazamiento del slider.
- `gui/widgets/calibrate_panel/panel.py:2929-2930` — `update_masterfile_delay(cache['mf_path'], new_delay)`.
- `gui/widgets/calibrate_panel/panel.py:2941` — `delay_corrected.emit()` → reimportar.
- `gui/widgets/process_wizard_panel.py:1615, 2301-2307` — `_on_delay_corrected` → `_run_import(force_reimport=True)`.
- `hpsec_delay.py:319` (`update_masterfile_delay`), `:385` (`wb.save`), `:399` (`_rewrite_toc_calc`),
  `:454, 462` (`wb.save`) — escritura en el MasterFile (fila «Net delay (Suite)» + 4-TOC_CALC).

**(b) `shift_direct` se suma sin comprobar que el pico medido sea el KHP (caso 303: +15,22 min
sobre un retardo correcto; el KHP real estaba a 0,84 min del 254):**
- `hpsec_calibrate.py:3081` — `_khp_select_doc_peak`: si la búsqueda guiada por el 254 no da
  candidato, cae a `detect_main_peak` (máximo global) en `:3249, 3251`; solo añade el texto
  `T_RETENTION_MISMATCH` (`:3178-3180`), no lo descarta.
- `hpsec_calibrate.py:3352` — `shift_khp = t_max_254 − t_retention`, con el pico que haya salido.
- `hpsec_calibrate.py:5591` — `result["shift_direct"] = primary['shift_min']` (KHP de mayor conc.).
- `hpsec_analyze.py:1491-1493` — `shift_direct` se aplica a todas las muestras de la secuencia.
- `hpsec_calibrate.py:4539, 4553` — `CAL_DELAY_IMPLAUSIBLE` (>3 min) avisa con BLOCKER, pero el
  shift ya está calculado y el análisis lo aplica si se continúa.
