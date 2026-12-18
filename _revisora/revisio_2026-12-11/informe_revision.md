# Revisión de la Suite HPSEC — defectos que cambian números o esconden números erróneos

Fecha: 11/12/2026. Solo lectura sobre `/mnt/user-data/uploads`. Las comprobaciones numéricas se han hecho sobre copias (`/home/claude/review/sandbox`: 303, 306_CAL, 309, 292_CAL_BP + REGISTRY) con el código de la instantánea, ejecutando Import → Verificar → Analitzar → Quantificar → FAIR sin GUI.

Notas de alcance:
- Mientras empezaba, la instantánea aún se estaba subiendo (cambiaron fechas de ficheros `gui/` y `CLAUDE.md`, y llegaron `alignment_view.py` y `provenance_table.py`). Ningún fichero de `Dades3` ha cambiado. Los módulos `hpsec_*.py` que he ejecutado son idénticos a los de la instantánea final.
- Los hallazgos que dependen de ficheros `gui/` lo indican. `export_panel.py`, `process_wizard_panel.py`, `analyze_panel/panel.py` y `quantify_panel/panel.py` son de las 08:39; los `worker.py` de las 08:53.
- **La copia solo trae un fichero UIB por secuencia**, mientras que en los manifests reales casi todas las réplicas lo tienen (303: 15/15; 309: 5/5; 297: 19/20). En mis ejecuciones, por tanto, casi todas las réplicas son «solo-Direct». Donde eso cambia el alcance de un hallazgo lo digo.
- No he ejecutado `test_robustesa_audit.py` (ruta fija `C:\Users\maria\...`); lo de (d) es por lectura.

---

## (a) Estado de los 6 puntos conocidos

1. **Calibración por fecha, sin régimen — SIGUE.** `hpsec_calibrate.py:407-449`. Además, la GUI ni siquiera pasa la fecha: `gui/widgets/quantify_panel/worker.py:28` y `hpsec_analyze.py:3311/3347` llaman sin `seq_date`, así que siempre se aplica la calibración *activa* (`hpsec_calibrate.py:452`). En la copia: 309 → KHP2 (2 ppm) sale a 11,48 ppm y 303 → 36,39 ppm, ambos `valid=True`; la fila lleva `regime_id` vacío y `calibration_id_doc` del régimen antiguo, mientras el `datapackage.json` declara `REG_20260514`.
2. **Sin bloqueo si el KHP se va de tolerancia — SIGUE.** `hpsec_calibrate.py:1072-1153` (umbrales 5/10 % de `hpsec_config.json`, no ±25 %); el FAIL solo añade una línea de texto (`:5813-5814`); no está en `HARD_BLOCK_CODES` (`hpsec_warnings.py:875`). Es peor de lo descrito: ver fila 5 de la tabla.
3. **Recta sobre área de PICO, muestras sobre área TOTAL — SIGUE.** KHP: `hpsec_calibrate.py:3502-3514` (límites ±4 min, `expand_with_cap`). Muestras: `hpsec_analyze.py:244` (integral de todo el cromatograma, incluye también t < 12 min) y `:1335-1343`. Línea base constante: `hpsec_core.py:3369-3426` (moda del primer 15 % de puntos ≈ −1,45 a 10 min), restada en `hpsec_import.py:5015`. No hay resta de blanco en ningún módulo.
4. **BP: ventanas nominales frente a realineadas — SIGUE.** `reassign_bp_by_dad254` en `hpsec_import.py:4295` (llamadas `:5402` y `:7083`); si no hay `delay_real` sale con un `logger.warning` y deja las ventanas del 4-TOC_CALC (`:4337-4339`). El análisis no aplica shift en BP y anota «finestres ja alineades» aunque no se hayan reasignado (`hpsec_analyze.py:1486`). Pre-margen `hpsec_import.py:2558` (1,5 min en config). `apply_shift` rellena con ceros (`hpsec_core.py:3555`). `_relocate_bp_windows` (`:4563`) no la llama nadie.
5. **`CAL_DELAY_IMPLAUSIBLE` no bloquea y el registro acepta entradas malas — SIGUE.** `hpsec_calibrate.py:4565-4577` y `:4646-4648`; `invalidates: False` (`hpsec_warnings.py:207-214`). `register_calibration` decide la validez solo con las anomalías por réplica (`hpsec_calibrate.py:4063-4068`). En la copia, la 303 se vuelve a registrar en `KHP_History.json` con shift +15,22, `valid_for_calibration=True`, `status=OK`, `is_active=True`; `fit_calibration_from_history` solo filtra por ese campo (`:1655-1658`).
6. **303: 5984/ppm frente a ~2650/ppm — SIGUE; no es la línea base, es el pico equivocado.** Explicación abajo.

### Explicación del punto 6 (verificada con el 2-TOC de la 303)

- **Numerador:** `peak_info.area` del análisis de cada réplica KHP (`hpsec_analyze.py:3498-3511`), que entra en `khp_area_per_ppm` (`hpsec_baseline_checks.py:225-241`). Con una sola concentración hace mediana(área)/conc. KHP2 R1 se descarta (sin pico de 254), queda R2: 11 968,6 / 2 = **5 984,3**.
- **Qué pico es:** `detect_main_peak` (`hpsec_core.py:2504`, llamada en `hpsec_analyze.py:1670`) coge el pico de **mayor prominencia de toda la ventana de 78 min** (`:2584`), sin restricción de retención. La ventana de KHP2 R2 (filas 3552-4700) tiene dos picos:
  - t = 5,80 min de ventana (4,3 min tras la inyección): 6 480 ppb, prominencia 5 771. Es el «tram posterior +1554» del aviso de línea base, no el KHP.
  - t = 23,35 min de ventana (21,9 min tras la inyección; 254 nm a 21,02): prominencia 3 750. **Este es el KHP.**
  
  La Suite elige el primero.
- **Límites:** proyección de tangentes, 19,55–23,02 min en el eje desplazado (= 4,33–7,80 min de ventana). Cortan el pico cuando la señal aún está a 1 063 / 1 178 (18–20 % de la altura).
- **Línea base:** ninguna local. Se integra `y − 731,41` (constante del import) hasta cero.
- **Mi integración independiente** (base lineal local, −3/+4 min): pico de 5,80 → 12 630; pico de 23,35 → **5 343 → 2 671/ppm**. Factor 11 968 / 5 343 = **2,24**.
- **Verificar comete el mismo error:** la búsqueda guiada por el 254 exige |t_DOC − t_254| ≤ 2,0 min (`hpsec_calibrate.py:3108`), pero el eje DOC empieza 1,45 min antes de la inyección y el desfase real es 2,33 min. Falla y cae a `detect_main_peak` (`:3261`). De ahí salen `shift_direct = 21,02 − 5,80 = +15,22`, área 13 662 y rf_mass 17 078: la entrada 303 de `KHP_History` (shift +15,2, t_ret 5,8).
- **La 306 tampoco está limpia:** en el análisis, KHP025 R1/R2 y KHP05 R2 tienen como «pico principal» uno a ~60–62 min (zona del escalón). La pendiente de la Suite (3 308 en mi ejecución, 8 puntos) baja respecto a la de las 7 réplicas con el pico en su sitio: **3 524/ppm**.

---

## (b) Hallazgos NUEVOS, por severidad

| Sev. | Fichero:línea | Qué pasa | Cómo se ve en un resultado | Estado |
|---|---|---|---|---|
| **Alta** | `hpsec_analyze.py:1527-1533` (clave `"shift"` que nadie escribe); sin KHP: `hpsec_calibrate.py:4988-4996` | El shift DOC→254 **solo se aplica a réplicas DUAL** (con fichero UIB). En réplicas solo-Direct se lee `calibration_data.get("shift", 0.0)` → 0. La procedencia dice `applied=True` y exporta `shift_direct_min`. Igual en toda SEQ sin KHP (shift 0, `CAL_GLOBAL_ONLY` = INFO). | En esas réplicas las ventanas de fracción del DOC van ~2,1–2,3 min desplazadas respecto a las del DAD, sin marca. En la copia de la 309: KHP2 R1 (con UIB) HS 3 054 / BB 218; KHP2 R2 (sin UIB) HS 40 / BB 3 329. **Alcance real:** toda réplica sin UIB asignado (297: 1 de 20 según su manifest), toda SEQ en modo DIRECT y toda SEQ sin KHP. Si se deja de exportar la UIB, pasa a afectar a todo. | VERIFIED (alcance real: por manifests) |
| **Alta** | `hpsec_calibrate.py:3108`, `:3261`; `hpsec_core.py:2584`; `hpsec_analyze.py:1670` | El pico KHP es «el más prominente de la ventana». La búsqueda guiada (tolerancia 2,0 min) no puede acertar en COLUMN: el desfase en el eje de ventana es 2,06 (306), 2,27 (309), 2,33 (303). | Área y shift del KHP de otro pico: 303 → shift +15,22 y área ×2,2; 306 → KHP025/KHP05 a ~60 min. Contamina QC, `KHP_History`, `salt_ppm_eq` y el shift de las muestras: con UIB en todas las réplicas (caso real de la 303) ese +15,22 se aplica a **todas** y las fracciones quedan 17,5 min fuera de sitio. Solo avisos de texto y un blocker que se supera con nota. | VERIFIED (efecto en muestras DUAL: por lectura) |
| **Alta** | `hpsec_analyze.py:241` | `y_clean = np.maximum(y, 0)` antes de integrar: toda deriva por debajo de la base constante se descarta y la de encima se suma. | Área positiva falsa en blancos y muestras bajas. 309 MQ R1: 1 573 (integral real −787) → 4,9 ppm. 303 MQ2 R1: 5 033 frente a 1 694. 306 MQ3 R1: 2 439 frente a −8 669. Sin aviso. | VERIFIED |
| **Alta** | `hpsec_analyze.py:274` (y `:284` subzonas) | Cada fracción integra solo los puntos con `t_ini ≤ t < t_fi`; se pierde el trapecio entre el último punto de una y el primero de la siguiente (dt DOC = 4 s; DAD = 0,8 s). | Fracciones DOC −0,7…−1,3 % (hasta −7 %: SB de 303 LQ1473). Subzonas HS-1 −11 %, HS-3 −17…−30 %, BB-1 hasta −8 %. Los `_pct` no suman 100 (99,1–99,7). Sesga DOC/A254 por fracción. | VERIFIED |
| **Alta** | `hpsec_calibrate.py:445`, `:1098-1107`, `:5803-5814`; `hpsec_warnings.py:789-849` | El QC del KHP se busca por fecha con `valid_from = 2026-06-26` (fecha de creación de la recta). Toda SEQ adquirida antes devuelve `UNKNOWN` sin aviso ni registro. Cuando sí se evalúa, el FAIL es texto plano y el estado de la pestaña no lo mira. | 303 (25/05) y 292 (18/02): `qc_direct = UNKNOWN`. 309: «QC FAIL 425,9 %» con `warning_level = none`, `warnings_structured = []`, Verificar en verde. Nada llega a CSV ni PDF. | VERIFIED (pestaña: por lectura, gui) |
| **Alta** | `hpsec_analyze.py:923`, `:971` | La réplica DOC se elige por mayor SNR (el pico más grande). Se exporta esa réplica sola; la discrepancia no viaja a `results_SEC.csv` y en blancos ni cuenta como aviso. | En la copia de la 309, MQ: R1 4,86 ppm, R2 18,09 ppm (pico espurio a 29,9 min) → exporta 18,09, `valid=True`, sin anomalías; RSD 81 % solo en el JSON. | VERIFIED |
| Media | `hpsec_calibrate.py:5345-5352` | Con dos réplicas KHP que difieren > 25 %, el «outlier» se elige por la mayor desviación a la mediana: las dos están a la misma distancia y decide el redondeo. | Simulación de esa lógica (20 000 pares): R2 descartada el 68 %, sea la baja o la alta. La retenida fija área y shift y entra en `KHP_History` como válida. | VERIFIED (simulación) |
| Media | `hpsec_analyze.py:3171-3181` | Grupo KHP: `selected = R1` siempre y `sample_valid = True` fijo, sin mirar la selección ni los blockers de Verificar. | En la copia de la 303: la fila KHP2 exportada es R1 (inyección fallida), 36,4 ppm, `valid=True`; RSD entre réplicas 54 %. | VERIFIED |
| Media | `hpsec_import.py:3766`; `hpsec_analyze.py:3432-3447` | BP: `window_misses_own_peak` solo genera el texto «DELAY DEL 0-INFO INCORRECTE… àrees no vàlides». La réplica no se invalida ni recibe anomalía. | Réplicas BP cuya ventana no contiene su pico se cuantifican y exportan `valid=True` (caso 277/308 antes de restaurar). | VERIFIED por lectura |
| Media | `gui/widgets/export_panel.py:121-127`; `hpsec_reports.py:2555`, `:3303`; `hpsec_fair.py:112-185` | Los avisos de secuencia (`result["warnings"]`) no llegan a CSV ni PDF. El PDF del export recibe un dict reducido sin `baseline_step`, `warnings` ni `quantification_pending`. | Delay incorrecto, alineación no medida, QC, línea base: solo en pantalla/log. En el PDF del export salen las † sin la nota del salto. | VERIFIED por lectura (gui) |
| Media | `hpsec_analyze.py:1368-1373`; `hpsec_calibrate.py:1528-1532` | El intercept se resta a **cada** fracción además de al total. | Las ppm por fracción suman menos que el total: 309 KHP2 11,05 frente a 11,48. Con la recta activa, −0,09 ppm por fracción a 400 µL. Afecta a Quantificar y a `analysis_result.json`; el FAIR solo exporta áreas y %. | VERIFIED |
| Media | `hpsec_analyze.py:1268`; `hpsec_fair.py:163` | `volume_source = "manifest"` siempre que la réplica tenga volumen, también si el import puso el valor por defecto. `ANA_VOLUME_ASSUMED` es inalcanzable en el flujo normal. | `results_SEC.csv` dice `volume_source = manifest` con un volumen supuesto (400/100): un ×4 quedaría sin marca. | VERIFIED por lectura |
| Media | `gui/widgets/analyze_panel/panel.py:1818-1822`; `export_panel.py:788-860`; `hpsec_fair.py:286` | Tras editar en Analitzar, las ppm viejas se quedan en `quantification` (solo `valid=False`, «Estale»). `_run_export` no comprueba `quantification_pending` y el FAIR no mira `valid`/`reason`. | Exportar a carpeta/ZIP antes de que acabe la recuantificación saca ppm de la selección anterior. El diálogo de `_run_generate` dice que saldrán vacías: no es cierto. | VERIFIED por lectura (gui) |
| Media | `hpsec_calibrate.py:1428-1557`; `gui/widgets/global_calibration_panel.py:3482`, `:3535` | Al aplicar una recta nueva se reescriben los `analysis_result.json` de **otras** secuencias sin comprobar régimen ni fecha. Ignora `skip_quantification`, no actualiza `calibration_id_direct` / `regime_id` / `per_replica`, y usa volumen 100/400 sin marca (`:1516-1518`). | SEQ de otro régimen recuantificadas con la recta nueva, con `rf_mass_cal_doc` nuevo y `calibration_id_doc` viejo en el CSV. | VERIFIED por lectura (gui) |
| Baja | `hpsec_samples_db.py:236`, `:307`; `hpsec_analyze.py:3590` | `Samples_Index.json` se reescribe en cada Analitzar con `concentration_ppm = None` (la GUI analiza con `do_quantify=False` y Quantificar no vuelve a registrar). `seq_type` se lee de una clave inexistente → BP queda como «COLUMN». Sin `valid` ni anomalías. | Reanalizar borra la ppm previa del índice; las BP figuran como COLUMN. | VERIFIED por lectura |

Otros puntos menores, sin fila:
- Zonas de timeout fijas (BB 23–30, SB 30–40, LMW 40–70) en `hpsec_core.py:1243`, distintas de las fracciones y de `timeout_zones` de la config.
- `multi_calibrations[vol]` se pisa cuando hay varias concentraciones al mismo volumen (`hpsec_analyze.py:3082-3087`).
- El área del KHP difiere entre Verificar (13 662) y Analitzar (11 968) para el mismo pico.
- `calibration_fingerprint` se guarda pero nadie lo compara; `ANALYSIS_ENGINE_VERSION` sigue en 2 (01/12).
- `_invalidate_later_stages` borra los JSON pero deja `RESULTATS/` con el CSV viejo (`process_wizard_panel.py:503-514`, gui).
- `datapackage.json` → `"calibration": {}` siempre vacío (`hpsec_fair.py:544-548`).
- Ruta de manifest equivocada en `hpsec_calibrate.py:5783` (falta `data/`).
- La alineación de retención solo mueve el eje de las trazas exportadas; las áreas se integran con ventanas fijas en el eje sin alinear.

Categorías sin hallazgos: mezcla ppb/ppm o µg/ppm entre módulos y minutos/segundos (nada encontrado; `area_to_ppm` / `area_to_rf_mass` son coherentes).

---

## (c) Quién escribe en MasterFile / carpetas de datos / REGISTRY fuera del export

**MasterFile**
- `hpsec_import._save_toc_calc_to_masterfile` (`:2310-2353`; carga y guarda el libro entero con openpyxl, no atómico) → hoja `4-TOC_CALC`:
  - `import_sequence` (`:4914`): **siempre**, en cada importación.
  - `import_from_manifest` (`:6360`): al abrir una SEQ si la hoja falta, está vacía o tiene tiempos al minuto.
  - `ensure_data_loaded` (`:6918`): misma condición; lo disparan los workers de Verificar y Analitzar y `CalibratePanel._build_alignment_if_missing`.
- `hpsec_delay.update_masterfile_delay` (`:319-396`) → fila `Net delay (Suite)` en 0-INFO + 4-TOC_CALC + copia `_backup_` (`:350`). Disparo: «Corregir delay» (`calibrate_panel/panel.py:2930`, `:3170`).
- `hpsec_delay.restore_original_delay` (`:431-462`) → copia `_ERRONI_delay`, borra la fila y regenera. Sin llamada desde la GUI (manual / tests).

**Carpeta de la SEQ (`CHECK/`)**
- `save_import_manifest` (`hpsec_import.py:6029-6051`) → `CHECK/data/import_manifest.json`. Disparo: import (`import_panel/worker.py:115`, `panel.py:703`), ediciones manuales del panel (`:1660`, `:2171`, `:2218`, `:2256`, `:2307`, `:2353`), `dashboard_panel.py:122`, packs (`hpsec_import.py:5502`).
- `load_manifest` (`:6087`): **una lectura** renombra un manifest corrupto a `.corrupt`.
- `generate_import_report` (`import_panel/panel.py:720`) → `CHECK/REPORT_Import_*.pdf` y `CHECK/Graphs/*.png`.
- `save_khp_delay_choice` (`hpsec_import.py:3696-3703`) → `CHECK/khp_delay_choice.json` (botón de Verificar, `calibrate_panel/panel.py:2822`).
- `calibrate_from_import` (cada Verificar):
  - `save_local_calibrations(seq, [])` (`hpsec_calibrate.py:4975`): vacía `calibration_result.json` al empezar.
  - `register_calibration` (`:4237`): lo reescribe.
  - `_save_khp_measured_delay` (`:4870-4880`).
  - `save_all_khp_chromatograms` → `CHECK/data/khp_plots/*.png` (`:5828`).
- Acciones manuales de Verificar: `set_manual_repair` → `manual_repairs.json`; `set_calibration_override`, `set_replica_selection`, `mark_calibration_as_outlier` (`:4264-4545`) → local + `KHP_History`; `calibrate_panel/panel.py:2192`.
- `save_analysis_result` (`hpsec_analyze.py:3879-4112`) → `analysis_result.json`: `analyze_panel/panel.py:1062`, `:1824`, `:1886`; worker de siblings; `quantify_panel/panel.py:415-423`.
- Wizard (`process_wizard_panel.py`): `:608` (pendiente), `:808`, `:1080`, `:1126`, `:1204`, `:1275` (confirmaciones dentro de los JSON de etapa), `:1094`, `:1140` (`user_notes.json`), `:514`/`:530` (borra JSON posteriores).
- `hpsec_reset.reset_stage` (menú Reset): borra JSON, `khp_plots/`, `RESULTATS/`.

**REGISTRY**
- `KHP_History.json`: `save_khp_history` (`hpsec_calibrate.py:2875-2892`) desde `register_calibration` (`:4259`) en **cada Verificar**, aunque haya blockers; también `:4349`, `:4493`, `:4542` y `clean_khp_history` (`:2961`).
- `QC_History.json`: `register_qc_result` (`:1156-1211`) en cada Verificar con QC ≠ UNKNOWN (`:5803-5805`).
- `Samples_Index.json`: `register_samples_from_analysis` (`hpsec_samples_db.py:223-255`) desde `analyze_sequence` (`hpsec_analyze.py:3590`) en **cada Analitzar** y en cualquier script que llame a `analyze_sequence`.
- `Calibration_Reference.json`: `save_calibration_reference` (`hpsec_calibrate.py:377-394`) desde:
  - `load_calibration_reference` (`:365`): **una lectura** migra y escribe si la versión es < 3.0.
  - `start_new_regime` (`:603`), `add_pending_regime_event` (`:630`), `resolve_regime_on_calibration` (`:733`, `:744`), `register_calibration_validation` (`:786`), `add_calibration` (`:1342`): panel de Calibración Global.
- `get_registry_path` (`hpsec_config.py:611`) crea la carpeta REGISTRY en cualquier lectura.

**Otras secuencias**
- `requantify_analysis_json` / `invalidate_quantification_json` (`hpsec_calibrate.py:1556`, `:1622`), desde `global_calibration_panel.py:3482` / `:3535`: al aplicar una recta global tocan el `analysis_result.json` de todas las `*_SEQ*` del mismo modo en todas las carpetas de datos.

Comprobado en la copia: tras Import + Verificar + Analitzar cambian el MasterFile, `CHECK/data/{import_manifest, calibration_result, khp_measured_delay}.json`, `khp_plots/`, `KHP_History.json`, `Samples_Index.json` y, cuando el QC se evalúa, `QC_History.json`.

---

## (d) Tests que pueden pasar en vacío o tocan datos reales

- **`test_atomic_write_and_cache_poisoning` (`test_robustesa_audit.py:32`)** sustituye `hc.get_calibration_reference_path` por un fichero temporal `{"calibrations":[{"id":"X"}]}` y **no lo restaura** (`test_regims_instrumentals`, `:268/:380`, guarda y «restaura» la versión ya parcheada). Es el primer test: el resto de la suite corre sin `Calibration_Reference` real. El QC queda en UNKNOWN, `get_rf_mass_cal` devuelve None y `cal_area_per_ppm` es None. Ningún test ejerce la recta real.
- **Ningún test comprueba una ppm de datos reales.** Todos los análisis reales usan `do_quantify=False`; solo se prueba la fórmula con números sintéticos (`:385-417`).
- **Saltos silenciosos:** todos los tests con datos reales hacen `return` con «(saltat)» si no existe `C:\Users\maria\Proyectos\Dades3\...` (`:167`, `:463`, `:642`, `:753`, `:794`, `:844`, `:932`, `:991`, `:1062`, `:1133`, `:1245`, `:1300`, `:1346`, `:1413`, `:1483`, `:1549`). El runner cuenta comprobaciones, no tests, e imprime «TOTS OK». La guarda de mtimes tampoco se ejecuta sin la carpeta (`:1614`).
- **`if` que protegen las únicas comprobaciones:**
  - `test_seq_date_es_adquisicio_no_processament` (`:240-255`): `if isdir` → `if hist` → `if f293`.
  - `test_delay_implausible_column` (`:677`): la parte ERRONI solo si existe el fichero.
  - `test_salt_linia_base` (`:1346`): `continue` por SEQ ausente; «PDF generat amb la nota» (`:1398-1399`) solo mira que el PDF exista y pese > 10 kB, y le pasa el análisis completo, no el dict reducido del export real, que es donde la nota se pierde.
- **`test_303_analyze_ok` (`:163-176`)** solo exige `success` y lista de errores vacía, con `calibration_data=None`. Pasa con el pico KHP equivocado y el shift +15,22.
- **`test_volume_assumed_anomaly` (`:74-85`)** traga cualquier excepción y prueba un camino que el import real nunca alcanza.
- **Tocan `Dades3` directamente (sin `_SandboxSeq`):**
  - `test_verificar_continu_column_309` (`:743-779`) y `test_continu_309_emparellament_i_desplacament` (`:782-…`) llaman a `import_from_manifest` y `ensure_data_loaded` sobre la 309 real. Ambas reescriben el 4-TOC_CALC si falta o está degradado, y `load_manifest` puede renombrar el manifest. Son «solo lectura» únicamente mientras el MasterFile esté sano.
  - `test_ref_309_column_khp`, `test_emparellador_unic_309`, `test_procedencia_results_i_taula_309`, `test_parada_no_es_mostra` y `test_seq_date…` leen la 309/298 reales y el `KHP_History` real.
- La guarda final de mtimes detecta escrituras pero no las impide, y no cubre `~/.hpsec` ni el `hpsec_config.json` de la aplicación.

---

Scripts y salidas de esta revisión: `/home/claude/review/` (`run303.py`, `quant.py`, `insp303.py`, `inspcal.py`, `out_303_SEQ/`, `out_309_SEQ/`).
