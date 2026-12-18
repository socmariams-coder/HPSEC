# Revisión del tratamiento de réplicas y composición — Suite HPSEC

Alcance: solo lectura sobre `/mnt/user-data/uploads`. Comprobaciones numéricas en copia de trabajo (`/home/claude/review_repliques/work/`, secuencias 300_SEQ_BP y 303_SEQ reimportadas y reanalizadas con el código de la instantánea). GUI no ejecutada; `composition_dialog._update_preview/_on_apply` se han ejecutado tal cual con un stub de PySide6. VERIFIED = trazado en código o ejecutado; SUSPECTED = deducido, sin ejecutar.

Conclusión en una línea: **hoy el valor exportado es el de UNA réplica elegida (no media ni mediana), la composición rompe el resultado de la muestra al aplicarse y ninguna salida permite saber que un valor está compuesto ni cuánto discrepan las réplicas.**

## (a) Cómo funciona hoy

1. Importación: (muestra, réplica) = (`Sample_Rep` sin `_R#`, o nombre tal cual; `Inj#`) — `hpsec_import.py:2073-2086`. Si la clave de réplica ya existe se asigna el siguiente número libre (`:5037-5045`, `:6715-6721`). Agrupación posterior por nombre EXACTO (`hpsec_analyze.py:3157-3163`); variantes de nombre = muestras distintas.
2. Cada réplica se analiza por separado (`hpsec_analyze.py:3109-3146`): áreas por fracción de DOC y de cada λ DAD (`:367-424`, `:1940-1944`), SNR, pico, tmax, `sb_hs_ratio`, `doc_254_ratio` (`:2015-2033`). No existe SUVA. No se calcula nada sobre una señal combinada.
3. KHP y CONTROL: grupo simple, `selected` = primera clave ordenada, sin comparación (`:3173-3191`). BLANK y PR_* se tratan como muestras (comparación, recomendación y ppm) (`:3193`).
4. Comparación por parejas (`:3208-3223`, `compare_replicas :660-855`): Pearson punto a punto, diferencia de área total y por fracción (DOC), Pearson por λ y diferencia de área 254 (DAD). Umbrales DOC de `hpsec_config.json` (0,995 / 10 % / 15 %, `:641-652`); umbrales DAD fijos en código (`:827`, `:846`). Solo generan avisos.
5. Recomendación = selección inicial (`:3226-3234`): DOC por puntuación de anomalías + SNR (`:897-923`, `:967-971`); DAD por SNR a 254 con preferencia R1 si difiere <10 % (`:987-1005`). DOC y DAD se eligen por separado (pueden ser inyecciones distintas).
6. El usuario cambia la réplica DOC/DAD en la tabla (`panel.py:1648-1679`); se guarda en `analysis_result.json → samples_grouped[m].selected` (`hpsec_analyze.py:4057`).
7. Cuantificación (`quantify_sequence :3690-3823`): **ppm final = réplica DOC seleccionada** (`:3810-3819`); aparte calcula `per_replica` y `statistics` (n, media, SD, RSD de las réplicas sin anomalía invalidante, `:3761-3808`).
8. El panel Cuantificar enseña «ppm̄ ± SD, n, RSD%» = MEDIA (`quantify_panel/panel.py:483-524`), pero la exportación escribe la réplica seleccionada (`hpsec_fair.py:286`, `hpsec_reports.py:2471`).
9. Composición (`composition_dialog.py`): solo señal DOC directa, por tramos de tiempo, entre las dos primeras réplicas (`:75-80`); cada tramo = R1, R2 o «Mitjana» (media punto a punto). El botón solo aparece si hay timeouts (`panel.py:1954-1959`). El resultado sustituye `y_doc_net` de la réplica seleccionada (`:838-863`).
10. Reparación de cima (`repair_dialog.py:802-871` → `hpsec_analyze.py:1010-1149`): parábola sobre `y_doc_net` de una réplica, recalcula `areas["DOC"]`.
11. Salidas: `results_SEC.csv` + trazas (`hpsec_fair.py:267-308`, `:416-483`), PDF (`hpsec_reports.py:2433+`), `Samples_Index.json` (escrito dentro de `analyze_sequence`, `hpsec_analyze.py:3588-3590`).

## (b) Defectos y lagunas

| Sev. | Fichero:línea | Qué pasa | Efecto en el resultado | Estado |
|---|---|---|---|---|
| Alta | `composition_dialog.py:871-875` | Al aplicar una composición, `sel_rep["areas"]` (dict `{DOC, A220…A362}`) se sustituye por el dict plano de fracciones DOC. Todos los lectores usan `areas["DOC"]` (`hpsec_analyze.py:1334`, `hpsec_fair.py:276-278`). | La muestra compuesta sale con `conc_ppm_doc`, áreas DOC y áreas UV VACÍAS y `valid=True`; en Cuantificar queda n=1 con la otra réplica. | VERIFIED (ejecutado) |
| Alta | `hpsec_analyze.py:3810-3819`, `:923`, `:971`; `quantify_panel/panel.py:483-524`; `hpsec_fair.py:286` | El valor exportado es el de la réplica seleccionada; la pantalla de Cuantificar muestra la media ± SD. Entre réplicas válidas gana la de mayor SNR (saturado a SNR ≥ 200 → empate → R1). | Pantalla ≠ fichero. Sesgo hacia la réplica de señal más alta cuando SNR < 200. Media/mediana nunca se exportan. | VERIFIED (ejecutado) |
| Alta | `panel.py:1620-1621`; `_helpers.py:666`; `hpsec_analyze.py:3732-3736`; `hpsec_fair.py:75-77` | La opción «Comp» del desplegable guarda `selected.doc="Comp"` sin componer nada; el resto del código espera `"comp"` o una clave de réplica. `quantify_sequence` cae en silencio a la primera réplica. | ppm de R1 exportado con `doc_replica=Comp`, áreas vacías, sin traza. | VERIFIED (ejecutado) |
| Alta | `hpsec_fair.py:270-278`, `:303-305` frente a `:424-426` y `hpsec_reports.py:2475-2476` | En `results_SEC.csv` las áreas UV (`a254_*`, `aXXX_total`) salen de la réplica DOC, mientras `dad_replica`, `dad_file`, la traza y el PDF usan la réplica DAD. | El CSV declara una réplica DAD y da el área de otra (303 MQ: 84,6 exportado, 3,19 en la réplica declarada). | VERIFIED (ejecutado) |
| Alta | `hpsec_fair.py:168`, `:190-264`; `hpsec_warnings.py:432`; `hpsec_samples_db.py:296-312`; `hpsec_reports.py` (sin referencias) | La composición solo queda en `analysis_result.json` (`timeout_composition`). Ninguna salida la refleja: sin columna, `TIMEOUT_COMPOSED` nunca se emite, y `repaired=True` se describe como reparación de cima. | Un lector no puede saber que un valor está compuesto ni de qué réplicas/tramos. | VERIFIED |
| Media | `panel.py:1055-1058`; `hpsec_analyze.py:3231-3234`; `hpsec_reset.py:37`; `hpsec_calibrate.py:4979` | Reanalizar o resetear reconstruye `samples_grouped`: se pierden selección manual, composiciones y reparaciones de muestras. `manual_repairs.json` solo se usa para KHP en calibración. | El valor exportado vuelve a la selección automática sin aviso ni registro. | VERIFIED (trazado) |
| Media | `hpsec_fair.py:125-127`, `:190-264` | No se exporta n, SD, RSD, valores por réplica, Pearson ni diferencia de área. Los avisos de comparación viven en `comparison`, no en las anomalías de la réplica, y no salen. Tampoco hay columna de timeouts. | Discrepancias del 50 % entre réplicas salen sin ninguna marca. | VERIFIED (ejecutado) |
| Media | `hpsec_analyze.py:3588-3590`; `hpsec_samples_db.py:236`, `:259-312` | `Samples_Index` se escribe al analizar: antes de la selección del usuario y de cuantificar, y no se actualiza después. `seq_type` lee una clave inexistente. | ppm `None` en 1194 de 1504 apariciones; `seq_type=COLUMN` en las 1504 (BP incluidas); reanalizar borra el ppm existente. | VERIFIED (ejecutado) |
| Media | `composition_dialog.py:884-900`, `:838-843`, `:75-80` | Componer marca como «reparadas» TODAS las anomalías invalidantes de la réplica y pone `sample_valid=True`. No recalcula `comparison`, `peak_info`, SNR ni ratios. Con 3+ réplicas compone R1+R2 pero escribe sobre la seleccionada. | Flags y métricas ya no corresponden a la traza guardada. | VERIFIED (lectura; parte ejecutada) |
| Media | `hpsec_analyze.py:897-923` | Una réplica no procesada (sin anomalías) puntúa «OK, válida» y gana a una réplica medida con anomalía crítica. | Muestra exportada vacía con `valid=True`. | VERIFIED (sintético) |
| Media | `hpsec_analyze.py:3243-3291` | Si solo una réplica presenta cima irregular, se reclasifica como falso positivo (info) automáticamente. | Una discrepancia real entre réplicas se resuelve en silencio a favor de «no hay problema». | VERIFIED (lectura) |
| Media | `hpsec_analyze.py:926-1007`, `:3491-3493`, `:3522-3523` | La selección no usa las métricas de comparación (`pairwise_comparisons` se recibe y no se usa), ni los avisos de línea base por inyección, ni timeouts fuera del pico; el flag de salto de línea base es de secuencia. | Una réplica con problema de línea base puede ser la elegida sin que nada lo indique. | VERIFIED (lectura) |
| Media | `hpsec_analyze.py:1090`, `:1182-1184`, `:3962-4023` | La reparación guarda el original solo en memoria (`y_doc_net_original` no se persiste). No recalcula `peak_info` ni SNR. | Tras recargar, «Deshacer» falla; la geometría sí queda en `provenance.repair`. | VERIFIED (ejecutado) |
| Baja | `composition_dialog.py:500-542`, `:865`, `:829-831`; `hpsec_core.py:2192-2201`, `:2041-2045` | Unión Mitjana↔R1 sin transición; el blend de 0,2 min son ~3 puntos. Por defecto todo lo que no es hueco de timeout es media punto a punto sin alinear tiempos. `segments` se guarda por referencia. No hay acción de deshacer aunque el diálogo dice «reversible». | Escalón de la mitad de la diferencia entre réplicas; cimas ensanchadas si hay desfase; metadatos alterables tras aplicar. | VERIFIED (sintético / lectura) |
| Baja | `hpsec_analyze.py:3797-3804`, `:3765`, `:827`, `:846`; `panel.py:1225-1271` | SD = 0,0 con n = 1; `is_outlier` nunca se asigna a réplicas de muestra; umbrales DAD fijos ignoran la config; al fusionar siblings se renumeran réplicas sin recalcular comparación ni recomendación. | «x ± 0,000» aparente; n baja sin explicación; réplicas del sibling B nunca recomendadas. | VERIFIED (lectura); guardado de siblings fusionados SUSPECTED |

## (c) Comprobación numérica

Los `results_SEC.csv` subidos son de una versión anterior (45 columnas) y el `analysis_result.json` de 300_SEQ_BP tiene `quantification_pending=True` sin ppm, así que los ppm se han recalculado en copia.

300_SEQ_BP (BP):

| Muestra | ppm R1 | ppm R2 | Media (= mediana) | SD / RSD | Exportado | Regla |
|---|---|---|---|---|---|---|
| LQ1437 | 2,3075 | 2,5687 | 2,4381 | 0,185 / 7,6 % | 2,5687 (CSV subido: 2,5687; Samples_Index: 2,5687) | réplica seleccionada R2 |
| MQ | 1,0117 | 0,4826 | 0,7471 | 0,374 / 50 % | 1,0117 (CSV subido: 1,0117) | seleccionada R1 |
| MQ2 | excluida (TIMEOUT_AT_BOUNDARY) | 0,5185 | n = 1, SD 0,0 | — | 0,5185 (CSV subido: 0,5185) | seleccionada R2 |
| KHP2 | 11,5789 | 11,5624 | 11,5706 | 0,012 / 0,1 % | 11,5789 | primera clave |

- LQ1437: R2 gana por puntuación 0,7531 frente a 0,7530 (SNR ≈ 3 en ambas).
- LQ1437, área UV: A254 R1 = 1,273, R2 = 0,537. Exportado `a254_total` = 0,537 con `dad_replica=1` (en el CSV subido: 0,528 con `dad_replica=1`; en el JSON subido R1 = 1,264, R2 = 0,528).

303_SEQ (COLUMN, recalculado; los ppm absolutos no coinciden con el CSV subido, que es de otra versión y calibración — p. ej. LQ1473 34,57 allí — pero la regla «réplica seleccionada» es la misma):

| Muestra | ppm R1 | ppm R2 | Media | RSD | Exportado | Avisos de comparación (no exportados) |
|---|---|---|---|---|---|---|
| LQ1437 | 35,00 | 33,67 | 34,33 | 2,7 % | 35,00 (R1, empate SNR) | LOW_CORRELATION, FRACTION_DIFF_HIGH ×4 |
| LQ1472 | 41,78 | 46,97 | 44,38 | 8,3 % | 41,78 (R1) | AREA_DIFF_HIGH, FRACTION_DIFF_HIGH ×3 |
| LQ1473 | 46,02 | 45,56 | 45,79 | 0,7 % | 46,02 (R1) | solo DAD |
| MQ2 | 15,76 | 32,54 | 24,15 | 49 % | 32,54 (R2, SNR 199 frente a 40) | LOW_CORRELATION, AREA_DIFF_HIGH |
| MQ | ambas inválidas | — | n = 0 | — | 41,20 con `valid=False` | — |

- En todas las filas la columna `anomalies` exportada solo contiene las de la réplica elegida (p. ej. `ROUGH_TOP_DIRECT`).
- MQ: `doc=1, dad=2`; `a254_total` exportado = 84,616 (R1); la réplica DAD declarada tiene 3,187.
- Con 3 réplicas (LQ1473 + R3 sintética ×1,5): ppm 46,02 / 45,56 / 68,39 → exportado 46,02 (R1); media 53,32; mediana 46,02.
- Composición real sobre LQ1437 (303): tramos por defecto = Mitjana 0–56,48, R1 56,48–57,07, Mitjana 57,07–57,72, R2 57,72–58,30, Mitjana hasta el final. Fracciones de la traza compuesta ≈ media de las fracciones por réplica (BioP 67,1 frente a 67,5; total 10 934,9 frente a 10 932,1). Tras «Aplicar»: `areas` sin `DOC` ni `A254`; `quantify_sample` → ppm `None`; fila FAIR con `conc_ppm_doc`, `doc_area_total` y `a254_total` vacíos, `valid=True`, `repaired=True`, `repaired_direct=False`; estadística n = 1 (33,669; SD 0,0). El JSON sí conserva `timeout_composition` y `y_doc_net_pre_composition`.
- «Comp» en LQ1472: ppm exportado 41,7848 (el de R1), `doc_replica=Comp`, áreas vacías, sin traza.
- Unión de tramos (sintético, réplicas separadas 10 unidades): salto de 5,0 en Mitjana→R1; 4,33 por punto en R1→R2.
- Media punto a punto de dos picos iguales desfasados 0,6 min (el desfase visto en 303 LQ1437: tmax 60,85 frente a 60,25): altura −6,9 %, FWHM 1,87 → 1,93; el área total y el área en ventana fija NO cambian (igual a la media de áreas).
- Mediana: no se usa en ningún punto del camino de muestras (solo para KHP de referencia y volúmenes, `hpsec_analyze.py:3468`, `:3476`).

Cobertura de tests (`test_robustesa_audit.py`): ningún test llama a `compare_replicas`, `recommend_replica`, `quantify_sequence`, `compose_replicas`, los diálogos de composición/reparación ni comprueba persistencia de selección. Lo único relacionado: `test_fair_data_package` (`:179-205`, una réplica, ppm sintético) y `test_procedencia_results_i_taula_309` (`:981-1005`, `doc=1/dad=2`, solo columnas de ficheros de origen). Sin cubrir: 1 / 2 / 3+ réplicas, réplica marcada, media frente a seleccionada, composición, «Comp»/«Cap», reanálisis, coherencia CSV–PDF–índice.

## (d) Decisiones implícitas que debería tomar la científica

1. ¿El valor reportado debe ser la media, la mediana o una réplica elegida? (con n = 2 la mediana es la media)
2. Si es una réplica, ¿con qué criterio: SNR, orden de inyección, cercanía a la media?
3. ¿La media se hace sobre áreas, sobre ppm o sobre la traza punto a punto, y con qué alineación temporal previa?
4. ¿Los porcentajes de fracción se promedian o se recalculan a partir de áreas promediadas?
5. ¿DOC y DAD pueden venir de inyecciones distintas en la misma muestra, y entonces de cuál salen las áreas UV y los ratios DOC/UV?
6. ¿Qué se hace cuando una réplica está marcada (timeout, sin pico, cima irregular, línea base): excluirla, componer o invalidar la muestra?
7. ¿La discrepancia entre réplicas debe bloquear, exigir decisión explícita o solo avisar, y con qué umbrales por señal?
8. ¿Es correcto descartar como falso positivo una cima irregular que solo aparece en una réplica?
9. ¿Qué dispersión acompaña al valor (SD, rango, RSD, n) y qué se escribe con n = 1?
10. ¿La composición debe existir solo para timeouts o también para mala inyección y línea base, y sobre qué señales (DOC, UIB, DAD)?
11. En un tramo sin problema, ¿la composición debe usar la media de ambas réplicas o una sola?
12. ¿Una réplica compuesta cuenta como réplica independiente en n, media y SD?
13. ¿Qué debe sobrevivir a un reanálisis: selección, composición, reparación, y dónde se guarda?
14. ¿Qué columnas mínimas debe llevar cada salida para reconstruir el valor (réplicas usadas, tramos, motivo, valores por réplica)?
15. ¿Los blancos y los KHP siguen la misma regla de réplicas que las muestras?
16. ¿La misma muestra en varias secuencias o siblings se combina como réplicas adicionales o se reporta por separado?
