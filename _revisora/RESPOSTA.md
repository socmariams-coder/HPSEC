# RESPUESTA — Línea base: datos de todas las secuencias y QC de deriva

Fecha: 15/12/2026. Commit: COMMIT_PENDIENTE. (Fase 1b: `4aa2b72`.)

## 0. Resumen

- **Alcance.** Solo datos: no he cambiado ningún cálculo, ni del camino actual ni del nuevo, ni `hpsec_baseline_checks.py`. Todo se ha hecho sobre copias, y **Dades3 está intacto: 0 ficheros cambiados**.
- **Cobertura.** 56 carpetas; se importan **48 secuencias (1.103 inyecciones)** y no se importan 8 (§5).
- **Q1, BP.** La diferencia entre las dos reglas **sí es deriva cuando la regla de hoy elige la zona final** de la ventana: es el 61 % de las inyecciones de BP. En esos casos, Δbase = nivel final − tramo previo, con r = 1,00, y r = 0,95 con tu `final − base`.
- **Q1, COLUMN.** La diferencia **no es deriva** (r = 0,36). Viene del nivel de los primeros ~10 min de la inyección frente a [−2, 0): la regla de hoy usa la moda del primer 15 % del corte.
- **Q1, un ppb no pesa igual en todas partes.** En COLUMN, 1 ppb equivale a 0,23–0,29 ppm (régimen antiguo). Por eso la mediana del cambio entre reglas en COLUMN ya es de 0,05–0,10 ppm eq., con deriva baja o alta.
- **Propuesta de QC (decide Maria; no está activado).** Usar como indicador la propia **incertidumbre de línea base en ppm eq.** (|b_regla − b_mediana| × D ÷ k), y la deriva como causa descriptiva. La deriva, por definición de modo:
  - en BP, la del interior de la ventana integrada;
  - en COLUMN, la tuya.
- **Tu tabla del §1, comprobada:**

  | Caso | k (área del pic por ppm) | 1 ppb equivale a |
  |---|---|---|
  | 292 | 49,6 (pico de 12 KHP) | 0,20 ppm |
  | 292, con la recta de la secuencia | 68,4 | 0,15 ppm (lo que tú usaste) |
  | 288 | 278 (D 64–81 min) | 0,23–0,29 ppm |
  | 308 | 600 | 0,017 ppm |

  292 MQ2 R2: final − base −2,7 ppb, sin aviso (el umbral de hoy es 20 ppb), ppm 0,380 frente a 0,094 con la mediana. Confirmado.

## 1. ¿Explica la deriva la diferencia de ppm entre reglas?

### 1.1 De dónde sale la diferencia

Δb = base con la regla de hoy − mediana de [−2, 0), sobre el corte nuevo (BP: [−1, 9]; COLUMN: [−2, inyección siguiente)).

| Modo | Zona que usa la regla | n | \|Δb\| mediana (ppb) | \|Δb\| p90 | r(Δb, zona − previo) | r(Δb, final − base) |
|---|---|---|---|---|---|---|
| BP | inicio | 196 | 0,015 | 0,66 | 0,02 | −0,08 |
| BP | **final** | **310** | 0,40 | 2,97 | **1,00** | **0,95** |
| COLUMN | inicio (siempre) | 578 | 0,40 | 2,22 | 0,45 | 0,36 |

**Lectura:**
- **BP.**
  - Cuando la regla elige el final (la zona final está más baja que la inicial), la diferencia es exactamente la deriva dentro de la ventana.
  - Cuando elige el inicio, las dos reglas miden casi el mismo tramo y la diferencia es pequeña (moda frente a mediana).
- **COLUMN.** La regla toma la moda del primer 15 % del corte (de −2 a ~10 min), no el final. La diferencia es el nivel de esos 10 min frente a los 2 previos (mediana de \|zona − previo\| = 0,40 ppb), y no la deriva hasta la inyección siguiente.

### 1.2 Cambio de ppm entre reglas por tramos de deriva

- **Cambio** = \|Δ área total\| ÷ k, en ppm eq. (k = área del pico de los KHP de la secuencia).
- **Deriva:**
  - BP: la del corte (\|zona final − zona inicio\| × D ÷ 2 ÷ k);
  - COLUMN: la tuya (\|final − base\| × D ÷ 2 ÷ k).

En `_verificacio/qc_linia_base_analisi.md` están las dos definiciones para cada grupo.

Las cifras de cada tramo son el **cambio entre reglas en ppm eq.: mediana / máximo**, con el número de inyecciones (n) delante.

| Grupo | Spearman (tuya / propuesta) | < 0,01 | 0,01–0,03 | 0,03–0,1 | 0,1–0,3 | > 0,3 |
|---|---|---|---|---|---|---|
| BP, antes del 1.er régimen (271) | 0,43 / **0,68** | 74: 0,002 / 0,034 | 79: 0,013 / 0,11 | 95: 0,046 / 0,61 | 16: 0,11 / 0,27 | 7: 0,25 / 1,84 |
| BP, REG_20260129 (102) | 0,44 / **0,51** | 23: 0,002 / 0,029 | 41: 0,001 / 0,040 | 31: 0,040 / 0,12 | 7: 0,25 / 0,39 | — |
| BP, REG_20260514 (82) | 0,24 / **0,51** | 24: 0,001 / 0,021 | 24: 0,013 / 0,060 | 20: 0,033 / 0,11 | 8: 0,11 / 0,19 | 6: 0,18 / 1,30 |
| COLUMN, antes del 1.er régimen (339) | 0,13 | 32: 0,097 / 0,56 | 43: 0,074 / 0,49 | 98: 0,088 / 0,74 | 90: 0,081 / 0,81 | 76: 0,14 / 3,00 |
| COLUMN, REG_20260129 (106) | 0,24 | 8: 0,050 / 0,13 | 25: 0,043 / 0,17 | 40: 0,067 / 0,60 | 18: 0,032 / 0,23 | 15: 0,18 / 0,58 |
| COLUMN, REG_20260514 (50) | 0,00 | 2: 0,048 / 0,062 | 2: 0,094 / 0,11 | 6: 0,040 / 0,13 | 17: 0,047 / 0,44 | 23: 0,027 / 2,31 |

Por tipo de inyección (deriva propuesta): mediana del cambio en ppm eq. y en % de la ppm, del tramo más bajo (< 0,01) al más alto (> 0,3).

| Tipo | Cambio (ppm eq.) | Cambio (%) |
|---|---|---|
| Blancos | 0,008 → 0,16 | 7–18 %, máximo 466 % (ppm casi cero) |
| KHP | 0,003 → 0,027 | ≤ 1,3 % |
| Muestras | 0,005 → 0,15 | 0,3 → 3,8 % |

**Respuesta:**
- **BP:** sí, en buena parte. Con la deriva medida dentro de la ventana, el cambio crece con ella:
  - < 0,03 ppm eq. de mediana por debajo de 0,03;
  - 0,11–0,25 a partir de 0,1.
- **BP, tu definición:** explica peor (ρ 0,24–0,44). Mide el final en los 2 min antes de la inyección siguiente (10,67 o 15,67 min), y la ventana integrada acaba en 9.
- **COLUMN:** no. El cambio entre reglas es de ~0,05–0,10 ppm eq. en todos los tramos de deriva.

## 2. Inyecciones con más de un 5 % entre reglas y deriva baja (< 0,03 ppm eq.)

Hay **55**. La lista completa está en `qc_linia_base_analisi.md` §2. Se reparten en tres grupos:

| Grupo | n | \|cambio\| en ppm eq. | Qué pasa |
|---|---|---|---|
| BP, blancos y muestras muy bajas, la regla elige el final | 31 | mediana 0,016, máximo 0,034 | El % es grande porque la ppm es casi cero (273 MQ R1: 0,035 → 0,001). En ppm el cambio es despreciable. La deriva baja pero no nula (0,5–2 ppb) es toda la diferencia |
| COLUMN, muestras, blancos y KHP (la regla usa los primeros ~10 min) | 21 | mediana 0,23, máximo **0,56** | Nivel de los primeros ~10 min distinto de [−2, 0). Son las que la deriva no explica |
| BP, la regla elige el inicio | 3 | ≤ 0,06 | Moda frente a mediana del mismo tramo |

Casos del segundo grupo:

| SEQ | Inyección | ppm (hoy → mediana) | Cambio |
|---|---|---|---|
| 250714 | EX2L2505 R2 | 3,43 → 3,99 | +16 % |
| 258 | CACO310 R2 | 0,74 → 0,93 | +26 % |
| 285 | LQ0154 R2 | 1,97 → 1,73 | −12 % |
| 282 | FR2588 R1/R2 | 4,0 → 3,6 | −10/−11 % |
| 291 | LQ0304 R1/R2 | — | −9/−10 % |
| 206 | KHP1 R1 | 3,57 → 3,35 | −6 % |

Son las que la deriva no explica. En COLUMN, la diferencia entre reglas es la incertidumbre propia de elegir la zona de base.

## 3. Propuesta de umbrales del QC (ppm eq.); no está activado

**Indicador propuesto: la incertidumbre de línea base, `incertesa_ppm_eq` = |b_regla − b_mediana| × D ÷ k.**
- Es directamente lo que se mueve el ppm entre dos líneas base defendibles: Spearman 0,99 con el cambio real; |Δ área| ≤ |Δb| × D exacto, comprobado en el test.
- No depende de que la causa sea deriva, nivel previo o estimador.
- La deriva queda como columna descriptiva («por qué»).

**Inyecciones marcadas por cada umbral** (columna de hoy = aviso `final − base` con el umbral de 20 ppb):

| Grupo | n | Aviso de hoy | > 0,05 | > 0,1 | > 0,2 | > 0,3 | > máx(0,1; 5 % ppm) | > máx(0,2; 5 % ppm) |
|---|---|---|---|---|---|---|---|---|
| BP, antes del 1.er régimen | 323 | 5 | 87 | 45 | 14 | 8 | 34 | 13 |
| BP, REG_20260129 | 104 | 0 | 25 | 9 | 6 | 5 | 9 | 6 |
| BP, REG_20260514 | 83 | 8 | 21 | 15 | 7 | 4 | 9 | 6 |
| COLUMN, antes del 1.er régimen | 401 | 20 | 242 | 199 | 134 | 82 | 158 | 126 |
| COLUMN, REG_20260129 | 129 | 6 | 66 | 49 | 21 | 14 | 34 | 21 |
| COLUMN, REG_20260514 | 58 | 24 | 35 | 25 | 14 | 11 | 11 | 7 |
| **Total** | 1.098 | 63 | 476 | 342 | 196 | 124 | 255 | 179 |

**Mi propuesta:**
- **BP:** máx(0,1 ppm eq.; 5 % de la ppm). Marca el 9–11 % de las inyecciones e incluye 292 MQ2 R2 (0,50).
- **COLUMN:** si se quiere un número parecido de marcas, máx(0,2 ppm eq.; 5 %). Aun así marca el 12–31 %. En COLUMN, un ppb pesa 0,23–0,29 ppm (régimen antiguo, 400 µL), así que la incertidumbre de base es grande de por sí.

En el archivo de análisis también están los recuentos con la deriva (sola) como indicador.

## 4. Dónde están hoy los umbrales y dónde se ven los avisos

**Umbrales:**
- Están en `hpsec_config.py` (valores por defecto, sección `baseline_checks`, líneas 174–200):
  - `end_abs` 20, `end_rel` 0,05;
  - `prepost_abs` 20, `prepost_rel` 0,03;
  - `blank_area_max_pct` 25;
  - `salt_ppm_eq_max` 0,1.
- Están **duplicados** en `hpsec_baseline_checks._DEFAULTS` (líneas 47–60).
- **No están en `hpsec_config.json`** (no hay sección `baseline_checks`), en contra de la regla 1. No lo he tocado.

**Dónde se ven los avisos:**

| Salida | Qué muestra |
|---|---|
| Análisis | `analyze_sequence` añade textos «Línia base: …» a `result["warnings"]` (`hpsec_analyze.py:3474–3513`). Se guardan en `analysis_result.json`, con las filas por inyección en `baseline_checks.rows` |
| Interfaz | **No hay ninguna pantalla específica.** La única vía es genérica: `gui/models/sequence_state.py:446` copia todos los `warnings` del análisis a `analyze_warnings`; el dashboard pone la fase Analitzar en estado «warning» y enseña los 5 primeros avisos (sean de lo que sean) en el tooltip (`gui/widgets/dashboard_panel.py:957–990` y `1817–1838`); el botón de confirmar avisos del asistente los guarda como notas (`gui/widgets/process_wizard_panel.py:1172`) |
| Interfaz, filas por inyección | No se muestran en ninguna parte |
| Informes PDF | Solo el salto de línea base de COLUMN (marca † y nota: `hpsec_reports.py:2487`, `2555`, `3303`) |
| Informe HTML | Nada |

Tenías razón: en `gui/` no hay ninguna referencia a la línea base como tal.

## 5. Secuencias no importadas y casos sin indicador

**No importadas (8)** — listadas, no arregladas:

| SEQ | Motivo |
|---|---|
| 257_SEQ | «File is not a zip file» (el MasterFile sí es un xlsx válido; no he buscado qué fichero falla) |
| 261D_SEQ_BP | No hay hoja 1-HPLC-SEQ en el MasterFile |
| 262_SEQ, 262B_SEQ, 282B_SEQ, 283_SEQ, 284_SEQ_BP | **Error de código en la importación:** `UnboundLocalError: create_anomaly` en `hpsec_import.py:5170`. El `from hpsec_warnings import create_anomaly` local de la línea 5618 convierte el nombre en local en toda `import_sequence`, así que cualquier secuencia con un fichero ambiguo cae ahí. No lo he arreglado (alcance); es una tarea de una línea si Maria lo autoriza |
| NaOH_291_SEQ | Sin MasterFile |

**Inyecciones sin indicador** (1.098 sin contar PARADA):

| n | Motivo |
|---|---|
| 67 | Sin referencia de área por ppm: ni KHP válido ni recta. 256B (30), 261 (9), 261B (14), 261C (14) |
| 10 | Sin tramo previo: 288 LQ0204 R2 a LQ0208 (8, el Sievers parado, ya conocido) y la última inyección de 267 y 269B |
| 62 | Sin ppm, pero con indicador: limpiezas NaOH/HCl (61), que la Suite no cuantifica, y 288 LQ0208 |

**Secuencias sin KHP válido** (k = la recta con la que cuantifica la Suite, y se dice en `k_font`): 206, 250714, 265 y 274.

**k de los regímenes nuevos.** En 304–309, la recta activa es la del régimen antiguo (68 en BP, 318 en COLUMN, frente a 390–600 y 1.590–3.530 del KHP de la secuencia). Por eso el ppm con «la misma recta» sale ×5–11 alto en valor absoluto. El cambio en % y el cambio en ppm eq. (con el KHP de la secuencia) no se ven afectados.

## 6. Saltos de nivel del Sievers entre inyecciones consecutivas

Mido la base de cada inyección frente a la anterior y cuento como salto un cambio de más de ×1,5. Columna `salts_nivell` del resumen.

**Ocurren al principio de la secuencia:** 275, 278, 282, 291, 297, 307, 308, todos en las inyecciones 2–3. En la 308, MQ3 R2 ×0,48 y KHP2 R1 ×3,42: es el escalón de ~127 a ~420 descrito en la fase 1b; la mediana de [−2, 0) de MQ3 R2 cae en el bache.

**Otros saltos:**
- en mitad de la secuencia: 303 MQ2 R1 (×1,66), 288 MQ3 R1 (×1,60), 306 (5 saltos en las KHP 025–1 y en NaOH2);
- al final: 304 MQ3 (×0,07, línea sin réplica).

**Primera y última inyección** marcadas en la tabla: 48 primeras y 43 últimas.

## 7. Tablas y script

`_verificacio/qc_linia_base_totes.py`:
- Sin argumentos importa todas las secuencias. Tarda ~55 min; guarda una memoria caché por secuencia en `_verificacio/_cache_qc_lb/`.
- `--nomes-taules` rehace las tablas desde la caché.

| Fichero | Contenido |
|---|---|
| `qc_linia_base_totes.csv` | Una fila por inyección, separador `;` |
| `qc_linia_base_resum.csv` | Una fila por secuencia: medianas y máximos de los indicadores, avisos de hoy, saltos |
| `qc_linia_base_no_importades.csv` | Las 8 no importadas y su motivo |
| `qc_linia_base_analisi.md` | Las tablas de §1–3 completas |

Los CSV están en `.gitignore` y se quedan en disco.

**Columnas por inyección:**
- `bc_*`: las de `baseline_checks` de hoy, incluidos los avisos;
- régimen, modo, método HPLC, orden, primera/última, cambio y ratio de base frente a la anterior;
- `base_regla_avui`, `base_mediana_previ`, `zona_inici_mediana`, `zona_final_mediana` (con sus minutos) y la zona que elige la regla;
- ppm con cada regla (misma recta), áreas totales, `dif_area_ppm_eq`;
- `incertesa_ppm_eq`, `deriva_ppm_eq` (la tuya), `deriva_tall_ppm_eq`, `deriva_qc_ppm_eq` (propuesta), `ppm_eq_per_ppb`;
- k y su fuente, y el motivo si falta el indicador.

**Definición de k:** área del **pico** de los KHP válidos de la secuencia por ppm (camino nuevo, regla de hoy): pendiente si hay ≥ 2 concentraciones, mediana ÷ concentración si hay una.
- No uso el área total del KHP: con una sola concentración arrastra el fondo de la secuencia. Total/pico = 1,4–2,4 en COLUMN y 5,4 en la 303.
- Sin KHP, uso la recta con la que cuantifica la Suite, y lo digo.

## 8. Tests (regla 9)

**`test_qc_linia_base_dades`**, sobre una copia de la 292:

| Comprobación | Resultado |
|---|---|
| Las columnas `bc_*` de la tabla = `baseline_checks` llamado directamente sobre la misma importación | 17/17 inyecciones. El módulo no ha cambiado: no tiene columnas nuevas |
| ppm del KHP con la regla de hoy (las posiciones de pico ya las comprueba `test_continu_unic_fase1b`) | KHP1 1,06/1,06; KHP2 2,31/2,27 |
| 292 MQ2 R2 | −2,7 ppb sin aviso; 0,380 frente a 0,094 ppm |
| \|Δ área total\| ≤ \|Δb\| × D, en todas las inyecciones | ✓ |

**Batería completa** (`python test_robustesa_audit.py`, 15/12):
- 49 tests, 0 sin datos, 0 saltados;
- 345 comprobaciones: 344 correctas, 0 fallos, 1 fallo conocido (KHP2 de la 309, 11,48 ppm).

**Dades3:** 0 ficheros cambiados, tanto en la pasada de las 48 secuencias como en la batería.

## 9. Pendiente

1. **Maria decide el QC:** qué indicador (propongo la incertidumbre) y qué umbrales (BP máx(0,1; 5 %); COLUMN, a decidir con la tabla del §3). Después, ventana de BP y regla.
2. **Error de importación** `create_anomaly` (5 secuencias no se pueden importar): ¿lo arreglo?
3. **Umbrales de `baseline_checks`** fuera de `hpsec_config.json` y duplicados en el módulo (regla 1).
4. Ninguna pantalla muestra los avisos de línea base por inyección.
5. `Samples_Index.json` sigue esperando a Maria; no lo he tocado.
