# RESPUESTA — Continuo único, fase 1: cálculo en paralelo y tabla

Fecha: 15/12/2026. Commit: COMMIT_PENDIENTE.

## 0. Resumen

- **Camino nuevo:** `hpsec_continuum.py`, al lado del actual. No hay ningún cambio en `hpsec_import.py`, `hpsec_calibrate.py`, `hpsec_analyze.py` ni la GUI. No se sustituye nada.
- **Umbrales:** en la sección nueva `continuum` de `hpsec_config.json`. El tramo previo y su mediana vienen de `baseline_checks`, que ya existía (regla 8).
- **Comparación:** `_verificacio/continuo_unico_fase1.py` genera `_verificacio/continuo_unico_fase1.csv` (separador `;`, 1.832 filas).
- **Retardo:** en las 7 secuencias, el retardo DOC medido es **el mismo** que mide hoy `measure_doc_delay`, con diferencias ≤ 0,0001 min. Basta un solo retardo por secuencia: los KHP válidos quedan a ≤ 0,3 min entre sí, salvo 292 KHP5 R2, que ya estaba marcado.
- **Posición del pico:** en el corte nuevo, el pico DOC de cada KHP válido queda a ≤ 0,053 min de su 254 (criterio: < 0,2). El máximo es 292 KHP05 R2, cuyo retardo propio está a +0,053 del de la secuencia; en las demás secuencias, ≤ 0,008.
- **Áreas de KHP:** no cambian más de un 0,5 %, salvo cuatro casos:
  - 303 KHP2 R2 (+9,1 %): el camino actual está mal alineado.
  - 292 KHP01 R2 (−3,8 %) y KHP025 R1 (−7,9 %): es solo la línea base. Con la línea base actual, 0,00 %.
  - 292 KHP5 R2 (+0,4 %): ya estaba marcado.
- **Cambios > 1 % en muestras:** casi todos tienen una causa medida. Hay 14 sin causa atribuida, todos en fracciones pequeñas (§5.4).
- **Hallazgo principal (§5.1):** la línea base que prescribe el plan (mediana de [−2, 0)) baja el ppm de los blancos un 26–32 % en la 288, y en BP cambia mucho las muestras con poca señal. Es una decisión de diseño, no un error; la tiene que ver Maria antes de la fase 2.

## 1. Identidad del KHP (punto 2a)

**Cómo se localiza.**
- **Pico de 254:** el máximo local más alto dentro de la ventana de retención y con FWHM ≤ máxima. Nunca el máximo de la traza.
- **Área:** señal cruda menos una base lineal entre los mínimos a ±3·FWHM, en unidades·s. Comprobado contra la tabla de picos del HPLC de la 309: 850 frente a 858, y 848 frente a 856.
- **Pico DOC:** en [pico 254 + retardo de referencia ± 2 min], en reloj. El retardo de referencia es el `delay_expected` de la importación: 0-INFO o, si no hay, horas.
- **Pico UIB:** en [pico 254 + esperado ± 1 min], en el tiempo del CSV. El esperado es 0 si el CSV ya está corregido (t0 ≈ −3,64) o 3,637 si está en crudo.
- Si el máximo toca el borde de la ventana, la réplica no mide.

**Por qué ±2 min para el DOC.** El retardo KHP queda respecto al de horas entre −0,49 y +0,99 min en las 7 secuencias:

| | 292 | 300 | 308 | 309 | 303 | 288 | 306 |
|---|---|---|---|---|---|---|---|
| retardo KHP − horas (min) | +0,34 | −0,49 | +0,91 | +0,82 | +0,84 | +0,98 | +0,27…+0,57 |

Con ±2 hay un margen de 1 min. El pico DOC de la inyección vecina está a una cadencia de distancia: 10,7 min en BP y 78 min en COLUMN.

**Valores finales en `hpsec_config.json` → `continuum`** (medidos en estas secuencias):

| | Ventana pico 254 | FWHM máx. | Área 254 por ppm (solo marca) | Medido |
|---|---|---|---|---|
| COLUMN | 20,5–22,5 min | 0,6 min | 415–545 | t 20,90–22,22; FWHM 0,30–0,40; área/ppm 424–457 (≥ 1 ppm), 486 (0,5), 534 (0,25) |
| BP | 0,6–1,8 min | 0,6 min | 105–150 | t 1,06–1,12; FWHM 0,34–0,37; área/ppm 109–148 (≥ 0,5 ppm), 170 (0,25), 278–285 (0,1) |

**Cambios de rango respecto a tu tabla y lo que marcan:**
- COLUMN 430–525 → 415–545. Con 430–525, 309, 288 y 306 marcaban réplicas buenas (424–427 y 534). Con el rango nuevo solo marca 306 KHP05 R2 (242/ppm, la mitad de lo normal).
- BP 124–142 → 105–150. Aun así marca los KHP de 0,1 y 0,25 ppm de la 292 (170–285/ppm). El área por ppm no es constante a concentraciones bajas en BP. Solo marca; si conviene un rango por concentración, lo decide Maria.

**Cociente DOC/254** (área cruda del pico DOC frente al área del 254, solo marca si se aparta > 25 % de la mediana de la secuencia):
- Marca 292 KHP01 R1/R2 (22 frente a 30,4) y 306 KHP05 R2 (275 frente a 465).
- **No marca 292 KHP5 R2** (24,6 frente a 30,4; la R1 da 37,4). Esa réplica sí sale por el retardo (0,55 min fuera de la mediana).
- En BP el cociente crece con la concentración (22 → 37), así que la mediana de la secuencia es una referencia pobre. Lo dejo anotado; no lo he cambiado.

**Los tres casos pedidos:**

| Caso | Hoy (`per_injection`) | Camino nuevo |
|---|---|---|
| 303 KHP2 R1 | 254 en 15,42 min (máximo de la traza) | Sin pico en 20,5–22,5 (el de 21,76 tiene FWHM 9,3). **No mide.** |
| 303 KHP2 R2 | 21,02 (el de 3,80 es más bajo: 26 frente a 42) | **Elige 21,02** y mide −6,5246 |
| 306 KHP025 R1 / KHP05 R1 / KHP05 R2 | 21,92 / 21,90 / 22,22 | Iguales, dentro de la ventana. KHP05 R2 se marca por área/ppm (242) y DOC/254 |
| 306 KHP025 R2 | 254 en **0,56 min**; retardo −15,36 | Sin pico en la ventana (la traza no tiene KHP, máximo en 19–25 = ruido). **No mide.** |

**No he encontrado el «minuto 60» de la 306.** En la importación, los KHP de 0,25 y 0,5 ppm salen en 0,56 / 21,92 / 21,90 / 22,22 min. En `calibrate_from_import`, una réplica tiene `t_max` en 38,13 min (`shift_sec` −42,5 frente a −102…−124 en las demás). Ninguno está hacia 60. ¿Dónde lo viste?

## 2. Resultado por secuencia (precisiones b y d)

Retardos en minutos. «Referencia» es el `delay_expected` de la importación; en las seis primeras coincide con el retardo por horas.

| SEQ | DOC hoy | DOC nuevo | Horas | Vigente MasterFile | UIB hoy | UIB nuevo | KHP usados / no |
|---|---|---|---|---|---|---|---|
| 292_BP | 3,9754 | 3,9753 | 3,637 (+0,34) | 3,637 | 3,6186 | 3,6186 | 12 / 0 |
| 300_BP | −6,8492 | −6,8492 | −6,363 (−0,49) | −6,363 | 0,0805 | 0,0805 | 2 / 0 |
| 308_BP | 44,5421 | 44,5421 | 43,637 (+0,91) | 43,637 | 0,2864 | 0,2864 | 2 / 0 |
| 309 | 44,4605 | 44,4605 | 43,637 (+0,82) | 43,637 | 0,1394 | 0,1394 | 2 / 0 |
| 303 | −6,5246 | −6,5246 | −7,363 (+0,84) | −7,363 | −0,1397 | **0 (no medido)** | 1 / 1 (R1 sin pico) |
| 288 | 3,6205 | 3,6205 | 2,637 (+0,98) | **5,0659** (`Net delay (Suite)`) | −0,0226 | −0,0226 | 2 / 0 |
| 306 | −9,8713 | −9,8713 | −10,36 | — | — | no medido | 9 / 1 (KHP025 R2) |

**Notas:**
- **288:** el 0-INFO aún tiene la fila `Net delay (Suite)` = 5,0659, escrita por la Suite en el pasado. Es el retardo vigente para `read_current_delay` y el que usa hoy el corte del 4-TOC_CALC; está a −1,45 min del medido. No lo he tocado (regla 3).
- **UIB 303:** el pico del KHP2 R2 está recortado a 999,6 (techo del rango), y en ±1 min la UIB es plana. No mide y queda en el esperado (0). Hoy mide −0,14 con el arranque del recorte.
- **UIB 306:** saturada en toda la secuencia (999,606–999,636). Ningún KHP mide UIB.

**¿Basta un solo retardo? Los KHP válidos, con su hora:**
- **292** (2 h, 12 KHP): 3,958–4,028, salvo KHP5 R2 = 3,425 (a −0,55 de la mediana). Es la réplica ya marcada (pico DOC desplazado; área DOC 176 frente a 325 de la R1). Se avisa y no se corrige.
- **306** (11,7 h, 13/07 14:04 → 14/07 01:44, 9 KHP): −9,92 → −9,89 → −10,09 → −9,89 → −9,87 → −9,81 → −9,81 → −9,86 → −9,79. Sin tendencia. Rango 0,30; nada a > 0,3 de la mediana (KHP05 R2, −0,22, es la réplica marcada por área).
- **300, 308, 309, 288** (2 KHP seguidos): diferencia entre réplicas 0,016 / 0,000 / 0,016 / 0,016.
- **Deriva de `build_bp_continuous_dad254`** (`delay_drift`, último − primer retardo medido con KHP y muestras): 292 −0,54 (lo marca KHP5 R2, que es el último); 309 0,016; 288 0,18 (`delay_std` 1,44, por emparejamientos de muestras, no de KHP). En 300, 308 y 303 no hay; el continuo no tiene retardos de muestras.

**No hay ninguna secuencia que no se pueda alinear con un solo retardo.**

## 3. Corte (precisión c)

- **Eje:** `t_rel = t_reloj − retardo_DOC − t_inyección`. Los puntos son las lecturas del Sievers: no se remuestrean, no se suavizan y no se rellenan los NaN.
- **Origen del 2-TOC:** la importación libera el 2-TOC al acabar. El camino nuevo lo vuelve a leer del MasterFile, solo lectura, con la misma llamada que la importación, y comprueba que el eje coincide con el del continuo de la importación.
- **Tramo:** de −2 min hasta la inyección siguiente. La última inyección usa `sample_duration_*` de la config.
- **Línea base:** mediana de [−2, 0) (`baseline_checks.pre_from_min` / `pre_to_min`). Si no hay tramo previo, se usa `get_baseline_value` y queda dicho en `baseline_source`.
- **UIB:** `t_CSV − retardo_UIB`. Tampoco se remuestrea en el camino nuevo; la interpolación a la rejilla del DOC la sigue haciendo el motor actual, como hoy.
- **Análisis del camino nuevo:**
  - mismo `analyze_sequence` y misma recta;
  - las calibraciones activas que el análisis carga del disco (`get_all_active_calibrations`), las mismas pero con shift 0;
  - ppm por réplica con `quantify_sample` sobre la misma calibración y la misma fecha.

**Muestras sin Sievers.** En la 288, el Sievers termina a 2.669,8 min, en mitad de LQ0204 R1. De LQ0204 R2 a LQ0208 no hay DOC directo en ninguno de los dos caminos; el análisis lo estima desde la UIB (repesca). Ahí la diferencia viene de la alineación y la línea base de la UIB. La tabla lo indica en la fila «DOC directe del Sievers».

## 4. Tabla (`_verificacio/continuo_unico_fase1.csv`)

`*.csv` está en `.gitignore`: la tabla está en disco, como las anteriores. El script que la genera sí va en el commit.

**Columnas:** nivel (SEQ / KHP / MOSTRA), seq, muestra, réplica, concepto, actual, nuevo, dif, dif %, `nou_amb_baseline_actual`, `dif_pct_baseline_actual`, nota, causa.

- **`nou_amb_baseline_actual`:** el mismo corte nuevo con el valor de línea base del camino actual. Separa el efecto de la línea base del efecto del corte y la alineación.
- **SEQ:** retardos (DOC y UIB, hoy y nuevo; horas; 0-INFO; `Net delay (Suite)`; vigente), shift aplicado hoy, KHP usados y no usados con el motivo, rango y desacuerdo, deriva.
- **KHP:** hora de inyección; pico de 254 (hoy: máximo de la traza; nuevo: tiempo, FWHM, área, área/ppm, marcas); retardo DOC y UIB por réplica con si cuenta y por qué; pico DOC − 254 hoy y nuevo; área del pico; DOC/254; límites de integración.
- **MOSTRA** (todas las muestras y réplicas):
  - áreas DOC por fracción y total, y ppm con la misma recta;
  - línea base y su origen;
  - tramo;
  - timeouts;
  - desalineación del camino actual: posición de una misma lectura del Sievers en el camino actual menos la posición en el nuevo;
  - filas del 2-TOC;
  - si hay DOC del Sievers.

## 5. Cambios > 1 % y su explicación

**Recuento** (áreas por fracción, área del pico de KHP y ppm):

| SEQ | Cambian > 1 % |
|---|---|
| 292_BP | 22 de 124 |
| 300_BP | 28 de 65 |
| 308_BP | 62 de 170 |
| 309 | 25 de 37 |
| 303 | 94 de 101 |
| 288 | 224 de 284 |

Cada fila > 1 % tiene en la columna «causa» los criterios medidos que se cumplen (definición en `classify()` del script):

| Causa | Cómo se mide |
|---|---|
| camino actual desalineado | la desalineación del camino actual supera 0,2 min |
| ceros de `apply_shift` | COLUMN: el shift del camino actual (con `left/right=0`) deja a cero un tramo que toca la fracción |
| timeout | hay un timeout del Sievers en la fracción o a ≤ 0,1 min del borde. Con shift, el análisis actual lo sitúa \|shift\| min lejos de donde está en la señal desplazada |
| línea base | con la línea base actual, el cambio baja a ≤ 1 %, o a menos de la mitad («en parte») |
| tramo | la longitud del tramo difiere > 2,5 min |
| ventana BP | el inicio de la ventana se desplaza N filas |
| sin Sievers | DOC estimado desde la UIB |

### 5.1 Línea base (288, 309, y en parte BP)

En COLUMN es la causa principal: 288 tiene 172 de 224 casos donde la línea base explica todo o parte del cambio, y la 309 tiene 17 de 25.

- **Qué cambia:** hoy, `get_baseline_value` (COLUMN: inicio del tramo; BP: inicio o final del 15 %). Nuevo: mediana de [−2, 0).
- **Magnitud:** diferencias de 0,1–1,5 ppb, que sobre 78 min de cromatograma pesan mucho en fracciones pequeñas y en blancos. Ejemplos de la 288:
  - LQ0198 R1: línea base 39,11 → 40,35; LMW −23 %.
  - MQ R1 / MQ2 R1 / MQ3 R1: ppm −26 / −29 / −32 %. Con la línea base actual, +2,2 / +0,9 / +3,0 %.
- **KHP:** con la línea base actual, el área del pico de KHP no cambia en ninguna secuencia (0,00 % en 292 KHP01 R2 y KHP025 R1, que son los dos que cambian con la nueva).

**Para decidir:** la línea base del plan es la que mide el tramo previo, como pide el diseño, pero cambia los blancos y las fracciones pequeñas. No la he dado por buena ni por mala.

### 5.2 303: el camino actual está desalineado 17,5 min

- **Causa:** la calibración activa de la 303 lleva `shift_direct` = +15,22 min. En el KHP2 R2, el máximo del DOC está a **3,5 min** de la inyección (hay un pico DOC grande y temprano, con el 254 a 3,80), y no es el KHP.
- **Qué hace hoy:** el shift alinea ese pico con el 254 del KHP (21,02). Como el corte del 4-TOC_CALC está además 2,3 min corrido, todas las muestras quedan 17,52–17,55 min fuera de su sitio. `apply_shift` deja a cero 0–15,22 min (BioP ≈ 0 en todas).
- **Camino nuevo:** el pico DOC del KHP queda a 21,02, sobre el 254, con un retardo (−6,52) que está a +0,84 de las horas, como en las demás secuencias.
- **Efecto:** ppm +28 … +79 %. Área del KHP2 R2 +9,1 %: hoy integra el pico temprano desplazado. Es el BLOCKER conocido de la 303 (`_verificacio/explicacio_blocker_303.md`).

### 5.3 BP (292, 300, 308): ventana y origen

- **Hoy:** el tiempo de BP empieza en el inicio de la ventana reasignada por inyección (`reassign_bp_by_dad254` / `_relocate_bp_windows`), no en la inyección. La desalineación medida es de +0,7 a +3,5 min, y varía por inyección: 292 KHP05 R1 0,66 frente a 2,9 en el resto; 308 LQ4172 R2 1,41 frente a 2,38.
- **Nuevo:** origen en la inyección para todas. Como el área total de BP es toda la ventana, cambiar dónde empieza y dónde acaba cambia el área.
- **Casos grandes:**
  - **308 MQ2 R2:** 86,6 → 1,16 ppm. La ventana actual tiene línea base 15,65 con una señal de ~420; hoy integra un tramo equivocado. Con la línea base actual sobre el corte nuevo da 83,8, así que la diferencia es casi toda línea base: la del camino actual está mal.
  - **308 MQ3 R2:** +23,8 %, igual con la línea base actual. Es la ventana: el inicio se desplaza +6 filas.
  - **308 MQ3 R1:** −74,6 %.
  - **300 MQ3 R1:** −67 %. El tramo actual dura 0–20,03 min; el nuevo, −1,93–12,00 (es la última inyección).
  - **300 LQ1437 R1:** +34,7 %; con la línea base actual, +0,15 %.
- **KHP de BP:** con la línea base actual cambian ≤ 0,5 %.

### 5.4 309: timeouts y ceros

- **Mecanismo:** shift −2,27. `apply_shift` deja a cero los últimos 2,27 min (LMW) y el análisis sitúa los timeouts a 59,55 / 58,93 min, cuando en la señal desplazada están a 57,27 / 56,67.
- **Efecto:** LMW −9,2 % (KHP2 R1) y −4,3 % (KHP2 R2). El área del pico de KHP no cambia (−0,007 % y +0,002 %).

### 5.5 Sin causa atribuida (14 filas)

- **309 (4 filas):** MQ R1 HS −1,0 %; MQ R2 HS +3,5 % y SB −3,2 %; MQ1 R1 BB −1,4 %. Son blancos. Candidato: el remuestreo de `apply_shift` (−2,27 min = 34,03 lecturas). No lo he comprobado.
- **288 (10 filas):** fracciones BB, SB y BioP de 19–48 unidades; cambios de −0,4 a −2,2 unidades (1,6–4,6 %). El shift actual es −0,029 y la desalineación ~0; la línea base explica menos de la mitad.

Quedan sin explicar.

## 6. Tests (regla 9)

- **`test_continu_unic_fase1`:** sobre copias de la 292, 300, 308, 309, 303 y 288, más la 306.
  - En el corte nuevo, el pico DOC de cada KHP válido (no marcado en desacuerdo) queda a < 0,2 min de su 254. Medido: ≤ 0,053 (292), ≤ 0,008 en el resto.
  - La importación no cambia al construir el continuo (huella de las trazas DOC/UIB) y no aparece la clave paralela en `imported`.
  - 309: el camino actual da las mismas áreas antes y después de construir el continuo.
  - 303 KHP2 R1 no mide; 303 KHP2 R2 elige 21,02 y el retardo es el suyo.
  - 306 KHP 0,25 y 0,5: el pico de 254 queda en la ventana o no hay pico; KHP025 R2 no mide.
  - Solo: 23 comprobaciones, 0 fallos.
- **El camino actual no cambia ningún número:**
  - el diff solo añade `hpsec_continuum.py`, el script, el test y la sección `continuum` de la config. Ningún módulo existente lee `continuum`, y la sección no está en `REPROCESS_SECTIONS`, así que no cambia la huella de configuración de las secuencias procesadas;
  - los tests de referencia (309, 292, 308, 303…) siguen igual: ver el recuento.
- **0 ficheros escritos en `Dades3`:** guarda de mtimes de la batería.
- **Recuento real de la batería** (`python test_robustesa_audit.py`, 15/12): 47 tests ejecutados, 0 sin datos, 0 saltados; 309 comprobaciones, de las que pasan 308, fallan 0 y 1 es el fallo conocido (KHP2 de la 309, 11,48 ppm). Dades3 intacto (0 ficheros cambiados).

## 7. Pendiente / preguntas

1. **Línea base del plan (§5.1):** cambia blancos y fracciones pequeñas. Decide Maria.
2. **BP:** el área total depende de la ventana; el camino nuevo fija origen y final. Decide Maria con la tabla.
3. **306, «minuto 60»:** no lo encuentro (§1).
4. **Rangos de área/ppm en BP** a concentraciones bajas, y el cociente DOC/254 contra la mediana de la secuencia: marcan réplicas buenas y no marcan 292 KHP5 R2.
5. **288:** la fila `Net delay (Suite)` = 5,0659 sigue en el MasterFile. No se toca sin permiso.
6. **14 filas sin explicar** (§5.5).
7. `Samples_Index.json` sigue esperando a Maria; no lo he tocado.

Nada de este encargo contradice una regla.
