# RESPUESTA — Continuo único, fase 1b: línea base de hoy, área del KHP y ventana de bypass

Fecha: 15/12/2026. Commit: COMMIT_PENDIENTE. (La respuesta de la fase 1 está en el historial: `c190cdb`.)

## 0. Resumen

**Qué hace ahora el camino nuevo** (sigue en paralelo; el camino actual no cambia):
- **Línea base:** la regla de hoy, `get_baseline_value` sobre el corte. La mediana de [−2, 0) es la columna alternativa.
- **KHP:** el área se integra en el pico DOC que cae sobre el 254 identificado. Sin pico de KHP no hay área, y la réplica queda marcada.
- **BP:** ventana fija de [−1, 9] min respecto a la inyección, para todas.

**Resultados:**
- **Camino actual: 0 diferencias en 3.732 valores.** Comparé el código de este commit con `f92d495` (worktree aparte) en las 7 secuencias: áreas por fracción, área y límites del pico, ppm y códigos de anomalía.
- **303 KHP2 R2:** integra el pico de 21,0 min entre 19,76 y 23,22 min. Área **5.422** (tú: ~5.300; con base lineal local −3/+4, 5.246).
- **303 KHP2 R1 y 306 KHP025 R2:** sin pico de KHP, sin área, marcadas.
- **Resto de KHP:** la identidad no cambia el área en ninguno (0,000 %). Solo cambian los pocos en los que el pico de hoy era otro: los dos de arriba y 306 KHP025 R1 / KHP05 R2, que eran los picos de 57–64 min.
- **Cambios > 1 %:** todos tienen causa medida salvo 2 filas de ppm de la 306 (§5).

**§4 (párate si no encaja):** no hace falta pararse. La regla de hoy se reproduce sobre el corte nuevo: aplicada sobre la ventana actual, da el valor actual en **todas** las muestras. Donde no coincide es solo porque la ventana es otra (§2). La ventana de BP admite una definición única (§4). Lo que no encaja son tramos de señal inestable del Sievers al principio o al final de la 300 y la 308. Son datos y están descritos en §4.3; no los he corregido.

## 1. Revisión de la fase 1, tu corrección

- **«Minuto 60» de la 306:** tienes razón, era el análisis. En la tabla 1b:

  | KHP | Hoy integra | Área hoy | Camino nuevo | Área nueva |
  |---|---|---|---|---|
  | KHP025 R1 | 56,68–62,92 min | 4.003 | 20,74–23,94 min | 1.156 |
  | KHP05 R2 | 54,75–64,18 min | 9.560 | 11,47–25,74 min | 1.229 (ya marcada por área/ppm y DOC/254; los límites son anchos) |
  | KHP025 R2 | 56,40–67,23 min | 11.807 | sin pico de KHP | — |

- **303 KHP2 R2:** en la fase 1 dije que el +9,1 % venía de la desalineación. Era el pico equivocado: en la fase 1 el camino nuevo integraba 1,62–6,34 min (13.054), el pico temprano. Corregido en §3.

## 2. Línea base: la regla de hoy sobre el corte nuevo (punto 2a)

- **Config:** `continuum.baseline_rule = "regla_actual"`.
- **Cálculo:** `get_baseline_value(t, y, mode)` sobre el corte nuevo, sin ejecutar el camino actual:
  - COLUMN: moda robusta del primer 15 % de los puntos;
  - BP: el menor de las medianas del primer y el último 15 %.
- **Columna alternativa:** `baseline_alt` (mediana de [−2, 0)).
- **Tabla:** fila «baseline DOC» por muestra y réplica: valor actual, valor nuevo, mediana alternativa y, si no coinciden, las dos zonas usadas.

**Reproducibilidad:** la regla aplicada sobre la ventana del camino actual devuelve el valor actual en el 100 % de las réplicas (0 casos con nota «el valor actual es de otra ventana»). Las diferencias vienen solo de qué puntos caen en la zona.

| SEQ | Coinciden (≤ 0,5 %) | No coinciden | Por qué |
|---|---|---|---|
| 309 | 5 | 0 | |
| 303 | 14 | 1 | LQ1472 R2 582,05 → 584,99: zona 0–11,40 frente a −1,96–9,71 |
| 288 | 31 | 3 (+8 sin Sievers) | LQ0202 R1 −0,20; MQ3 R1 +0,57; NaOH +0,35. El primer 15 % empieza 2 min antes |
| 292 BP | 9 | 7 | Detalle abajo |
| 300 BP | 2 | 7 | Detalle abajo |
| 308 BP | 18 | 6 | Detalle abajo |

**Por qué no coinciden en BP.** La ventana nueva es más corta y empieza en −1, así que la regla compara otras dos zonas y a veces elige la otra (inicio en lugar de final o al revés):

| SEQ | Caso | Actual | Nuevo | Qué pasa |
|---|---|---|---|---|
| 292 | MQ2 R2 | 27,48 | 25,10 | |
| 292 | KHP01 R2 | 26,79 | 25,70 | Final de la ventana nueva en una bajada del Sievers (26,25 entre 6 y 8 min) |
| 292 | KHP025 R1 | 25,69 | 26,81 | Zona actual = bache del Sievers entre −2,9 y −1,4 min |
| 300 | MQ3 R1 | 143,07 | 151,01 | Zona actual 17,30–20,03 min, en el tramo inestable del final de secuencia (§4.3) |
| 308 | MQ2 R2 | 15,65 | 419,99 | Zona actual 13,97–16,10 min, cuando el Sievers ya ha caído a 15,6 (§4.3) |

El resto difiere entre 0,2 y 6,7 unidades (308 LQ4177 R2: 410,24 → 416,98; inicio frente a final).

**Nota.** La config tiene `baseline.bp_end_pct = 20`, pero `get_baseline_value` lee `bp_start_pct`, que no existe, y usa el 15 % por defecto. No lo he tocado.

## 3. Área del KHP en el pico identificado (punto 2b)

**Mecanismo:**
- `hpsec_core.detect_main_peak` admite dos parámetros opcionales, `target_t` y `target_tol_min`. Si se pasan, solo considera los picos a ±tol del 254; si no hay ninguno, devuelve `valid=False, no_target_peak=True`. Por defecto (`None`) hace lo mismo que antes. La comprobación son las 0 diferencias de §0, más un test sintético.
- En el análisis, las claves `khp_peak_target_min`, `khp_peak_tol_min` y `khp_no_peak` solo las pone el corte del continuo. Si no están, todo sigue igual.
- `continuum.khp_doc_peak_tol_min` = 1,0 min:
  - es mayor que el mayor retardo propio de una réplica (292 KHP5 R2, −0,55);
  - y está muy lejos del pico temprano de la 303 (17,5 min).
- **Sin pico de KHP:** `peak_info.valid=False`, `khp_no_peak` con el motivo, y una anomalía `NO_PEAK` con `decision: pendent (sense pic de KHP)` (regla 6).

**Los tres casos:**

| Caso | Hoy | Camino nuevo |
|---|---|---|
| 303 KHP2 R2 | 11.968,6 (19,55–23,02 en el eje desplazado = pico temprano) | **5.422,2, límites 19,76–23,22 min**, máximo a 0,00 min del 254 (21,02). Con la mediana de [−2, 0): 5.465,9. Base lineal local −3/+4: 5.245,6 |
| 303 KHP2 R1 | 2.248,4 (28,0–35,87) | Sin pico de KHP al 254 (el de 21,76 tiene FWHM 9,3). **Sin área**; marcado, pendiente |
| 306 KHP025 R2 | 11.807,1 (56,4–67,23) | Sin pico de KHP (máximo del 254 en 0,56 min; nada en 20,5–22,5). **Sin área**; marcado, pendiente |

**Resto de KHP frente a la fase 1.** El efecto de la identidad es el mismo corte analizado con y sin `target_t`. Es **0,000 %** en las 27 réplicas en las que el pico era el mismo.

Los cambios respecto al «nuevo» de la fase 1 vienen de la línea base y de la ventana BP, no de la identidad:

| SEQ | Réplicas | Cambio |
|---|---|---|
| 288 / 309 / 308 / 300 | KHP2 | +0,05 / −0,00; −0,08 / +0,08; +0,39 / −0,00; +0,00 / −0,48 % |
| 292 | KHP025 R2 … KHP5 | −0,9 … +0,5 % |
| 292 | KHP01 R1 | +1,9 % (línea base) |
| 292 | **KHP01 R2** | **+27,9 %** (9,57 → 12,24). Línea base 26,79 → 25,70: el final de la ventana nueva cae en una bajada del Sievers (§2). Con el valor de hoy cambia +1,7 % |

En la 306 (no estaba en la fase 1), frente a hoy: KHP05 R1 +5,2 %, KHP1 R1 +1,2 %, KHP1 R2 −3,9 %, KHP5 R1 −3,7 %. Son los **límites del pico**: entre los límites actuales, el mismo corte da −0,46 / −0,22 / −0,79 / −0,13 %.

## 4. Ventana de bypass (punto 2c)

### 4.1 Definición

**`continuum.bp_window_min = [−1, 9]` min respecto a la inyección, igual para todas, también la última.** El UIB de BP se corta con la misma ventana.

| Límite | Por qué |
|---|---|
| Inicio −1 | Dentro del tramo previo medido (el DOC no sube antes de 0). Deja a la regla de línea base una zona de inicio limpia: el primer 15 % es [−1, 0,5); el pico DOC está a 1,06–1,12 min (FWHM 0,35) |
| Final 9 | La cola vuelve a la base: a 8–10 min queda a ≤ 0,5 % de la altura del pico más alto (292 KHP5: +0,55 sobre 314; 308 LQ4177: +1,5 sobre ~880) |
| Ancho 10 min | Cabe en la cadencia más corta (292: 10,67 min; 300 y 308: 15,67). La ventana siguiente empieza a 9,67 o más |
| Última inyección | No depende de la inyección siguiente ni de `sample_duration_bp`. Antes: 300 MQ3 R1 iba de 0 a 20,03 min y 308 MQ2 R2 de 0 a 16,10. En las dos, la ventana nueva termina antes del tramo inestable (§4.3) |

`window_overlaps_next` avisa si alguna cadencia es más corta que la ventana. En estas secuencias no pasa.

### 4.2 Desglose de los casos de tu tabla

- **inicio** = ventana con el inicio nuevo y el final actual, con el valor de línea base actual;
- **final** = ventana nueva entera con el valor de línea base actual;
- **línea base** = regla de hoy sobre la ventana nueva en lugar del valor actual.

Son pasos encadenados, en % del ppm actual. Columnas `aux` y `nou_valor_baseline_actual` y fila «desglossament ppm».

| SEQ | Caso | Fase 1 (tu tabla) | **1b total** | Inicio | Final | Línea base | Qué pasa |
|---|---|---|---|---|---|---|---|
| 292 | MQ R1 | −10,1 | **−19,7** | −19,8 | +0,0 | +0,1 | Ventana actual desde −2,89 (eje nuevo). Es la primera inyección: entre −2,9 y −1 el Sievers está 1,5 ppb por encima de la base (29,05 frente a 27,5) |
| 292 | MQ2 R1 | −8,4 | **−13,3** | −14,5 | +1,3 | −0,1 | Ventana actual desde −3,44 |
| 292 | MQ R2 | −5,6 | **+5,4** | −10,3 | +0,5 | +15,2 | Línea base 27,10 → 27,00: el final nuevo cae algo más bajo |
| 292 | KHP025 R1 | +11,2 | **−30,4** | −2,7 | +5,2 | −32,9 | Línea base actual 25,69 sale de un bache en −2,9…−1,4; la nueva (26,81) coincide con la mediana previa (26,8) |
| 300 | MQ3 R1 | −21,8 | **−73,2** | +4,1 | −40,2 | −37,2 | Última inyección. La ventana actual acaba en 20,03 y su línea base (143,07) sale de 17,3–20,0, el tramo inestable del final (§4.3). La nueva acaba en 9,0 con base 151,0 |
| 300 | MQ R1 | +8,4 | **−0,7** | −0,5 | −0,6 | +0,4 | |
| 300 | MQ2 R1 | +7,3 | **+7,7** | 0,0 | −2,5 | +10,2 | Línea base 145,99 → 145,01 (zona 12,4–14,5 frente a 7,8–9,0) |
| 308 | MQ3 R2 | +23,8 | **−42,3** | 0,0 | −42,0 | −0,3 | Durante esta inyección el Sievers sube de ~127 a ~430 (§4.3). La ventana actual llega a 13,2 min sobre el escalón; la nueva, a 9,0 |
| 308 | MQ3 R1 | −13,4 | **−41,1** | −37,9 | −0,1 | −3,1 | Primera inyección de la secuencia. La ventana actual empieza en −2,38, en el transitorio de arranque (de 504 a 220 y de vuelta a ~400); la nueva empieza en −0,98 |
| 308 | MQ2 R2 | −3,3 | **−98,7** (86,64 → 1,14) | −9,6 | −21,2 | −67,9 | Última inyección. La ventana actual (hasta 16,1) incluye la caída del Sievers a 15,6 y la regla toma esa zona como base (15,65); la nueva toma la del inicio (419,99) |

La columna «Fase 1» es tu tabla (ventana [−2, inyección siguiente) y valor de línea base de hoy). En 1b cambian la ventana (−1…9) y la regla. Por eso varios casos cambian de signo.

### 4.3 Qué hace la señal del Sievers en la 308 y la 300 (sin corregir)

**308, inicio** (primera inyección MQ3 R1, minutos respecto a esa inyección):

| Minutos | Sievers |
|---|---|
| −12 a −3 | 504 → 452 |
| −2 a −1 | Cae a 220 |
| 0 a 1 | Pico a ~400 |
| +2 a +3 | Baja a ~136 |
| +3 a +15 | Estable en 127–131 |
| +16 a +20 | Sube a ~423 (es MQ3 R2, inyectada en +15,67: su tramo [4, 6) ya está en 427) |
| Desde entonces | 410–420 el resto de la secuencia |

Por eso MQ3 R1/R2 tienen base ~127–131 y el resto ~410–420: **el nivel del Sievers cambia ×3,3 durante la segunda inyección.**

**308, final** (última inyección MQ2 R2):

| Minutos | Sievers |
|---|---|
| Base | 420 |
| +1 | Pico a ~489 |
| +2,5 | 420 de nuevo, estable hasta +9,5 |
| +9,71 | Timeout de 1,22 min |
| +11,5 a +12 | Cae de 423 a 30 |
| Hasta el fin del 2-TOC (+13,5) | 15,6 |

La ventana actual (hasta 16,1 min en su eje) recoge la caída y la regla toma 15,65 como línea base.

**300, final** (última inyección MQ3 R1):

| Minutos | Sievers |
|---|---|
| Hasta +15 | 151 (pico a +1, ~183) |
| +13,4 | Timeout de 1,23 min |
| +16 a +19 | Oscila entre 141 y 168 |

La ventana actual (hasta 20,03) toma su línea base de 17,3–20,0 (143,07).

## 5. Cambios > 1 % por secuencia y causa

Cuento áreas por fracción, área del pico de KHP y ppm. Una fila puede tener varias causas; el número es el de filas con esa causa. Criterios en `classify()` de `_verificacio/continuo_unico_fase1b.py`.

| SEQ | > 1 % | Causas (filas) |
|---|---|---|
| 292 BP | 38 de 136 | ventana BP 38; camino actual desalineado (origen no en la inyección) 38; línea base 21 |
| 300 BP | 25 de 67 | ventana BP 25; desalineado 22; línea base 14; timeout 1 |
| 308 BP | 70 de 172 | ventana BP 70; desalineado 70; línea base 30; timeout 3 |
| 309 | 16 de 39 | ceros de `apply_shift` 7; timeout mal situado 7; bordes de fracción 5; desalineación residual 4; línea base 1 |
| 303 | 96 de 103 | desalineado 17,5 min 96; ceros 43; timeout 43; desalineación residual 38; pico KHP 1 |
| 288 | 82 de 286 | línea base 30; bordes de fracción 30; desalineación residual 21; remuestreo del shift 15; timeout 13; tramo 10; sin Sievers 4 |
| 306 (solo KHP) | 8 de 20 | límites del pico 4; pico KHP 2; **sin explicar 2** |

En la 288, «línea base» son la regla sobre otra ventana (3 réplicas, §2) y el efecto de [−2, 0) en los totales; con el valor de hoy cae a ≤ 1 %.

### 5.1 Las 14 filas sin causa de la fase 1 (punto 2d)

**Remuestreo de `apply_shift` en la 309: descartado.**
- El shift (−2,2697 min) es casi un múltiplo exacto del paso del Sievers (4 s): la parte fraccionaria es de ~0,2 s.
- El corte nuevo remuestreado así no reproduce el actual (columna `aux`).

**Causa real en las 4 de la 309 y las 10 de la 288: dos efectos de muestreo.** Medido fila a fila:
1. **Desalineación residual** entre los dos caminos, de 0,008 a 0,042 min (0,5–2,5 s). El camino actual alinea cortando en la rejilla de 4 s y desplazando; el nuevo usa el retardo del KHP. En una frontera de fracción con pendiente fuerte (p. ej. SB/LMW, de 1 a 43 ppb), 0,025 min × 20–40 ppb = 0,3–1 unidades: el 1–3 % de una fracción de 25–35.
2. **Qué puntos caen dentro de la fracción:** el análisis integra los puntos con `t_ini ≤ t < t_fi`, sin el trapecio de la frontera (tu hallazgo de `hpsec_analyze.py:274`). Con una fase de rejilla distinta, se pierde otro trozo.

**Prueba**, con el mismo valor de línea base, bordes interpolados y el corte nuevo situado donde lo tiene el camino actual (desplazado por la desalineación medida): las diferencias bajan a ≤ 0,24 %. Ejemplos:

| Caso | Análisis | Bordes interpolados | Corte nuevo desplazado |
|---|---|---|---|
| 288 LQ0202 R2 SB | −3,50 % | −1,54 % | −0,02 % |
| 288 LQ0196 R1 SB | −2,64 % | +1,78 % | −0,04 % |
| 309 MQ R2 SB | −3,70 % | −1,48 % | −0,04 % |
| 309 KHP2 R1 BB | −2,56 % | −1,50 % | −0,01 % |

Descarté el recorte a cero del ruido (`max(y, 0)`): en estas fracciones la señal es positiva y sin recorte la diferencia es la misma.

Con el corte de 1b, esas filas llevan ahora la causa «desalineación residual» o «bordes de fracción».
- **288 MQ R1 y MQ3 R1** (total y ppm, +2,0 / −3,2 %): el corte nuevo integra además [−1,94, 0) y hasta la inyección siguiente. Dentro del tramo actual, con el valor de línea base actual, el cambio es −0,003 / −0,03 %.

**Sigue sin explicar:**
- **306 KHP025 R2 y KHP05 R2, ppm** (+3,8 / +3,1 %): ppm del área total de dos réplicas sin pico de KHP o marcadas. La 306 solo se ha desglosado a nivel de área del pico; el total no.

## 6. Tabla

**Fichero:** `_verificacio/continuo_unico_fase1b.csv` (2.331 filas, separador `;`). Lo genera `_verificacio/continuo_unico_fase1b.py`. `*.csv` está en `.gitignore`: la tabla está en disco.

**Columnas:**
- Las 12 de la fase 1. La alternativa ahora es la mediana de [−2, 0): `nou_mediana_tram_previ`.
- Al final, para separar causas:
  - `nou_valor_baseline_actual`: corte nuevo con el valor de línea base de hoy;
  - `aux`: BP = inicio nuevo + final actual; COLUMN = remuestreo del shift actual; área del KHP = sin identidad;
  - `causa`.

**Filas nuevas:**

| Nivel | Fila |
|---|---|
| KHP | máximo dentro de los límites − 254 |
| KHP | área entre los límites actuales |
| KHP | base lineal local (COLUMN) |
| MOSTRA | áreas por fracción con bordes interpolados, y con el nuevo desplazado por la desalineación |
| MOSTRA | total dentro del tramo actual |
| MOSTRA | desglose de ppm en BP |
| MOSTRA | zonas de la regla de línea base |
| MOSTRA | cadencia y solape de la ventana BP |

## 7. Tests (regla 9)

**`test_continu_unic_fase1b`**, sobre copias de las 7 secuencias, analizadas por el camino nuevo:

| Comprobación | Resultado |
|---|---|
| Máximo de la señal **dentro de los límites de integración** de cada KHP válido < 0,2 min de su 254 | ≤ 0,077 min |
| Réplicas cuyo retardo propio se aparta ≥ 0,2 min del de la secuencia: el máximo queda donde dice ese retardo (el pico integrado es el suyo) | 292 KHP5 R2 −0,55 / −0,55; 306 KHP05 R2 −0,22 / −0,22 |
| 303 KHP2 R2: los límites contienen 21,0 y el área está en 4.000–7.000 | 5.422 |
| 303 KHP2 R1 y 306 KHP025 R2 | sin área y marcados |
| BP: ventana −1…9 en todas las inyecciones | ✓ |
| `detect_main_peak` sin `target_t` = igual que antes (sintético) | ✓ |
| 309: el camino actual da las mismas áreas y picos antes y después del camino nuevo | ✓ |

**Camino actual sin cambios:** 0 diferencias en 3.732 valores frente a `f92d495`, en las 7 secuencias (§0).

**Batería completa** (`python test_robustesa_audit.py`, 15/12):
- 48 tests, 0 sin datos, 0 saltados;
- 338 comprobaciones: 337 correctas, 0 fallos, 1 fallo conocido (KHP2 de la 309, 11,48 ppm);
- **Dades3 intacto (0 ficheros cambiados).**

## 8. Pendiente / preguntas

1. **Ventana BP [−1, 9]:** decide Maria. Si se prefiere otra, es un valor de config y la tabla se regenera.
2. **Límites de la 306 KHP05 R2 (11,47–25,74):** muy anchos. El pico es el bueno, pero a 0,5 ppm con señal ruidosa las tangentes se van lejos. Ya está marcada.
3. **`baseline.bp_end_pct`:** la config no se lee (§2).
4. **Tramos de Sievers inestable** al inicio y al final de las secuencias (308, 300): ¿marcarlos? No lo he hecho.
5. `Samples_Index.json` sigue esperando a Maria; no lo he tocado.
