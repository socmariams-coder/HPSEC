# RESPUESTA — Error de importación, y QC de línea base y carbono inorgánico en Verificar con histórico

Fecha: 15/12/2026. Commits: tarea A `f88d82c` (arreglo) y `0c3a59a` (test y CANVIS); tarea B `1ed8faa`.
(Encargo anterior, datos de línea base: `dd30ff7`.)

## 0. Resumen

- **Tarea A.** Arreglado el `import` local de `create_anomaly`. 262, 262B, 282B, 283 y 284_BP se importan (85 inyecciones). Las 48 que ya se importaban dan **exactamente lo mismo**: 1.103 filas × 71 columnas = 78.313 celdas idénticas a las de `dd30ff7`. La 257 falla porque `257_MasterFile.xlsx` es un zip truncado; no lo he tocado.
- **Tarea B.** Recuadro nuevo «Línia base i carboni inorgànic» en Verificar, con resumen y tabla por inyección, y una fila nueva en «Històric QA/QC» (BP y COLUMN separados, regímenes marcados, secuencia abierta resaltada).
  - El cálculo vive en un módulo, `hpsec_qc_linia_base.py`; `qc_linia_base_totes.py` delega en él y su salida no cambia (0 diferencias en 292 y 309, y tablas regeneradas idénticas).
  - Abrir Verificar **no escribe nada y no recalcula la calibración**; el histórico solo se escribe con el botón Verificar.
  - Umbrales en `hpsec_config.json`: la sección nueva `baseline_qc` y la de `baseline_checks`, que deja de estar en `hpsec_config.py` y en `_DEFAULTS` (mismos valores; un solo sitio de lectura).
  - Áreas y ppm de KHP y muestras: **0 diferencias** en 292, 288, 308 y 309 (2.545 valores).
- **Para Maria:** la carga inicial del histórico está hecha **sobre copia** (`_verificacio/QC_LiniaBase_History_carrega_inicial.json`, 53 secuencias). Para ponerla en el REGISTRY real hace falta su permiso (§B3).

## Tarea A — Error de importación

**Arreglo.** `import_sequence` tenía `from hpsec_warnings import create_anomaly` dentro de la rama de error de la reasignación BP (antigua línea 5618). Eso hacía `create_anomaly` local de toda la función; cuando había un fichero ambiguo, el aviso `IMP_AMBIGUOUS_FILE` (línea 5170) la usaba antes de asignarla y saltaba `UnboundLocalError`. He quitado el import local: la función ya se importa al principio del módulo.

**Las 5 secuencias, sobre copias:**

| SEQ | Inyecciones | Ficheros ambiguos | De qué |
|---|---|---|---|
| 262_SEQ | 14 | 1 | DAD de EX6L2502 R1, que aparece dos veces en la secuencia |
| 262B_SEQ | 11 | 1 | DAD de POST_O3 R1 |
| 282B_SEQ | 19 | 33 | sobre todo DAD 1A y UIB de MQ R1/R2 (repetidas); además, un DAD 1A por réplica de FR2591–2595, KHP2 y NaOH |
| 283_SEQ | 20 | 6 | UIB de MQ R1/R2 |
| 284_SEQ_BP | 21 | 6 | UIB de MQ R1, que aparece tres veces |

Los ficheros ambiguos encajan igual de bien con más de una inyección del mismo nombre. Como estaba diseñado, no se asignan y queda el aviso «resol-ho a Importar»; esas inyecciones se quedan sin ese DAD/UIB hasta que Maria resuelva la ambigüedad. 284_BP: KHP2 R1/R2 con el pico de 254 a 1,08 min y 2,01 / 2,02 ppm.

**Cómo compruebo que las 48 no cambian.** He vuelto a ejecutar `qc_linia_base_totes.py` sobre copias de todas las secuencias, con el código del arreglo (un worktree del commit `f88d82c`, con su propia caché), y he comparado sus tablas con las de `dd30ff7`:
- por inyección: 1.103 filas, 71 columnas (líneas base, áreas totales y ppm con las dos reglas, columnas de `baseline_checks`, avisos de hoy, k, deriva, incertidumbre): **78.313 celdas idénticas, 0 diferentes**;
- por secuencia: idéntico salvo el tiempo de ejecución;
- Dades3: 0 ficheros cambiados.

Las tablas `qc_linia_base_*` ya tienen 53 secuencias (1.188 inyecciones). Las cifras del análisis se mueven poco y las conclusiones no cambian (BP con zona final: 321 de 526, r = 1,00; COLUMN r = 0,36; Spearman de la incertidumbre 0,99).

**257 («File is not a zip file»).** El fichero que falla es `257_MasterFile.xlsx` (4,5 MB, modificado el 02/12 a las 23:00). Empieza como un zip normal pero está truncado: tiene 6 cabeceras locales y no tiene directorio central (`PK\x05\x06`), así que se cortó a media escritura. `257_SEQ_v11.xlsx` está bien. No lo he arreglado. Las otras dos no importadas siguen igual: 261D_SEQ_BP (sin hoja 1-HPLC-SEQ) y NaOH_291_SEQ (sin MasterFile).

## Tarea B — QC de línea base y carbono inorgánico en Verificar

### B1. Qué se calcula

**Módulo `hpsec_qc_linia_base.py`** (solo lectura). Es el cálculo de `qc_linia_base_totes.py` trasladado, no duplicado: el script ahora llama a `seq_meta`, `new_path`, `k_meta`, `build_rows`, `fill_k` y `level_jumps`. Con el script refactorizado, 292 y 309 dan las mismas filas que la caché de `dd30ff7` (0 diferencias), y las tablas regeneradas son idénticas byte a byte.

Por inyección:
- base, ruido, rizado y final − base (`baseline_checks`);
- deriva e incertidumbre en ppm eq., con las definiciones del encargo anterior:
  - incertidumbre = |b_regla − b_mediana| × D ÷ k;
  - deriva = en BP, la del corte; en COLUMN, la tuya;
- ppm con la regla de hoy;
- umbral = max(ppm_eq_min; 5 % del ppm). El aviso salta si la incertidumbre **o** la deriva lo superan (avisa, no excluye);
- primera y última inyección, y base ÷ anterior, con salto si queda fuera de [1/1,5; 1,5];
- IC en el tramo previo (mediana de [−2, 0)) y máximo de IC dentro del corte.

Por secuencia:
- mediana y máximo de cada indicador;
- cuántas inyecciones avisan, de cuántas;
- saltos;
- IC y TC (mediana, mínimo y máximo), IC/TC y caudales de ácido, de oxidante y de flush (valor, y si cambian).

**k** es la misma: el área del pico de los KHP válidos del camino nuevo; sin KHP, la recta; sin recta, Δárea ÷ Δppm. Si no hay ninguna referencia, el recuadro lo dice («Sense referència d'àrea per ppm») y no hay indicadores en ppm eq. En la carga inicial les pasa a 4 secuencias: 256B, 261_BP, 261B_BP y 261C_BP.

**Qué datos usa al abrir Verificar:**
- los importados desde el manifiesto (carga diferida en un hilo, sobre una copia propia del diccionario);
- la calibración local ya guardada; no se recalcula. Cuando hay varias condiciones, se usa la misma elección que `calibrate_from_import`: la de más concentración y después más volumen (`pick_calibration`). En la 292, sin esto, las ppm salían ×1,39, porque se cogía el KHP de 0,1 ppm;
- el camino nuevo se analiza para tener k y las ppm (no se guarda nada).

**IC, por nombre de cabecera.** Lee `IC(ppb)`, `TC(ppb)`, `Acid Flow Rate(uL/min)`, `Oxidizer Flow Rate(uL/min)` y `Flush Time (seconds)`, con los nombres en `baseline_qc.ic_columns` del JSON. No hay fallback por posición: si falta una cabecera, el valor queda vacío y se dice cuál falta (lo comprueba el test). Las filas son las mismas que `hpsec_continuum._toc_raw`, para que el eje de tiempo encaje.

**Umbrales (regla 1).** En `hpsec_config.json`:
- `baseline_qc`: BP `{ppm_eq_min 0,1; pct_ppm 5}`, COLUMN `{0,2; 5}`, `salt_nivell_ratio` 1,5, cabeceras del 2-TOC y nombre del histórico;
- `baseline_checks`: los 24 parámetros que antes estaban en `hpsec_config.DEFAULT_CONFIG` y en `hpsec_baseline_checks._DEFAULTS`. Ahora `get_params()` solo lee el JSON; si falta la sección o una clave, da `KeyError` y no hay valores por defecto en el código.
- Los valores son los de antes: el test compara los 24 con la lista anterior. `hpsec_config.json` no tenía esa sección, así que el comportamiento efectivo no cambia.

Para el IC no hay umbral: se muestra el valor.

### B2. Qué se ve en Verificar

**Recuadro «Línia base i carboni inorgànic»**, entre «Rèpliques KHP» y «Procedència de fitxers».
- Una línea de resumen: base, deriva e incertidumbre (mediana / máximo), «avisen N de M injeccions (llindar …)», saltos, IC (mediana y máximo), IC/TC, caudales y k con su origen.
- Una tabla por inyección con estas columnas: #, Mostra, R, Tipus, Base, Soroll, Arrissat, Deriva, Incertesa, Llindar, ppm, Avís, Base ÷ anterior, IC previ, IC màx. tall, Primera/última y Sense indicador.
- Las filas que avisan van en amarillo, con «⚠ deriva», «⚠ incertesa» o los dos. Un salto de nivel se marca en rojo.
- Mientras calcula, pone «Calculant…»; si falla, lo dice y el resto de Verificar sigue funcionando.

**«Històric QA/QC».** Debajo de las dos gráficas del KHP hay un bloque nuevo:
- 2 filas (BP y COLUMN) × 4 gráficas: nivel base, deriva, incertidumbre e IC (mediana por secuencia) frente a la fecha;
- regímenes como líneas verticales;
- la secuencia abierta con un círculo rojo;
- su punto es el que se acaba de calcular, aunque todavía no esté en el histórico.

**Tiempo de apertura.** Abrir la secuencia e ir a Verificar, en GUI offscreen sobre copias:

| SEQ | Antes: la interfaz responde | Ahora: la interfaz responde | Ahora: recuadro lleno | Antes / ahora: sin hilos activos |
|---|---|---|---|---|
| 292_SEQ_CAL_BP | 6,6 s | 6,0 s | 12,5 s | 8,9 / 14,5 s |
| 288_SEQ | 19,3 s | 18,7 s | 33,9 s (con el aviso, ver B5) | 21,4 / 35,9 s |
| 308_SEQ_BP | 0,7 s | 0,9 s | 6,4 s | 2,9 / 8,4 s |
| 309_SEQ | 5,9 s | 7,5 s | 14,9 s | 8,0 / 16,9 s |

«Antes» = el mismo código con el recuadro desactivado. La apertura (la interfaz responde) no cambia más allá de la variación entre ejecuciones: en otras pasadas, 309 dio 7,8 → 6,8 s y 292, 6,6 → 6,0 s. El recuadro se llena entre 5 y 9 s después (15 s en la 288, que carga más datos), en segundo plano.

El cálculo arranca cuando Verificar ya se ha dibujado (un `QTimer`): la primera versión, que arrancaba antes, alargaba la apertura 1–4 s porque competía con la interfaz.

**Capturas y texto exacto** (`_verificacio/captures/`): `verificar_recuadre_<SEQ>.png` y `verificar_historic_<SEQ>.png` para 292 y 309; el texto de cada celda está en `verificar_text_recuadre.json`.

**Lo que se ve (texto exacto de la GUI, copia, abrir sin pulsar nada; 0 ficheros escritos):**

**292_SEQ_CAL_BP.**
- Resumen: «Base 27.2 ppb (mediana; màx. 29.1); deriva 0.030 / 0.591 ppm eq. (mediana / màx.); incertesa 0.040 / 0.501 ppm eq.; avisen 4 de 17 injeccions (llindar max(0.1 ppm eq.; 5 % del ppm)); salts de nivell: 0; IC 0.00 ppb (mediana; màx. 0.00), IC/TC 0.0000; cabals: àcid 5.0, oxidant 2.0, flush 240.0; k = 49.6 àrea/ppm (àrea del pic de 12 KHP vàlids (camí nou, regla d'avui)).»
- Tabla: 17 filas, 4 en amarillo:

  | Inyección | Deriva | Incertidumbre | Umbral | ppm | Aviso |
  |---|---|---|---|---|---|
  | MQ R1 (primera) | 0,150 | 0,300 | 0,100 | 0,213 | incertesa+deriva |
  | KHP01 R2 | 0,130 | 0,261 | 0,100 | 0,305 | incertesa+deriva |
  | MQ2 R2 (tu caso) | 0,250 | 0,501 | 0,100 | 0,380 | incertesa+deriva |
  | MQ3 R1 (última; ver B5) | 0,591 | — | — | — | deriva |

  Las KHP no avisan (por ejemplo, KHP5 R1: 0,070 / 0,086 frente a un umbral de 0,254). IC = 0 en todas.
- Histórico: «53 seqüències (QC_LiniaBase_History_carrega_inicial.json). Punt gran = SEQ oberta (292_SEQ_CAL_BP)»; la 292 marcada en las 4 gráficas de BP.

**309_SEQ.**
- Resumen: «Base 605.0 ppb (mediana; màx. 698.0); deriva 0.226 / 1.733 ppm eq.; incertesa 0.051 / 0.102 ppm eq.; avisen 1 de 5 injeccions (llindar max(0.2 ppm eq.; 5 % del ppm)); salts de nivell: 0; IC 3.89 ppb (mediana; màx. 6.71), IC/TC 0.0056; cabals: àcid 5.0, oxidant 2.0, flush 240.0; k = 1586.4 àrea/ppm (àrea del pic de 2 KHP vàlids).»
- Tabla: 6 filas.
  - Solo avisa MQ R1, la primera: deriva 1,733 > 0,243, en amarillo «deriva». Base 698, ruido 1,48, IC previo 1,30, IC máximo en el corte 1,50.
  - MQ R2: 18,25 ppm, umbral 0,912, sin aviso.
  - KHP2 R1 / R2: 11,40 / 11,49 ppm, deriva 0,100 / 0,226, incertidumbre 0,051, sin aviso. El IC sube a lo largo de la secuencia: 1,3 → 3,1 ppb en el tramo previo.
  - La última fila es la PARADA, sin corte.
- Histórico: la 309 marcada en las 4 gráficas de COLUMN, a la derecha de las dos líneas de régimen.

### B3. El histórico

**Propuesta: un fichero nuevo, `REGISTRY/QC_LiniaBase_History.json`**, no `QC_History.json`:
- `QC_History.json` es un registro por **ejecución de KHP**: lista con `insert(0)` y entradas repetidas por secuencia (37 hoy, la 309 varias veces), con un esquema de RF medido frente a esperado. Meterle la línea base mezclaría dos esquemas en la misma lista, y quien lo lee (`load_qc_history`, el panel) tendría que filtrarlos;
- lo que se pide es **una entrada por secuencia**, que se sustituye al volver a pulsar. El fichero nuevo es `{"version", "entries": {seq: {...}}, "updated"}`, con escritura atómica;
- el nombre está en el JSON (`baseline_qc.history_filename`).

**Quién escribe.** Solo el botón Verificar: al terminar la calibración que lanza el botón, el hilo del recuadre escribe la entrada (`register=True`). Abrir Verificar la calcula con `register=False`. El test lo comprueba sobre copia: abrir y recorrer pestañas no crea el fichero, y el botón crea la entrada de la 309 con `origen = "Verificar"`.

**Carga inicial.** `_verificacio/qc_linia_base_historic_inicial.py` genera, sobre copia, `_verificacio/QC_LiniaBase_History_carrega_inicial.json`: 53 secuencias, desde la caché de `qc_linia_base_totes.py` más el IC del 2-TOC (lectura). Dades3: 0 ficheros cambiados.

**Pregunta para Maria:** ¿copio `_verificacio/QC_LiniaBase_History_carrega_inicial.json` al REGISTRY real como `QC_LiniaBase_History.json`? Es el único fichero que se tocaría. Hasta entonces, el histórico de Verificar muestra solo la secuencia abierta (y lo que vaya añadiendo el botón); los tests y las capturas leen la copia.

**Con la carga inicial y los umbrales de Maria** (dos indicadores) avisan 340 de 1.183 inyecciones:

| Grupo | SEQ | Inyecciones | Avisan |
|---|---|---|---|
| BP, antes del primer régimen | 13 | 344 | 43 |
| BP, REG_20260129 | 4 | 104 | 9 |
| BP, REG_20260514 | 5 | 83 | 13 |
| COLUMN, antes del primer régimen | 21 | 465 | 216 |
| COLUMN, REG_20260129 | 6 | 129 | 36 |
| COLUMN, REG_20260514 | 4 | 58 | 23 |

- **BP:** 65 de 531 (12 %), 52 por incertidumbre y 39 por deriva.
- **COLUMN:** 275 de 652 (42 %), 168 por incertidumbre y 197 por deriva. La deriva en COLUMN (final − base sobre ~80 min, con 1 ppb ≈ 0,25 ppm) es lo que más marca. Lo digo porque con estos umbrales el aviso en COLUMN sale en casi la mitad de las inyecciones; el umbral es decisión de Maria.

### Carbono inorgánico en todas las secuencias (`_verificacio/ic_totes.csv`)

53 secuencias, lectura del 2-TOC por cabecera.
- **El IC es 0 en casi todas** (mediana 0 en 49 de 53), con picos aislados en algunas: 273_BP 0,78; 278 0,77; 282 1,02; 304_BP 7,8; 307_BP 8,4; 308_BP 6,7 ppb.
- **Distinto de 0 de forma continua** solo en cuatro:
  - 206 (enero de 2024): 8,4 ppb de mediana, IC/TC 6,8 %;
  - 305_CAL (julio de 2026): 3,4 ppb, con TC 876;
  - 306_CAL (julio de 2026): 24,9 ppb, con TC 1.840, IC/TC 1,3 %;
  - 309 (noviembre de 2026): 3,9 ppb de mediana, de 0,49 a 6,71, IC/TC 0,56 %.
  En las primeras filas de la 309 coincide con lo que mediste (0,5–1,6).
- **No sigue el cambio de régimen del 14/05/2026:** 299_BP, 300_BP y 303 (ya en el régimen nuevo) tienen IC = 0. En COLUMN reaparece en julio (305/306) y en la 309.
- 298 tiene un máximo de 20.500 ppb en una sola fila (mediana 0): es un valor aislado del Sievers.
- **Los caudales no cambian nunca:** ácido 5 µL/min, oxidante 2 µL/min y flush 240 s en las 53 secuencias.

### B5. Entregables

**1. `_verificacio/qc_verificar_abans_despres.csv`** (detalle en `qc_verificar_diferencias.csv`):

| SEQ | Valores comparados (Verificar vs tabla) | Iguales | Filas solo en un lado | Ficheros escritos al abrir y recorrer (antes / ahora) | Áreas y ppm: valores / diferentes |
|---|---|---|---|---|---|
| 292_SEQ_CAL_BP | 208 | 208 | 2 (MQ3) | 0 / 0 | 436 / 0 |
| 288_SEQ | 0 | — | 42 | 0 / 0 | 1.291 / 0 |
| 308_SEQ_BP | 312 | 312 | 0 | 0 / 0 | 653 / 0 |
| 309_SEQ | 78 | 78 | 0 | 0 / 0 | 165 / 0 |

Los campos comparados por inyección son: base, ruido, rizado, deriva, incertidumbre, ppm, umbral, aviso, salto, base ÷ anterior, primera, última y k.

**Las dos excepciones; ninguna es un valor distinto:**
- **292, MQ3.** El manifiesto guardado en `CHECK` es de una importación antigua y trata MQ3 como muestra (R1, con corte y ppm). La reimportación de hoy, que es la que usa la tabla, la trata como PARADA. Verificar enseña 17 inyecciones y 4 avisos; la tabla tiene 16 y 3. El cuarto aviso es MQ3, con deriva 0,59 ppm eq. En las otras 16 filas, todos los valores son iguales.
- **288.** Con la carga desde el manifiesto, la hoja 1-HPLC-SEQ de la 288 trae el primer bloque de columnas vacío (`Injection Acquired Date` es NaN; los datos están en `Injection Acquired Date.1`). Por eso el continuo no sitúa ninguna inyección (`bp_alignment.per_injection` vacío). Está en los datos que Verificar carga del manifiesto, no en el cálculo nuevo. La reimportación sí las sitúa: la tabla tiene sus 42 inyecciones. El recuadro no inventa nada y lo dice: «Les dades carregades no situen cap injecció al continu (…). Reimportar la SEQ ho refà.» No he tocado la carga del manifiesto, porque afecta a ficheros reales: **lo decide Maria** (reimportar la 288, o que mire yo la lectura de ese formato de hoja).

**Áreas y ppm** (`qc_verificar_arees.py`). Import, calibración, análisis y cuantificación sobre copias, con el código de antes de la tarea B (worktree en `f88d82c`) y el de ahora. JSON en `_verificacio/qc_verificar_arees_{abans,despres}.json`:

| SEQ | Réplicas | Valores (áreas DOC por fracción, pico, posiciones 254, ppm, ppm por fracción, KHP) | Diferentes |
|---|---|---|---|
| 292_SEQ_CAL_BP | 16 | 436 | 0 |
| 288_SEQ | 42 | 1.291 | 0 |
| 308_SEQ_BP | 24 | 653 | 0 |
| 309_SEQ | 5 | 165 | 0 |

**2. `_verificacio/ic_totes.csv`:** ver el apartado anterior.

**3. Capturas:** B2.

**4. Tests con datos reales**, en `test_robustesa_audit.py`:
- `test_import_fitxers_ambigus` (A): ningún import local, verificado con AST; 262 y 284_BP se importan con un aviso por fichero ambiguo; posición del 254 y ppm del KHP2 de 284_BP.
- `test_qc_linia_base_verificar` (B):
  - `baseline_checks` solo en el JSON y con los valores de antes;
  - umbrales de `baseline_qc`;
  - columnas del 2-TOC por nombre: reordenadas dan el mismo IC; con la cabecera cambiada no hay IC y se dice;
  - 309: Verificar = tabla en todos los valores, incluidos los ppm del KHP;
  - GUI real sobre copia de la 309: el recuadro con 6 filas, abrir y recorrer las pestañas no escribe nada, y el histórico solo aparece después del botón.

**Batería completa:** 51 tests, 359 comprobaciones; 358 correctas, 0 fallos, 1 fallo conocido (309 KHP2, 11,48 ppm con la recta del régimen inicial). Dades3 intacto (0 ficheros cambiados).

## Pendiente

- **Maria:** permiso para copiar la carga inicial al REGISTRY real (solo `QC_LiniaBase_History.json`).
- **Maria:** umbrales definitivos. Con los provisionales, COLUMN avisa en el 42 % (sobre todo por deriva).
- **Maria:** resolver los ficheros ambiguos de 262, 262B, 282B, 283 y 284_BP en Importar.
- 257: MasterFile truncado (regenerarlo desde los datos originales es decisión de Maria; no lo he tocado).
- 292: el manifiesto guardado es de una importación antigua (MQ3 como muestra). Al reimportar, Verificar mostrará lo mismo que la tabla.
- Fase 2: regla de línea base y ventana de BP (no tocadas). Informe HTML: después.
- `Samples_Index.json`: sin tocar.


**Actualización 15/12:** con permiso de Maria, la carga inicial (53 secuencias) está ya en `REGISTRY/QC_LiniaBase_History.json` (copia idéntica; ningún otro fichero de Dades3 cambiado). Deja de estar pendiente.
