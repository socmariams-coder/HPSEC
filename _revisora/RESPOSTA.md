# RESPUESTA — Histórico de línea base en el REGISTRY, y la 288

Fecha: 16/12/2026. Commits: tarea A `86b4380`; tarea B `4c15087` (arreglo, test, CANVIS y tablas).
(Encargo anterior: `1ed8faa`, respuesta `ed6db5a`.)

## 0. Resumen

- **Tarea A.** Hecha con el permiso de Maria: `Dades3/REGISTRY/QC_LiniaBase_History.json` no existía; ahora es una copia byte a byte de la carga inicial (53 secuencias). Ningún otro fichero de `REGISTRY` ni de `Dades3` ha cambiado. `load_history` lo lee con 53 entradas.
- **Tarea B.** **Era un error de lectura del código, no del fichero.** Afecta a 287_BP, 288 y 291. Arreglado sin tocar el MasterFile y **sin reimportar la 288**. Áreas, ppm y KHP: 0 diferencias.

## B1. Causa (solo lectura)

- **La hoja `1-HPLC-SEQ` de la 288** tiene la cabecera A-F repetida en G-L. A-F están vacías (0 valores) y los datos están en G-L (42 filas). pandas renombra la cabecera repetida como `….1`, y de ahí salen `Injection Acquired Date` (vacía) e `Injection Acquired Date.1` (con datos). Es un bloque de cabeceras duplicado con el primero vacío, no dos bloques de datos. La copia de seguridad del 14/07 ya era así.
- **La reimportación sí las sitúa** porque `llegir_masterfile_nou` pasa la hoja por `_autofix_shifted_columns`, que usa las `.1` cuando las originales están vacías. **La carga desde el manifiesto (`ensure_data_loaded`) leía la hoja en crudo**: sin fechas, el continuo no situaba ninguna inyección.
- **Mismo patrón en Dades3** (`_verificacio/seq288_patro_full.csv`, 65 carpetas): **287_SEQ_BP, 288_SEQ y 291_SEQ**, sin contar sus copias de seguridad. Las tres abrían Verificar sin inyecciones en el recuadro (0/42, 0/42, 0/19). Aparte, la 257 tiene el MasterFile truncado (ya conocido).
- **Qué más fallaba para esas tres:**
  - `read_master_acquisition_start` devolvía None, así que la fecha de la secuencia salía del manifiesto. Coincide con la del instrumento (29/01, 02/02, 17/02), así que no había cambio de régimen ni de calibración.
  - El inventario del dashboard sin manifiesto (`_read_inventory_from_masterfile`) no encontraba nombres; con manifiesto no se usa.
  - El continuo de Verificar quedaba vacío.

## B2. Arreglo

Las tres lecturas pasan ahora por `_autofix_shifted_columns`, igual que la reimportación: `ensure_data_loaded`, `read_master_acquisition_start` y `_read_inventory_from_masterfile`. Además, `if not df` pasa a ser `is None`.

**Antes/después** (`_verificacio/seq288_abans_despres.csv`, local; los JSON están en el commit). Las 49 secuencias con manifiesto se cargaron desde el manifiesto sobre copias, con el código de `86b4380` y con el nuevo:

| SEQ | Inyecciones situadas, antes → después | Fecha instrumento | Posiciones | Valores (áreas DOC, pico, ppm, ppm por fracción, KHP) | Diferentes |
|---|---|---|---|---|---|
| 287_SEQ_BP | 0 → 42 | None → 2026-01-29 | = reimportación | 1.143 | 0 |
| 288_SEQ | 0 → 42 | None → 2026-02-02 | = reimportación | 1.295 | 0 |
| 291_SEQ | 0 → 19 | None → 2026-02-17 | = reimportación | 501 | 0 |
| Las otras 46 | idénticas | idénticas | idénticas | — | — |

Dades3: 0 ficheros cambiados en las dos ejecuciones.

## B3. Reimportar la 288

**No hace falta y no lo he hecho.** Con B2, Verificar la carga desde el manifiesto con sus 42 inyecciones, en las mismas posiciones que la reimportación. `288_SEQ/CHECK/data`, el análisis y el informe siguen como estaban; no queda nada desfasado.

## B4. La 292

**No le afecta.** Su hoja está bien y sus 17 posiciones son idénticas antes y después. La diferencia de MQ3 (manifiesto de una importación antigua) sigue como se describió.

## Tests

- **Nuevo: `test_hplc_seq_desplacat_des_del_manifest`**, sobre copias de 287_BP (BP) y 291 (COLUMN):
  - todas las inyecciones situadas desde el manifiesto, en las mismas posiciones que la reimportación;
  - fecha del instrumento leída;
  - KHP2: 254, DOC y área iguales a los valores de referencia.
- **Ajustado: `test_qc_linia_base_verificar`, parte GUI.** Suponía que el REGISTRY no tenía histórico; desde la tarea A tiene 53 entradas. Ahora comprueba que abrir no escribe nada (tampoco el histórico) y que el botón solo sustituye la entrada de la 309: las otras 52, idénticas.
- **Batería completa:** 52 tests, 367 comprobaciones; 364 correctas, 1 fallo conocido (309 KHP2) y 2 fallos, que eran los de ese supuesto antiguo y ahora pasan (test repetido: 8/8). Dades3 intacto.

## Pendiente (de Maria, sin cambios)

- Umbrales definitivos (y si COLUMN necesita aviso).
- Ficheros ambiguos de 262, 262B, 282B, 283 y 284_BP, que se resuelven en Importar.
- 257: MasterFile truncado.
- 292: reimportarla o no.
- `Samples_Index.json`: sin tocar.
