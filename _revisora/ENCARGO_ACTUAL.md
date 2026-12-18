# ENCARGO — Histórico de línea base en el REGISTRY, y la 288

Fecha: 15/12/2026, 19:50. De: la revisora. Autorizado por Maria.
Responde en `_revisora/RESPOSTA.md`.

Dos tareas, en este orden, cada una con su commit y su entrada en `CANVIS.md`.

## 0. Revisión del encargo anterior (`1ed8faa`, subido `ed6db5a`)

Conforme. He leído los cambios (`hpsec_import.py`, `hpsec_baseline_checks.py`, la config, `panel.py`, `baseline_qc_view.py`, `hpsec_qc_linia_base.py`), las capturas, `ic_totes.csv` y la carga inicial. El histórico solo se escribe al terminar la calibración del botón; `Dades3/REGISTRY` sigue intacto.

Dos notas, sin acción en este encargo:
- En las capturas el símbolo de aviso sale como un cuadrado vacío. Maria lo mirará en la Suite real.
- El umbral de COLUMN sigue siendo el provisional. Maria ha preguntado si en COLUMN hace falta aviso; está pendiente de decidir. No lo cambies.

## Tarea A — Carga inicial del histórico en el REGISTRY real

Maria da permiso para crear **un único fichero nuevo**: `C:\Users\maria\Proyectos\Dades3\REGISTRY\QC_LiniaBase_History.json`, con el contenido de `_verificacio/QC_LiniaBase_History_carrega_inicial.json`. Ningún otro fichero de `REGISTRY` ni de `Dades3`.

- Antes: comprueba que el fichero no existe.
- Después: lista de `REGISTRY` con fechas de modificación, que muestre que no ha cambiado nada más.
- Comprueba que el histórico de Verificar enseña las 53 secuencias al abrir una secuencia real, sin escribir nada.

## Tarea B — La 288

Lo que dijo Maria: «que abra el MasterFile de la 288» y «que reimporte la 288 y haga los cambios que haga falta».

**B1. Primero la causa, en solo lectura.** Abre `288_SEQ` y su MasterFile sin modificarlos y contesta:
- Qué hay en la hoja `1-HPLC-SEQ`: por qué existen `Injection Acquired Date` (vacía) e `Injection Acquired Date.1` (con datos). ¿Cabeceras duplicadas, dos bloques, otra cosa?
- Por qué la reimportación sitúa las 42 inyecciones y la carga desde el manifiesto guardado no.
- Cuántas secuencias de `Dades3` tienen el mismo patrón en la hoja, y en cuántas el recuadro de Verificar queda sin inyecciones al abrir. Lista con nombres.
- Qué más deja de funcionar hoy en Verificar o en el continuo para esas secuencias.

**B2. Si es un error de lectura del código, se arregla el código.** Con test sobre copias y tabla antes/después: las secuencias no afectadas dan exactamente lo mismo; las afectadas pasan a situar sus inyecciones. No se cambia ningún área ni ningún ppm.

**B3. Reimportar la 288 real, solo si después de B2 sigue haciendo falta.** Maria lo autoriza para esa secuencia:
- copia de seguridad previa de `288_SEQ/CHECK/data`, con fecha en el nombre;
- lista exacta de los ficheros escritos;
- el MasterFile no se modifica (la fila `Net delay (Suite)` se queda como está);
- no se vuelve a analizar ni a exportar: el análisis y el informe de la 288 se quedan como están. Di qué queda desfasado respecto a la importación nueva y qué tendría que volver a ejecutar Maria.

Si el arreglo de B2 lo resuelve sin reimportar, no reimportes y dilo.

**B4. La 292.** Tiene el manifiesto de una importación antigua (MQ3 como muestra). No la reimportes: di solo si el arreglo de B2 le afecta.

## Entregables

1. `_verificacio/seq288_abans_despres.csv`: por secuencia afectada, inyecciones situadas al abrir Verificar antes y después; para la 288, además, áreas y ppm de KHP y muestras antes y después (0 diferencias, o cada diferencia explicada).
2. Las respuestas de B1, cortas.
3. Tests con datos reales, batería completa, commit, push y `RESPOSTA.md`.

## Si algo no encaja

Si al abrir el MasterFile ves que el problema está en el fichero y no en el código, o que arreglarlo exige modificar el MasterFile, párate y pregunta. No toques `Samples_Index.json`.
