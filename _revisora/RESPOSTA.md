# RESPOSTA — cierre de la regla 3

Fecha: 14/12/2026. Encargo: `ENCARGO_ACTUAL.md` del 14/12, 11:00.
Commit: `COMMIT_PENDIENTE` (rama `audit-robustesa`, subido a GitHub).

## 1. Forma de trabajo y reglas

- `CLAUDE.md`: las reglas 2 y 6 tienen ahora el texto literal del encargo; están añadidas la regla 11, la nota sobre las reglas 1 y 9, y la línea sobre `_revisora/ENCARGO_ACTUAL.md` → `_revisora/RESPOSTA.md`.
- `AUDITORIA_REGLES.md`:
  - **Regla 3:** pasa a «Sí», con dos excepciones pendientes (punto 5).
  - **Regla 6:** pasa a «Parcial», con el test pedido. La réplica «outlier» por RSD > 25 % (`hpsec_calibrate.py:5316`) sigue siendo BLOCKER, y por eso no queda en «Sí».
  - **Regla 2:** lleva el texto nuevo y sigue en «No», porque el HTML no se regenera en ninguna etapa.
  - **Sección «Fuentes» nueva:** cita los tres informes de `revisio_2026-12-11/` y en qué hallazgos se usa cada uno.
  - **Recuento de tests:** actualizado también en «Key commands» de `CLAUDE.md`.
- En `_revisora/` solo he escrito este fichero.

## 2. Cabos sueltos del código

1. **Export a la carpeta de la secuencia.**
   - `_on_finished` y `_write_review_result` (`gui/widgets/export_panel.py`) reciben ahora la carpeta y los datos del worker que termina, no `_current_seq_path`.
   - Los gráficos de Analitzar (`CHECK/plots`) solo se guardan si ese panel muestra la misma secuencia. Si no, serían los gráficos de otra secuencia en la carpeta correcta.
   - `reset()` vacía `_current_seq_path`.
   - **Test:** `test_regla3_export_carpeta_del_worker`. Se puebla el panel con B (copia de la 288) y se lanza el export de A (otra copia de la 288): se escriben 28 ficheros en A y 0 en B, incluidos `review_result.json` y `RESULTATS/datapackage.json`.
2. **Quantificar se vacía.**
   - `QuantifyPanel.reset()` es nuevo: vacía la tabla, el detalle y los gráficos, y muestra el estado vacío.
   - `_reset_all_panels` lo llama.
   - **Test:** `test_regla3_quantificar_es_buida`. Se abre la 288 (22 filas) y después la 309 sin análisis: 0 filas y estado vacío.

3. **«Processar tot», fallo intermitente encontrado al pasar la batería (no estaba en el encargo).**
   - **Causa:** al mostrarse, Verificar carga la calibración del histórico y emite `calibration_completed` sin haberse ejecutado. «Processar tot» lo tomaba por la etapa terminada y avanzaba mientras la calibración real seguía en marcha, así que corrían dos cadenas a la vez.
   - **Síntoma:** más o menos una de cada dos ejecuciones se paraba en Analitzar.
   - **Corrección:** «Processar tot» solo acepta la finalización de la etapa que él mismo ha lanzado (`_process_all_expect`, `gui/widgets/process_wizard_panel.py`).
   - **Comprobación:** 3 de 3 ejecuciones completas en la 309.
   - **Queda abierto:** que Verificar marque la etapa como hecha con una calibración del histórico al mostrarse es un comportamiento de carga y no escribe nada. Lo dejo anotado para el rediseño de estados.

## 3. `REGISTRY` real: propuesta para `Samples_Index.json` (NO aplicada)

**Estado actual.** El fichero es idéntico a `Samples_Index.json.bak_20261211_incident_regla3`. La aparición KHP2 / 309_SEQ está así:
```
"seq_path": "C:\\Users\\maria\\AppData\\Local\\Temp\\hpsec_test_gfuoz6kg\\309_SEQ"
"date_processed": "2026-12-11T11:52:07.851116"
raíz "updated": "2026-12-11T11:52:07.851116"
```
**Cambio propuesto.** Solo tres campos, con escritura atómica y copia previa `Samples_Index.json.bak_20261214_antes_fix_309`:
```
samples.KHP2.appearances[seq_name == "309_SEQ"].seq_path       = "C:/Users/maria/Proyectos/Dades3\\309_SEQ"
samples.KHP2.appearances[seq_name == "309_SEQ"].date_processed = "2026-12-10T09:11:20.006539"
updated (raíz)                                                 = "2026-12-10T09:21:56.314611"
```
El resto de la aparición (áreas, ppm) no cambia.

**`KHP_History.json`.** La entrada de la 309 tiene los datos correctos, pero el `cal_id` y el `date_processed` son del 04/12 y no `CAL_20261210_091238`. Queda anotado y no lo toco.

**Pregunta para Maria:** ¿aplico este cambio en `Dades3/REGISTRY/Samples_Index.json`?

## 4. Entregables

1. **Tabla antes/después:** `_verificacio/regla3_abans_despres.csv` (separador `;`).
   - **Cómo se hizo:** se compara 038dacc con el código actual, sobre copias de la 309 y la 288 sin `CHECK`. Pipeline por funciones: importar → verificar → analizar → cuantificar.
   - **Resultado: 0 diferencias numéricas.** Lo comparado es:
     - 585 áreas por fracción (65 en la 309, 520 en la 288), de cada muestra y réplica;
     - el ppm y la réplica DOC seleccionada de cada muestra;
     - el KHP: área y t de retención (309: 3340,19 / 24,2; 288: 598,16 / 20,93);
     - el retardo usado para cortar el DOC (309: 43,637 min; 288: 5,066 min);
     - el shift del KHP aplicado (309: −2,269 min; 288: −0,029 min).
   - **Ficheros escritos por etapa al llamar a la función:**
     - **Antes:** Importar escribía el MasterFile; Verificar escribía `KHP_History` en las dos secuencias, más `QC_History` en la 309; Analitzar escribía `Samples_Index`.
     - **Ahora:** ninguna de las tres funciones escribe en el MasterFile ni en `REGISTRY`, y lo escrito en `CHECK/data` no cambia. Estos registros los escribe el botón de la etapa.
   - **Interfaz:**
     - **Clics para procesar la secuencia entera:** antes 3 («Següent» ×3; Importar se ejecutaba al abrir y el export iba solo). Ahora 1 («Processar tot») o 4 («Executar» en cada etapa).
     - **Ficheros escritos solo con abrir y recorrer las pestañas:** antes 15 en la 309 y 32 en la 288; ahora 0 en las dos.
2. **Recuento de tests** (`python test_robustesa_audit.py`, 14/12):
   - **Última ejecución completa:** 45 tests ejecutados, 0 sin datos, 0 saltados, 266 comprobaciones; 265 pasan, 0 fallan y 1 es fallo conocido (KHP2 de la 309: 11,48 ppm con la recta del régimen inicial). Dades3 queda intacto (0 ficheros cambiados).
   - **Ejecución anterior, ya con la corrección de «Processar tot»:** 262 pasan y fallan 3. Son las tres comprobaciones de `test_regla3_processar_tot_igual_que_etapes`: «Processar tot» se paró después de Verificar, con estados `ok, ok, pending, pending, pending`.
   - **Por separado:** el mismo test pasa 4 de 4 veces, y la batería siguiente pasó entera.
   - **Conclusión:** queda una carrera intermitente que solo aparece en la batería larga. No la he cerrado; está en «Pendiente».
3. **Pendiente:**
   - La sensibilidad UIB todavía se escribe en `0-INFO!B5` desde el lote del Dashboard (`dashboard_panel.py:117`) y desde el diálogo de Importar.
   - Calibrar y analizar todavía escriben `CHECK/data` cuando se llaman desde un script.
   - El cambio de `Samples_Index.json` del punto 3 espera permiso.
   - El `cal_id` de la 309 en `KHP_History.json` queda anotado y no se toca.
   - La réplica «outlier» por RSD > 25 % sigue como BLOCKER (regla 6).
   - **«Processar tot» intermitente.** Ha fallado 1 vez en 3 baterías completas desde la corrección, y en ningún caso ejecutado por separado. Para localizarlo he dejado un `logger.info` por etapa terminada en `_process_all_step_done`. Mi hipótesis, sin comprobar: es el mismo origen de antes, la carga del histórico en Verificar emitiendo «etapa terminada».
4. **`CANVIS.md`:** entrada «2026-12-14 (1)».

Nada de este encargo contradice una regla.
