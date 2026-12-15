# Plan: continuo único encajado por KHP (10/12/2026)

**Estado (15/12/2026): FASE 1 y 1b HECHAS — camino nuevo en paralelo + tabla. No sustituye nada.**
Pendiente: que Maria decida, con la tabla delante, si se sustituye (fase 2).

**La línea base sale del alcance de este plan (decisión de Maria, 15/12).** El camino
nuevo usa la regla de hoy (`get_baseline_value` sobre el corte); la mediana del tramo
previo [−2, 0) queda solo como columna alternativa de la tabla. Se decidirá aparte.

Fase 1b (encargo del 15/12, 12:00): `continuum.baseline_rule = regla_actual`; el área del
KHP se integra en el pico DOC que cae sobre el 254 identificado (`detect_main_peak` con
`target_t`, por defecto sin cambios); sin pico de KHP no hay área (marcado, decide Maria);
BP con ventana fija `continuum.bp_window_min` para todas las inyecciones. Tabla:
`_verificacio/continuo_unico_fase1b.py` → `.csv`. Test: `test_continu_unic_fase1b`.

- Código: `hpsec_continuum.py` (identidad del KHP al 254, retardo DOC/UIB por secuencia,
  corte desde el continuo, copia de `imported` con las trazas nuevas). Umbrales en
  `hpsec_config.json`, sección `continuum`; tramo previo y su mediana = `baseline_checks`.
- Comparación: `_verificacio/continuo_unico_fase1.py` → `_verificacio/continuo_unico_fase1.csv`
  (292, 300, 308, 309, 303, 288; la 306 solo en la localización de los KHP).
- Test: `test_continu_unic_fase1`.
- Resultado y casos > 1 %: `_revisora/RESPOSTA.md` (15/12).

Decisiones tomadas en la fase 1 (para revisar):
- Pico de 254 del KHP: máximo local más alto dentro de la ventana de retención con FWHM
  máxima; nunca el máximo de la traza.
- Pico DOC: ventana de ±2 min alrededor de (pico 254 + retardo de referencia del
  0-INFO/horas). Medido: el retardo KHP queda a −0,49…+0,99 min del de horas en las 7
  secuencias. Pico UIB: ±1 min alrededor del esperado por el origen del CSV.
  Si el máximo toca el borde de la ventana, no mide.
- ~~Línea base del corte nuevo: mediana del tramo previo [−2, 0)~~ → fuera de alcance
  (fase 1b): regla de hoy; la mediana es la columna alternativa.

Sustituye el recorte por ventanas con delay supuesto + correcciones posteriores.

## Diseño

1. **Continuo en hora real** (por secuencia):
   - 254 nm: cada inyección en `t_inj + t_rel`. La hora de inyección sale de 1-HPLC-SEQ y el tiempo relativo del Export3d/DAD.
   - UIB: `t_inj + t_rel` desde su CSV. Su origen (0 o −3,64) da igual, porque lo absorbe el paso 2.
   - DOC directo: la hora del Sievers (2-TOC).
2. **Encaje una vez por secuencia, medido con el KHP frente al 254.**
   - DOC: `Δ_DOC` = mediana de los KHP de (pico TOC − pico 254), en reloj. Incluye el desfase de relojes HPLC/TOC.
   - UIB: `Δ_UIB`, igual.
   - Réplicas a más de 0,3 min de la mediana: aviso.
   - Sin KHP válido: delay por horas (0-INFO B12, o horas + flush) y marca «alineación no medida».
   - Si el KHP mide un delay lejos del de horas (más de, por ejemplo, 2 min), aviso, pero manda el KHP.
3. **Cortar** cada inyección del continuo ya encajado (`t − Δ`), con el **minuto 0 en la inyección** para las tres señales. Igual en COLUMN y BP.
   - Cada inyección se corta desde su inicio hasta el de la siguiente. **BP (fase 1b):**
     ventana fija `continuum.bp_window_min` = [−1, 9] min respecto a la inyección, igual para
     todas, también la última (ver RESPOSTA 15/12, fase 1b).
   - *(Línea base: fuera de alcance desde la fase 1b; lo que sigue queda como referencia.)*
     **Tramo previo de línea base: de −2 a 0 min exactos, igual en COLUMN y BP** (medido en la 303, 306, 309, 292, 300 y 308; ver `_verificacio/linia_base.csv`). Nunca pasa de 0: en BP el DOC ya sube entre 0 y 0,4 min (+10 a +18 ppb en la 300 y la 308). Solo sirve para la línea base; **la integración del pico puede empezar en 0**.
   - Los blancos llevan, junto al área, el **rizado de la línea base** (p95−p5 del tramo previo): en BP es de 1–5 ppb en la 300 y de 2–19 en la 308, entre el 3 y el 10 % del pico de un blanco.
   - Los límites de integración siguen saliendo de `find_peak_boundaries`.
4. **Nada se escribe en el MasterFile.** El delay es un resultado del import, guardado en el manifest y en `provenance`.

## Qué sustituye y qué se elimina (tras validar)

| Hoy | Después |
|---|---|
| 4-TOC_CALC: `compute_toc_calc`, `_save_toc_calc_to_masterfile`, `_toc_calc_has_minute_precision` y la regeneración que escribe en el MasterFile | Eliminado. Las filas de cada inyección salen del corte del paso 3 |
| `hpsec_delay`: `_assign_toc_rows`, `update_masterfile_delay`, `estimate_delay_impact` y la fila `Net delay (Suite)` | Eliminado. `read_current_delay` solo queda como respaldo «por horas» e ignora la fila Suite. `restore_original_delay` solo para reparar ficheros |
| `toc_pre_margin_min` (1,5) y el doble origen de tiempo (17,9 / 45,9) | Eliminados: un solo origen, la inyección |
| BP: `reassign_bp_by_dad254`, `_relocate_bp_windows` y el delay por inyección (`delay_real` interpolado) | Eliminados |
| `build_bp_continuous_dad254` | Pasa a ser el constructor del continuo, para COLUMN y BP. Ya monta el 254, la UIB y el DOC en reloj |
| `measure_doc_delay`, `measure_uib_offset` | Se quedan: son el paso 2 |
| Calibrate: `shift_direct`, `shift_uib`, `is_delay_implausible`. Analyze: `apply_shift` (remuestrea, área total +0,3…0,8 %) | Eliminados: las señales llegan alineadas |
| `bp_time_offsets`, `doc_display_shift`, `t_offset_*` | Eliminados: el eje ya es el del 254 |
| Verificar: «Corregir delay», slider de delay, botón de reimportar | Sustituidos por una vista de solo lectura: Δ medido, KHP usados, réplicas marcadas y comparación con el delay por horas |

Se mantiene `hpsec_retention`, la deriva de retención entre secuencias anclada al A254 del KHP: es otro problema y opera después, sobre el eje ya alineado.

## Cómo se compara antes de sustituir

- Un camino nuevo al lado del actual: `build_injections_from_continuum(imported)` genera `direct`/`uib` por réplica en una clave paralela. El camino actual no cambia.
- Un script de comparación, sobre copias (`_SandboxSeq`), en la **292, la 300, la 308 y la 309**. Por réplica:
  - áreas del pico DOC y de la UIB (`peak_info.area`, fracciones `areas`/`areas_uib`);
  - posición del pico DOC y del pico UIB respecto al 254;
  - en la 309, además, los ppm de los tests de referencia (regla 8).
- Criterios de aceptación:
  - En el camino nuevo, los picos DOC y UIB de los KHP quedan a menos de 0,2 min del 254, salvo las réplicas ya marcadas, como KHP5 R2 de la 292.
  - Áreas de los KHP: diferencia de cada réplica explicada. Esperado: menos del 1 % donde la ventana actual ya contenía el pico; más en blancos y en KHP bajos (292 KHP01 R2 y KHP025 R1).
  - Los tests de referencia de la 309 siguen pasando.
  - Ninguna escritura en `Dades3`: lo vigila la guarda de mtimes.
- Con la tabla en la mano, la usuaria decide si se sustituye. Si se sustituye:
  - se apunta el camino nuevo;
  - se borra lo de la tabla de arriba;
  - **después** se rehacen las calibraciones por régimen, porque las áreas de los KHP pueden cambiar. La 292 es el origen de la calibración activa de bypass.

## Comprobaciones de línea base (ya implementadas, solo aviso)

`hpsec_baseline_checks.py`, umbrales en la config `baseline_checks`: (1) blancos, tramo seguido más largo lejos de la base; (2) nivel al final frente al del inicio; (3) COLUMN, tramo posterior (2–8 min) frente al previo. Se mantienen en el diseño nuevo sin cambios.

## Por decidir

- Cadencias de BP por debajo de 10,7 min y BP del régimen antiguo distinto de la 292: no medidos; ahí la cola del pico anterior podría llegar al tramo previo (lo vigila la comprobación de cola, `tail_minus_base`).
- Secuencias sin 254 (antiguas, solo DOC): por horas y «no medida».
- Umbral del aviso KHP frente a horas (2 min). Y si un KHP muy lejos de horas debe bloquear (BLOCKER) en vez de solo avisar.
