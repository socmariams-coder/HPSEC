# RESPOSTA — Verificar: lo que se dibuja al abrir una calibración guardada

Fecha: 14/12/2026. Encargo: `ENCARGO_ACTUAL.md` del 14/12, 12:00.

## 0. Encargo anterior (cierre de la regla 3)

Está cerrado en su propio commit, `d376d9f`, con la cita en `723ca61`. Recuento real de tests de la última batería completa:
- 45 tests ejecutados, 0 sin datos, 0 saltados;
- 266 comprobaciones: 265 pasan, 0 fallan y 1 es el fallo conocido (KHP2 de la 309: 11,48 ppm con la recta del régimen inicial);
- Dades3 queda intacto.

Una batería anterior dio 262 de 266, con «Processar tot» intermitente. **Resuelto en este encargo, y era del test:**
- `_GuiSession.pump` contaba los 5 s de calma desde antes de `processEvents()`. Si dibujar los resultados de Verificar tardaba más de 5 s en el hilo principal, el test leía los estados a mitad de la cadena.
- Las trazas lo muestran: el «EXEC 2» de la ronda 0 aparece dentro de la ronda 1.
- La cadena de la Suite era correcta.
- Ahora un `processEvents()` largo reinicia la calma.
- Comprobación: 3 de 3 rondas seguidas en el mismo proceso, donde antes fallaban 2 de 3.

**Este encargo:** commit `COMMIT_PENDIENTE`, separado del anterior.

## 1. Fallo A — «Cromatogrames KHP» sin alinear

- **Búsqueda previa (regla 8):** no había ninguna función equivalente.
- **Función nueva:** `replica_shift_min(rep, calibration=None)` en `hpsec_calibrate.py`. Devuelve `shift_min` si existe; si no, `shift_sec / 60`; si no, el de la calibración (`shift_min`, `shift_sec/60` o `shift_direct`). Si no hay ninguno devuelve `None` y nunca un 0 inventado.
- **Gráfico:** `graph_widgets.py` usa esa función. Sin desplazamiento, la etiqueta dice «sense alinear (rèplica sense desplaçament)».
- **Lo que no se toca:** al abrir no se recalcula ni se escribe nada, y `hpsec_analyze.py` queda igual.
- **Resultado en copias:** la separación entre el máximo del DOC dibujado y el del 254 pasa a 0 en todas las réplicas.

| Seq | Réplica | Antes: desplazamiento / DOC / 254 / separación (min) | Después |
|---|---|---|---|
| 297 | KHP2_R1 | 0 / 22,55 / 20,89 / 1,66 | −1,659 / 20,89 / 20,89 / 0,00 |
| 297 | KHP2_R2 | 0 / 22,47 / 20,89 / 1,58 | −1,575 / 20,89 / 20,89 / 0,00 |
| 309 | KHP2_R1 / R2 | 0 / 24,20 / 21,93 / 2,27 | −2,269 / 21,93 / 21,93 / 0,00 |
| 268_BP | KHP5_R1 / R2 | 0 / 4,00 / 1,09 / 2,91 | −2,906 / −2,912 / 1,09 / 1,09 / 0,00 |

## 2. Fallo B — tabla de retardos de la 297

- **Arreglo:**
  - las inyecciones sin DAD salen en la tabla con «–»;
  - se usa `.get()` para `is_control` y `name`;
  - la tabla se vacía al empezar `_update_toc_alignment`.
- **Tabla de la secuencia anterior en pantalla:** sí podía quedarse, porque ese método no la vaciaba antes de llegar a la tabla. Ahora se vacía al empezar.
- **Qué más se dejaba de ejecutar después del error:** nada más. La tabla es el último paso de `_update_toc_alignment`, y el gráfico del continuo ya estaba dibujado. Las actualizaciones siguientes del panel (gráficos, métricas, validación, histórico) van en un bucle con su propio `try`, así que se ejecutaban.

## 3. Fallo C — MasterFile sin carpeta

- **Arreglo:** `resolve_master_path(seq_path, master_file)` en `hpsec_import.py` resuelve la ruta contra la carpeta de la secuencia y, si no está, la busca allí.
- **Dónde se usa:** en los dos sitios donde se reconstruyen los datos importados desde el manifest: `import_from_manifest` y `_build_lightweight_imported` del wizard. También en `ensure_data_loaded`, que tenía la misma lógica duplicada.
- **El manifest no cambia.**

**Usos de `master_file`:**

| Uso | ¿Recibía solo el nombre? | Ahora |
|---|---|---|
| `calibrate_panel/panel.py:2595` (retardo del continuo) | sí | ruta completa |
| `calibrate_panel/panel.py:2980` (diagnóstico de delay) | sí | ruta completa |
| `hpsec_analyze.py:3436` | sí | ruta completa; solo afecta al texto de un aviso BP («Delay vigent ? min»), no a ningún número |
| `dashboard_panel.py:111`, `import_panel/panel.py:812` (escriben la sensibilidad UIB en `0-INFO!B5`) | sí; por eso no escribían cuando los datos venían del manifest | **ver abajo** |
| `export_panel.py:101`, `hpsec_import.py:5932` (`_abs_master_path`), `hpsec_reports.py:1630`, `hpsec_import.py:3177` | no: leen el manifest y resuelven la ruta por su cuenta, o solo usan el nombre | sin cambio |

**Efecto colateral detectado y neutralizado (regla 3).** Con la ruta completa, las dos escrituras de `0-INFO!B5` se habrían activado también para datos cargados desde el manifest, cosa que antes no pasaba. He mantenido el comportamiento anterior: si `from_manifest`, no se escribe. Así la excepción de la regla 3 no crece. La escritura de B5 sigue pendiente de retirar.

## 4. Tests

- **`test_verificar_carrega_des_de_disc`.** Sobre copias de la 297, la 309 y la 268_BP, abre Verificar sin pulsar nada (la calibración guardada no se recalcula) y comprueba:
  - todas las réplicas tienen desplazamiento;
  - en cada réplica, el máximo del DOC desplazado queda a 0,1 min o menos del 254, según lo que recibe el gráfico;
  - no aparece `Error a _update_toc_alignment` ni `Error llegint delay`;
  - la tabla de retardos de la 297 está llena;
  - `master_file` es absoluta y existe;
  - el recuadro de diagnóstico de la 309 se ve;
  - no se escribe ningún fichero.
- **Tolerancias:** solo están en el test (regla 1).
- **Recuento real de la batería completa** (`python test_robustesa_audit.py`, 14/12): 46 tests ejecutados, 0 sin datos, 0 saltados; 286 comprobaciones, de las que pasan 285, fallan 0 y 1 es el fallo conocido (KHP2 de la 309, 11,48 ppm). Dades3 intacto (0 ficheros cambiados). «Processar tot» queda igual que etapa a etapa.

## 5. Tabla antes/después (regla 11)

`_verificacio/verificar_carga_abans_despres.csv` (separador `;`) compara `d376d9f` con el estado actual. `_verificacio/` está en `.gitignore`, así que la tabla está en disco, como las anteriores. Contenido:
- por réplica de KHP: desplazamiento usado, máximo del DOC dibujado, máximo del 254 y separación;
- por secuencia: warnings del log al abrir Verificar. Antes, `Error llegint delay` en las tres y `Error a _update_toc_alignment: 'delay_real'` en la 297; ahora ninguno.
- recuadro de diagnóstico: antes no se veía en ninguna; ahora se ve en la 309 y la 268_BP. En la 297 está oculto por diseño (COLUMN con |shift| = 1,62 min ≤ 2), antes y ahora.
- ficheros escritos al abrir y recorrer las pestañas: 0 antes y 0 después;
- área del KHP, rf_mass, rf_direct y shift guardados: 0 diferencias.

## 6. Pendiente

- No se unifica «Cromatogrames KHP» con el continuo; es el siguiente encargo.
- La escritura de la sensibilidad UIB en `0-INFO!B5` (lote del Dashboard y diálogo de Importar) sigue pendiente de retirar. Ahora está acotada para que no crezca.
- Que Verificar marque la etapa como hecha al cargar una calibración del histórico. No escribe nada, pero confunde el estado; es para el rediseño de estados.
- `Samples_Index.json` (KHP2 / 309) sigue esperando el permiso de Maria; la propuesta está en la respuesta anterior.

Nada de este encargo contradice una regla.
