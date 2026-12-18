# HPSEC Suite · Guía de trabajo para Codex (v2)

HPSEC procesa cromatogramas DAD y DOC con Python y PySide6. Esta guía rige en todo el repositorio. Las once reglas siguientes reproducen las de `CLAUDE.md`. Expresan requisitos científicos. Antes de afirmar que la Suite los cumple, contrasta el código con resultados experimentales. Si las dos guías divergen, señala la discrepancia y consulta a María antes de aplicar el criterio en disputa.

## REGLAS DE MARIA — se cumplen siempre

1. Nombres, ventanas, umbrales y límites viven solo en hpsec_config.json. Antes de escribir uno, se busca allí; si no está, se añade allí, nunca en el código.
2. El informe de una secuencia es un único fichero HTML autocontenido, regenerado al completar cada etapa. Los PDF se retiran cuando el HTML los sustituya, no antes.
3. Nada escribe en el MasterFile, en las carpetas de datos ni en REGISTRY salvo una acción explícita de la usuaria. Los tests trabajan sobre copia.
4. Se mide, no se supone. El retardo de una secuencia se mide con el KHP frente al 254 y se aplica una vez: el resultado nunca se escribe en el MasterFile ni se acumula sobre un valor ya corregido. Los ficheros de origen no se reescriben.
5. El DAD no se suaviza. Para aligerar un fichero o una gráfica se puede recortar, reducir decimales, comprimir o diezmar, pero nunca promediar. Las áreas y los espectros se calculan con la señal completa.
6. El QC del KHP se sigue y se muestra de forma explícita, con referencia por régimen y método. La Suite no excluye ni incluye un KHP por su cuenta: lo marca, propone, y decide la usuaria. Un KHP marcado sigue en el histórico; no entra en la recta hasta que ella lo acepte.
7. Réplicas. El resultado DOC de una muestra es una de tres cosas: la media de las réplicas, una versión compuesta, o una sola réplica. Media si las réplicas son válidas y coinciden dentro del umbral; compuesta si una tiene un defecto localizado; una sola si la otra no vale o si no coinciden, y en ese último caso decide la usuaria. DAD: no se promedian trazas. En todas las salidas consta cuál de las tres se usó, por qué, y los valores de cada réplica.
8. Antes de crear algo, se busca si ya existe, en el repositorio y en Downloads\HPSEC_informes.
9. Nada es «DONE» sin un test con datos reales que compruebe posiciones de pico y ppm.
10. Una tarea por encargo, con entrada en CANVIS.md. Ante la duda, se pregunta antes de programar.
11. Cada tarea entrega una tabla antes/después en las secuencias de referencia (áreas por fracción, KHP, ppm, clics, ficheros escritos). Un cambio de número sin explicación es un retroceso.

Nota: las reglas 1 y 9 se aplican al código que se toque en cada tarea; no se hacen refactorizaciones masivas.

## Alcance y autonomía

- Dentro del encargo aprobado, investiga, reproduce fallos sobre copias, implementa la corrección, ejecuta las pruebas y actualiza la documentación correspondiente. En una revisión de solo lectura, entrega los hallazgos sin editar archivos. En un encargo documental, limita los cambios a los documentos solicitados.
- Consulta a María antes de cambiar criterios científicos, umbrales, selección de calibraciones históricas o funcionalidades que se vayan a retirar. Si ya tomó esa decisión para el encargo actual, aplícala sin volver a pedir permiso.
- Escribir en datos reales, modificar históricos, migrar o reimportar exige autorización explícita para la operación y el destino. Un permiso anterior para otra tarea o SEQ no se transfiere. Distingue la autorización para hacer un commit de la autorización para publicar con push.
- Evalúa con independencia las propuestas de María y de la revisora. Si una propuesta puede sesgar un resultado, explica qué valor se vería afectado, qué evidencia tienes y cómo comprobarlo. Presenta alternativas y deja pendiente solo la decisión científica que falte.

## Antes de cambiar nada

1. Revisa la rama, `git status -sb`, los cambios locales y los últimos commits. Si hay otro agente trabajando, delimita los archivos de cada uno. Antes de editar y al entregar, comprueba si hubo cambios concurrentes. Conserva el trabajo ajeno. Si hay ediciones incompatibles, coordina únicamente la parte en conflicto.
2. Consulta `ESTAT_FUNCIONALITATS.md` para conocer las funciones disponibles, el inicio de `WORKING_NOTES.md` para recuperar decisiones y el final de `CANVIS.md` para comprobar los cambios recientes. Las auditorías y los informes fechados describen la versión que revisaron.
3. En encargos de la revisora, contrasta `_revisora/ENCARGO_ACTUAL.md` con `_revisora/RESPOSTA.md` y los commits citados. Identifica qué sigue abierto antes de ejecutar acciones.
4. Antes de tocar etapas, estado, avisos o reinicios, lee `FLUX_DADES.md`. Para un fallo, recoge SEQ, pasos, resultado esperado, resultado observado y log pertinente de `~/.hpsec/hpsec_suite.log`. Escribe primero una prueba que reproduzca el fallo.
5. Localiza el cálculo original y sus consumidores en interfaz, informes y exportaciones. Reutiliza la implementación existente. Limita la corrección al problema planteado. Justifica cualquier dependencia nueva y comprueba los usos antes de retirar código. Comunica los hallazgos ajenos al encargo por separado.

## Datos y trazabilidad científica

- Aísla las copias de las SEQ y del `REGISTRY` necesario. Comprueba las rutas efectivas, incluidas las que proceden de configuración y manifiestos. Verifica al terminar que los datos originales no tengan archivos nuevos, modificados ni eliminados.
- Abrir una SEQ, navegar o visualizar resultados guardados debe respetar el estado guardado. Los indicadores de lectura pueden calcularse en memoria. Comprueba que abrir no lance etapas, recalibre ni escriba, y que cada botón actúe solo sobre los destinos previstos.
- Para cada resultado en ppm afectado por el encargo, comprueba que se pueda reconstruir el recorrido siguiente. Si falta información, señala dónde se pierde y qué impide verificar. No inventes valores ni amplíes el alcance para rediseñar el almacenamiento.

| Paso | Información que debe poder identificarse |
|---|---|
| Origen | SEQ, fecha de adquisición, fichero, línea de inyección, muestra, réplica, señal y sensibilidad |
| Tratamiento | Retardo medido y aplicado, referencia temporal, línea base, límites de integración, área y unidades |
| Cuantificación | Método, régimen instrumental, recta aplicada y procedencia, pendiente o factor de respuesta, intercepto, volumen y origen del volumen |
| Decisión y salida | Réplicas utilizadas, motivo de la elección, avisos, correcciones manuales, resultado mostrado y resultado exportado |

Si el programa utiliza un valor supuesto o una alternativa por falta de datos, identifícalo expresamente y evalúa su efecto. Por ejemplo, al revisar volúmenes distingue los declarados de los marcados con `ANA_VOLUME_ASSUMED`. Separar una suposición de una medición es imprescindible para interpretar las ppm.

## Puntos críticos de la Suite

- Sigue `FLUX_DADES.md` para las escrituras, las tres numeraciones de etapas y los reinicios. En Analitzar conserva la tabla unificada DOC+DAD. Respeta las convenciones del módulo en catalán o inglés.
- En `hpsec_import.py`, revisa la carga diferida antes de interpretar una vista vacía. Respeta las asignaciones del manifiesto y deja las ambigüedades para Importar. Cuando cambie la lectura, compara abrir desde el manifiesto con reimportar sobre copias.
- El continuo se visualiza en BP y COLUMN. La reasignación `reassign_bp_by_dad254` es exclusiva de BP. Consulta `PLAN_CONTINUO_UNICO.md` y las decisiones posteriores antes de sustituir un cálculo por el camino paralelo. Trata la línea base como una decisión aparte.
- Para la calibración, comprueba en `hpsec_calibrate.py` qué recta se selecciona realmente, incluida la sensibilidad UIB y cualquier selección alternativa. Contrasta la aplicación de la recta en `quantify_sample` de `hpsec_analyze.py`. Verifica las unidades y el volumen antes de comparar ppm.
- Distingue las exploraciones de `research/` y las propuestas de los cálculos aprobados. Antes de regenerar el informe comparativo lee `informe_calibracions/LLEGEIX-ME.md`. Los datos BP publicados están congelados.

## Pruebas y evidencia

Desde la raíz del proyecto en PowerShell, usa el entorno Python del proyecto. Ejecuta solo lo que corresponda al encargo.

```powershell
# Preparación del entorno
python -m pip install -r requirements.txt

# Interfaz
python hpsec_suite_qt.py

# Batería de robustez con salida Unicode
python -X utf8 test_robustesa_audit.py
```

- Para cambios de código, ejecuta la prueba específica y después la batería completa. Usa el ejecutor propio de `test_robustesa_audit.py` y registra los tests nuevos. Una prueba sin datos o sin comprobaciones no acredita el resultado.
- Para importación, retardo o calibración, revisa `test_ref_309_column_khp` y las referencias siguientes. Comprueba posiciones de pico de 254 y DOC, áreas y ppm. Incluye los modos afectados y controles que deban permanecer iguales.
- Una comparación antes/después detecta cambios. Para validar un cálculo científico nuevo o modificado, usa además una referencia independiente, como una integración revisada por María o un cálculo manual con unidades. Si ambos caminos llaman a la misma función, su coincidencia solo comprueba coherencia. Explicita qué queda sin validar.
- Mantén constantes los datos, la configuración y la calibración salvo la variable que se estudia. Identifica la versión de partida y las condiciones de la comparación. Usa tolerancias justificadas y no cambies los valores esperados para ocultar diferencias.

## Entrega

- Presenta la tabla de la regla 11 por SEQ y réplica cuando corresponda. Incluye posiciones de pico, explica cada diferencia y marca los campos que no apliquen. En encargos puramente documentales verifica contenido, referencias y archivos modificados.
- Separa los resultados de la batería completa de las repeticiones parciales. Declara fallos nuevos, fallos conocidos, pruebas omitidas y cómo comprobaste el estado de los datos originales. Reserva DONE para una implementación completa y verificada de extremo a extremo.
- En desarrollo, registra cada tema relevante en `WORKING_NOTES.md` al tratarlo, con lo más reciente arriba. Añade al final de `CANVIS.md` el motivo, archivos, pruebas, resultados y pendientes. Actualiza `ESTAT_FUNCIONALITATS.md` tras cada funcionalidad y `FLUX_DADES.md` si cambia el flujo.
- Para la revisora, responde en `_revisora/RESPOSTA.md` con los resultados, limitaciones y el commit de implementación cuando exista. Si queda pendiente el commit o el push, indícalo.
