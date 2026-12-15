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

Los encargos de la revisora están en `_revisora/ENCARGO_ACTUAL.md`. Al terminar, escribe el informe en `_revisora/RESPOSTA.md` y cita el commit.

# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.
It is read automatically at the start of every session.

## Project

HPSEC Suite — analytical chemistry system for HPSEC chromatogram processing (DAD-DOC).
Python + PySide6 GUI. Test suite: `test_robustesa_audit.py` (runner propi, no pytest).

**Abans de tocar etapes, estat de seqüència, avisos o resets: llegeix `FLUX_DADES.md`**
(mapa real: què escriu cada etapa, les tres numeracions d'etapes, càrrega diferida
`data_deferred`, com neixen/mostren els avisos, i què esborra cada reset). Un problema
per sessió amb repro concret (plantilla al final de `FLUX_DADES.md`).

## Key commands

```bash
python hpsec_suite_qt.py           # Main GUI (wizard 5 passos + panells globals)
python test_robustesa_audit.py     # Tests de robustesa (48 tests, 338 comprovacions; sense dades = FALLA)
pip install -r requirements.txt
```

## Architecture summary

- **hpsec_version.py** — centralized version constant (`SUITE_VERSION`, `SUITE_FULL`)
- **hpsec_core.py** — shared math (bi-Gaussian, irregular top, SNR, peak repair, saturation detection)
- **hpsec_calibrate.py** — calibration engine (rf_mass_cal, intercept, QC)
- **hpsec_consolidate.py** — .D file consolidation to Excel
- **gui/** — PySide6 GUI panels (dashboard + wizard 5 passos: Importar, Verificar,
  Analitzar, Quantificar, Exportar; tabs globals: Mostres, QC/KHP, Calibració Global,
  Manteniment, Configuració)
- **archive/** — scripts de diagnòstic d'un sol ús i docs obsolets (fora de git,
  només disc local)
- **Calibration_Reference.json** — active calibration data (rf_mass_cal, intercept, thresholds)

## Calibration model (v3.0)

- **Calibracions independents per senyal/sensibilitat**: cada entrada a `calibrations[]` cobreix UN sol àmbit (`signal_scope` = 'direct'/'uib', `uib_sensitivity` = 700/1000/null)
- `rf_mass_cal`: dict planer `{"column": X, "bp": Y}` (el senyal ja va definit per `signal_scope`)
- `intercept`: idem planer `{"column": X, "bp": Y}`
- `active_calibration_ids`: dict `{"direct": "CAL_...", "uib": "CAL_...", "uib_700": "CAL_..."}` — una activa per àmbit
- Formula: `ppm = (Area - intercept) * 1000 / (rf_mass_cal * volume_uL)`
- When intercept=0 (origin model): simplifies to `ppm = Area * 1000 / (rf_mass_cal * volume)`
- **Migració automàtica**: `load_calibration_reference()` auto-migra v2.0 (nested) a v3.0 (planer) al primer accés

## Estat de funcionalitats, TODO i bugs coneguts

Viuen a **`ESTAT_FUNCIONALITATS.md`** (feature status, exploració a `research/`, TODO i
bugs coneguts). Actualitzar-lo després de cada funcionalitat; no marcar DONE un stub.

## Design decisions

- **Analyze table**: ONE unified table with all DOC+DAD columns. NO DOC/DAD toggle selector (not practical).
  PLAN_TAULA_ANALITZAR.md proposed a selector but it was rejected.

## Instructions for Claude

1. **Read this file at session start** to understand current feature state.
2. **After implementing a feature**, update `ESTAT_FUNCIONALITATS.md`.
3. **Never mark a feature DONE** if the code is a placeholder or partial stub.
4. **When user asks about a feature**, check `ESTAT_FUNCIONALITATS.md` first.
5. Comments and variable names: Catalan/English mix is normal.
6. Llindars i paràmetres tècnics: `hpsec_config.py` / `hpsec_config.json` (font única);
   mapa de dades i etapes: `FLUX_DADES.md`. (La carpeta `PROVES/` ja no existeix.)
7. **Working Notes**: Actualitzar la secció Working Notes cada vegada que es toca un tema nou
   rellevant (NO només al final de sessió). Incloure context, decisions, dades trobades.
   Això és CRÍTIC — l'usuari no ha de re-explicar context entre sessions.
8. **Ningún cambio en importación, delay o calibración se da por terminado sin pasar los
   tests de referencia con datos reales. Verificar significa comprobar posiciones de pico y
   ppm, no número de filas o puntos.** (Tests de referència: `test_ref_309_column_khp` i
   següents a `test_robustesa_audit.py`.)

## Working notes

El diari de sessions viu a `WORKING_NOTES.md` (mateix format que abans:
una secció per tema/sessió, la més recent a dalt). Actualitzar-lo cada
vegada que es toca un tema nou rellevant, com fins ara.
