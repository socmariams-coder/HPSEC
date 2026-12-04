# FLUX_DADES.md — Mapa real del flux de dades de la Suite HPSEC

> Font única de veritat sobre: què escriu cada etapa a disc, les tres numeracions
> d'etapes, com funciona la càrrega diferida (per què un preview pot semblar buit),
> com neixen i es mostren els avisos, i què esborra cada reset.
> Mantenir-lo al dia quan es toqui qualsevol d'aquests punts. Citat des de `CLAUDE.md`.

Verificat contra el codi el 2026-12-04.

---

## 1. Què escriu cada etapa a disc

Tot el que marca l'estat d'una seqüència viu a `<SEQ>/CHECK/data/`:

| Etapa (wizard) | Fitxer marcador (CHECK/data/) | Altres sortides |
|---|---|---|
| Importar   | `import_manifest.json` | reescriu la fulla `4-TOC_CALC` del MasterFile; `khp_measured_delay.json` + `khp_plots/` (alineació BP) |
| Verificar  | `calibration_result.json` | `khp_plots/` (cromatogrames KHP) |
| Analitzar  | `analysis_result.json` | — |
| Quantificar| *(cap fitxer propi)* → derivat de `analysis_result.json` (`quantification_pending`) | — |
| Exportar/Resultats | `review_result.json` | `<SEQ>/RESULTATS/` (Excels + CSV FAIR), `CHECK/SUMMARY.xlsx` |

Font: `gui/models/sequence_state.py` (`_check_phase`), `hpsec_import.py`.

- **`import_manifest.json`** porta metadades + per injecció `direct/uib/dad` amb `n_points`,
  `row_start/row_end`, etc. **NO** porta els arrays crus `(t, y)` (vegeu §3).
- **Importar reescriu sempre `4-TOC_CALC`** al MasterFile (recalcul des de les hores
  HPLC/TOC). Per tant, re-importar una seqüència "anul·lada" la torna a deixar amb
  aquesta fulla i amb `import_manifest.json` → torna a sortir processada.

---

## 2. Les TRES numeracions d'etapes (reconciliació)

Aquesta és la font principal de confusió. Hi ha tres marcs:

| | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **Wizard** (`process_wizard_panel`, 5 pestanyes) | Importar | Verificar | Analitzar | Quantificar | Exportar |
| **Dashboard** menú Reset (4 accions, `dashboard_panel`) | Importar | Verificar | Analitzar | Resultats | — |
| **`hpsec_reset.STAGE_NAMES`** (4 etapes amb fitxer) | Importar | Verificar | Analitzar | Resultats | — |

- El wizard té **Quantificar** (idx 3) **sense fitxer propi**: es derivava de
  `analysis_result.json`. Per això el reset i el dashboard l'ometen i el seu idx 3
  és "Resultats/Exportar".
- `sequence_state.py` modela les fases com a propietats (`import_status`,
  `calibrate_status`, `analyze_status`, `quantify_status`, `review_status`).

**Regla pràctica:** "reset des de l'etapa X" es refereix al model de `hpsec_reset`
(Importar/Verificar/Analitzar/Resultats). Verificar == l'antic "Calibrar";
Resultats == l'antic "Revisar".

---

## 3. Càrrega diferida (`data_deferred`) — per què un preview pot semblar buit

En obrir una seqüència ja importada, el wizard **pre-carrega** dades lleugeres des del
manifest (`_preload_completed_stages` → `_build_lightweight_imported`), amb
`data_deferred=True`: carrega **metadades** (comptes de punts, assignacions) però
**NO** els arrays crus `(t, y)` dels cromatogrames.

Conseqüència:
- La **taula** d'Importar mostra bé "DOC Direct: N punts" (ve del manifest).
- Un **cromatograma/preview** que necessiti els arrays pot sortir **buit** fins que
  alguna cosa els carrega. Els workers d'Analitzar/Verificar criden
  `ensure_data_loaded()` al thread; "Refer" (re-importació completa) també els carrega.
- **No es perd cap dada**: són al MasterFile/CSV i es llegeixen sota demanda.

Guarda que NO està al camí de preload (però sí a `import_from_manifest`):
"manifest antic sense DOC Direct → reimportació completa" (`hpsec_import.py` ~L5564).

---

## 4. Avisos: catàleg únic, tres representacions

- Catàleg únic: `hpsec_warnings.py` (`ANOMALY_CATALOG`), amb `code`, `severity`
  (`blocker`/`warning`/`info`) i `action`.
- A disc conviuen **tres** maneres d'expressar un problema:
  1. `warnings` — llista plana de textos (alguns comencen per "ERROR").
  2. `warnings_structured` — anomalies del catàleg (la forma canònica).
  3. camps específics d'etapa: `khp_warnings` (Verificar), `anomalies` (Analitzar).
- Confirmació: `warnings_confirmed` pot ser `True` o un dict amb `marked_as_ok=true`
  (+ `reviewer`, `user_note`, `timestamp`). Una etapa amb avisos **confirmats** es
  considera "ok".

**Decisió d'estat** (`_detect_completed_stages`): una etapa és "warning" si té avisos
significatius (severity blocker/warning) **i no estan confirmats**; altrament "ok".
Cal mirar `warnings_structured` a totes les etapes (si no, un blocker estructurat real
—p.ex. `IMP_ORPHAN_FILES`— que no és a la llista plana passa desapercebut → fals "ok").

---

## 5. Què esborra cada reset (`hpsec_reset.py`)

Cascade des de l'etapa X cap avall. `user_notes.json` **no** s'esborra mai.

| Reset des de | Esborra (CHECK/data i SEQ/) |
|---|---|
| Importar (0)  | import_manifest + calibration_result + analysis_result + review_result + khp_measured_delay + khp_plots/ + RESULTATS/ + SUMMARY |
| Verificar (1) | calibration_result + khp_measured_delay + khp_plots/ + analysis_result + review_result + RESULTATS/ + SUMMARY |
| Analitzar (2) | analysis_result + review_result + RESULTATS/ + SUMMARY |
| Resultats (3) | review_result + RESULTATS/ + SUMMARY |

**No** toca el MasterFile (la fulla `4-TOC_CALC` es regenera a la propera importació).
**No** toca el `REGISTRY` global (la calibració registrada d'una SEQ hi segueix).

---

## 6. Inconsistències conegudes / propers passos estructurals

- **Estat calculat per separat a cada panell** (Dashboard via `sequence_state`,
  Wizard via `_detect_completed_stages`, Importar pel seu compte). Poden discrepar.
  → Objectiu: **una sola funció de backend** "estat + llista d'avisos" que alimenti
  totes les pantalles.
- **"Revisat" sense empremta de dades**: una revisió antiga sobreviu a una
  reimportació i "tapa" avisos nous. → Objectiu: el `warnings_confirmed` hauria de
  portar un fingerprint de les dades i caducar si canvien.
- **Reset sense previsualització**: convindria un diàleg "s'esborraran aquests
  fitxers, es mantindran aquests altres".
- Tres numeracions d'etapes (§2): unificar cap a un sol model.

---

## Com demanar canvis sobre aquest flux (plantilla)

Un problema per sessió, amb repro concret:

> SEQ \<núm\>. Passos: \<obro / Importar / Refer / …\>. Esperat: \<…\>.
> Observat: \<…\>. Log (`~/.hpsec/hpsec_suite.log`): \<enganxar\>.
> Primer escriu un test que reprodueixi el fallo i falli; després arregla'l;
> al final executa `test_robustesa_audit.py`.
