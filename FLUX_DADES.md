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
| Importar   | `import_manifest.json` | `khp_measured_delay.json` + `khp_plots/` (alineació BP). **No** escriu el MasterFile (regla 3): compara `4-TOC_CALC` |
| Verificar  | `calibration_result.json` | `khp_plots/` (cromatogrames KHP) |
| Analitzar  | `analysis_result.json` | — |
| Quantificar| *(cap fitxer propi)* → derivat de `analysis_result.json` (`quantification_pending`) | — |
| Exportar/Resultats | `review_result.json` | `<SEQ>/RESULTATS/` (Excels + CSV FAIR), `CHECK/SUMMARY.xlsx` |

Font: `gui/models/sequence_state.py` (`_check_phase`), `hpsec_import.py`.

- **`import_manifest.json`** porta metadades + per injecció `direct/uib/dad` amb `n_points`,
  `row_start/row_end`, etc. **NO** porta els arrays crus `(t, y)` (vegeu §3).
- **Regla 3 (11/12): res calcula ni escriu sense un botó.** Obrir una SEQ, canviar de
  pestanya o que un test/script cridi una funció no escriu el MasterFile, `CHECK/data` ni
  `REGISTRY`. Les etapes s'executen amb «Executar» o «Processar tot» (mateix camí,
  `_execute_stage`; s'atura al primer bloqueig). «Següent» només navega.
- **`4-TOC_CALC`**: les tres entrades (importació completa, des de manifest,
  `ensure_data_loaded`) calculen l'assignació **per hores** (`compute_toc_calc(...,
  delay_mode="hours")`) i la comparen amb la fulla (`check_toc_calc_sheet`); no l'escriuen.
  Si difereix: avís `IMP_TOC_CALC_OUTDATED` «4-TOC_CALC desactualitzada (N injeccions
  canvien)» i botó «Actualitzar 4-TOC_CALC» a Importar (`update_toc_calc_sheet`: còpia
  `*_backup_TOCCALC_<data>.xlsx` + escriptura atòmica; capçalera amb retard, origen, data i
  versió). El DOC Direct de la importació surt de l'assignació en memòria amb el delay
  vigent (inclosa «Net delay (Suite)», fins al continu únic) i, des de manifest, de
  `row_start/row_end`.
- **El delay que fa servir és el del 0-INFO, inclosa la fila `Net delay (Suite)`** si
  existeix (`read_current_delay`). Aquesta fila l'escriu «Corregir delay» de Verificar.
  Un override dolent es propaga a cada reimportació (cas 309, 04/12: 25,7059 → pic DOC
  KHP a 40,68 en lloc de 22,75). Per això en COLUMN, |shift DOC−254| > 3 min és el
  BLOCKER `CAL_DELAY_IMPLAUSIBLE` i el botó no s'ofereix (§4).
- **Injeccions amb mètode `*PARADA*`** (aturada de l'equip) no s'importen com a mostra
  (avís propi). Sí que formen part del continu de Verificar (§3b): són temps real del TOC.
- Els **tests** `test_291_doc_direct_recovered` i `test_303_analyze_ok` criden
  `import_sequence` (sobre còpia; ja no escriuen el `4-TOC_CALC`).

## 1b. Traçabilitat fitxer ↔ injecció

- **Emparellador únic** (`assign_injection_files`, `hpsec_import.py`), a la importació:
  nivells 4 nom únic exacte > 3 nom original > 2 nom base > 1 tandes Agilent (`MQ1_n` =
  2a tanda de «MQ»). Assignació global: un fitxer mai a dues injeccions; empat al mateix
  nivell = **no s'assigna + BLOCKER `IMP_AMBIGUOUS_FILE`**. DAD: Export3d, si no
  `CSV/{nom}_{n}_DAD1A.CSV` (254 nm).
- **El manifest guarda l'empremta** de cada fitxer assignat: per rèplica
  `files: {uib, dad} → {relpath, size, mtime, mtime_ns, sha256}` i
  `master_file.fingerprint` (DOC). Totes les etapes posteriors (càrrega del manifest,
  `ensure_data_loaded`, continu, FAIR) llegeixen **aquesta ruta**; no busquen. Manifests
  antics sense empremtes → cerca per nom com abans, fins a reimportar.
- **Canvi després d'importar** (`verify_manifest_files`): mida+mtime iguals = igual; si
  no, decideix el sha256 (una còpia que només toca el mtime no compta). Canviat o
  desaparegut → `IMP_FILE_CHANGED` (warning) a la barra i etapa Importar en "warning"
  (no confirmable: cal reimportar). Tornar a desar el manifest **conserva** l'empremta de
  la importació (no accepta el canvi en silenci).
- **On es veu:** `manifest_provenance_rows` (font única) alimenta les columnes `doc_rows`
  (`MasterFile:2-TOC:a-b`), `uib_file` (rèplica DOC) i `dad_file` (rèplica DAD) de
  `results_SEC.csv` (FAIR) i la taula «Procedència de fitxers» de Verificar i Analitzar
  (`gui/widgets/provenance_table.py`: estat de cada fitxer, orfes i ambigus).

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

Nota: `import_from_manifest` per defecte JA carrega les dades (`data_deferred=False`);
`ensure_data_loaded` llavors no fa res. Per forçar-ne la recàrrega (p. ex. per construir
el continu) cal posar `data_deferred=True` abans (és el que fan el worker i el panell).

---

## 3b. Continu de Verificar (`bp_alignment`) — BP i COLUMN

Gràfic DOC (blau) + DAD 254 (verd) + UIB (morat) al llarg de tota la seqüència.

- **No es desa al manifest.** Es construeix a `ensure_data_loaded` (quan les dades es
  recarreguen) o, en carregar una calibració existent, a
  `CalibratePanel._build_alignment_if_missing`. El worker de calibració també el regenera.
- **`build_bp_continuous_dad254`** (`hpsec_import.py`) construeix el continu i els delays
  per injecció. Els delays per injecció els fa servir el **bypass**
  (`reassign_bp_by_dad254`, que reassigna finestres DOC de ~11 min): **només BP**. En COLUMN
  el continu és només un overlay (reassignar-hi retallava el DOC a 11 min: regressió 04/12).
- **Fitxers:** el continu NO busca fitxers: llegeix els que va assignar la importació
  (`samples[...]`, per número de línia del 1-HPLC-SEQ). Les línies que no són mostra
  (PARADA) no en tenen (els seus fitxers són orfes). Vegeu §1b.
- **Buits:** entre trams sense dades hi ha un NaN (el gràfic no els uneix amb línia).
- **Desplaçament del DOC** (`doc_display_shift`): cada tram del TOC es desplaça pel delay
  del seu bloc (entre timeouts) si n'hi ha de mesurat; la resta, pel **delay de la
  seqüència** (`delay_sequence` = mediana dels delays mesurats, o l'esperat del 0-INFO /
  hores). Mai 0. El slider hi suma un offset.
- **Camps de procedència (només lectura, 10/12):** cada `per_injection` porta `line`,
  `sample`, `replica`, `doc_rows` (files 2-TOC assignades), `uib_file` i `is_sample_line`
  (False = PARADA/línia sense mostra). L'alineació porta `delay_sequence_source`
  («mesurat (mediana de N pics)» o la font de l'esperat), `delay_expected_source`
  (`0-INFO` / `hores` / `per defecte`) i `t0_clock` (primer registre del Sievers = zero de
  l'eix intern). Cap càlcul canvia.
- **Vistes (`gui/widgets/calibrate_panel/alignment_view.py`):** selector Continu / KHP
  (un panell per rèplica, 0 = injecció, senyals normalitzats) / una injecció. Continu: eix
  en min des de la 1a injecció + hora real a dalt; escala Y calculada només amb mostres i
  patrons (controls i PARADA poden quedar retallats, i es diu); barra taronja = finestra
  DOC assignada; punts blaus = límits d'integració del KHP. Taula KHP sota el gràfic: pic
  254, pic DOC amb el delay aplicat, DOC−254, DOC−254 amb el delay esperat, delay mesurat.
  **Ull:** quan el delay aplicat surt dels mateixos KHP, DOC−254 ≈ 0 per construcció; la
  columna informativa és la del delay esperat.
- **Límits d'integració** = `peak_left_idx/peak_right_idx` de les rèpliques de
  `khp_data_direct` del resultat de calibració, passats a rellotge amb l'inici de la
  finestra de files. Només hi surten les rèpliques que porta aquest resultat (en una
  SEQ_CAL, només les de la condició principal).

## 3c. Alineació de temps al 254 (BP i COLUMN) — qui és responsable (10/12)

Referència única: **eix del 254 nm, 0 = injecció**. Mesura per seqüència amb els KHP.

- **UIB** (`measure_uib_offset`, al continu): retard = pic UIB − pic 254 (temps relatius a
  la injecció, fitxer per injecció), mediana dels KHP; rèpliques a > 0,3 min marcades.
  L'origen del CSV (t0 ≈ 0 cru → esperat 3,637; t0 ≈ −3,64 ja corregit → esperat 0) NOMÉS
  dona un avís si la mesura s'aparta > 0,5 min; mai corregeix. Sense KHP: esperat i
  «no mesurada». S'aplica al continu de Verificar i a les etiquetes BP.
- **DOC directe** (`measure_doc_delay`): delay = pic 254 → pic DOC en temps de rellotge,
  mediana dels KHP; > 0,3 min de la mediana → avís. Sense KHP mesurat: el DOC es queda a
  l'eix de la finestra (NO s'usa l'esperat per etiquetar: inclou el desfàs de rellotges
  HPLC/TOC i en BP dona posicions absurdes).
- **BP:** `reassign_bp_by_dad254` (finestra −4/+7 min al voltant del pic esperat, delay
  per injecció) **només decideix quines files del Sievers van a cada injecció**. L'únic
  responsable de l'alineació és el delay de seqüència: `bp_time_offsets` escriu per rèplica
  `t_offset_direct_min` (= t_rellotge(fila inicial) − t_injecció − delay_seq) i
  `t_offset_uib_min` (= −retard UIB; la UIB ja és a la graella `t_doc` en temps del seu CSV).
  **Només etiquetes**: senyals, graella, àrees i límits d'integració NO canvien (test:
  diferència zero a 292/300/308). Consumidors que dibuixen/exporten temps BP han de sumar
  l'offset (pendent: gràfics d'Analitzar i columnes de temps del FAIR).
- **COLUMN:** sense canvis. L'anàlisi aplica `shift_direct`/`shift_uib` amb `apply_shift`,
  que **remostreja** (interpolació + zeros als extrems). Mesurat a la 309 (−2,27 min,
  dt 4 s): àrea del pic KHP +0,015 % / −0,001 %, màxim −0,05 %; àrea total de finestra
  +0,3…+0,8 % (entren zeros per un extrem); MQ pic −0,37 %. No tocat.
- **Dues cerques del pic TOC (10/12):** a `build_bp_continuous_dad254`,
  - `delay_real`: cerca antiga, `0 … cadència − 1`. Amb rellotges HPLC/TOC desfasats (300:
    −10 min, 308: +40) queda buida → `reassign_bp_by_dad254` no s'executa i les finestres
    són les del 4-TOC_CALC per hores. **Governa les finestres; no s'ha tocat.**
  - `delay_clock`: cerca simètrica al voltant de l'esperat (marge < mitja cadència).
    **Només per a l'etiqueta** (`measure_doc_delay`) i per a la proposta de delay de
    Verificar. 300: delay físic 3,15; 308: 44,54 net (4,54 físic).
  - Unificar finestres (nominals vs reassignades) = decisió pendent; taula a CANVIS 10/12.
- **Salt de línia base (COLUMN, 10/12):** `measure_baseline_step` (hpsec_baseline_checks) a
  l'anàlisi, després de les comprovacions de línia base. Es mesura als BLANCS vàlids (àrea 32–77
  a ≤ 25 % de la mediana dels blancs; sense blancs, KHP), minuts X–Y mesurats al perfil mitjà,
  en ppm equivalents (àrea / àrea del KHP per ppm de la SEQ; KHP sense pic de patró fora; si
  només n'hi ha amb avís previ/posterior, el pic es reintegra al continu amb base local
  (`khp_peak_area_local`) i, si no es pot, `salt_ppm_eq` buit i nota «KHP no fiable»; sense
  KHP, calibració). Marca
  `flag_salt_linia_base` si salt detectat i > `salt_ppm_eq_max` (0,1). NO es resta: LMW i DOC
  total s'exporten amb nota. Viatja a: `analysis_result.json` (`baseline_step` de SEQ i per
  mostra), `results_SEC.csv` (salt_area, salt_ppm_eq, flag_salt_linia_base, salt_note),
  `Samples_Index.json` (per aparició, quan es reanalitza) i PDF († + nota). `Samples_History.json` no existeix
  (constant i funció mortes eliminades 11/12); la Suite no genera Excel (lliurament = FAIR + PDF).
- **Delay DOC per KHP — validesa i tria (10/12):** només compten les rèpliques KHP amb pic
  de 254 de patró (alçada/conc ≥ 25 % del típic i retenció a ≤ 1 min de la típica). Acord
  ≤ 0,3 min (no es promitgen rèpliques en desacord). Una sola vàlida → s'usa amb avís.
  BLOCKER (`IMP_KHP_DELAY_DISAGREE`) només si la mesura s'aparta > 2 min de les hores o les
  vàlides discrepen fora d'aquest marge. Sortida: Verificar → «Usar la rèplica seleccionada
  per al delay» escriu `<SEQ>/CHECK/khp_delay_choice.json` (mai el MasterFile) i reimporta;
  `apply_khp_delay_choice` el llegeix a l'import i a `ensure_data_loaded` i mana sempre.
- **Guarda de finestra:** si la finestra DOC d'una rèplica no conté el pic TOC de la seva
  injecció, no s'etiqueta (`window_misses_own_peak`) i l'anàlisi avisa «DELAY DEL 0-INFO
  INCORRECTE». Passa quan el 0-INFO té un delay fals (277: −0,76; 308: −2,45).
- **Proposta «Corregir delay» de Verificar en BP:** delay NET mesurat en rellotge
  (`measure_doc_delay`), idempotent (2a mesura = vigent). Abans proposava −shift de la
  finestra, que no és un delay (origen dels −0,76 / −2,45).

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
  considera "ok". Només compta una confirmació **explícita**
  (`_confirmation_is_positive`): `False` (el que escriu la importació per defecte) no.
- Verificar (COLUMN): `CAL_DELAY_IMPLAUSIBLE` (blocker) si |shift DOC−254| del KHP > 3 min
  (`is_delay_implausible`). No és a `HARD_BLOCK_CODES`: se supera amb nota.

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

**No** toca el MasterFile (la fulla `4-TOC_CALC` només s'escriu amb «Actualitzar 4-TOC_CALC»).
**No** toca el `REGISTRY` global (la calibració registrada d'una SEQ hi segueix).
Conseqüència: si una SEQ no té calibració local (p. ex. després d'un reset), Verificar
omple el **selector de condicions** des de `REGISTRY/KHP_History.json`. Una entrada
dolenta al registre hi apareix i es pot carregar (cas 309, 04/12: entrada «BP» amb shift
+17,93 escrita durant la regressió; treta, còpia `.bak_20261204_1535_regressio309`).

---

## 6. Inconsistències conegudes / propers passos estructurals

- **Estat calculat per separat a cada panell** (Dashboard via `sequence_state`,
  Wizard via `_detect_completed_stages`, Importar pel seu compte). Poden discrepar.
  → Objectiu: **una sola funció de backend** "estat + llista d'avisos" que alimenti
  totes les pantalles.
- **"Revisat" sense empremta de dades**: una revisió antiga sobreviu a una
  reimportació i "tapa" avisos nous. → Objectiu: el `warnings_confirmed` hauria de
  portar un fingerprint de les dades i caducar si canvien. (Parcial 04/12: ja només
  compta la confirmació explícita; el fingerprint segueix pendent.)
- **Registre (`KHP_History`/`QC_History`/`Samples_Index`)**: només s'escriu en executar
  l'etapa (botó). Verificar → `register_calibration_registry` (KHP + QC) i, en acabar, el
  QC de línia base i IC → `QC_LiniaBase_History.json` (una entrada per SEQ; obrir Verificar
  el calcula però no l'escriu; `hpsec_qc_linia_base`); Analitzar →
  `Samples_Index` amb àrees i `ppm_status="pendent"`; Quantificar → ppm. `calibrate_from_import`
  i `analyze_sequence` ja no hi escriuen. Un KHP amb avís es registra `decision="pendent"`:
  visible a QC/KHP però fora de la recta (`fit_calibration_from_history`) fins que la usuària
  l'accepta («Acceptar per a la recta» → `set_khp_decision`). `Calibration_Reference.json`
  es llegeix sense migrar-lo ni desar-lo.
- **Tests de referència amb dades reals** (regla 8 de `CLAUDE.md`): de moment només la
  309 (COLUMN; pic, delay i continu). Falten BP, CAL, DUAL i una amb mostres, i el ppm.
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
