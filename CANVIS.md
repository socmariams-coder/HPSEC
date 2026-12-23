# CANVIS — diari de canvis de la Suite HPSEC

Una entrada per canvi, la més recent a baix. No modificar ni esborrar entrades anteriors.
Cada entrada: hora · tasca · fitxers · què/per què · tests · pendent/dubtós.

---

## 2026-12-04 14:22 — COLUMN: no aplicar la reassignació BP (retallava el DOC a 11 min)

**Tasca:** la SEQ 309 (COLUMN) importava amb el DOC retallat a ~11 min i apareixia
un desfàs fals de 17,93 min. Causa: el meu commit `30b3e9b` va obrir el bloc
d'alineació a `("BP","COLUMN")` i amb ell s'executava `reassign_bp_by_dad254`
(funció de bypass que talla finestres ~11 min) també en columna.

**Fitxers modificats:**
- `hpsec_import.py` — dues crides a `reassign_bp_by_dad254` (a `import_sequence` i a
  `ensure_data_loaded`) gatejades ara a `method == "BP"`.
- `test_robustesa_audit.py` — (sense canvi en aquesta entrada; la suite ja cobreix 303 COLUMN).

**Què i per què:** l'overlay (`build_bp_continuous_dad254`, que la usuària volia a
COLUMN) és read-only i es manté per a COLUMN; la **reassignació** de finestres és
semàntica de bypass (cadència ~11 min) i en columna (injeccions ~78 min) retallava el
DOC. Ara `reassign` només corre en BP. L'overlay segueix construint-se per COLUMN.

**Tests:** `python test_robustesa_audit.py` → **94/94 OK**. Verificació amb dades reals:
re-import de 309 → DOC per injecció 1140–1204 punts / 72–81 min (abans KHP2=166 pts/~11 min),
coincident amb les columnes de l'estiu (288/297/298/303). `bp_alignment` segueix a True.

**Pendent/dubtós:**
- Cal **re-importar 309 per la GUI** perquè el manifest a disc es regeneri amb les
  finestres completes (el MasterFile ja és correcte: `4-TOC_CALC` = flux complet 18532 files;
  NO cal restaurar la còpia de les 13:51:50).
- Revisar si altres columnes importades entre `30b3e9b` i aquest fix van quedar amb el
  mateix retall (re-importar-les).
- L'overlay DOC/DAD/UIB a Verificar per COLUMN: el delay-matching és parcial a COLUMN
  (ajuda visual), l'àncora fiable segueix sent el KHP.

---

## 2026-12-04 14:41 — 309: restaurar el MasterFile bo i reimportar (punt 1)

**Tasca:** verificació externa: el MasterFile de la 309 NO era correcte (contradiu l'entrada
anterior). 0-INFO tenia `Net delay (Suite) = 25.7059` i a 4-TOC_CALC el pic DOC del KHP2_R1
era a 40,68 min (254 nm a 21,93).

**Fitxers modificats (dades, fora de git):**
- `Dades3/309_SEQ/309_SEQ_MasterFile_ERRONI.xlsx` — còpia del MasterFile erroni (nou).
- `Dades3/309_SEQ/309_SEQ_MasterFile.xlsx` — restaurat des de
  `309_SEQ_MasterFile_backup_20261204_135150.xlsx` (hash idèntic) i després reimportat.
- `Dades3/309_SEQ/CHECK/data/` — reset des d'Importar (import_manifest, calibration_result,
  khp_measured_delay, khp_plots esborrats) i manifest nou.

**Què i per què:** el valor 25.7059 era un override escrit per «Corregir delay» a partir del
desfàs fals de la regressió de COLUMN; amb aquest delay el 4-TOC_CALC desplaçava el DOC.
El backup de les 13:51:50 no té fila Suite: el delay surt de les hores.
A més, la meva re-importació de les 14:21 (entrada anterior) va llegir aquest override i va
reescriure el 4-TOC_CALC dolent; la vaig "verificar" comptant punts, no posició de pic.

**Tests / verificació (posicions de pic, no comptes):**
| Fitxer | pic DOC KHP2_R1 (4-TOC_CALC) |
|---|---|
| ERRONI | 40,68 min |
| backup | 22,75 min |
| actual (restaurat + reimportat) | **22,75 min** (R2: 22,76) |
- `read_current_delay` = **43,637** (de les hores); 0-INFO sense fila `Net delay (Suite)`.
- pic 254 nm KHP2 = 21,93 → DOC−254 = +0,82 min. KHP2_R1: 1149 punts, 77,7 min.

**Pendent/dubtós:**
- **Origen de temps del DOC dins la Suite:** `extract_doc_from_masterfile` posa t=0 a la
  primera fila de la finestra (no a la injecció). Al KHP2_R1 la finestra comença 1,45 min
  abans de la injecció → `direct.t` posa el pic a **24,20** (no 22,75) i DOC−254 = +2,27.
  El DAD té t=0 a la injecció. Sembla antic (és el −2,9 que donaven les SEQ de 2025 i que
  l'anàlisi compensa amb el shift del KHP), però és rellevant científicament i NO l'he tocat:
  cal decisió de la usuària/revisor.

---

## 2026-12-04 14:43 — Test de referència 309 amb valors reals (punt 2)

**Tasca:** test que comprovi VALORS científics de la 309 (no només que no peti).

**Fitxers modificats:**
- `test_robustesa_audit.py` — `REF_309`, `_ref_309_values`, `_ref_309_failures`,
  `test_ref_309_column_khp` (registrat al runner).

**Què i per què:** els 94 tests anteriors van passar amb la 309 corrompuda perquè cap
comprovava la posició del pic. El test nou llegeix (sense escriure; importar reescriuria el
4-TOC_CALC) el KHP2_R1 de la 309 i exigeix: ≥1100 punts DOC, pic DOC a 22,7±1 min
(4-TOC_CALC), |pic DOC − pic 254 nm| < 2 min (254 d'Export3d/KHP2_1.CSV), net delay
43,6±0,5 (`read_current_delay`). A més aplica els mateixos criteris al
`309_SEQ_MasterFile_ERRONI.xlsx` i exigeix que hi falli (prova que el test detecta l'error).

**Tests:** test sol → n=1149, pic DOC 22,75, pic 254 21,93, delay 43,637: 4/4 OK.
ERRONI → falla per 3 criteris (pic 40,68; |DOC−254| 18,75; delay 25,706): detectat.
Suite completa → **99/99 OK**.

**Pendent/dubtós:**
- El test mesura el 4-TOC_CALC (el que es va corrompre). El `direct.t` que usa l'anàlisi té
  origen a l'inici de finestra (+1,45 min, veure entrada 14:41); no està cobert per decisió
  pendent.
- `test_291_doc_direct_recovered` i `test_303_analyze_ok` criden `import_sequence` sobre dades
  reals i per tant **reescriuen el 4-TOC_CALC dels seus MasterFiles** cada cop que corre la
  suite. Un test no hauria de modificar dades; no tocat.

---

## 2026-12-04 14:47 — COLUMN: BLOCKER «delay implausible» si |shift DOC−254| > 3 min (punt 3)

**Tasca:** la Suite va veure un desfàs de −17,9 min en columna i va oferir «Corregir delay»;
acceptar-lo va escriure `Net delay (Suite)=25.7059` al MasterFile i va desplaçar el DOC.

**Fitxers modificats:**
- `hpsec_warnings.py` — codi nou `CAL_DELAY_IMPLAUSIBLE` (severity BLOCKER) al catàleg.
- `hpsec_calibrate.py` — `COLUMN_DELAY_PLAUSIBLE_MAX_MIN = 3.0`, `is_delay_implausible`,
  `delay_implausible_anomaly`; `_generate_calibration_warnings` afegeix el BLOCKER quan
  mode COLUMN i |`shift_direct`| > 3 (arriba als `warnings_structured` → barra d'avisos).
- `gui/widgets/calibrate_panel/panel.py` — `_update_delay_diagnostic`: en COLUMN implausible,
  missatge vermell «BLOCKER — Delay implausible…» i **sense botó** «Corregir delay»;
  `_delay_apply_and_reimport`: refusa (defensa) si el shift és implausible.
- `test_robustesa_audit.py` — `test_delay_implausible_column`.

**Què i per què:** en columna el DOC i el 254 nm del KHP no poden estar separats >3 min; un
valor així és un error d'import/MasterFile i corregir-lo com a delay porta l'error a les dades.
BP no s'hi veu afectat (allà el shift és el delay sencer).

**Tests:** el test reprodueix l'estat erroni real (ERRONI de la 309, llegit sense escriure:
shift −18,75) → BLOCKER; 309 correcta (−0,82 / −2,27) → cap; BP amb −18,75 → cap; frontera
3,0/3,01; la GUI consulta el gate als dos punts. Sense l'arreglo el test falla (ImportError de
`is_delay_implausible`); amb l'arreglo 7/7. Suite completa → **106/106 OK**.

**Pendent/dubtós:**
- `CAL_DELAY_IMPLAUSIBLE` NO s'ha afegit a `HARD_BLOCK_CODES` (canviaria el botó Següent, no
  demanat): és un blocker superable amb nota obligatòria. Decidir si ha de ser dur.
- La part GUI es comprova per inspecció del codi (no amb el panell instanciat).
- Llindar 3 min: la 309 correcta dona −2,27 sobre `direct.t` (origen a l'inici de finestra,
  veure 14:41); el marge fins a 3 és petit si aquest origen canvia.

---

## 2026-12-04 14:49 — Injecció amb mètode *PARADA* no s'importa com a mostra (punt 4)

**Tasca:** a la 309 la línia 6 (MQ1, `Aquagel_PARADA.M`, aturada de l'equip) s'importava com
a mostra «MQ11».

**Fitxers modificats:**
- `hpsec_import.py` — `parse_injections_from_masterfile`: si la columna de mètode conté
  «parada» (sense distingir majúscules), la línia no es converteix en injecció; es desa a
  `parada_rows`, s'emet l'avís «Línia(es) N: mètode PARADA … no s'importa com a mostra» i no
  compta per a l'avís «N injecció(ns) no processada(es)». `master_line_count` no canvia (és el
  total de línies del MasterFile, informatiu).
- `test_robustesa_audit.py` — `test_parada_no_es_mostra` (sintètic + 309 real, només lectura).

**Tests:** sense l'arreglo el test falla 5/7 (la 309 dona línies [1..6] i mostra MQ11); amb
l'arreglo 7/7. Suite completa → **112/112 OK**.
Reimportada la 309 (reset Importar + import + manifest): mostres KHP2, MQ, MQ1 (sense MQ11).
Tests de referència tornats a passar **després** del reimport: pic DOC KHP2_R1 22,75 min,
|DOC−254| 0,82, delay 43,637; l'ERRONI continua detectat.

**Pendent/dubtós:**
- El filtre és per text del mètode («parada»); si l'equip fa servir un altre nom de mètode
  d'aturada, no es detectarà.
- Les files TOC del període de la PARADA segueixen al 2-TOC/4-TOC_CALC (no s'assignen a cap
  mostra importada); no afecta les finestres de la resta.

---

## 2026-12-04 14:51 — CLAUDE.md: regla de verificació amb tests de referència (punt 5)

**Tasca:** fixar per escrit què vol dir «verificat».

**Fitxers modificats:** `CLAUDE.md` — instrucció 8 a «Instructions for Claude»: «Ningún cambio
en importación, delay o calibración se da por terminado sin pasar los tests de referencia con
datos reales. Verificar significa comprobar posiciones de pico y ppm, no número de filas o
puntos.» + punter als tests de referència.

**Tests:** cap canvi de codi (no aplica).

**Pendent/dubtós:**
- El test de referència de la 309 comprova posició de pic i delay, però **no ppm** (la 309
  està en reset després del reimport, sense calibració). La regla exigeix ppm: cal afegir el
  valor de ppm de referència quan la 309 es torni a calibrar i la usuària el validi.
- Només hi ha 1 seqüència de referència (COLUMN). Falten BP, CAL, DUAL i una amb mostres
  reals (les ha de triar la usuària).

---

## 2026-12-04 14:53 — Entrades endarrerides (canvis d'avui fets abans de crear aquest diari)

Registrades a posteriori; l'hora és la del commit. No són entrades noves de codi.

### 13:48 — Reset: restaurar `hpsec_reset.py` (commit `ba3a233`)
**Tasca:** «Reset des d'Importar» petava (ModuleNotFoundError `hpsec_reset`): el mòdul s'havia
esborrat i posat al `.gitignore` (commit `1dbee46`), però la GUI en depèn.
**Fitxers:** `hpsec_reset.py` (restaurat: `STAGE_FILES` 0-3, `reset_stage`, `reset_batch`;
conserva `user_notes.json`), `.gitignore` (línia que l'excloïa, treta).
**Tests:** suite de llavors OK; reset provat a mà sobre una SEQ.
**Pendent:** el reset no toca `manual_repairs.json` ni el REGISTRY (el diàleg no ho diu).

### 14:04 — Verificar: avisos estructurats i error de lectura (commit `83b394e`)
**Tasca:** mostres amb avisos sortien sense «avisos per revisar».
**Fitxers:** `gui/widgets/process_wizard_panel.py` — `_detect_completed_stages` inclou
`warnings_structured` a les etapes 0-2; si el JSON no es pot llegir, estat `warning` (abans `ok`).
`FLUX_DADES.md` (nou, mapa de dades) i punter a `CLAUDE.md`.
**Tests:** suite de llavors OK.

### 14:14 — Fase 1 del revisor: reset del Wizard, «Revisat», `signal`, informes (commit `debb4d3`)
**Fitxers i canvis:**
- `gui/widgets/process_wizard_panel.py`
  - **Reset del Wizard**: `_reset_plan(stage_idx)` tradueix la numeració del Wizard (5 etapes)
    a la del reset (4); abans «Reset des d'Exportar» donava KeyError. Reset des de Quantificar
    → `_undo_quantification` (posa `quantification_pending=True`) en lloc d'esborrar l'anàlisi.
  - **«Revisat»**: `_confirmation_is_positive(wc)` — només compta `True` o
    `{"marked_as_ok": True}`; abans `is not None` donava per revisat qualsevol valor (inclòs
    `False`, que la importació escriu per defecte).
- `gui/widgets/global_calibration_panel.py` — `_repair_seq_cal_entry`: `signal = 'direct'`
  (variable no definida → NameError en reparar una entrada de Cal.Global).
- `hpsec_reports.py` — `_imp_reclassify_samples` usa `classify_reference_standard`
  (`is_reference_standard` no existeix → ImportError).
- `test_robustesa_audit.py` — `test_wizard_reset_plan`, `test_revisat_confirmacio_explicita`,
  `test_reclassify_i_signal_cal` (fallen abans de l'arreglo).
**Tests:** suite **94/94 OK**.
**Pendent:** la caducitat de «Revisat» en reimportar depèn que la importació reescrigui
`warnings_confirmed=False`; no hi ha fingerprint (arquitectural, Fase 2).

---

## 2026-12-04 14:54 — CORRECCIÓ de l'entrada de les 14:22 (MasterFile de la 309)

L'entrada de les 14:22 afirma: «el MasterFile ja és correcte: `4-TOC_CALC` = flux complet 18532
files; NO cal restaurar la còpia de les 13:51:50». **És fals.**

- El MasterFile de les 14:21 tenia `Net delay (Suite) = 25.7059` al 0-INFO (escrit per «Corregir
  delay» a partir del desfàs fals de −17,9 min) i el pic DOC del KHP2_R1 al 4-TOC_CALC era a
  **40,68 min**, amb el 254 nm a 21,93.
- La «verificació» es va fer comptant files i punts; això no diu res de l'alineació. A més, la
  meva re-importació de les 14:21 va llegir l'override i va reescriure el 4-TOC_CALC erroni.
- Sí que calia restaurar el backup de les 13:51:50. Fet a les 14:41 (entrada pròpia): fitxer
  erroni conservat com `309_SEQ_MasterFile_ERRONI.xlsx`; pic DOC tornat a **22,75 min**, delay
  43,637 de les hores.
- Per evitar-ho: test de referència (14:43), BLOCKER de delay implausible (14:47) i regla a
  `CLAUDE.md` (14:51).

---

## 2026-12-04 15:30 — Verificar: el KHP no es dibuixava (crida a plot_replicas)

**Tasca:** a Verificar els gràfics de rèpliques KHP no es dibuixaven mai (log: `TypeError:
plot_replicas() takes 2 positional arguments but 3 were given`, capturat → recuadre buit).

**Fitxers modificats:**
- `gui/widgets/calibrate_panel/panel.py` — `_update_graphs`: `plot_replicas(direct_list)`
  (sobrava l'argument `None`; desajust entre `64ed71c`, que va deixar la crida amb 2 args, i
  `67fff7f`, que va treure el paràmetre UIB de la funció).
- `test_robustesa_audit.py` — `test_verificar_grafics_khp_signatura`: crida el `_update_graphs`
  real i comprova que els arguments encaixen amb la signatura real de `plot_replicas`.

**Tests:** sense l'arreglo el test falla; amb l'arreglo passa. Suite completa → OK (veure commit).

**Pendent/dubtós:** no comprovat amb la GUI real (la 309 està sense calibrar). Queden dos
problemes a Verificar, en curs: el continu DOC/DAD/UIB no es dibuixa i el selector mostra
COLUMN i BP per a la 309.

---

## 2026-12-04 15:40 — Verificar: selector COLUMN/BP a la 309 (registre contaminat) i continu no dibuixat

**Tasca:** a Verificar la 309 mostrava un selector «COLUMN / BP» i el continu DOC/DAD 254 no
es dibuixava.

**Causa 1 — selector:** la 309 no té calibració local (reset), així que el selector s'omple del
`REGISTRY/KHP_History.json`. Hi havia una entrada `309_SEQ` amb `mode=BP`,
`cal_id CAL_20261204_135244`, `date_processed 2026-12-04T13:52:44`, `shift_min=+17,93`,
`t_retention=4,0`, marcada `valid_for_calibration=True` i activa: escrita durant la regressió
de COLUMN (finestres de bypass de 11 min). Al `QC_History.json`, dues entrades de la 309 de la
mateixa finestra (13:50:25, abans de «Corregir delay»; 13:52:45, després).

**Dades modificades (fora de git):**
- `Dades3/REGISTRY/KHP_History.json` — treta l'entrada `CAL_20261204_135244` (76 → 75).
- `Dades3/REGISTRY/QC_History.json` — tretes les entrades 309 de 13:50:25 i 13:52:45 (37 → 35).
- Còpies: `*.bak_20261204_1535_regressio309` (estat anterior complet, recuperable).
- Es conserven les entrades 309 de les 00:04 (COLUMN, shift −2,27).

**Causa 2 — continu:** `bp_alignment` no es desa al manifest; només es reconstruïa al worker
de calibració i només en BP. En carregar una calibració existent (sense worker) en COLUMN, no hi
era → el grup s'amagava.

**Fitxers modificats:**
- `gui/widgets/calibrate_panel/panel.py` — `_build_alignment_if_missing` (via
  `ensure_data_loaded`, el mateix camí que el worker); `_update_toc_alignment` el crida si falta.
- `gui/widgets/calibrate_panel/worker.py` — la regeneració de `bp_alignment` també per COLUMN
  (en COLUMN només overlay; la reassignació segueix només BP).
- `test_robustesa_audit.py` — `test_verificar_continu_column_309` (309 real, només lectura).

**Tests:** test nou → continu TOC 18532 punts, DAD254 22500, KHP2_R1 DOC ≥1100 punts (sense
retall), MasterFile amb hash idèntic; en tots dos camins (precarregat diferit i ja carregat).
Sense l'arreglo falla (mètode inexistent). Suite completa → OK. Tests de referència 309 OK.

**Pendent/dubtós:**
- Entrada antiga sospitosa NO tocada: `303_SEQ` COLUMN (15/10/2026) amb `shift_min=+15,2` i
  `t_retention=5,8`, activa al KHP_History. La 303 ja és coneguda com a invàlida (règim nou
  sense recta); decidir si es treu.
- No hi ha cap guarda que impedeixi registrar al KHP_History una entrada amb mode diferent del de
  la SEQ o amb delay implausible (el BLOCKER de les 14:47 actua a Verificar, no al registre).
- Construir el continu en carregar triga uns segons (fil de la GUI).

---

## 2026-12-04 16:05 — Continu de Verificar: emparellament exacte, buits, DAD1A i DOC desplaçat sencer

**Tasca (revisió externa sobre la 309):** al continu de Verificar el DAD de `MQ_1.CSV` sortia
també a la injecció 5 (MQ1); la UIB de la PARADA (`MQ1_2`) sortia a la injecció 2 (MQ rèp. 2);
línies rectes unien trams sense dades; les injeccions 2 i 6 no tenien DAD (tenen `DAD1A`); el
DOC només es desplaçava als blocs amb KHP (fora, sense desplaçar: MQ_2 a 120 en lloc de 76,
PARADA a 427 en lloc de 382).

**Causa:** `build_bp_continuous_dad254` emparellava per «el nom està contingut» (`nk in
fb_alnum`): «mq» ⊂ «mq11dad1a»… El dibuix usava `_bp_delay_current` (= 0) com a reserva per als
trams sense delay de bloc.

**Fitxers modificats:**
- `hpsec_import.py`
  - Helpers nous: `_CONT_FILE_RE`, `_cont_norm`, `_index_continuous_files`, `_read_tab_signal`,
    `_read_export3d_254`, `_join_segments_with_gaps`, `doc_display_shift`.
  - `build_bp_continuous_dad254`: emparellament EXACTE (nom sencer normalitzat == nom del fitxer
    i rèplica = ordre d'aparició del nom; és la numeració dels fitxers Agilent — la PARADA té
    Inj#=1 però és `MQ1_2`); un fitxer no es reutilitza mai; DAD de l'Export3d o, si no n'hi ha,
    el `DAD1A` de CSV/ (verificat = 254 nm: pic idèntic 21,93, corr 0,999 a KHP2_1); ja no surt
    si falta Export3d; buits NaN entre trams (DAD i UIB); nous camps `delay_sequence` (mediana
    dels delays mesurats o, si no n'hi ha, l'esperat 0-INFO/hores), `delay_expected`,
    `uib_files`, i `dad_source` per injecció.
- `gui/widgets/calibrate_panel/panel.py` — `_draw_toc_alignment_chart`: el DOC es desplaça amb
  `doc_display_shift` (delay del bloc si n'hi ha de mesurat, si no el de la seqüència; mai 0) +
  offset del slider; talls on canvia el desplaçament; timeouts amb el mateix desplaçament; títol.
- `test_robustesa_audit.py` — `test_continu_309_emparellament_i_desplacament`.

**Tests / verificació (posicions, no comptes):**
- 309: DAD per injecció MQ_1.CSV · MQ_2_DAD1A · KHP2_1.CSV · KHP2_2.CSV · MQ1_1_DAD1A ·
  MQ1_2_DAD1A; UIB cadascuna `{nom}_{rèp}_UIB1B` a la seva injecció; 5 buits / 6 trams; pic DOC
  MQ_2 **75,56** (76±1), PARADA **381,81** (382±1), KHP2 147,66 / 225,43 sobre el seu DAD;
  `delay_sequence` 44,46; MasterFile hash intacte. Sense l'arreglo: 4 checks fallen + excepció.
- BP (286, 287, 289, 292 CAL, 295, 299, 300, 304 CAL), versió vella vs nova, només lectura:
  **0 delays per injecció canviats** (la mediana idèntica), **0 fitxers reassignats** d'una
  injecció a una altra; només s'hi afegeix DAD (DAD1A) a injeccions que no en tenien
  (p. ex. 287: 34 → 42). `reassign_bp_by_dad254` no queda afectat.
- Suite completa → **127/127 OK** (tests de referència 309 inclosos).

**Pendent/dubtós:**
- El delay de seqüència de la 309 al continu (44,46, mesurat pel KHP sobre el rellotge) difereix
  0,8 min del de les hores (43,637): és el desfàs DOC−254 del pic KHP.
- No verificat a la GUI real: cal reobrir la Suite (la instància oberta porta el codi anterior).

---

## 2026-12-04 16:15 — Documentació: FLUX_DADES.md i WORKING_NOTES.md al dia

**Tasca:** els dos documents de context no recollien els canvis d'avui.

**Fitxers modificats:**
- `FLUX_DADES.md` — §1: el delay del 0-INFO inclou la fila `Net delay (Suite)` i es propaga a
  cada reimportació; PARADA; tests que reescriuen 4-TOC_CALC. §3: `import_from_manifest` ja
  carrega dades. §3b nova: continu de Verificar (construcció, BP vs COLUMN, emparellament
  exacte, buits, `doc_display_shift`). §4: confirmació explícita, `CAL_DELAY_IMPLAUSIBLE`.
  §5: el reset no toca el REGISTRY → el selector de Verificar el llegeix. §6: estat del Revisat,
  registre sense guarda, tests de referència.
- `WORKING_NOTES.md` — secció de la sessió (regressió, valors de referència 309, registre,
  continu, defenses, següent pas).

**Tests:** cap canvi de codi (no aplica).

**Pendent/dubtós:** `CLAUDE.md` «Feature status» no té entrada per a aquests canvis (són
correccions, no funcionalitats).

---

## 2026-12-04 17:10 — Traçabilitat (1/3): emparellador ÚNIC fitxer ↔ injecció

**Tasca (revisió externa):** hi havia almenys vuit llocs que emparellaven fitxers amb
injeccions, cadascun amb regles pròpies (subcadena, comodí `MOSTRA_*.CSV`, `_R1_DAD1A` que no
existeix…). Un sol emparellador, i ambigüitat = BLOCKER.

**Abans de canviar, contrast amb les dades** (scripts a scratchpad, només lectura):
- Noms 1-HPLC-SEQ vs noms de fitxer a 50 SEQ: la convenció Agilent de tandes (2a tanda de «MQ» →
  fitxers `MQ1_n`) és REAL (283, 282B, 284), no una suposició; i hi ha noms teclejats diferent
  (297: fitxer `KHP_2` per a `KHP2`) que cap regla estricta trobaria.
- Assignació nova vs manifest a **49 SEQ: 41 idèntiques**. 291/299: fals empat resolt donant
  prioritat al nom ÚNIC exacte (nivell 4) sobre l'original (3). Ambigüitats REALS que ara
  bloquegen en reimportar: **262 i 262B** (línies amb la mateixa mostra i Inj# duplicat),
  **282B, 283, 284** (dues tandes de MQ parsejades amb la mateixa clau: la 2a tanda ja
  trepitjava la 1a i la UIB `MQ1_UIB1B` anava a la primera MQ que arribava). 279B: el manifest
  vell no tenia UIB; la nova assignació (mateixa regla) sí que l'assigna.

**Fitxers modificats:**
- `hpsec_import.py`
  - Nou: `parse_injection_file_name`, `file_match_level` (nivells 4 nom únic / 3 nom original /
    2 nom base / 1 tandes Agilent; reprodueix la regla històrica), `assign_injection_files`
    (assignació GLOBAL: millor nivell primer; empat al mateix nivell → no s'assigna i es
    reporta; un fitxer mai a dues injeccions).
  - `import_sequence`: assignació abans del bucle; `IMP_AMBIGUOUS_FILE` per cada ambigüitat;
    `find_data_for_injection(..., assigned=...)` només llegeix l'assignat (no busca). Les dues
    còpies de la regla (UIB i DAD) substituïdes per l'emparellador únic.
  - DAD1A: ara `MOSTRA_N_DAD1A` (abans buscava `_R1`, no funcionava mai). 309: MQ rèp. 2 i MQ1
    tenen DAD (DAD1A).
  - `build_bp_continuous_dad254`: ja NO busca fitxers; llegeix l'assignació de la importació
    (`samples[...]`, per número de línia del 1-HPLC-SEQ). Línies que no són mostra (PARADA) →
    sense fitxers (són orfes). Eliminat `_index_continuous_files`.
  - Càrrega des del manifest (dos llocs): lector segons la FONT (abans llegia el DAD1A com a
    Export3d i l'etiquetava `export3d`); el fallback per subcadena (`sname in fname`) passa a
    l'emparellador únic amb nom exacte.
- `hpsec_warnings.py` — `IMP_AMBIGUOUS_FILE` (blocker).
- `hpsec_fair.py` — `_read_export3d_full(dad_path)` sense comodí; `_assigned_dad_path`: ruta de
  la rèplica o, si no n'hi ha, l'assignació del `import_manifest.json`. Llegeix la rèplica **DAD**
  seleccionada (abans la DOC).
- `test_robustesa_audit.py` — `test_emparellador_unic_309`, `test_emparellador_ambiguitat_i_prioritat`,
  `test_fair_sense_comodi`; `test_continu_309_…` adaptat (PARADA sense fitxers).

**Tests / verificació:**
- 309 reimportada: `MQ_1.CSV` només a MQ rèp. 1; `MQ1_2_UIB1B.CSV` a cap mostra (orfe); cap
  fitxer a dues mostres; tests de referència 309 OK (pic 22,75, delay 43,637).
- BP (286, 287, 289, 292, 295, 299, 300, 304): continu vell vs nou → **0 delays canviats, 0
  fitxers perduts, 0 moguts**.
- FAIR a 492 mostres analitzades: **0 fitxers perduts**; 69 canvien a la rèplica DAD seleccionada
  (abans s'exportava l'espectre complet de la rèplica DOC: error); 34 guanyen l'espectre complet
  (noms de fitxer ≠ nom únic, p. ex. `EX2-L-25-03_1` per a `EX2L2503`, que abans no es trobaven).
- Suite completa → **140/140 OK**.

**Pendent/dubtós:**
- En **reimportar** 262, 262B, 282B, 283 i 284 sortirà el BLOCKER (correcte: hi ha ambigüitat
  real). A 283/282B/284 cal, a més, resoldre la col·lisió de les dues tandes de MQ (problema de
  parseig anterior, no tocat).
- Els fitxers DAD1A sobrants no surten a `orphan_files.dad` (la detecció d'orfes de DAD només
  mira Export3d).
- La part «resol-ho a Importar» depèn de les columnes editables Fitxer UIB/DAD existents.

---

## 2026-12-04 17:45 — Traçabilitat (2/3): empremta de cada fitxer al manifest

**Tasca (revisió externa):** el manifest guarda per rèplica ruta, mida, mtime i sha256 de
cada fitxer; les etapes posteriors llegeixen l'assignació del manifest i no tornen a buscar;
avís si un fitxer canvia després d'importar.

**Fitxers modificats:**
- `hpsec_import.py`
  - Nou: `file_fingerprint`, `fingerprint_path`, `check_file_fingerprint`,
    `verify_manifest_files`, `file_change_anomalies`, `_replica_file_fingerprints`.
  - `generate_import_manifest`: per rèplica `files: {uib, dad}` amb `relpath` (relatiu a la
    SEQ), `size`, `mtime`, `mtime_ns`, `sha256`; `master_file.fingerprint` (DOC Direct). En
    tornar a desar sense reimportar es conserva l'empremta de la importació (si no, un fitxer
    canviat quedaria acceptat en silenci); assignació nova (import o manual) → empremta nova.
  - `import_from_manifest`: comprova les empremtes en carregar (`file_changes` +
    `IMP_FILE_CHANGED` a `warnings_structured`); UIB i DAD es llegeixen de la ruta del
    manifest, sense cap cerca (ni carpetes alternatives, ni `manual_file`, ni per nom). Si
    el fitxer no hi és: sense dades + avís. Manifest antic sense empremtes → cerca com abans.
  - `ensure_data_loaded`: també llegeix de la ruta assignada.
- `hpsec_warnings.py` — `IMP_FILE_CHANGED` (warning).
- `gui/widgets/process_wizard_panel.py` — `_detect_completed_stages`: Importar en "warning" si
  algun fitxer ha canviat/desaparegut (no es pot confirmar; cal reimportar).
- `FLUX_DADES.md` — §1b nova (emparellador únic + empremtes); §3b corregida (el continu ja no
  busca fitxers; s'havia quedat amb la descripció del punt anterior).
- `test_robustesa_audit.py` — `test_manifest_empremtes_309` (sobre una CÒPIA temporal de la 309).

**Dades:** 309 reimportada (ja estava en etapa Importar): manifest amb 10 empremtes de
fitxer + MasterFile. Hash dels CSV idèntic abans/després.

**Tests:** `test_manifest_empremtes_309` (camps presents; còpia idèntica sense canvis; només
mtime → no és canvi; 1 byte afegit → detectat amb «KHP2 R1 UIB»; Export3d mogut a CSV/ → «missing»
i NO es fa servir la còpia; redesar conserva l'empremta). BP 286/295/292 amb manifests antics:
0 canvis. Suite completa → **150/150 OK** (referència 309 inclosa).

**Pendent/dubtós:**
- Les altres SEQ no tindran empremtes fins que es reimportin (funcionen com abans).
- L'únic que escriu el MasterFile després d'importar és «Corregir delay», que reimporta
  després → no dona falsos positius. Si algú l'edita a mà, sortirà l'avís (és el que es vol).
- Els fitxers dels siblings (packs) es desen amb `relpath` `../ALTRA_SEQ/...`: no provat amb
  un pack real.

---

## 2026-12-04 18:20 — Traçabilitat (3/3): columnes de procedència a results_SEC.csv + taula

**Tasca (revisió externa):** columnes `doc_rows`, `uib_file` i `dad_file` a `results_SEC.csv` i
una taula de procedència visible a Verificar i Analitzar.

**Fitxers modificats:**
- `hpsec_import.py` — `manifest_provenance_rows(manifest, seq_path, changes)`: font única de
  procedència per rèplica (línia, `MasterFile:2-TOC:a-b`, fitxer UIB, fitxer DAD + font, estat
  de cada fitxer ok/changed/missing/«sense empremta», empremtes).
- `hpsec_fair.py` — 3 columnes noves (amb descripció al datapackage): `doc_rows` i `uib_file`
  de la rèplica DOC seleccionada, `dad_file` de la rèplica DAD seleccionada. `_load_manifest`
  compartit; la cache del manifest es buida a cada paquet (en una sessió de GUI es pot haver
  reimportat entre dos exports).
- `gui/widgets/provenance_table.py` (nou) — `ProvenanceTable`: taula només lectura (Mostra,
  Rèp, Línia, DOC, UIB, DAD, Font DAD); cel·la vermella si el fitxer ha canviat o no hi és,
  groga si el manifest és antic; tooltip amb mida/mtime/sha256; capçalera amb canvis, ambigus
  i orfes. Errors de lectura → missatge, mai excepció al panell.
- `gui/widgets/calibrate_panel/panel.py` — grup «Procedència de fitxers» (abans de l'Històric);
  es recarrega a cada `showEvent`.
- `gui/widgets/analyze_panel/panel.py` — secció plegable «Procedencia de fitxers» (sota QC);
  es recarrega a cada `showEvent`.
- `FLUX_DADES.md` §1b, `CLAUDE.md` (Feature status: traçabilitat).
- `test_robustesa_audit.py` — `test_procedencia_results_i_taula_309`.

**Tests:** paquet FAIR real (temporal) de la 309 amb MQ DOC=R1 / DAD=R2 →
`doc_rows=309_SEQ_MasterFile.xlsx:2-TOC:103-1251`, `uib_file=CSV/MQ_1_UIB1B.CSV`,
`dad_file=CSV/MQ_2_DAD1A.CSV`. CalibratePanel i AnalyzePanel construïts offscreen: 5 rèpliques,
MQ R1 → `MQ_1_UIB1B` / `Export3d/MQ_1.CSV`, orfe `MQ1_2_UIB1B` visible. 303 (manifest antic):
columnes plenes amb el nom de fitxer. Suite completa → **160/160 OK**.

**Pendent/dubtós:**
- Les SEQ analitzades abans d'avui tenen el FAIR antic sense aquestes columnes fins que es
  torni a exportar; amb manifest antic les columnes porten el nom (sense carpeta) i el DAD1A no
  hi és (no s'importava) fins que es reimporti.
- La taula no permet editar l'assignació: per resoldre una ambigüitat es fan servir les
  columnes Fitxer UIB/DAD d'Importar (ja existents).
- La Suite oberta (procés b1xvrmeal) té el codi vell: cal reiniciar-la per veure-ho.

---

## 2026-12-10 — Verificar: vistes del continu (per injecció, taula KHP, finestres, procedència)

**Tasca:** 7 millores del continu d'alineació de Verificar: (1) vista per injecció amb
0 = injecció; (2) taula KHP amb números; (3) finestra DOC assignada i límits d'integració
dibuixats; (4) fitxers a la vista i marca «sense DAD/UIB»; (5) escala que no s'aplasta per
la PARADA/controls; (6) delay aplicat i origen al títol; (7) eix en min des de la 1a
injecció + hora real.

**Fitxers modificats:**
- `hpsec_import.py` — `build_bp_continuous_dad254`: camps additius per injecció (`line`,
  `sample`, `replica`, `doc_rows`, `uib_file`, `is_sample_line`) i a l'alineació
  (`delay_sequence_source`, `delay_expected_source`, `t0_clock`). Cap càlcul canvia.
- `gui/widgets/calibrate_panel/alignment_view.py` (nou) — dibuix pur sobre Figure:
  `draw_continuous`, `draw_injections`, `khp_rows`, `delay_summary`, `delay_source_text`.
- `gui/widgets/calibrate_panel/panel.py` — selector de vista (Continu / KHP / cada
  injecció), taula KHP + línia «esperat / mesurat / diferència», `_khp_integration_limits`
  (índexs de pic de `khp_data_direct` → rellotge), cache amb les dades completes per
  injecció. El dibuix vell del continu se substitueix per `alignment_view`.
- `FLUX_DADES.md` §3b, `test_robustesa_audit.py` (`test_vistes_alineacio_verificar_309`).

**Tests:** suite completa → **172/172 OK** (12 checks nous a la vista d'alineació).

**Verificació amb dades reals:**
- 309 COLUMN: KHP2 R1/R2 pic 254 = pic DOC = 21,93 min amb el delay aplicat (44,46,
  mesurat); amb el delay per hores (43,64) el DOC quedaria +0,82 min. Límits d'integració
  KHP 17–26 min des de la injecció (envolten el pic). PARADA (línia 6) etiquetada
  «(no mostra)» i fora de l'escala → DOC retallat per dalt i dit al peu.
- 292 BP (SEQ_CAL): 12 rèpliques KHP, DOC−254 entre −0,02 i +0,05 amb el delay aplicat;
  amb l'esperat +0,32…+0,39 excepte **KHP5 R2: delay mesurat 3,42 (−0,21)**, la resta
  3,96–4,03; al panell es veu un DOC ample/aplanat en aquesta rèplica.

**Pendent/dubtós:**
- Límits d'integració només per a les rèpliques que porta el resultat de calibració (a la
  292 només KHP5 R1).
- Observat (no tocat): a la 292 BP la UIB surt ~3,6 min més tard que el 254 al continu
  (a la 309 COLUMN coincideix). El dibuix de la UIB no ha canviat; cal mirar si és
  l'origen de temps dels CSV UIB en BP.
- La Suite oberta té el codi vell: cal reiniciar-la.

---

## 2026-12-10 — 309: delay erroni restaurat; COLUMN sense «Corregir delay»; PARADA; tests fora de Dades3

**Incident (09:13):** en COLUMN, el diagnòstic de delay de Verificar oferia «Corregir delay»
amb `delay − shift_direct`. `shift_direct` es mesura a l'eix de la finestra DOC (comença
~1,45 min abans de la injecció): a la 309 donava −2,27 en lloc de −0,82. La usuària va
acceptar la proposta → `Net delay (Suite) = 45,906` al 0-INFO i 4-TOC_CALC regenerat →
pic DOC del KHP a 20,48 (1,45 min ABANS del 254). El llindar implausible (3 min) no saltava.

**Dades restaurades:**
- `309_SEQ_MasterFile.xlsx` ← `…_backup_20261210_091332.xlsx` (estat just abans del clic);
  l'erroni guardat com `309_SEQ_MasterFile_ERRONI2.xlsx`. Delay vigent 43,637 (hores).
  Referència 309: pic DOC 22,75 / 254 21,93 / 1149 punts / delay 43,637 → OK; ERRONI2 falla
  (DOC 20,48, delay 45,906). 309 reimportada (manifest nou).
- `REGISTRY/QC_History.json`: tretes 4 entrades 309 escrites per les MEVES proves
  (09/12 20:33, 20:34; 10/12 08:52 ×2). Còpia: `QC_History.json.bak_20261210_proves_claude`.
  L'entrada de les 09:12:40 (GUI de la usuària, abans del clic) es conserva.
- També escrit per les meves proves del 09–10/12 (no restaurat, recalculat igual):
  `292_SEQ_CAL_BP/CHECK/data/calibration_result.json` i `khp_measured_delay.json` (08:54),
  `KHP_History.json` (mateixes entrades 292/309 reescrites, sense duplicats),
  `Samples_Index.json`. `Calibration_Reference.json` no s'ha tocat.

**Fitxers modificats:**
- `gui/widgets/calibrate_panel/panel.py` — `_update_delay_diagnostic`: en COLUMN mai botó
  d'escriure delay; mostra delay del MasterFile, mesurat pel KHP en rellotge (continu) i
  diferència. El BLOCKER implausible es manté. BP sense canvis.
- `hpsec_import.py` — `split_parada_files`: els fitxers d'una línia PARADA ({NOM}_{N}, N =
  ordre d'aparició incloent la PARADA) surten dels orfes (i del matching de suggeriments)
  a `parada_files` (resultat + manifest) + avís informatiu. `parse_injections_from_masterfile`
  deixa `master_data["parada_lines"]`.
- `gui/widgets/process_wizard_panel.py` — avisos informatius (no demanen nota): «mètode
  PARADA», «4-TOC_CALC recalculat», «Fitxers de la PARADA». Abans la 309 (0 mostres amb
  avisos) obligava a escriure una nota en avançar.
- `gui/widgets/provenance_table.py` — resum mostra els fitxers de la PARADA a part.
- `test_robustesa_audit.py` — `_SandboxSeq` (còpia temporal SEQ + REGISTRY, registre de la
  config redirigit en memòria); 303, 291 i vistes d'alineació hi passen; **guarda global**:
  la suite falla si canvia l'mtime de qualsevol fitxer de Dades3 (abans: 291 i 303 MasterFile
  + Samples_Index reescrits a cada execució). Tests de l'orfe MQ1_2 → fitxer de la PARADA.

**Tests:** suite completa → **173/173 OK**, guarda Dades3: 0 fitxers canviats.

**Pendent:**
- Alineació UIB/DOC per mesura amb el KHP (regla de la revisió del 10/12: mesurar, no
  suposar; origen del CSV només per avisar; un ajust una vegada; sense KHP → «alineació no
  mesurada»). 292: UIB 3,6 min tard al continu.
- Marcar rèpliques amb delay > 0,3 min de la mediana (292 KHP5 R2 3,42; KHP05 R1 −0,64 a
  khp_measured_delay.json). BLOCKER KHP fora ±25 %. Calibració per règim.
- Decisió de la usuària: 309 delay per hores (43,64, DOC +0,82 del 254) o mesurat (44,46).

---

## 2026-12-10 — Alineació al 254: UIB mesurada amb el KHP; BP amb un sol delay (etiquetes)

**Tasca (revisió externa 10/12):** mesurar, no suposar. Retard UIB i delay DOC per
seqüència amb els KHP; l'origen del CSV UIB només per avisar; un ajust una vegada; sense
KHP «no mesurada»; en BP la finestra només decideix files i l'alineació la fa el KHP, sense
tocar senyals (àrees idèntiques, diferència zero).

**Fitxers modificats:**
- `hpsec_import.py` — `measure_uib_offset`, `measure_doc_delay`, `bp_time_offsets` (+
  constants `UIB_FLUSH_EXPECTED_MIN`, `ALIGN_OUTLIER_MIN`, `UIB_EXPECTED_TOL_MIN`).
  `build_bp_continuous_dad254`: per injecció `uib_t0`, `uib_peak_rel`; el continu UIB es
  desplaça pel retard mesurat; `uib_alignment` a l'alineació.
- `hpsec_analyze.py` — `analyze_sequence` (BP): `t_offset_direct_min`/`t_offset_uib_min` per
  rèplica (+ `provenance.alignment`), `result["time_alignment"]`, avisos de rèpliques a
  > 0,3 min de la mediana, «no mesurada», UIB vs esperat. Cap càlcul canvia.
- `gui/widgets/calibrate_panel/panel.py` — vista de Verificar: files DOC vigents (en BP
  `reassign_bp_by_dad254` canvia les finestres després de construir el continu).
- `FLUX_DADES.md` §3c (nou), `test_robustesa_audit.py` (`test_bp_etiquetes_temps_254`).

**Verificació (còpies temporals):**
- 292 BP (UIB en cru, rellotges iguals): delay DOC 3,975 (12 KHP), retard UIB 3,62 (12 KHP).
  11 KHP amb DOC i UIB a ≤ 0,05 min del 254. KHP5 R2 marcat (delay 3,42; UIB 4,24; DOC a
  0,54 i UIB a 1,75 després d'etiquetar). KHP05 R1: el −0,64 de `khp_measured_delay.json`
  era la seva FINESTRA (col·locada diferent), no la injecció; etiquetat cau a 1,07.
- 300 / 308 BP (UIB ja corregida): retard UIB 0,08 / 0,29 → UIB a 1,12 / 1,11 (254 1,09).
  DOC **no mesurat**: rellotges HPLC/TOC desfasats (−10 / +40 min) → la cerca del pic TOC
  (limitada a cadència − 1) no troba res. DOC sense etiqueta i avís.
- Àrees i límits (`area`, `area_uib`, `peak_left_idx`, `peak_right_idx`) codi vell vs nou:
  292/300/308, 49 rèpliques, **0 diferències**. El test ho repeteix a la 292 (amb/sense).
- COLUMN `apply_shift` (no tocat, 309, −2,27 min): pic KHP +0,015 % / −0,001 %, màxim
  −0,05 %, àrea total de finestra +0,3…+0,8 %, MQ pic −0,37 %.

**Tests:** suite completa → **180/180 OK**, guarda Dades3: 0 fitxers canviats.

**Pendent:**
- Cerca del pic TOC amb rellotges desfasats (300, 308): arreglar fa funcionar
  `reassign_bp_by_dad254` per primera vez en aquestes SEQ → canvien finestres i àrees BP.
  Decisió de la usuària.
- Consumidors de temps BP: gràfics d'Analitzar i columnes de temps del FAIR han de sumar
  `t_offset_*` (ara només el continu de Verificar és al 254).
- BLOCKER KHP fora ±25 %; calibració per règim; decisió delay 309 (hores vs KHP).

---

## 2026-12-10 (2) — Delay DOC amb rellotges desfasats (només etiqueta) + proposta BP idempotent + guarda de finestra

**Tasca (revisió externa 10/12, punts 1–3):** (1) mesurar el delay DOC quan els rellotges
HPLC/TOC estan desfasats, només per a l'etiqueta, sense canviar finestres; (2) taula
d'àrees finestres nominals vs reassignades en les dues direccions; (3) 309: es queda el
delay per hores (43,637); no s'escriu res.

**CORRECCIÓ de l'entrada anterior:** la comparació «àrees i límits idèntics, 49 rèpliques,
0 diferències» era BUIDA: llegia `area`/`area_uib`/`peak_left_idx`, camps que no existeixen
a la rèplica BP (tot `None`). Refeta amb els camps reals (`areas`, `areas_uib` per fracció
+ `peak_info` àrea/límits): 292/300/308, 7.497 valors, **0 diferències**. El test ara
compara 2.224 valors de la 292 (abans era trivialment cert).

**Fitxers modificats:**
- `hpsec_import.py` — `build_bp_continuous_dad254`: `delay_clock`/`t_toc_peak_clock` (cerca
  simètrica al voltant de l'esperat, marge < mitja cadència); `delay_real` (governa
  `reassign_bp_by_dad254`) sense canvis. `measure_doc_delay` usa `delay_clock` +
  `physical_delay_min`. `bp_time_offsets`: sense etiqueta DOC si la finestra no conté el
  pic de la seva injecció (`window_misses_own_peak`).
- `hpsec_analyze.py` — avís «DELAY DEL 0-INFO INCORRECTE» (finestres afectades, vigent vs mesurat).
- `gui/widgets/calibrate_panel/panel.py` — proposta «Corregir delay» en BP = delay net
  mesurat en rellotge (`measure_doc_delay`); abans −shift de la finestra (no és un delay).
- `FLUX_DADES.md` §3c, `test_robustesa_audit.py` (`test_bp_delay_idempotent_308`; 308 a
  `test_bp_etiquetes_temps_254` amb delay escrit explícitament a la còpia).

**Verificació (còpies temporals):**
- 300: delay físic 3,15 min (revisora: 3,13–3,16). 308 (hores 43,637): mesurat 44,54;
  KHP2 DOC 1,09 i UIB 1,11 vs 254 1,09.
- Idempotència 308: proposta 44,542 → aplicada → 2a proposta 44,542 (Δ 0,000); finestres
  amb el seu pic 0/18 → 18/18. Mateix resultat a la 277 (62,570; 0/22 → 22/22).
- **Delays falsos a Dades3** (cap finestra conté el pic de la seva injecció):
  `277_SEQ_BP` Net delay (Suite) = −0,76 (hores 62,64, mesurat 62,57) i `308_SEQ_BP`
  = −2,45 (hores 43,637, mesurat 44,54). Origen probable: correcció per nearest-peak del
  04/12 (aliasing). La 308 de OneDrive (05/11) no té la fila. 307 (45,36) i 287/289: OK.
  **NO restaurat** (permís denegat): decisió de la usuària.
- **Incident:** a les 11:23 vaig executar una comprovació directament sobre Dades3
  (`import_from_manifest` + `ensure_data_loaded`), que va regenerar el 4-TOC_CALC del
  `308_SEQ_MasterFile.xlsx` (amb el delay −2,45 vigent). 1-HPLC-SEQ i 2-TOC idèntics a
  OneDrive. És la mateixa regeneració que fa la Suite en carregar.

**Taula finestres nominals vs reassignades (àrea del pic DOC, `peak_info.area`):**
- KHP: |Δ| ≤ 0,5 % excepte 292 KHP01 R2 −18,7 % i KHP025 R1 +8,6 % (pics petits).
- Mostres 308: |Δ| mediana ~1 %, màx 3,5 % (LQ4173 R2).
- Blancs: grans diferències. 308 MQ3 R2 3.119 → 2,7 i MQ2 R2 4.258 → 77 (la finestra
  nominal hi posa el pic d'un KHP veí); 292 MQ2 R2 −48,7 %; 300 MQ3 R1 −24,6 %.
- Àrea total de finestra: canvia més (±1–14 % a mostres, fins −74 % a blancs).

**Tests:** suite completa **186/186 OK**, guarda Dades3: 0 fitxers canviats.

**Pendent:** decisió finestres (taula); restaurar 277/308 al delay per hores; aplicar
etiqueta a Analitzar i FAIR (BP); BLOCKER KHP ±25 %; calibració per règim.

---

## 2026-12-10 (3) — Barrit de delays escrits, restauració 277/308, canvi d'enfocament

**Tests:** suite completa 189/189 OK, guarda Dades3: 0 fitxers canviats.

**Barrit (només lectura, 54 MasterFiles de Dades3; 257 il·legible):** 6 amb fila
`Net delay (Suite)`:

| SEQ | Suite | hores | dif | fitxer |
|---|---|---|---|---|
| 277_SEQ_BP | −0,76 | 62,637 | −63,40 | 04/12 12:03 |
| 287_SEQ_BP | 6,5206 | 3,637 | +2,88 | 04/12 09:36 |
| 288_SEQ | 5,0659 | 2,637 | +2,43 | 03/12 18:25 |
| 289_SEQ_BP | 6,546 | 3,637 | +2,91 | 04/12 09:36 |
| 307_SEQ_BP | 45,36 | 44,637 | +0,72 | 04/12 13:40 |
| 308_SEQ_BP | −2,45 | 43,637 | −46,09 | 10/12 11:23 (escrit 04/12) |

Mesurat pel KHP (còpies): 277 62,57; 287 3,58; 288 3,62; 289 3,41; 307 44,31; 308 44,54.
277 i 308: cap finestra amb el seu pic. 287/289/307: totes les finestres amb el seu pic
(en BP la reassignació ho compensa). 288 (COLUMN): 5,07 = mesurat 3,62 + 1,45 (marge
previ sumat dues vegades, com el 45,9 de la 309). NO tocats.

**Restauració (permís de la usuària, només 277 i 308):** `hpsec_delay.restore_original_delay`
(nova): còpia `<stem>_ERRONI_delay.xlsx`, esborra la fila `Net delay (Suite)`, regenera
4-TOC_CALC amb el delay original. 277: −0,76 → 62,637 (B12); 308: −2,45 → 43,637 (hores).
Empremta 1-HPLC-SEQ / 2-TOC idèntica abans/després (277 9449414e7d2d / 832937d8881c;
308 3882bdcc6c5d / 97504b70cdee). Provat abans en còpia: finestres amb el seu pic 22/22 i
18/18. Refactor: el bloc de 4-TOC_CALC d'`update_masterfile_delay` passa a
`_rewrite_toc_calc` (comportament igual). Test `test_restore_original_delay_308`.

**Provat i DESFET (no commitejat):** ancoratge únic de finestres BP per KHP. Canvis ±1
fila a quasi tot; 292 KHP5 R2/MQ2 +8 files; 308 MQ3 R2 de 26 files a 165 (el seu "pic 254"
era a 14,9 min = injecció següent). Desfet per canvi d'enfocament (revisora): no més
arranjaments al retall per finestres.

**Correcció:** a l'entrada (2) vaig dir que la finestra nominal de 308 MQ3 R2 recollia el
pic d'un KHP veí. No verificat i fals: el TOC no té cap pic prominent en aquella finestra;
el 2,7 venia d'una finestra reassignada de 26 files.

**Canvi d'enfocament:** `PLAN_CONTINUO_UNICO.md` — continu únic en hora real, un
desplaçament per seqüència (KHP vs 254) per DOC i UIB, tall amb minut 0 a la injecció igual
a COLUMN i BP, cap delay escrit al MasterFile. Pla, sense codi; comparació en paral·lel a
292/300/308/309 abans de substituir.

**Incident:** l'11:23 vaig regenerar el 4-TOC_CALC de la 308 executant una comprovació sobre
Dades3. Regla: comprovacions sempre sobre còpia (`_SandboxSeq`).

---

## 2026-12-10 (4) — Comprovacions de línia base DOC (3 avisos) + tram previ −2…0 a COLUMN i BP

**Tasca (revisió 10/12):** el tram −2…0 min és línia base en COLUMN (303/306/309) i en BP
(292/300/308, mesurat per la revisora); mateixa regla als dos modes, sense passar de 0.
Tres comprovacions amb avís, llindar com a paràmetre, valors per injecció en CSV.

**Fitxers:**
- `hpsec_baseline_checks.py` (nou) — sobre el continu DOC encaixat al 254 amb el delay KHP
  (sense KHP: esperat + "no mesurada"). Per injecció: base (mediana −2…0), soroll, arrissat
  (p95−p5), pendent del tram previ, cua (−4…−2 vs base), final (darrers 2 min) − base,
  posterior (2–8 min, només COLUMN) − base, fracció a prop i tram seguit més llarg lluny.
  tol = max(tol_abs 10, 5·soroll, 3 %·base). Avisos: (1) blanc amb tram lluny > 5 min;
  (2) |final − base| > max(20, 5 %·base); (3) COLUMN |posterior − base| > max(20, 3 %·base).
  Línies PARADA es registren però no avisen.
- `hpsec_config.py` — secció `baseline_checks` (tots els llindars).
- `hpsec_analyze.py` — `result["baseline_checks"]` + avisos "Línia base: …" (COLUMN i BP).
  Cap àrea ni senyal canvia.
- `_verificacio/verifica_linia_base.py` + `_verificacio/linia_base.csv` (104 injeccions:
  303, 306, 309, 298, 292, 300, 308; sobre còpies).
- `PLAN_CONTINUO_UNICO.md` — tram previ −2…0 als dos modes, integració pot començar a 0,
  arrissat dels blancs al costat de l'àrea.
- `test_robustesa_audit.py` — `test_linia_base_checks`.

**Resultats (mesurats):**
- Reprodueix els casos de la revisora: 303 KHP2 R2 posterior +1.560 (ella −1.552, signe
  invers); 306 KHP025 R2 +92 i KHP05 R2 +63 (ella −92/−62); 308 MQ1 R1 (blanc després de
  KHP) pendent −10,1 ppb/min (ella 10).
- Avisos: 303 14, 306 19 (escaló GRAD: replà ~300 / ~600 ppb entre els min 40 i 70 a totes
  les injeccions), 309 3 (només MQ R1/R2, inici de seqüència), 298 0, 292 0, 300 0, 308 3
  (MQ3 R1/R2, inici de seqüència).
- 298 (règim antic, base 32 ppb): replà de 6–8 ppb entre els min 40 i 70 a totes les
  injeccions, per sota del llindar (10). No interpretat.
- Arrissat blancs BP: 300 1–5 ppb, 308 2–19 ppb.
- Amb tol = 5 ppb fix (primera prova) la 309 donava avisos a tots els blancs: per això el
  terme relatiu (3 %·base).

**Tests:** suite completa **196/196 OK**, guarda Dades3: 0 fitxers canviats.

**Pendent:** etiqueta a Analitzar i FAIR (BP); BLOCKER KHP ±25 %; calibració per règim;
implementar el pla de continu únic (en paral·lel) si la usuària el valida.

---

## 2026-12-10 (5) — Delay KHP sense acord = BLOCKER; blancs per àrea; àrees de fons al CSV

**Tasca (revisió 10/12, verificació externa del CSV):** 292/300/306/308/309 coincideixen
amb les mesures crues; la 303 no (−7,724 vs −6,46).

**(1) 303 — rèpliques KHP en desacord.** Per rèplica: KHP2 R1 −8,92 (pic 254 a 15,42 min,
alçada 2,4: sense pic de patró), KHP2 R2 −6,52 (revisora −6,46); hores −7,363. El −7,724
era la mitjana de les dues. `measure_doc_delay`: regla d'acord — es queden les rèpliques a
≤ 0,3 min de la mediana; cal ≥ 2 i la meitat (una sola rèplica val). Sense acord: delay
esperat, `measured=False`, i si alguna rèplica s'aparta > 0,5 min (`DELAY_HOURS_TOL_MIN`)
de les hores → BLOCKER a l'import (`IMP_KHP_DELAY_DISAGREE`, hpsec_warnings). 292: 11/12
(KHP5 R2 fora) → 3,975 sense canvi; 309 2/2 → 44,461 sense canvi.
Bug meu corregit abans del commit: `create_anomaly` dins `import_sequence` quedava com a
nom local (import posterior a la mateixa funció) → l'anàlisi BP de la 303 petava.

**(2) Sense sòl de 10 ppb; blancs per àrea.** `tol_abs` 2 ppb (llindar de l'altra versió,
recollit). Comprovació (1) ara en àrea: |àrea lluny de la base| d'un blanc > 25 %
(`blank_area_max_pct`) de l'àrea del KHP de menor concentració de la SEQ (mediana de
rèpliques amb pic vàlid); sense KHP, l'àrea de `blank_ref_ppm_fallback` (1 ppm) per la
calibració activa. 298: els 3 blancs avisen (37–51 % del KHP2, àrea 638).

**(3) CSV:** `area_total`, `area_32_77` (COLUMN), `area_far`, `khp_ref_area`,
`blank_area_pct_khp` per injecció. `_verificacio/verifica_linia_base.py` ara passa per
l'anàlisi (mateixa referència que la Suite); 8 SEQ (+293_SEQ_CAL), 120 injeccions.

**Pes del fons (àrea 32–77 min / àrea total, mediana):**
| SEQ | àrea 32–77 | mostres | KHP |
|---|---|---|---|
| 303 | 9.239 | 68 % | 49 % |
| 306 | 18.765 | — | 79 % |
| 309 | 118 | — | 0 % |
| 298 (règim antic) | 263 | 27 % | 36 % |
| 293_SEQ_CAL (règim antic) | 319 | — | 56 % |
298 LQ0468: total 1.100 / 32–77 293 (revisora 425 / 1.100 pic/total). KHP2 298: 319 per
ppm (revisora ~300). Confirma la correcció de la revisora: l'escaló també pesa en el
règim antic (DOC total i LMW de COLUMN GRAD).

**Neteja:** worktree `baseline-checks` + branca `worktree-baseline-checks` (c696576) i els
seus CSV a `_verificacio/` eliminats; queda la carpeta buida (bloquejada pel procés).

**Tests:** suite **199/199 OK**, guarda Dades3: 0 fitxers canviats.

---

## 2026-12-10 (6) — Rèpliques KHP sense pic de patró no compten; tria de rèplica a Verificar

**CORRECCIÓ de l'entrada (5):** vaig suggerir que la recta de columna antiga podia portar el
fons a dins. No: la calibració activa (`CAL_20260626_092621_DIRECT`, REG_20260129) té
rf 793,9 → 318 per ppm a 400 µL = àrea del PIC sol del KHP (298: 319/ppm), intercept 28,88
(si portés el fons rondaria 300). La incoherència és **pic a la recta vs àrea total a les
mostres**: a la 298 el fons (32–77 min) és ~27 % de l'àrea total de les mostres. Afecta
LMW (32–78,65) i DOC total de COLUMN GRAD; BioP/HS/BB/SB acaben abans del min 32.

**Regla del delay DOC (revisió):**
- Rèplica KHP vàlida només si té pic de 254 de patró: alçada/conc ≥ 25 % de la típica de la
  SEQ (`KHP_MIN_HEIGHT_FRAC`) i retenció a ≤ 1 min de la típica (`KHP_MAX_RT_DEV_MIN`).
- Una sola vàlida → s'usa, avís «una sola rèplica». BLOCKER només si s'aparta > 2 min
  (`DELAY_HOURS_TOL_MIN`, abans 0,5) de les hores, o vàlides en desacord fora d'aquest marge.
- Sortida sempre: tria de la usuària a Verificar (`CHECK/khp_delay_choice.json`), que mana.
- 303: KHP2 R1 no compta (pic 254 = 11 % del típic, a 15,4 min) → delay −6,525 (R2,
  revisora −6,46), avís, sense BLOCKER. 292 (11/12) i 309 (2/2) sense canvi.

**Fitxers:** `hpsec_import.py` (`_khp_replica_validity`, `measure_doc_delay`,
`apply_khp_delay_choice`, `save_khp_delay_choice`, `khp_delay_messages`; aplicat a l'import
i a `ensure_data_loaded`), `hpsec_warnings.py` (IMP_KHP_DELAY_DISAGREE: text i acció),
`gui/widgets/calibrate_panel/panel.py` (columna «Compta per al delay», resum amb la mateixa
regla, botons «Usar la rèplica seleccionada per al delay» / «Treure la tria»),
`FLUX_DADES.md` §3c, `test_robustesa_audit.py` (`test_delay_khp_validesa_303`, GUI offscreen).

**Tests:** suite **205/205 OK**, guarda Dades3: 0 fitxers canviats.

**Pendent:** decisió sobre l'àrea de les mostres de COLUMN GRAD (pic vs total); etiqueta a
Analitzar i FAIR (BP); BLOCKER KHP ±25 %; calibració per règim; pla de continu únic.

---

## 2026-12-10 (7) — Salt de línia base: mesurat als blancs, en ppm equivalents, exportat amb nota

**Tasca (revisió 10/12):** exportar LMW i DOC total amb nota (no buidar). Salt mesurat als
blancs, en ppm equivalents, llindar configurable; marca i columnes a tots els lliuraments.

**Mesura (`measure_baseline_step`, hpsec_baseline_checks; COLUMN):**
- Blancs vàlids: no PARADA i àrea 32–77 a ≤ 25 % de la mediana dels blancs de la SEQ
  (`salt_blank_agree_pct`). 298: MQ inicial (186) fora; MQ1 266,5 i MQ2 259,2 (revisora 267 i
  259). Sense blancs vàlids: KHP (zona 32–77, fora del pic), dit a la nota.
- `salt_area` = mitjana de l'àrea 32–77 sobre la base dels vàlids.
- Minuts X–Y mesurats per SEQ: tram seguit més llarg (≥ 10 min) del perfil mitjà suavitzat
  per sobre del punt mig p10–p90 de la finestra; salt detectat si p90 − p10 > tol.
- Àrea del KHP per ppm: pendent dels KHP vàlids (≥ 2 conc.) o mediana/conc. (1 conc.). Fora
  els KHP sense pic de patró; fora els d'avís previ/posterior si n'hi ha de nets (si no, es
  fan servir marcats); sense KHP, calibració activa (rf·vol/1000).
- `flag_salt_linia_base` = salt detectat i `salt_ppm_eq` > 0,1 (`salt_ppm_eq_max`).
- Nota: «Salt de línia base entre els minuts X i Y (canvi de cabal del mètode): LMW i DOC
  total inclouen un fons equivalent a Z ppm.»

**Resultat (`_verificacio/salt_linia_base.csv`):**
| SEQ | blancs vàlids | salt_area | minuts | àrea KHP/ppm | salt_ppm_eq | marca |
|---|---|---|---|---|---|---|
| 293_SEQ_CAL | MQ R2, MQ2 R1/R2 | 297,8 | 44–72 | 300,5 (pendent 12 KHP) | 0,99 | sí |
| 298 | MQ1, MQ2 | 262,9 | 44–74 | 319,1 (KHP2) | 0,82 | sí |
| 303 | MQ1 R1/R2, MQ2 R2 | 8.895,6 | 43–72 | 5.984 (KHP2 R2, amb avís) | 1,49 | sí |
| 306_SEQ_CAL | MQ R2, MQ2 R1/R2, MQ3 R2 | 17.047,1 | 43–72 | 3.339,7 (pendent 8 KHP) | 5,10 | sí |
| 309 | MQ1 R1 | — (sense salt) | — | 1.586 | — | no |
303: l'únic KHP vàlid (R2) té avís previ/posterior; sense ell quedaria la recta del règim
inicial (318/ppm → 28 ppm, no creïble). 309: la seva àrea 32–77 (228 = 0,14 ppm) és desplaçament
de base, sense salt (perfil pla, p90−p10 < tol) → reportat com a `ref_area_32_77`, no com a salt.

**On viatja:** `analysis_result.json` (`baseline_step` de SEQ + per mostra; ara també
`baseline_checks`), `results_SEC.csv` (salt_area, salt_ppm_eq, flag_salt_linia_base,
salt_note just després de doc_lmw_pct), `Samples_Index.json` (per aparició), PDF († a A_DOC i
ppm + nota al peu; nota a la pàgina de fraccions; no al KHP, que mostra el pic sol).
`Samples_History.json` no l'escriu cap codi; la Suite no genera Excel (FAIR + PDF).

**Fitxers:** hpsec_baseline_checks.py, hpsec_config.py (4 paràmetres `salt_*`),
hpsec_analyze.py, hpsec_fair.py, hpsec_samples_db.py, hpsec_reports.py,
_verificacio/verifica_linia_base.py, FLUX_DADES.md, test_robustesa_audit.py
(`test_salt_linia_base`: 298 i 309 d'anàlisi a JSON, FAIR, índex i PDF).

**Tests:** suite **220/220 OK**, guarda Dades3: 0 fitxers canviats.

---

## 2026-12-11 — Salt 303: KHP amb avís reintegrat al continu; Samples_History mort eliminat

**Tasca (revisió 11/12):** a `salt_linia_base.csv` la 303 donava 5.984 d'àrea KHP per ppm; la
revisora mesura ~5.300 d'àrea al continu cru (2.650/ppm).

**Causa:** `khp_area_per_ppm` feia servir `peak_info.area` de l'anàlisi (KHP2 R2: 11.969,
límits 19,55–23,02 min, base escalar 731,4 de l'import). Però l'anàlisi de la 303 aplica
`shift_direct_min` = +15,22 min a tota la SEQ (alineació DOC↔254 del KHP a la calibració):
el màxim de la traça tallada per hores és un pic de 6.480 que al continu (delay −6,52) cau
~3,5 min després de la injecció (el mateix del tram posterior +1.558), i és aquest el que
s'integra a 21 min. El pic KHP real, al continu amb base local: 4.956 (19,55–23,02) – 5.390
(18–26). La Suite ja ho bloqueja a Verificar: `CAL_DELAY_IMPLAUSIBLE` (+15,22 > 3 min).

**Canvi:** un KHP amb avís de línia base (previ/posterior) no s'usa amb l'àrea de l'anàlisi:
`khp_peak_area_local` el reintegra al continu, base lineal entre medianes de 0,5 min fora
de [t254 − 3, t254 + 5] (`khp_local_before/after_min`). Si no es pot: `salt_ppm_eq` buit,
marca igualment i nota «KHP no fiable, sense ppm equivalents».
303: 2.694 per ppm → **3,30 ppm** (abans 1,49). La resta de SEQ sense canvi (293 0,99; 298
0,82; 306 5,10; 309 sense salt).

**Neteja:** `SAMPLES_HISTORY_FILENAME` i `get_samples_history_path` (hpsec_calibrate, cap
cridador) eliminats; menció a hpsec_config corregida (REGISTRY: KHP_History, QC_History,
Samples_Index). `Samples_Index.json` real (10/12 09:22) no porta encara la marca: s'actualitza
en reanalitzar cada SEQ.

**Fitxers:** hpsec_baseline_checks.py, hpsec_analyze.py, hpsec_calibrate.py, hpsec_config.py,
FLUX_DADES.md, test_robustesa_audit.py (`test_salt_linia_base` + 303).

**Tests:** suite **228/228 OK**, guarda Dades3: 0 fitxers canviats.

---

## 2026-12-11 (2) — Tests fiables: parxe restaurat, sense dades = FALLA, recompte real, 309 sobre còpia

**Tasca (revisió 11/12):** «els tests no són de fiar».

1. `test_atomic_write_and_cache_poisoning` substituïa `hc.get_calibration_reference_path` (i
   `_atomic_write_json` si una comprovació petava) i no la restaurava; `test_regims_instrumentals`
   en "restaurava" la ja parxejada. Ara try/finally amb les originals + check
   «get_calibration_reference_path restaurada».
2. Test de dades reals sense la seva carpeta = **FALLA** (`_sense_dades`), no «saltat»: 16 llocs,
   + el bloc 298 de `test_seq_date…` i l'ERRONI de la 309 (abans queien en silenci o en un valor
   registrat). Resum final: tests executats / sense dades / saltats / sense comprovació, i
   comprovacions passades / fallades / fallades conegudes. Verificat apuntant DADES3 a una
   carpeta inexistent: cada test compta com a FALLA.
3. Nou `test_quantificacio_khp_309_recta_activa`: quantifica de veritat el KHP2 (2 ppm) de la
   309 (còpia) amb la recta activa real `CAL_20260626_092621_DIRECT` (règim inicial), 400 µL,
   àrea total 3.675 → **11,48 ppm**. Fallada CONEGUDA (`known_failure`): fixa el valor d'avui;
   si canvia, FALLA per revisar. Pendent: calibració per règim.
4. Sobre còpia temporal (`_SandboxSeq`, opció `keep_erroni`): ref 309, delay implausible,
   Verificar continu 309, continu 309, emparellador 309, procedència 309, PARADA 309 i l'historial
   de la 298.

**Recompte real:** 39 tests executats, 0 sense dades, 0 saltats, 0 sense comprovació;
232 comprovacions: 231 passades, 0 fallades, 1 fallada coneguda. Guarda Dades3: 0 canvis.

---

## 2026-12-11 (3) — CLAUDE.md reestructurat (sense tocar codi)

- «Feature status», «Research / Exploration», «TODO» i «Known bugs» mogudes tal qual a
  `ESTAT_FUNCIONALITATS.md` (326 línies); CLAUDE.md passa de 398 a 79 línies, amb un punter.
- Instruccions 2 i 4 apunten a ESTAT_FUNCIONALITATS.md; la 6 deia `PROVES/CLAUDE.md`, carpeta
  inexistent → ara `hpsec_config.py/.json` (llindars) i `FLUX_DADES.md` (mapa de dades).
- Pendent: secció «REGLAS DE MARIA — se cumplen siempre» al principi (les deu regles no van
  arribar al missatge) i taula de compliment per regla.

---

## 2026-12-11 (4) — REGLAS DE MARIA a CLAUDE.md + auditoria de compliment (sense arreglar res)

- CLAUDE.md: secció «REGLAS DE MARIA — se cumplen siempre» al principi, les deu regles
  literals (92 línies en total).
- `AUDITORIA_REGLES.md`: per regla, si es compleix avui, on s'incompleix (fitxer:línia) i quin
  test la faria complir. Resultat: 9 incomplertes, 1 parcial (7). Cap codi tocat.

---

## 2026-12-11 (5) — Regla 4 reformulada + hallazgo de alineación (sin arreglar)

- CLAUDE.md, regla 4 con la redacción de la usuaria (retardo medido con KHP vs 254, aplicado una
  vez, nunca escrito en el MasterFile ni acumulado).
- AUDITORIA_REGLES.md: fila 4 actualizada y sección «Hallazgo de la regla 4»: dos pasos
  encadenados (no incumple); incumplen (a) «Corregir delay»/slider → MasterFile + reimportar
  (277, 308) y (b) shift_direct sin comprobar que el pico es el KHP (303), con fichero:línea.
  No se arregla: lo sustituye el continuo único.

---

## 2026-12-11 (6) — Regla 7 reformulada; auditoría de la 7 pasa a «No» (sin tocar código)

- CLAUDE.md, regla 7 con la redacción de la usuaria (media / compuesta / una sola; DAD sin
  promediar; todas las salidas declaran cuál, por qué y los valores de cada réplica).
- AUDITORIA_REGLES.md: regla 7 «Parcial» → «No» (Quantificar muestra la media, FAIR exporta la
  réplica elegida, la composición deja la muestra sin áreas, composition_dialog.py:871).
- Siguiente: regla 3. Antes de programar, revisado quién lee `4-TOC_CALC` (respuesta a la usuaria).

---

## 2026-12-11 (7) — Regla 3: res calcula ni escriu sense un botó

**Què i per què.** Obrir una SEQ, canviar de pestanya o cridar una funció des d'un test
escrivia: la importació reescrivia el `4-TOC_CALC` del MasterFile, Analitzar escrivia
`Samples_Index.json`, Calibrar escrivia `KHP_History`/`QC_History`, carregar la referència la
migrava i la desava, i el wizard executava sol la primera etapa pendent, Verificar/Analitzar/
Quantificar s'executaven en mostrar-se i «Següent» executava l'etapa. Recorregut de la GUI
real sobre còpia de la 309 sense prémer res: 15 fitxers escrits abans; 0 ara.

- **(a) `4-TOC_CALC`** (`hpsec_import.py`): les tres entrades calculen per hores
  (`compute_toc_calc(delay_mode="hours")`), comparen (`check_toc_calc_sheet`,
  `compare_toc_calc`) i no escriuen; avís `IMP_TOC_CALC_OUTDATED` (`hpsec_warnings.py`) i botó
  «Actualitzar 4-TOC_CALC» a Importar → `update_toc_calc_sheet` / `write_toc_calc_sheet`
  (backup `*_backup_TOCCALC_<data>.xlsx`, temporal + `os.replace`, capçalera retard/origen/
  data/versió). `read_toc_calc_sheet` llegeix el format antic i el nou. Treta
  `_save_toc_calc_to_masterfile`. 288: fulla escrita amb el delay corregit 5,07 → 34
  injeccions canvien respecte de les hores (2,64); 309 al dia.
- **(b) `Samples_Index`**: fora d'`analyze_sequence`; l'escriuen Analitzar (botó, àrees,
  `ppm_status="pendent"`), Quantificar (ppm) i el processament del dashboard.
- **(c) `KHP_History`/`QC_History`**: `calibrate_from_import(write_registry=False)`;
  `register_calibration_registry` des del botó Verificar (worker amb `write_registry=True`)
  i el dashboard. Camp `decision`: «pendent» si el KHP té avís (warning/blocker) → fora de
  `fit_calibration_from_history` fins a «Acceptar per a la recta» (QC/KHP,
  `set_khp_decision`); «Rebutjar» també. Les entrades antigues sense `decision` no canvien.
- **(d)** `load_calibration_reference` migra només en memòria.
- **(e)** Wizard: no auto-executa en obrir; «Següent» només navega; botó «Processar tot»
  (mateix camí `_execute_stage`, s'atura en estat error o mostra amb blocker); Verificar,
  Analitzar i Quantificar mostren «Pendent»; Exportar ja no genera el lliurament en
  mostrar-se (288 ja quantificada: 32 fitxers escrits només obrint); Importar en obrir no reescriu el manifest ni
  genera PDF; siblings sense manifest no s'importen en obrir. Export automàtic després de
  quantificar es manté, amb la carpeta i les dades de la SEQ que es va llançar.
- Test de referència 309: files TOC del manifest (ja no llegeix la fulla).
- Tests nous: `test_regla3_toc_calc_boto`, `test_regla3_funcions_no_escriuen_registry`,
  `test_regla3_obrir_i_recorrer_pestanyes` (GUI offscreen, 309/288, amb i sense CHECK),
  `test_regla3_processar_tot_igual_que_etapes`.
- Pendent (fora d'aquesta tasca): el dashboard en lot escriu la sensibilitat UIB al 0-INFO
  del MasterFile; Importar pregunta la sensibilitat i també l'escriu (acció amb diàleg).

**Incident durant la verificació (11/12, 11:51) i correccions.** El primer recorregut de
pestanyes (encara amb el codi antic, que executava Verificar/Analitzar en obrir) va escriure
al REGISTRY REAL: la GUI rellegeix `hpsec_config.json` (`dashboard_panel.py:617`
`cfg.reload()`) i desfeia la redirecció del sandbox. Escrit: entrada KHP de la 309
substituïda (mateixes dades; nou cal_id/data), 1 entrada QC, aparició KHP2/309 a
Samples_Index, 2 PDF `REPORT_Calibracio_20261211_*`. Restaurat: entrada KHP de la 309 des de
`KHP_History.json.bak_20261204_1535_regressio309`, QC sense l'entrada d'avui, PDF esborrats;
estat previ a la restauració a `*.bak_20261211_incident_regla3`. Samples_Index sense copia
anterior: es deixa (mateixa àrea 3675,25). `_GuiSession` ara neutralitza `cfg.reload()`,
comprova que el REGISTRY és la còpia i registra els fils en `QThread.start` (recórrer
`gc.get_objects()` des del fil principal feia petar el worker amb `SystemError` a Py 3.12).
El test de «Processar tot» va trobar un error real: `upsert_khp_history` usava `seq_name`
sense definir (Verificar fallava en registrar) — corregit.

Clics per processar una SEQ sencera: abans 0 per Importar (s'executava en obrir) + 3
«Següent» (cadascun executava l'etapa) + export automàtic; ara 1 («Processar tot») o 4
(«Executar» a cada etapa), i obrir no executa res.

## 2026-12-14 (1) — Tancament de la regla 3 (encàrrec de la revisora)

**Fitxers:** `CLAUDE.md`, `AUDITORIA_REGLES.md`, `gui/widgets/export_panel.py`,
`gui/widgets/quantify_panel/panel.py`, `gui/widgets/process_wizard_panel.py`,
`test_robustesa_audit.py`, `_verificacio/regla3_abans_despres.csv`, `_revisora/RESPOSTA.md`.

**Què i per què.**
- `CLAUDE.md`: regles 2 i 6 amb el text literal del 14/12, regla 11 nova, nota sobre les
  regles 1 i 9, i la línia dels encàrrecs (`_revisora/ENCARGO_ACTUAL.md` → `RESPOSTA.md`).
- `AUDITORIA_REGLES.md`: regla 3 a «Sí» (queden 2 excepcions: sensibilitat UIB a `0-INFO!B5`
  des del lot del Dashboard i des del diàleg d'Importar), regla 6 a «Parcial» amb el test nou
  (KHP amb anomalia = a l'historial, `pendent`, fora de la recta fins acceptar-lo), regla 2 amb
  el text nou; secció «Fuentes» amb els tres informes de `_revisora/revisio_2026-12-11/`.
- Export: `_on_finished` i `_write_review_result` reben la carpeta (i les dades) del worker
  que acaba, no `_current_seq_path`; els gràfics d'Analitzar només es desen si el panell
  mostra la mateixa SEQ; `reset()` buida `_current_seq_path`.
- Quantificar: `QuantifyPanel.reset()` nou (taula, detall, gràfics, estat buit) i
  `_reset_all_panels` el crida.

- «Processar tot» (fallada intermitent trobada en passar la bateria): en mostrar-se,
  Verificar carrega la calibració de l'historial i emet `calibration_completed`; «Processar
  tot» la prenia per l'etapa executada i avançava mentre la calibració real encara corria
  (dues cadenes; 1 de cada 2 execucions s'aturava a Analitzar). Ara només compta la
  finalització de l'etapa que ell mateix ha llançat (`_process_all_expect`). 3/3 execucions
  completes a la 309.

**Tests.** `test_regla3_export_carpeta_del_worker` (panell poblat amb B, export llançat amb A
→ 28 fitxers a A, 0 a B) i `test_regla3_quantificar_es_buida` (288 → 22 files; després 309
sense anàlisi → 0 files i estat buit). Taula abans/després 038dacc vs ara a
`_verificacio/regla3_abans_despres.csv` (309 i 288 sense CHECK): 0 diferències numèriques
(585 àrees per fracció i rèplica, ppm, rèplica seleccionada, KHP, retard de tall, shift).

**Pendent.** Sensibilitat UIB a `0-INFO!B5` (lot del Dashboard i diàleg d'Importar);
calibrar/analitzar escriuen `CHECK/data` quan es criden des d'un script; aparició KHP2/309 a
`REGISTRY/Samples_Index.json` amb `seq_path` d'un temporal (incident 11/12) — proposta de
correcció a `_revisora/RESPOSTA.md`, pendent de permís; `KHP_History` 309 amb cal_id del
04/12 en lloc de `CAL_20261210_091238` (anotat, no es toca).

## 2026-12-14 (2) — Verificar: el que es dibuixa en obrir una calibració guardada

**Fitxers:** `hpsec_calibrate.py` (`replica_shift_min`), `gui/widgets/calibrate_panel/graph_widgets.py`,
`gui/widgets/calibrate_panel/panel.py`, `hpsec_import.py` (`resolve_master_path`),
`gui/widgets/process_wizard_panel.py`, `gui/widgets/dashboard_panel.py`,
`gui/widgets/import_panel/panel.py`, `test_robustesa_audit.py`,
`_verificacio/verificar_carga_abans_despres.csv`, `_revisora/RESPOSTA.md`.

**Què i per què.** Tres fallades de la càrrega des de disc (log de la usuària 14/12 11:34–11:39);
cap canvia un número calculat.
- (A) «Cromatogrames KHP» dibuixava el DOC sense alinear: el gràfic llegia `shift_min` i la
  calibració guardada només té `shift_sec`. Funció única `replica_shift_min(rep, calibration)`
  (shift_min → shift_sec/60 → la de la calibració → None); sense cap desplaçament l'etiqueta diu
  «sense alinear» (abans «alineat +0.00»). Separació DOC–254 en pantalla: 297 1,66/1,58 → 0;
  309 2,27 → 0; 268_BP 2,91 → 0 min.
- (B) Taula de retards del continu: `p['delay_real']` petava en injeccions sense DAD (297);
  ara «–» i la taula es buida en començar l'actualització. Era l'últim pas de
  `_update_toc_alignment`: només es deixava d'omplir la taula (el gràfic ja estava dibuixat i la
  resta d'actualitzacions del panell van en un bucle amb try propi).
- (C) `master_file` arribava sense carpeta en reconstruir des del manifest. `resolve_master_path`
  (hpsec_import) a `import_from_manifest`, `ensure_data_loaded` i `_build_lightweight_imported`
  (wizard). El manifest no canvia. Efecte col·lateral evitat: amb la ruta completa, l'escriptura
  de la sensibilitat UIB a `0-INFO!B5` (lot del Dashboard i diàleg d'Importar) s'hauria activat
  per a dades del manifest; s'hi manté el comportament d'abans (no escriure si `from_manifest`).

**Tests.** `test_verificar_carrega_des_de_disc` (297, 309, 268_BP sobre còpia, sense prémer res):
desplaçament present i DOC desplaçat a ≤ 0,1 min del 254 a totes les rèpliques; cap avís de
`_update_toc_alignment` ni «Error llegint delay»; `master_file` absolut i existent; diagnòstic de
delay visible a la 309; 0 fitxers escrits. Taula abans (d376d9f) / després a
`_verificacio/verificar_carga_abans_despres.csv`: àrea KHP, rf, shift desats 0 diferències.

- «Processar tot» intermitent (bateria completa: 2 de 4 fallaven; sol, 0 de 5): era el test.
  `_GuiSession.pump` comptava la calma des d'abans de `processEvents()`; si dibuixar els
  resultats de Verificar trigava > 5 s al fil principal, el test llegia els estats a mitja
  cadena (traces: l'«EXEC 2» de la ronda 0 apareixia dins la ronda 1). Ara una
  `processEvents()` llarga reinicia la calma. 3/3 rondes seguides al mateix procés.
  La cadena de la Suite era correcta; el `logger.info` per etapa es manté.

**Pendent.** «Cromatogrames KHP» i el continu no s'unifiquen (continu únic, encàrrec següent);
l'escriptura del B5 de la sensibilitat UIB (regla 3).

## 2026-12-15 — Continu únic, fase 1: camí nou en paral·lel i taula (encàrrec de la revisora)

**Fitxers:** `hpsec_continuum.py` (nou), `hpsec_config.json` (secció nova `continuum`),
`_verificacio/continuo_unico_fase1.py` (nou) i `.csv`, `test_robustesa_audit.py`
(`test_continu_unic_fase1`, `_fp_imported`), `PLAN_CONTINUO_UNICO.md`, `ESTAT_FUNCIONALITATS.md`,
`_revisora/RESPOSTA.md`.

**Què i per què.** Primera fase de `PLAN_CONTINUO_UNICO.md`: el camí nou al costat de l'actual,
sense substituir res ni tocar la GUI, i la taula perquè la usuària decideixi.
- Identitat del KHP: el pic de 254 es busca dins una finestra de retenció i amb FWHM màxima
  (mai el màxim de la traça). 303 KHP2 R1 no mesura; R2 tria 21,02; 306 KHP025 R2 (avui 254 a
  0,56 min) no mesura. Àrea 254 comprovada contra la taula de pics de l'HPLC (309: 850 vs 858).
- Retard DOC i UIB: un per seqüència, mediana dels KHP amb pic de 254; el pic DOC es busca a
  ±2 min de (pic 254 + retard de referència). Coincideix amb el retard actual a ≤ 0,0001 min a
  les 7 seqüències; diferència retard KHP − hores entre −0,49 i +0,99 min.
- Tall: t_rel = t_rellotge − retard − t_injecció, de −2 fins a la injecció següent; lectures
  del Sievers sense remostrejar; línia base = mediana de [−2, 0) (`baseline_checks`). El 2-TOC
  es rellegeix del MasterFile (només lectura): la importació l'allibera.
- Res escriu a disc. Llindars a `hpsec_config.json` → `continuum` (regla 1).

**Resultat (taula `_verificacio/continuo_unico_fase1.csv`, 1.832 files).** Pic DOC dels KHP
vàlids a ≤ 0,053 min del 254. Àrea de KHP sense canvis > 0,5 % amb la línia base actual; amb la
del pla, 292 KHP01 R2 −3,8 % i KHP025 R1 −7,9 %. Canvis > 1 % a les mostres, amb la causa
mesurada a cada fila: línia base (288, 309), 303 desalineada 17,5 min al camí actual (shift
+15,22 de la calibració activa), finestres BP amb origen fora de la injecció, timeouts i
zeros d'`apply_shift` a la 309, mostres de la 288 sense Sievers (DOC estimat des de la UIB).
14 files petites queden sense explicar (RESPOSTA §5.5).

**Tests.** `test_continu_unic_fase1`: 23 comprovacions (KHP a < 0,2 min, 303/306, importació i
camí actual intactes). Bateria completa (15/12): 47 tests, 309 comprovacions, 308 OK, 0
fallades, 1 coneguda (KHP2 309, 11,48 ppm); Dades3 intacte.

**Pendent.** Decisió de la usuària sobre la línia base del pla i les finestres BP (fase 2);
«minut 60» de la 306 no reproduït; rangs d'àrea/ppm en BP a concentracions baixes i el
quocient DOC/254; fila `Net delay (Suite)` de la 288 al MasterFile.

## 2026-12-15 (2) — Continu únic, fase 1b: línia base d'avui, àrea del KHP al pic identificat, finestra BP

**Fitxers:** `hpsec_continuum.py`, `hpsec_core.py` (`detect_main_peak`: paràmetres opcionals
`target_t`, `target_tol_min`), `hpsec_analyze.py` (claus `khp_peak_target_min`,
`khp_peak_tol_min`, `khp_no_peak`, només del camí del continu), `hpsec_config.json`
(`continuum.baseline_rule`, `khp_doc_peak_tol_min`, `bp_window_min`),
`_verificacio/continuo_unico_fase1b.py` (nou) i `.csv`, `test_robustesa_audit.py`
(`test_continu_unic_fase1b`), `PLAN_CONTINUO_UNICO.md`, `_revisora/RESPOSTA.md`.

**Què i per què** (encàrrec de la revisora, 15/12 12:00):
- Línia base del camí nou = la regla d'avui (`get_baseline_value` sobre el tall); la mediana
  de [−2, 0) passa a columna alternativa. La línia base surt de l'abast del pla.
- L'àrea del KHP s'integra al pic DOC que cau sobre el 254 identificat (±1 min); sense pic de
  KHP no hi ha àrea (marcat, decideix la usuària).
- BP: finestra fixa [−1, 9] min respecte a la injecció, igual per a totes (també l'última).

**Resultat.** Camí actual: 0 diferències en 3.732 valors (àrees, pics, ppm, anomalies) contra
`f92d495`, a les 7 SEQ. 303 KHP2 R2: 5.422 (límits 19,76–23,22) en lloc d'11.969; 303 KHP2 R1 i
306 KHP025 R2 sense àrea. La identitat no canvia cap altre KHP (0,000 %). Les 14 files sense
causa de la fase 1: desalineació residual de 0,5–2,5 s entre camins en vores de fracció amb
pendent + punts dins la fracció (desplaçant el tall nou, ≤ 0,24 %); el remostreig del shift
queda descartat. Queden sense explicar 2 ppm de la 306 (només desglossada a nivell de pic).

**Tests.** `test_continu_unic_fase1b`. Bateria: 48 tests, 338 comprovacions, 337 OK, 0
fallades, 1 coneguda (KHP2 309, 11,48 ppm); Dades3 intacte.

**Pendent.** Decisió de la usuària sobre la finestra BP; trams de Sievers inestable a
l'inici o al final de la 300 i la 308 (descrits, no corregits); `baseline.bp_end_pct` no es llegeix.

## 2026-12-15 (3) — QC de línia base: dades de totes les seqüències (només dades)

**Fitxers:** `_verificacio/qc_linia_base_totes.py` (nou), `_verificacio/qc_linia_base_analisi.md`
(nou), CSV `qc_linia_base_totes.csv`, `qc_linia_base_resum.csv`, `qc_linia_base_no_importades.csv`
(gitignored, al disc), `test_robustesa_audit.py` (`test_qc_linia_base_dades`), `_revisora/RESPOSTA.md`.

**Què i per què** (encàrrec de la revisora, 15/12 14:00; la usuària: «la deriva de la línia base
hauria de ser un QC»): per injecció, a les 48 SEQ importables de Dades3 (1.103 injeccions), línia
base amb la regla d'avui i amb la mediana de [−2, 0), ppm amb cada una (mateixa recta), incertesa
de línia base i deriva en ppm equivalents (k = àrea del pic dels KHP de la SEQ), primera/última,
salts de nivell del Sievers. Cap càlcul de la Suite canvia; `hpsec_baseline_checks.py` no es toca.

**Resultat.** BP: quan la regla d'avui tria la zona final (61 %), la diferència entre regles és la
deriva dins la finestra (r = 1,00). COLUMN: no és deriva (r = 0,36): és el nivell dels primers ~10
min respecte a [−2, 0); 1 ppb = 0,23–0,29 ppm. Proposta (no activada): QC = incertesa de línia base
en ppm eq.; recomptes per llindar a RESPOSTA §3. 8 SEQ no importables; 5 per un error de codi a
`hpsec_import.py:5170` (`create_anomaly` local per l'import de la línia 5618), no arreglat.

**Tests.** `test_qc_linia_base_dades` (292: columnes bc_* = mòdul directe 17/17; ppm KHP; MQ2 R2;
|Δàrea| ≤ |Δb|·D). Dades3 intacte (0 fitxers a la passada de 48 SEQ i a la bateria). Bateria: 49 tests,
345 comprovacions, 344 OK, 0 fallades, 1 coneguda.

**Pendent.** Decisió de la usuària: indicador i llindars del QC, després finestra BP i regla;
arreglar l'error d'importació `create_anomaly`; llindars de `baseline_checks` fora del json.

## 2026-12-15 (4) — Tasca A: error d'importació `create_anomaly` (fitxers ambigus)

**Fitxers:** `hpsec_import.py` (commit `f88d82c`), `test_robustesa_audit.py`
(`test_import_fitxers_ambigus`), `_verificacio/qc_linia_base_analisi.md` (regenerada amb 53 SEQ).

**Què i per què** (encàrrec 15/12 18:30, autoritzat): l'`import` local de `create_anomaly` dins
`import_sequence` (antiga línia 5618, a la branca d'error de la reassignació BP) la feia variable
local de tota la funció; amb algun fitxer ambigu, l'avís `IMP_AMBIGUOUS_FILE` (línia 5170) petava
amb `UnboundLocalError`. Es treu l'import local (la funció ja s'importa a nivell de mòdul).

**Resultat.** 262, 262B, 282B, 283 i 284_BP s'importen (85 injeccions). Els fitxers ambigus són
d'injeccions amb el mateix nom repetides a la seqüència (262: EX6L2502 R1 dues vegades; 284_BP: MQ
R1 tres vegades); es deixen sense assignar amb l'avís «resol-ho a Importar», com estava dissenyat.
Les 48 SEQ que ja s'importaven: script de totes les SEQ re-executat sobre còpies amb el codi nou,
1.103 files × 71 columnes = 78.313 cel·les idèntiques a les de `dd30ff7`, resum per SEQ idèntic
(excepte el temps d'execució). Dades3: 0 fitxers canviats. 257: `257_MasterFile.xlsx` (4,5 MB, del
02/12 23:00) és un zip truncat (6 capçaleres locals, sense directori central); no s'ha tocat.

**Tests.** `test_import_fitxers_ambigus`: cap import local (AST); 262 i 284_BP s'importen amb un
avís per fitxer ambigu; 284_BP KHP2 R1/R2 pic 254 a 1,08 min i 2,01/2,02 ppm.

**Pendent.** Les injeccions amb nom repetit (262, 284_BP) queden sense DAD/UIB fins que la usuària
resolgui l'ambigüitat a Importar.

## 2026-12-15 (5) — Tasca B: QC de línia base i carboni inorgànic a Verificar, amb històric

**Fitxers:** `hpsec_qc_linia_base.py` (nou), `gui/widgets/calibrate_panel/baseline_qc_view.py` (nou),
`gui/widgets/calibrate_panel/panel.py`, `hpsec_baseline_checks.py`, `hpsec_config.py`,
`hpsec_config.json`, `_verificacio/qc_linia_base_totes.py` (delega al mòdul),
`_verificacio/ic_totes.py`, `qc_linia_base_historic_inicial.py`, `qc_verificar_abans_despres.py`,
`qc_verificar_arees.py` (nous) i sortides, `test_robustesa_audit.py` (`test_qc_linia_base_verificar`),
`FLUX_DADES.md`, `ESTAT_FUNCIONALITATS.md`, `WORKING_NOTES.md`, `_revisora/RESPOSTA.md`.

**Què i per què** (encàrrec 15/12 18:30; decisions de Maria: dos indicadors en ppm eq., llindars
provisionals BP max(0,1; 5 %) i COLUMN max(0,2; 5 %), avisen i no exclouen; ho vol veure a
Verificar amb històric): mòdul únic amb el càlcul de `qc_linia_base_totes.py` (sortida idèntica);
recuadre «Línia base i carboni inorgànic» (resum + taula per injecció, avisos en groc, salts en
vermell) i bloc a «Històric QA/QC» (BP/COLUMN × base, deriva, incertesa, IC; règims; SEQ oberta).
Obrir Verificar calcula en un fil, sense escriure ni recalcular la calibració; el botó Verificar
escriu l'entrada de la SEQ a `REGISTRY/QC_LiniaBase_History.json` (fitxer nou, una entrada per
SEQ). IC/TC/cabals del 2-TOC per nom de capçalera. Llindars de `baseline_checks` moguts a
`hpsec_config.json` (un sol lloc; mateixos 24 valors) i secció nova `baseline_qc`.

**Resultat.** Àrees, posicions i ppm (camí actual) de 292, 288, 308 i 309: 2.545 valors, 0
diferències. Verificar = taula: 292 208/208, 308 312/312, 309 78/78; 292 MQ3 i 288 difereixen per
les dades del manifest desat (import antic / 1-HPLC-SEQ amb el primer bloc buit), no pel càlcul.
0 fitxers escrits en obrir. Obertura sense canvi apreciable (recuadre omplert 5–9 s després;
15 s a la 288). Càrrega inicial (còpia, 53 SEQ): avisen 340 de 1.183 (BP 12 %, COLUMN 42 %).
IC: 0 a gairebé tot; continu a 206, 305/306 i 309; no segueix el règim; cabals constants.

**Tests.** `test_qc_linia_base_verificar` (config, columnes per nom, 309 = taula, GUI: obrir no
escriu, històric només amb el botó). Bateria: 51 tests, 359 comprovacions, 358 OK, 0 fallades,
1 coneguda (KHP2 309); Dades3 intacte.

**Pendent.** Permís de Maria per copiar la càrrega inicial al REGISTRY real; llindars definitius;
288 (manifest) i 292 (manifest antic): reimportar és decisió de Maria.

## 2026-12-15 (6) — Càrrega inicial de l'històric de línia base al REGISTRY (amb permís de Maria)

**Fitxer real escrit (un):** `Dades3/REGISTRY/QC_LiniaBase_History.json` (no existia), còpia
byte a byte de `_verificacio/QC_LiniaBase_History_carrega_inicial.json` (53 SEQ). Permís explícit
de Maria («tens permís per crear o modificar»). Comprovat: `load_history` el llegeix (53 entrades);
cap altre fitxer de Dades3 canviat. A partir d'ara el botó Verificar hi substitueix l'entrada de la SEQ.

## 2026-12-16 (1) — Tasca B de l'encàrrec 15/12 19:50: 1-HPLC-SEQ desplaçat (287_BP, 288, 291) des del manifest

**Fitxers:** `hpsec_import.py` (`ensure_data_loaded`, `read_master_acquisition_start`),
`gui/models/sequence_state.py` (`_read_inventory_from_masterfile`),
`gui/widgets/calibrate_panel/baseline_qc_view.py` (comentari), `test_robustesa_audit.py`
(`test_hplc_seq_desplacat_des_del_manifest`, ajust de `test_qc_linia_base_verificar`), `_verificacio/seq288_patro_full.py`,
`seq288_abans_despres.py`, `seq288_abans_despres_csv.py` i sortides (`seq288_patro_full.csv`,
`seq288_abans.json`, `seq288_despres.json`, `seq288_abans_despres.csv`), `_revisora/RESPOSTA.md`.

**Causa (B1).** El full `1-HPLC-SEQ` de 287_BP, 288 i 291 té la capçalera A-F repetida a G-L, amb
A-F buides i les dades a G-L; pandas anomena les repetides `….1`. Ja era així al MasterFile original
(les còpies de seguretat del 14/07 tenen la mateixa disposició): és un problema de lectura, no del fitxer.
La reimportació (`llegir_masterfile_nou`) ja ho corregia amb `_autofix_shifted_columns`; la càrrega des
del manifest (`ensure_data_loaded`), `read_master_acquisition_start` i l'inventari del dashboard llegien
el full cru: 0 injeccions situades al continu (Verificar sense indicadors de línia base) i data de
l'instrument None (es feia servir la del manifest, que coincideix).

**Què.** Les tres lectures passen per `_autofix_shifted_columns`, com la reimportació. A
`ensure_data_loaded`, `if not df` → `is None`. Cap fitxer de Dades3 escrit; MasterFile intacte.

**Resultat** (49 SEQ amb manifest, sobre còpies, codi de `86b4380` vs nou): 287_BP 0→42, 288 0→42 i
291 0→19 injeccions situades, a les mateixes posicions que la reimportació; data de l'instrument
None → 2026-01-29 / 2026-02-02 / 2026-02-17 (= data del manifest, mateix règim). Les 46 restants:
posicions i data idèntiques. Àrees DOC, pic, ppm, ppm per fracció i KHP de les tres afectades
(calibració + anàlisi + quantificació des del manifest): 1.143 + 1.295 + 501 valors, 0 diferències.
B3: no cal reimportar la 288. B4: la 292 no hi està afectada (full correcte, posicions idèntiques).

**Tests.** `test_hplc_seq_desplacat_des_del_manifest` (287_BP i 291: totes les injeccions situades,
mateixes posicions que la reimportació, data de l'instrument, KHP2 254/DOC/àrea = referència).

A més, `test_qc_linia_base_verificar` (part GUI) suposava que el REGISTRY no tenia l'històric;
des de `86b4380` en té 53 entrades i la còpia les porta. Ara comprova que obrir no escriu res (ni
l'històric) i que el botó només substitueix l'entrada de la 309 (les altres 52, idèntiques).

**Bateria** (UTF-8): 52 tests, 367 comprovacions, 364 OK, 1 coneguda (KHP2 309), 2 fallades = les
dues del supòsit anterior, que ara passen (test executat de nou: 8/8). Dades3 intacte.

**Pendent.** Res d'aquest encàrrec. 257 (MasterFile truncat) segueix sense tocar.

## 2026-12-18 · Fase 1 de robustesa, només sobre còpia

**Motiu.** Evitar pèrdues de decisions, èxits aparents i resultats diferents segons la via de processament.

**Canvis.** Contractes d'etapa, persistència, historial i control de tasques a hpsec_workflow. Canvis a hpsec_import, hpsec_calibrate, hpsec_analyze, hpsec_reset, hpsec_fair_batch, finestra principal, SequenceState, tauler, assistent, panells i workers. Documentació a WORKING_NOTES, FLUX_DADES i ESTAT_FUNCIONALITATS.

**Proves.** test_robustesa_audit i test_fase1 amb dades temporals. Comparació abans i després, recàrrega completa i diferida de 83 rèpliques, 82 amb àrees i ppm i 81 amb pic UV. Cap diferència als camps comparats al final. 309 etapa a etapa i Processar tot coincideixen. El lot real deixa 297 i 287 BP per revisar a Analitzar, 293 CAL a Verificar, i 309 analitzada sense quantificar. El KHP2 de 309 continua donant 11,48 i 11,52 ppm en la prova de rèpliques amb la recta activa. No s'ha resolt el desajust científic.

## Fase 2 · Decisions DOC i règim instrumental (còpia de treball)

Motiu. Evitar aplicar una recta incompatible i unificar la decisió de rèplica entre pantalla, fitxer i exportació.

Canvis. hpsec_results, hpsec_analyze, hpsec_calibrate i hpsec_workflow, estat de seqüència i panells Manteniment, Calibració global, Analitzar, Quantificar i assistent. Sortides hpsec_fair, hpsec_fair_batch, hpsec_reports i hpsec_samples_db.

Proves. test_fase2 registra deu casos al controlador test_robustesa_audit. La prova de reobertura de fase 1 contrasta ara les mateixes ppm de R2 per rèplica i verifica l'absència de ppm finals sense autorització. Es manté la discrepància coneguda de l'assaig diagnòstic de la 309. Pilot aïllat de 287, 293, 297 i 309. Vegeu Informe.html i els logs a la carpeta superior per al detall de les comprovacions.

Pendent. Validació científica dels intervals i de les rectes, discrepància COLUMN–BP, canvis dins d'un dia i política d'ús del patró local. Sense desplegament ni reprocessament dels originals.

## Incidències i règim de resposta analítica · còpia de fase 2

Motiu. Permetre documentar incidències sense forçar causalitat, distingir el règim de resposta analítica i conservar les eines d'edició. Corregida la pèrdua de l'estructura areas.DOC i d'àrees DAD en aplicar una composició.

Fitxers. hpsec_incidents.py, hpsec_calibrate.py, hpsec_config.json, hpsec_results.py, gui/widgets/incidents_dialog.py, maintenance_panel.py, dashboard_panel.py, quantify_panel/panel.py, analyze_panel/panel.py i composition_dialog.py. Proves a test_incidencies.py i test_robustesa_audit.py.

Resultats. Reproducció inicial de la pèrdua de DOC, quatre proves focalitzades, diàlegs Qt sobre registre temporal i pilot de 83 rèpliques de 287, 293, 297 i 309 amb les mateixes àrees, màxims i ppm. A la 297, reparació i reversió de LQ0462 i composició, reobertura i comprovació FAIR de LQ0464. Resultat de la bateria i comparativa a ../Incidencias/Informe.html. Pendent de validació científica dels criteris d'acceptació i de la separació entre àrees de diagnòstic i definitives. Sense commit.

## Rellotge d'injecció i mitjana DOC · còpia experimental, motor 3

1. El manifest complet i el diferit comparteixen el constructor del rellotge. La lectura immediata respecta les files desades. No es canvien el MasterFile ni el DAD.
2. En analitzar, hpsec_temporal.attach incorpora provenance.timeline amb la línia HPLC, la referència temporal absoluta, l'interval de files TOC, les hores, la cadència, l'origen i els motius de revisió. El temps local es conserva. origin_s és la diferència entre el rellotge TOC de la finestra i el de la injecció. No és un retard físic. En BP es mantenen les etiquetes KHP de provenance.alignment. En COLUMN el shift ja aplicat només es trasllada al temps natiu quan es verifica que les intensitats originals netes reprodueixen la traça processada.
3. comparison.doc.timeline informa del Pearson, la cobertura, el desplaçament entre talls i el residual diagnòstic. El residual no s'aplica. Els paràmetres a temporal_model són provisionals. Un error d'assignació no autoritza la mitjana. Reanalitzar els resultats antics sense rellotge. No tornar a quantificar a partir d'una mitjana antiga.
4. Quantificar conserva diagnòstics individuals, decisió i contribuents. mean_trace conté segments sobre la unió dels temps natius en suport comú. Amb continuïtat, integrar la traça comuna. Amb interrupcions internes, conservar la mitjana de les àrees individuals, que poden incloure trapezis sobre buits. common_areas i common_area_change_pct són el contrast, no una imputació de carboni. Si la diferència supera el llindar d'àrea, cal revisió. No usar la coincidència global per validar fraccions ni el règim de resposta. Selecció manual, reparació i composició continuen disponibles.
5. Les taules i els diàlegs Qt utilitzen la mateixa procedència i projecten la segona traça a l'origen de la primera. Les marques de timeout es conserven, i la composició torna a la graella de destinació. No hi ha cap pas de confirmació nou. Informació del pilot a ../Temporal/Informe.html.

Proves. Comparació d'importació i manifest en 270, 286 i 303. Pilot de 83 rèpliques amb 287, 293, 297 i 309. En 287 passen cinc mostres pendents a mitjana simulant l'aprovació de la recta posterior, amb canvis petits a les ppm de mitjanes anteriors per integració en suport comú. Sense modificacions en els màxims, les àrees ni les ppm individuals. Continua la incidència de calibració de 309. Cap commit.

## Planificació HPSEC · 2026-12-21

Planificador de recàrregues en còpia. hpsec_planner.py, hpsec_config.json, gui/main_window.py, gui/widgets/sequence_planner.py, gui/widgets/config_panel.py, test_planner.py i test_robustesa_audit.py. Corregit també el límit exacte de cicle en la predicció antiga. Nou càlcul per nombre de mostres, blancs MQ en BP i alternativa d’hora. Pilot de 83 rèpliques sense canvis numèrics. Nou proves del planificador i GUI en ambdós modes. Pendent validar plantilles i marges al laboratori. Es manté la incidència de calibració de 309. Vegeu ../Planificador/Informe.html.


## Mitjana DOC · motor 4 · 2026-12-21

Corregida la incoherència del motor 3 en mitjanes interrompudes. hpsec_results.py, hpsec_temporal.py, hpsec_version.py, gui/widgets/quantify_panel/panel.py, test_temporal.py i test_fase2.py. La ruta de manteniment de la còpia apunta a HPSEC_areas. Pilot de 83 rèpliques, sense canvis individuals, de màxims ni de KHP. Amb autorització de prova per a la recta posterior, només canvien les ppm finals de LQ0464–LQ0467 de 297. Àrea total entre −1,50 % i −1,58 %. Repetit el bloc amb la prova de manca de traces després de suprimir el camí antic. 432 comprovacions correctes i una fallada coneguda de calibratge KHP2 de 309. Sense validació científica del carboni perdut. Cap migració, commit ni canvi als originals. Vegeu ../Areas/Informe.html.


## Selecció DOC · motor 5 · 2026-12-21

Selecció DOC abans de la quantificació. hpsec_results, hpsec_temporal, hpsec_analyze, hpsec_fair, hpsec_version, analyze_panel (panel, composition_dialog, repair_dialog), test_fase2, test_incidencies i test_temporal. Ruta local de manteniment adaptada a la còpia. En 83 rèpliques de 309, 297, 287 BP i 293 CAL es mantenen màxims, àrees individuals, KHP i ppm de les mostres ambientals. MQ i MQ1 de 297 canvien en excloure buits de la rèplica única. Prova real de selecció, composició i retorn al promig a LQ0464 i reparació reversible de LQ0462. Bateria de 58 proves amb una incidència coneguda a 309. Bloc repetit 164/164 i proves específiques 27/27. Sense migració ni commit. Vegeu ../Seleccion/Guia.html.


## DOC Direct i patrons KHP · còpia de desenvolupament · 2026-12-21

Corregir l'ús de la referència anterior a la reparació i les discrepàncies entre Verificar i Analitzar. Fitxers hpsec_calibrate, hpsec_results, hpsec_khp, hpsec_analyze, hpsec_warnings, hpsec_reports, hpsec_fair_batch, hpsec_qc_linia_base, _verificacio/qc_linia_base_totes, els panells d'anàlisi, verificació i calibració global, test_robustesa_audit, test_incidencies i test_motor_khp. Configuració local redirigida a la còpia.

Punt de partida HPSEC_regimen. Treball exclusiu a HPSEC_unificado. Dades de prova a les còpies temporals de la còpia Dades3. No s'han aprovat rectes, canviat règims ni editat les dades originals.

- hpsec_results.curve_context és la decisió per a DOC Direct. Comprova data d'adquisició, mètode, règim, origen, vigència, incidències i coeficients. Una recta posterior o un patró posterior necessita motiu i autorització per seqüència. Cap pas a la recta local si falta referència. Les consultes de catàleg sense context només serveixen per a l'històric.
- hpsec_khp projecta el rellotge del continu a l'eix natiu mitjançant clock_targets. El pic de Verificar conserva finestra, rèpliques, àrea, reparació, ancoratge i intervals invàlids. El KHP no informa ppm de mostra ni fa servir l'àrea total. El control de recuperació aplica pendent, intercept i volum. Es conserven els límits de QC configurats. Revisar-ne l'adequació abans de l'ús rutinari.
- L'ajust SEQ_CAL presenta els punts pendents desmarcats. Una rèplica amb recàrrega dins la finestra no pot aportar àrea. La previsualització de la línia base no escriu ni publica ppm. Les decisions de la GUI sobre l'ajust temporal no s'apliquen al registre fins a l'acció explícita corresponent.

Casos clau. A la 303 R2, el màxim passa de 5,80 a 23,35 min en l'eix natiu. Àrea proposada 5214,59 en lloc de 13662,48. Canvien 14 àrees diagnòstiques per l'alineació. A la 304 KHP05 només es proposa R2, 322,39. La 305 conserva els dos pics de 0,25 ppm. La 306 té els dos nivells baixos sense proposta. La 309 continua sense recta compatible. En 19 seqüències, 41 ppm provisionals idèntiques, cap definitiva. Taules a ../Unificado. El continu i la finestra nativa de 303 donen àrees diferents i cal revisar-les. Pendent també el balanç de fraccions, fora d'aquest canvi.

Bateria final en 11 blocs aïllats. 58 proves, 456 comprovacions, 456 correctes, 0 fallades i 0 fallades conegudes.

## 21/12/2026 · Repartiment proporcional del DOC a COLUMN

Còpia HPSEC_fracciones. El motor aplica la recta una vegada al total de la traça escollida. Cada ppm parcial és el total calibrat multiplicat per l’àrea de la finestra i dividit per l’àrea total operativa. Sense renormalitzar. Les subzones es mostren dins del pare, excloses del balanç. El romanent inclou els límits d’integració i la zona exterior. Àrees incompletes o incompatibles impedeixen el desglossament. BP, integració, blancs i corbes sense canvis.

Quantificar llegeix el repartiment del motor per rèplica i per senyal final. En reobrir un resultat amb el càlcul antic es demana tornar a quantificar. Cap aprovació automàtica. Els diagnòstics de rèplica són provisionals quan no hi ha resultat vàlid.

41 proves correctes. Comparativa a ../Reparto/Informe.html i CSV. 11 seqüències, 215 rèpliques, 48 pics KHP sense canvis de posició ni àrea. 12 mostres COLUMN en simulació amb ppm provisionals. LQ0464 passa de 3,117018 a 3,467228 ppm assignades més 0,014954 ppm sense assignar. Total invariant de 3,482183 ppm. Cap clic afegit al flux ordinari ni escriptura als originals. Pendent validar la contribució dels blancs en LMW.
## 21/12/2026 · Finestres DOC de COLUMN i comparació amb BP

Còpia HPSEC_ventanas. hpsec_windows integra per segments i talla els trapezis als límits configurats. Es distingeixen les àrees anterior, posterior i entre finestres, la cobertura per zona i els buits interns en segons. El temps sense cobertura no genera àrea. La previsualització respecta el factor de buit del model temporal. Quantificar usa la traça escollida i les àrees diagnòstiques per rèplica. En reobrir resultats antics amb traça cal tornar a quantificar. DAD i integració BP es mantenen.

Comparativa a ../Ventanas/Informe.html i CSV. 11 seqüències abans/després, 215 rèpliques, 155 àrees preliminars modificades en ometre ponts, 48 pics KHP intactes. 11 mostres COLUMN amb les mateixes ppm provisionals. Tanca el balanç de 22 grups de subzones. LQ0194 de 288 passa a revisió per LMW (15,064 %). Cap canvi de llindar. Sense clics afegits al flux ordinari, cal revisar aquesta mostra. Cap escriptura als originals. 47 proves correctes.

La comparativa externa inclou 19 seqüències, 37 parelles candidates per identificador i 12 comparacions quantificables de 11 mostres. Dues referències BP per a LQ0208. Cap aprovació o publicació.
## 21/12/2026 · Revisió de cims, flancs i mostres pendents

Còpia HPSEC_picos. Analitzar filtra les mostres pendents de decisió DOC amb resolve_signal i navega entre les files visibles. El detall afegeix la profunditat respecte del màxim i el contrast local respecte del menor dels dos màxims veïns. Els llindars i les decisions científiques es mantenen. El diàleg de cims evita preseleccionar un fals positiu automàtic i conserva el descart si falla la reparació.

Flanc aplica una interpolació lineal manual entre dues ancores mesurades d'una rèplica DOC Direct de mostra. Previsualització i motiu, original conservat, historial, recalcul de les àrees i comparacions i opció de desfer. No travessa buits ni recàrregues, no descarta avisos ni edita composicions actives. Una intervenció activa per rèplica. Es conserva el mecanisme d'invalidació de la quantificació de seqüència.

Referències a ../Picos/Informe.html, Alertas.csv, Areas.csv, Resultados.csv i Replicas.csv. 19 seqüències, 167 rèpliques de mostra, 82 màxims KHP, 53 proves correctes. Sense intervenció les àrees, els màxims i les ppm no canvien. Cap clic afegit al flux ordinari. Prova Qt sense pantalla de la 297 amb selecció de 3 pendents i edició de prova sobre LQ0464 R1, desada en carpeta temporal, reoberta i desfeta. Cap escriptura als originals. Pendent validar els criteris de detecció amb exemples classificats.
## 21/12/2026 · Simetria original i edició de dues orelles
Còpia HPSEC_orejas. Es mostra la correlació d’espill i la classe inicial del detector existent. La detecció requereix una vall al cim. No canvien llindars ni bloquejos. A Flanc es pot seleccionar PCHIP local i dos intervals disjunts en una sola intervenció reversible. Cada interval utilitza les dues ancores i un punt exterior mesurat a cada costat. Es conserven la recta per defecte, la previsualització, el motiu i l’historial. Cap clic afegit al flux ordinari.

Comparativa a ../Orejas/Simetria.csv i Control.csv. 288 i 297, vuit positius i una excepció concordants amb la revisió manual. Sense edició, mateixes àrees, KHP, avisos i ppm. 56 proves correctes. Prova Qt en còpia temporal de LQ0464 R1, dos trams, sis punts, àrea 1124,4116 a 1124,5518. Reobertura i reversió exactes. No és una validació científica de la reconstrucció. Cap escriptura als originals.


## Motor 6 · DOC Direct natiu i reparació per rèplica · 2026-12-21

Còpia HPSEC_nativa a partir d’HPSEC_orejas. Cas de regressió 297 LQ0462. En acceptar una reparació, la ruta anterior canviava de la intensitat nativa amb el temps traslladat a la intensitat interpolada amb dues màscares de cobertura. S’excloïen 180 i 181 s addicionals. La mitjana passava de 1246,32 a 1245,72. Amb el motor 6 conserva els nusos i arriba a 1267,02. No equival a conèixer l’àrea física de la mostra sense artefacte.

Regressions de rellotge, suport, desfer i canals a test_native.py. Reprocessament aïllat de 19 seqüències, simulacions de l’editor Qt en memòria i taules a ../Nativa. No s’han aprovat rectes ni modificat els criteris de calibratge, detecció, factor 0,85, simetria o residual. Les proves de l’editor utilitzen les quatre seqüències amb parelles a revisar. Queda pendent la validació científica dels ancoratges i l’alçada en COLUMN.

Fitxers de càlcul i sortida · hpsec_native, hpsec_temporal, hpsec_analyze, hpsec_flank, hpsec_reports, hpsec_fair, hpsec_viewer_build i hpsec_version. Panell d’anàlisi i diàlegs de reparació, flanc i composició. Proves a test_native i test_robustesa_audit. Documentació a FLUX_DADES, ESTAT_FUNCIONALITATS i WORKING_NOTES.

Sense edició, les decisions i àrees seleccionades coincideixen als 203 grups. En 56 rèpliques de mostra el diagnòstic individual usa ara temps traslladats sense remostreig. Diferència màxima relativa de l’àrea total del diagnòstic 1,31 %. Les 82 rèpliques KHP mantenen els pics. En 14 reparacions de prova es conserva la cobertura individual i en les 7 mitjanes la graella és idèntica. Cap clic afegit al flux ordinari. Cap escriptura a les dades originals. Proves i limitacions a ../Nativa/Informe.html.


## 2026-12-21 · Fase 3 · Motor 7 i arquitectura de Revisió DOC

Còpia de desenvolupament a partir del motor 6. Unificar els avisos de forma i evitar que un avís informatiu es torni a mostrar com a bloqueig. Es conserva el factor i la tria d'ancoratges. El diagnòstic de TOC Direct cru i l'edició del net natiu són operacions diferents. Verificar no integra automàticament una paràbola sobre el patró. Una recta posterior del mateix règim continua requerint decisió explícita.

Fitxers de motor i proves · hpsec_shape, hpsec_config.json, hpsec_version, hpsec_analyze, hpsec_calibrate, hpsec_warnings, hpsec_workflow, hpsec_results, hpsec_flank, hpsec_review, test_shape i test_robustesa_audit. Interfície · process_wizard_panel, review_queue i analyze_panel (panel, _helpers i repair_dialog). Documentació · ARQUITECTURA_GUI, FLUX_DADES, WORKING_NOTES i ESTAT_FUNCIONALITATS.

75 proves específiques correctes. Primer intent de bateria amb versions barrejades, fallada al bloc temporal. Repetició completa en versió congelada, 58 blocs en processos separats, 436 comprovacions funcionals i 58 guardes sense canvis, sense fallades ni omissions. Comparació amb 841 finestres del conjunt previ de 54 seqüències, incloses 28 no avaluables. Prova integrada amb 19 seqüències, 84 mostres i 82 rèpliques de KHP. Es retenen tres mitjanes per revisar el cim i el KHP1 de la 293 per revisar els flancs. La 288 LQ0199 permet usar R1 després de la reparació i conserva l'exclusió de R2. LQ0200 roman pendent. Les 37 ppm provisionals i 15 recuperacions es contrasten amb càlcul independent simulant l'aprovació en memòria. No s'ha aprovat cap patró ni recta. Evidències i taules a ../Fase3/Informe.md. Pendents el disseny integral de la interfície i la validació final de les sortides.

## 2026-12-21 · Fase 4 · Còpia de treball

Redisseny per separar inventari, acció següent, decisió i lliurament. Canvis a gui/main_window, models worklist, decisions i sequence_state, tema, studio, chevron.svg, workdesk, decision_view, dashboard, assistent, review_queue, anàlisi, calibració i exportació. hpsec_analyze incorpora la versió del motor en memòria. test_studio registrat a test_robustesa_audit.

58 blocs sobre la còpia congelada, 437 comprovacions funcionals i 58 guardes sense errors. Després dels últims ajustos visuals i de lectura, 82 proves específiques i recorreguts Qt sobre còpies. 297 sense diferències analítiques i lot 309 pendent de quantificar. Detall a ../Fase4/Informe.md. Pendents la prova d’ús en pantalla real i la llegenda d’una figura de l’informe 309. Sense commit.

## 2026-12-21 · Revisar com a quart pas

Barra de sis passos amb stage_bar, studio, process_wizard_panel, decision_view, main_window, analyze_panel, quantify_panel i export_panel. Sense accés lateral, amb aturada automàtica per seleccions pendents i invalidació de ppm en editar. Test nou a test_studio. 437 comprovacions funcionals i 61 guardes a la versió congelada després de repetir dos blocs amb l’índex aïllat. 83 proves específiques i recorregut 297 a la versió de lliurament. Detall a ../Fase4b/Informe.md. Sense commit.

## Fase 4c · Cinc passos i assignació DOC (versió de treball)

Importar → Verificar → Revisar → Quantificar → Exportar. En avançar des de Verificar, l'anàlisi pendent s'executa en segon pla. Obrir una seqüència no la reprocessa. La cua mostra el progrés i les notes es poden associar a la mostra.
El manifest individual conserva les files i els temps finals de DOC Direct per rèplica, després del reajust BP si escau. L'actualització de 4-TOC_CALC requereix una acció explícita a Importar i crea una còpia de seguretat. Els grups i els manifestos antics sense mapa no admeten aquesta operació. No s'ha aprovat cap recta ni canvi de règim.

## RC1.1 · distribució i configuració

La RC1 (dc106c0 i 89aa6b7) va introduir versions per etapa i precisió de lectura, però una regla de Git excloïa les dues implementacions de calibration_review.py. La RC1.1 les incorpora i prova els imports. ConfigManager, Configuració, Manteniment, Cua i Importar usen la configuració local separada. Canviar una ruta ja no reescriu els valors científics dels editors. El registre no es crea en consultar la ruta. RC1.md descriu com recuperar rutes. Les cinc proves inicials de configuració fallaven abans de la correcció. Després passen les 166 proves del conjunt unitari en un entorn aïllat. No canvien el motor, les fórmules ni els llindars. Queda pendent la migració dels resultats existents.
