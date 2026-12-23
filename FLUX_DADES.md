# FLUX_DADES.md — Mapa real del flux de dades de la Suite HPSEC

## Fase 4c · Cinc passos i assignació DOC (versió de treball)

Importar → Verificar → Revisar → Quantificar → Exportar. En avançar des de Verificar, l'anàlisi pendent s'executa en segon pla. Obrir una seqüència no la reprocessa. La cua mostra el progrés i les notes es poden associar a la mostra.
El manifest individual conserva les files i els temps finals de DOC Direct per rèplica, després del reajust BP si escau. L'actualització de 4-TOC_CALC requereix una acció explícita a Importar i crea una còpia de seguretat. Els grups i els manifestos antics sense mapa no admeten aquesta operació. No s'ha aprovat cap recta ni canvi de règim.

## Fase 4 · Revisar dins la seqüència · 2026-12-21

StageBar mapeja sis posicions als cinc índexs tècnics (0, 1, 2, None, 3, 4). Revisar treballa amb samples_grouped de l’anàlisi vigent. La tria modifica selected.doc_history, invalida les ppm i deixa quantification_pending. La lectura d’un resultat històric no invalida fases posteriors. Processar tot s’atura si queden decisions de senyal. Les tasques de recta es resolen a Quantificar. La generació automàtica de resultats després d’una quantificació completa manté el comportament previ.

## Fase 4 · Espai de treball · 2026-12-21

La cua llegeix SequenceState i la referència de calibració en segon pla. Cada entrada té un pas prioritari independent de les etapes desades. Cobertura llegeix les estadístiques del manifest. Els lots només inclouen etapes fins a Analitzar, amb comprovació de canvis abans d’executar.

DecisionView crea una vista de revisió que amaga la quantificació caducada. candidate aplica choose_doc i resolve_signal a una còpia del grup. commit demana motiu, afegeix selected.doc_history, invalida les concentracions i desa atòmicament abans de canviar la memòria activa. El recàlcul aprofita el context existent quan està disponible. La lectura diferida de l’alineació des de Revisió DOC treballa en una còpia i descarta el resultat si canvia la tasca o es cancel·la. Cap modificació d’ancoratges ni dels criteris de càlcul.

## Fase 3 · Revisió DOC · 2026-12-21

1. Importar lliura direct.t i direct.y a hpsec_shape.detect. La màscara de recàrregues i els buits limiten el suport. El nivell és descriptiu i conserva el règim d'adquisició. No hi ha cap llindar absolut compartit entre règims.
2. En mostres, annotate combina l'evidència després d'attach i abans de recomanar rèpliques. Un patró curt de tres o quatre passos requereix suport als extrems i inversió interior. La coincidència de classe i nivell dins el 5 % de la mitjana reforça el diagnòstic. El cim repetit bloqueja la selecció fins que es revisa. L'avís de flanc i un patró aïllat en una sola rèplica són advertiments. La rugositat no determina la reparació. Els codis informatius no s'enumeren com a bloquejos.
3. En KHP Direct, Verificar comprova que el màxim sigui dins dels límits del patró. Una detecció que requereix revisió genera KHP_SHAPE i segueix la decisió de calibració ja existent. La prova auxiliar de límits pot usar una còpia reconstruïda. L'àrea s'integra sobre el net sense aplicar automàticament la paràbola. Les correccions manuals segueixen disponibles.
4. Les reparacions es fan al net natiu de cada rèplica. Una correcció de flanc marca l'avís propi si cobreix les dues posicions indicades. Desfer el restaura. La composició, l'edició i els canvis de selecció passen pel circuit d'invalidació de quantificació. Les recàrregues continuen excloses. Cal reanalitzar les versions anteriors, sense migració automàtica.
5. hpsec_review.queue deriva les tasques de l'estat corrent. Una recta pendent genera una tasca comuna si hi ha resultats que en depenen. L'exportació manté les seves comprovacions independents. Vegeu ARQUITECTURA_GUI.md.

## Motor 6 · DOC Direct natiu i reparació per rèplica · 2026-12-21

1. Importar conserva TOC, base i rellotge. La fase de diagnòstic encara pot construir una traça interpolada i una còpia suavitzada. No es fan servir com a font de reparació de mostres DOC Direct.
2. En attach, si hi ha retard, es verifica la correspondència entre el net d’importació i la traça diagnòstica abans de retenir y_doc_clock com a referència i copiar els valors natius a y_doc_net. timeline.native_doc identifica les mostres recuperades. El temps local t_doc continua compartit amb UIB. En BP sense retard, el net d’entrada ja és natiu. Una traça desplaçada sense font verificable no es pot reparar.
3. hpsec_native.source proporciona la rèplica local. L’editor de cim i la previsualització comparteixen fit. L’editor de flanc manté la recta o PCHIP i les ancores manuals. No es pot reparar una composició activa. El suport no pot travessar buits de lectura. El backup conserva el senyal anterior, les àrees i l’estat per desfer. Els avisos de timeout es revisen separadament.
4. El temps DOC de la rèplica és t_doc + shift_s/60. Per superposar rèpliques se suma la diferència origin_s respecte de la primera. No es modifica l’eix del DAD. El residual per Pearson és diagnòstic. L’àrea de la rèplica és informativa. Reparar obliga a revisar la concordança i a recalcular la decisió.
5. resolve_signal selecciona la mitjana si les rèpliques són concordants i vàlides, o la tria explícita. La mitjana usa la unió de nusos sobre suport comú. La composició usa els trams seleccionats i, als buits, només la font disponible. El motor integra per trams sense cobrir intervals absents. Només la decisió seleccionada passa a quantificació amb una recta compatible. Els patrons segueixen la ruta de Verificar.
6. Una anàlisi feta amb un motor anterior requereix reanàlisi. No s’ha migrat cap resultat històric. Les geometries de reparacions noves són locals a la rèplica. L’exportació FAIR de senyal seleccionat empra els segments de la decisió.

## DOC Direct i patrons KHP · còpia de desenvolupament · 2026-12-21

Importar conserva els rellotges, les files TOC i els intervals invàlids. Verificar associa el KHP al 254 i al màxim mesurat al continu. Projecta la posició sobre l'eix de Direct sense interpolar les intensitats. Contrasta la finestra d'integració després de la reparació i guarda direct_peaks amb el diagnòstic de totes les rèpliques. El grup khp_control reutilitza la proposta i el cal_id local. L'àrea de pic no es barreja amb el total de la mostra. La sèrie UIB manté avisos propis.

El motor enllaça adquisició i patró amb el règim de resposta. La vigència de les altes noves es gestiona per mètode amb applies_to i end_by_mode. source_dates conserva les dates per patró. Els orígens històrics conjunts sense desglossament per mètode es comproven plegats. Una retenció o un canvi de selecció invalida la reutilització del resultat desat. Les dades anteriors sense direct_peaks requereixen tornar a Verificar. QC de línia base pot previsualitzar sense desar.


## Selecció DOC · motor 5 · 2026-12-21

resolve_signal decideix sense recta. choose_doc restaura les fonts en sortir de la composició. La còpia de treball de la rèplica de destinació conserva la traça anterior i timeout_composition.before. timeout_composition.trace conté els segments que s’integren. En reparació es desen senyal anterior, àrees, avisos i procedència. Les edicions invaliden les ppm. quantify_group aplica la recta després de la selecció. Els diagnòstics individuals es conserven. A FAIR la traça seleccionada es publica per mostra i segment en un recurs independent. Vegeu ../Seleccion/Guia.html.


## Mitjana DOC · motor 4 · 2026-12-21

Quantificar → quantify_group → mean_trace (segments, gaps, missing_internal_s) → integrate_mean → doc_areas → quantify_sample. Els buits interns guarden límits temporals i fraccions COLUMN afectades. mean_individual_areas només intervé al contrast. Sense traça no hi ha mitjana. Una mitjana antiga basada en les àrees individuals queda obsoleta. La taula Qt consumeix doc_areas. Sense cap escriptura addicional. Vegeu ../Areas/Informe.html.


## Planificació HPSEC · 2026-12-21

Planificació opcional. Nombre de mostres i ajustos → injection_names → sequence_plan → plan → taula en memòria i còpia manual al porta-retalls. Sense escriptures ni connexió a l’equip. Els blancs extra no són controls analítics. Vegeu ../Planificador/Informe.html.


## Rellotge d'injecció i mitjana DOC · còpia experimental, motor 3

1. El manifest complet i el diferit comparteixen el constructor del rellotge. La lectura immediata respecta les files desades. No es canvien el MasterFile ni el DAD.
2. En analitzar, hpsec_temporal.attach incorpora provenance.timeline amb la línia HPLC, la referència temporal absoluta, l'interval de files TOC, les hores, la cadència, l'origen i els motius de revisió. El temps local es conserva. origin_s és la diferència entre el rellotge TOC de la finestra i el de la injecció. No és un retard físic. En BP es mantenen les etiquetes KHP de provenance.alignment. En COLUMN el shift ja aplicat només es trasllada al temps natiu quan es verifica que les intensitats originals netes reprodueixen la traça processada.
3. comparison.doc.timeline informa del Pearson, la cobertura, el desplaçament entre talls i el residual diagnòstic. El residual no s'aplica. Els paràmetres a temporal_model són provisionals. Un error d'assignació no autoritza la mitjana. Reanalitzar els resultats antics sense rellotge. No tornar a quantificar a partir d'una mitjana antiga.
4. Quantificar conserva diagnòstics individuals, decisió i contribuents. mean_trace conté segments sobre la unió dels temps natius en suport comú. Amb continuïtat, integrar la traça comuna. Amb interrupcions internes, conservar la mitjana de les àrees individuals, que poden incloure trapezis sobre buits. common_areas i common_area_change_pct són el contrast, no una imputació de carboni. Si la diferència supera el llindar d'àrea, cal revisió. No usar la coincidència global per validar fraccions ni el règim de resposta. Selecció manual, reparació i composició continuen disponibles.
5. Les taules i els diàlegs Qt utilitzen la mateixa procedència i projecten la segona traça a l'origen de la primera. Les marques de timeout es conserven, i la composició torna a la graella de destinació. No hi ha cap pas de confirmació nou. Informació del pilot a ../Temporal/Informe.html.


## Incidències i règim de resposta analítica · còpia de fase 2

1. Llegir la llista d'incidències no escriu. Només una acció explícita desa a `incidents` de Calibration_Reference.json. La identificació és per nom de SEQ. L'historial conserva observació, revisions, impacte, origen, persistència i hora.
2. Una sospita no crea cap règim. La confirmació desa la frontera i la decisió en una sola escriptura atòmica. Els candidats automàtics de manteniment continuen a `regime_pending_events` i no resolen les incidències manuals.
3. `curve_context` comprova els bloquejos i els identificadors de revisió. No reutilitzar les ppm anteriors a un bloqueig. En tancar-lo, tornar a quantificar i regenerar els lliuraments afectats. Els fitxers externs ja emesos no s'editen.
4. La comparació de rèpliques utilitza àrees individuals. La composició conserva els segments i la traça prèvia. La seva àrea s'integra sobre la graella de la rèplica de destinació. L'àrea d'una rèplica preseleccionada encara pot aparèixer en algunes sortides sense decisió definitiva. Falta separar completament validació d'àrees i aplicació de recta.

## Fase 2 · Decisions DOC i règim instrumental (còpia de treball)

1. Verificar conserva les mesures. Analitzar invalida la quantificació quan canvien la selecció o els senyals.
2. Quantificar resol el règim per adquisició i selecciona només la recta Direct del mateix règim i mode. Una única recta posterior es presenta per revisar. Si se'n confirma l'ús, el motiu, l'hora i la signatura queden a `curve_context.approval`. Més d'una candidata requereix revisar el registre. Mai es modifica el registre des de la confirmació.
3. `hpsec_results.quantify_group` retorna `per_replica`, `contributors`, `decision`, `reason`, `doc_areas` i ppm finals o provisionals. Una mitjana no crea cap cromatograma nou. KHP conserva el diagnòstic per rèplica. `quantify_sample` sense context és un càlcul diagnòstic de baix nivell.
4. `quantification_pending` indica si cal executar el càlcul. `needs_review` indica si encara hi ha decisions pendents. Reobrir i exportar comproven la referència. Cap canvi de règim torna a escriure en bloc els resultats antics. Cal regenerar els lliuraments externs afectats.

## Actualització 2026-12-18 · Fase 1 en còpia

1. La sensibilitat UIB introduïda es desa a `sequence.uib_sensitivity` amb `uib_sensitivity_source` al manifest. No es modifica B5. El postrun DOC es retalla amb la mateixa funció en la importació i les dues càrregues del manifest. En reprendre sense canvis es conserva el detall de timeout UIB.
2. En refer des de l'assistent o iniciar un lot amb resultats previs, `preserve_results` copia i comprova els JSON d'etapa a `CHECK/history/<data_hora_microsegons>/`. Els marcadors posteriors es retiren després de l'èxit de l'etapa. El reset explícit també conserva una còpia dels JSON abans d'esborrar. Per recuperar decisions, comparar aquesta carpeta amb CHECK/data de la mateixa seqüència. La còpia conserva decisions anteriors sense confirmar automàticament els avisos nous.
3. El lot reutilitza la importació de la mateixa execució. La verificació prepara els registres locals en memòria i desa el conjunt al final. L'anàlisi deixa la quantificació pendent. El lot no passa a Quantificar. `stop_reason` identifica bloquejos per mostra.
4. Quantificar treballa sobre còpia. En acabar, comprova feina, objecte de dades i ruta, llegeix la versió compacta de disc i només hi aplica els camps calculats. Conserva notes i revisions de disc. Després del desat atòmic es pot publicar. Una edició invalida el càlcul pendent.
5. Exportar genera el paquet FAIR i l'informe. El tauler comprova quantificació, revisió correcta i els fitxers no buits results_SEC.csv i datapackage.json, amb data almenys igual a l'anàlisi. És un criteri de vigència per data, no una validació del contingut del paquet. Un canvi posterior de notes també pot fer que calgui comprovar el lliurament.

> Font única de veritat sobre: què escriu cada etapa a disc, les tres numeracions
> d'etapes, com funciona la càrrega diferida (per què un preview pot semblar buit),
> com neixen i es mostren els avisos, i què esborra cada reset.
> Mantenir-lo al dia quan es toqui qualsevol d'aquests punts. Citat des de `CLAUDE.md`.

Verificat contra el codi el 2026-12-04.

---

## 1. Què escriu cada etapa a disc

Els marcadors principals de la seqüència viuen a `<SEQ>/CHECK/data/`:

| Etapa (wizard) | Fitxer marcador (CHECK/data/) | Altres sortides |
|---|---|---|
| Importar   | `import_manifest.json` | `khp_measured_delay.json` + `khp_plots/` (alineació BP). **No** escriu el MasterFile (regla 3): compara `4-TOC_CALC` |
| Verificar  | `calibration_result.json` | `khp_plots/` (cromatogrames KHP) |
| Analitzar  | `analysis_result.json` | — |
| Quantificar| *(cap fitxer propi)* → derivat de `analysis_result.json` (`quantification_pending`) | — |
| Exportar/Resultats | `review_result.json` | `<SEQ>/RESULTATS/` (paquet FAIR i informe PDF) |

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

## RC1.1 · Rutes de treball

ConfigManager carrega hpsec_config.json i després només paths i ui de hpsec_local.json. Sense fitxer local admet la configuració antiga. L’obertura no migra ni escriu. En desar per primer cop la configuració antiga, primer desa la part local i després la compartida. Importar o exportar configuració científica exclou les rutes i preferències. La consulta del registre és de lectura.
