## RC1.1 · Distribució

Per validar el lliurament cal provar el codi publicat des d’una carpeta sense fitxers ignorats. La configuració de cada instal·lació es desa fora del control de versions. Vegeu RC1.md. No activar ni substituir rectes durant la prova d’instal·lació.

# HPSEC Suite — Working Notes (diari de sessions)

## Fase 4c · Cinc passos i assignació DOC (versió de treball)

Importar → Verificar → Revisar → Quantificar → Exportar. En avançar des de Verificar, l'anàlisi pendent s'executa en segon pla. Obrir una seqüència no la reprocessa. La cua mostra el progrés i les notes es poden associar a la mostra.
El manifest individual conserva les files i els temps finals de DOC Direct per rèplica, després del reajust BP si escau. L'actualització de 4-TOC_CALC requereix una acció explícita a Importar i crea una còpia de seguretat. Els grups i els manifestos antics sense mapa no admeten aquesta operació. No s'ha aprovat cap recta ni canvi de règim.

## Fase 4 · Revisar dins la seqüència · 2026-12-21

Revisar passa a la quarta posició dins la seqüència. Cap accés lateral. Els cinc índexs de persistència es mantenen perquè els fitxers i els resets siguin compatibles. El control de navegació és gui/widgets/stage_bar.py. La lectura d’una anàlisi existent no s’ha de notificar com a execució nova.

## Fase 4 · Espai de treball · 2026-12-21

Fase 4 sobre una còpia independent. Inici a la cua, abast de lot explícit, cobertura per canal, revisió DOC per mostra i resum abans d’exportar. Es manté el català. Les 47 entrades són grups de treball. Els assajos de la 297 i la 309 estan separats de l’inventari. Per reproduir el recorregut vegeu ../Fase4/Guia.html i ../Fase4/Informe.md.

## Fase 3 · Revisió DOC · 2026-12-21

Motor 7 · còpia HPSEC_fase3, derivada de HPSEC_nativa. El diagnòstic de forma usa TOC Direct cru i el rellotge local. El cim repetit es revisa abans del resultat. La rugositat i les variacions de pendent es conserven com a informació. Els controls KHP amb avís entren a Verificar. Sense canvis als ancoratges ni al factor 0,85. La cua de decisions s'obre des de la capçalera. Vegeu ARQUITECTURA_GUI.md i ../Fase3/Informe.md.

## Motor 6 · DOC Direct natiu i reparació per rèplica · 2026-12-21

Còpia HPSEC_nativa a partir d’HPSEC_orejas. Cas de regressió 297 LQ0462. En acceptar una reparació, la ruta anterior canviava de la intensitat nativa amb el temps traslladat a la intensitat interpolada amb dues màscares de cobertura. S’excloïen 180 i 181 s addicionals. La mitjana passava de 1246,32 a 1245,72. Amb el motor 6 conserva els nusos i arriba a 1267,02. No equival a conèixer l’àrea física de la mostra sense artefacte.

Regressions de rellotge, suport, desfer i canals a test_native.py. Reprocessament aïllat de 19 seqüències, simulacions de l’editor Qt en memòria i taules a ../Nativa. No s’han aprovat rectes ni modificat els criteris de calibratge, detecció, factor 0,85, simetria o residual. Les proves de l’editor utilitzen les quatre seqüències amb parelles a revisar. Queda pendent la validació científica dels ancoratges i l’alçada en COLUMN.

## DOC Direct i patrons KHP · còpia de desenvolupament · 2026-12-21

Punt de partida HPSEC_regimen. Treball exclusiu a HPSEC_unificado. Dades de prova a les còpies temporals de la còpia Dades3. No s'han aprovat rectes, canviat règims ni editat les dades originals.

- hpsec_results.curve_context és la decisió per a DOC Direct. Comprova data d'adquisició, mètode, règim, origen, vigència, incidències i coeficients. Una recta posterior o un patró posterior necessita motiu i autorització per seqüència. Cap pas a la recta local si falta referència. Les consultes de catàleg sense context només serveixen per a l'històric.
- hpsec_khp projecta el rellotge del continu a l'eix natiu mitjançant clock_targets. El pic de Verificar conserva finestra, rèpliques, àrea, reparació, ancoratge i intervals invàlids. El KHP no informa ppm de mostra ni fa servir l'àrea total. El control de recuperació aplica pendent, intercept i volum. Es conserven els límits de QC configurats. Revisar-ne l'adequació abans de l'ús rutinari.
- L'ajust SEQ_CAL presenta els punts pendents desmarcats. Una rèplica amb recàrrega dins la finestra no pot aportar àrea. La previsualització de la línia base no escriu ni publica ppm. Les decisions de la GUI sobre l'ajust temporal no s'apliquen al registre fins a l'acció explícita corresponent.

Casos clau. A la 303 R2, el màxim passa de 5,80 a 23,35 min en l'eix natiu. Àrea proposada 5214,59 en lloc de 13662,48. Canvien 14 àrees diagnòstiques per l'alineació. A la 304 KHP05 només es proposa R2, 322,39. La 305 conserva els dos pics de 0,25 ppm. La 306 té els dos nivells baixos sense proposta. La 309 continua sense recta compatible. En 19 seqüències, 41 ppm provisionals idèntiques, cap definitiva. Taules a ../Unificado. El continu i la finestra nativa de 303 donen àrees diferents i cal revisar-les. Pendent també el balanç de fraccions, fora d'aquest canvi.

Bateria final en 11 blocs aïllats. 58 proves, 456 comprovacions, 456 correctes, 0 fallades i 0 fallades conegudes.


## Selecció DOC · motor 5 · 2026-12-21

La reparació de la mostra s’aplica a cada rèplica neta alineada abans de la selecció. Distingir el càlcul de límits sobre còpia suavitzada de la substitució explícita del cim. Automàtic recupera les fonts anteriors a la composició i manté les reparacions manuals. Per retirar-les, Desfer. No usar la UIB per substituir una recàrrega. Vegeu ../Seleccion/Guia.html.


## Mitjana DOC · motor 4 · 2026-12-21

Substitueix el criteri del motor 3 per a interrupcions. La mitjana de les àrees individuals queda com a diagnòstic. El resultat ve dels segments comuns de la mitjana DOC, sense unir buits ni emprar UIB. No extrapolar el carboni de l’interval no mesurat. El residual és informatiu, sense realineació automàtica. No es canvien llindars ni règims. Vegeu ../Areas/Informe.html.


## Planificació HPSEC · 2026-12-21

Plantilles provisionals basades en 303 i 307–308. En BP, minimitzar blancs MQ per protegir mostres i KHP a inici fix. Avisar si se separen rèpliques. Recàrrega per reposició de reactius, dades invàlides encara que hi hagi senyal UIB. Distingir primera fila TOC, cicle i durada. Vegeu ../Planificador/Informe.html.


## Rellotge d'injecció i mitjana DOC · còpia experimental, motor 3

1. El manifest complet i el diferit comparteixen el constructor del rellotge. La lectura immediata respecta les files desades. No es canvien el MasterFile ni el DAD.
2. En analitzar, hpsec_temporal.attach incorpora provenance.timeline amb la línia HPLC, la referència temporal absoluta, l'interval de files TOC, les hores, la cadència, l'origen i els motius de revisió. El temps local es conserva. origin_s és la diferència entre el rellotge TOC de la finestra i el de la injecció. No és un retard físic. En BP es mantenen les etiquetes KHP de provenance.alignment. En COLUMN el shift ja aplicat només es trasllada al temps natiu quan es verifica que les intensitats originals netes reprodueixen la traça processada.
3. comparison.doc.timeline informa del Pearson, la cobertura, el desplaçament entre talls i el residual diagnòstic. El residual no s'aplica. Els paràmetres a temporal_model són provisionals. Un error d'assignació no autoritza la mitjana. Reanalitzar els resultats antics sense rellotge. No tornar a quantificar a partir d'una mitjana antiga.
4. Quantificar conserva diagnòstics individuals, decisió i contribuents. mean_trace conté segments sobre la unió dels temps natius en suport comú. Amb continuïtat, integrar la traça comuna. Amb interrupcions internes, conservar la mitjana de les àrees individuals, que poden incloure trapezis sobre buits. common_areas i common_area_change_pct són el contrast, no una imputació de carboni. Si la diferència supera el llindar d'àrea, cal revisió. No usar la coincidència global per validar fraccions ni el règim de resposta. Selecció manual, reparació i composició continuen disponibles.
5. Les taules i els diàlegs Qt utilitzen la mateixa procedència i projecten la segona traça a l'origen de la primera. Les marques de timeout es conserven, i la composició torna a la graella de destinació. No hi ha cap pas de confirmació nou. Informació del pilot a ../Temporal/Informe.html.


## Incidències i règim de resposta analítica · còpia de fase 2

La resposta analítica pot canviar per motius instrumentals, experimentals, metodològics o desconeguts. La incidència, l'impacte en una SEQ i la frontera del règim es decideixen separadament. La 309 continua sense causa ni persistència establertes. Les proves han simulat decisions en registres temporals, sense cap alta en l'històric compartit.

La concordança es compara entre rèpliques de cada mostra. Els llindars d'avís no han estat validats com a criteris d'acceptació automàtica. En BP un desplaçament simulat de 3 s modifica la classificació de tres exemples de la 287. Pendent de decidir com validar les àrees de mostra abans de quantificar. No s'ha afegit una confirmació global de la seqüència.

## Fase 2 · Decisions DOC i règim instrumental (còpia de treball)

La data d'adquisició determina el règim. La recta del juny està assignada al bloc inicial i no serveix per a la 309. Una frontera es pot marcar per qualsevol motiu documentat. No s'ha canviat el registre. Cal discutir la validació amb patrons independents abans de triar entre multipunt i ajust local. Les proves de la còpia autoritzen només simulacions temporals. L'àrea de pic del patró i l'àrea total de la injecció són mesures diferents.

## 2026-12-18 · Fase 1 a la còpia HPSEC_Fase1

Objectiu de la fase 1. Conservar les fonts i els resultats, compartir el procés entre assistent i lot, i detectar errors abans de publicar. Canvis sense traslladar al projecte original. Vegeu `hpsec_workflow.py`, `test_fase1.py`, `test_reobertura_fase1` i el registre de CANVIS.

La comparació amb importació directa ha detectat dues diferències en reprendre del manifest. A 287 BP, LQ0204 R1 perdia TIMEOUT_IN_PEAK en reemplaçar les incidències UIB per les de la finestra Direct reassignada. A 293 CAL, MQ2 R2 incloïa el postrun. Ara es recuperen la incidència i la finestra inicials. El manifest antic pot no tenir informació UIB suficient. En aquest cas cal comprovar la importació abans de donar per bona la selecció.

La prova numèrica continua expressament després dels avisos, amb finalitat de comparació. El lot operatiu s'atura per seqüència. Cap canvi de recta, fórmula, fraccions ni regles de selecció. Pendent validar la política científica per règim, les decisions de rèplica i la interfície de revisió. El KHP2 de 309 segueix fora de valor nominal.

Historial detallat de decisions i troballes per sessió. Separat de
CLAUDE.md perquè el context de sessió no carregui ~700 línies de diari;
consultar quan es necessiti el context històric d'un tema concret.

> Last updated: 2026-12-15



### Error d'importació + QC de línia base i IC a Verificar — 15/12/2026 (vespre)

Tasca A: tret l'import local de `create_anomaly` a `import_sequence` (f88d82c); 262, 262B,
282B, 283, 284_BP s'importen; les 48 d'abans idèntiques (78.313 cel·les). 257: MasterFile zip
truncat (sense directori central, 02/12 23:00). Fitxers ambigus = injeccions amb nom repetit.
Tasca B: `hpsec_qc_linia_base.py` (càlcul únic; l'script de totes les SEQ hi delega, sortida
idèntica). Verificar calcula en fil (≈6 s després que la UI respongui; l'arrencada del fil es
difereix amb QTimer perquè no alenteixi l'obertura). ppm per al 5 %: camí nou + calibració local
principal desada (`pick_calibration` = la mateixa tria que calibrate_from_import: més conc., més
volum). 292: el manifest desat (import antic) té MQ3 com a mostra R1; la re-importació d'avui la
fa PARADA → Verificar mostra 17 injeccions i la taula 16. IC: 0 a gairebé tot; continu > 0 a 206
(2024, 8,4 ppb), 305/306 (CAL, juliol 2026) i 309 (3,9); no segueix el canvi de règim del 14/05
(299/300/303 = 0). Cabals àcid 5 / oxidant 2 / flush 240 constants a totes. Històric nou:
`REGISTRY/QC_LiniaBase_History.json` (una entrada per SEQ); càrrega inicial a `_verificacio/`,
pendent de permís per copiar-la al REGISTRY.

### QC de línia base: dades de totes les SEQ — 15/12/2026

`_verificacio/qc_linia_base_totes.py` (memòria cau per SEQ a `_verificacio/_cache_qc_lb/`,
~55 min la passada sencera; `--nomes-taules` refà taules). k = àrea del PIC del KHP per ppm
(l'àrea total amb una sola conc. arrossega el fons: total/pic 1,4–2,4 COLUMN, 5,4 a la 303).
Troballes: BP regla tria final (61 %) → diferència = deriva dins la finestra; COLUMN diferència =
nivell 0–10 min vs [−2,0), no deriva. Proposta QC = incertesa |b_regla − b_mediana|·D/k.
Bug real: `hpsec_import.py:5170` UnboundLocalError create_anomaly (import local a 5618) →
262, 262B, 282B, 283, 284_BP no s'importen. Avisos de línia base: cap pantalla pròpia (només
tooltip genèric del dashboard). Llindars a hpsec_config.py + duplicats al mòdul, no al json.

### Continu únic, fase 1b — 15/12/2026

Línia base FORA d'abast (decisió de la usuària): el camí nou fa servir la regla d'avui. La
regla sobre la finestra actual reprodueix el valor actual sempre; les diferències vénen només
de la finestra. KHP: `detect_main_peak(target_t=…)`, sense pic → sense àrea. BP [−1, 9].
Troballes: 308 el Sievers puja de 127 a 430 durant MQ3 R2 i cau a 15,6 al final (MQ2 R2,
base actual 15,65 → 86,6 ppm); 300 inestable de +16 a +19 després de l'última injecció. Les
petites diferències de fracció entre camins = desalineació sub-mostra (0,5–2,5 s) en vores
amb pendent + punts dins la fracció. `baseline.bp_end_pct` de la config no el llegeix ningú.
Comprovació «camí actual intacte»: worktree de HEAD + bolcat (3.732 valors, 0 diferències).

### Continu únic, fase 1 (camí en paral·lel) — 15/12/2026

`hpsec_continuum.py` + `_verificacio/continuo_unico_fase1.py` (taula a disc, .csv ignorat).
Troballes: el retard KHP mesurat = l'actual a ≤ 0,0001 a 7 SEQ; un sol retard per SEQ basta.
`analyze_sequence` NO usa el shift de la calibració que se li passa: carrega les calibracions
actives del disc (`get_all_active_calibrations`) i n'agafa `shift_direct`; per comparar sense
shift cal pegar aquesta funció. El 2-TOC s'allibera en acabar la importació (s'ha de rellegir).
303: la calibració activa té shift +15,22 (alinea un pic DOC a 3,5 min, no el KHP) → tot
desalineat 17,5 min. 288: el Sievers s'acaba a 2.669,8 min (LQ0204 R2… sense DOC directe).
UIB 306 saturada sencera (≈999,6). La línia base del pla (mediana [−2,0)) baixa els blancs
de la 288 un 26–32 %: decisió pendent de la usuària.


### Regla 3 (res escriu sense botó) — 11/12/2026

Implementada (a)–(e): 4-TOC_CALC es compara per hores i només s'escriu amb «Actualitzar
4-TOC_CALC»; Samples_Index/KHP_History/QC_History només en executar l'etapa; KHP amb avís =
`decision: pendent` (fora de la recta fins acceptar a QC/KHP); referència sense migrar/desar;
cap panell executa en mostrar-se; «Processar tot». 288: la seva fulla 4-TOC_CALC està escrita
amb el delay corregit 5,07 (34 injeccions difereixen de les hores, 2,64).
**Lliçó (incident):** qualsevol test/script que obri la GUI ha de neutralitzar `cfg.reload()`
— el dashboard rellegeix la config i tornava a apuntar a Dades3/REGISTRY. Usar `_GuiSession`
de `test_robustesa_audit.py` (fa també la comprovació). Mai `gc.get_objects()` per esperar fils.
Pendent fora de la tasca: el dashboard en lot i el diàleg de sensibilitat UIB escriuen el
0-INFO del MasterFile; calibrate/analyze encara escriuen CHECK/data quan es criden des d'un script.

### Informe HTML per SEQ (substitueix els PDF) — decisió 30/11, generador RECUPERAT 11/12

**Decisió de la usuària (30/11/2026, sessió 6533d07e):** l'informe de cada SEQ passa a ser
un **HTML interactiu** («ningú diu que calgui PDF»): un únic informe per seqüència,
navegable, amb zoom, que s'incrementa segons s'avança; reaprofita la idea del visor HTML.
Versions FULL (matriu DAD com a imatge, export PNG de les gràfiques) i LITE.
Estat 02/12: **prototip fora de la Suite** (llegeix `CHECK/data/analysis_result.json` +
Export3d); objectiu = **substituir els PDF** i integrar-lo a la Suite quan estigui validat.
Exemples: `Downloads\HPSEC_informes\` (298 FULL/LITE, 288 FULL).

**Incident:** el generador vivia al scratchpad temporal de la sessió, no es va desar al repo
ni a les notes, i el temp es va netejar → codi perdut i decisió sense registre (11/12 vaig
dir, erròniament, que no s'havia decidit).
**Recuperat 11/12** del registre de la sessió (darrer Write 02/12 09:48 + 29 Edits fins a
10:24, tots aplicats) → **`hpsec_informe_html.py`** a l'arrel (NO a `research/`, que és
gitignored). Verificat: regenerat sobre còpia de la 298 → closca HTML/JS/CSS idèntica
(0 línies) a `288_informe_FULL.html` (generat 11:24, després de l'última edició).
Sortida de prova: `Downloads\HPSEC_informes\298_informe_FULL_recuperat_v01.html`.
Ús: `python hpsec_informe_html.py <carpeta SEQ> -o <sortida.html>` (només llegeix).

**Pendent:** integrar-lo a Exportar en lloc del PDF (amb la nota del salt de línia base i
les marques †) i decidir FULL vs LITE.

### Verificar: vistes del continu (2026-12-10; commit c6313a2)

Detall a `CANVIS.md` (10/12) i `FLUX_DADES.md` §3b. Vista per injecció (KHP en panells),
taula KHP, finestres DOC + límits d'integració, procedència, escala sense PARADA, origen
del delay, hora real.
- **Atenció en llegir la taula:** amb delay mesurat dels mateixos KHP, DOC−254 ≈ 0 per
  construcció; la columna útil és «amb delay esperat» (309: +0,82; 292: +0,32…+0,39).
- **Trobat a la 292 BP:** KHP5 R2 delay 3,42 vs 3,96–4,03 la resta (DOC ample/aplanat).
- **Trobat a la 292 BP:** la UIB surt ~3,6 min després del 254 al continu (a la 309
  COLUMN coincideix). No tocat; mirar l'origen de temps dels CSV UIB en BP.

### Traçabilitat fitxer ↔ injecció (2026-12-04 vespre; commits 553939b, 43911dd, 380e0db)

Detall a `CANVIS.md` (17:10, 17:45, 18:20) i `FLUX_DADES.md` §1b.
- **Emparellador únic** a la importació (`assign_injection_files`). Contrast amb 49 SEQ:
  41 idèntiques. Ambigüitats REALS que faran BLOCKER en reimportar: 262 i 262B (Inj#
  duplicat a la mateixa mostra: EX6-L-25-02, POST_O3), 282B/283/284 (dues tandes de MQ amb
  la mateixa clau al parseig; error anterior, no resolt). 279B guanya 22 UIB que el
  manifest vell no tenia. DAD1A abans no funcionava mai (buscava `_R1`).
- **FAIR** exportava l'espectre complet de la rèplica DOC en lloc de la DAD (69 de 492
  mostres) i 34 mostres amb nom de fitxer ≠ nom únic no tenien espectre: corregit.
- **Empremtes** al manifest (relpath/mida/mtime/sha256); només la 309 en té (reimportada).
  La resta, en reimportar.
- **Pregunta oberta per a la usuària (del revisor):** els noms «MQ»/«MQ1» de la seqüència
  els posa qui la llança o segueixen una convenció fixa? (Les dades mostren que Agilent
  renombra la 2a tanda de «MQ» a fitxers `MQ1_n`.)

### 309 COLUMN: regressió de delay, registre contaminat i continu de Verificar (2026-12-04 tarda)

Detall per canvi a `CANVIS.md`; mapa actualitzat a `FLUX_DADES.md` (§1, §3b, §4, §5, §6).
- **Regressió (meva, `30b3e9b`):** obrir a COLUMN el bloc d'alineació BP va fer córrer
  `reassign_bp_by_dad254` (finestres de 11 min) → DOC retallat → desfàs fals −17,9 →
  «Corregir delay» va escriure `Net delay (Suite)=25.7059` al 0-INFO → pic DOC KHP a 40,68.
  La meva «verificació» comptava files; era fals que el MasterFile fos correcte.
  Restaurat el backup 13:51:50 (erroni a `309_SEQ_MasterFile_ERRONI.xlsx`).
- **Valors de referència 309** (KHP2_R1): pic DOC 22,75 min (4-TOC_CALC), 254 nm 21,93,
  delay hores 43,637, ≥1100 punts. `direct.t` de la Suite té t=0 a l'inici de finestra
  (1,45 min abans de la injecció) → pic 24,20, DOC−254 = +2,27 (obert, decisió pendent).
  Delay mesurat pel KHP al continu: 44,46.
- **Registre contaminat:** KHP_History tenia una entrada 309 «BP» (shift +17,93) i QC_History
  dues de la regressió → selector COLUMN/BP a Verificar. Tretes (còpies `.bak_…regressio309`).
  Sospitosa antiga NO tocada: 303 COLUMN shift +15,2 (15/10).
- **Continu de Verificar:** emparellament per subcadena («MQ» dins «MQ1_…») posava `MQ_1.CSV`
  a MQ1 i la UIB de la PARADA a MQ rèp. 2; DOC sense desplaçar fora dels blocs KHP (reserva 0).
  Arreglat: nom exacte + ordre d'aparició, DAD1A (=254, corr 0,999), buits, delay de seqüència.
  8 SEQ BP comparades: 0 delays i 0 fitxers canviats.
- **Defenses noves:** test de referència 309 (detecta l'ERRONI), BLOCKER
  `CAL_DELAY_IMPLAUSIBLE` (COLUMN >3 min), regla 8 a `CLAUDE.md`, PARADA no és mostra.
- **Següent (revisor):** emparellador únic fitxer↔injecció per a tota la Suite + manifest com
  a font única amb huella (sha256/mida/mtime) + procedència visible.

### Règims: el "nou règim" és canvi del DETECTOR TOC, no columna ni química (2026-12-04)

**Pregunta de la Maria:** amb el règim nou els pics BP semblen eluir més d'hora I
ser més amples — "no lliga" (eluir abans = menys eixamplament, no més). I: estan
alineats amb el 254?

**Comparativa decisiva DOC vs 254 (DAD en línia), BP KHP5, 292 inicial vs 304 nou**
(`research/calibracio_regims/bp_254_vs_doc.png`, script scratchpad `bp_254_overlay.py`):
- **254 (pic REAL, en línia, sense reactor ni delay): IDÈNTIC als dos règims.**
  RT 1,09 min i FWHM 0,33 (0,333 vs 0,320). El pic real no es mou ni s'eixampla.
- **DOC Direct:** 292 → RT 4,00 / FWHM 0,93; 304 → RT 2,87 / FWHM 1,00.
- Per tant tot el que es mou al DOC és ARTEFACTE del detector TOC, no cromatografia:
  1. **Delay del DOC** (TOC aigües avall del DAD) s'ha escurçat: inicial ≈ 4,00−1,09 =
     2,9 min, nou ≈ 2,87−1,09 = 1,8 min (~1,1 min menys) → el pic DOC *sembla* més
     d'hora. El delay el mesura la Suite per seq des del KHP → ja s'ajusta (no és bug).
  2. **Dispersió del detector:** el DOC sempre eixampla ~3× el pic real (0,33→~1,0).
     La diferència entre règims (0,93→1,00 a BP) és mínima i del detector.
  3. **La integració del BP està bé** (BP reassigna finestres per DAD254,
     `reassign_bp_by_dad254`); el "tall de flanc" que semblava era forma de resposta
     del detector amb delay diferent, no sub-integració. (Hipòtesi de "clip" descartada.)
- **Conclusió:** el règim nou = canvi del detector TOC (guany ×10 + delay més curt +
  lleu dispersió). **Columna i química intactes** — el 254 en línia no s'ha mogut.

**Carboni inorgànic (IC, fulla 2-TOC, col·lumna IC(ppb) — la Suite l'ignora):**
escaneig de totes les seqs (`ic_scan_all.py`). **Només 298_SEQ té IC anòmal:** IC
màxim ~13.000 ppb en ~500 punts al FINAL del run, amb TOC negatiu (−7k a −12k) =
càrrega massiva d'inorgànic que satura la mesura (TOC=TC−IC). 298 és l'última seq
abans del tall (299 = 14-05). **298 NO té encara eixamplament** (KHP2 FWHM 0,93 normal);
l'esdeveniment IC precedeix el trencament però hi ha 2,5 mesos de salt (298 03-03 →
299 14-05) → correlació forta, no causació provada. Encaixa: un embat d'inorgànic pot
haver tocat el reactor del TOC → d'aquí el canvi de detector. **Proposta oberta:**
seguir IC com a mètrica de salut (IC màx + punts amb TOC<0) — la Suite no ho fa i
hauria avisat abans del tall.

**COLUMN encreuat (293 vs 305, `col_254_vs_doc.png`):** 254 real IDÈNTIC (RT 20,87,
FWHM 0,28 als dos); DOC mateix RT però amplada 0,93→1,27 (+36%). La columna NO hi posa
res — el +36% també és dispersió del detector TOC.

**EL DELAY DOC↔cromatògraf HA CANVIAT (hipòtesi de la Maria, confirmada):**
- Gap DOC−254 per KHP (eix HPLC real; 254 sempre a RT 1,09 al BP): inicial ~2,9 min
  (292/295) → nou ~1,8 min (304), balla seq a seq (299 1,84 · 300 0,98 · 307 1,11 ·
  308 2,38). Dins d'una seq és net i únic (304: mitjana 1,75, sd 0,04 sobre 5 KHP).
- **Per què 254 se superposa entre règims però el DOC no:**
  - COLUMN (`hpsec_analyze.py:1489`): mesura el shift del KHP i l'APLICA al senyal DOC
    → DOC cau al rellotge del 254 → DOC−254≈0 (`applied=True`, shift −1,0 a −2,3 min).
  - BP (`reassign_bp_by_dad254`, `hpsec_import.py:3638`): calcula `delay_real` per
    injecció (pic 254→pic TOC) i l'usa NOMÉS per assignar finestra↔injecció; NO desplaça
    el senyal DOC. `applied=False, shift=0` ("BP: finestres ja alineades"). Per això el
    DOC BP es queda `delay` min tard i, com que el delay varia, sembla desalineat.
  - `bp_alignment` (amb delay_real) NO es persisteix a disc (intern de l'import).
- **CORRECCIÓ (abans deia erròniament que no afectava quantificació):** verificat amb
  el motor real (`import_sequence`, logs BP) → al RÈGIM NOU l'alineació BP ESTÀ TRENCADA:
  - 292 (inicial): net delay 3,64 (clocks), 12 delays reals, **17/17 reassignades** ✅
  - 299/304/308 (nou): net delay ABSURD (−7,36 / −10,36 / +43,64 min) →
    build_bp_continuous_dad254 calcula **0 delays reals** → `reassign_bp_by_dad254: cap
    delay real disponible` → NO reassigna → finestres BP nominals, SENSE 254 ❌
- **ARREL (fum de la pistola):** net delay = `FLUSH − (Hora_HPLC − Hora_TOC)`
  (`hpsec_import.py:2496-2500`; prioritat "Net delay (Suite)" > B12 > clocks, L2457-2500).
  0-INFO: 292 Hora HPLC 14:40 = Hora TOC 14:40 (desfase 0 → net 3,64). RÈGIM NOU les hores
  DIVERGEIXEN (299: 11:51 vs 11:40; 304: 13:50 vs 13:36; 308: 11:19 vs 11:59) → desfase
  11/14/−40 min → net delay brossa. **La metadata d'hores va deixar d'anar sincronitzada
  al 14-05** (no és detector ni columna).
- **FIX (ja a la Suite):** fixar "Net delay (Suite)" al 0-INFO = delay del KHP (gap
  DOC−254: 299→1,84, 304→1,75, 308→2,38) i reimportar → prioritat sobre clocks → reassign
  corre. Panell Verificar/Calibrar ho ofereix (`update_masterfile_delay`, hpsec_delay.py;
  preserva B12).
- **Impacte:** totes les BP del règim nou (299,300,304,307,308...) tenen l'alineació 254
  NO garantida fins corregir el net delay — abans de donar per bona cap quantificació BP nova.

**REVISIÓ (la meva proposta de net delay era ERRÒNIA):** el matching de
`build_bp_continuous_dad254` (L3419+) IGNORA "Net delay (Suite)" (L3428) i la seva
`expected_delay` ja captura bé el desfase (clocks: 304 −10,36 ≈ mesurat de dades −10,04).
El bug real = `search_min = max(0, expected_delay − 5)` (L3457): amb delay NEGATIU
(rellotges desincronitzats al règim nou) la finestra queda buida → 0 delays → reassign OFF.
- **FIX 1 aplicat (clamp, L3457):** `search_min = max(expected_delay − SEARCH_MARGIN,
  −(cadence−1))` — permet delay negatiu, acotat per cadència. Verificat motor real:
  292 17/17 (intacte) · 299 ara 11/12 (delay −7,0) · 304 ara 15/15 (delay −10,1, sd 0,02).
  Tests 77/0.
- **308 ENCARA 0:** les seves Hores 0-INFO (HPLC 11:19 vs TOC 11:59 = 40 min) donen
  expected +43,64, 40 min lluny del delay REAL (de dades, ±½cadència: **−2,4 min**, 18/22
  consistents). El clamp no hi arriba.
- **Dades COMPLETES verificades** (crític per Maria): 304 16.164 punts TOC / span 1100 min
  / cadència 4s / 15 inj / 10 DAD; 292 16.122; 308 5.613 (run curt, 24 inj). Res truncat.
- **FIX 2 PENDENT (robust, el que vol Maria — res hardcoded):** no ancorar la cerca a les
  Hores del 0-INFO (fràgils, mal entrades al règim nou). Derivar el delay del senyal:
  aparellar pics TOC↔injeccions PER ORDRE (k-è pic ↔ k-èsima inj, immune al desfase),
  `delay = mediana(t_toc_k − t_dad_k)`; hores 0-INFO només com a sanity check. Recupera
  292/299/304/308 uniformement. Implementar + verificar totes les BP noves + tests.

**UIB com a discriminador clock-free (idea de la Maria) — RESOLT:**
- UIB = detector inline real (fitxers `*UIB1B*`, `llegir_doc_uib` L868), rellotge HPLC,
  NO afectat per l'hora del TOC. Comparar-lo amb 254 aïlla canvis reals dels de registre.
- **UIB cru vs 254 cru** (KHP1): 292 inicial UIB−254 = 3,61 min; 304 nou el fitxer UIB
  comença a t0 = **−3,63 min (= −flush 3,637)**, pic a 1,26 → sobre eix comú UIB−254 =
  **3,80 ≈ 3,61** → **delay inline INVARIANT**. El "desplaçament" aparent (3,6→0,2) de
  dades processades era perquè l'ORIGEN de temps del fitxer UIB es va desplaçar −flush al
  règim nou (convenció de registre, no física — cau clavat al flush).
- **Conclusió:** 254 idèntic + UIB−254 invariant → **columna/elució/detector inline tots
  intactes, cap canvi cromatogràfic real.** Els "canvis de delay" = artefactes de registre
  del règim nou (desync rellotges HPLC/TOC + origen UIB −flush), no físics.
- **ÚNIC canvi físic real = GUANY → UIB SATURA** per ≥3 ppm (sostre dur 679; KHP3=KHP5=679,2;
  flat-top 12→18 punts). Direct/TOC NO satura (creix 178→1849). A conc baixa UIB creix bé.
  292 UIB lineal (11,8→444). CORREGEIX la meva lectura "UIB desplaçat=canvi real" (era
  sobre dades mal alineades).
- Dades COMPLETES (crític Maria): 304 16.164 punts TOC; 292 16.122; 308 5.613. Res truncat.

**ENFOC CORREGIT (Maria):** NO abandonar les hores del 0-INFO (són la correcció física
bona: 304 hores correctes → expected −10,36 ≈ real −10,07 → el clamp ja alinea). El que
cal és (a) el clamp [FET], (b) un GATE de recompte de pics, (c) corregir hores mal anotades
(308: +43,64 vs real −2,4 → el desfase real és ~+6 min, no −40).

**FIX 2 FET — Gate de recompte de pics BP (2026-12-04):** cada injecció NO-control amb pic
DAD254 ha de trobar el seu pic TOC (BP és curt → mala alineació = assignació incorrecta).
- Codi nou `IMP_BP_ALIGN_INCOMPLETE` (WARNING, no invalida) a ANOMALY_CATALOG
  (hpsec_warnings.py).
- Gate a `import_sequence` (hpsec_import.py, després del reassign): si
  `n_matched < n_noncontrol_amb_DAD` → avís "Alineació BP incompleta (n/N pics aparellats)".
- Bug latent arreglat de passada: `from hpsec_warnings import create_anomaly` LOCAL dins
  l'except de BP convertia create_anomaly en variable local de tota la funció
  (UnboundLocalError en usos anteriors) → tret (ja ve de l'import de mòdul).
- Verificat motor real: 292 12/12 OK · 304 10/10 OK · 299 6/6 OK · **307 0/18 AVÍS** ·
  **308 0/18 AVÍS**. Tests 77/0. (307 i 308: hores donen delay fora del rang del clamp →
  cal corregir hores.)

**FIX 3 FET — matching BP honora "Net delay (Suite)" (2026-12-04):** incoherència corregida.
`build_bp_continuous_dad254` (hpsec_import.py) ara prioritza expected_delay =
"Net delay (Suite)" > "Net delay" B12 > hores HPLC/TOC > FLUSH (igual que el lector
principal L2457). Abans el matching IGNORAVA el valor Suite (L3428) → la correcció de delay
mai arribava a l'alineació BP. A més, `n_expected` (injeccions aparellables: pic TOC esperat
dins la finestra TOC) afegit a bp_alignment i usat pel gate, per no comptar injeccions fora
del registre TOC (p.ex. KHP2 amb t_hplc<0, injectada abans que el TOC comencés → no
aparellable, no és desalineació).

**CORRECCIÓ 307/308 APLICADA (2026-12-04):** net delay real mesurat de les dades (consens de
17-18 injeccions, no un sol KHP): **307 = −2,71 min** (sd 0,05), **308 = −2,45 min** (sd 0,13).
Escrit "Net delay (Suite)" als MasterFiles via `hpsec_delay.update_masterfile_delay` (B12
original +44,64/+43,64 conservat; backups `*_backup_20261204_*.xlsx` a Dades3). Reimport:
307 17/17 OK, 308 17/17 OK. ⚠️ Cal **re-importar 307/308 des del dashboard** (botó
"Re-importar des de MasterFile") perquè els manifests es regenerin amb l'alineació corregida.
⚠️ Això NO valida els ppm del règim nou (segueixen sense recta vàlida ×8 — tema a banda).

**IMPACTE A LES ÀREES (verificat 2026-12-04):** quan reassign retorna 0 delays, NO re-extreu
→ les mostres conserven la finestra de la importació inicial (net_delay dolent). Prova amb
307 (estat vell +44 des del backup, junction a Export3d): finestres ~700 files (~1,5
injeccions, ~44 min) desplaçades; LQ4171 àrea ×4,5 equivocada (mesurava una altra regió).
**Les àrees de les seqs afectades eren DOLENTES** (misassignació sistemàtica, no soroll).
Cal RE-IMPORTAR *i* RE-ANALITZAR, no només re-importar.

**ESCANEIG GATE A LES 23 BP (2026-12-04):** 3 amb àrees silenciosament dolentes (totes per
hores 0-INFO mal anotades), ara totes 3 corregides via Net delay (Suite) + backup:
- **307** +44,64 → −2,71 (17/17 OK) · **308** +43,64 → −2,45 (17/17 OK) ·
  **277** +62,64 → −0,76 (20/20 OK, 20/20 consistents a la mesura).
- **261C_SEQ_BP**: 12/13 — alineació BONA (+1,95), 1 injecció feble/absent
  (`2025-PTLL-03-04`), NO és desalineació → revisar només aquella mostra, no corregir delay.
- **261D_SEQ_BP**: import FALLA — el MasterFile de Dades3 (`261_2_MasterFile.xlsx`, nom
  estrany) té el full `1-HPLC-SEQ` BUIT (només capçalera, 1×17). A OneDrive
  (`UdG365_HPLC-DAD - General\Dades\261D_SEQ_BP\`) NO hi ha MasterFile corregit: hi ha
  `261C_SEQ_v11.xlsx` (mal anomenat/ubicat, és 261C) amb injeccions al full `1-HPLC-SEQ_RAW`.
  O sigui: la còpia local està buida en aquell full i l'original tampoc és un MasterFile vàlid
  de 261D. No és problema d'alineació.
  → **FIX Suite (2026-12-04): nota clara per full HPLC buit.** Codi nou `IMP_HPLC_EMPTY`
  (BLOCKER) a ANOMALY_CATALOG. `parse_injections_from_masterfile` ara distingeix full FALTA
  vs full BUIT (missatge específic). `_generate_import_warnings` encamina l'error buit a
  IMP_HPLC_EMPTY i ja no duplica els "ERROR:" com a IMP_NOTICE. El camí de retorn anticipat
  (sense injeccions) ara TAMBÉ genera warnings_structured (abans sortia sense nota a la barra).
  L'acció de la nota recorda comprovar la sync Dades3↔OneDrive. Verificat amb 261D: 1 nota
  blocker neta. Tests 77/0.
- Altres 18 BP: OK.

**Pendent:** re-importar+re-analitzar 307/308/277 al dashboard (àrees velles dolentes);
revisar mostra `2025-PTLL-03-04` de 261C; arreglar MasterFile de 261D (falta 1-HPLC-SEQ).
Registre de rectes per règim = decisió manual. Avís SATURACIÓ UIB = proposta oberta.
(HPSEC va a GitHub; Dades3 NO es commiteja — és dades.)
IC com a mètrica de salut (IC màx + punts TOC<0) = proposta oberta.

### Auditoria exhaustiva de codi + neteja (2026-11-30)

**Mètode:** 6 revisors experts en paral·lel (general-purpose), un per bloc del codi
(68.5k línies: motor×4 + export + GUI×2), encàrrec comú: cadenes trencades (èmfasi
en òrfens de l'eliminació UIB), bugs, codi poc optimitzat, comentaris/codi mort.
Revisió, no edició; cada troballa verificada per mi al codi real abans d'aplicar.

**Per què surten ARA:** fins ara "robustesa" = test_robustesa_audit (77 checks,
comportament sobre escenaris coneguts) + AUDITORIA_ROBUSTESA_v01 (S1-S8). Això
NO exercita casos límit. La revisió estàtica és una altra lupa; i part dels
defectes són conseqüència dels refactors recents (UIB per capes → òrfens;
extracció BP → vestigis; migració data_folder→data_folders → lectures velles).

**5 HIGH (reals, verificats, arreglats):**
- hpsec_config: DEFAULT_CONFIG.copy() superficial → set() emmetzinava els defaults
  de tot el procés. deepcopy. (verificat runtime)
- hpsec_import compute_toc_calc: descartava l'avís CRÍTIC de delay desconegut
  (assignació TOC→injecció incorrecta) → acumuladors + preservar a 4738.
- hpsec_reports:733 logger indefinit → NameError sense calibració.
- export_panel: cfg.compute_fingerprint() inexistent (fingerprint FAIR mai sortia)
  + atribut wizard inexistent (_main_wizard/process_wizard → process_panel).

**MEDIUM/LOW aplicats:** reset twin_match_pct a la cache; fuga callbacks mpl
Històric (tooltips SEQ equivocada); KeyError estimate_delay_impact; fallback config
mort a reports (get_data_folders); òrfens motor (3 claus persist always-None,
compare_signals/calc_pearson/calibrate_factor morts); 9 `except:` nus → Exception;
codi mort (migrate ×2 funcs, import errors no-op, config helpers, analyze version
header + locals); guard KeyError get_all_fractions; logs.

**Fals positiu enganxat:** samples_db bp_data NO és mort (el panell l'escriu a :336).

**Verificació:** firma Direct IDÈNTICA (588) + 77/77 a cada commit que toca motor.
Commits 7af16b2, 3cf94a6, 676540a, af1d5dc, a7a0da1, d665e24.

**Deixat a propòsit (decisió usuària / estil amb risc):** menú mort _setup_menubar
(wire o treure?); 141 colors hardcoded (refactor gran, invisible); debounce cerca
dashboard + threading samples_db (perf, no bugs); format_value zero-trap, duplicats
254 "backward compat"; _flagged_samples quantify (intenció de comportament); nit
de la data TOC il·legible (impossible amb MasterFiles d'instrument).

### Rendiment de la GUI — auditoria i fixes (2026-11-30)

**Motiu:** la GUI anava molt lenta. Revisió sistemàtica de tot `gui/` (31k línies).
**Important:** no és regressió de la feina UIB (que no toca la GUI); són deute latent
(alguns ja TODO al CLAUDE.md: guards showEvent "funciona però redundant") que ha
crescut amb el nº de seqs (~140) × latència de Dades3 (còpia SharePoint, stat lent).

**Fixes (additius, cap canvi de lògica/números, 77/77):**
- **Dashboard — cache de SequenceState per mtime** (`64c08cf`, `gui/models/sequence_state.py`):
  `refresh_sequences`→`get_all_sequences` reconstruïa els ~140 SequenceState (json.load
  de CHECK/data) a cada tornada, fil UI. Ara `_cached_sequence_state` reusa per mtime
  (signatura = scandir de CHECK/data). **Benchmark: 1334 ms → 6 ms** (46 seqs). Compartit:
  Cal.Global (`_refresh_cal_list`) també hi guanya. `clear_sequence_cache()` per forçar.
- **showEvent guards** (`067acd8`): Històric (`_history_needs_reload` per mtime de
  KHP_History; recarregava + redibuixava 7 figures cada show) i Calibrar (guard per
  seq_path; `_check_existing_calibration` podia disparar una calibració sencera cada show;
  `reset()` l'invalida). Verificat fum offscreen: 3 shows→1 càrrega.
- **draw()→draw_idle()** (`067acd8` històric + `e8fa60f`): 33 draws bloquejants a
  Històric/Analitzar/Cal.Global/graph_widgets → no bloquegen el fil UI. Segur: únic
  `savefig` (analyze_panel:3321) és sobre figura a part; cap copy_from_bbox/buffer.

**Verificat net (NO és el problema):** la GUI no re-neteja senyal en dibuixar (motor ho
fa 1 cop, desa y_doc_net; calcular_fraccions/repair només a diàlegs sota demanda); el
processament pesat (import/analyze/calibrate) ja va en workers; canvas creats mandrosos.

**Pendent (baixa prioritat):** reconstrucció incremental de la taula del dashboard;
5 draw() en diàlegs modals d'un sol ús (negligible); samples_db `_scan_seqs` només 1 cop
(no refresca si s'afegeixen seqs en calent).

### Guardià d'equivalència Direct↔UIB (validar la repesca per seq) (2026-11-30)

**Idea de la usuària:** la repesca recupera el Direct des de l'UIB amb un factor
NOMINAL = `sens/1000` (guany instrumental) — una equivalència *suposada*. En lloc
d'interpolar des d'altres mostres (descartat: cada cromatograma és propi de la
mostra), **mesurar l'equivalència Direct↔UIB DINS la pròpia seq**. Clau física:
la sensibilitat UIB és **constant dins la seq i només canvia entre seqs**, així que
el factor s'ha de mesurar per seq, no global.

**Mesura (288_SEQ):** per a les 17 mostres amb Direct real, integrant
`y_doc_direct_net` i `y_doc_uib_net` sobre el mateix eix i ajustant Direct = k·UIB
per l'origen → **k = 0,7095, R² = 0,988**. El factor nominal és **0,700** (=700/1000,
sens=700 a tota la seq). O sigui: l'equivalència mesurada **confirma** el nominal
(divergència 1,4%); canviar-lo mouria LQ0205-08 només +1,4% (immaterial). El valor
real és com a **guardià**, no per canviar el número.

**Decisió usuària (definitiva):** NOMÉS validació, CAP correcció automàtica. El
valor recuperat es queda sempre amb el factor nominal `sens/1000`; la k mesurada
no toca mai el número, només serveix per avisar si difereix. (Motiu reforçat per
les dades: factor mesurat ≈ nominal quan la dada és bona; només divergeixen quan
el règim està trencat, i aleshores cap dels dos és fiable.)

**Referència per validar — jerarquia (sempre comparable, mai travessant règim):**
1. **KHP de la mateixa seq** (patró, conc coneguda) — preferent.
2. Si no → **mostres duals de producció de la mateixa seq** (consens + R², exigeix
   n≥3 i R²≥0,90).
3. Si no → **KHP de la seq immediatament ANTERIOR del MATEIX RÈGIM** (dins un
   règim la sensibilitat no canvia; mai es travessa la frontera, que és on salta).
4. Si cap → **no validable** (avís explícit).

**Implementat (no canvia cap valor; documenta i valida):**
- `hpsec_calibrate.py`: camp `direct_uib_factor` (=area/area_u) a cada entrada
  KHP_History + `get_khp_direct_uib_factor_series()` (sèrie filtrable per mode i
  règim, flag `reliable`). Seguiment del factor en el temps: esglaó=canvi de
  sensibilitat, no-lineal=detector trencat. Dades reals COLUMN conc2: 288/293/297/298
  →0,69-0,70 (sa, sens700); 303→6,58 (règim ×8 trencat).
- `hpsec_analyze.py`: `_sel_dual_areas()` + `_fit_origin_factor()` +
  `_prev_seq_khp_factor()` + `measure_seq_uib_reference()` (jerarquia dalt) +
  `apply_repesca_equivalence_guard(samples_grouped, seq_path, mode)` cridat al final
  d'`analyze_sequence`. Escriu `provenance['repesca_equivalence'] = {nominal_factor,
  k_reference, reference_source, r2, n_reference, divergence_pct, validated}`.
  Llindars: MIN_ANCHORS=3, MIN_AREA=50, MIN_R2=0,90, MAX_DIVERGENCE=15%.
- `hpsec_warnings.py`: `ANA_REPESCA_FACTOR_UNVALIDATED` (WARNING, no invalida) —
  si el nominal difereix de la referència o no hi ha referència a la seq/règim.
- `hpsec_fair.py`: columnes `doc_repesca_factor_nominal/factor_reference/
  reference_source/r2/n_reference/validated` a results_SEC.csv.
- Verificat 288_SEQ: referència=KHP (0,695), nominal 0,70, div 0,72% →
  `validated=True` en silenci; valor recuperat intacte; firma Direct intacta; 77/77.

### UIB fora del MOTOR — capa 3 (simplificació) (2026-11-30)

**Decisió usuària:** simplificar la Suite i treure l'UIB del motor. Si alguna
mostra en depèn → **eina/processament a part**, no forçar-ho dins la Suite
(igual que la consolidació COLUMN↔BP).

**Diagnòstic previ (`research/uib_removal/`):**
- `count_uib_dependent.py` → de **588 mostres, només 5 depenen de l'UIB** per al
  seu Direct, totes a **288_SEQ** (LQ0204-LQ0208). Són les que anirà a l'eina a part.
- `direct_signature.py` → firma del «Direct» (ppm/docA/a254A) de 5 SEQ
  representatives (290/288/298/286_BP/309). `before.txt` capturat ABANS de tocar
  res. Regla: el Direct de les 583 no s'ha de moure; només les 5 poden canviar (3b).

**L'UIB al motor són DUES coses separades:**
1. Corba UIB **paral·lela** (DUAL: `areas_uib`, `conc_ppm_uib`, `snr_uib`, mètriques
   Direct↔UIB) — redundant per a 583 mostres → **fase 3a**.
2. **Reconstrucció del Direct des de l'UIB** (`is_uib_only`,
   `direct_estimated_from_uib`, `_asample_estimate_direct_from_uib`) — el que usen
   les 5 de 288_SEQ → **fase 3b**.

**REENFOC usuària (mig procés):** NO llençar les mostres sense Direct → cal
**identificar quines no tenen DOC Direct i, si hi ha UIB, REPESCAR-ne la dada**.
Per tant l'UIB queda amb **una sola feina a la Suite: repescar mostres sense
Direct** (no és "eina a part"; es fa dins la Suite, marcat). La corba UIB
paral·lela (per a mostres que SÍ tenen Direct) continua fora (3a).

**Fet (firma Direct IDÈNTICA a les 588, 77/77):**
- `01f4b3d` (3a-1): `quantify_sample` — fora quantificació UIB (rf_mass_uib,
  concentration_ppm_uib, fractions_uib, fallback RF local) + vars UIB orfes.
- `24b85af` (3a-2): outputs UIB del camí DUAL — `_asample_areas_uib` (fora càlcul
  dual), `_asample_column_metrics` (fora Pearson/area_diff/SB·HS UIB + pics UIB),
  `_asample_detect_peak_and_repairs` (fora irregular_top_uib + saturació UIB-dual),
  `calculate_snr_info` (fora SNR UIB).
- `37fe24a` (3b REPESCA): `_asample_estimate_direct_from_uib` recupera el Direct des
  de l'UIB (factor sens/1000) NOMÉS per `is_uib_only`, marca `recovered_from_uib` +
  anomalia `ANA_RECOVERED_FROM_UIB` (WARNING, NO invalida). + **fix bug de selecció**:
  `_score_replica_doc` donava score=0.1+snr·1e-4 a rèplica invàlida i l'UIB té SNR
  enorme (~30000) → una rèplica dolenta guanyava el `max`. Ara prioritat **Direct real
  vàlid > recuperat UIB > invàlid** (màxim dins el millor grup). Recupera **LQ0204**
  (288_SEQ), que TÉ rèplica Direct real → l'usa en lloc de la recuperada.
  - Estat 288_SEQ: LQ0204 Direct real (3.062), LQ0205-0208 recuperades+marcades, totes vàlides.

**Pendent (plumbing, menys risc):** `_asample_prepare_signals` (càrrega/alineació
y_doc_uib), `_asample_pack` (y_doc_uib_net), `hpsec_import.py` (càrrega senyal UIB),
`hpsec_calibrate.py` (corba UIB al panell). Dead compute / neteja estructural. Nota:
el plumbing UIB s'ha de CONSERVAR el mínim que alimenta la repesca (y_doc_uib → y_doc_net
per a is_uib_only); no és eliminació total.

### Neteja: model d'exportació antic fora + UIB fora del lliurament (2026-11-30)

**Context:** auditoria de sortides (la usuària sospitava volum excessiu/redundant).
Dues decisions seves: (1) retirar el **model d'exportació antic** (Excel + CSV
raw/processed + SUMMARY); (2) treure la **calibració/quantificació UIB** del
lliurament i els informes ("no ho tenim controlat").

**Model antic fora:**
- `samples_db_panel.py`: eliminada la secció d'empaquetar (botó "Empaquetar",
  `_build_packaging_section`, `_on_package`, `_browse_pkg_dest`, selector de SEQ
  `_seq_combo` i caselles `_pkg_*`). L'inventari de mostres es manté intacte.
  `set_current_seq` queda com a no-op (el wizard encara el crida).
- `hpsec_export.py`: reduït a utilitat de config+zip. Eliminats `write_final_excel`,
  `write_light_excel`, `export_sequence`, els `_build_*_sheet`, `generate_summary_excel/csv`,
  `write_csv_raw/processed`, `write_metadata_json` i ajudants. **Conservat**:
  `DEFAULT_EXPORT_CONFIG`, `_load_export_config`, `create_export_zip` (els usa l'Export tab).
  Versió del mòdul 2.2.0 → 3.0.0.
- Això **elimina la funció "número de SEQ al nom de fitxer"** (vivia només a la via
  Excel) i el seu test `test_nom_fitxer_amb_seq`. El FAIR no la necessita (traces amb
  data + carpeta per SEQ). L'Export tab (`export_panel`) ja lliurava només FAIR+PDF.

**UIB fora del lliurament (opció A):**
- `hpsec_fair.py`: tretes les columnes `conc_ppm_uib`, `shift_uib_min`,
  `calibration_id_uib`, `repaired_uib` de `results_SEC` (esquema + fila), i les
  mencions UIB del README i de la descripció del datapackage. Verificat: paquet FAIR
  regenerat (309_SEQ) → **0 mencions UIB** a datapackage/README/capçalera results_SEC.
- `hpsec_reports.py`: informe d'anàlisi (PDF) sense columnes `A_UIB`/`ppm_U`
  (capçalera i amplades reajustades a 11 columnes).
- **Informe de calibració DUAL (Direct+UIB) eliminat** (`generate_dual_calibration_report`,
  ~670 línies) + els dos botons a `global_calibration_panel.py` passen a generar només
  l'informe de la calibració Direct.
- NO tocat: el subsistema intern de calibració UIB (`rf_mass_uib`, corba UIB al panell
  de calibració) — opció B, per a més endavant si es vol netejar del tot.

**Serrell obert:** a la columna `anomalies` de `results_SEC` encara hi poden aparèixer
codis de qualitat del senyal UIB (p. ex. `IRREGULAR_TOP_UIB`). Són diagnòstics, no
resultats; pendent de decidir si es filtren del lliurament.

**Verificació:** tots els fitxers compilen; imports offscreen dels panells OK; bateria
**77/77** (81→77 pels 4 checks del test eliminat); paquet FAIR regenerat net d'UIB.

### Icona de timeout a la taula d'Analitzar (2026-11-26)

**Objectiu:** que es vegi a cop d'ull quines mostres tenen timeouts de TOC, sense
haver d'obrir el detall. Abans el nombre de timeouts només sortia com a text pla al
tooltip del nom.

**Fet:**
- `_fill_sample_row` (gui/widgets/analyze_panel/panel.py): rellotge `⏱` enganxat al nom
  de la fila quan `doc_rep['timeout_info']['n_timeouts'] > 0`. Pren el color d'estat de la
  fila (un QTableWidgetItem té un sol color).
- Tooltip enriquit: `⏱ Timeouts TOC: N (SEVERITAT) — zones: …` + línia d'avís
  `⚠ un timeout cau dins el pic` quan `doc_rep['timeout_in_peak']`.
- Verificat amb **fum GUI offscreen** (fila amb timeout → rellotge + tooltip; fila sense →
  net). Sense test a la bateria (és GUI). Bateria 81/81.

### Bigaussiana visible al detall d'Analitzar (2026-11-26)

**Objectiu:** mostrar a la pantalla d'Analitzar l'ajust bigaussià del pic (R²,
asimetria, qualitat) que el backend ja calcula però que no es veia enlloc.

**Fet:**
- `_build_quality_section` (gui/widgets/analyze_panel/dialogs.py) hi afegeix un bloc
  "Bigauss R²: … , asim … (VALID/CHECK/INVALID)", color per qualitat (verd/taronja/vermell),
  al costat de SNR / R²_DOC / R²_DAD. Mateix patró d'HTML `parts`.
- Es mostra **sempre que `doc_rep['bigaussian_doc']` existeixi** (COLUMN i BP; el backend
  ja la pobla des del fix de 02/11). Si no hi és, no apareix res (graceful).
- Font de dades: `result['bigaussian_doc']` (r2, asymmetry, quality) a hpsec_analyze.py
  fase 5 (~1959), al mateix dict que `snr_info`.
- Verificat amb **fum GUI offscreen** (construint `_build_quality_section` amb/ sense dades).
  Sense test a la bateria (és GUI); cal eyeball visual de la usuària.

### Número de SEQ als noms de fitxer de resultats (2026-11-26)

**Objectiu usuària:** que resultats de seqüències diferents puguin conviure a la
mateixa carpeta compartida sense sobreescriure's, i saber de quina SEQ és cada fitxer.

**Fet:**
- `_sample_filename_base(sample, mode, seq_tag=None)`: si hi ha `seq_tag`, el nom és
  `{sample}_{SEQ}_HPSEC_{C|B}`; sense, el clàssic `{sample}_HPSEC_{C|B}` (compatibilitat).
- Nou `_seq_tag(seq_path)`: número inicial de la carpeta (ex. `309_SEQ_BP` → `309`).
  El sufix de mode C/B ja distingeix COLUMN de BP d'un mateix número → amb el número n'hi ha prou.
- `export_sequence` calcula `seq_tag = _seq_tag(seq_path)` un cop i l'enfila als Excels
  (light + regular) i als `write_csv_raw` / `write_csv_processed` (signatures ampliades amb
  `seq_tag`). Camí viu: samples_db_panel → export_sequence.
- **SUMMARY NO aplica:** `generate_summary_excel/csv` són codi mort (cap cridador; al
  `__all__` però ningú els crida). El resum viu és el paquet FAIR, que ja viu en carpeta
  per SEQ (`RESULTATS/`), així que no col·lisiona. L'apunt original parlava de `{SEQ}_SUMMARY.xlsx`
  d'un flux que ja no existeix.
- Test nou `test_nom_fitxer_amb_seq`. Suite **81/81**.

### Volum no trobat → valor per defecte segons mode + avís (2026-11-26)

**Objectiu usuària:** quan el volum d'injecció no es troba a les dades, que el
programa **no s'encalli ni suposi en silenci**: una sola pregunta/missatge a
l'inici del processament ("Volum no trobat") i un valor per defecte segons el
mode. **COLUMN 400 µL / BP 100 µL** (256-274 → 100). **Igual per a tot, KHP inclòs.**

**Fet:**
- `parse_injections_from_masterfile` ara rep `is_bp` i `seq_path` (el cridador a
  `import_sequence` els passa: el mode ja està detectat en aquell punt).
- Quan una injecció no té volum (ni capçalera 'Volume', ni 0-INFO, ni columna
  index-13), s'omple amb `get_injection_volume(seq_path, is_bp)` (reaprofitat de
  hpsec_calibrate; ja feia 400/100/100-old), es marca `inj_volume_source='default'`
  i s'insereix UN avís "Volum no trobat: … valor per defecte X µL (MODE)". L'avís
  surt a la barra via la conversió de warnings a `_generate_import_warnings` (IMP_NOTICE).
- **Bug latent corregit:** el bloc vell cridava `warnings_structured` (no definida en
  aquesta funció; es defineix a una altra a la 2363) → NameError just quan faltava
  volum. Ara substituït per l'ompliment + l'avís pla.
- Capa de seguretat independent intacta: `quantify_sample` encara marca
  `volume_source='assumed'` + `ANA_VOLUME_ASSUMED` si mai li arriba un volum None.
- Test nou `test_volum_default_per_mode` (COLUMN 400, BP 100, 256-274 → 100, font
  'default', avís). Suite **77/77**.

### Decisió de rumb: tancar la versió actual; VWD = versió NOVA posterior (2026-11-26)

**Decisió de la usuària (IMPORTANT):** primer **tancar aquesta versió** de la Suite
(amb els detectors ACTUALS: DAD + DOC) i deixar-la com a **baseline estable i
congelada**. El detector addicional **VWD** NO entra ara: es farà en una **versió
NOVA posterior**, en branca a part, perquè la versió actual quedi preservada i
intacta. El VWD segueix a `research/vwd_exploration/` (fora de la Suite) fins llavors.

- Quan es faci la versió VWD, el **primer pas** serà **detectar si una seqüència té
  dades de VWD** (fitxers `*VWD1A*`/`*VWD1B*.CSV` a `<SEQ>/CSV/`; indexació ja feta a
  `research/vwd_exploration/vwd_vs_actual.py:build_vwd_index`).
- Abast de "tancar" = **congelar tal com està** (opció A). Pendents del detector
  actual (p. ex. *Import: preguntar volum per GUI* — PENDING IMPORTANT al CLAUDE.md)
  queden com a limitacions conegudes, no bloquegen el tancament, llevat que la
  usuària digui el contrari.
- Pla de tancament: passar `test_robustesa_audit.py`, i si va bé, deixar-ho net a
  `main` + etiquetar la versió (p. ex. `v2.1.0 — detector DAD+DOC`).

### Depuració forma del cim: batman vs ROUGH_TOP + bugs (2026-11-02)

**Objectiu de la usuària:** treure missatges contradictoris; KHP i mostra no
s'han de tractar igual a la força (la DOM dona asimetries REALS i informatives
als HS — no són defectes). Necessita operativitat, no features noves.

**Fet (quirúrgic, reversible, no destructiu):**
- `is_irregular_top` estava SOBRECARREGAT: batman (valls) OR rough (smoothness<70)
  OR reparat → un cim rugós disparava el BLOQUEJANT "Doble pic detectat" (fals) i
  feia que el MATEIX KHP sortís batman a l'anàlisi però net a calibració. Separat:
  `is_irregular_top`=batman NOMÉS (valls o reparat); nou `is_rough_top` per rugós
  sense vall (hpsec_core.py:2707+). batman_class només per batman real.
- Nova anomalia `ROUGH_TOP_DIRECT` (INFO, no bloquejant, no reparable) a
  hpsec_warnings.py; l'anàlisi la emet per cim rugós (hpsec_analyze.py:~1757).
  Rough ja NO és "doble pic" ni bloquejant → dashboard sense falsos triangles.
- Bug corregit: bigaussià de mostra mirava `.get("valid")` (fit retorna `status`)
  → mai s'omplia (camp mort a l'export en BP). Ara `not .get("error")`
  (hpsec_analyze.py:1950/2016). Verificat que pobla en BP (148_SEQ_BP).
- Bug corregit: reconciliació cross-replica escrivia `rep["is_irregular_top"]`
  (clau fantasma) en lloc de `rep["irregular_top_direct"]` (hpsec_analyze.py:~3157).
- Etiqueta: khp_detail_dialog.py:246 deia "Asym:" sobre la simetria FWHM (ratio
  d'amplada) just sobre el "asym" bigaussià → "Sym(FWHM):" per no confondre.

**Verificat:** suite 72/72; motor real: 305 KHP rugós→ROUGH_TOP info (no bloquejant),
118 KHP/EP batman real→IRREGULAR_TOP_DIRECT + confident (igual), 236 reconciliació OK.
TRES "simetries" identificades i diferenciades: espill (`symmetry_info.corr`, batman),
FWHM (`symmetry_doc`/`symmetry`, amplada), bigaussià (`asymmetry`, forma gaussiana).
PENDENT (no fet, decisió usuària): asimetria com a descriptor DOM visible (ara aparcat);
substituir "ambdues rèpliques" per la simetria com a jutge (memòria #batman_firma).

### Traçabilitat completa per mostra (bloc `provenance`) + FAIR en bloc (2026-10-28)

**Objectiu de la usuària:** abans de generar cap FAIR, tancar PERFECTAMENT la
traçabilitat — que CADA transformació del senyal quedi enregistrada dins la pròpia
mostra (reproduïbilitat). Després ella reprocessa (reparar batmans a la Suite) i es
genera el FAIR en bloc. "Tancar primer tot, o seria feina en va."

**Auditoria prèvia (2 subagents):** els resultats es desaven per mostra, però la
*procedència* era incompleta. Coll d'ampolla = la llista blanca de `summarize_sample`.
Buits: G1 shift d'alineació (no es desava enlloc), G2 baseline, G3 suavitzat, G4/G5
geometria de reparació (UIB auto = silenciós), G6 calibration_id/regime_id per mostra,
G7 origen del volum a import, G8 mètode de límits. El FAIR (`generate_data_package`) ja
es podia generar des de disc, però NO hi havia cap procés en bloc.

**Solució — bloc únic `provenance` per rèplica (font única):**
- `hpsec_core.detect_main_peak`: captura la geometria de reparació AUTO (coeffs,
  àncores, t_max, y_max) a `peak_info["repair_geometry"]` + `boundary_method`/`_threshold_pct`.
- `hpsec_analyze._asample_prepare_signals`: grava `provenance.alignment`
  (shift_direct/uib_min, net_delay, uib_interpolated), `provenance.baseline`
  (valor + mètode), `provenance.smoothing` (SG 11/3), `provenance.volume` (valor + origen import).
- `_asample_detect_peak_and_repairs`: `provenance.peak_boundaries`, `provenance.repair`
  (direct/uib amb geometria i àrees abans/després), `provenance.saturation`.
- `quantify_sample`: grava `calibration_id_direct`, `calibration_id_uib`, `regime_id`,
  `regime_window` (via get_calibration_for_date/get_active_global_calibration/get_regime_traceability).
- `repair_irregular_top_in_replica` (reparació MANUAL de batmans): guarda geometria
  completa (coeffs+àncores) i reflecteix `provenance.repair[signal]` + repair_history.
- `summarize_sample`: PERSISTEIX `provenance` + flags abans descartats (irregular_top_*
  _repaired, uib_saturated, fwhm_uib/254, ratios, mode, timeouts, source_seq…).
- `_flatten_samples_for_processing`: propaga `inj_volume_source` (G7).
- Consumidors: `hpsec_fair._provenance` + `_results_columns` emeten shift_direct/uib_min,
  net_delay, baseline_value_direct, peak_boundary_method, volume_source, calibration_id_doc/uib,
  regime_id, repaired_direct/uib a `results_SEC.csv`. `hpsec_export._build_id_sheet` llegeix
  del `provenance` (shift/base/límits) + afegeix files Calibration_ID_DOC/UIB i Regime_ID.

**Canvis ADDITIUS** (no toquen cap càlcul numèric). `test_robustesa_audit.py` 66/66 OK.
Verificat en anàlisi fresca: shift_direct_min, baseline, cal_id (CAL_20260626_092621_DIRECT),
regime (REG_20260514), volume_source apareixen a `provenance` i al `results_SEC.csv`;
round-trip JSON OK amb NumpyEncoder.

**Nou: `hpsec_fair_batch.py`** — generador FAIR en bloc. Recorre SEQ ja analitzades
(load_analysis_result, sense re-importar), resol data/calibració/règim i emet el paquet
Frictionless a `<SEQ>/RESULTATS/FAIR/`. `--all` o llista de SEQ, `--into`, `--zip`. Provat
sobre 5 SEQ (290/298/299/300/303) → genera datapackage.json + results_SEC.csv + traces +
README. Degrada bé amb fitxers antics (columnes presents, valors buits fins reprocessar).

**⚠️ PENDENT (usuària):** reprocessar les SEQ a la Suite (reparar batmans) perquè el
`analysis_result.json` nou porti el `provenance` complet; LLAVORS executar
`python hpsec_fair_batch.py --all` per generar els FAIR definitius.

### FIX visor: crash PR + regressió de mostres (2026-10-28)

**Símptoma inicial:** el visor petava en algunes seqüències amb `TypeError:
dict.get() takes no keyword arguments`. La 290_SEQ anava bé.

**Causa real (2 capes):**
- El motor `analyze_sequence(config=None)` usa `DEFAULT_PROCESS_CONFIG`, un **dict pla**
  (és el que passa TAMBÉ la Suite: `AnalyzeWorker` no passa config). El camí principal
  (`detect_main_peak` via `config.get("peak_min_prominence_pct", 5.0)`) depèn de la
  semàntica de **dict pla** (default posicional).
- `_should_skip_quantification()` (L2456), en canvi, feia
  `config.get("sample_types", config_key, default={})` — semàntica de **ConfigManager**
  (`get(*claus, default=)`). Amb un dict pla això peta (`dict.get()` no accepta kwargs).
  Només s'arriba a aquesta línia per a mostres **PR (patró-referència)**, per això les
  seqüències sense PR no petaven. **És una incompatibilitat latent de la Suite també.**

**Camí fals (corregit):** un primer intent va fer que el visor passés un `ConfigManager`
real. Això va fer desaparèixer el crash PR PERÒ va trencar `detect_main_peak` per a TOTES
les mostres (el `ConfigManager.get("clau", 5.0)` interpreta el 5.0 com a 2a clau →
retorna None → `None / 100.0`). Efecte: la 303 només mostrava NaOH (control, anàlisi
light); totes les mostres reals petaven silenciosament. DESCARTAT.

**Fix definitiu:**
1. `hpsec_viewer_build.py`: tornar a `A.analyze_sequence(imp, {}, do_quantify=False)`
   (config=None → dict pla, EXACTAMENT com la Suite).
2. `hpsec_analyze.py` `_should_skip_quantification()`: tolerar **tots dos** tipus —
   `isinstance(config, dict)` → `config.get("sample_types", {})`; si no (ConfigManager)
   → `config.get("sample_types", default={})`. Arregla el bug PR latent de la Suite.

**Verificat:** 303_SEQ ara mostra 15 traces (MQ/KHP2/MQ1/LQ1437/LQ1472/LQ1473/NaOH1/MQ2);
`_should_skip` amb dict pla + PR no peta; `test_robustesa_audit.py` 66/66 OK.

**⚠️ Recompilar l'.exe (Downloads\HPSEC_Visor) amb aquest codi — la versió zipada
intermèdia portava el camí fals del ConfigManager.**

### Visor lite de cromatogrames — HTML des del MasterFile (2026-10-28)

**Objectiu de la usuària:** «una versió lite del programa que permeti veure els
cromatogrames i poca cosa més.» Precisions successives: (1) ha de **partir del
MasterFile cru** i fer la feina mínima — **segmentar el DOC, alinear-lo amb el DAD i
dibuixar 254 + DOC** (no llegir sortides ja processades); (2) millor **en HTML**, estil
ponència ATL (fraccions ombrejades, estètica depurada); (3) sense complicar: **només
visualitzar, passant de mostra a mostra amb facilitat.**

**Rumb escollit = HTML.** Dos fitxers nous a l'arrel del repo:

- **`hpsec_viewer_build.py`** (generador, Python): per cada SEQ fa
  `import_sequence` → `ensure_data_loaded` → `analyze_sequence(..., do_quantify=False)`
  (reaprofita el motor de la Suite; NO calibra, NO quantifica) i n'extreu per mostra·rèplica:
  `t_doc`/`y_doc_net` (DOC alineat i net), `a254` (DAD 254 interpolat sobre l'eix del DOC),
  `y_doc_uib_net` (UIB), `peak_info.t_max`, tipus de mostra. Downsample a ≤1200 punts,
  arrodonit. Fraccions des de `hpsec_config` (BioP 12–18.65 · HS 18.65–23 · BB 23–29 ·
  SB 29–32 · LMW 32–78.65). Escup **un HTML autocontingut** (dades JSON incrustades + JS
  propi amb render a `<canvas>`, SENSE CDN ni dependències → s'obre fent doble clic, offline).
  Ús: `python hpsec_viewer_build.py 290_SEQ 293_SEQ_CAL 306_SEQ_CAL --out ruta.html`
  (sense args → llista les SEQ disponibles).

- **Entregable generat:** `C:\Users\maria\Downloads\hpsec_view.html` (290 + 293_SEQ_CAL +
  306_SEQ_CAL, 51 traces, ~1,4 MB). Selector seqüència + mostra, ◀▶ i fletxes ←→ per passar,
  checkboxes DOC/254/UIB/Normalitza/Fraccions, hover amb lectura t·DOC·254, marca t_max,
  tema clar/fosc. **Verificat a Chrome** (via localhost; file:// bloquejat per l'extensió):
  render net, sense errors de consola; KHP1 306 → pic DOC a 21,80 min dins HS, DOC+254 alineats.

**Llançador per a tècnics (2026-10-28):** `hpsec_visor.pyw` (finestra tkinter, sense
terminal) + `HPSEC_Visor.bat` (doble clic; prova pythonw→pyw→py→python). Botons «Tria
seqüència (carpeta)» i «Tria MasterFile (.xlsx)» → `build_one()` processa en un thread i
desa `<SEQ>_cromatogrames.html` **a la mateixa carpeta** de la seq, i l'obre. `build_one()`
afegida a `hpsec_viewer_build.py` (accepta carpeta o .xlsx → carpeta pare). Verificat el
flux sencer amb finestra amagada (290_SEQ). ⚠️ El llançador **NO és standalone**: necessita
el codi de la Suite al costat (reaprofita import+analyze). Standalone de debò (sense Python
ni Suite) = empaquetar amb PyInstaller.

**Standalone `.exe` (2026-10-28):** els PC dels tècnics NO tenen ni Python ni Suite → cal
un sol fitxer. Fet amb **PyInstaller 6.22.3** (instal·lat). Entrada `hpsec_visor_main.py`
(imports del motor a dalt + mode ocult `--build <carpeta|xlsx>` per smoke-test congelat;
GUI a `hpsec_visor_gui.py`, importable — el `.pyw` ara n'és només un shim). Config
empaquetada: `--add-data hpsec_config.json;.` (ConfigManager la troba a `_MEIPASS`;
a més `FRACTION_FALLBACK` a `hpsec_viewer_build.get_fractions()` per si no hi fos).
`--onefile --noconsole`. **Entregable: `C:\Users\maria\Downloads\HPSEC_Visor.exe`** (~105 MB).
Verificat congelat: `--build 290_SEQ` → HTML amb fraccions correctes (12/18.65/23/29/32/78.65);
i la GUI arrenca (procés viu 10 s, Tk OK). ⚠️ L'exe **congela el motor + la config actuals**:
si es canvia el pipeline o `hpsec_config.json`, cal **recompilar**
(`python -m PyInstaller ... hpsec_visor_main.py`). Onefile = arrencada lenta (desempaqueta
a temp cada cop); és el preu de «un sol fitxer».

**`hpsec_viewer.py`** (visor PySide6 previ, del primer malentès): llegia sortides JA
processades (fonts RESULTATS/traces, `calibration_result.json`, CSV crus), NO el MasterFile,
i per tant no feia segmentació/alineació. Es manté al repo però **el rumb viu és l'HTML**.
(Nota binding: si es toca, cal `QT_API=pyside6` i importar PySide6 ABANS del backend
`backend_qtagg` de matplotlib; si no, peta amb `QToolBar ... unexpected type QWidget`.)

### Tancament de dades Dades3: estat de calibració + exports uniformes (2026-10-27)

**Objectiu de la usuària:** deixar el programa en estat de tancament amb les dades
processades; dubte principal = l'estat de la **calibració**.

**Estat de calibració aclarit (Dades3/REGISTRY/Calibration_Reference.json):**
- **Una sola recta activa: DOC Direct, 26/06/2026** (`CAL_20260626_092621_DIRECT`), feta de
  SEQ_CAL 293 (COLUMN) + 292 (BP). COLUMN rf 793,9 / intercept 28,88 / r² 0,9998 / 6 punts;
  BP rf 682,6 / intercept 4,26 / r² 0,9979 / 6 punts. Oberta. Fingerprint `6cff6045f4fde36f`.
- **No hi ha recta UIB.** Quan es quantifica en UIB el programa cau enrere a la recta DIRECT
  (via el camp antic `active_calibration_id`): `rf_mass_cal_uib_used`=793,9, `intercept_uib`=28,88.
  Per tant `conc_ppm_uib` NO és una quantificació UIB calibrada. **Decisió usuària: UIB = senyal
  secundari only.** Aplicat: etiquetat explícit a l'export FAIR (schema `conc_ppm_uib` + README):
  "Secondary/indicative only … no independent UIB calibration; use conc_ppm_doc". (hpsec_fair.py)
- **Cap règim definit** en aquest conjunt (`regimes` absent) → bloc únic implícit. Els canvis
  instrumentals (×8 TOC, columna nova) NO hi són marcats. Pendent de decidir si aquelles dades
  són en aquest Dades3 (si no, deixar bloc únic).
- **Sense recalibració des de juny:** 305 (07/07) i 306 (13/07) són al QC/historial però no han
  generat recta nova; 306 té els punts 0,25 i 0,5 ppm invàlids (escapada de finestra, documentat).

**Fet aquest tancament:**
1. **Vestigi eliminat:** 2a entrada `CAL_…_DIRECT_BP` (inactiva, `valid_to` 25/06 incoherent,
   params bp duplicats del DIRECT actiu). Fingerprint actiu INALTERAT → 5 SEQ segueixen vàlides.
2. **290 requantificada:** NO tenia fingerprint; estava sobre una recta ANTERIOR. Requantificada
   amb la recta de referència → números corregits (~7-9% més baixos): LQ0208 4,34→4,03,
   LQ0303 2,94→2,70, LQ0304 2,53→2,31. (Backups .bak_20261027 del JSON i del Calibration_Reference.)
3. **Exports uniformes a les 5 SEQ processades** (290, 298, 299_BP, 300_BP, 303): estaven en
   estats barrejats (290 només Excels vells; 298 buida; 303 FAIR+Excels vells; 299/300 FAIR net).
   Ara totes = **model vigent FAIR+PDF** (results_SEC.csv + traces/ + datapackage.json + README + PDF),
   números sobre la recta activa, UIB etiquetat secundari. Excels/SUMMARY/metadata del model vell
   **moguts** (no esborrats) a `<SEQ>/_ARXIU_xlsx_model_vell/`.

**Cautela:** `net_delay_min`=None al datapackage de totes (els manifests apunten al MasterFile de
l'ordinador del lab `C:/Users/Lequia/…`, ruta absoluta que no resol en local; el fallback per
basename no s'activa amb ruta absoluta). El delay ja està aplicat a les dades processades; només
falta com a metadada. Si es vol omplir, llegir-lo del MasterFile local.

**Verificació:** fingerprint actiu `6cff6045f4fde36f` sense canvi; suite 66/66; results_SEC.csv de
la 290 porta 4,0288/2,7028/2,3088; les 5 datapackage.json amb etiqueta UIB "Secondary".

### Règims marcats + color al dashboard — TROBALLA CRÍTICA (2026-10-27)

**Decisió usuària:** marcar règim als canvis de senyal i mostrar-los en color diferent.

**Canvi de senyal localitzat a les dades (rf_mass del KHP, DOC direct):** nivell estable
**~700–880** (gen–mar) → salta a **>3000 (×4–×20)** a partir del maig. És el guany del detector
TOC (comú COLUMN+BP) + columna nova (inestabilitat COLUMN). El full de manteniment NO registra
l'esdeveniment (només conceptes/hores) → frontera **data-driven**: 1a SEQ al nou nivell = 299_SEQ_BP
(14/05). Entre la 298 (03/03, última al nivell vell) i la 299 no hi ha cap SEQ, així que la data
exacta dins d'aquest buit no canvia quines SEQ cauen a cada bloc.

**Règims creats** (Calibration_Reference.json; backup `.bak_regims_20261027`):
- `REG_20260129` (bloc inicial): 2026-01-29 → 2026-05-13, source manual. Conté 290, 298 + les
  SEQ_CAL 292/293 → **és el règim de la recta activa** (estampat `regime_id` a la cal).
- `REG_20260514` (canvi de senyal): 2026-05-14 → obert, source cal_break. Conté 299, 300, 303,
  304/305/306.

**⚠️ CONSEQÜÈNCIA (el motiu real pel qual calia marcar-ho):** la recta activa (DOC Direct 26/06,
rf 793,9) és del **bloc inicial**. 299/300/303 són del **bloc nou** i s'han quantificat amb aquesta
recta d'un altre règim → **ppm INVÀLIDS (~×8 inflats)**. Confirmat: 303 LQ1473 àrea 11006 → 34,57 ppm
(aigua: hauria de ser ~2-5); 303 KHP2 àrea 8384 → 26,3 (hauria de ser ~1,2). **NO hi ha recta vàlida
del règim nou** (304/305/306 eren els intents; 306 inestable, punts baixos fora de finestra). Per
tant 299/300/303 NO es poden tancar fins que hi hagi calibració del règim nou — decisió de la usuària.
Només **290 i 298 (bloc inicial)** estan quantificades amb la recta del seu règim → vàlides.

**Color al dashboard** (gui/widgets/dashboard_panel.py): `REGIME_PALETTE` (tons suaus), franja de
color a la cel·la del check per règim (independent del blau CAL), règim al tooltip del nom, i
llegenda `_update_regime_legend()` sota la taula (visible només si hi ha règims). Verd=bloc inicial,
ambre=canvi de senyal. Prova offscreen OK (290/292/293/298=verd; 299/300/303/305=ambre), suite 66/66.

### Simplificació — Tall 2: extreure la consolidació COLUMN↔BP (2026-09-08)

**Troballa que va reduir el tall:** la consolidació/comparació COLUMN↔BP JA estava
DESCONNECTADA de la Suite (refactor de simplificació de juliol). `find_bp_for_samples` i
totes les germanes (find_matching_bp_sequence, load_bp_data_for_sample, consolidate_sample_data,
find_related_sequences, find_all_sample_versions, add_bp_sheet_to_excel) NO tenien cap
cridador; `ID_BP` ja no era a l'export; no existeix `compare_panel`. El vestigi `bp_info`
s'escrivia SEMPRE buit (`{}`/`None`) → `is_bp_stale` no s'activava mai. Per tant no calia
cirurgia: era codi mort + un vestigi.

**Fet:**
1. **Extret** a `bp_consolidation_tool/bp_consolidation.py` (mòdul standalone autocontingut,
   còpia pròpia d'extract_seq_number/detect_seq_type/_normalize_sample_name; només depèn de
   `hpsec_import.load_manifest` via import diferit opcional) + README que explica què és i que
   ja estava orfe. Llavor del programari a part; NO reescrit ni revalidat.
2. **`hpsec_consolidate.py` aprimat** a les 2 utilitats VIVES: `extract_seq_number` +
   `detect_seq_type` (usades per history_panel, samples_db_panel, hpsec_samples_db,
   hpsec_calibrate). De 546 → ~75 línies.
3. **Vestigi net:** `bp_info` tret d'export_panel (`{}`) i hpsec_export (`None`);
   `review_bp_name/mtime` + property `is_bp_stale` + branca ⟳ del dashboard eliminats a
   sequence_state + dashboard_panel (la lògica de mostres descartades es manté).

**Regla:** el mode BP (processar una SEQ BP sola, mode="BP" pel pipeline analyze/export)
ES MANTÉ intacte. El que ha sortit és NOMÉS vincular COLUMN amb BP. Si es reprèn com a
programa, el punt d'entrada és `find_bp_for_samples`.

**Verificació:** cap referència colgada (grep), AST 6 fitxers, GUI offscreen OK, seed importa
i és autocontingut, suite 66/66.

### Simplificació del pipeline — Tall 1: retirada del HCI (índex espectral) (2026-09-08)

**Rumb (usuària):** simplificar el pipeline traient el que no és tronc. Dues coses surten:
(1) l'anàlisi espectroscòpic implementat com a índex (HCI) i (2) la consolidació COLUMN↔BP
(a programari a part). Tall 1 fet = HCI; Tall 2 (BP) planificat a banda.

**Per què el HCI surt:** és una fulla terminal — es calculava i s'arrossegava a UI/exports,
però cap decisió del pipeline depenia d'ell. L'anàlisi espectral passa a ser exploració
(research/), no lliurable.

**Retirat net (costures, totes eren opcionals):**
- Càlcul: `_asample_hci_and_pack` → `_asample_pack` a hpsec_analyze (Fase 9); fora el bloc
  `compute_hci`. El senyal-packing es manté intacte.
- Propagació: trets els 4 blocs `quantification["hci"]=…` (hpsec_analyze ×3, analyze_panel ×1).
- UI: fora la línia HCI del diàleg de detall (analyze_panel/dialogs).
- Exports: fora `HCI`/`HCI_Character` de SUMMARY (hpsec_export), `hci`/`hci_character` del
  dataset FAIR (hpsec_fair: schema + fila), i la línia HCI del PDF (hpsec_reports).
- Fitxers: `hpsec_humic.py` + `humic_lda_model.json` → `research/humic_exploration/` (git mv;
  segueixen trackejats allà → backup preservat; recuperables de l'historial).
- `dad_export3d_path` es MANTÉ (el fa servir l'export FAIR per la DAD RAW full-λ, no només HCI);
  només s'ha corregit el comentari.

**Verificació:** imports nets (cap `from hpsec_humic`), AST 7 fitxers, GUI offscreen OK,
suite 66/66, dataset FAIR ja no porta columnes hci.

**Pendent — Tall 2 (BP↔COLUMN):** SURT NOMÉS la consolidació/comparació COLUMN↔BP
(`find_bp_for_samples`, secció "Consolidació BP" del Revisar, fulla `ID_BP`, columnes BP a
SUMMARY, indicador ⟳ is_bp_stale) → programari a part. **El mode BP (processar una SEQ BP
sola) ES MANTÉ a la Suite.** Cal pla escrit abans de tallar (toca Revisar, exports,
sequence_state, dashboard).

### Traçabilitat de règim al paquet FAIR (2026-09-07)

**Context:** els règims ja es calculaven i es consumien internament, però NO sortien al
paquet de dades. Qui rep un dataset exportat no sabia a quin bloc instrumental pertany la
SEQ (i per tant si és comparable amb un altre dataset). Tancat aquest pendent del 17/07.

**Font única:** `hpsec_calibrate.get_regime_traceability(seq_date)` — a partir de la data
d'ADQUISICIÓ retorna SEMPRE un dict amb estat explícit (`in_defined_regime` True/False,
mai None). Dins de règim: id + finestra (start/end, end=None → obert) + motiu + origen.
Fora: nota que distingeix "cap règim definit (bloc únic implícit)" de "data anterior al 1r
règim". Les tres sortides beuen d'aquí perquè diguin exactament el mateix.

**Cablejat a les tres sortides FAIR:**
- **Fulla ID** (`_build_id_sheet`, hpsec_export): secció nova `=== REGIME ===` després de
  CALIBRATION. Files Regime_ID/Start/End/Reason/Source, o "bloc únic implícit" + nota.
- **metadata.json** (`write_metadata_json`): clau `regime` (data d'adquisició via
  `get_seq_acquisition_date(seq_path)`).
- **datapackage.json** (`_build_datapackage`, hpsec_fair): dins `hpsec.regime`, i NOMÉS si
  hi ha règim assignable (si no, la clau no s'afegeix — no embruta el descriptor). El
  càlcul es fa a `generate_data_package` (té seq_path → data d'adquisició).

**Verificació:** helper provat als 3 estats (dins / abans del 1r / cap règim); test nou a
`test_regims_instrumentals` (dins règim → id+finestra; abans → in_defined_regime=False +
nota). `_build_datapackage` amb regime=None no afegeix la clau. Suite 66/66.

**Regla que en queda:** cap sortida FAIR calcula el règim pel seu compte; sempre
`get_regime_traceability`. La data de referència és la d'ADQUISICIÓ (com les fronteres).

### Cablejat de filter_history_by_regime als consumidors de l'historial (2026-09-07)

**Context:** el motor de règims (17/07) ja existia i les calibracions porten `regime_id`,
però el filtre `filter_history_by_regime()` NO s'aplicava enlloc per defecte —
comparatives i QC seguien barrejant blocs no comparables (justament el que els règims
venien a evitar). Tancat el pendent.

**Consumidors reals (i quins NO ho eren):**
- **Comparativa "N més recents" (`get_historical_khp_stats`)** — CABLEJAT. Nou paràmetre
  `ref_date` (default: es dedueix de la SEQ amb `get_seq_acquisition_date`). Just després
  de `load_khp_history` s'aplica `filter_history_by_regime(history, ref_date)`. Si no hi ha
  règim que contingui la data → retorna l'històric sencer (bloc implícit): CAP canvi de
  comportament en projectes sense règims definits. `compare_khp_historical` reenvia
  `ref_date` (el caller a `add_historical_comparison`/hpsec_calibrate 5624 no canvia: la
  data es dedueix de `seq_path`).
- **Levey-Jennings (`history_panel._update_graphs`, gràfic 7)** — CABLEJAT. El LJ compara
  cada KHP contra la recta VIGENT; la vigent pertany al seu règim, així que les entrades
  d'altres blocs no hi són comparables (mostrarien desviacions espúries — cas del salt ×8).
  Ara es filtren pel règim de la calibració activa (`active_cal['regime_id']` → regime; si
  no en porta, `get_regime_for_date(valid_from)`). Suptitle nou quan s'exclou res:
  "Règim de la calibració vigent (finestra) · N KHP d'altres règims exclosos".
- **`fit_calibration_from_history` — NO és consumidor d'historial a la Suite viva.** Els dos
  únics call sites (global_calibration_panel 2061/2809) operen sobre els punts del SEQ_CAL
  EN CURS (mateix dia = mateix règim per definició), no sobre l'span històric. No s'hi toca.
  (Els usos sobre historial sencer només viuen a `archive/` scripts de diagnòstic.)

**Verificació:** test nou a `test_regims_instrumentals`: amb REG_20260710 obert,
`get_historical_khp_stats` d'una SEQ del bloc nou compta 4 KHP (dins règim) i no 7;
amb `ref_date` anterior a tot règim compta els 7 (bloc implícit). Suite 64/64.

**Regla que en queda:** tota lectura de KHP_History per comparar amb la SEQ actual passa
per `filter_history_by_regime`. Si algun dia `fit_calibration_from_history` s'alimenta de
l'historial sencer (auto-fit multi-SEQ), caldrà filtrar-lo abans igual que la comparativa.

### Refactor tanda segura P2+P3: fórmula única + codi mort (2026-07-17)

**Context:** auditoria d'arquitectura (subagent) va prioritzar el deute real. Tanda segura
(sense canvi de comportament) = P2 fórmula única + P3 codi mort. P1 (unificar els dos
pipelines d'anàlisi de pic, mostres vs KHP) queda per a sessió dedicada — pot moure
números i cal validar KHP per KHP.

**P2 — fórmula de quantificació única:** `ppm = (Area-intercept)*1000/(rf*vol)` estava
copiada a 5 llocs i la inversa (`rf = area*1000/(conc*vol)`) a 7. Ara: `hpsec_core.area_to_ppm()`
i `area_to_rf_mass()` són l'única implementació. Substituïts 11 call sites: quantify_sample
(+LOD/LOQ), quantify_with_global_calibration, requantify_analysis_json, analizar_khp_data,
register_calibration, un bloc de calibrate_from_import, composition_dialog, global_calibration_panel,
calibrate_panel. Guardes uniformes (rf/vol>0 → 0.0) i clamp de negatius al mateix lloc.
Verificat: 16/16 ppm reals reproduïts EXACTE (la funció és numèricament idèntica a les
inline que substitueix). `hpsec_analyze` tenia import mort de quantify_with_global_calibration
(importada, mai cridada perquè reimplementava la fórmula inline) — tret.

**P3 — codi mort (~500 línies):** `validate_khp_for_alignment` (hpsec_calibrate, 272 línies,
0 crides — verificat repo sencer) i `_realign_bp_by_dad254` (hpsec_import, 229 línies, 0
crides; les germanes reassign_bp_by_dad254 i _relocate_bp_windows SÍ que s'usen — només
_realign era mort). Esborrats per rang de línia exacte, costures verificades.

**Regla que en queda:** cap còpia nova de la fórmula ppm/rf — cridar sempre area_to_ppm /
area_to_rf_mass. Test test_formula_quantificacio_unica fixa el contracte + round-trip.
Suite 62/62.

### analysis_result.json aprimat: el Quantificar re-inflava el fitxer (2026-07-17)

**Arrel:** el writer canònic (`save_analysis_result`) ja treia els arrays de la llista
plana `samples` des del febrer (a593d2e, "estalvi ~50%") — però
`QuantifyPanel._persist_result()` reescrivia el dict CRU en memòria i els tornava a
posar (303: 24 MB). `requantify_analysis_json` (retroactiu) no re-inflava però desava
amb indent=2 (+40%).

**Fix (tots els writers passen pel mateix embut):**
- `hpsec_analyze.py`: `ANALYSIS_FLAT_ARRAY_KEYS` + `strip_flat_sample_arrays()` a nivell
  de mòdul (font única; no muta l'original — la GUI conserva els arrays en memòria).
- Els 3 writers (save_analysis_result, QuantifyPanel._persist_result,
  requantify_analysis_json) fan strip + `indent=None` (fitxer intern, ningú l'edita).
- `migra_compacta_analysis.py`: aprima els fitxers existents (simulacre + --aplicar amb
  .bak). Aplicat: 5 fitxers, 52 → 20 MB (−62%). SENSE pèrdua: senyals sencers a
  samples_grouped, decisions manuals intactes.
- Verificat: fitxer aprimat carrega via `_restore_dataframes` (df_dad → DataFrame) i
  `SequenceState` (dashboard analyze_state='ok'). Suite 54/54.

**Regla que en queda:** cap writer d'analysis_result.json pot escriure el dict cru;
sempre `strip_flat_sample_arrays()` + indent=None. La única còpia persistida dels
senyals és `samples_grouped`.

### Volums de dades per al DMP + neteja PER_SAMPLE òrfena (2026-07-17)

**Volums reals (303_SEQ, 8 mostres, 15 inj, ~216 MB):** Export3d 145 MB (67%) · CSV cru
39 MB (18%) · CHECK 25 MB (11%, dels quals analysis_result.json SOL són 23,4 MB perquè
porta els cromatogrames sencers dins) · RESULTATS 5,6 MB (2,6%) · MasterFile 1,5 MB.
**El 86% és dada crua d'instrument.** Per mostra (2 rèpliques): ~40 MB cru (conservar
sempre; comprimit ~8-12 MB) + ~1,5 MB entregable + ~3,5 MB cache interna. Projecció:
100 SEQ/any ≈ 21 GB (≈6 GB comprimit).

**PER_SAMPLE/ era un ORFE i s'ha esborrat (script `neteja_per_sample.py`):** cap codi de
la Suite actual l'escrivia ni el llegia (cerca de "PER_SAMPLE", "csv_companion" i
"$schema_version" sense cap hit fora d'un comentari). Restes d'un export per-mostra
antic substituït pel paquet FAIR v2 (traces/ + results_SEC.csv). Esborrades 6 carpetes
(292/297/298/300/303 arrel + 303/RESULTATS), 1,7 MB, previ simulacre.

**Pendents detectats (NO fets):**
- Noms de fitxer de RESULTATS sense número de SEQ ({sample}_HPSEC_C.xlsx, SUMMARY.xlsx):
  col·lisions en copiar diverses SEQ a una carpeta compartida. Afegir SEQ al nom.
- analysis_result.json (23 MB): separar decisions manuals (selecció rèpliques,
  reparacions — no regenerables, ~0,1 MB) dels arrays de cromatogrames (regenerables,
  ~22 MB, duplicats amb CSV/ i traces/). Refactor amb risc — planificar, no improvisar.
- Export FAIR: afegir regime_id + fronteres de règim a fulla ID, metadata.json i
  datapackage.json (traçabilitat de blocs).

### Règims instrumentals: l'esdeveniment és CANDIDAT, les dades decideixen (2026-07-17)

**Pregunta (usuària):** com treballar per blocs si les seqs no són comparables? No pot ser
"cada SEQ_CAL obre bloc" (una calibració de validació que no canvia res el partiria), ni
"cada canvi de columna obre bloc" (la 305 porta columna substituïda i es comporta idèntica).

**Regla implementada — cap de les dues coses obre bloc per si sola; només el canvi
CONFIRMAT PER LES DADES:**
1. Un esdeveniment (canvi columna/detector/guany, al Manteniment) registra un **candidat
   pendent** (`regime_pending_events` a Calibration_Reference.json). No parteix res.
2. El primer KHP/SEQ_CAL posterior el resol amb el **test d'equivalència** del RF contra
   la vigent (llindars QC existents: warning 15% / fail 25%):
   - dins tolerància → candidat **descartat**, el bloc continua (cas 305);
   - fora → **règim nou** amb frontera a la **data de l'esdeveniment** (cas 306: tot el
     que s'ha corregut amb la columna nova pertany al règim nou).
3. Una SEQ_CAL que trenca **sense esdeveniment registrat** obre règim a la seva data
   d'adquisició (`source='cal_break'`) + warning "investigar què ha canviat".
4. Una SEQ_CAL **equivalent** s'ofereix com a **VALIDACIÓ**: la recta vigent es manté,
   queda apuntada a `validations[]` de la calibració (quan i amb quina desviació es va
   reconfirmar). El bloc no es parteix.
5. Zona 15–25% (warning): ni valida ni trenca — calibració nova dins el mateix bloc,
   candidats intactes.

**On viu:** `regimes[]` + `regime_pending_events[]` a Calibration_Reference.json (font
única). Backend a hpsec_calibrate.py: `get_regime_for_date`, `start_new_regime`,
`add_pending_regime_event`, `check_calibration_equivalence`,
`resolve_regime_on_calibration`, `register_calibration_validation`,
`filter_history_by_regime`. Les calibracions noves porten `regime_id`. Les fronteres són
SEMPRE dates d'ADQUISICIÓ (per això calia el fix seq_date del mateix dia). GUI:
diàlegs a `CalibrationLineView._on_apply_calibration` (Cal.Global) i checkbox "candidat a
règim" al diàleg de canvis metodològics del Manteniment (categories noves "Canvi columna"
i "Canvi detector/guany", pre-marcades).

**PENDENT de cablejar:** `filter_history_by_regime()` als consumidors de l'historial
(comparatives "N més recents", `fit_calibration_from_history`, Levey-Jennings) perquè
operin només dins el bloc de la seq. El helper i els règims ja existeixen; el filtre
encara no s'aplica enlloc per defecte.

### La finestra d'integració NO s'ha de tocar: el blocker ja protegeix la calibració (2026-07-17)

**Conclusió: es TANCA el pendent "ancorar la finestra d'integració al 254 / limitar-la a
n·FWHM". Es va implementar, es va provar contra les dades reals, i es va REVERTIR perquè
empitjora el sistema.** Cap canvi de codi al motor (revertit); el valor de la sessió és la
troballa.

**1. L'escapada de finestra és real i és VIVA** (no és un artefacte de JSON antic: el motor
d'avui reprodueix exactament les àrees desades, comprovat injecció a injecció a la 306).
Mesurat sobre les 32 injeccions de 293/305/306, amplada de finestra en múltiples del FWHM:

| | màx x·FWHM | escapades |
|---|---|---|
| 293 (columna sana) | 18,6 | cap |
| 305 (columna sana) | 12,3 | cap |
| 306 (columna substituïda) | **56,7** | 0,25 R1 (54,6 min = 40,9·FWHM) · 0,25 R2 (56,7) · 0,5 R2 (26,3) |

**2. PERÒ l'escapada NO corromp la calibració acceptada.** A la 306, les dues rèpliques de
0,25 i les dues de 0,5 ja porten `KHP_PEAK_NON_GAUSSIAN` (BLOCKER, `invalidates=True`) —
precisament PERQUÈ la finestra ampla fa que el fit bigaussià no quadri. Aquests nivells no
entren mai a la calibració. L'escapada afecta l'àrea MOSTRADA i el diagnòstic, no el resultat.

**3. El guard n·FWHM és ACTIVAMENT NOCIU.** Amb finestra estreta el pic torna a ajustar-se a
una gaussiana → el blocker DESAPAREIX → dues injeccions genuïnament trencades passen de
correctament rebutjades a admeses com a punts vàlids. Verificat (llindar 22·FWHM, generós:
no dispara mai a 293/305):

| | sense guard | amb guard |
|---|---|---|
| 0,25 ppm | àrea 12.583, `KHP_PEAK_NON_GAUSSIAN` ×2 → nivell INVÀLID | àrea 876, només warning → nivell ADMÈS |
| 0,5 ppm | àrea 3.408, `KHP_PEAK_NON_GAUSSIAN` ×2 → nivell INVÀLID | àrea **550**, només warning → nivell ADMÈS |

El 0,5 ppm queda per SOTA del 0,25 (550 < 876): sobreviu la rèplica trencada. Les injeccions
de 0,25 i 0,5 de la 306 són dolentes de debò — les rèpliques no concorden en ALÇADA neta
(0,25: h_net 617 vs 65 · 0,5: 1.136 vs 444), que la finestra no explica. El blocker les
rebutja per la raó correcta encara que hi arribi per una via indirecta.

**Norma que se'n deriva:** no substituir una detecció que rebutja bé per una correcció que
maquilla l'entrada del detector. Si el pic no és gaussià amb la finestra que el programa obre,
el senyal té un problema real; estrènyer la finestra només amaga el símptoma.

**4. `rf_mass_direct` NO és el pendent de la recta — és el RF d'un sol punt** (el nivell alt).
Comprovat exactament: 293 → 1.621,68/2,0 µg = **810,84** · 306 → 19.520,875/2,0 = **9.760,44**.
Per això surt idèntic amb guard i sense. **No confondre amb els pendents publicats** (293: 795
de la regressió sobre els 6 nivells; Calibration_Reference: 793,9). No són la mateixa magnitud
i no s'han de comparar — cap discrepància, però és un parany fàcil.

**Correcció a documentació existent:** l'avís de `informe_calibracions/LLEGEIX-ME.md` ("l'àrea
del DOC de la 306 no és fiable") és cert per a les àrees de 0,25/0,5 que hi apareixen, però cal
matisar que aquests punts ja estan bloquejats i no entren a cap calibració. La conclusió del v4
sobre COLUMN no depèn d'això.

### Informe d'integració 305/306 + la columna nova és PITJOR que la que substitueix (2026-07-15)

**Entregable:** `Proyectos\Informe_integracio_DOC_305_306_v2.docx` (9 seccions, 4 figures, 6 taules).
Generadors permanents: `compara_integracions.py` (anàlisi + taules) · `fes_figures_integracio.py`
(4 figures, **totes amb les 3 seqs 293/305/306** per demanda de la usuària) · `gen_docx_integracio.py`.

**El defecte de la finestra hi és SEMPRE, però només mossega amb base no plana.** Amplada de la
finestra del programa en múltiples del FWHM: 293 mediana 10,3 (màx 18,6) · 305 mediana 9,7 (màx
12,3) · 306 mediana 13,0 (màx **40,9**). Les 32 injeccions superen 6×FWHM (una integració correcta
= ~4×FWHM). Sobre-integració resultant: 293 ×1,05–1,44 · 305 ×1,02–1,20 · **306 ×1,07 a ×15,0**
(un cas ×173). Depèn de la CONCENTRACIÓ (el senyal aliè capturat és constant, el pic minva): a la
306 inverteix l'ordre dels punts (0,25 ppm → 12.583 > 3 ppm → 11.564). **Les estructures tardanes
(pics ~31 i ~36 min, altiplà 44–72 min) hi són a TOTES les seqs**; a la 305 la finestra s'atura
abans, a la 306 se les empassa.

**Rectes (integració vigent → estreta ancorada ±2·FWHM + base local):**
293: 795/R²0,9998 → 757/R²0,9996 · 305: 7.868/R²0,9982 → 7.718/R²0,9988 · **306: 6.193/R²0,607 →
9.319/R²0,9996**. A 293 i 305 el criteri és indiferent; a la 306 ho decideix tot.

**NO CONVERGEIXEN:** amb la mateixa integració estreta, 306 dona RF 9.319 vs 305 7.718 (+21%).
A 5 ppm l'alçada neta és IDÈNTICA (10.756 = 10.756 ppb) però el FWHM difereix (1,48 vs 1,60) i
l'àrea +15%. Eixamplament a alçada constant amb massa constant (254 ho confirma) → l'excés d'àrea
NO ve de la mostra. Dos factors oberts: (a) la base de 1.400–2.000 ppb amb deriva interna pot no
quedar descrita per una recta ajustada als flancs; (b) el pic de 254 de la 306 és 17% més baix que
el de la 305 (101,6 vs 122,6 mAU) amb la mateixa massa, més del que explicaria el 8% d'eixamplament.

**HI HAVIA MOTIU PER CANVIAR LA COLUMNA? Des de les dades: NO.** Eficiència mesurada al pic de 254
(DAD inline; el DOC no serveix, hi afegeix l'eixamplament del transfer):
| | 293 (20/02) | 305 (07/07) | 306 (14/07) |
|---|---|---|---|
| t_ret | 20,87 | **20,89** (+0,02) | 21,93 (+1,06) |
| FWHM | 0,318 | **0,307** (×0,97) | 0,372 (×1,17) |
| plats N | 23.957 | **25.775** (×1,08) | 19.319 (**×0,81**) |
| asimetria USP | 2,06 | 1,73 | **0,89 (frontal)** |

La columna de la 305, cinc mesos després de la 293, anava IGUAL O MILLOR: mateixa retenció, pic
igual d'estret, +8% de plats, millor simetria. Cap indicador de degradació. **La columna nova (306)
té −19% de plats, pics +17% i asimetria 0,89 = FRONTAL** (no cua): canvi de règim de forma, no
desgast; compatible amb buits/canals al llit o columna no equilibrada. Motius no cromatogràfics
(pressió, fuites, antiguitat, manteniment programat) no són observables aquí → registre del lab.

### La 305 separa els dos efectes + informe v5 (2026-07-15)

**Seq nova 305_SEQ_CAL** (COLUMN, 400 µL, 07/07): mateix detector, mode, volum i mètode que
la 306 (14/07); **només difereix en la columna** (substituïda entre totes dues). Cronologia
real: 293 (20/02) → 304 BP (07/07) → **305 (07/07)** → 306 (14/07).

**La 305 és NETA i aïlla la causa:** pics gaussians (R² fit 0,994–0,999), t_ret constant
21,93 min, rèpliques concordants a tot el rang, 254 nm sense deriva, UIB amb fons 597 (marge)
i **recta RF_mass=7.868, intercept=160, R²=0,9982** (0,25–5 ppm) — usable tal com surt, sense
reintegrar. Contrast amb la 306: fons ×47,5, deriva i caigudes, 254 fins a −7 mAU, UIB saturat
ja a la BASE (999,6), pics no gaussians a 0,25/0,5 ppm, R² 0,607.

**Confirmació del guany del detector amb 3 sèries independents:** alçada neta del DOC a 5 ppm
×7,5 (305) · ×7,6 (306) · ×8,2 (304 BP). A la 305 el factor és estable a TOT el rang (×8,1 /
×7,9 / ×8,6 / ×7,5). Fons del DOC (mediana vs seq anterior del mode): ×22,7 (305), ×47,5 (306),
×12 (304). Pic 254: ×1,10 (305), ×1,09 (304), degradat a la 306 (×0,58 a 0,25 ppm).
→ El guany NO acompanya el canvi de columna (la 305 també en porta una de diferent de la 293):
la inestabilitat és **específica de la columna instal·lada per a la 306**.

**Informe v5** (`Proyectos\Informe_calibracions_COLUMN_BP_v5.docx`): Taula 1 amb 5 columnes
(293→305 · 293→306 · 292→304 · interpretació), §4 reescrit (efecte exclusiu de la 306), figures
de COLUMN amb 3 panells, Taula 3 nova d'injeccions de la 305. Verificat: 6 figures, 6 taules,
capçaleres blanc-sobre-teal correctes a totes.

**CADENA REPARADA (deute meu):** a la v4 només es va desar `gen_docx.py` + les sortides; els
scripts d'extracció i de figures eren d'un sol ús i no es van persistir → l'informe no es podia
regenerar. Ara la carpeta té els tres passos: `extreu_dades.py` (valida contra les files
publicades: 293 i 306 coincideixen exactament) → `fes_figures.py` → `gen_docx.py`.
Notes tècniques: els noms de mostra a 4-TOC_CALC són `KHP{codi}_R{n}`; el `y_doc` de
`replicas_info_uib` va corregit de base i NO serveix per a la figura d'UIB (cal el CSV cru
UTF-16 de `CSV/*UIB1B.CSV`, on es veu el fons real: 50,8 / 659,7 / 999,62); el `y_dad_254` del
JSON sí que és cru.

**bp_data.json CONGELAT:** els calibration_result.json de 292/304 s'han reprocessat i ara tenen
menys rèpliques (292: 9 vs 12 publicades; 304: 8 vs 10). Regenerar-lo canviaria els números de
BP de l'informe → `extreu_dades.py` no el toca sense `--bp`. PENDENT de decidir.

### El salt de magnitud ×8: guany, no sensibilitat + la integració de la 306 (2026-07-15)

**Pregunta (usuària):** salt important de magnitud del senyal sense explicació; és bo per a la
sensibilitat?; a la calibració actual s'agafa àrea d'un segon pic que no toca; cal analitzar a
fons els cromatogrames de COLUMN i les seves integracions per a la darrera seq.

**1. El ×8 NO és sensibilitat, és ESCALA (guany).** BP 292→304: alçada de pic ×8 (227→1.854 ppb
a 5 ppm) però soroll ×6,6–12,3 (0,084→0,554 a 5 ppm; 0,263→3,225 a 0,25 ppm) i baseline ×11,8
(27→320 ppb). S/N no millora; a baixa concentració empitjora.

**2. Es PERD el fons d'escala.** Reproductibilitat entre rèpliques a la 306: 0,25 ppm → h_net
617 vs 15 ppb; 0,5 ppm → 1.137 vs 444 (×2,6). A ≥1 ppm: 2–3% (bona). A la 293 totes les
rèpliques quadraven fins i tot a 0,1 ppm. El règim nou inutilitza 0,25–0,5 ppm tot i el ×8.

**3. Descomposició neta del factor (COLUMN, integració correcta):** àrea ×11,9 = alçada ×7,6
(guany del detector; coincideix amb el ×8 de BP) × eixamplament ×1,35–1,55 (FWHM 1,13→1,53 min,
efecte exclusiu de la columna nova). Quadra amb els dos efectes separats de l'informe v4, ara
quantificats i separats numèricament.

**4. LA 306 NO ESTÀ PERDUDA — ho estava la integració.** Amb finestra estreta ancorada al 254
(±2·FWHM, baseline local): RF_mass=9.319, intercept=−559, **R²=0,9996** (0,25–5 ppm). Amb la
integració vigent: RF_mass=6.193, intercept=5.630, **R²=0,607**. Això CONTRADIU la conclusió
"COLUMN no és aprofitable" de l'informe v4 — cal revisar-la. Referència 293 amb la mateixa
integració estreta: RF_mass=757, intercept=4,5, R²=0,9996 → factor real COLUMN ×12,3.

**5. Causa del bug d'integració (= el "segon pic"):** amb baseline alta i derivant (~1.000–2.000
ppb a la 306) la projecció tangent de `find_peak_boundaries` no troba el final del pic i la
finestra s'escapa: **10,6 a 54,6 min** d'amplada quan el FWHM és 1,5 min (correcte ~5–6 min).
Sobre-integració ×1,1 a ×15 (×173 en una injecció trencada). A la 293 la mateixa funció només
sobre-integra ×1,1–1,4 → el bug NOMÉS es dispara amb baseline alta/derivant. A 0,25 ppm la
finestra va de 5 a 60 min i s'empassa l'altiplà de 44–60 min, que no és KHP: A=13.133 en lloc
de 876. Figura: `informe_calibracions/integracio_306_diagnostic.png`.

**Norma acordada:** no barrejar ni comparar seqs de règims diferents; calibració nova i
independent per al règim nou; velles vs noves només com a diagnòstic.

**PENDENT:** ~~ancorar la finestra d'integració al 254 (o limitar-la a n·FWHM) quan la baseline
derivi~~ → **TANCAT 2026-07-17: NO es fa** (implementat, provat i revertit — treu el blocker que
ja rebutja aquestes injeccions; vegeu l'entrada del 17/07 a dalt). Revisar la conclusió de
l'informe v4 sobre COLUMN: segueix pendent, i NO depèn de la integració.

### DIAGNOSI: reparació de pics a calibració ≠ reparació a SEQ normal (2026-07-14)

**Pregunta (usuària):** el sistema de reparació de pics de calibració és igual al d'una SEQ
normal? No permet passar d'una mostra a una altra. → Confirmat: NO són iguals. Hi ha TRES
camins de reparació amb comportaments diferents. Només diagnosi (cap canvi de codi).

**Camí A — SEQ normal (Analitzar):** `JaggedPeakRepairDialog` via `_open_dialog_with_nav`
(analyze_panel/panel.py:2439). Multi-card (totes rèpliques×senyals), factor global 0,50–1,20
amb preview en viu, ancoratges per card en viu + "Copiar a les altres", Aplicar/Desfer/Descartar,
i navegació ◀▶ entre mostres (`navigate_requested` connectat a panel.py:2502: tanca el diàleg
i obre el mateix per la mostra anterior/següent).

**Camí B — Calibració, botó "Reparar pic"** (calibrate_panel/panel.py:2061 i
global_calibration_panel.py:2522): obre EL MATEIX diàleg amb un adaptador, però:
1. **Botons ◀▶ morts**: el diàleg els pinta sempre, però `navigate_requested` NOMÉS es
   connecta a analyze_panel. A calibració clicar-los no fa res. ← la queixa de la usuària.
2. L'adaptador porta només les rèpliques d'UNA concentració × UN senyal, amb `anomalies=[]`
   → totes les cards neixen "needs_repair", mai "repaired".
3. **BUG pèrdua de dades**: al tancar, el panell "sincronitza" cards→overrides: si la card
   no està 'repaired' i existeix override desat → `remove_manual_repair`
   (calibrate_panel/panel.py:2107-2109; global_calibration_panel.py:2591-2593). Com que els
   overrides existents mai es carreguen a les cards, obrir "Reparar pic" sobre una rèplica JA
   reparada i tancar sense tocar res ESBORRA la reparació desada en silenci i recalcula sense ella.
4. **Δ%àrea del preview ≠ efecte real**: el preview integra amb `calcular_fraccions_temps`
   (tot el cromatograma); el que es persisteix es reaplica amb `recompute_area_with_repair`
   (finestra de pic + baseline d'analizar_khp_data). El cim reparat dibuixat sí que és idèntic
   (repair_with_parabola force=True), però l'àrea anunciada i la que arriba a la recta no
   es calculen igual.

**Camí C — Calibració, doble clic / "Detall"** → `KHPDetailDialog` (khp_detail_dialog.py),
una sola rèplica × senyal:
- Sense navegació (ni entre rèpliques ni concentracions); en Aplicar es tanca sol (accept()).
- Sense control de factor (REPAIR_FACTOR=0,85 fix; `set_manual_repair` sense factor → None,
  mentre que el camí B sí que persisteix el factor).
- Sense preview en viu: cada canvi d'ancoratge → tornar a clicar "Previsualitzar reparació".
- Virtut: preview = persistit (tots dos via `recompute_area_with_repair`, la funció canònica).

**Persistència comuna:** overrides a manual_repairs (CHECK/data), reaplicats deterministes a
`calibrate_from_import` (hpsec_calibrate.py:4801/4876/4903) via `apply_manual_repair_to_khp`.

**Proposta (pendent de decisió):** (1) connectar `navigate_requested` a calibració per navegar
entre files de la taula de mètriques; (2) carregar overrides existents a les cards com a
'repaired' — mata el bug d'esborrat silenciós; (3) unificar el càlcul d'àrea del preview amb
`recompute_area_with_repair`; (4) unificar B i C en un sol diàleg de reparació per calibració
(factor + preview en viu + navegació).

### (2026-07-15) FIX: unificació del sistema de reparació de pics (A = B = C)

Decisió usuària: "tots han de funcionar igual" → el diàleg d'Analitzar (`JaggedPeakRepairDialog`)
és l'únic sistema de reparació a tot arreu. Implementats els 4 punts de la proposta de la diagnosi.

**repair_dialog.py** (analyze_panel):
- `_RepairCard` accepta `saved_anchors` (tupla d'un override desat → inicialitza els spins i els
  ancoratges manuals ABANS del primer preview) i `peak_ctx` (dict peak_idx/left_idx/right_idx/
  baseline/area d'analizar_khp_data). Amb `peak_ctx`, el preview recalcula amb
  `recompute_area_with_repair` → el Δ% mostrat és exactament el que persistirà
  `apply_manual_repair_to_khp` (fix BUG Δ% enganyós). Fallback silenciós al càlcul estàndard
  (fraccions) si no hi ha context. Sense `peak_ctx` ni `_manual_repair` res no canvia (camí A intacte).
- El diàleg llegeix `_manual_repair` i `_peak_ctx` de cada rèplica de l'adaptador; el factor
  global s'inicialitza amb el primer override que en porti.
- `_session_modified` per card + `_modified_keys` a nivell de diàleg. El set del diàleg és la
  font de veritat perquè `_refresh_after_action` remapeja cards→targets (l'ordre dels targets
  canvia quan una anomalia passa d'auto-force a registrada) i el flag ha de seguir la RÈPLICA,
  no el widget. El remapeig també reassigna `_peak_ctx`.
- Helpers de mòdul compartits pels dos panells de calibració:
  `make_calibration_replica_entry` (entrada d'adaptador amb `_peak_ctx`, i si hi ha override:
  estat 'repaired' + `_manual_repair` + backup `y_*_original` perquè "Desfer" funcioni) i
  `sync_repair_cards_to_overrides` (persisteix NOMÉS cards amb `_session_modified`: repaired →
  `set_manual_repair`, no-repaired amb clau existent → `remove_manual_repair`; cards no tocades
  NO es toquen — fix BUG pèrdua de dades silenciosa).

**hpsec_analyze.py** `repair_irregular_top_in_replica`: si `mark_repaired` retorna False i el
fallback de strings tampoc troba res (adaptador de calibració amb `anomalies=[]`), s'AFEGEIX
`{"code": anom_key, "repaired": True, "repair_info": ...}` a la llista — fix del BUG "Aplicar
no persisteix mai al camí B" (l'estat 'repaired' ara sobreviu `_refresh_after_action` i la
sincronització del panell el veu). Per al camí A no canvia res (l'anomalia sempre existeix).

**calibrate_panel/panel.py**:
- `_build_repair_adapter(conc, signal, name=, seq_path=)` injecta per rèplica l'override
  existent (`manual_repairs.json`) i el `_peak_ctx` via el helper compartit.
- Lògica d'obertura extreta de `_on_calib_repair_clicked` a `_open_calib_repair_for(khp)`.
  Navegació ◀▶ connectada: unitats = grups (conc_ppm, senyal) distints en l'ordre de les files
  de `metrics_table` (`_metrics_repair_groups`; les sub-files d'anomalies, sense dict khp a
  col 0 UserRole, se salten). Navegar = tancar, seleccionar la primera fila del grup nou i
  reobrir. La recalibració (`_run_calibrate`, worker async) es fa UN sol cop quan es tanca
  l'últim diàleg de la cadena (guard `_repair_nav_depth` / `_repair_recalc_pending`) — així la
  taula no es reconstrueix sota els peus mentre es navega.
- Detall KHP (`_open_khp_detail`): `repair_requested` → tanca el detall i crida
  `_open_calib_repair_for(khp)`. `_on_detail_repair_applied` eliminat (senyal sense emissor,
  verificat amb grep). `set_manual_repair` fora dels imports del panell (ja només l'usa el helper).

**khp_detail_dialog.py** (camí C fusionat): eliminada la UI pròpia de reparació (fila
d'ancoratges, "Previsualitzar reparació", "Aplicar reparació", `_on_repair_clicked`/
`_apply_repair`/`_on_manual_toggled`/`_repaired_data`/`_anchors_inited`) i el senyal
`repair_applied`. Nou botó "🔧 Reparar pic" que emet `repair_requested = Signal()`. Es manté:
cromatograma (amb overlay del senyal reparat si n'hi ha), mètriques, "Desfer reparació manual"
i el toggle outlier.

**global_calibration_panel.py** `_repair_seq_cal_entry`: adaptador via helper compartit
(overrides carregats → cards neixen 'repaired'); sync només-modificats; navegació ◀▶ per
`self._seq_cal_entries` (índex ±1, reobrint el mateix mètode; si el diàleg venia del preview
del punt, `parent_dialog.accept()` en navegar); recàlcul (`parent_panel.load_seq_cal`) un sol
cop al final de la cadena. El missatge del PROMIG es conserva; l'avís "no s'ha aplicat cap
reparació" desapareix — tancar sense tocar res ara és un no-op legítim (abans esborrava overrides).

**Desviacions del pla (justificades):**
- `_session_modified` per card sol no era segur: `_refresh_after_action` reassigna els cards
  als targets reordenats i el flag hauria quedat al widget equivocat → `_modified_keys`
  (rep_key, signal) al diàleg com a font de veritat, i el flag per card se'n deriva.
- `_peak_ctx.area` usa `area_pre_manual` quan existeix (no l'`area` actual): amb override ja
  aplicat, `area` porta la reparació; el recompute ha de partir de l'àrea pre-override, igual
  que fa `apply_manual_repair_to_khp` en reprocessar.
- El sync es va extreure a un helper compartit a repair_dialog.py (en lloc de duplicar-lo als
  dos panells) perquè el comportament sigui idèntic per construcció.
- Recalibració ajornada al final de la cadena de navegació (no per diàleg): `_run_calibrate` /
  `load_seq_cal` reconstrueixen la taula de forma asíncrona i haurien invalidat les files
  mentre l'usuari encara navega.

**Verificat:** `py_compile` dels 5 fitxers OK; `test_robustesa_audit.py` 28/28 OK; fum GUI
offscreen (33 asserts OK): camí A intacte (2 cards, preview estàndard, apply → 'repaired' +
`_session_modified` + anomalia dict registrada), card amb `_manual_repair`+`_peak_ctx` neix
'repaired' amb anchors 21,4/22,6 i factor 0,90 carregats, `ctx_area_new` del preview ==
`recompute_area_with_repair` (persistit), undo → 'needs_repair', cicle BUG 2 (anomalies=[] →
apply → refresh → segueix 'repaired'), sync amb overrides desats: tancar sense tocar NO escriu
i conserva els overrides / undo d'una rèplica n'esborra només aquella, i `KHPDetailDialog`
emet `repair_requested` amb la UI antiga absent.

### Selecció robusta de rèplica a la calibració KHP (2026-06-26)

**Problema (usuària):** la calibració BP era poc fiable. Anàlisi a fons sobre les 38 rèpliques
de l'historial: les anomalies dominants al KHP són **timeout (recàrrega xeringues TOC) i pics
no-gaussians**, no l'irregular-top (que ja es repara bé, 2/2). El timeout **perfora l'àpex** del
pic (verificat: 292@5ppm rep2 perd −36% d'àrea; la cua post-timeout és artefacte, no es pot
reconstruir de manera fiable — ajust gaussià recupera 241 vs 342 reals).

**Bug arrel:** `_process_khp_group` (hpsec_calibrate.py) feia la **unió** d'anomalies de TOTES
les rèpliques i la passava a `register_calibration`, que invalidava el **nivell sencer** si
qualsevol rèplica tenia un blocker — tot i que la selecció ja triava la rèplica neta. Però el
catàleg (hpsec_warnings.py) marca aquests blockers com **per-rèplica** amb acció literal "triar
l'altra rèplica" (KHP_TIMEOUT_PEAK, KHP_PEAK_NON_GAUSSIAN, TIMEOUT_AT_BOUNDARY, KHP_REPLICA_OUTLIER,
KHP_DOC_SATURATED). Resultat: la 292 perdia 0,1/0,5/5,0 ppm i es quedava amb 3 punts agrupats.

**Fix (hpsec_calibrate.py, `_process_khp_group`):** després de l'auto-detecció d'outlier, si hi ha
rèpliques amb blocker però en queda alguna de neta, es **descarten les bloquejades** (`replicas = _usable`)
i tot el downstream (estadístiques, selecció, unió d'anomalies de validesa) opera només amb les netes
→ el nivell es manté VÀLID amb la rèplica bona. Només si TOTES porten blocker es manté el conjunt
(camí all_invalid existent). Afegit `excluded_replica_anomalies` + `selection.n_replicas_usable/
excluded_anomalous` per traçabilitat. `calibration_anomalies` ara = unió de les NETES (validesa correcta).

**Verificat (292_SEQ_CAL_BP):** 0,1/0,5/5,0 ppm passen a vàlids (rèpliques [1]/[2]/[1]);
recta BP de 3 punts (RF=761, esbiaixada) → **6 punts RF_mass=683, R²=0,998** — quadra amb 114_SEQ_BP (681).

**Paritat reparació (2) FETA:** a `analizar_khp_data` la decisió `detect_peak_anomaly` (L3153, la que
afecta l'àrea) es pren ara sobre senyal SUAVITZAT (`apply_smoothing`), com `analyze_sample`. Reparació i
integració segueixen sobre cru. Efecte: elimina reparacions espúries per soroll del cim (293@1ppm: irregular
True→False). El pre-repair force=True (L3007) es manté: és disseny KHP intencional (pic gaussià pur).

**Calibration_Reference.json REGENERAT (3) (2026-06-26):** creat via `add_calibration()` (esquema v3.0),
signal_scope=direct amb rectes SEPARADES: COLUMN rf_mass=793.9/intercept=28.88 (293_SEQ_CAL, R²=0.9998),
BP rf_mass=682.6/intercept=4.26 (292_SEQ_CAL_BP, R²=0.998). Validat: recuperació 5ppm COLUMN +0.3%, BP −1.1%.
NOTA: COLUMN RF 794 (no el 628 antic) — és correcte amb la integració cap=4 vigent.
Rang fiable ≥0.25–0.5 ppm (0.1 ppm prop LOD: COLUMN +14%, BP −23%).
Scripts de revisió + gràfics a `_results/calibracio_review/` (review_calibracio.py, valida_ppm.py, crear_calibracio.py).
**PENDENT:** UIB (signal_scope=uib) no calibrat encara — només DOC Direct. Validació cross-mode BP↔COLUMN
amb mostres reals: pendent (cal samples dual-mode processats; CHECK/ no és en aquesta còpia de Dades3).

### Reparació amb ancoratges manuals al detall KHP de calibració (2026-06-25)

### Reparació amb ancoratges manuals al detall KHP de calibració (2026-06-25)

**Motiu (usuària):** la calibració tenia una reparació de pic més pobra que l'anàlisi normal
(`repair_dialog.py` ric, amb ancoratges manuals) — només un botó automàtic. La calibració és on
la precisió de l'àrea importa MÉS (fixa el RF), així que ha de tenir el mateix control.

**Canvi (`gui/widgets/calibrate_panel/khp_detail_dialog.py`):**
- Casella "Ancoratges manuals" + camps E (esquerre) / D (dret) en min. Desactivat = automàtic (comportament d'abans).
- `_on_repair_clicked()` passa `anchor_left_t`/`anchor_right_t` a `repair_with_parabola()` quan el mode manual és actiu.
- Botó separat "✓ Aplicar reparació" (abans es reconnectava el mateix botó) → es pot re-previsualitzar amb ancoratges diferents abans d'aplicar.
- `_on_manual_toggled()` inicialitza els camps (rang = [t_min, t_max], default = pic ± 0,8 min COL / 0,4 BP).

**PENDENT: verificació a la GUI** (imports OK; falta provar el flux complet obrint un detall KHP real i comprovar que la nova àrea es propaga a la regressió).

### SEQ_CAL Auto-flow + PDF Dual-Signal (2026-03-04, COMPLETAT)

**Auto-flow (global_calibration_panel.py):**
- `_cal_applied` reemplaçat per `_cal_applied_per_signal` (dict) + `_cal_applied_signals` (set)
- Després d'aplicar Direct, si hi ha UIB → auto-switch al combo + missatge
- Després d'aplicar tots els senyals → missatge "complet" + `show_summary()`
- Combo marca senyals aplicats amb prefix "✓"
- Botó "Aplicar" mostra "✓ Aplicada" per senyal ja aplicat
- `_get_remaining_signals()`: retorna senyals disponibles no aplicats
- Reset complet a `load_seq_cal_data()`

**PDF Dual-Signal (hpsec_reports.py):**
- `generate_dual_calibration_report()`: PDF combinat Direct+UIB
  - Pàg 1: Resum executiu amb taula paràmetres 4 files (Direct COL/BP + UIB COL/BP)
  - Pàg 2-3: Regressió per senyal (scatter + residuals)
  - Pàg 4: Evolució temporal RF (2 subplots: Direct + UIB)
  - Pàg 5: QC Levey-Jennings (2 subplots: Direct + UIB)
  - Pàg 6: Historial calibracions (taula unificada)
  - Pàg 7+: Cromatogrames KHP (ambdós senyals, dedup)
- Si només 1 senyal disponible, genera amb 1 subplot (adaptatiu)

**GUI wiring:**
- `_on_summary_pdf()`: detecta ambdós senyals → genera dual, sinó single
- `_on_generate_cal_report()`: idem (post-apply button)

**Fitxers modificats**: global_calibration_panel.py, hpsec_reports.py

### Export FAIR v2: RAW/PROCESSED + DAD complet + ZIP (2026-03-03, COMPLETAT)

**Implementació completa en 2 sessions:**

**Sessió 1 (fase 1-5 pla original):**
- Noms fitxer sense rèplica: `{sample}_HPSEC_{C|B}.xlsx`
- CSV cromatogrames+resultats, ID sheet 10 seccions
- UI checkboxes CSV+separador, GenerateWorker integrat
- `hpsec_export.py` v2.1.0

**Sessió 2 (ampliació FAIR):**
- `hpsec_export.py` v2.2.0

1. **`write_csv_raw()`**: DOC_Direct_RAW + DOC_UIB_RAW a RESULTATS/RAW/
   - DAD 101λ downsampled a dt=0.04 min via `_downsample_2d()` (bin-average 2D)
   - Rellegeix Export3D complet des de disc via `dad_export3d_path`
   - BP: 1 sola fila a t_max amb totes les λ
   - `_is_numeric()` helper per filtrar columnes λ

2. **`write_csv_processed()`**: DOC_net + 6λ DAD + fraccions + ppm a RESULTATS/PROCESSED/
   - `_get_dad_column()` helper per accedir a DAD per wl

3. **`write_metadata_json()`**: metadata.json amb fingerprints, llista mostres, calibració

4. **`create_export_zip()`**: empaqueta RESULTATS/ en ZIP

5. **`export_sequence()` actualitzat**: nous params `export_raw`, `export_processed`
   (substitueixen `export_csv`). BP RAW/PROCESSED inclòs si COLUMN amb BP vinculat.

6. **`summarize_sample()` (hpsec_analyze.py)**: `dad_export3d_path` propagat al JSON
   d'anàlisi per poder rellegir Export3D complet durant l'export.

7. **UI** (`export_panel.py`): checkboxes RAW/PROCESSED/CSV_SUMMARY/ZIP
   (substitueixen els antics csv_chromatogram_check + csv_summary_check).
   GenerateWorker amb params `export_raw`, `export_processed`, `export_zip`, `export_metadata`.

**DAD downsampling**: dt=0.04 min, ≥6 punts sobre pic més estret (FWHM=0.25 min).
Mida: 5.8 MB → 1.9 MB/mostra (67% reducció).

### Unificació avisos — font única + barra wizard (2026-02-26)

**Problema**: 2 sistemes paral·lels d'avisos (`create_warning()` + `WARNING_DEFINITIONS` i
`create_anomaly()` + `ANOMALY_CATALOG`). El wizard amagava avisos darrere un botó status_indicator;
l'usuari no els veia si no clicava. ~200 línies de codi mort (funcions de migració, filtres, etc).

**Solució implementada:**

1. **`hpsec_warnings.py`**: `ANOMALY_CATALOG` com a font ÚNICA. Eliminats: `WARNING_DEFINITIONS`,
   `create_warning()`, `filter_warnings_by_level()`, `filter_warnings_by_stage()`, `has_blockers()`,
   `dismiss_warning()`, `warnings_summary()`, `migrate_legacy_warning()`, `migrate_warnings_list()`,
   `normalize_warnings()`, `create_warnings_from_timeout_info()`, `create_warnings_from_irregular_top_info()`.
   Afegits codis: `IMP_NO_DATA`, `IMP_MISSING_UIB`, `IMP_MISSING_DAD`, `IMP_ORPHAN_FILES`,
   `IMP_INCOMPLETE`, `CAL_NO_KHP`, `CAL_ALL_REPLICAS_INVALID`, `CAL_GLOBAL_ONLY`,
   `CAL_REPLICA_OUTLIER`, `ANA_NO_CALIBRATION`, `ANA_EMPTY_SAMPLES`.
   `get_max_warning_level()` mantingut com a alias backward-compat (suporta `severity` i `level` keys).

2. **Backends migrats**: `_generate_import_warnings()`, `_generate_calibration_warnings()`,
   `_generate_analysis_warnings()` usen `create_anomaly()` en lloc de `create_warning()`.
   `IMP_EMPTY_CSV` i `IMP_FALLBACK_DAD` eliminats (no accionables).

3. **`WarningBarWidget`** (`process_wizard_panel.py`): barra persistent entre header i tabs.
   Mostra avisos de TOTES les fases completades. Desplegada si ≤3, plegada si >3.
   Color fons adaptat a severitat màxima (vermell/groc/blau). Cada avis mostra icona + missatge + acció.

4. **`WarningReviewDialog` eliminat**: la barra ja mostra tot directament. El status_indicator
   marca avisos com a OK amb un clic (sense diàleg). `WarningSkipDialog` mantingut (per "Següent" amb avisos).

5. **`_update_validation()` simplificada** (`calibrate_panel/panel.py`): ja no recolleix anomalies
   duplicades de `khp_data_direct/uib` — usa `warnings_structured` directament del backend.

6. **`_get_warning_level()` simplificat**: sempre calcula des de `warnings_structured` via
   `get_max_warning_level()`, eliminats fallbacks a `warning_level` key i `warnings` strings.

7. **`_on_*_completed()` actualitzats**: calculen `warning_level` des de `warnings_structured`
   (no del backend `data.get('warning_level')`). Criden `_update_warning_bar()` al final.

**Fitxers modificats**: hpsec_warnings.py, hpsec_import.py, hpsec_calibrate.py, hpsec_analyze.py,
gui/widgets/process_wizard_panel.py, gui/widgets/calibrate_panel/panel.py

### Calibracions independents per senyal/sensibilitat — v3.0 (2026-02-26)

**Problema**: El sistema de calibració tractava Direct i UIB dins d'una sola entrada,
sense distingir sensibilitat UIB (700/1000 ppb). Dades UIB a sensibilitat 700 NO es
poden barrejar amb dades a 1000 per calibrar.

**Solució implementada — Calibration_Reference.json v3.0:**

1. **Estructura nova**: cada entrada a `calibrations[]` cobreix UN sol àmbit (`signal_scope`
   + `uib_sensitivity`). `rf_mass_cal` i `intercept` planers: `{"column": X, "bp": Y}`
   (el senyal ja va definit per `signal_scope`).

2. **`active_calibration_ids`**: dict `{"direct": "CAL_...", "uib": "CAL_...", "uib_700": "..."}`
   — una calibració activa per àmbit. Substitueix l'antic `active_calibration_id` únic.

3. **Migració automàtica v2→v3**: `load_calibration_reference()` detecta v2.0, divideix cada
   entrada antiga en DIRECT + UIB, genera `active_calibration_ids`, guarda i re-llegeix.
   4 entrades antigues → 8 noves. Verificat: RF Direct/COLUMN=752.9, RF UIB/COLUMN=628.

4. **Getters actualitzats**: `get_active_global_calibration(signal, sensitivity)`,
   `get_calibration_for_date(date, signal, sensitivity)`, `get_rf_mass_cal(..., sensitivity)`,
   `get_calibration_intercept(..., sensitivity)`. Helpers `_extract_rf_from_cal()` i
   `_extract_intercept_from_cal()` suporten format planer i nested.

5. **`add_calibration()`**: nous params `signal_scope`, `uib_sensitivity`. Tanca NOMÉS
   calibracions del MATEIX àmbit. ID amb suffix: `CAL_20260226_143000_DIRECT`.

6. **`compute_calibration_fingerprint()`**: si `calibration=None`, hasheja TOTS els
   `active_calibration_ids` (no un sol).

7. **`quantify_sample()` a hpsec_analyze.py**: intercept UIB independent (`intercept_uib`)
   en lloc de reutilitzar l'intercept Direct. `uib_sensitivity` llegit de `sample_result`.

8. **GlobalCalibrationPanel**: vista resum (showEvent) amb taula paràmetres actius,
   scatter regressió amb banda predicció 95%, taula historial calibracions, botó PDF.
   Visible quan no hi ha SEQ_CAL carregada (substitueix "Selecciona una SEQ_CAL").

9. **Cromatogrames KHP PNG**: `save_khp_chromatogram_plot()` i `save_all_khp_chromatograms()`
   a `hpsec_reports.py`. Hook a `calibrate_from_import()` guarda PNGs a
   `SEQ/CHECK/data/khp_plots/`. DOC + baseline + límits integració + àrea ombrejada + 254nm.

10. **PDF calibració amb cromatogrames**: pàgines extra (A4 landscape, GridSpec 3x2)
    amb PNGs dels cromatogrames. `_find_khp_chromatogram_pngs()` busca a
    `regression_data.chromatogram_plots_dir` o `source.seq_references`.

**Fitxers modificats**: hpsec_calibrate.py, hpsec_analyze.py, hpsec_reports.py,
gui/widgets/global_calibration_panel.py, gui/widgets/seq_cal_regression_widget.py,
gui/widgets/history_panel.py

**Call sites fixats** (passaven dict com a primer arg posicional):
- `global_calibration_panel.py` L2237-2240: `get_rf_mass_cal(new_cal, signal=...)` → `get_rf_mass_cal(signal=...)`
- `history_panel.py` L1235-1236: idem

### Unificació sistema d'avisos (2026-02-24)

**Problema**: 3 sistemes paral·lels d'avisos que no s'integren:
1. ANOMALY_CATALOG (18 codis) — usat per analyze, ben estructurat
2. quality_issues (strings lliures) — usat per calibrate, no estructurat
3. WARNING_DEFINITIONS (56 codis) — bridge fràgil amb parsing strings

**Símptomes**: Dashboard "Verificar" sempre buit (hardcoded []), quality_score numèric inintel·ligible,
sense context de mostra ni guia d'acció.

**Solució implementada — ANOMALY_CATALOG com a font única:**

1. **hpsec_warnings.py**: +10 codis KHP (KHP_IRREGULAR_TOP, KHP_MULTI_PEAK, KHP_TIMEOUT_PEAK,
   KHP_SNR_LOW, KHP_RSD_HIGH, KHP_FWHM_HIGH, KHP_ASYMMETRY, KHP_CR_LOW, KHP_BASELINE_DRIFT,
   KHP_NO_DAD). Camp `action` afegit a les 26 entrades. `create_anomaly()` retorna `action`.

2. **hpsec_calibrate.py**: `analizar_khp_data()` genera `calibration_anomalies` amb `create_anomaly()`
   en lloc de strings quality_issues. quality_score derivat automàticament. `calibration_anomalies`
   propagat al return dict, a l'agregació de rèpliques, i a `register_calibration()`.
   `_generate_calibration_warnings()` simplificada: recull anomalies ja estructurades.

3. **sequence_state.py**: Nous camps `calibrate_warnings` i `review_warnings`. `_extract_metadata()`
   extreu avisos blocker/warning de `calibration_anomalies`. `calibrate_state` ara retorna 'warning'
   si KHP local té anomalies (era sempre 'ok').

4. **dashboard_panel.py**: `phases_data` alimenta Verificar i Revisar (era hardcoded []). Tooltip
   prioritza avisos concrets sobre "KHP sibling" genèric. Fallback quality_issues per JSONs antics.

5. **calibrate_panel/panel.py**: Col 15-16 substituïdes: score numèric → badge icona+color
   (✔/ℹ/⚠/✘) amb tooltip que inclou label + acció del catàleg. Fallback per dades sense
   calibration_anomalies. `_update_validation()` prioritza anomalies sobre quality_issues strings.

6. **analyze_panel/panel.py**: `_classify_sample_status()` tooltips enriquits amb `action` del catàleg
   (format: "CRÍTIC: label\n   → acció recomanada").

**WARNING_DEFINITIONS marcat com deprecated** (no eliminat per backward compat JSONs antics).

### Config panel simplificat + contrasenya (2026-02-24)

**Eliminats 22 paràmetres del GUI** (segueixen al JSON, però no editables per l'usuari):
- Detecció d'Anomalies (8 params): interns algorisme
- Càlcul Baseline (6 params): 4 interns + method="mode" + min_noise
- Cromatograma (5 params): max_duration duplicat, smoothing calibrats
- Calibració (3 params): quality_max, min_cals_average, use_historical_fallback

**Contrasenya fixa "LEQUIA"** a `_save_config()` i `_reset_defaults()`.

### Optimització memòria (2026-02-23)

**Problema**: La Suite carregava ~115 MB per seqüència quan en necessitava ~3 MB.
Causa principal: Export3D DAD (101 wavelengths quan en calen 6), DataFrame 2-TOC
retingut en memòria, i fitxers de calibració rellegits del disc repetidament.

**4 blocs implementats (commit f7d03d4):**

1. **DAD filtrat a 6λ durant importació (~95 MB estalvi/SEQ)**:
   - `llegir_dad_export3d(path, wavelengths_to_keep=None)`: filtra columnes just després de llegir CSV
   - 6 call sites actualitzats (find_data_for_injection, import_from_manifest ×3, ensure_data_loaded, import_panel GUI)
   - Wavelengths de `hpsec_config.json → wavelengths.selected` (220, 254, 272, 290, 362)
   - **HCI no afectat**: `compute_hci()` a `hpsec_humic.py` rellegeix Export3D original del disc
     via `dad_export3d_path` (path propagat a `_flatten_samples_for_processing`), no usa el DataFrame en memòria

2. **Alliberar master_data["toc"] (~2 MB estalvi/SEQ)**:
   - `master_data["toc"] = None` al final de `import_sequence()` i `ensure_data_loaded()`
   - Si es necessita de nou (reimportació), `ensure_data_loaded()` rellegeix MasterFile des del disc

3. **Cache calibració amb verificació mtime (estalvi I/O)**:
   - `load_calibration_reference()`: cache `_cal_ref_cache` + `_cal_ref_mtime` (5x speedup)
   - `load_khp_history()`: cache `_khp_cache` + `_khp_mtime` + `_khp_cache_path` (94x speedup)
   - `load_local_calibrations()`: cache `_local_cal_cache` + `_local_cal_mtime` + `_local_cal_path` (31x speedup, 10 call sites)
   - Invalidació automàtica als corresponents `save_*()` functions
   - ~25 crides/sessió passen de lectura disc a lectura memòria

4. **Eliminar "df" redundant de rep_data["direct"] (~12 MB estalvi/SEQ)**:
   - `"df": df_doc` eliminat de 3 llocs (find_data_for_injection, import_from_manifest, ensure_data_loaded)
   - Verificat: cap codi extern accedeix a `rep_data["direct"]["df"]`, només `"t"` i `"y"`

**Safety guards mantinguts** a `hpsec_analyze.py`:
- `_flatten_samples_for_processing` L2254: `len(columns) > 8` → no-op (DAD ja filtrat)
- `analyze_sample` L1617: idem

### UIB Downsample + Saturació (2026-02-23)

**Problema**: UIB CSV té dt=0.005 min (14k punts) vs DOC Direct dt=0.067 min (1.1k punts).
Amb 12.6x més punts, el Savitzky-Golay (finestra 131 pts vs 11 pts) i les derivades es
comporten diferent → límits d'integració i àrees no comparables entre UIB i Direct.
A més, el detector UIB (Sievers M9e) satura a la sensibilitat configurada (700/1000 ppb),
retallant pics d'alta concentració.

**Solució implementada:**

1. **`hpsec_core.py`**: Nova funció `downsample_to_cadence(t, y, target_dt)`.
   - Bin-average: bins uniformes de mida target_dt, mitjana dels punts per bin.
   - Preserva àrea integrada i forma del pic.
   - Auto-detect: si dt_median >= target_dt * 0.8, retorna dades originals.
   - Constant `DOC_TARGET_DT_MIN = 0.0667` (4 segons, cadència TOC).

2. **`hpsec_import.py`**: Downsample aplicat a 3 punts d'entrada UIB:
   - L2708: mostres regulars (`find_data_for_injection`)
   - L4314: KHP via manifest (`import_from_manifest`)
   - L4720: KHP via `ensure_data_loaded`

3. **`gui/widgets/import_panel/panel.py`**: 4t punt d'entrada UIB (reassignació manual).

4. **`hpsec_warnings.py`**: Nova anomalia `UIB_SATURATED` (BLOCKER, invalidates=True).
   - Icon: "SAT", description: "Senyal UIB saturat"

5. **Detecció saturació per forma del pic** (refactored 2026-02-25):
   - **`hpsec_core.py`**: `detect_peak_clipping(t, y)` — detecta retall/clipping per
     **plateau/FWHM ratio**. Gaussiana normal ≈ 0.17, threshold > 0.40 = saturat.
     Inclou estimació automàtica de baseline (median bottom 20%).
     **Independent de qualsevol paràmetre de sensibilitat** — basat en forma intrínseca.
   - **`hpsec_calibrate.py`**: `analizar_khp_data()` crida `detect_peak_clipping` quan
     `doc_source == "uib"`. Guard: Direct MAI entra al codi de saturació.
     Enrichment Direct←UIB: `uib_saturated` propagat de l'entrada UIB (L5020).
   - **`hpsec_analyze.py`**: `analyze_sample()` crida `detect_peak_clipping` per UIB.
   - **`_build_entries()`** (2 implementacions: `hpsec_calibrate.py` + `seq_cal_regression_widget.py`):
     llegeixen `uib_saturated` del backend (ja calculat), guard `signal_name == 'uib'`.
   - **Verificat amb 293_SEQ_CAL**: 5ppm ratio=0.65 → SAT, 2ppm ratio=0.17 → ok
     (y_max=828 > sens=700, però forma normal → correcte: sensibilitat és rang recomanat,
     no límit dur de retall).

6. **`gui/widgets/analyze_panel/panel.py`**: Auto-exclusió i UI:
   - Punts UIB saturats auto-exclosos de la regressió (`_seq_cal_excluded`)
   - Columna anomalies mostra "SAT" en vermell
   - Swap senyal Direct/UIB recalcula exclusions

**Verificació**: Downsample 15000→1125 pts (13.3x), dt 0.005→0.0675 min.

### Informe calibració PDF + regression_data al JSON (2026-02-23)

**Motivació**: L'informe PDF de calibració recalculava la regressió des de KHP_History.
L'usuari va demanar que TOTES les dades vinguessin del JSON, sense recalcular res.

**Canvis implementats:**

1. **`hpsec_calibrate.py`**: `add_calibration()` nou param `regression_data`.
   - `_sanitize_regression_data()`: converteix numpy→Python, genera `stats_per_concentration`
   - El JSON ara guarda: punts (ug_doc, area, residual, y_pred), RMS, stats per conc, model info

2. **`gui/widgets/review_summary_panel.py`**: Passa `regression_data` a `add_calibration()`.
   - Botó "📄 Generar Informe Calibració (PDF)" visible després d'aplicar
   - Scatter miniatura: 7×3 (era 6×2.5), amb recta vigent (taronja) i banda predicció 95%
   - Equació en monospace amb fons blau
   - Comptador retro: "X/Y SEQs seleccionades"
   - Comparació via `format_calibration_comparison_html()` compartit

3. **`gui/widgets/global_calibration_panel.py`**: Botó "📄 Generar Informe PDF" al panell global.

4. **`hpsec_reports.py`**: `generate_calibration_report()` — 5 pàgines PDF:
   - P1: Resum executiu (taula params, equació, stats per concentració)
   - P2: Scatter regressió + residuals (banda predicció 95%)
   - P3: Evolució temporal RF des de KHP_History.json
   - P4: QC Levey-Jennings (desviació % vs recta vigent)
   - P5: Historial calibracions
   - **TOT des de JSON** — NO recalcula regressió

5. **`gui/widgets/analyze_panel/_helpers.py`**: Helpers compartits:
   - `format_calibration_comparison_html()`: taula HTML amb capçalera blava, deltes colorats
   - `compute_prediction_band()`: interval predicció 95% via scipy t-distribution

6. **`gui/widgets/analyze_panel/panel.py`** (Step 3):
   - Comparació usa helper compartit (amb fila equació)
   - Scatter: banda predicció 95%, línies RMS als residuals, etiquetes ppm

**Calibracions antigues** (pre-regression_data) no tindran les pàgines de scatter al PDF.
Es mostra un missatge informatiu i es genera igualment les pàgines 1, 3, 4, 5.

### Revisió calibració KHP (EN CURS)

**Bug crític trobat i fixat — finestra Savitzky-Golay a `find_peak_boundaries()`:**
- `hpsec_core.py` L1112: finestra SG era `n // 20 * 2 + 1` → proporcional al cromatograma (117 pt = 7.9 min)
- Amb finestra massa gran, el suavitzat aplanava el pic i les pendents al punt d'inflexió
  eren massa petites → la projecció tangent donava límits 14x massa amples (27σ vs 4σ esperats)
- **FIX**: finestra SG basada en temps (`sg_target_min = 0.7` min ≈ FWHM típic pic HPLC-SEC)
  → `sg_window = int(0.7 / dt_median)`, amb clamp a [7, n]
- Verificat: amb SG=11pt (0.73 min), projecció tangent dóna 4.1-4.4σ = correcte per gaussiana

**Resultats calibració COLUMN DOC (amb fix SG):**
- 36 entrades OK (de 123 totals), R²=0.977, slope=749, RF mediana=730, CV=16%
- Per concentració: 1ppm RF=724±109, 2ppm RF=726±27, 3ppm RF=828±3, 5ppm RF=749±77
- SEQs 256-274 COLUMN tenien v=100µL al manifest però àrees idèntiques a v=400µL
  → detecció automàtica VOL_SUSPECT: si COLUMN amb v=100 i àrea>400, corregir a v=400

**Calibració BP DOC — PENDENT, alineació temporal en curs:**
- R²=0.019, RF CV=165% — **NO ACCEPTABLE** (amb dades sense alinear)
- **Causa arrel**: el 2-TOC del masterfile és un flux continu de mesures TOC (una cada 4s).
  La Suite assigna files TOC a cada injecció HPLC via un desfase temporal (0-INFO "Net delay").
  Si el desfase és erroni o absent (nan), les files assignades no corresponen al cromatograma
  real → baselines de ~100 ppb (= nivell aigua MQ del TOC), pics desplaçats, àrees incorrectes.

**Delay HPLC↔TOC:**
- El delay (Net delay) és el paràmetre clau per assignar files TOC a cada injecció HPLC.
  Es llegeix del v11 original (full 0-CHECK) i s'aplica al MasterFile (full 0-INFO).
- `hpsec_migrate_master.py` calcula el delay a partir de les hores rellotge HPLC i TOC.
  **IMPORTANT**: aquest càlcul automàtic pot ser erroni (demostrat amb la 156: delay automàtic
  -3.01 vs delay real 7.67 del v11). Sempre verificar amb el v11 original.
- **156_SEQ_BP**: delay corregit de -3.01 a 7.67 min (del v11). Amb delay erroni, les files
  estaven desplaçades -175 rows (~11.7 min) i cada R1 agafava el pic de la injecció anterior.

**Flags de qualitat (khp_reintegrate_doc.py):**
- MULTI_PEAK: CR local (±5 min) < 0.70
- MULTI_PEAK_MILD: CR local 0.70-0.90
- T_RET_ANOMAL: COLUMN fora 18-28 min, BP fora 0-12 min
- VOL_SUSPECT: COLUMN v=100µL amb àrea>400 (probablement v=400µL erroni)
- FALLBACK_MAX: `find_peak_boundaries` ha caigut al fallback threshold

**Script diagnòstic: `khp_reintegrate_doc.py`:**
- Llegeix manifest JSON per baseline i volum (mateixa metodologia que la Suite)
- Extreu DOC del MasterFile 2-TOC amb `extract_doc_from_masterfile()`
- Integra amb `detect_main_peak()` sobre y_net = max(y_raw - baseline, 0)
- Genera CSV (226 entrades) + scatter plots a `REGISTRY/review/`

**Fitxers a REGISTRY/review/:**
- `khp_doc_reintegration.csv`: 226 entrades amb àrea, RF, flags, vol_corrected
- `scatter_doc_clean.png`: Area vs ug_DOC per mode amb recta regressió
- `153_SEQ_diagnostic.png`: Diagnòstic visual pics solapats KHP1/KHP500
- `peak_limits_comparison.png`: Comparació 5 mètodes de límits (tangent, inflexió, ±2σ, ±3σ, 5%)
- `chromatograms/*.png`: 226 cromatogrames individuals

**Regeneració MasterFiles BP:**
- `regenerate_bp_masterfiles.py`: pipeline complet (rawdata → MasterFile → delay → 4-TOC_CALC)
- Dry-run: 45 OK, 5 REVISAR, 3 sense HPLC
- Pendent: usuari verificant delays de les 5 REVISAR (111, 169, 221, 225, 277)
- **111_SEQ_BP és clau** (l'usuari ho marca explícitament)

**Detecció KHP per nom de mostra:**
- SEQs amb concentracions al nom sense "KHP": 111, 113, 114 (KHP pur), 148 (mostra+buff), 225 (HA/FA)
- Solució: convenció `_CAL` al nom de carpeta. Si la SEQ conté "CAL", tota injecció no-exclosa
  (MQ/NaOH/BUFFER/etc.) es tracta com a KHP. Implementat a `_extract_khp_from_masterfile()`.
- SEQs a renombrar per l'usuari: `111→111_CAL`, `113→113_CAL`, `114→114_CAL`
- La 148 i 225 NO són KHP pur (buffer i HA/FA respectivament) → no renombrar.

**Sistemàtica preparació KHP — IMPORTANT:**
- A partir de la **111_SEQ_BP** (inclosa), els KHP es preparen amb **pipetes Pasteur**.
- Les SEQs anteriors a la 111 (072B–109B) tenen sistemàtica desconeguda.
- Pot haver-hi **diferències sistemàtiques** en la preparació entre pre-111 i post-111.
- Considerar separar les rectes de calibració pre/post-111 o verificar si hi ha salt en RF.

**Resultats regressió BP (amb SEQs _CAL):**
- 281 entrades totals (123 COLUMN + 158 BP), 137 OK
- **114_SEQ_BP_CAL: R²=0.9954**, slope=681, intercept=-3.9 → RF_BP=681 (referència!)
  - Test linealitat volum: 5ppm × 6 volums (50-200µL). Resultat perfecte.
  - t_max coherent: 2.4-2.7 min. RF consistent per tots els volums (654-708).
  - RF_BP=681 és ~7% menys que RF_COLUMN=730 — diferència plausible camí hidràulic.
- **113_SEQ_BP_CAL: R²=0.858**, slope=1224, intercept=232
  - L'intercept alt (232) indica àrea de fons significativa a baixa concentració.
  - Àrees inflades per offset: a 0.05ppm, àrea=210 ≈ tot offset, no KHP real.
  - Slope corregit (1224) no és directament comparable, cal model amb intercept.
- **111_SEQ_BP_CAL: PROBLEMÀTICA** — R²=0.025
  - Àrees molt baixes (6-132) per TOTES les conc (incloent 5ppm, que a 114 dóna 335).
  - 16/29 entrades amb MULTI_PEAK flags.
  - Probable causa: delay no prou precís o 4-TOC_CALC no captura el pic complet.
  - Cal revisar: la 111 té 3 blocs de 16 inj (48 total), potser cada bloc necessita
    delay diferent (tèrmica del sistema canvia en 8h de seqüència).
- Totes BP (sense outlier 271): R²=0.31, slope=488, intercept=159
- Post-111 only: R²=0.44, slope=600, intercept=101

**Regressió combinada (millor estimació RF_BP):**
- De la 114 (R²=0.9954): **RF_BP_direct = 681 ± 20** (intercept ≈ 0)
- Coherent amb la tendència de les altres SEQs a concentracions altes (5ppm RF~683)

**Anàlisi integració BP (analyze_integration_bp.py) — COMPLETAT:**
- 6 mètodes comparats: thr1%, thr5%, tangent Agilent, bigauss 3s, bigauss analytic, trapezoid net
- **Tangent (Agilent) confirmat com a millor**: R²=0.978 combinat, 0.999 per 152 sola
- **152_SEQ_BP com a referència primària**: slope=817, intercept=11 (~0), R²=0.9992, n=10
- **156_SEQ_BP exclosa**: intercept=58 (possible contaminació DOC preparació)
- Diferència RF: COLUMN=628 vs BP=817 és efecte d'integració, no del detector
  (el detector TOC és el mateix; calculant àrea efectiva per µg: COLUMN=830, BP=817 = 1.6% diferència)

**Calibration_Reference.json ACTUALITZAT (2026-02-20):**
- `rf_mass_cal.direct.bp`: 915 → **817** (de 152_SEQ_BP tangent)
- `r2.bp`: 0.8213 → **0.9992**
- `n_points.bp`: 7 → **10**
- `intercept.direct.bp`: 0 (mantingut — intercept 152=11 ≈ negligible)

**Fix volums d'injecció (CRÍTIC):**
- `hpsec_migrate_master.py`: volum llegit de col N (Unnamed:13) del v11, NO hardcoded.
  Si no existeix → 0-INFO = "DESCONEGUT" + warning. Detecta volums variables.
- Eliminat BP guard a `hpsec_import.py`: ara l'heurístic index-13 s'aplica a TOTS els modes
- `get_injection_volume()` a `hpsec_calibrate.py`: nou param `manifest_volume` amb prioritat absoluta
- `register_calibration()`: rebutja entrades sense volum (en lloc de suposar 100µL)
- `quantify_sample()` a `hpsec_analyze.py`: warning si volum no ve del manifest
- Propagació `method` a `master_data` per futur ús
- **PENDENT**: els MasterFiles BP existents (generats amb l'antic hardcode BP=100) poden tenir
  volums incorrectes. Cal regenerar els afectats (especialment 107, i qualsevol BP amb v≠100).

### Comparació calibracions BP: 292 vs 152 (2026-02-21)

**292_SEQ_CAL_BP** (referència nova, 6 conc ben distribuïdes):
- slope=647, intercept=2.8, R²=0.9987, n=6 (0.1, 0.25, 0.5, 1, 2, 5 ppm)
- RF_mass molt consistent, intercept ≈ 0

**152_SEQ_BP** (referència antiga):
- slope=812, intercept=14.2, R²=0.9994, n=4 (0.25, 1, 3, 5 ppm)
- RF_mass inconsistent per concentració: 1334 a 0.25ppm vs 834 a 5ppm → suggereix offset de fons

**Comparació directa**: 292 dóna -20.3% menys RF que 152
- A 0.25ppm: 152 àrea=230 vs 292 àrea=174 → 152 inflada per possible offset DOC
- La 292 (6 punts, R²=0.999, bona distribució) és més fiable que la 152 (4 punts, offset)

**Evolució temporal RF:**
- BP: tendència -1.5 RF/SEQ, alta variabilitat (CV ~30%)
- COLUMN: pràcticament estable (tendència ~0/SEQ)

**PENDENT**: Actualitzar `Calibration_Reference.json` BP RF de 817 a ~650 (ref 292)
- L'usuari ha dit "de moment prenem nota, queda pendent d'actualitzar"

### Anàlisi 293_SEQ_CAL COLUMN (2026-02-21)

**Històric COLUMN (pre-293):**
- Global clean (30 entrades, 400µL, 0.25-5ppm): slope=785, intercept=3, R²=0.980
- Recent (>250): slope=751, intercept=40, R²=0.967
- 2ppm only (més estable): RF=797±42

**293_SEQ_CAL COLUMN:**
- 3 entrades (0.1, 0.25, 0.5 ppm a 400µL) — només concentracions baixes
- slope=620, intercept=41.3, R²=0.9982
- **vs referència actual (RF=628, intercept=81): -1.3%** — pràcticament idèntic!
- vs històric global (RF=785): -21.1%
- vs històric recent (RF=751): -17.5%
- **Conclusió**: la referència actual (RF=628+intercept=81) és correcta per COLUMN

### Bugs fixats sessió 2026-02-21

**Concentracions decimals (0.1, 0.25, 0.5 ppm):**
- `get_condition_key()`: `int(conc_ppm)` truncava 0.1→0, 0.25→0, 0.5→0
  → Fix: format decimal amb trailing zero stripping
- 8+ llocs GUI amb `:.0f` o `int(conc)` → tot canviat a `:g`
- Filtres concentració: tolerància absoluta ±1 ppm → relativa 10% (`max(0.01, conc*0.1)`)
- KHP_History.json: netejat entrada antiga amb conc=25.0, fixats 19 condition_keys truncats

**Timeout en KHP:**
- `validate_khp_quality()`: timeout WARNING ara → issues +100 (era: warnings +50)
- Simplificat: INFO=OK, WARNING/CRITICAL=outlier (no cal UI addicional)

**Gràfic històric:**
- Filtrat `qc_history` per concentració i volum abans de passar a `plot_calibration()`

### Refactor GlobalCalibrationPanel — Recta CAL + QC Monitor (2026-02-21)

**Motivació**: El panell barrejava totes les 250+ entrades KHP per fer regressió. Ara separa:
- SEQ_CAL (13 entrades) → Tab "Recta de Calibració" per construir/actualitzar calibració
- Producció (114 entrades) → Tab "Control de Qualitat" amb gràfic Levey-Jennings

**Fitxers modificats:**
- `hpsec_calibrate.py`: + `compute_calibration_fingerprint()` (SHA-256[:16]), + `requantify_analysis_json()` (recalcula ppm sense reprocessar)
- `hpsec_analyze.py`: estampa `calibration_fingerprint` al JSON d'anàlisi
- `hpsec_export.py`: + `patch_excel_calibration()` per patchejar Excels existents
- `gui/widgets/global_calibration_panel.py`: reescriptura completa (2 vistes: CalibrationLineView + QCMonitorView)
- `gui/models/sequence_state.py`: + camp `calibration_fingerprint`, + propietat `is_cal_stale`
- `gui/main_window.py`: connexió senyal `calibration_updated` → dashboard refresh
- `gui/widgets/dashboard_panel.py`: indicador ✔⟳ (taronja) quan calibració obsoleta

**Funcionalitats noves:**
- **CalibrationLineView**: selector SEQ_CAL amb checkboxes, regressió, scatter+residuals, stats per conc, comparació amb vigent, aplicar amb opció retroactiva + requantificació automàtica
- **QCMonitorView**: gràfic Levey-Jennings (desviació % vs recta), línies ±10%/±20%, tendència, indicador EN CONTROL/ATENCIÓ/FORA DE CONTROL
- **requantify_analysis_json()**: modifica NOMÉS ppm/fraccions als JSONs existents des de les àrees (que no canvien). Verificat: RF+10% → ppm -9.1%, àrees intactes
- **calibration_fingerprint**: patró idèntic a config_fingerprint — detecta canvi de calibració al dashboard

**Separació _CAL**: per convenció de nom, `"_CAL" in seq_name.upper()`. 13 entrades de 3 SEQs (111_CAL, 113_CAL, 114_CAL, 292_SEQ_CAL, 293_SEQ_CAL).

### Rename batman → irregular_top + fix integració pics irregulars (2026-02-21)

- Commit `9b12b28`: rename detect_batman→detect_irregular_top a 16 fitxers (168 ocurrències)
- Pre-repair a detect_main_peak: detectar pic irregular → reparar amb paràbola → find_peak_boundaries sobre senyal reparat → integrar sobre senyal original
- Verificat: KHP1 (1ppm) àrea 96.8→304.7, desviació -71%→-8.3%

### Redisseny Wizard — 4 Fases (2026-02-22)

**Implementat en worktree `claude/serene-williamson`, merged a main:**

**Fase 1: Renaming Calibrar → Verificar**
- `process_wizard_panel.py`: TAB_NAMES, tab_names, comments — totes les ocurrències

**Fase 2: Delay diagnostic tool (pas 2 Verificar)**
- `hpsec_delay.py`: backend Net delay (read, estimate impact, update MasterFile)
- `calibrate_panel/panel.py`: secció delay amb indicador shift (colors), slider ±15min,
  spinbox sincronitzat, preview "X files reassignades", botó "Aplicar i Reimportar"
- Cached timestamps per resposta instantània del slider

**Fase 3: Moure regressió SEQ_CAL del pas 2 al pas 3**
- `calibrate_panel/panel.py`: `_detect_seq_cal()` marca `is_seq_cal`, amaga UI normal,
  mostra `_seq_cal_info_group` + delay diagnostic. NO fa regressió (va al pas 3)
- `analyze_panel/panel.py`: secció completa regressió amb taula punts (checkboxes),
  scatter+residuals (matplotlib), RF/intercept/R²/RMS, comparació vigent, recalcular
- NO botó "Aplicar" (va al pas 4)

**Fase 4: Aplicar calibració al pas 4 (Revisar)**
- `review_summary_panel.py`: secció "APLICAR CALIBRACIÓ (SEQ_CAL)" amb:
  - Resum regressió, comparació HTML vigent vs nova, scatter miniatura
  - DateEdit valid_from, checkbox retroactiu, llista SEQs amb checkboxes
  - Botó "Aplicar com a Nova Calibració" → `add_calibration()` + `requantify_analysis_json()`
  - Dashboard refresh automàtic

### Wizard SEQ_CAL — Regressió al wizard (2026-02-21)

**Implementat flux complet per SEQ_CAL al wizard (versió original, ara refactored):**
- Detecció automàtica: `_detect_seq_cal()` (refactored from `_detect_and_run_seq_cal`)
- Regressió moguda de pas 2 a pas 3 (AnalyzePanel)
- Aplicació moguda de pas 2 a pas 4 (ReviewSummaryPanel)
- GlobalCalibrationPanel: consulta-only (sense aplicar/requantificar)

### Redisseny Wizard — Sessió 2026-02-22

**Fase 1: Rename Calibrar → Verificar (COMPLETAT)**
- `process_wizard_panel.py`: TAB_NAMES, tab_names dict
- `dashboard_panel.py`: STAGE_NAMES, columna headers, context menus
- `sequence_state.py`: Phase.CALIBRATE display
- `main_window.py`: comentari
- Commit: `0358c31`

**Fase 2: Delay diagnostic tool (COMPLETAT)**
- `hpsec_delay.py`: NOU — backend per gestió delay HPLC↔TOC
  - `read_current_delay(mf_path)`: llegeix 0-INFO B12
  - `estimate_delay_impact(mf_path, old_delay, new_delay)`: quantes files canvien
  - `update_masterfile_delay(mf_path, net_delay_min)`: actualitza + regenera 4-TOC_CALC + backup
- `gui/widgets/calibrate_panel/panel.py`: secció diagnòstic delay
  - `_build_delay_diagnostic_section()`: UI amb indicador shift, slider, spinbox, impacte, botó
  - `_update_delay_diagnostic(result)`: mostra per BP (sempre) o COLUMN (shift > 2 min)
  - `_on_delay_slider_changed/_on_delay_spin_changed`: sincronitzats bidireccional
  - `_update_delay_impact(new_delay)`: preview en temps real (quantes files canvien)
  - `_delay_apply_and_reimport()`: aplica delay → reimporta → re-verifica
  - Indicador qualitat: verd < 0.5 min, taronja 0.5-2 min, vermell > 2 min
  - Slider: ±15 min, pas 0.1 min
  - Integrat a _on_finished (normal + error path)

**Fase 3: Moure regressió SEQ_CAL al pas 3 — COMPLETAT** (merged)
**Fase 4: Aplicar calibració al pas 4 — COMPLETAT** (merged)

### Sessió 2026-02-22 (continuació) — UIB timeouts + fixes wizard

**Bug: Suite penjada al passar a Verificar (ensure_data_loaded al UI thread):**
- Símptoma: "al reimportar la 288 i passar a verificar cursor ocupat [...] (no respon)"
- Causa: `ensure_data_loaded()` bloquejava el thread principal (carregar MasterFile+CSV+DAD és lent)
- Fix: Mogut `ensure_data_loaded()` dins dels workers (threads):
  - `calibrate_panel/worker.py`: CalibrateWorker.run() crida ensure_data_loaded si data_deferred
  - `analyze_panel/worker.py`: AnalyzeWorker.run() crida ensure_data_loaded si data_deferred
  - `calibrate_panel/panel.py`: eliminat ensure_data_loaded del UI thread (L926-932)
  - `analyze_panel/panel.py`: eliminat ensure_data_loaded del UI thread (L433-440)

**Bug: Preload manifest camps incorrectes (process_wizard_panel.py):**
- `_preload_completed_stages()` creava `imported_data` amb:
  - `manifest.get("method")` → None (hauria de ser `manifest["sequence"]["method"]`)
  - `manifest.get("samples")` → **llista** no dict (crash a `ensure_data_loaded()` que espera `.items()`)
  - `manifest.get("masterfile_path")` → None (hauria de ser `manifest["master_file"]["path"]`)
- Fix: Reescrit per extreure de l'estructura anidada + convertir samples llista→dict
- Afecta a: totes les SEQs al carregar automàticament des del manifest (auto-load)

**UIB timeout estimation (NOU — hpsec_core.py + hpsec_analyze.py):**
- **Context**: El timeout del TOC (recàrrega xeringues Sievers M9e, ~74s cada ~77.2 min)
  afecta tant DOC Direct (gap temporal) com UIB (patró anòmal sense gap temporal).
  UIB mostra un pic espuri (~1.8 min durada, fins +75% sobre baseline) al mateix temps que el timeout Direct.
- **Problema**: No es pot detectar el timeout a UIB per gaps temporals (CSV continu).
  Cal estimar-lo des de DOC Direct o des del model predictiu.
- **Implementació 3 nivells**:
  1. `estimate_timeout_for_uib()` a `hpsec_core.py`: transfereix posicions timeout de DOC Direct a UIB,
     o usa model predictiu (`hpsec_planner.py`) amb T0 i sample_duration
  2. Integrat a `analyze_sample()` a `hpsec_analyze.py`: per cada mostra DUAL, estima UIB timeouts
  3. `_estimate_uib_timeouts_from_sequence()` a `hpsec_analyze.py`: post-processa tota la seqüència
     per extrapolar timeouts a injeccions sense DOC Direct via regressió lineal sobre patró observat
- **Verificació 288_SEQ**: drift consistent -1.4 min/inj (teòric -1.45 per COLUMN 78.65 min)
- **hpsec_planner.py**: mòdul existent (418 línies) amb model complet de predicció timeout, mai usat.
  Constants: TOC_CYCLE_MIN=77.2, TOC_TIMEOUT_SEC=74, SAMPLE_DURATION_CURRENT=78.65
- Zona d'anomalia UIB: t_timeout - 0.2 min a t_timeout + 1.8 min (pre/post marges)

**Investigació 288_SEQ Export3D:**
- Primera importació no reconeixia DAD → reimportació correcta
- Causa: manifest antic sense info DAD; reimportació regenera manifest amb Export3D detectat
- 33 fitxers Export3D correctament detectats al reimportar (dad_source=export3d)

### Canvis sessió 2026-02-21 (continuació)
- **GlobalCalibrationPanel refactor**: 2 vistes (CalibrationLineView + QCMonitorView)
  - `hpsec_calibrate.py`: `compute_calibration_fingerprint()`, `requantify_analysis_json()`
  - `hpsec_export.py`: `patch_excel_calibration()` (openpyxl cell-level patching)
  - `gui/widgets/global_calibration_panel.py`: reescriptura completa (~700 línies)
  - `gui/models/sequence_state.py`: `calibration_fingerprint`, `is_cal_stale`
  - `gui/main_window.py`: `calibration_updated` signal → dashboard refresh
  - `gui/widgets/dashboard_panel.py`: indicador ✔⟳ per SEQs amb calibració obsoleta
  - Commit: `2b43eb0`
- **Fix import re-read MasterFile**: `import_from_manifest(load_data=False)` per auto-load
  - `hpsec_import.py`: param `load_data`, funció `ensure_data_loaded()`
  - `gui/widgets/import_panel/worker.py`: `load_data` param
  - `gui/widgets/import_panel/panel.py`: `_auto_load_from_manifest()` amb `load_data=False`
  - `gui/widgets/analyze_panel/panel.py`: `ensure_data_loaded()` abans d'analitzar
  - `gui/widgets/calibrate_panel/panel.py`: `ensure_data_loaded()` en 3 punts
  - Speedup: 10s → 1ms (factor 10000x) per auto-load SEQs ja importades

### Canvis sessió 2026-02-21 (inici)
- `hpsec_calibrate.py`: fix `get_condition_key()` decimals, fix timeout severity, fix concentration filter tolerance
- `gui/models/sequence_state.py`: `:g` format per concentracions
- `gui/widgets/calibrate_panel/panel.py`: `:g` formats (5 llocs), tolerància relativa (2 llocs), filtre qc_history
- `gui/widgets/analyze_panel/panel.py`: `:g` format KHP display
- `gui/widgets/history_panel.py`: `concs.add(conc)` float, `:g` formats (3 llocs), tolerància relativa
- `gen_cal_analysis.py`: script diagnòstic 4 pàgines PDF (292 vs 152 BP + temporal RF)
- Commits: `faa98f2` (decimal display), `2afdc14` (timeout + history filter)

### Canvis sessió anterior (2026-02-20)
- `Calibration_Reference.json`: BP rf=817, R²=0.999, n=10 (ref: 152_SEQ_BP tangent)
- `hpsec_migrate_master.py`: volum de col N del v11 (no hardcoded), warning si absent
- `hpsec_import.py`: eliminat BP guard volum, warning si cap injecció té volum, propagació method
- `hpsec_calibrate.py`: `get_injection_volume(manifest_volume=)`, `register_calibration()` rebutja vol=None
- `hpsec_analyze.py`: warning si volum no al manifest (heurístic com a fallback)
- `analyze_integration_bp.py`: script comparació 6 mètodes integració BP

### Sessions anteriors (resum)
- Carpetes renombrades: `111→111_CAL`, `113→113_CAL`, `114→114_CAL`
- `regenerate_bp_masterfiles.py`: regeneració MasterFiles + delay + 4-TOC_CALC
- `fix_masterfile_delay.py`: 45/53 SEQs amb delay mesurat aplicat
- `khp_reintegrate_doc.py`: lectura directa MasterFile, mode _CAL
- `hpsec_config.py`, `hpsec_import.py`, `hpsec_migrate_master.py`: pre-margin 1.5 min
- Pipeline 254→DOC: `analizar_khp_data()` reescrit, recalibrate_all_khp.py, calibration_review.py
- validate_khp_quality: 5 nous checks (bigaussian, t_ret, mismatch, no_dad)
- fit_calibration_from_history: mode="ALL", signal="254"
- Dashboard: columna Inj amb detecció importació incompleta
- Derivative integration: find_peak_boundaries amb projecció tangent Agilent
- KHP DAD 254nm: fallback robust des de MasterFile 3-DAD_KHP
- Startup optimization: 24s → <1s (lazy tabs, metadata-only JSON)
- Config panel: 3 tabs, badges impacte, fingerprint SHA-256
