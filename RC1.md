# RC1.1 · Instal·lació reproduïble

HPSEC Suite 3.0.0-rc.1.1 manté el motor analític 7. La branca de prova és `respaldo/rc1.1`. El codi inclou els dos mòduls de revisió de calibracions.

## Instal·lació en una carpeta nova

Amb Python 3.12 a Windows, des del clon net de la branca, obriu PowerShell i executeu

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 -m unittest discover
.\.venv\Scripts\python.exe hpsec_suite_qt.py
```

La primera obertura mostra la cua buida. A Configuració → Sistema indiqueu una carpeta de seqüències, el registre i el llibre de manteniment. Deseu i actualitzeu la cua. Si no indiqueu un registre, s’utilitza REGISTRY de la primera carpeta. Consultar-ne la ruta no crea cap carpeta.

## Actualització sense perdre les rutes

Abans de canviar de versió, conserveu la configuració anterior fora del clon. Treballeu amb còpies de les seqüències i del registre. Des del clon nou es pot executar

```powershell
.\.venv\Scripts\python.exe hpsec_config.py --import-local "C:\copia\hpsec_config.json"
```

L’ordre recupera només les seccions paths i ui. També accepta un hpsec_local.json anterior. Rebutja sobreescriure un fitxer local existent. Comproveu les carpetes abans de processar cap seqüència. Una ruta d’una altra instal·lació pot apuntar a dades de producció.

- `hpsec_config.json` conté els paràmetres compartits de processament.
- `hpsec_local.json` conté les rutes i preferències de la instal·lació. Git l’ignora. Manteniu-ne còpia quan canvieu de carpeta.
- Una instal·lació antiga amb rutes integrades les llegeix fins que es desen explícitament. Llavors se separen els dos documents. Cada fitxer s’actualitza de manera atòmica.
- La bateria de regressió amb dades reals s’executa a part amb `python -X utf8 test_robustesa_audit.py` i HPSEC_TEST_DATA apuntant a una còpia de proves. No forma part de unittest discover.

La validació de la instal·lació comprova la distribució. La migració de decisions antigues i la validació científica de calibracions continuen pendents.

---

# HPSEC Suite 3.0.0-rc.1

Candidata per a la prova pilot. Motor d’anàlisi 7. La numeració diferencia el flux de cinc passos de les versions 2.x.

## Posada en marxa

Des de la carpeta de la còpia, amb les dependències de requirements.txt instal·lades, executeu `python hpsec_suite_qt.py`. A Configuració, indiqueu les carpetes de seqüències, el registre i el llibre de manteniment. El paquet de codi no incorpora la configuració local del laboratori. Per al pilot utilitzeu còpies de les seqüències i del registre.

## Traçabilitat

L’HTML identifica les versions d’Importar, Verificar, anàlisi, motor, Quantificar i generació del document. El registre del lliurament i informe.json del paquet de dades també les conserven. Reobrir o regenerar un informe antic no converteix la seva anàlisi en una anàlisi de la RC1. Un guió indica que no consta la versió o que l’etapa no és aplicable. La revisió de dades identifica la instantània de la seqüència. El codi publicat s’identifica pel commit de la branca respaldo/rc1.

## Lectura dels resultats

Els resums de senyal TOC i IC i el cursor DOC mostren ppb enters. Els resultats principals de DOC mostren dues xifres decimals en ppm. Les àrees conserven decimals. El signe de desigualtat protegeix valors petits de l’arrodoniment a zero i no indica un límit de detecció. La precisió de lectura no modifica els càlculs ni els criteris analítics. El detall de diagnòstic pot conservar més xifres. Un informe complet pot incloure ppm provisionals.

## Verificacions

La bateria de 158 proves s’executa amb `python -X utf8 -m unittest discover`. S’han recorregut els cinc passos amb dades BP, COLUMN i de calibració. En el pilot cal confirmar la llegibilitat amb l’escala del monitor de laboratori i valorar els temps d’obertura de Verificar i de l’històric. Les simulacions de proves no autoritzen cap recta de producció.
