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
