# Revisió DOC · contracte del motor 7

La finestra de la seqüència activa és el punt d'entrada. La primera versió del botó **Revisió DOC** se centra en el tram entre l'anàlisi i la quantificació. Manté les cinc pestanyes i els editors existents. No afegeix cap confirmació per obrir el resum, ni modifica l'estat de revisió en consultar-lo.

## Què calcula cada capa

| Capa | Responsabilitat | Consumidor |
|---|---|---|
| Importació i rellotge | Lectures TOC, màscares de recàrrega, traça neta i correspondència temporal | Diagnòstic, edició, integració |
| hpsec_shape | Evidència local de cim i flancs al TOC Direct cru i contrast entre rèpliques de mostra | Verificar i Analitzar |
| hpsec_warnings | Severitat efectiva, motius de bloqueig i estat de reparació o descart | Motor, assistent, procés per lots |
| hpsec_results i hpsec_khp | Selecció de senyal, control del patró, recta, fraccions i ppm | Revisió, informes i sortides |
| hpsec_review.queue | Llista de decisions i suggeriments derivada de les dades actives, sense Qt ni escriptures | Diàleg de revisió |
| gui/widgets/review_queue | Presentació i navegació per etapa o mostra | Assistent Qt |

## Regles de navegació

- Obrir la cua reconstrueix les tasques. La cua no es desa. El grup de rèpliques i les decisions de quantificació són les fonts de veritat.
- La selecció DOC es consulta amb resolve_signal. Una mostra amb una decisió pendent genera una tasca principal. Una proposta de forma sobre una mostra resolta es presenta com a suggeriment. La rugositat sola no genera cap tasca de forma.
- Una revisió de recta és única per seqüència encara que afecti moltes mostres. Les decisions KHP apunten a Verificar. Una incidència de calibració no s'ha de resoldre a l'editor de cromatogrames.
- Un doble clic o el botó de navegació obre la pestanya corresponent si està disponible. Per a mostres, neteja els filtres i selecciona la fila. Si canvia la seqüència o se substitueix el resultat mentre el diàleg és obert, no s'aplica la navegació anterior.
- La finestra no marca com a revisat, no aprova rectes ni patrons i no autoritza l'exportació. Les comprovacions d'importació, incidències globals, vigència i exportació continuen als seus panells.

## Següent iteració

1. Donar accés permanent a la cua sense tapar la gràfica. Mantenir el context de la mostra quan es canvia d'editor.
2. Enllaçar amb la fila concreta del KHP i la recta candidata. Mostrar adquisició, règim i motiu de la revisió.
3. Afegir una vista prèvia dels canvis d'àrea i ppm de la mostra seleccionada amb indicació clara de qualsevol provisionalitat.
4. Afegir la revisió final abans d'exportar. Contrastar el contingut de la GUI amb HTML i FAIR, les exclusions i la recuperació d'estat després de reobrir.
5. Mesurar temps i clics en seqüències representatives amb una usuària. El comptador de tasques no mesura la càrrega de treball ni la completesa de l'exportació.
