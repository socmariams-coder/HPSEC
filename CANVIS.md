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
