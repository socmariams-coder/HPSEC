"""Incidències i decisions explícites sobre la resposta analítica."""
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

import hpsec_calibrate as hc
from hpsec_config import get_config


def labels():
    return get_config().config["analytical_incidents"]


def _reference():
    ref = hc.load_calibration_reference()
    if ref is None:
        raise OSError("No s'ha pogut llegir el registre de calibracions")
    return ref


def history():
    return _reference().get("incidents", [])


def holds(ref, sequence):
    return [i for i in ref.get("incidents", [])
            if i["sequence"].casefold() == sequence.casefold()
            and i["status"] in ("observed", "suspected") and i["impact"] == "hold"]


def _commit(ref, item, note):
    item["history"].append(dict(timestamp=datetime.now().isoformat(), note=note,
                                status=item["status"], origin=item["origin"], persistence=item["persistence"], impact=item["impact"]))
    if not hc.save_calibration_reference(ref):
        raise OSError("No s'ha desat la decisió")
    return item


def register(sequence, day, observation, origin="unknown", status="observed", impact="note", persistence="unknown"):
    sequence = sequence.strip()
    if not sequence or Path(sequence).name != sequence or not observation.strip():
        raise ValueError("Indica la seqüència i l'observació")
    if status not in ("observed", "suspected") or origin not in labels()["origin"] or impact not in labels()["impact"]:
        raise ValueError("Classificació no vàlida")
    if persistence not in labels()["persistence"]:
        raise ValueError("Persistència no vàlida")
    ref = _reference()
    item = dict(id=uuid4().hex, sequence=sequence, date=date.fromisoformat(day).isoformat(),
                observation=observation.strip(), origin=origin, status=status, impact=impact, persistence=persistence, history=[])
    ref.setdefault("incidents", []).append(item)
    return _commit(ref, item, observation.strip())


def resolve(previous, status, reason, boundary=None, *, impact=None, origin=None, persistence=None):
    ref = _reference()
    item = next((x for x in ref.get("incidents", []) if x["id"] == previous["id"]), None)
    if not item or item != previous or item["status"] not in ("observed", "suspected"):
        raise ValueError("La incidència ha canviat o ja està tancada. Torna a obrir el registre.")
    if not reason.strip() or status not in labels()["status"]:
        raise ValueError("Cal justificar la decisió")
    if persistence is not None:
        if persistence not in labels()["persistence"]:
            raise ValueError("Persistència no vàlida")
        item["persistence"] = persistence
    if origin is not None:
        if origin not in labels()["origin"]:
            raise ValueError("Origen no vàlid")
        item["origin"] = origin
    if impact is not None:
        if impact not in labels()["impact"]:
            raise ValueError("Impacte no vàlid")
        item["impact"] = impact
    if status == "confirmed":
        if not boundary:
            raise ValueError("Indica el primer dia del nou règim")
        key = hc.insert_response_regime(ref, boundary, reason.strip(), "incident", item["sequence"])
        item.update(regime_id=key, boundary=boundary)
    item["status"] = status
    return _commit(ref, item, reason.strip())
