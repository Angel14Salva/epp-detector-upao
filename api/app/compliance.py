"""Reglas de cumplimiento de EPP por persona.

El modelo detecta cajas sueltas (cascos, chalecos, "sin casco", personas...).
Aquí se asigna cada caja de EPP a la persona que la contiene y se decide,
persona por persona, si cumple, incumple o hay que revisarla.

- incumple: se detectó al menos una clase de ausencia (no_helmet, no_gloves...).
- cumple:   lleva todo el EPP exigido (REQUIRED_EPP) y no hay ausencias.
- revisar:  no hay ausencias, pero tampoco se ve todo el EPP exigido
            (puede estar tapado, fuera de cuadro o no detectado).
"""
from typing import Dict, List, Optional

from .config import REQUIRED_EPP
from .labels import ES, MISSING_TO_ITEM, PPE_ITEMS

VERDICT_TEXT = {
    "cumple": "Cumple con el EPP",
    "incumple": "Incumplimiento de EPP",
    "revisar": "Revisar: EPP no visible por completo",
    "sin_personas": "No se detectaron personas",
}


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inside_ratio(box, person):
    """Fracción del área de `box` que cae dentro de `person`."""
    x1, y1 = max(box[0], person[0]), max(box[1], person[1])
    x2, y2 = min(box[2], person[2]), min(box[3], person[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a = _area(box)
    return inter / a if a > 0 else 0.0


def assign_to_persons(boxes: List[Dict], min_inside: float = 0.5) -> List[Dict]:
    """Agrega `person_id` a cada caja que no es persona (o None si no cae en ninguna)."""
    persons = [b for b in boxes if b["cls"] == "Person"]
    for i, p in enumerate(persons):
        p["person_id"] = i
    for b in boxes:
        if b["cls"] == "Person":
            continue
        best: Optional[int] = None
        best_r = min_inside
        for i, p in enumerate(persons):
            r = _inside_ratio(b["xyxy"], p["xyxy"])
            if r >= best_r:
                best, best_r = i, r
        b["person_id"] = best
    return boxes


def evaluate(boxes: List[Dict]) -> Dict:
    boxes = assign_to_persons(boxes)
    persons = []
    for p in (b for b in boxes if b["cls"] == "Person"):
        mine = [b for b in boxes if b.get("person_id") == p["person_id"] and b["cls"] != "Person"]
        worn = sorted({b["cls"] for b in mine if b["cls"] in PPE_ITEMS})
        missing = sorted({MISSING_TO_ITEM[b["cls"]] for b in mine if b["cls"] in MISSING_TO_ITEM})
        # si el modelo ve el EPP puesto, no lo contamos también como ausente
        missing = [m for m in missing if m not in worn]
        not_seen = [r for r in REQUIRED_EPP if r not in worn and r not in missing]
        if missing:
            status = "incumple"
        elif not not_seen:
            status = "cumple"
        else:
            status = "revisar"
        persons.append({
            "id": p["person_id"],
            "xyxy": p["xyxy"],
            "conf": p["conf"],
            "status": status,
            "worn": worn,
            "worn_es": [ES[w] for w in worn],
            "missing": missing,
            "missing_es": [ES[m] for m in missing],
            "not_seen": not_seen,
            "not_seen_es": [ES[n] for n in not_seen],
        })

    statuses = [p["status"] for p in persons]
    if not persons:
        verdict = "sin_personas"
    elif "incumple" in statuses:
        verdict = "incumple"
    elif all(s == "cumple" for s in statuses):
        verdict = "cumple"
    else:
        verdict = "revisar"

    missing_all = sorted({m for p in persons for m in p["missing"]})
    return {
        "ok": verdict == "cumple",
        "verdict": verdict,
        "verdict_text": VERDICT_TEXT[verdict],
        "persons": persons,
        "summary": {
            "personas": len(persons),
            "cumplen": statuses.count("cumple"),
            "incumplen": statuses.count("incumple"),
            "revisar": statuses.count("revisar"),
        },
        "missing": missing_all,
        "missing_es": [ES[m] for m in missing_all],
        "required": REQUIRED_EPP,
    }
