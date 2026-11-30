"""Nombres de clases del dataset Construction-PPE y su traducción al español."""

PPE_ITEMS = ["helmet", "vest", "gloves", "boots", "goggles"]

# Clases extra que trae la versión 2 del dataset (nov. 2026)
OTHER = ["none", "forklift"]

# Clase de ausencia -> EPP al que se refiere
MISSING_TO_ITEM = {
    "no_helmet": "helmet",
    "no_gloves": "gloves",
    "no_boots": "boots",
    "no_goggle": "goggles",
    "no_vest": "vest",  # solo en el dataset v2
}

ES = {
    "helmet": "casco",
    "vest": "chaleco",
    "gloves": "guantes",
    "boots": "botas",
    "goggles": "lentes",
    "Person": "persona",
    "none": "none",
    "no_helmet": "sin casco",
    "no_gloves": "sin guantes",
    "no_boots": "sin botas",
    "no_goggle": "sin lentes",
    "no_vest": "sin chaleco",
    "forklift": "montacargas",
}


def group_of(cls: str) -> str:
    """Grupo visual de una clase: worn | missing | person | other."""
    if cls in PPE_ITEMS:
        return "worn"
    if cls in MISSING_TO_ITEM:
        return "missing"
    if cls == "Person":
        return "person"
    return "other"
