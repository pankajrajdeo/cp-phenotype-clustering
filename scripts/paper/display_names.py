"""Diagnosis names as printed in figures and tables; the Phecode files keep their own spelling."""
REPLACEMENTS = {"Develomental": "Developmental", "Mental retardation": "Intellectual disability", "Orthopaedic": "Orthopedic"}


def display_name(name: str) -> str:
    name = str(name).strip()
    for old, new in REPLACEMENTS.items():
        name = name.replace(old, new)
    return name
