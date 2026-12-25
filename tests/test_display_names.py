"""Printed diagnosis names."""


def test_spelling_is_corrected_inside_longer_labels(load_script):
    names = load_script("scripts/paper/display_names.py")
    assert names.display_name("Develomental delays and disorders *") == "Developmental delays and disorders *"
    assert names.display_name(" Cough ") == "Cough"
