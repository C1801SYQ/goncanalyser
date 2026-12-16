from dataclasses import fields

import pytest
from PyQt6.QtWidgets import QGroupBox

from core.settings import Settings
from ui.controls import TABS


@pytest.mark.parametrize("factory", TABS)
def test_groups_are_siblings(qapp, factory):
    tab = factory()
    name = factory.__name__
    for box in tab.findChildren(QGroupBox):
        parent = box.parentWidget()
        assert not isinstance(parent, QGroupBox), (
            f"{name}: '{box.title()}' is nested inside '{parent.title()}'"
        )


@pytest.mark.parametrize("factory", TABS)
def test_restore_round_trip(qapp, factory):
    tab = factory()
    name = factory.__name__
    before = tab.values()
    tab.restore(before)
    assert tab.values() == before, f"{name}: values()/restore() are not inverses"


def test_tabs_cover_settings_fields(qapp):
    known = {f.name for f in fields(Settings)}
    declared: set[str] = set()

    for factory in TABS:
        tab = factory()
        name = factory.__name__
        unknown = set(tab.values()) - known
        assert not unknown, f"{name} declares fields Settings has no room for: {unknown}"
        declared |= set(tab.values())
    orphans = known - declared - {"view"}
    assert not orphans, f"Settings fields no tab exposes: {orphans}"
