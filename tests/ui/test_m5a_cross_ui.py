"""Milestone 5a gate cross tests on the UI side (contract 9, "Gate duties").

After wave 1, (e): ``Settings.dataset_tab`` (W1-D) gained ``"image"`` while the center's tab
bar and stack keep Data, Plot and Summary until wave 3 (W3-D) adds the Image tab. Every tab the
center offers is a ``DatasetTab`` that round-trips through the settings, ``"image"`` round-trips
too, and the center keeps refusing a name it does not know (the center tests' ``"graph"``)."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
from pytestqt.qtbot import QtBot

from tinyh5.services.settings import DEFAULT_DATASET_TAB, DatasetTab, Settings
from tinyh5.ui.center.tabs import TAB_TEXTS, CenterTabs

pytestmark = pytest.mark.gui


def test_center_tabs_are_settings_that_round_trip(qtbot: QtBot, tmp_path: Path) -> None:
    bar = CenterTabs()
    qtbot.addWidget(bar)
    bar.set_image_available(True)  # W3-D: the Image tab is offered for image datasets only
    offered = [bar.tabData(i) for i in range(bar.count())]
    allowed = get_args(DatasetTab)
    assert "image" in allowed
    assert set(offered) <= set(allowed)
    assert set(TAB_TEXTS) == set(offered)
    settings = Settings(tmp_path / "settings.ini")
    assert settings.dataset_tab() == DEFAULT_DATASET_TAB == "data"
    for tab in allowed:
        settings.set_dataset_tab(tab)
        assert settings.dataset_tab() == tab
    for tab in offered:
        bar.set_tab(tab)
        assert bar.tab() == tab
    with pytest.raises(ValueError, match="unknown dataset tab"):
        bar.set_tab("graph")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dataset tab"):
        settings.set_dataset_tab("graph")  # type: ignore[arg-type]
    assert settings.dataset_tab() == allowed[-1]
