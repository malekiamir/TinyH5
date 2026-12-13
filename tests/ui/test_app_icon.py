"""``tinyh5.ui.theme.app_icon`` (M6 contract 4.5.4 and 8.2): eight sizes, each PNG at its pixel
size, ``QIcon.availableSizes()``, device pixel ratios 1 and 2, and a damaged install."""

from __future__ import annotations

import logging
from importlib.resources import files
from pathlib import Path

import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QIcon, QImage
from PySide6.QtWidgets import QApplication

from tinyh5.ui.theme import app_icon as app_icon_module
from tinyh5.ui.theme.app_icon import APP_ICON_SIZES, app_icon, app_icon_file_name

pytestmark = pytest.mark.gui


def test_eight_sizes() -> None:
    assert APP_ICON_SIZES == (16, 24, 32, 48, 64, 128, 256, 512)
    assert [app_icon_file_name(n) for n in APP_ICON_SIZES] == [
        f"tinyh5-{n}.png" for n in APP_ICON_SIZES
    ]


def test_each_png_has_its_pixel_size(qapp: QApplication) -> None:
    folder = files("tinyh5.resources") / "app"
    for size in APP_ICON_SIZES:
        image = QImage.fromData((folder / f"tinyh5-{size}.png").read_bytes())
        assert not image.isNull(), size
        assert (image.width(), image.height()) == (size, size)
        assert image.hasAlphaChannel(), size
        # The tile's corners are transparent and its centre is opaque.
        assert image.pixelColor(0, 0).alpha() == 0, size
        assert image.pixelColor(size // 2, size // 2).alpha() == 255, size


def test_icon_offers_every_size(qapp: QApplication) -> None:
    icon = app_icon()
    assert not icon.isNull()
    assert sorted(icon.availableSizes(), key=QSize.width) == [QSize(n, n) for n in APP_ICON_SIZES]


@pytest.mark.parametrize(("size", "dpr"), [(16, 1.0), (16, 2.0), (32, 1.0), (32, 2.0)])
def test_icon_pixmap_at_device_pixel_ratio(qapp: QApplication, size: int, dpr: float) -> None:
    pixmap = app_icon().pixmap(QSize(size, size), dpr)
    assert not pixmap.isNull()
    assert pixmap.devicePixelRatio() == dpr
    assert (pixmap.width(), pixmap.height()) == (round(size * dpr), round(size * dpr))


def test_damaged_install_leaves_sizes_out(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = files("tinyh5.resources") / "app"
    for size in (16, 32, 256):
        (tmp_path / f"tinyh5-{size}.png").write_bytes((source / f"tinyh5-{size}.png").read_bytes())
    (tmp_path / "tinyh5-48.png").write_bytes(b"not a png at all")
    monkeypatch.setattr(app_icon_module, "APP_ICON_DIR", tmp_path)
    with caplog.at_level(logging.WARNING, logger="tinyh5.ui"):
        icon = app_icon()
    assert sorted(icon.availableSizes(), key=QSize.width) == [
        QSize(16, 16),
        QSize(32, 32),
        QSize(256, 256),
    ]
    messages = [r.getMessage() for r in caplog.records if r.name == "tinyh5.ui"]
    assert all(r.levelno == logging.WARNING for r in caplog.records if r.name == "tinyh5.ui")
    assert "the application icon tinyh5-48.png is not a readable PNG" in messages
    unreadable = sorted(m.split()[3] for m in messages if "could not be read" in m)
    assert unreadable == sorted(f"tinyh5-{n}.png" for n in (24, 64, 128, 512))
    # An install without any PNG still gives a (null) icon instead of failing.
    monkeypatch.setattr(app_icon_module, "APP_ICON_DIR", tmp_path / "absent")
    assert isinstance(app_icon(), QIcon)
    assert app_icon().availableSizes() == []
