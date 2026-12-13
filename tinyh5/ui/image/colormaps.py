"""The Image tab's colormaps as 256-entry RGBA lookup tables (Milestone 5a contract 4.4.1).

No pyqtgraph and no file read (rule 48, review m10): pyqtgraph's ``colormap.get`` loads CSV
tables from its package on first use (1.3-2.9 ms per map on the UI thread), so the three
tables are embedded here as ``bytes.fromhex`` constants, generated once from pyqtgraph 0.14.0's
``colormap.get(name).getLookupTable(nPts=255)`` (``tests/ui/test_image_colormaps.py`` checks
them against pyqtgraph). Gray is an arithmetic black-to-white ramp.

:func:`lut` gives the table an ``ImageItem`` draws ``uint8`` indices with (Qt's ``Indexed8``
path, rule 49): slot :data:`~tinyh5.core.imaging.NAN_INDEX` (0) is fully transparent, so NaN
and ±Inf pixels show the canvas behind them (7 #6), and slots 1..255 hold the 255 colours, the
lowest level at 1 and the highest at 255 (``imaging.map_to_index``). Tables are built once,
cached and read-only.

* ``"viridis"``, ``"magma"``: pyqtgraph's (matplotlib's) perceptually uniform maps.
* ``"diverging"``: pyqtgraph's ``CET-D1A`` (blue to white to red, 5.1 "Blue–White–Red"),
  centred on 0 by the controller when the levels span 0 (7 #5).
* ``"gray"``: black (index 1) to white (index 255), ``round(255 * k / 254)``.

Thread: any (the tables are immutable).
"""

from __future__ import annotations

import functools
from typing import Final

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.imaging import NAN_INDEX
from tinyh5.ui.image.model import COLORMAP_NAMES, ColormapName

__all__ = ["LUT_SIZE", "TABLE_ENTRIES", "lut", "table_bytes"]

#: Entries of a lookup table (``uint8`` indices).
LUT_SIZE: Final = 256
#: Colours of a map: every slot but :data:`~tinyh5.core.imaging.NAN_INDEX`.
TABLE_ENTRIES: Final = LUT_SIZE - 1

#: pyqtgraph 0.14.0 ``colormap.get('viridis').getLookupTable(nPts=255)``, 255 × RGB.
_VIRIDIS: Final = bytes.fromhex(
    "44015444025645045745055946075a46085c460a5d460b5e470d60470e61471063471164471365481467481668"
    "48176948186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878472979"
    "472a7a472c7a472d7b472e7c462f7d46307e46327e46337f453480453581453781443882443983443a83433b84"
    "433d84423e85423f854240864141864142874044874045883f46883f47883e48893e49893e4a893d4c8a3d4d8a"
    "3c4e8a3c4f8a3b508b3b518b3a528b3a538b39548c39558c38568c38588c37598c375a8c365b8d365c8d355d8d"
    "355e8d345f8d34608d33618d33628d32638d32648e31658e31668e31678e30688e30698e2f6a8e2f6b8e2e6c8e"
    "2e6d8e2e6e8e2d6f8e2d708e2c718e2c718e2c728e2b738e2b748e2a758e2a768e2a778e29788e29798e297a8e"
    "287b8e287c8e277d8e277e8e277f8e26808e26818e26828e25828e25838e25848e24858e24868e23878e23888e"
    "23898d228a8d228b8d228c8d218d8d218e8d218f8d21908c20918c20928c20928c1f938c1f948b1f958b1f968b"
    "1f978b1f988a1f998a1e9a8a1e9b891e9c891e9d891f9e881f9f881fa0881fa1871fa1871fa28620a38620a485"
    "21a58521a68522a78422a88323a98324aa8225ab8225ac8126ad8127ad8028ae7f29af7f2bb07e2cb17d2db27c"
    "2eb37c30b47b31b57a33b67934b67936b77837b87739b9763aba753cbb743ebc733fbc7241bd7143be7045bf6f"
    "47c06e49c16d4bc16c4dc26b4fc36a51c46953c56855c56757c66559c7645bc8635dc8625fc96062ca5f64cb5e"
    "66cb5c68cc5b6bcd5a6dcd586fce5772cf5674d05476d05379d1517bd1507ed24e80d34d83d34b85d44988d548"
    "8ad5468dd6458fd64392d74194d74097d83e9ad83c9cd93b9fd939a1da37a4da36a7db34a9db32acdc30afdc2f"
    "b1dd2db4dd2bb7de29b9de28bcde26bfdf25c1df23c4df21c7e020c9e01fcce11dcfe11cd1e11bd4e21ad7e219"
    "d9e219dce318dee318e1e318e4e418e6e419e9e419ebe51aeee51bf0e51cf3e51df5e61ff7e620fae622fde725"
)
#: pyqtgraph 0.14.0 ``colormap.get('magma').getLookupTable(nPts=255)``, 255 × RGB.
_MAGMA: Final = bytes.fromhex(
    "00000401000501010601010802010902020b02020d03030f03031204041405041606051806051a07061c08071e"
    "0907200a08220b09240c09260d0a290e0b2b100b2d110c2f120d31130d34140e36150e38160f3b180f3d19103f"
    "1a10421c10441d11471e114920114b21114e22115024125325125527115829115a2a115c2c115f2d11612f1163"
    "31106533106734106936106b380f6c390f6e3b0f703d0f713f0f72400f74420f75440f76451077471078491078"
    "4a10794c117a4e117b4f127b51127c52137c54137d56147d57157e59157e5a167e5c167f5d177f5f187f601880"
    "621980641a80651a80671b80681c816a1c816b1d816d1d816e1e81701f81721f81732081752181762181782281"
    "7922827b23827c23827e24828025818125818326818426818627818827818928818b29818c29818e2a81902a81"
    "912b80932b80942c80962c80982d80992d7f9b2e7f9c2e7f9e2f7fa02f7ea1307ea3307ea5317da6317da8327d"
    "aa337cab337cad347bae347bb0357bb2357ab3367ab63679b73779b93778bb3878bc3977be3977bf3a76c13a75"
    "c33b75c43c74c63c73c73d73c93e72cb3e71cc3f71ce4070cf406fd1416fd2426ed4436dd5446cd7456cd8456b"
    "da466adb4769dd4868de4968df4b67e14c66e24d65e34e64e44f64e65163e75262e85362e95561ea5660eb5760"
    "ec595fed5a5eee5c5eef5e5ef05f5df1615df2635cf2645cf3665cf4685cf46a5cf56b5cf66d5cf66f5cf7715c"
    "f7735cf8755cf8775cf9785df97a5df97c5dfa7e5efa805efa825ffb845ffb8660fb8861fc8961fc8b62fc8d63"
    "fc8f64fc9165fd9366fd9567fd9768fd9969fd9a6afd9c6bfe9e6cfea06dfea26efea470fea671fea872fea973"
    "feab75fead76feaf77feb179feb37afeb57bfeb67dfeb87efeba80febc81febe83fec084fec186fec387fec589"
    "fec78bfec98cfecb8efecc8ffece91fed093fed294fed496fed698fed799fdd99bfddb9dfddd9ffddfa0fde1a2"
    "fde2a4fde4a6fde6a8fde8a9fdeaabfcebadfcedaffcefb1fcf1b3fcf3b5fcf5b7fcf6b8fcf8bafcfabcfcfdbf"
)
#: pyqtgraph 0.14.0 ``colormap.get('CET-D1A').getLookupTable(nPts=255)``, 255 × RGB.
_CET_D1A: Final = bytes.fromhex(
    "172972182a75182b78182c7b192d7d192e811a30831a31861a32891b338c1b348f1b35921c36951c38981c399b"
    "1d3a9e1d3ba11d3ca41d3da81e3eab1e3fae1e41b11f42b41f43b72044ba2046bd2147c02248c22349c5244ac8"
    "254cca274dcd294ecf2b50d22d51d42f52d63154d73455d93756db3958dc3c59de3f5bdf425ce0445de1475fe2"
    "4a60e34d62e44f63e55265e65566e75768e85a69e95c6bea5f6ceb616eeb636fec6671ed6872ee6a74ef6d76ef"
    "6f77f07179f1737af2757cf3787df47a7ff57c81f57e82f68084f78285f78487f88689f9888af98a8cfa8d8efa"
    "8f8ffb9191fb9393fc9594fc9796fc9998fc9b9afc9d9bfd9f9dfca19ffca3a0fca6a2fca8a4fcaaa6fcaba8fc"
    "ada9fbafabfbb1adfbb3affbb5b0fbb7b2fab9b4fabbb6fabdb8fabfb9f9c1bbf9c2bdf9c4bff9c6c1f8c8c3f8"
    "c9c4f8cbc6f7cdc8f7cfcaf7d0ccf7d2cef6d4d0f6d5d1f6d7d3f5d9d5f5dbd6f4dcd8f4dedaf3e0dcf3e1ddf2"
    "e3def1e4dff0e6e1efe8e1eee9e2ecebe3ebece3eaeee3e8efe2e5f0e1e3f1e0e1f2dfdff3dedcf4dddaf5dbd7"
    "f6d9d4f7d7d2f7d5cff8d3ccf9d1c9f9cfc6facdc4facbc1fac8befbc6bbfbc4b8fbc2b5fcbfb3fcbdb0fcbaad"
    "fcb8aafcb6a7fcb4a4fdb1a1fdaf9ffdac9cfdaa99fda896fda694fda391fda18efc9e8bfc9c88fc9a86fc9783"
    "fc9580fc927efb907bfb8e78fb8b76fa8872fa8670f9846df9816bf87f69f87c66f77a64f67861f6765ff5745d"
    "f4715bf36f58f26d56f16b54f06852ef6650ed644eec624ceb604aea5e48e95b46e85944e65742e55541e4533e"
    "e2503de14e3be04c39df4937dd4735dc4533db4231da402fd83d2dd73b2cd5382ad43628d33326d13024d02e22"
    "cf2b21cd281fcb251dca221cc81f1ac71c18c51917c31615c11314bf1013bd0c12bb0911b90710b6050fb4030e"
    "b2020eaf010dad010caa000ca8000ba5000ba2000b9f010b9d010a9a010a97020a95020a9202098f03098d0309"
    "8a04088704088504088205078005077d05077a06067806067506057306057007046e07046b0703690703660702"
)

_TABLES: Final[dict[str, bytes]] = {"viridis": _VIRIDIS, "magma": _MAGMA, "diverging": _CET_D1A}


def table_bytes(name: ColormapName) -> bytes | None:
    """The embedded 255 × RGB table of ``name`` (``None`` for the arithmetic gray ramp)."""
    if name not in COLORMAP_NAMES:
        raise ValueError(f"unknown colormap {name!r}")
    return _TABLES.get(name)


def _gray() -> NDArray[np.uint8]:
    k = np.arange(TABLE_ENTRIES, dtype=np.int64)
    ramp = (255 * k + 127) // 254  # round(255 * k / 254): 0 at the bottom, 255 at the top
    return np.repeat(ramp.astype(np.uint8)[:, None], 3, axis=1)


@functools.cache
def lut(name: ColormapName) -> NDArray[np.uint8]:
    """The ``(256, 4)`` RGBA lookup table of colormap ``name``: slot 0 transparent (NaN, ±Inf),
    slots 1..255 opaque colours from the lowest level to the highest. Cached and read-only;
    ``ValueError`` for an unknown name."""
    table = table_bytes(name)
    rgb = (
        _gray() if table is None else np.frombuffer(table, dtype=np.uint8).reshape(TABLE_ENTRIES, 3)
    )
    out = np.zeros((LUT_SIZE, 4), dtype=np.uint8)
    out[NAN_INDEX + 1 :, :3] = rgb
    out[NAN_INDEX + 1 :, 3] = 255
    out.flags.writeable = False
    return out
