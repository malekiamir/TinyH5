# Sources of the committed licence texts

`scripts/ship/licenses.py` copies every file of this folder into the `licenses/` folder of each
installer (`APPIMAGE-RUNTIME.txt`, `LGPL-2.1.txt`, `ICU-LICENSE.txt`, `LIBAEC-LICENSE.txt` and
`linux-system/` only into the Linux AppImage) and adds the licence files of the bundled Python
distributions, Python's `LICENSE.txt`, PyInstaller's `COPYING.txt` and
`THIRD_PARTY_NOTICES.txt`. This folder holds what those do not carry: the GNU
licences of Qt and PySide6, the Qt notices, the licences of hdf5plugin's filters and of the
libraries they embed, Qt's third-party components, the libraries built into the Python runtime,
the AppImage runtime, ICU and libaec, which only the Linux wheels carry (section 8), and the
build container's libraries whose packages list no licence file (section 9).

Third-party texts are copied verbatim, with their copyright notices; the three generated files
quote their inputs verbatim and add only headings and lists. Everything was downloaded on
2026-11-29 into a temporary folder, checked against the published checksums below and deleted
afterwards. Only the members needed were read from the archives (the licence files of section 2,
`qt_attribution.json` and the files it names, `PYTHON.json` and `python/licenses/`).

## 1. Downloads

| Download | SHA-256 | Checked against |
|---|---|---|
| https://www.gnu.org/licenses/lgpl-3.0.txt | `e3a994d82e644b03a792a930f574002658412f62407f5fee083f2555c5f23118` | the committed copy is this file |
| https://www.gnu.org/licenses/gpl-3.0.txt | `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986` | the committed copy is this file |
| https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt | `20e50fe7aae3e56378ebf0417d9de904f55a0e61e4df315333e632a4d3555d95` | the committed copy is this file |
| https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz | `dc4aa9576bf5770d773be9309a060ccf2f0ce2f0031f2b369f566d2662ec2fb3` | `uv.lock` (hdf5plugin 7.1.0 sdist hash) |
| https://download.qt.io/archive/qt/6.9/6.9.3/submodules/qtbase-everywhere-src-6.9.3.tar.xz | `c5a1a2f660356ec081febfa782998ae5ddbc5925117e64f50e4be9cd45b8dc6e` | download.qt.io's SHA-256 (`.mirrorlist` page) and `md5sums.txt` |
| https://download.qt.io/archive/qt/6.9/6.9.3/submodules/qtsvg-everywhere-src-6.9.3.tar.xz | `db76aa3358cbbe6fce7da576ff4669cb9801920188c750d3b12783bbe97026e2` | download.qt.io's SHA-256 (`.mirrorlist` page) and `md5sums.txt` |
| https://download.qt.io/archive/qt/6.9/6.9.3/submodules/qtwayland-everywhere-src-6.9.3.tar.xz | `e413d4bc9263e80a465761debf8cb8317aa6b01e814b20046a05258e6573dadd` | download.qt.io's SHA-256 (`.mirrorlist` page) and `md5sums.txt` |
| https://github.com/astral-sh/python-build-standalone/releases/download/20250902/cpython-3.12.11%2B20250902-aarch64-apple-darwin-pgo%2Blto-full.tar.zst | `61309230605e48add1a49b83e920c3253b8a73c54eb2e4083789923ee5e55ca7` | the release's `SHA256SUMS` |
| https://github.com/astral-sh/python-build-standalone/releases/download/20250902/cpython-3.12.11%2B20250902-x86_64-apple-darwin-pgo%2Blto-full.tar.zst | `811d2b497527ad784c9e657136db83df3b12945ee7c2f11469590e340b79d39d` | the release's `SHA256SUMS` |
| https://github.com/astral-sh/python-build-standalone/releases/download/20250902/cpython-3.12.11%2B20250902-x86_64-unknown-linux-gnu-pgo%2Blto-full.tar.zst | `625d1b739dd7cf889d0cf0aa502e546a1776a3f752420f5d7100b4ec99a94bcb` | the release's `SHA256SUMS` |
| https://github.com/astral-sh/python-build-standalone/releases/download/20250902/cpython-3.12.11%2B20250902-x86_64-pc-windows-msvc-pgo-full.tar.zst | `eb19298fecace187011c270f7b0f50134448eb31047e6ef8ce8a53ab441097fc` | the release's `SHA256SUMS` |
| https://github.com/astral-sh/python-build-standalone/releases/download/20250902/SHA256SUMS | `64237a7c61d6f36ad129ac0fe2444046a73e0a5e854aa9cef04bd76593dd5fea` | the digest GitHub's release API reports |
| https://raw.githubusercontent.com/astral-sh/python-build-standalone/20250902/pythonbuild/downloads.py | `9cc190725ab5f7d775da88b19f90c0862d01ba35298362742e06058b8a28a5d2` | the release tag |
| https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 | `2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d` | the pin `ship.linux.RUNTIME` (contract 4.6.8) and the release API digest |
| https://raw.githubusercontent.com/AppImage/type2-runtime/dd6cebedcbddde9c82f89b011e8e1d40b6e43868/LICENSE | `aa154fc9070614bbe7921f89db11efd1dba7a1f3a41685958110e2230f9c0ca1` | tag 20251108 = commit `dd6cebedcbddde9c82f89b011e8e1d40b6e43868` |
| https://raw.githubusercontent.com/AppImage/type2-runtime/dd6cebedcbddde9c82f89b011e8e1d40b6e43868/scripts/docker/Dockerfile | `e0a4abe81c1918516f7b6b9cdb9fdbb768f57c6fc392767537b45142aba45f74` | the same commit |
| https://raw.githubusercontent.com/AppImage/type2-runtime/dd6cebedcbddde9c82f89b011e8e1d40b6e43868/scripts/common/install-dependencies.sh | `45cf79ad6570c75c1f06bcbb629e4d55fbc5c6b1d44e974bb6037b1c209ed170` | the same commit |
| https://raw.githubusercontent.com/AppImage/type2-runtime/dd6cebedcbddde9c82f89b011e8e1d40b6e43868/src/runtime/Makefile | `71fd92c0e6c7c10ef5a932f5007e4dc61403ed471330e5841782b4233131b053` | the same commit |
| https://raw.githubusercontent.com/AppImage/type2-runtime/dd6cebedcbddde9c82f89b011e8e1d40b6e43868/patches/libfuse/mount.c.diff | `1c7fd9e26717545a476b226b083a9f9d05676c180edbd71a04bbd8a73599dc44` | the same commit |
| https://raw.githubusercontent.com/vasi/squashfuse/0.5.2/LICENSE | `9e909cc8a8ba27b1a649c964cf9eda37de911f3138c2b64e6d2f01703904ac13` | tag 0.5.2 |
| https://raw.githubusercontent.com/facebook/zstd/v1.5.6/LICENSE | `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8` | tag v1.5.6 |
| https://raw.githubusercontent.com/madler/zlib/v1.3.1/LICENSE | `845efc77857d485d91fb3e0b884aaa929368c717ae8186b66fe1ed2495753243` | tag v1.3.1 |
| https://raw.githubusercontent.com/microsoft/mimalloc/v2.1.7/LICENSE | `19c99805e7a44a34b297a75d1edea9985e300066dfc024d5c99d4236d4573b5d` | tag v2.1.7 |
| https://git.musl-libc.org/cgit/musl/plain/COPYRIGHT?h=v1.2.5 | `f9bc4423732350eb0b3f7ed7e91d530298476f8fec0c6c427a1c04ade22655af` | tag v1.2.5 |
| https://raw.githubusercontent.com/unicode-org/icu/release-73-2/icu4c/LICENSE | `f3005e195ff74d8812cc1f182a1c446fab678d70a10e3dada497585befee5416` | tag release-73-2 (the ICU of the PySide6-Essentials 6.9.3 manylinux wheel, section 8) |
| https://raw.githubusercontent.com/Deutsches-Klimarechenzentrum/libaec/v1.1.4/LICENSE.txt | `66924e663d6e156dc45fe5aba993f5dcb131a8a5400b5580d956877c2c77c717` | tag v1.1.4 (the libaec of the h5py 3.16.0 manylinux wheel, section 8) |
| https://gitlab.freedesktop.org/xorg/lib/libxau/-/raw/libXau-1.0.9/COPYING | `56abe29bb1d9806a9e04fa9f80fed2c0f18027594df3f098148d814aef6bddfa` | tag libXau-1.0.9 (the libXau of AlmaLinux 8, the manylinux_2_28 build container; section 9) |
| https://raw.githubusercontent.com/util-linux/util-linux/v2.32.1/libblkid/COPYING | `a2dc3d3adff705e225aee932ec4c2ac29ee45221cf7566e7b837a6d0d1442966` | tag v2.32.1 (the util-linux of AlmaLinux 8's libblkid; section 9) |
| https://raw.githubusercontent.com/util-linux/util-linux/v2.32.1/Documentation/licenses/COPYING.LGPLv2.1 | `dc626520dcd53a22f727af3ee42c770e56c97a64fe3adb063799d8ab032fe551` | tag v2.32.1 (the text libblkid's `COPYING` names; section 9) |
| https://gitlab.freedesktop.org/xorg/lib/libxcb/-/raw/1.13.1/COPYING | `c5ffbfeaa501071ceeb97b7de2c0d703fdaa35de01c0fb6cbac1c28453a3e9fd` | tag 1.13.1 (the libxcb of AlmaLinux 8; section 9) |
| https://raw.githubusercontent.com/xkbcommon/libxkbcommon/xkbcommon-0.9.1/LICENSE | `086caee279449369d41c1157911ec7696e707b93feba7280de757d3c470b2dfb` | tag xkbcommon-0.9.1 (the libxkbcommon-x11 of AlmaLinux 8; section 9) |
| https://raw.githubusercontent.com/lz4/lz4/v1.8.3/lib/LICENSE | `d15d99c8dc6b0ec22174c0e563a95bc40f9363ca7f9d9d793bb5c5a8e8d0af71` | tag v1.8.3 (the lz4-libs of AlmaLinux 8; section 9) |
| https://gitlab.freedesktop.org/xorg/lib/libxcb-keysyms/-/raw/0.4.0/keysyms/keysyms.c | `669bf7579f844223d492f35008905ff1fd7b3fbb71a96ad3b1f5556e7fc1632f` | tag 0.4.0 (the xcb-util-keysyms of AlmaLinux 8; section 9) |

## 2. Files

Each committed file, its SHA-256 (of the file with LF line endings, as committed) and its source.
`tests/packaging/test_packaging_files.py` checks this table against the folder: a changed or new
text needs its row here.

| File | SHA-256 | Source |
|---|---|---|
| `APPIMAGE-RUNTIME.txt` | `0435d71c29db7d510705d6e863ad8a2ed6c4fd7b39af2769a52bfe43a8fbd622` | generated from https://github.com/AppImage/type2-runtime at commit dd6cebedcbddde9c82f89b011e8e1d40b6e43868 (section 6) |
| `GPL-3.0.txt` | `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986` | https://www.gnu.org/licenses/gpl-3.0.txt (unchanged) |
| `ICU-LICENSE.txt` | `f3005e195ff74d8812cc1f182a1c446fab678d70a10e3dada497585befee5416` | https://raw.githubusercontent.com/unicode-org/icu/release-73-2/icu4c/LICENSE (unchanged; section 8) |
| `LGPL-2.1.txt` | `20e50fe7aae3e56378ebf0417d9de904f55a0e61e4df315333e632a4d3555d95` | https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt (unchanged) |
| `LGPL-3.0.txt` | `e3a994d82e644b03a792a930f574002658412f62407f5fee083f2555c5f23118` | https://www.gnu.org/licenses/lgpl-3.0.txt (unchanged) |
| `LGPL-RELINKING.txt` | `186ab243af41c1da797d4273b26b9c541d6a2230e669ff114687c6c1dee9d638` | written for TinyH5 (bundle layout of contract 3.5); sources named in it: https://download.qt.io/archive/qt/6.9/6.9.3/ and https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.9.3-src/ |
| `LIBAEC-LICENSE.txt` | `66924e663d6e156dc45fe5aba993f5dcb131a8a5400b5580d956877c2c77c717` | https://raw.githubusercontent.com/Deutsches-Klimarechenzentrum/libaec/v1.1.4/LICENSE.txt (unchanged; section 8) |
| `PYTHON-RUNTIME.txt` | `3e196e27e51bc3926c6fbdb470dcd56256648772c62fff1bf22490e043e253af` | generated from the four 'full' archives of https://github.com/astral-sh/python-build-standalone/releases/download/20250902/ (section 5) |
| `QT-NOTICE.txt` | `b179a41e55ca308913e10234e213be64d6bee9b1d2bbbf3289a308798659c166` | written for TinyH5 from https://pypi.org/project/PySide6-Essentials/6.9.3/ (licence metadata) and https://download.qt.io/archive/qt/6.9/6.9.3/ |
| `QT-THIRD-PARTY.txt` | `4a6dc8ee6ddf439f63a74531cde86d796655a0384f3265c7d8c13df249630894` | generated from the three archives of https://download.qt.io/archive/qt/6.9/6.9.3/submodules/ (section 4) |
| `hdf5plugin/H5Z-SPERR/LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | hdf5plugin 7.1.0 sdist, `lib/H5Z-SPERR/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/H5Z-ZFP/LICENSE` | `5f6ab1d3a4a647763a8f60082e440353d5f302e4aed4446344e908659f671401` | hdf5plugin 7.1.0 sdist, `lib/H5Z-ZFP/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/HDF5-Blosc2/LICENSE.txt` | `5a3bfa5c2dbc3116e90852fa23b15d35a9dbe991aacc36aef8e9486001455ead` | hdf5plugin 7.1.0 sdist, `lib/HDF5-Blosc2/LICENSE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/HDF5-Blosc2/LICENSES/BLOSC.txt` | `22623131a9b9f6a86a4dc6b9bccbb1d2aeb390df86bca00fc727af24735c2fae` | hdf5plugin 7.1.0 sdist, `lib/HDF5-Blosc2/LICENSES/BLOSC.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/HDF5-Blosc2/LICENSES/H5PY.txt` | `db8da7f50d25cd18d4593b06032d2bd5fc5f0330a3845b9af80ba0b1eb214bc9` | hdf5plugin 7.1.0 sdist, `lib/HDF5-Blosc2/LICENSES/H5PY.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/PyTables/LICENSE.txt` | `4946cf7259e8248fab0cd4579730e9d020df6eb8c6a0f39f971bb2998bf68cec` | hdf5plugin 7.1.0 sdist, `lib/PyTables/LICENSE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/SPERR/LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | hdf5plugin 7.1.0 sdist, `lib/SPERR/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/SZ/copyright-and-BSD-license.txt` | `721455de4cc9df9805dbbb087f183906d8a636da1becdb4d4e26d320f07c9072` | hdf5plugin 7.1.0 sdist, `lib/SZ/copyright-and-BSD-license.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/SZ/hdf5-filter/H5Z-SZ/COPYRIGHT.txt` | `6cccceff20c76a68460fce76c8aba2403630c195f5953a97d971b09eb9363549` | hdf5plugin 7.1.0 sdist, `lib/SZ/hdf5-filter/H5Z-SZ/COPYRIGHT.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/SZ3/copyright-and-BSD-license.txt` | `6b548b68d69c9453901ec130b75cef63952c6575a424b580725200a9dadd3369` | hdf5plugin 7.1.0 sdist, `lib/SZ3/copyright-and-BSD-license.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/SZ3/include/SZ3/utils/inih/LICENSE.txt` | `9ae3b39e83e9158e44b67733baa3bb2d84e80efdcfb14a5820210a42c7abdf7f` | hdf5plugin 7.1.0 sdist, `lib/SZ3/include/SZ3/utils/inih/LICENSE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/SZ3/include/SZ3/utils/ska_hash/LICENSE.txt` | `c9bff75738922193e67fa726fa225535870d2aa1059f91452c411736284ad566` | hdf5plugin 7.1.0 sdist, `lib/SZ3/include/SZ3/utils/ska_hash/LICENSE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/bitshuffle/LICENSE` | `ef357c2061cf67db298f9f1565572ee229ad9263582a9f9d0ebff5094f5d10ac` | hdf5plugin 7.1.0 sdist, `lib/bitshuffle/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/bzip2/LICENSE` | `c6dbbf828498be844a89eaa3b84adbab3199e342eb5cb2ed2f0d4ba7ec0f38a3` | hdf5plugin 7.1.0 sdist, `lib/bzip2/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSE.txt` | `22623131a9b9f6a86a4dc6b9bccbb1d2aeb390df86bca00fc727af24735c2fae` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/BITSHUFFLE.txt` | `ef357c2061cf67db298f9f1565572ee229ad9263582a9f9d0ebff5094f5d10ac` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/BITSHUFFLE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/FASTLZ.txt` | `cf52909e6ed770fe81511ba62d4ebee13185d30a37d0fd7de2b56685e288ab38` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/FASTLZ.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/LZ4.txt` | `fe6dc1f27f68d9dd6b0192e39be1a8f1fbed0fe86e13540f618a7133971b10b3` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/LZ4.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/SNAPPY.txt` | `5221a36a801b981fbdfda7b87db64cff231a3b88223a066c325411b539df796f` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/SNAPPY.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/STDINT.txt` | `f2af03db562e88539f019b1ab0881878ee82d0c80f3bce68c650064652e25d7b` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/STDINT.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/ZLIB-NG.txt` | `f8ad3757bc2ae9f5a6af77e13b37a5721397421ce55ab16e1da49e4629264d2c` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/ZLIB-NG.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/LICENSES/ZLIB.txt` | `845efc77857d485d91fb3e0b884aaa929368c717ae8186b66fe1ed2495753243` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/LICENSES/ZLIB.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc/internal-complibs/zlib-1.3.1/LICENSE` | `845efc77857d485d91fb3e0b884aaa929368c717ae8186b66fe1ed2495753243` | hdf5plugin 7.1.0 sdist, `lib/c-blosc/internal-complibs/zlib-1.3.1/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2-zfp/LICENSE` | `3a5eb0afef5c157575ec0cf4207fa8f1007d88aeb79fc59127c38cfbf1a30e2c` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2-zfp/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2/LICENSE.txt` | `22623131a9b9f6a86a4dc6b9bccbb1d2aeb390df86bca00fc727af24735c2fae` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2/LICENSE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2/LICENSES/BITSHUFFLE.txt` | `ef357c2061cf67db298f9f1565572ee229ad9263582a9f9d0ebff5094f5d10ac` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2/LICENSES/BITSHUFFLE.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2/LICENSES/FASTLZ.txt` | `cf52909e6ed770fe81511ba62d4ebee13185d30a37d0fd7de2b56685e288ab38` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2/LICENSES/FASTLZ.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2/LICENSES/LZ4.txt` | `8b58c446121a109ccf32edc094bba3010a3d85e4ee3702950db55e4d3e87736c` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2/LICENSES/LZ4.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2/LICENSES/ZLIB.txt` | `d3c80be055d94d798eaa786116e84fa0b010bc11420b5d2060d978ea77845436` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2/LICENSES/ZLIB.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/c-blosc2/LICENSES/ZSTD.txt` | `2c1a7fa704df8f3a606f6fc010b8b5aaebf403f3aeec339a12048f1ba7331a0b` | hdf5plugin 7.1.0 sdist, `lib/c-blosc2/LICENSES/ZSTD.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/charls/LICENSE.md` | `529cea259f9248c73d8be5e5df007eada747d9f9a321a66865fed2cea926c4d5` | hdf5plugin 7.1.0 sdist, `lib/charls/LICENSE.md` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/fcidecomp/LICENSE` | `b612466231de819d1a5a35bdc03da75dae4d42207ffbe2220d8ba776e8af26d0` | hdf5plugin 7.1.0 sdist, `lib/fcidecomp/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/h5z-htj2k/LICENSE` | `f3faa37b158fee67f41a87991b5fd280f5cd76499a48ccb69b3277a6f8dfaa40` | hdf5plugin 7.1.0 sdist, `lib/h5z-htj2k/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/h5z-htj2k/vendored/OpenJPH/LICENSE` | `5ddf5177863dfc9ab65fa129d587db651241f00e21ed2427b218bea997591f98` | hdf5plugin 7.1.0 sdist, `lib/h5z-htj2k/vendored/OpenJPH/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5-blosc/LICENSES/BLOSC.txt` | `c0f595aa91237b91dd34500a4aa9b2e0e4f29d2b55ced8b3e47d83d3b3bb59aa` | hdf5plugin 7.1.0 sdist, `lib/hdf5-blosc/LICENSES/BLOSC.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5-blosc/LICENSES/BLOSC_HDF5.txt` | `ebd6b4eba7bdf7e8e64a7aaab761827c91d553740c2d5cc0bccc89381c89671b` | hdf5plugin 7.1.0 sdist, `lib/hdf5-blosc/LICENSES/BLOSC_HDF5.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5-blosc/LICENSES/H5PY.txt` | `db8da7f50d25cd18d4593b06032d2bd5fc5f0330a3845b9af80ba0b1eb214bc9` | hdf5plugin 7.1.0 sdist, `lib/hdf5-blosc/LICENSES/H5PY.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5_plugins/COPYING` | `e8f6edb2096ddb006cb6e6e1e66d285537038bafae72585ee40811e415b15534` | hdf5plugin 7.1.0 sdist, `lib/hdf5_plugins/COPYING` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5_plugins/LZ4/Additional_Legal/LICENSE` | `10bc1b96982db456bf6d8ccd91568f477d160842c80a6fb38db10b29135ca481` | hdf5plugin 7.1.0 sdist, `lib/hdf5_plugins/LZ4/Additional_Legal/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5_plugins/LZ4/Additional_Legal/h5py_Copyrights_and_Licenses.txt` | `eff8f7d97535e1a1dc36d0ab8c0728517670b261cf0013fe9593482798e38871` | hdf5plugin 7.1.0 sdist, `lib/hdf5_plugins/LZ4/Additional_Legal/h5py_Copyrights_and_Licenses.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5_plugins/ZSTD/Additional_Legal/LICENSE` | `b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1` | hdf5plugin 7.1.0 sdist, `lib/hdf5_plugins/ZSTD/Additional_Legal/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/hdf5_plugins/ZSTD/Additional_Legal/PyTables_Copyrights_and_Licenses.txt` | `f3a5014937821af47b5f4cb98f4e279bfab73a518f022254535f691c4746c890` | hdf5plugin 7.1.0 sdist, `lib/hdf5_plugins/ZSTD/Additional_Legal/PyTables_Copyrights_and_Licenses.txt` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/lz4-clib/LICENSE` | `4bc9c403f6b679cc076dee210e0e21c27b4e8f6d3fb43d85364c76657bfaaac5` | hdf5plugin 7.1.0 sdist, `lib/lz4-clib/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/lz4-clib/lib/LICENSE` | `8b58c446121a109ccf32edc094bba3010a3d85e4ee3702950db55e4d3e87736c` | hdf5plugin 7.1.0 sdist, `lib/lz4-clib/lib/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/snappy/COPYING` | `55172044f7e241207117448a4d9d6ba1d0925c8ad66b5d4c08c70adfa9cc3de6` | hdf5plugin 7.1.0 sdist, `lib/snappy/COPYING` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/zfp/LICENSE` | `3a5eb0afef5c157575ec0cf4207fa8f1007d88aeb79fc59127c38cfbf1a30e2c` | hdf5plugin 7.1.0 sdist, `lib/zfp/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `hdf5plugin/zstd/LICENSE` | `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8` | hdf5plugin 7.1.0 sdist, `lib/zstd/LICENSE` (unchanged), https://files.pythonhosted.org/packages/79/80/abb8ca79a3fde2991703d8832f47954363333ee948cbdf32d3337c36edb4/hdf5plugin-7.1.0.tar.gz |
| `linux-system/libXau/COPYING` | `56abe29bb1d9806a9e04fa9f80fed2c0f18027594df3f098148d814aef6bddfa` | https://gitlab.freedesktop.org/xorg/lib/libxau/-/raw/libXau-1.0.9/COPYING (unchanged; section 9) |
| `linux-system/libblkid/COPYING` | `a2dc3d3adff705e225aee932ec4c2ac29ee45221cf7566e7b837a6d0d1442966` | https://raw.githubusercontent.com/util-linux/util-linux/v2.32.1/libblkid/COPYING (unchanged; section 9) |
| `linux-system/libblkid/COPYING.LGPLv2.1` | `dc626520dcd53a22f727af3ee42c770e56c97a64fe3adb063799d8ab032fe551` | https://raw.githubusercontent.com/util-linux/util-linux/v2.32.1/Documentation/licenses/COPYING.LGPLv2.1 (unchanged; section 9) |
| `linux-system/libxcb/COPYING` | `c5ffbfeaa501071ceeb97b7de2c0d703fdaa35de01c0fb6cbac1c28453a3e9fd` | https://gitlab.freedesktop.org/xorg/lib/libxcb/-/raw/1.13.1/COPYING (unchanged; section 9) |
| `linux-system/libxkbcommon-x11/LICENSE` | `086caee279449369d41c1157911ec7696e707b93feba7280de757d3c470b2dfb` | https://raw.githubusercontent.com/xkbcommon/libxkbcommon/xkbcommon-0.9.1/LICENSE (unchanged; section 9) |
| `linux-system/lz4-libs/LICENSE` | `d15d99c8dc6b0ec22174c0e563a95bc40f9363ca7f9d9d793bb5c5a8e8d0af71` | https://raw.githubusercontent.com/lz4/lz4/v1.8.3/lib/LICENSE (unchanged; section 9) |
| `linux-system/xcb-util-keysyms/keysyms.c-notice.txt` | `6727dde206d99ac8241ff47cd65b2f7e6ffa57cf2c7bb9bcb46d8f2b5fc31c18` | https://gitlab.freedesktop.org/xorg/lib/libxcb-keysyms/-/raw/0.4.0/keysyms/keysyms.c, lines 1-29: its licence comment (those lines unchanged; section 9) |

## 3. The GNU licences and the hdf5plugin filter licences

The three GNU texts are gnu.org's plain-text versions, unchanged: `LGPL-3.0.txt` and
`GPL-3.0.txt` for Qt and PySide6 (the LGPL-3.0 builds on the GPL-3.0), `LGPL-2.1.txt` for the
libfuse code in the AppImage runtime. To refresh them, download the URLs of section 1 again.

The `hdf5plugin/` files are the licence files of hdf5plugin 7.1.0's sdist at their paths under
its `lib/` folder (the sdist's hash is the one in `uv.lock`; members were read from the archive
by name, nothing else was extracted). For each of the twelve filter libraries the set is the
plugin wrapper's licence plus the licence of every library compiled into it, as hdf5plugin's
`setup.py` builds them; a trailing `/` means every file of that folder:

| Library | Files under `hdf5plugin/` |
|---|---|
| `libh5bshuf` | `bitshuffle/LICENSE`, `lz4-clib/LICENSE`, `lz4-clib/lib/LICENSE`, `zstd/LICENSE` |
| `libh5blosc` | `hdf5-blosc/LICENSES/`, `c-blosc/LICENSE.txt`, `c-blosc/LICENSES/`, `lz4-clib/LICENSE`, `lz4-clib/lib/LICENSE`, `snappy/COPYING`, `c-blosc/internal-complibs/zlib-1.3.1/LICENSE`, `zstd/LICENSE` |
| `libh5blosc2` | `HDF5-Blosc2/LICENSE.txt`, `HDF5-Blosc2/LICENSES/`, `PyTables/LICENSE.txt`, `c-blosc2/LICENSE.txt`, `c-blosc2/LICENSES/`, `c-blosc2-zfp/LICENSE`, `lz4-clib/LICENSE`, `lz4-clib/lib/LICENSE`, `zfp/LICENSE`, `c-blosc/internal-complibs/zlib-1.3.1/LICENSE`, `zstd/LICENSE` |
| `libh5bzip2` | `PyTables/LICENSE.txt`, `bzip2/LICENSE` |
| `libh5fcidecomp` | `fcidecomp/LICENSE`, `charls/LICENSE.md`, `SPERR/LICENSE` |
| `libh5lz4` | `hdf5_plugins/COPYING`, `hdf5_plugins/LZ4/Additional_Legal/`, `lz4-clib/LICENSE`, `lz4-clib/lib/LICENSE` |
| `libh5sperr` | `H5Z-SPERR/LICENSE`, `SPERR/LICENSE` |
| `libh5sz` | `SZ/copyright-and-BSD-license.txt`, `SZ/hdf5-filter/H5Z-SZ/COPYRIGHT.txt`, `c-blosc/internal-complibs/zlib-1.3.1/LICENSE`, `zstd/LICENSE` |
| `libh5sz3` | `SZ3/copyright-and-BSD-license.txt`, `SZ3/include/SZ3/utils/inih/LICENSE.txt`, `SZ3/include/SZ3/utils/ska_hash/LICENSE.txt`, `zstd/LICENSE`, `SPERR/LICENSE` |
| `libh5zfp` | `H5Z-ZFP/LICENSE`, `zfp/LICENSE` |
| `libh5zstd` | `hdf5_plugins/COPYING`, `hdf5_plugins/ZSTD/Additional_Legal/`, `zstd/LICENSE` |
| `libh5htj2k` | `h5z-htj2k/LICENSE`, `h5z-htj2k/vendored/OpenJPH/LICENSE` |

Differences from the table of the Milestone 6 contract (4.6.5), which follows the "License"
list of hdf5plugin's documentation: in 7.1.0 the LZ4 and Zstandard filters come from the HDF
Group's `hdf5_plugins` repository (`lib/hdf5_plugins/LZ4/src/H5Zlz4.c`,
`lib/hdf5_plugins/ZSTD/src/H5Zzstd.c`), so `LZ4/COPYING`, `LZ4/LICENSE` and
`HDF5Plugin-Zstandard/LICENSE` do not exist in the sdist; their licences are
`hdf5_plugins/COPYING` and the `Additional_Legal/` folders. The Blosc2 filter is built from
`HDF5-Blosc2` (its own licence files added; `PyTables/LICENSE.txt` kept from the contract's
row) with `c-blosc2-zfp`. Also added: the root licences of c-blosc and c-blosc2 (their
`LICENSES/` folders hold only what they embed), `lz4-clib/lib/LICENSE` (the LZ4 library's own
BSD text; `lz4-clib/LICENSE` only explains which licence covers which folder), the H5Z-SZ
wrapper's `COPYRIGHT.txt`, the inih and ska_hash headers compiled into SZ3, and `SPERR/LICENSE`
in the FCIDECOMP and SZ3 rows: their binaries in the 7.1.0 `manylinux_2_28_x86_64` wheel define
46 functions of SPERR's `sperr` namespace (`nm`), which the macOS arm64 wheel's do not.

To refresh them for another hdf5plugin version: download the sdist named in `uv.lock`, check
its hash, read `setup.py` for the sources of each `hdf5plugin.plugins.libh5*` extension, and
copy the licence files of each wrapper and embedded library from `lib/` to the same path here.

## 4. QT-THIRD-PARTY.txt

Generated from every `qt_attribution.json` of the qtbase, qtsvg and qtwayland 6.9.3 source
archives (section 1; Qt 6.9.3 has moved from `official_releases` to `archive` on
download.qt.io) outside folders named `tests`, `examples`, `doc`, `util`, `coin` or `cmake`
(80 components): name, source path, version, licence with its SPDX identifier and copyright,
then each distinct licence text once (52 texts: the `LicenseFile` of each entry, else the
module's `LICENSES/<SPDX id>.txt`). It covers more than the installers contain.

For a Qt update, download the three archives of the new version into an empty folder, check
them against download.qt.io's checksums, save the script below as `qt_third_party.py` in
another folder and run it (Python 3.12, standard library only; it reads the archives as
streams and writes nothing else):

    python3 -I qt_third_party.py QT-THIRD-PARTY.txt qtbase-everywhere-src-<v>.tar.xz \
        qtsvg-everywhere-src-<v>.tar.xz qtwayland-everywhere-src-<v>.tar.xz

Then update the version numbers in the script's header text and in `QT-NOTICE.txt`,
`LGPL-RELINKING.txt` and this file, and the rows of section 2.

```python
"""Write QT-THIRD-PARTY.txt from the qt_attribution.json files of Qt source archives.

Usage: python3 -I qt_third_party.py OUT.txt qtbase-...tar.xz qtsvg-...tar.xz qtwayland-...tar.xz
Reads only qt_attribution.json files outside tests/, examples/, doc/, util/, coin/ and cmake/
folders, the files they name (LicenseFile, LicenseFiles, CopyrightFile) and LICENSES/*.txt.
"""

import hashlib
import html
import json
import posixpath
import sys
import tarfile
from pathlib import Path

EXCLUDED = {"tests", "examples", "doc", "util", "coin", "cmake"}
RULE = "-" * 78
DOUBLE = "=" * 78


def regular_members(archive):
    with tarfile.open(archive, mode="r|xz") as tar:
        for member in tar:
            if member.isreg():
                root, _, rel = member.name.partition("/")
                yield root, rel, tar.extractfile(member).read()


def as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def clean(text):
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def scan(archive):
    attributions = {}
    for root, rel, data in regular_members(archive):
        folders = set(rel.split("/")[:-1])
        if rel.endswith("qt_attribution.json") and not folders & EXCLUDED:
            parsed = json.loads(data.decode("utf-8"), strict=False)
            attributions[rel] = parsed if isinstance(parsed, list) else [parsed]
    wanted = set()
    for rel, entries in attributions.items():
        for entry in entries:
            for key in ("LicenseFile", "LicenseFiles", "CopyrightFile"):
                for name in as_list(entry.get(key)):
                    wanted.add(posixpath.normpath(posixpath.join(posixpath.dirname(rel), name)))
    files = {}
    for root, rel, data in regular_members(archive):
        if rel in wanted or (rel.startswith("LICENSES/") and rel.count("/") == 1):
            files[rel] = data.decode("utf-8")
    missing = wanted - set(files)
    if missing:
        raise SystemExit(f"{archive}: missing files {sorted(missing)}")
    return root, attributions, files


def main(out, archives):
    components = []
    texts = {}  # cleaned text -> (label path, [component names])
    sources = []
    for archive in archives:
        digest = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        root, attributions, files = scan(archive)
        module = root.split("-everywhere-src-")[0]
        sources.append(f"  {Path(archive).name}  sha256 {digest}")
        for rel in sorted(attributions):
            base = posixpath.dirname(rel)
            for entry in attributions[rel]:
                name = html.unescape(entry["Name"].strip())
                spdx = entry["LicenseId"].strip()
                text_paths = [
                    posixpath.normpath(posixpath.join(base, f))
                    for f in as_list(entry.get("LicenseFile")) + as_list(entry.get("LicenseFiles"))
                ]
                if not text_paths:
                    ids = spdx.replace("(", " ").replace(")", " ").split()
                    ids = [i for i in ids if i not in ("AND", "OR", "WITH")]
                    text_paths = [f"LICENSES/{i}.txt" for i in ids]
                copyright_lines = []
                for item in as_list(entry.get("Copyright")):
                    copyright_lines += html.unescape(item).replace("\r\n", "\n").split("\n")
                for cfile in as_list(entry.get("CopyrightFile")):
                    path = posixpath.normpath(posixpath.join(base, cfile))
                    copyright_lines += clean(files[path]).split("\n")
                copyright_lines = [c.strip() for c in copyright_lines if c.strip()]
                labels = []
                for path in text_paths:
                    if path not in files:
                        raise SystemExit(f"{module}: no text for {name}: {path}")
                    key = clean(files[path])
                    if key not in texts:
                        texts[key] = (f"{module}/{path}", [])
                    texts[key][1].append(name)
                    labels.append(texts[key][0])
                components.append(
                    {
                        "module": module,
                        "path": f"{module}/{base}",
                        "name": name,
                        "version": str(entry.get("Version") or "").strip() or "not stated",
                        "licence": html.unescape(entry["License"].strip()),
                        "spdx": spdx,
                        "copyright": copyright_lines or ["not stated"],
                        "texts": labels,
                    }
                )
    numbers = {label: f"T{i}" for i, (label, _) in enumerate(texts.values(), start=1)}
    lines = [
        "Third-party components of Qt 6.9.3 (qtbase, qtsvg, qtwayland)",
        DOUBLE,
        "",
        "The Qt libraries in TinyH5's installers (from the PySide6-Essentials 6.9.3 wheels) contain",
        "code from the third-party components below. This file lists every component that Qt's",
        "own qt_attribution.json files name in the qtbase, qtsvg and qtwayland 6.9.3 sources (outside",
        "their tests, examples, doc, util, coin and cmake folders), with its version, licence, SPDX",
        "identifier, copyright and source path, followed by each distinct licence text once. It is a",
        "superset of what the installers contain: a component used only on another platform or by a",
        "Qt module TinyH5 does not ship is listed too. See also",
        "https://doc.qt.io/qt-6/licenses-used-in-qt.html.",
        "",
        "Generated from:",
        *sources,
        "(https://download.qt.io/archive/qt/6.9/6.9.3/submodules/); packaging/licenses/SOURCES.md",
        "describes how to regenerate this file.",
        "",
    ]
    for c in components:
        lines += [
            RULE,
            f"{c['name']}",
            f"  Source path: {c['path']}",
            f"  Version: {c['version']}",
            f"  Licence: {c['licence']} (SPDX: {c['spdx']})",
        ]
        lines.append(f"  Copyright: {c['copyright'][0]}")
        lines += [f"             {line}" for line in c["copyright"][1:]]
        refs = ", ".join(f"[{numbers[label]}] {label}" for label in c["texts"])
        lines += [f"  Licence text: {refs}", ""]
    lines += [DOUBLE, "Licence texts", DOUBLE, ""]
    for text, (label, users) in texts.items():
        lines += [
            RULE,
            f"[{numbers[label]}] {label}",
            f"Used by: {'; '.join(dict.fromkeys(users))}",
            RULE,
            "",
            text,
            "",
        ]
    Path(out).write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8", newline="\n")
    print(f"{out}: {len(components)} components, {len(texts)} licence texts")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
```

## 5. PYTHON-RUNTIME.txt

The installers' Python is CPython 3.12.11 from python-build-standalone release 20250902 (the
`BUILD` file of the uv-managed interpreter; contract fact PB1). Its "full" archives (section 1)
were streamed through `zstd -dc` and only `python/PYTHON.json` and `python/licenses/` were read:

* `PYTHON.json` → `build_info.extensions` gives, per platform, each extension module, whether it
  is built in or a separate file, the libraries it links (static, system or DLL) and their
  licence files. macOS links bz2, ffi, mpdec, expat, crypto/ssl, lzma, sqlite3 and uuid
  statically and uses the system's edit, ncurses and z; Linux also links edit, ncursesw/panelw,
  z and db (Berkeley DB, `_dbm`) statically; Windows uses `libffi-8.dll`, OpenSSL and
  `sqlite3.dll` as DLLs. `_tkinter` (Tcl/Tk, and X11 on Linux) is a separate module that the
  installers leave out.
* `pythonbuild/downloads.py` at the tag gives each library's version and source archive.
* The licence texts are the files of `python/licenses/` named in the file (from the
  aarch64-apple-darwin archive; the other platforms' copies differ only in line endings).

To refresh it after a Python or python-build-standalone update: read the new build's `BUILD`
file, fetch the same files for that release, and update the versions, platforms and texts.

## 6. APPIMAGE-RUNTIME.txt

The Linux build embeds the type-2 runtime pinned in `ship.linux.RUNTIME` (release 20251108,
tag commit `dd6cebedcbddde9c82f89b011e8e1d40b6e43868`). The list of statically linked libraries comes from that commit's
`scripts/docker/Dockerfile` (Alpine Linux 3.21 packages `zstd-static`, `zlib-static`,
`mimalloc-dev`, musl), `scripts/common/install-dependencies.sh` (libfuse 3.15.0 with
`patches/libfuse/mount.c.diff`, squashfuse 0.5.2, each with its SHA-256) and
`src/runtime/Makefile` (`-lsquashfuse -lsquashfuse_ll -lzstd -lz -lfuse3 -lmimalloc`, `-static`).
The `runtime-x86_64` binary names `3.15.0` (libfuse), `squashfuse 0.5.2`, `1.5.6` (zstd) and
`inflate 1.3.1` (zlib); mimalloc 2.1.7 is the version of Alpine 3.21's `mimalloc2` package.
mimalloc is not named in the runtime's own `LICENSE` file, which lists the other five. The
licence texts are the files of section 1 (libfuse's LGPL-2.1 is `LGPL-2.1.txt`).

To refresh it for another runtime release: read the new tag's build scripts and binary the same
way and update the versions, sources and texts.

## 7. QT-NOTICE.txt and LGPL-RELINKING.txt

Written for TinyH5: which Qt and PySide6 libraries the installers contain and under which
licence (`QT-NOTICE.txt`), and where those libraries are in each installer and how to replace
them, with the versions and source locations (`LGPL-RELINKING.txt`; paths from contract 3.5).
Update both with every Qt or PySide6 version change.

## 8. ICU-LICENSE.txt and LIBAEC-LICENSE.txt (Linux only)

Added by the wave-1 integration check (2026-11-29) after reading the Linux wheels of `uv.lock`
(their zip directories, by HTTP range requests; nothing was kept):

* `pyside6_essentials-6.9.3-cp39-abi3-manylinux_2_28_x86_64.whl` ships `PySide6/Qt/lib/
  libicudata.so.73`, `libicui18n.so.73` and `libicuuc.so.73` (39 MB), which `libQt6Core.so.6`
  needs; `libicuuc.so.73` names its version `73.2`. Qt's `qt_attribution.json` files (section 4)
  do not list this prebuilt ICU. `ICU-LICENSE.txt` is `icu4c/LICENSE` of the `release-73-2` tag:
  the Unicode licence (Unicode-DFS-2016) and the third-party terms of ICU's data and code.
* `h5py-3.16.0-cp312-cp312-manylinux_2_28_x86_64.whl` ships `h5py.libs/libaec-a27cf049.so.0.1.4`
  and `libsz-c6be10dd.so.2.0.1` (libaec, the SZIP filter of its HDF5); h5py's dist-info licences
  do not cover them. The library version `0.1.4` is libaec 1.1.4's (`src/CMakeLists.txt` of the
  tag `v1.1.4`; 1.1.3 builds `0.1.3`, 1.1.5 `0.1.5`). `LIBAEC-LICENSE.txt` is that tag's
  `LICENSE.txt` (BSD-2-Clause).

The macOS and Windows wheels carry neither library. `ship.licenses.LINUX_NATIVES` records both;
`collect()` fails for `linux-x86_64` when an installed wheel holds another version (then fetch
the matching tag's text, update its rows here, `LINUX_NATIVES` and the About dialog).

## 9. linux-system/ (Linux only)

The Linux build takes a few libraries from its container (contract 3.10: the xcb helpers,
libxkbcommon, libdbus-1 ...); `ship.licenses.linux_system_licenses` finds each one's RPM package
and copies the licence files `rpm -qL` lists into the AppImage's `licenses/linux-system/<package>/`.
A package that marks its licence as documentation lists none in the container (its images
install no documentation), so its text is committed here as `linux-system/<package>/<file>` and
copied into the AppImage only; the build fails, naming every such package, when one has neither.

* `libXau/COPYING`: libXau (`libXau.so.6`, which libxcb needs) lists no licence file in
  AlmaLinux 8 (release run 1, 2026-12-09). The text is `COPYING` of the upstream tag
  `libXau-1.0.9`, AlmaLinux 8's version: the X11 licence of The Open Group.
* The other five came to light in release run 2 (2026-12-09), at AlmaLinux 8's versions:
  `libblkid/` (`libblkid.so.1`): util-linux tag `v2.32.1`, `libblkid/COPYING` (LGPL 2.1 or
  later) and the text it names, `Documentation/licenses/COPYING.LGPLv2.1`; `libxcb/COPYING`
  (the eight `libxcb-*.so` extensions): tag `1.13.1`; `libxkbcommon-x11/LICENSE`
  (`libxkbcommon-x11.so.0`): libxkbcommon's `LICENSE` at tag `xkbcommon-0.9.1`;
  `lz4-libs/LICENSE` (`liblz4.so.1`): lz4's library licence `lib/LICENSE` (BSD 2-clause) at
  tag `v1.8.3`; `xcb-util-keysyms/keysyms.c-notice.txt` (`libxcb-keysyms.so.1`): tag `0.4.0`
  has no licence file, so this is the licence comment at the top of `keysyms/keysyms.c`.
