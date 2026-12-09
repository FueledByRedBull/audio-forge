# AudioForge third-party notices

AudioForge's original source remains under the MIT license in `LICENSE`.
This source checkout uses PySide6 and the Qt modules permitted under LGPLv3,
with complete component terms retained in `QtForPython-6.11.1-NOTICES.txt`.
Dependency copyright, attribution, and applicable license terms remain in force.
The notice collection includes alternative upstream licenses and source
components that may not be present in a particular bundle; the generated
inventory identifies the bundled components.

Earlier releases containing PyQt6 remain distributed under GNU GPL version 3;
see their original notices and `GPL-3.0.txt`. This migration does not change
the terms of those previously published packages. `GPL-3.0.txt` is also the
GPLv3 text that the LGPLv3 Qt components incorporate by reference, which is why
every bundle carries it. For the current bindings,
see [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html).

Each build collects versioned component identities and license texts under
`licenses/dependencies/` in the bundle. Its `inventory.json` distinguishes the
locked Python runtime and Windows Rust build graph; the latter can include
build-only dependencies. It records native/model provenance separately. Retain
the wheel `.dist-info` notices and this inventory when redistributing.

| Component | Applicable notices |
|---|---|
| CPython runtime and standard library | PSF license and bundled third-party notices |
| PySide6-Essentials, PySide6-Addons and shiboken6 | LGPLv3 and included third-party notices in `QtForPython-6.11.1-NOTICES.txt` |
| Bundled Qt6 modules and plugins | LGPLv3 and included third-party notices in the same collection; no GPL-only module is selected |
| NumPy, including its BLAS/native payloads | Its complete retained wheel license collection |
| Portions derived from SciPy | BSD-3-Clause; the notice is reproduced below and in `eq_fit.py` |
| pywin32 | PSF license |
| jeepney (Linux) | MIT license |
| PyInstaller bootloader | GPLv2 with the upstream bootloader exception; retained upstream license |
| Rust dependencies | Per-component Cargo license declarations and retained notice files |

The following separately licensed runtime components and model assets are also
included:

| Bundled files | Project | License notice | Source |
|---|---|---|---|
| `df.dll`, `DeepFilterNet3_ll_onnx.tar.gz`, `DeepFilterNet3_onnx.tar.gz` | DeepFilterNet | `DeepFilterNet-LICENSE.txt` (MIT option) | https://github.com/Rikorose/DeepFilterNet |
| `silero_vad.onnx` | Silero VAD | `Silero-VAD-LICENSE.txt` | https://github.com/snakers4/silero-vad |
| `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | ONNX Runtime 1.23.2 CPU package | `ONNXRuntime-LICENSE.txt` and complete `ONNXRuntime-ThirdPartyNotices.txt` | https://github.com/microsoft/onnxruntime/commit/a83fc4d58cb48eb68890dd689f94f28288cf2278 |
| `libssl.so.3`, `libcrypto.so.3` (Linux only) | OpenSSL 3.x from the Linux build host, used by Python's `ssl` module for HTTPS update checks; the Windows builds use Schannel and ship no OpenSSL | Apache-2.0, `licenses/system/libssl3t64/copyright` | https://www.openssl.org/ |
| `numpy.libs/libgfortran-*.so.5.0.0`, `numpy.libs/libquadmath-*.so.0.0.0` and their copies in `_internal/` (Linux only) | GCC 8.5.0 runtime libraries from AlmaLinux 8 (`gcc-8.5.0-28.el8_10.alma.1`), shipped in NumPy's Linux wheel with OpenBLAS | GPL-3.0-or-later with the GCC Runtime Library Exception 3.1 (libgfortran) and LGPL-2.1-or-later (libquadmath); the notices are in NumPy's retained wheel `LICENSE.txt` | `gcc-8.5.0-28.el8_10.alma.1.src.rpm`; see "Corresponding source" |
| Runtime executable at the start of the AppImage (AppImage only) | AppImage type2-runtime 20251108 | MIT, `LICENSE` in the source archive | https://github.com/AppImage/type2-runtime/tree/20251108 |
| Linked statically into that runtime (AppImage only) | libfuse 3.15.0 | LGPL-2.1-only, `LICENSE` and `LGPL2.txt` | https://github.com/libfuse/libfuse/releases/tag/fuse-3.15.0 |
| Same | squashfuse 0.5.2 | BSD-2-Clause, `LICENSE` | https://github.com/vasi/squashfuse/tree/0.5.2 |
| Same | zstd 1.5.6 | BSD-3-Clause or GPL-2.0-only, `LICENSE` and `COPYING` | https://github.com/facebook/zstd/releases/tag/v1.5.6 |
| Same | zlib 1.3.1 | Zlib, `LICENSE` | https://github.com/madler/zlib/releases/tag/v1.3.1 |
| Same | mimalloc 2.1.7 | MIT, `LICENSE` | https://github.com/microsoft/mimalloc/releases/tag/v2.1.7 |
| Same | musl libc 1.2.5, with four Alpine patches | MIT, `COPYRIGHT` | https://musl.libc.org/releases/ |

AudioForge's own license is included as `LICENSE`.

The AppImage runtime and the libraries linked into it apply only if an AppImage
is built locally with `linux_package.py --appimagetool`; the default release
tarball and Windows builds do not ship them. libfuse is licensed under the
LGPL-2.1; its upstream source is at
`https://github.com/libfuse/libfuse/releases/tag/fuse-3.15.0` and the
type2-runtime build recipe is at
`https://github.com/AppImage/type2-runtime/tree/20251108`. appimagetool 1.9.1
packs an AppImage at build time and is not shipped in it.

The release uses the official CPU-only ONNX Runtime package pinned by SHA-256 in
`release-assets.json` and does not ship DirectML. Its complete upstream notice file
is retained beside the MIT license in the bundle, and the `.lib` import library is
a build-time input only (not shipped in portable payloads).

The packaged Python and Qt distributions may carry Microsoft Visual C++ runtime
DLLs. When those files are present in the bundle, retain the Microsoft Visual C++
redistribution terms supplied by the originating runtime; they are not covered
by AudioForge's MIT license. Windows system UCRT files are treated as operating
system components and are not claimed as project source.

The Linux bundle takes the audio, D-Bus, graphics, display and font libraries
and the C++ runtime from the user's system. The few other libraries it copies
from the build host (zlib, zstd, brotli and other compression libraries,
libffi, OpenSSL, and the libxcb libraries of Qt's xcb plugin) are under
permissive licenses; their copyright files are in `licenses/system/`.

## Replacing the LGPL libraries

AudioForge loads Qt, Qt for Python and, on Linux, libquadmath dynamically and
does not prohibit modification or reverse engineering for debugging
modifications to those libraries. Close AudioForge and test modified libraries
in a separate copy of the application; keep the original copy for recovery.

Windows portable folder: copy the complete `AudioForge` folder. In the copy,
replace the applicable `Qt6*.dll` files in `_internal/PySide6/` and their
matching plugins under `_internal/PySide6/plugins/`. Use a compatible Windows
x64 Qt build with the same module configuration and ABI, and keep a matching
set of libraries and plugins. A different Python binding ABI requires
rebuilding PySide6 and shiboken6 (`pyside6.abi3.dll` in `_internal/PySide6/`
and `shiboken6.abi3.dll` in `_internal/shiboken6/`) rather than replacing the
Qt DLLs alone. Run `AudioForge.exe --smoke-test` in the copy, then test normal
startup and the features the modified libraries affect.

Windows MSI install: the installer puts the same portable layout in
`%LOCALAPPDATA%\AudioForge`. Copy that folder elsewhere and follow the portable
steps in the copy, so an installer repair or upgrade does not overwrite your
changes.

Linux tarball: copy the extracted `AudioForge` directory. In the copy, replace
the `libQt6*.so.6` files in `_internal/PySide6/Qt/lib/` and the copies directly
in `_internal/`, and their plugins under `_internal/PySide6/Qt/plugins/`, with
a compatible x86_64 Qt build of the same version. The Qt for Python libraries
are `libpyside6*.abi3.so.6.11` and `libshiboken6.abi3.so.6.11` in
`_internal/PySide6/`, `_internal/shiboken6/` and `_internal/`. libquadmath is
`_internal/numpy.libs/libquadmath-*.so.0.0.0` with a copy in `_internal/`;
replace both with a compatible x86_64 build under the same file name. Then run
`AudioForge --smoke-test` in the copy.

## Portions derived from SciPy

SciPy is not bundled. The Auto-EQ least-squares solver in
`python/mic_eq/analysis/auto_eq_parts/eq_fit.py` is a NumPy port of SciPy's
trust-region reflective algorithm (`scipy.optimize.least_squares`). SciPy is
distributed under this license:

```text
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Bench test fixtures

The speech and noise recordings in `python/tests/fixtures/bench/` are test
inputs for `python/tools/bench_report.py`. They are not part of the application
bundle.

| Files | Work | Authors | License |
|---|---|---|---|
| `take-*.wav`, `noise-*.wav` | Valentini-Botinhao, Cassia (2017), "Noisy speech database for training speech enhancement algorithms and TTS models", University of Edinburgh, School of Informatics, Centre for Speech Technology Research (CSTR), https://doi.org/10.7488/ds/2117. Speech is from the CSTR VCTK Corpus (https://doi.org/10.7488/ds/1994); noise is from DEMAND | Cassia Valentini-Botinhao; DEMAND: Joachim Thiemann, Nobutaka Ito and Emmanuel Vincent (https://doi.org/10.5281/zenodo.1227121) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) |

Changes: the takes are excerpts of clean test-set utterances of speakers p232
and p257, trimmed, faded at their edges and concatenated with silent gaps. Each
`noise-*.wav` is the noisy recording minus the clean recording of one test
utterance, unscaled. `manifest.json` lists the source archive members and the
SHA-256 of every file. The mixes are generated from these files at run time and
are not stored.

The DEMAND record lists CC BY 4.0 under its rights and CC BY-SA 3.0 in its
description. The two `noise-*.wav` files are therefore also offered under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/legalcode).

## Corresponding source

The source archives of the copyleft components, Qt for Python 6.11.1, the Qt
6.11.1 modules it ships and, for the Linux bundle, the GCC runtimes, are hosted
on this project's GitHub release `third-party-sources-2026-12`:
https://github.com/FueledByRedBull/audio-forge/releases/tag/third-party-sources-2026-12

Each AudioForge GitHub Release attaches `CORRESPONDING-SOURCE.json`, which lists
every hosted file with its URL, its upstream URL and its SHA-256 digest,
together with the AudioForge release tag, the build instructions
(`RELEASING.md`), and the DeepFilterNet upstream commit, archive SHA-256 and
patch and build recipes (`build-support/deepfilter/provenance.json`,
`build_deepfilter.ps1`, `python/tools/build_deepfilter.py`, `build_linux.sh`).
Before publication, `python/tools/license_inventory.py --verify-source-hashes`
downloads each hosted file and checks it against that digest.

`release-assets.json` records the SHA-256-verified upstream model blobs and exact
CPU ONNX Runtime archive.
