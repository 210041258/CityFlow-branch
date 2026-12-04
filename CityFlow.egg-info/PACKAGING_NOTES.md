# CityFlow packaging — what changed and why

The installed CityFlow 0.1 core metadata (the `pip show` / `*.dist-info/METADATA`
output) was sparse:

```
Metadata-Version: 2.4
Name: CityFlow
Version: 0.1
Summary: CityFlow: A Multi-Agent Reinforcement Learning Environment for Large Scale City Traffic Scenario
Author: Huichu Zhang
Author-email: zhc@apex.sjtu.edu.cn
License-File: LICENSE.txt
Dynamic: author
Dynamic: author-email
Dynamic: license-file
Dynamic: summary
```

The upstream `setup.py` declared **no** `license`, `classifiers`, `python_requires`,
`install_requires`, `url`, `keywords` or `long_description` (it was an empty string),
and relied on a custom CMake build for the C++ extension.  Four fields showed up as
`Dynamic` because setuptools was filling them at build time instead of from static
config.

## What this packaging does

| Aspect | Before | After |
| --- | --- | --- |
| Metadata source | `setup.py` only, sparse | `pyproject.toml` `[project]`, fully static |
| `Dynamic` fields | `author`, `author-email`, `summary`, `license-file` (4) | **1** — only the inherent `license-file` remains; `author`, `author-email`, `summary` are now fully static (the real "sparse metadata" smell is gone). `license-file` is benign: the bundled license file set is resolved at build time, so core metadata records it dynamic regardless of a static `license-files` list. |
| License | undeclared (file auto-detected only) | `License-Expression: Apache-2.0` (PEP 639 SPDX expression, verified from `LICENSE.txt`) + `license-files = ["LICENSE.txt"]`; no `License ::` classifier (forbidden under PEP 639 SPDX) |
| Classifiers | none | dev status, audience, OS (Linux/Windows/macOS), Python 3.7–3.11, C++, Scientific/AI topic |
| `Requires-Python` | none | `>=3.7` |
| Project URLs | none | Homepage, Documentation, Source, Issues, Changelog |
| Keywords | none | 7 traffic/MARL keywords |
| Long description | empty | `readme = "README.md"` |
| Optional extras | none | `dev`, `examples`, `docs` |
| Package discovery | implicit | explicit `py-modules = []` (only the compiled extension ships) |
| `setup.py` | carried metadata + `from distutils.version import LooseVersion` | metadata removed; `LooseVersion` replaced with a tuple compare (`distutils` was deleted in Python 3.12, so the old import crashed on modern Python) |

## Files

- `pyproject.toml` — all PEP 621 metadata + `[build-system]` + `[tool.setuptools]`.
- `setup.py` — slimmed to just the CMake extension build (`CMakeExtension` / `CMakeBuild`),
  metadata now sourced from `pyproject.toml`.
- `MANIFEST.in` — ensures the sdist ships the C++ sources (`CMakeLists.txt`,
  `src/`, `include/`, `examples/`) needed to build the extension; adjust the
  `recursive-include` lines to match your actual source tree.

## Notes / things to confirm

- **Python versions**: classifiers list 3.7–3.11.  Trim to the versions you
  actually build the C++ extension against (pybind11 / CMake compatibility).
- **Build tooling**: `[build-system].requires` is `setuptools>=64, wheel`,
  matching the current behaviour (a system CMake + C++17 compiler are still
  required).  For self-contained `pip install` without a system CMake, uncomment
  the `cmake>=3.18` and `ninja` lines in `pyproject.toml`.
- **License**: confirmed Apache-2.0 from `LICENSE.txt` (it is *not* GPL).
  Declared as a PEP 639 SPDX expression (`license = "Apache-2.0"`) plus an
  explicit `license-files = ["LICENSE.txt"]` list, which emits
  `License-Expression: Apache-2.0`.  Requires setuptools >= 77; on older
  setuptools fall back to `license = { text = "Apache-2.0" }`.  Either way
  `Dynamic: license-file` stays (it is inherent to bundling a license file),
  but the license *itself* is now static rather than undeclared.
- The native build itself is unchanged — only the metadata and the
  `distutils` import were fixed.
