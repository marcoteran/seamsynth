# SeamSynth 1.0.0

SeamSynth is a synthetic pedestrian sensor simulator for indoor and outdoor localization
engineering. Release 1.0.0 keeps the identifier `thesisim` for the Python distribution, import
package, command-line program, file paths and serialized records. No distribution, import package
or command named `seamsynth` exists.

All outputs are synthetic. The software has not been validated against measurements and reports
no field positioning accuracy.

## Quick start

Python 3.13 and Git are required. Python 3.14 is optional and does not support the `gui` extra.

```text
git clone --branch v1.0.0 https://github.com/marcoteran/seamsynth
cd seamsynth
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
python -m pip install -e .
thesisim --version
thesisim world validate
thesisim sensors generate --default-suite --run-id demo --output-root data/thesisim/demo
```

The last command writes a small bundle of synthetic sensor logs. See `thesisim --help` and
`thesisim sensors generate --help` for the other commands and options.

### From the archived ZIP

Commands that write bundles record a Git commit, so they need a Git repository. Unpack the ZIP
outside any other repository and, in its folder, run the following before the installation step:

```text
git init
git add -A
git commit -m "SeamSynth 1.0.0"
```

Bundles then record that local commit, not the release commit.

### Optional extras and tests

Install an extra with, for example, `python -m pip install -e ".[gui]"`. The extras are `gui`
(desktop application, started with `thesisim gui`), `video` (video export), `onnx` and `torch`
(external model readers) and `sim-fgo` (GTSAM adapter, Linux).

```text
python -m pip install -e ".[video]" -r ci/requirements-test.txt
python -m pytest 04_codebase/tests/thesisim --ignore-glob="*test_gui*"
```

## Scope of this archive

- This repository is an export of the simulator and of the shared `thesisloc` modules it needs.
  It excludes manuscripts, user documentation, datasets, run outputs and evidence records. Some
  links in the desktop application and the `magnetic compare` command need files that are not
  included.
- The packaging file of this public release is stricter than that of source commit 3a84c3a, which
  declares Python 3.10 or later and leaves NumPy and SciPy unpinned. Here the package requires
  Python 3.13 or 3.14 and pins its dependencies. The simulator source is unchanged.
- Import contracts restrict which modules may read ground truth. The restriction is not complete:
  in the default pipeline, labeled dummy models still supply truth-derived position fixes. Two
  contracts are checked here (`importlinter.toml`); a third concerns code outside this archive.
- Docstrings, comments and reports keep internal labels of the doctoral project in which the
  software was written (for example E0 to E4, ADR, REQ, EXP, HYP, RES, decision codes and file
  paths). Those records are not distributed. E0 marks engineering output, not scientific evidence.
- Do not install this distribution beside another distribution that provides `thesisloc`.

## Bundles and checkout provenance

Run the commands that write bundles from the root of a clean checkout with an editable install,
and confirm that `thesisim` and `thesisloc` are imported from its `04_codebase/src` tree. A bundle
takes the Git commit, the dirty status and the source-file hashes from the checkout found through
the working directory. Running an installed wheel inside an unrelated Git checkout can record the
wrong source and is not supported for bundles. `EXPORT_INVENTORY.txt` lists the source commit and
the SHA-256 of every exported file.

## License

The MIT license applies to all files in this repository. Numeric values taken from cited
standards and publications remain attributed to their sources. Dependencies are installed
separately under their own licenses.

## How to cite

If you use SeamSynth, cite the archived release:

> Terán De La Hoz, M. T. (2026). *SeamSynth: synthetic pedestrian simulator for indoor and
> outdoor localization engineering* (Version 1.0.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25495696

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25495696.svg)](https://doi.org/10.5281/zenodo.25495696)

GitHub's "Cite this repository" button reads `CITATION.cff`.

### Platform note on golden digests

The test suite compares byte digests of generated Parquet files with golden values recorded on
Windows 11 with Python 3.13. In one Linux run of source commit 3a84c3a
(Python 3.13.18, NumPy and SciPy not pinned), the configuration hash and every sensor-log digest
matched; only `synthesis_audit.parquet` differed (cause not yet established).
The public CI reports that case as XFAIL, "expected platform difference, reported", through the
`platform_digest` marker in `conftest.py`; every other mismatch fails. Set
`SEAMSYNTH_STRICT_DIGESTS=1` to require exact matches.

## Development note

Artificial intelligence tools were used in the development of this software, under the author's
direction. The author reviewed the software and takes responsibility for the release.
