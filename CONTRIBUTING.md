# Contributing to Tesela

Thanks for your interest. Bug reports, fixes, benchmarks and documentation improvements are all welcome.

## Set up

Rust 1.89 or later (edition 2024).

```bash
git clone https://github.com/tesela-engine/tesela
cd tesela
cargo build --release -p cli
```

## Models

The ONNX models are not in the repository. Put them in a folder and set `TESELA_MODELOS` (otherwise `modelos/` at the workspace root
is used, and it is git-ignored). See the README for where to get them. Tests that need a missing model are skipped with a message.

## Tests

```bash
cargo test -q --workspace --release
```

This also builds the tests of the Python extension (`crates/py`), which link against libpython: you need Python 3.12 or later (on Linux, with
its shared library), or add `--exclude tesela_py`. The binaries in `crates/*/src/bin` are developer benchmarks and gates; some need inputs
that are not distributed (their headers say so) and none of them runs as part of the tests.

Lower `CARGO_BUILD_JOBS` if the linker runs out of memory. A change to a kernel or to the executor must keep the numerical parity with
the scalar reference (`ops_ref`) and with ONNX Runtime f32; a change that claims speed needs a measurement (median of repeated,
interleaved runs, with the machine load noted).

## Conventions

- **Language.** Identifiers, documentation, logs and error messages are in Spanish. Entry-point files (README, this file,
  CHANGELOG, SECURITY) are in English, with a Spanish README alongside.
- **No `unsafe` without a reason.** Most crates have `#![forbid(unsafe_code)]`. The exceptions are `rutinas` and `rapido` (SIMD
  kernels: each `unsafe` block states its safety condition and has a test against the scalar reference), `fuzz`, `inyeccion` and `aislamiento`
  (global allocators and, in `aislamiento`, Windows memory-inspection FFI, all for tests and benchmarks), `pre` and `py` (`deny(unsafe_code)` with one local `allow`: an image kernel and the Python FFI) and
  `entorno` (sanitizer annotations, only under test or sanitizer builds).
- **Hostile input.** Code that reads models, images or caches returns `Result`, never panics on the input and has explicit size limits.
- **Dependencies.** As few as possible and permissive only (MIT, Apache-2.0, BSD, Zlib, Unicode). `cargo deny check licenses` must pass.
- **Commits.** `type: summary` (`feat:`, `fix:`, `perf:`, `test:`, `docs:`), small and focused.
- **Never real documents.** Use only synthetic fixtures. Do not add scans, names, ID numbers or any personal data to the repository,
  tests or issues.

## Pull requests

1. Open an issue first for anything larger than a small fix.
2. Add or adjust tests and keep the workspace suite green.
3. Describe what changed and how you checked it.

By contributing you agree that your work is released under the project's license (Apache-2.0).

Security problems: do not use public issues; see [SECURITY.md](SECURITY.md).
