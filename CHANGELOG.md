# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.0.2] - 2026-12-02

Fixes for the first run: errors a newcomer hits in the Python module and the CLI. The Python wheel description now states that the 0.294 s page
figure is the `tesela` binary alone, not the Python pipeline.

### Fixed

- **Python:** a wrong dtype or type now says what arrived and what was expected (before: "'ndarray' object is not an instance of
  'ndarray'"); negative thread or worker counts raise `ValueError` instead of `OverflowError`; `Pagina`, `Det` and `Rec` accept
  `pathlib.Path`; an empty image has its own message.
- **CLI:** `tesela --version` and `tesela ocr --help` work; each failed page is printed and, if all fail, the exit code is 1; a
  folder without images says so.
- **CLI, broken pipe:** `tesela ... | head` on Linux ended with a panic (101); it now exits quietly with 141.
- **Build from a clean checkout:** the experimental crates `c1` and `microbanco` are outside the workspace, so
  `cargo build --release --locked -p cli` works with the shipped `Cargo.lock`; the `linea` example of `rutinas` requires its `traza_pool` feature, which
  broke `cargo test --workspace`.

### Changed

- **Minimum supported Rust is 1.89** (README, CONTRIBUTING, `Cargo.toml`): 1.88 does not compile (unstable AVX-512 intrinsics).
- The README advises `opencv-python-headless` on servers and containers (`import cv2` fails on `python:3.12-slim`).

## [0.0.1] - 2026-11-29

First public source release (pre-release: no crates.io publication, the API may change). The Python extension is on PyPI
as `tesela` (wheels for Windows x64 and Linux x64, and a source distribution).

### Added

- **ONNX loader and compiler:** a hardened ONNX reader and an intermediate representation, compiled to a plan with fused
  convolutions, MatMul, attention and elementwise chains. A scalar reference (`ops_ref`) used as the oracle for every fast routine.
- **Runtime:** f32 and bf16 on AVX-512, with AVX2+FMA and scalar fallbacks chosen at startup (`TESELA_ISA` forces a lower one);
  INT8 for the OCR recogniser; a thread pool with optional CPU pinning.
- **Native OCR page:** image decoding, preprocessing, detection, CTC recognition, text-line orientation and page unwarping (UVDoc),
  with the PP-OCR pre and post-processing reimplemented in Rust.
- **Command line** (`tesela`: `ocr`, `info`, `correr`, ...) and a **Python extension** (module `tesela`) that releases the GIL.
- **Security:** limits on elements, memory and time per run; fallible allocations in the JPEG and PNG decoders (patched copies in
  `terceros/`); fuzzing and fault-injection crates; ThreadSanitizer, AddressSanitizer and MemorySanitizer runs.
- **Benchmarks:** scripts that reproduce the speed-per-model, full-page and parity tables of the README (`herramientas/`).
- **Licence:** Apache-2.0.
