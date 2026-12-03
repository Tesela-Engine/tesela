<div align="center">

<img src=".github/assets/logo.svg" alt="Tesela logo" width="112">

# Tesela

**OCR de documentos e inferencia ONNX rápidos en CPU corrientes, escrito en Rust.**

[![Licencia: Apache-2.0](https://img.shields.io/badge/licencia-Apache--2.0-blue.svg)](LICENSE)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](#compilación)
[![Versión 0.0.2](https://img.shields.io/badge/versi%C3%B3n-0.0.2-informational.svg)](CHANGELOG.md)
[![Corre en CPU, sin GPU](https://img.shields.io/badge/corre%20en-CPU%2C%20sin%20GPU-brightgreen.svg)](#resultados)

[Inicio rápido](#inicio-rápido) · [Resultados](#resultados) · [Qué hace](#qué-hace) · [Compilación](#compilación) · [Modelos](#modelos) · [English](README.md)

</div>

Tesela es un motor de inferencia en CPU escrito en Rust que ejecuta modelos ONNX y un pipeline de OCR completo (decodificación de
la página, detección de texto, reconocimiento, orientación de línea y aplanado de página) sin Python, ONNX Runtime ni PaddlePaddle en
tiempo de ejecución. Es para quien necesite OCR de documentos rápido en CPUs corrientes, sin GPU, y es el motor
opcional más rápido de [LegereOCR](https://github.com/legere-ocr-full/legereocr). En una página completa de OCR tarda 0.294 s frente a
0.739 s de LegereOCR sobre ONNX Runtime (véase [Resultados](#resultados), que da también la memoria de cada corrida y qué mide).

**Estado: versión pública temprana (0.0.2).** La extensión de Python está en PyPI (`pip install tesela`); los crates aún no
están en crates.io, y la rueda de PyPI trae solo el módulo de Python, no la herramienta de línea de comandos `tesela`. La CLI
no se distribuye como binario precompilado (no hay archivo de release), así que se compila desde el código, como se muestra abajo
(`cargo build --release -p cli`). Los identificadores, los
comentarios del código y los mensajes de error están en español; el README en inglés y los demás documentos de la raíz están en inglés
([README.md](README.md)). Licencia [Apache 2.0](LICENSE).

## Inicio rápido

Requiere Rust 1.89 o posterior y los modelos de OCR (véase [Modelos](#modelos)).

```bash
git clone https://github.com/tesela-engine/tesela
cd tesela
cargo build --release -p cli                       # genera target/release/tesela
target/release/tesela ocr pagina.png --json salida.json  # los modelos se leen de ./modelos o de TESELA_MODELOS
```

Lo mismo desde Python (3.12 o posterior; use un entorno virtual). Hay ruedas para Windows x64 y Linux x64; en otras
plataformas pip la compila con Rust ([Compilación](#compilación) explica cómo compilarla desde este repositorio):

```bash
pip install tesela opencv-python        # en un servidor o contenedor (sin librerías gráficas), use opencv-python-headless
```

```python
import cv2, tesela

pagina = tesela.Pagina("modelos", hilos=8)      # carpeta con los modelos de OCR
resultado = pagina.ocr(cv2.imread("pagina.png"))  # arreglo BGR uint8, alto x ancho x 3
for texto, confianza in zip(resultado["textos"], resultado["confianzas"]):
    print(f"{confianza:.2f}  {texto}")
```

## Resultados

Medidos en un Ryzen 9 9900X (Zen 5), 96 GB, Windows, frente a ONNX Runtime 1.31 y OpenVINO 2026.4, todas las clases en la misma
corrida. La máquina no estaba ociosa, así que los tiempos son indicativos; los scripts registran la carga de fondo de cada celda. La
razón es el tiempo de Tesela dividido por el del rival, como media geométrica por modelo; **menos de 1 significa que Tesela es más
rápido**.

| Comparación | 1 hilo | Modelos ganados | 8 hilos | Modelos ganados |
|---|---|---|---|---|
| ONNX Runtime, ambos f32 | 0.978 | 9/18 | 0.871 | 15/18 |
| ONNX Runtime f32, Tesela bf16 | 0.619 | 18/18 | 0.596 | 17/18 |
| OpenVINO, ambos f32 | 1.096 | 4/17 | 1.220 | 4/17 |
| OpenVINO, ambos bf16 | 1.188 | 4/17 | 1.303 | 3/17 |

OpenVINO sigue siendo más rápido en la mayoría de los modelos, sobre todo a 8 hilos. Tiene 17 modelos y no 18 porque `silero_vad` no
corre en OpenVINO. En la página completa de OCR, donde todo el pipeline está especializado, Tesela va por delante (segundos por
página, mediana):

| | Tesela bf16 | Tesela f32 | LegereOCR + OpenVINO | LegereOCR + ONNX Runtime | Paddle + ONNX Runtime |
|---|---|---|---|---|---|
| Latencia, s/pág | 0.294 | 0.344 | 0.650 | 0.739 | 0.799 |
| Rendimiento, s/pág | 0.122 | 0.174 | 0.257 | 0.408 | 1.338 |
| RAM en rendimiento, MB (suma de los 8 trabajadores) | 763 | 838 | 4305 | 3180 | 3411 |

Cómo se midió:

- **Por modelo:** 18 modelos ONNX públicos (fuentes, versiones fijadas y sha256 en `herramientas/modelos_publicos.json`). Un trabajador
  por llamada con afinidad de CPU fija (1 hilo = una CPU lógica; 8 hilos = 8 núcleos físicos, lo que exige una CPU con SMT y al menos
  16 CPU lógicas). Cada celda es la mediana de 3 rondas de N repeticiones medidas tras el calentamiento, con las clases intercaladas
  (A, B, A, B...) en la misma ventana de tiempo. OpenVINO corrió con la pista `LATENCY` y un solo flujo; «ambos f32» fija su pista de
  precisión en f32 (por defecto baja a bf16 en Zen 5). Los modelos de visión usan una imagen sintética que genera el script.
- **Página completa:** la latencia es una página a la vez con 8 hilos, sobre 20 páginas; el rendimiento son 8 trabajadores de un hilo
  sobre 48 páginas (4 x 2 hilos para Paddle, que si no no cabe en el tope de memoria), mediana de 5 rondas, con el pico de memoria
  residente del árbol de procesos. Las páginas salen del corpus de referencia de LegereOCR, que en parte está hecho con documentos
  privados: no se pueden publicar, solo los agregados.
- **Frente al README de LegereOCR:** allí se informa 0.427 s por página para Tesela y 0.719 s para ONNX Runtime. Es el mismo tipo de
  muestra de 20 páginas, pero tomada a través del pipeline de Python de LegereOCR (`LEGERE_MOTOR=pagina`), que añade su propio
  preprocesado y la construcción del resultado alrededor del motor, y en otra corrida. Los 0.294 s de arriba son el binario `tesela`
  solo, así que las dos cifras de Tesela no son comparables entre sí, y la fila de ONNX Runtime difiere un poco (0.739 frente a 0.719)
  porque es otra corrida.
- **Memoria:** los dos README miden cosas distintas y no deben compararse. La fila «RAM en rendimiento» de arriba es el pico residente
  sumado de 8 trabajadores de un hilo que ejecutan el binario `tesela` (763 MB) o el pipeline de Python de LegereOCR (3180 MB con
  ONNX Runtime). El README de LegereOCR da el pico de un solo proceso en la corrida de latencia a través de su pipeline de Python:
  689 MB para Tesela y 522 MB para ONNX Runtime, o sea que allí Tesela usa más memoria, no menos. No afirmamos que Tesela necesite
  menos memoria en general.

Para reproducir las tablas (Windows; Python 3.12 con `numpy`, `onnx`, `onnxruntime`, `openvino`, `psutil` y `opencv-python`; compile
primero el binario):

```bash
python -I herramientas/modelos_descargar.py          # modelos públicos y datos de entrada -> MODELOS_PUBLICOS (por defecto, una carpeta temporal)
python -I herramientas/modelos_entradas.py           # entradas y salidas de referencia de ONNX Runtime
python -I herramientas/modelos_paridad.py            # paridad numérica contra ONNX Runtime
python -I herramientas/modelos_velocidad.py --clases motor,motorbf,ort,ov32,ov   # velocidad por modelo -> evidencia/modelos/velocidad.json
python herramientas/brecha.py evidencia/modelos/velocidad.json                   # razones y medias geométricas
python -I herramientas/pagina_medir.py vel           # página completa (requisitos en el docstring del script)
```

`TESELA_EXE` apunta al binario (por defecto `target/release/tesela`); `TESELA_PY_ORT` y `TESELA_PY_OV` eligen los intérpretes que
tienen `onnxruntime` y `openvino`. Los scripts fijan la afinidad de CPU con la API de Windows. El script de página completa necesita
además un clon de LegereOCR (`LEGERE_REPO`), sus modelos y su corpus de referencia, e intérpretes con `openvino` y `paddlepaddle`
para las columnas de los rivales.
Parte de ese corpus se construye con documentos privados, así que desde fuera solo se pueden construir sus páginas sintéticas (`--solo-sinteticas` en `construir_corpus.py` de LegereOCR): las 20 y 48 páginas serán otras y las cifras de página completa no coincidirán con las nuestras.

## Qué hace

- Carga modelos ONNX y los compila a un plan con convoluciones, MatMul, atención y cadenas elementales fusionadas.
- Ejecuta f32 y bf16 en AVX-512, con alternativas AVX2+FMA y escalar elegidas al arrancar.
- Ejecuta la página de OCR de forma nativa: decodificación, preprocesado, detección, reconocimiento, orientación de línea y aplanado
  de página (UVDoc).
- Trata los modelos, las imágenes y las cachés como entrada hostil, con límites de elementos, memoria y tiempo por ejecución.
- Incluye una extensión de Python que libera el GIL.

El soporte INT8 es parcial: el reconocedor de OCR lo tiene, y 2 de los 43 modelos del conjunto de paridad son INT8 que el ejecutor
general no corre.

## Compilación

Requiere Rust 1.89 o posterior (edición 2024). Los modelos **no** están en este repositorio: póngalos en una carpeta y apunte
`TESELA_MODELOS` a ella. Si no está definida, las pruebas y las herramientas buscan en `modelos/` en la raíz del workspace (ignorada
por git). Las pruebas que necesitan un modelo ausente se omiten con un mensaje.

```bash
cargo build --release --locked -p cli        # target/release/tesela
cargo test -q --workspace --release
```

`cargo test --workspace` compila también las pruebas de la extensión de Python (`crates/py`), que enlazan con libpython: hace falta
Python 3.12 o posterior (en Linux, con su biblioteca compartida). Sin Python, añada `--exclude tesela_py`.

Baje `CARGO_BUILD_JOBS` si el enlazador se queda sin memoria (el perfil release usa LTO). El conjunto de instrucciones por defecto es
el mejor que ofrece la CPU; fuerce uno menor con `TESELA_ISA=avx2` o `TESELA_ISA=escalar`.

Extensión de Python (módulo `tesela`, Python 3.12 o posterior), dentro de un entorno virtual:

```bash
pip install maturin numpy
cd crates/py && maturin develop --release
```

## Modelos

Los cinco archivos que el pipeline de OCR lee de `TESELA_MODELOS` (modelos Apache-2.0; cada uno conserva su propia licencia):

| Archivo | Origen | sha256 |
|---|---|---|
| `PP-OCRv6_tiny_det.onnx` | PaddlePaddle/PP-OCRv6_tiny_det_onnx (Hugging Face, commit `2ba1506c`), como `inference.onnx` | `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8` |
| `latin_PP-OCRv5_rec_mobile.onnx` | RapidAI/RapidOCR v3.8.0 (ModelScope), `onnx/PP-OCRv5/rec/` | `b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a` (la conversión de Hugging Face `monkt/paddleocr-onnx`, `languages/latin/rec.onnx`, es un archivo equivalente con sha256 `614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409`; LegereOCR acepta ambos) |
| `rec_latin_charset.txt` | juego de caracteres que LegereOCR deriva del diccionario del reconocedor | `3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff` |
| `ch_PP-LCNet_x0_25_textline_ori.onnx` | RapidAI/RapidOCR v3.8.0 (ModelScope), `onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx`, renombrado | `54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7` |
| `uvdoc.onnx` (opcional, aplanado de página) | PaddlePaddle/UVDoc_onnx (Hugging Face, commit `3bcf5353`), como `inference.onnx` | `54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6` |

La forma más sencilla de obtenerlos, con verificación de cada hash, es el descargador de LegereOCR:

```bash
python -m venv .venv && . .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install legereocr
python -m legereocr.motores.descarga det_v6_tiny rec_latin ori_linea uvdoc   # escribe los modelos en ./modelos
```

Esas cuatro claves son todo lo que Tesela lee por sí solo. LegereOCR (`LEGERE_MOTOR=pagina`) necesita además el modelo de
orientación de página `PP-LCNet_x1_0_doc_ori.onnx` (clave `ori_pagina`); sin él `legere` falla con `ModelosFaltantesError`. Para
cubrir ambos, ejecute el descargador sin argumentos (baja todos los modelos por defecto, verifica cada hash y escribe
`./modelos`): `python -m legereocr.motores.descarga`.

Los modelos públicos de las tablas de velocidad y paridad se descargan con `herramientas/modelos_descargar.py`.

## Uso

```bash
tesela ocr pagina.png --json salida.json  # un archivo o una carpeta
tesela info modelo.onnx                   # operadores y formas inferidas
tesela correr modelo.onnx entrada.npy --salida salida.npy
tesela --help
```

## Verificación

| Comprobación | Resultado |
|---|---|
| Suite de pruebas, AVX-512 y AVX2 | 700 pasadas, 14 ignoradas, 0 fallidas en cada una de tres corridas de `cargo test --workspace --release`: sin modelos, y con modelos por la ruta AVX-512 (la de por defecto) y por la AVX2 forzada (`TESELA_ISA=avx2`) |
| Paridad numérica con ONNX Runtime f32, 43 modelos | 41/43 (los otros 2 son los modelos INT8 sin soporte). Los 18 modelos públicos se reproducen con `herramientas/modelos_paridad.py`; el resto del conjunto son modelos de OCR, de diseño y de tablas del catálogo de LegereOCR, que ese script no cubre |
| Texto de 40 páginas frente al binario `tesela` de un commit anterior (prueba de regresión, no una comparación con ONNX Runtime) | idéntico, 1908 líneas. Las páginas salen del corpus de referencia de LegereOCR (en parte documentos privados), así que solo se publica el agregado |
| Pool de hilos bajo loom y Miri | 14/14 modelos de loom (`cargo test --release` en `crates/rutinas/loom_pool`), 4 semillas de Miri (`MIRIFLAGS="-Zmiri-many-seeds=0..4 -Zmiri-num-cpus=4 -Zmiri-ignore-leaks" cargo +nightly miri test -q -p rutinas --test pool_usos_reales`) |
| ThreadSanitizer, AddressSanitizer, MemorySanitizer | limpios; `herramientas/sanitizadores.sh` (necesita Docker, véase su cabecera) |
| Fuzzing en proceso de las fronteras de entrada | sin pánicos, hasta 1 000 000 de iteraciones por objetivo |

Se midieron en la máquina del autor. Varias comprobaciones necesitan modelos y entradas que no están en el repositorio, así que
`cargo test` por sí solo no las repite todas. Los conteos de pruebas son los de este árbol de código, en la máquina de la sección de
Resultados.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `crates/` | El workspace de Cargo (`ocr`, `pagina`, `ejecutor`, `rapido`, `rutinas`, `onnx`, `ir`, `cli`, `py`, ...) |
| `herramientas/` | Scripts que reproducen las tablas (`modelos_*`, `pagina_*`, `brecha.py`), los generadores de los archivos de prueba generados (`casos_*`, `ataques_*`, `generar_onnx`; `casos_nodos.py` genera además los casos de `tesela suite`) y el arnés de sanitizadores (`sanitizadores*`) |
| `terceros/` | Copias parcheadas de `zune-jpeg` y `png` (reservas falibles); véase [NOTICE](NOTICE) |

## Contribuir y seguridad

Véanse [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) y [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) (en inglés). Los
componentes de terceros se listan en [NOTICE](NOTICE). Versión en inglés: [README.md](README.md).

## Autor

Creado y mantenido por **Cristian Camilo Robledo Cuellar** · [soft-solutions.org](https://soft-solutions.org) · cristiancamilorobledo@gmail.com

¿Necesitas inferencia rápida en CPU u OCR integrado en tu producto? Desarrollo software a la medida y hago consultoría: escríbeme por el sitio web o por correo.

## Licencia

Apache-2.0, ver [`LICENSE`](LICENSE) y [`NOTICE`](NOTICE) (el código de terceros parcheado en `terceros/` conserva sus
propias licencias). © 2026 Cristian Camilo Robledo Cuellar.
