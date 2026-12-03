"""Entradas raras de la extensión: un error de Python claro, nunca un aborto ni un pánico.

Uso: `pytest crates/py/tests` con la extensión instalada (`maturin develop`). Lo que necesita modelos los busca en
`TESELA_MODELOS` o en `./modelos` y se omite si no están.
"""
import os
import pathlib
import threading

import numpy as np
import pytest

tesela = pytest.importorskip("tesela")

MODELOS = pathlib.Path(os.environ.get("TESELA_MODELOS") or os.environ.get("MOTOR_MODELOS") or "modelos")
HAY_MODELOS = (MODELOS / "PP-OCRv6_tiny_det.onnx").is_file() and (MODELOS / "latin_PP-OCRv5_rec_mobile.onnx").is_file()
con_modelos = pytest.mark.skipif(not HAY_MODELOS, reason="faltan los modelos de OCR")

IMG = np.full((120, 200, 3), 255, np.uint8)


@pytest.fixture(scope="module")
def pagina():
    if not HAY_MODELOS:
        pytest.skip("faltan los modelos de OCR")
    return tesela.Pagina(MODELOS, hilos=2)


@pytest.mark.parametrize("hilos", [0, -1, -(10**9), 65, 10**9])
def test_hilos_fuera_de_rango_es_valueerror_claro(hilos):
    with pytest.raises(ValueError, match="entre 1 y 64"):
        tesela.Pagina("no_importa", hilos=hilos)
    with pytest.raises(ValueError, match="entre 1 y 64"):
        tesela.Rec("no_importa.onnx", trabajadores=hilos)


def test_ruta_inexistente_acepta_pathlib_y_da_error_claro(tmp_path):
    for ruta in (tmp_path / "no_existe", str(tmp_path / "no_existe")):
        with pytest.raises(RuntimeError, match="no se pudo preparar el motor"):
            tesela.Pagina(ruta)
    with pytest.raises(ValueError, match="no existe el modelo"):
        tesela.Det(tmp_path / "no_existe.onnx")


def test_carpeta_vacia_y_modelos_truncados_o_corruptos(tmp_path):
    with pytest.raises(RuntimeError):
        tesela.Pagina(tmp_path)
    if not HAY_MODELOS:
        return
    for modo in ("truncado", "corrupto", "vacio"):
        d = tmp_path / modo
        d.mkdir()
        for f in MODELOS.iterdir():
            if not f.is_file():
                continue
            b = bytearray(f.read_bytes())
            if f.suffix == ".onnx":
                if modo == "truncado":
                    b = b[: len(b) // 2]
                elif modo == "corrupto":
                    for i in range(0, len(b), 997):
                        b[i] ^= 0xFF
                else:
                    b = bytearray()
            (d / f.name).write_bytes(bytes(b))
        with pytest.raises(RuntimeError):
            tesela.Pagina(d)


@con_modelos
@pytest.mark.parametrize(
    "x, que",
    [
        (IMG.astype(np.float32), "dtype float32"),
        (IMG.astype(np.float64), "dtype float64"),
        ("page.png", "llegó str"),
        (None, "llegó NoneType"),
        (IMG.tolist(), "llegó list"),
    ],
)
def test_tipo_equivocado_dice_que_llego_y_que_se_esperaba(pagina, x, que):
    with pytest.raises(TypeError, match=que):
        pagina.ocr(x)


@con_modelos
@pytest.mark.parametrize(
    "x, que",
    [
        (np.zeros((120, 200), np.uint8), "forma"),
        (np.zeros((120, 200, 4), np.uint8), "forma"),
        (np.zeros((0,), np.uint8), "forma"),
        (np.zeros((0, 200, 3), np.uint8), "vacía"),
        (np.zeros((120, 0, 3), np.uint8), "vacía"),
    ],
)
def test_formas_invalidas_son_valueerror(pagina, x, que):
    with pytest.raises(ValueError, match=que):
        pagina.ocr(x)


@con_modelos
def test_imagen_pequena_y_no_contigua_corren(pagina):
    base = np.full((400, 600, 3), 255, np.uint8)
    for x in (np.full((1, 1, 3), 255, np.uint8), base[::2, ::2], base[:, :, ::-1], np.asfortranarray(IMG)):
        assert "cajas" in pagina.ocr(x)


@con_modelos
def test_hilos_de_la_llamada(pagina):
    with pytest.raises(ValueError, match="entre 1 y 64"):
        pagina.ocr(IMG, hilos=-1)
    assert "cajas" in pagina.ocr(IMG, hilos=10**9)


@con_modelos
def test_det_y_rec_dtype_equivocado_es_typeerror_claro():
    det = tesela.Det(MODELOS / "PP-OCRv6_tiny_det.onnx")
    with pytest.raises(TypeError, match="dtype float64"):
        det.correr(np.zeros((1, 3, 64, 64), np.float64))
    rec = tesela.Rec(MODELOS / "latin_PP-OCRv5_rec_mobile.onnx")
    with pytest.raises(TypeError, match="dtype float64"):
        rec.correr([np.zeros((1, 3, 48, 320), np.float64)])


@con_modelos
def test_varios_hilos_de_python_a_la_vez(pagina):
    errores = []

    def trabajo():
        try:
            for _ in range(3):
                pagina.ocr(np.full((300, 400, 3), 255, np.uint8))
        except Exception as e:  # noqa: BLE001
            errores.append(repr(e))

    hilos = [threading.Thread(target=trabajo) for _ in range(6)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert errores == []
