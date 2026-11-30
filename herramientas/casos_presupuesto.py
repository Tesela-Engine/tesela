"""Modelos chicos para las pruebas de regresión de `crates/ejecutor/tests/presupuesto_plazo_panicos/`.

Escribe `crates/ejecutor/tests/presupuesto_plazo_panicos/modelos.rs` con los bytes de cada modelo (todos de menos de 5 KB). Las
formas grandes llegan como entradas o salen de ConstantOfShape, así que el modelo es chico y la prueba decide el tamaño.

Requisitos: `numpy` y `onnx`.
Uso: python -I herramientas/casos_presupuesto.py
"""
import os

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "crates", "ejecutor", "tests", "presupuesto_plazo_panicos", "modelos.rs")


def vi(n, t, f):
    return h.make_tensor_value_info(n, t, f)


def modelo(nodos, ent, sal, inis=(), dominios=()):
    g = h.make_graph(nodos, "presupuesto", ent, sal, list(inis))
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17), *[h.make_opsetid(d, 1) for d in dominios]])
    m.ir_version = 8
    return m.SerializeToString()


def cos(k, entrada, valor):
    return h.make_node("ConstantOfShape", [entrada], [f"y{k}"], value=nh.from_array(np.array([valor], dtype=np.float32), f"v{k}"))


def const_i64(nombre, v):
    return h.make_node("Constant", [], [nombre], value=nh.from_array(np.array(v, dtype=np.int64), nombre + "_v"))


def cuerpo(nodos, sal_extra, ent_extra=()):
    return h.make_graph([h.make_node("Identity", ["c"], ["c_o"]), *nodos], "cuerpo",
                        [vi("it", TP.INT64, []), vi("c", TP.BOOL, []), *ent_extra], [vi("c_o", TP.BOOL, []), *sal_extra])


MODELOS = {}
# 8 tensores vivos a la vez, de la forma que llega por `s`
MODELOS["MUCHOS_TENSORES"] = modelo([cos(k, "s", k + 1) for k in range(8)] + [h.make_node("Sum", [f"y{k}" for k in range(8)], ["y"])],
                                    [vi("s", TP.INT64, [1])], [vi("y", TP.FLOAT, None)])
# 12 ConstantOfShape de forma CONSTANTE [2^26] (256 MiB cada uno): antes se plegaban todos al compilar (3 GiB)
MODELOS["MUCHAS_CONSTANTES"] = modelo([const_i64("s", [1 << 26])] + [cos(k, "s", k + 1) for k in range(12)]
                                      + [h.make_node("Sum", [f"y{k}" for k in range(12)], ["suma"]), h.make_node("Add", ["suma", "x"], ["y"])],
                                      [vi("x", TP.FLOAT, [1])], [vi("y", TP.FLOAT, None)])
# Loop de M vueltas que acumula una salida scan de 256 f32 por vuelta
b = cuerpo([const_i64("f", [256]), h.make_node("ConstantOfShape", ["f"], ["sc"], value=nh.from_array(np.array([1.0], dtype=np.float32), "uno"))],
           [vi("sc", TP.FLOAT, [256])])
MODELOS["LOOP_ACUMULA"] = modelo([h.make_node("Loop", ["M", ""], ["acum"], body=b)], [vi("M", TP.INT64, [])], [vi("acum", TP.FLOAT, None)])
# Loop de M vueltas con un MatMul 32x32 por vuelta (el cuerpo caro de S2-8)
w = (np.random.default_rng(1).standard_normal((32, 32)) * 0.01).astype(np.float32)
b = cuerpo([h.make_node("MatMul", ["x_in", "w"], ["x_o"])], [vi("x_o", TP.FLOAT, [32, 32])], [vi("x_in", TP.FLOAT, [32, 32])])
MODELOS["LOOP_LENTO"] = modelo([h.make_node("Loop", ["M", "", "x0"], ["x"], body=b)], [vi("M", TP.INT64, []), vi("x0", TP.FLOAT, [32, 32])],
                               [vi("x", TP.FLOAT, None)], [nh.from_array(w, "w")])
# ConvTranspose con X y W como entradas: W de forma fija (lo exige la inferencia), X del tamaño que elija la prueba
MODELOS["CONVTRANSPOSE"] = modelo([h.make_node("ConvTranspose", ["x", "w"], ["y"])],
                                  [vi("x", TP.FLOAT, [1, 1, None, None]), vi("w", TP.FLOAT, [1, 64, 32, 32])], [vi("y", TP.FLOAT, None)])
# Relu y luego Abs: la prueba reemplaza Abs en el registro por una operación que entra en pánico
MODELOS["PANICO"] = modelo([h.make_node("Relu", ["x"], ["r"]), h.make_node("Abs", ["r"], ["y"])],
                           [vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)])

# Reshape cuya forma se declara int64[2^40] (el máximo que acepta el cargador): la inferencia reservaba 2^40 `Dim`
# (32 TiB) y el proceso abortaba (hallado por el fuzz: era `Reshape(p, p)` con `p` de 2^40 x 2 x 4 x 4)
MODELOS["RESHAPE_RANGO_ENORME"] = modelo([h.make_node("Reshape", ["x", "s"], ["y"])], [vi("x", TP.FLOAT, [4]), vi("s", TP.INT64, [1 << 40])],
                                         [vi("y", TP.FLOAT, None)])

# 64 Conv de un canal con núcleo 64x64 sobre UN peso (ConstantOfShape plegado, 16 KB): la densa NCHWc16 rellena cin y
# cout a 16 (4 MB por nodo) y cada nodo empaquetaba su copia (256 MB). La prueba fija un tope chico y compara con la
# referencia: lo que no entra en el tope va por el camino sin empaquetar, con el mismo resultado.
MODELOS["CONV_COMPARTIDA"] = modelo([const_i64("fw", [1, 1, 64, 64]),
                                     h.make_node("ConstantOfShape", ["fw"], ["w"], value=nh.from_array(np.array([0.001], dtype=np.float32), "vw"))]
                                    + [h.make_node("Conv", ["x", "w"], [f"c{k}"]) for k in range(64)]
                                    + [h.make_node("Sum", [f"c{k}" for k in range(64)], ["y"])],
                                    [vi("x", TP.FLOAT, [1, 1, 64, 64])], [vi("y", TP.FLOAT, None)])


def main():
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Generado por herramientas/casos_presupuesto.py: no editar a mano.\n")
        for nombre, b in MODELOS.items():
            assert len(b) < 5000, (nombre, len(b))
            f.write(f"pub const {nombre}: &[u8] = &[{', '.join(str(x) for x in b)}];\n")
    print(SALIDA, {k: len(v) for k, v in MODELOS.items()})


if __name__ == "__main__":
    main()
