"""Modelos chicos para `crates/ejecutor/tests/plegado_constantes_limites/`: nodos caros de entradas CONSTANTES, que el
plegado de constantes corre al compilar.

Requisitos: `onnx`.
Uso: python -I herramientas/casos_plegado.py
"""
import os

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "crates", "ejecutor", "tests", "plegado_constantes_limites", "modelos.rs")


def vi(n, t, f):
    return h.make_tensor_value_info(n, t, f)


def modelo(nodos, ent, sal, inis=()):
    g = h.make_graph(nodos, "r3e", ent, sal, list(inis))
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    return m.SerializeToString()


MODELOS = {}
D = [vi("d", TP.FLOAT, [1])]

# Loop de M (constante) vueltas de un MatMul 32x32 con x0 constante: el plegado lo corre entero al compilar.
cuerpo = h.make_graph([h.make_node("Identity", ["c"], ["c_o"]), h.make_node("MatMul", ["x_in", "w"], ["x_o"])], "cuerpo",
                      [vi("it", TP.INT64, []), vi("c", TP.BOOL, []), vi("x_in", TP.FLOAT, [32, 32])],
                      [vi("c_o", TP.BOOL, []), vi("x_o", TP.FLOAT, [32, 32])])
w = (np.eye(32) * 0.5).astype(np.float32)
MODELOS["LOOP_CONSTANTE"] = modelo(
    [h.make_node("Loop", ["M", "", "x0"], ["x"], body=cuerpo), h.make_node("Add", ["x", "d"], ["y"])], D, [vi("y", TP.FLOAT, None)],
    [nh.from_array(w, "w"), nh.from_array(np.array(1 << 20, np.int64), "M"), nh.from_array(np.ones((32, 32), np.float32), "x0")])
# El mismo con 3 vueltas: con plazo holgado se pliega y da 0.125 + d.
MODELOS["LOOP_CONSTANTE_CORTO"] = modelo(
    [h.make_node("Loop", ["M", "", "x0"], ["x"], body=cuerpo), h.make_node("Add", ["x", "d"], ["y"])], D, [vi("y", TP.FLOAT, None)],
    [nh.from_array(w, "w"), nh.from_array(np.array(3, np.int64), "M"), nh.from_array(np.ones((32, 32), np.float32), "x0")])
# ConstantOfShape de forma constante [2^27] (512 MiB): pasa del tope de lo que agranda el plegado (2^26).
MODELOS["CONSTANTE_GRANDE"] = modelo(
    [h.make_node("ConstantOfShape", ["s"], ["c"], value=nh.from_array(np.array([2.0], np.float32), "v")),
     h.make_node("ReduceMax", ["c"], ["r"], keepdims=0), h.make_node("Add", ["r", "d"], ["y"])], D, [vi("y", TP.FLOAT, None)],
    [nh.from_array(np.array([1 << 27], np.int64), "s")])


def main():
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Generado por herramientas/casos_plegado.py: no editar a mano.\n")
        for nombre, b in MODELOS.items():
            f.write(f"pub const {nombre}: &[u8] = &[{', '.join(str(x) for x in b)}];\n")
    print(SALIDA, {k: len(v) for k, v in MODELOS.items()})


if __name__ == "__main__":
    main()
