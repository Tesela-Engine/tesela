"""Modelos de ataque contra el ejecutor general.

Genera, en DIR, un .onnx por ataque y sus entradas .npy, más `ataques.json` con la lista. Cada ataque debe terminar con
un error limpio (o con un resultado correcto): nunca con un aborto, un pánico ni una paginación de la máquina.

Uso: python -I herramientas/ataques_modelos.py DIR
Correr: herramientas/ataques_correr.py DIR (cada uno bajo con_tope.py --gb 4).
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh

OPSET = 17


def vi(nombre, tipo, forma):
    return h.make_tensor_value_info(nombre, tipo, forma)


def ini(nombre, arr):
    return nh.from_array(np.asarray(arr), nombre)


def modelo(nodos, entradas, salidas, inis=(), opset=OPSET):
    g = h.make_graph(nodos, "s2", entradas, salidas, list(inis))
    m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 8
    return m


ATAQUES = []


def ataque(nombre, hip, m, entradas, nota="", esperado=None):
    ATAQUES.append({"nombre": nombre, "hipotesis": hip, "modelo": m, "entradas": entradas, "nota": nota, "esperado": esperado})


def i64(*v):
    return np.array(v, dtype=np.int64)


G = 1 << 20  # 1 Mi

# ---------------------------------------------------------------- H2: reservas cuya forma sale de datos en ejecución
# La forma llega por una ENTRADA (no se pliega al compilar).
ataque("constantofshape_grande", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["y"])], [vi("s", TP.INT64, [2])], [vi("y", TP.FLOAT, None)]),
       [i64(G, G)], "2^40 elementos")
ataque("constantofshape_cerca_tope", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["y"])], [vi("s", TP.INT64, [2])], [vi("y", TP.FLOAT, None)]),
       [i64(1 << 15, 1 << 15)], "2^30 elementos (4 GiB): justo en el tope por tensor")
ataque("constantofshape_desborda", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["y"])], [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)]),
       [i64(1 << 32, 1 << 32, 3)], "producto que desborda usize")
ataque("expand_grande", 2,
       modelo([h.make_node("Expand", ["x", "s"], ["y"])], [vi("x", TP.FLOAT, [1]), vi("s", TP.INT64, [2])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(1, np.float32), i64(G, G)])
ataque("tile_grande", 2,
       modelo([h.make_node("Tile", ["x", "r"], ["y"])], [vi("x", TP.FLOAT, [4]), vi("r", TP.INT64, [1])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32), i64(1 << 40)])
ataque("tile_desborda", 2,
       modelo([h.make_node("Tile", ["x", "r"], ["y"])], [vi("x", TP.FLOAT, [2, 2]), vi("r", TP.INT64, [2])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((2, 2), np.float32), i64(1 << 62, 1 << 62)])
ataque("range_grande", 2,
       modelo([h.make_node("Range", ["a", "b", "d"], ["y"])],
              [vi("a", TP.FLOAT, []), vi("b", TP.FLOAT, []), vi("d", TP.FLOAT, [])], [vi("y", TP.FLOAT, None)]),
       [np.array(0, np.float32), np.array(1e15, np.float32), np.array(1, np.float32)])
ataque("range_paso_cero", 2,
       modelo([h.make_node("Range", ["a", "b", "d"], ["y"])],
              [vi("a", TP.INT64, []), vi("b", TP.INT64, []), vi("d", TP.INT64, [])], [vi("y", TP.INT64, None)]),
       [np.array(0, np.int64), np.array(10, np.int64), np.array(0, np.int64)])
ataque("range_nan", 2,
       modelo([h.make_node("Range", ["a", "b", "d"], ["y"])],
              [vi("a", TP.FLOAT, []), vi("b", TP.FLOAT, []), vi("d", TP.FLOAT, [])], [vi("y", TP.FLOAT, None)]),
       [np.array(0, np.float32), np.array(np.inf, np.float32), np.array(1e-30, np.float32)])
ataque("resize_escala_grande", 2,
       modelo([h.make_node("Resize", ["x", "", "e"], ["y"], mode="nearest")],
              [vi("x", TP.FLOAT, [1, 1, 4, 4]), vi("e", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32), np.array([1, 1, 1e6, 1e6], np.float32)])
ataque("resize_tamano_grande", 2,
       modelo([h.make_node("Resize", ["x", "", "", "t"], ["y"], mode="linear")],
              [vi("x", TP.FLOAT, [1, 1, 4, 4]), vi("t", TP.INT64, [4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32), i64(1, 1, 1 << 31, 1 << 31)])
ataque("resize_escala_nan", 2,
       modelo([h.make_node("Resize", ["x", "", "e"], ["y"], mode="linear")],
              [vi("x", TP.FLOAT, [1, 1, 4, 4]), vi("e", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32), np.array([1, 1, np.nan, np.inf], np.float32)])
ataque("pad_grande", 2,
       modelo([h.make_node("Pad", ["x", "p"], ["y"])], [vi("x", TP.FLOAT, [1, 1, 4, 4]), vi("p", TP.INT64, [8])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32), i64(0, 0, 1 << 20, 1 << 20, 0, 0, 1 << 20, 1 << 20)])
ataque("pad_negativo", 2,
       modelo([h.make_node("Pad", ["x", "p"], ["y"])], [vi("x", TP.FLOAT, [1, 1, 4, 4]), vi("p", TP.INT64, [8])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32), i64(0, 0, -100, -(1 << 62), 0, 0, 3, 1 << 62)])
ataque("pad_reflect_grande", 2,
       modelo([h.make_node("Pad", ["x", "p"], ["y"], mode="reflect")],
              [vi("x", TP.FLOAT, [1, 1, 4, 4]), vi("p", TP.INT64, [8])], [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32), i64(0, 0, 100, 100, 0, 0, 100, 100)])
ataque("onehot_grande", 2,
       modelo([h.make_node("OneHot", ["i", "d", "v"], ["y"])],
              [vi("i", TP.INT64, [4]), vi("d", TP.INT64, [1]), vi("v", TP.FLOAT, [2])], [vi("y", TP.FLOAT, None)]),
       [i64(0, 1, 2, 3), i64(1 << 40), np.array([0, 1], np.float32)])
ataque("reshape_desborda", 2,
       modelo([h.make_node("Reshape", ["x", "s"], ["y"])], [vi("x", TP.FLOAT, [4]), vi("s", TP.INT64, [3])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32), i64(1 << 32, 1 << 32, 4)])
ataque("reshape_rango_enorme", 2,
       modelo([h.make_node("Reshape", ["x", "s"], ["y"]), h.make_node("Relu", ["y"], ["z"])],
              [vi("x", TP.FLOAT, [4]), vi("s", TP.INT64, [None])], [vi("z", TP.FLOAT, None)]),
       [np.ones(4, np.float32), np.concatenate([i64(4), np.ones(200000, np.int64)])], "rango 200001")
# Tensores de 0 elementos con dimensiones enormes: válidos para el tope por tensor, pero los productos parciales no.
ataque("cero_elementos_matmul", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("MatMul", ["a", "b"], ["y"])],
              [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)], [ini("b", np.ones((5, 3), np.float32))]),
       [i64(1 << 40, 0, 5)], "lote de 2^40 con m = 0")
ataque("cero_elementos_reduce", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("ReduceSum", ["a", "ej"], ["y"], keepdims=0)],
              [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)], [ini("ej", i64(1))]),
       [i64(1 << 40, 0, 5)], "reducir el eje 0 deja 2^40·5")
ataque("cero_elementos_transpose", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Transpose", ["a"], ["y"], perm=[2, 1, 0])],
              [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)]),
       [i64(1 << 40, 0, 1 << 40)])
ataque("cero_elementos_softmax", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Softmax", ["a"], ["y"], axis=0)],
              [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)]),
       [i64(1 << 40, 0, 1 << 40)])
ataque("cero_elementos_concat", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Concat", ["a", "a"], ["y"], axis=1)],
              [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)]),
       [i64(1 << 40, 1 << 40, 0)])
ataque("cero_elementos_gather", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Gather", ["a", "i"], ["y"], axis=1)],
              [vi("s", TP.INT64, [3])], [vi("y", TP.FLOAT, None)], [ini("i", i64(0))]),
       [i64(1 << 40, 3, 0)])
ataque("cero_elementos_argmax", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("ArgMax", ["a"], ["y"], axis=2)],
              [vi("s", TP.INT64, [3])], [vi("y", TP.INT64, None)]),
       [i64(1 << 40, 1 << 20, 0)])
ataque("cero_elementos_pool", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("MaxPool", ["a"], ["y"], kernel_shape=[1, 1])],
              [vi("s", TP.INT64, [4])], [vi("y", TP.FLOAT, None)]),
       [i64(0, 1 << 20, 1 << 20, 1 << 20)])
ataque("cero_elementos_conv", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Conv", ["a", "w"], ["c"], pads=[1, 1, 1, 1]),
               h.make_node("Relu", ["c"], ["y"])],
              [vi("s", TP.INT64, [4])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((32, 16, 3, 3), np.float32))]),
       [i64(0, 16, 1 << 20, 1 << 20)], "la Conv rápida reserva el búfer NCHWc16 antes de mirar el lote")
ataque("cero_elementos_gemm", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Gemm", ["a", "w"], ["y"])],
              [vi("s", TP.INT64, [2])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((0, 4096), np.float32))]),
       [i64(1 << 62, 0)], "m·n = 2^74 desborda")
ataque("cero_elementos_expand", 2,
       modelo([h.make_node("ConstantOfShape", ["s"], ["a"]), h.make_node("Expand", ["a", "t"], ["y"])],
              [vi("s", TP.INT64, [3]), vi("t", TP.INT64, [3])], [vi("y", TP.FLOAT, None)]),
       [i64(0, 1, 1), i64(0, 1 << 40, 1 << 40)])
# Amplificación por broadcast y productos.
ataque("matmul_amplifica", 2,
       modelo([h.make_node("MatMul", ["a", "b"], ["y"])], [vi("a", TP.FLOAT, [None, 1]), vi("b", TP.FLOAT, [1, None])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((1 << 16, 1), np.float32), np.ones((1, 1 << 16), np.float32)], "2^32 elementos desde 512 KiB")
ataque("add_broadcast_amplifica", 2,
       modelo([h.make_node("Add", ["a", "b"], ["y"])], [vi("a", TP.FLOAT, [None, 1]), vi("b", TP.FLOAT, [1, None])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((1 << 16, 1), np.float32), np.ones((1, 1 << 16), np.float32)])
ataque("where_broadcast_amplifica", 2,
       modelo([h.make_node("Where", ["c", "a", "b"], ["y"])],
              [vi("c", TP.BOOL, [None, 1, 1]), vi("a", TP.FLOAT, [1, None, 1]), vi("b", TP.FLOAT, [1, 1, None])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((1 << 11, 1, 1), bool), np.ones((1, 1 << 11, 1), np.float32), np.ones((1, 1, 1 << 11), np.float32)])
ataque("conv_pads_grandes", 2,
       modelo([h.make_node("Conv", ["x", "w"], ["y"], pads=[1 << 20, 1 << 20, 1 << 20, 1 << 20])],
              [vi("x", TP.FLOAT, [1, 1, 4, 4])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((1, 1, 1, 1), np.float32))]),
       [np.ones((1, 1, 4, 4), np.float32)])
ataque("convgemm_pads_desbordan", 1,
       modelo([h.make_node("Conv", ["x", "w"], ["y"], pads=[0, (1 << 63) - 1, 0, (1 << 63) - 1])],
              [vi("x", TP.FLOAT, [1, 4, 1, 8])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((2, 4, 1, 3), np.float32))]),
       [np.ones((1, 4, 1, 8), np.float32)], "Conv 1×k por la vía ConvGemm: ancho + pads desbordaba y daba una salida basura")
ataque("convtrans_strides_grandes", 2,
       modelo([h.make_node("ConvTranspose", ["x", "w"], ["y"], strides=[1 << 20, 1 << 20])],
              [vi("x", TP.FLOAT, [1, 1, 4, 4])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((1, 1, 1, 1), np.float32))]),
       [np.ones((1, 1, 4, 4), np.float32)])
ataque("maxpool_pads_grandes", 2,
       modelo([h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[1, 1], pads=[1 << 20] * 4)],
              [vi("x", TP.FLOAT, [1, 1, 4, 4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((1, 1, 4, 4), np.float32)])

# Loop: acumulación de scans y crecimiento del valor llevado.
def cuerpo_scan(n):
    nodos = [h.make_node("Identity", ["c_in"], ["c_out"]), h.make_node("ConstantOfShape", ["tam"], ["s"])]
    return h.make_graph(nodos, "cuerpo", [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, [])],
                        [vi("c_out", TP.BOOL, []), vi("s", TP.FLOAT, None)], [ini("tam", i64(n))])


ataque("loop_scan_acumula", 2,
       modelo([h.make_node("Loop", ["m", ""], ["y"], body=cuerpo_scan(1 << 16))], [vi("m", TP.INT64, [])],
              [vi("y", TP.FLOAT, None)]),
       [np.array(1 << 20, np.int64)], "2^20 iteraciones x 2^16 elementos = 2^36")


def cuerpo_duplica():
    nodos = [h.make_node("Identity", ["c_in"], ["c_out"]), h.make_node("Concat", ["x_in", "x_in"], ["x_out"], axis=0)]
    return h.make_graph(nodos, "cuerpo", [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, []), vi("x_in", TP.FLOAT, None)],
                        [vi("c_out", TP.BOOL, []), vi("x_out", TP.FLOAT, None)])


ataque("loop_duplica", 2,
       modelo([h.make_node("Loop", ["m", "", "x"], ["y"], body=cuerpo_duplica())],
              [vi("m", TP.INT64, []), vi("x", TP.FLOAT, [1])], [vi("y", TP.FLOAT, None)]),
       [np.array(40, np.int64), np.ones(1, np.float32)], "2^40 tras 40 vueltas")

# ---------------------------------------------------------------- H1: vías rápidas con la forma real distinta
ataque("conv_dinamica_chica", 1,
       modelo([h.make_node("Conv", ["x", "w", "b"], ["c"], pads=[0, 0, 0, 0]), h.make_node("Relu", ["c"], ["y"])],
              [vi("x", TP.FLOAT, [1, 16, "H", "W"])], [vi("y", TP.FLOAT, None)],
              [ini("w", np.ones((32, 16, 3, 3), np.float32) * 0.01), ini("b", np.zeros(32, np.float32))]),
       [np.ones((1, 16, 1, 1), np.float32)], "kernel 3x3 sobre 1x1 sin relleno")
ataque("conv_dinamica_canales", 1,
       modelo([h.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), h.make_node("Relu", ["c"], ["y"])],
              [vi("x", TP.FLOAT, ["N", "C", "H", "W"])], [vi("y", TP.FLOAT, None)],
              [ini("w", np.ones((32, 16, 3, 3), np.float32) * 0.01)]),
       [np.ones((1, 3, 10, 10), np.float32)], "3 canales contra pesos de 16")
ataque("conv_dinamica_rango", 1,
       modelo([h.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), h.make_node("Relu", ["c"], ["y"])],
              [vi("x", TP.FLOAT, None)], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((32, 16, 3, 3), np.float32))]),
       [np.ones((16, 10, 10), np.float32)], "rango 3")
ataque("conv_dw_chica", 1,
       modelo([h.make_node("Conv", ["x", "w"], ["c"], group=16, pads=[0, 0, 0, 0], strides=[2, 2]),
               h.make_node("Relu", ["c"], ["y"])],
              [vi("x", TP.FLOAT, [1, 16, "H", "W"])], [vi("y", TP.FLOAT, None)],
              [ini("w", np.ones((16, 1, 5, 5), np.float32))]),
       [np.ones((1, 16, 2, 2), np.float32)])
ataque("conv_cadena_c16", 1,
       modelo([h.make_node("Conv", ["x", "w1"], ["a"], pads=[1, 1, 1, 1]), h.make_node("Relu", ["a"], ["b"]),
               h.make_node("Conv", ["b", "w2"], ["c"], pads=[1, 1, 1, 1]), h.make_node("Add", ["c", "b"], ["d"]),
               h.make_node("MaxPool", ["d"], ["e"], kernel_shape=[2, 2], strides=[2, 2]),
               h.make_node("Conv", ["e", "w3"], ["y"], pads=[0, 0, 0, 0])],
              [vi("x", TP.FLOAT, [1, 16, "H", "W"])], [vi("y", TP.FLOAT, None)],
              [ini("w1", np.ones((32, 16, 3, 3), np.float32) * 0.01), ini("w2", np.ones((32, 32, 3, 3), np.float32) * 0.01),
               ini("w3", np.ones((16, 32, 3, 3), np.float32) * 0.01)]),
       [np.ones((1, 16, 1, 1), np.float32)], "cadena NCHWc16 con H=W=1")
ataque("matmul_pesos_k_distinto", 1,
       modelo([h.make_node("MatMul", ["a", "w"], ["c"]), h.make_node("Add", ["c", "b"], ["y"])],
              [vi("a", TP.FLOAT, ["N", "K"])], [vi("y", TP.FLOAT, None)],
              [ini("w", np.ones((256, 128), np.float32)), ini("b", np.ones(128, np.float32))]),
       [np.ones((4, 100), np.float32)], "K=100 contra pesos de 256")
ataque("gemm_pesos_k_distinto", 1,
       modelo([h.make_node("Gemm", ["a", "w", "b"], ["y"], transB=1)],
              [vi("a", TP.FLOAT, ["N", "K"])], [vi("y", TP.FLOAT, None)],
              [ini("w", np.ones((128, 256), np.float32)), ini("b", np.ones(128, np.float32))]),
       [np.ones((4, 100), np.float32)])
ataque("layernorm_dinamica", 1,
       modelo([h.make_node("LayerNormalization", ["x", "g", "b"], ["y"], axis=-1)],
              [vi("x", TP.FLOAT, ["N", "D"])], [vi("y", TP.FLOAT, None)],
              [ini("g", np.ones(64, np.float32)), ini("b", np.zeros(64, np.float32))]),
       [np.ones((3, 10), np.float32)], "D=10 contra gamma de 64")
ataque("softmax_dinamica_vacia", 1,
       modelo([h.make_node("Softmax", ["x"], ["y"], axis=-1)], [vi("x", TP.FLOAT, ["N", "D"])], [vi("y", TP.FLOAT, None)]),
       [np.ones((3, 0), np.float32)])
ataque("resize_dinamica_vacia", 1,
       modelo([h.make_node("Resize", ["x", "", "e"], ["y"], mode="nearest")],
              [vi("x", TP.FLOAT, ["N", "C", "H", "W"])], [vi("y", TP.FLOAT, None)], [ini("e", np.array([1, 1, 2, 2], np.float32))]),
       [np.ones((1, 3, 0, 5), np.float32)])

# ---------------------------------------------------------------- H3: anidación de subgrafos
def if_anidado(prof, x="x"):
    """Un If que en cada rama lleva otro If, `prof` niveles."""
    def rama(nivel, sufijo):
        if nivel == 0:
            nodos = [h.make_node("Relu", [x], [f"r{sufijo}"])]
            return h.make_graph(nodos, f"hoja{sufijo}", [], [vi(f"r{sufijo}", TP.FLOAT, None)])
        nodos = [h.make_node("If", ["cond"], [f"o{sufijo}"], then_branch=rama(nivel - 1, sufijo + "t"),
                             else_branch=rama(nivel - 1, sufijo + "e"))] if nivel <= 3 else [
            h.make_node("If", ["cond"], [f"o{sufijo}"], then_branch=rama(nivel - 1, sufijo + "t"),
                        else_branch=h.make_graph([h.make_node("Neg", [x], [f"n{sufijo}"])], "neg", [],
                                                 [vi(f"n{sufijo}", TP.FLOAT, None)]))]
        return h.make_graph(nodos, f"g{sufijo}", [], [vi(f"o{sufijo}", TP.FLOAT, None)])
    return h.make_node("If", ["cond"], ["y"], then_branch=rama(prof - 1, "t"), else_branch=rama(prof - 1, "e"))


for prof in (8, 9, 30):
    ataque(f"if_anidado_{prof}", 3,
           modelo([if_anidado(prof)], [vi("cond", TP.BOOL, []), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
           [np.array(True), np.array([-1, 2, -3, 4], np.float32)])


def loop_anidado(prof):
    def cuerpo(nivel):
        if nivel == 0:
            nodos = [h.make_node("Identity", ["c_in"], ["c_out"]), h.make_node("Add", ["v_in", "uno"], ["v_out"])]
        else:
            nodos = [h.make_node("Identity", ["c_in"], ["c_out"]),
                     h.make_node("Loop", ["dos", "", "v_in"], ["v_out"], body=cuerpo(nivel - 1))]
        return h.make_graph(nodos, f"c{nivel}", [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, []), vi("v_in", TP.FLOAT, None)],
                            [vi("c_out", TP.BOOL, []), vi("v_out", TP.FLOAT, None)])
    return h.make_node("Loop", ["dos", "", "v"], ["y"], body=cuerpo(prof - 1))


ataque("loop_anidado_8", 3,
       modelo([loop_anidado(8)], [vi("v", TP.FLOAT, [1])], [vi("y", TP.FLOAT, None)], [ini("dos", np.array(2, np.int64)), ini("uno", np.ones(1, np.float32))]),
       [np.zeros(1, np.float32)], "2^8 sumas: debe dar 256")
ataque("loop_anidado_lento", 3,
       modelo([loop_anidado(3)], [vi("v", TP.FLOAT, [1])], [vi("y", TP.FLOAT, None)],
              [ini("dos", np.array(1 << 22, np.int64)), ini("uno", np.ones(1, np.float32))]),
       [np.zeros(1, np.float32)], "2^66 iteraciones: DoS de tiempo")

# ---------------------------------------------------------------- H4: grafos inconsistentes
ataque("ciclo", 4,
       modelo([h.make_node("Relu", ["b"], ["a"]), h.make_node("Relu", ["a"], ["b"]), h.make_node("Add", ["x", "a"], ["y"])],
              [vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("autociclo", 4,
       modelo([h.make_node("Add", ["x", "y"], ["y"])], [vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("salida_inexistente", 4,
       modelo([h.make_node("Relu", ["x"], ["a"])], [vi("x", TP.FLOAT, [4])], [vi("nada", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("nombre_duplicado", 4,
       modelo([h.make_node("Relu", ["x"], ["a"]), h.make_node("Neg", ["x"], ["a"])], [vi("x", TP.FLOAT, [4])],
              [vi("a", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("salida_es_entrada", 4,
       modelo([h.make_node("Relu", ["x"], ["x"])], [vi("x", TP.FLOAT, [4])], [vi("x", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("tipos_cruzados_add", 4,
       modelo([h.make_node("Add", ["x", "i"], ["y"])], [vi("x", TP.FLOAT, [4]), vi("i", TP.INT64, [4])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32), i64(1, 2, 3, 4)])
ataque("tipos_cruzados_matmul", 4,
       modelo([h.make_node("MatMul", ["x", "i"], ["y"])], [vi("x", TP.FLOAT, [2, 2]), vi("i", TP.INT64, [2, 2])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones((2, 2), np.float32), np.ones((2, 2), np.int64)])
ataque("tipos_cruzados_conv", 4,
       modelo([h.make_node("Conv", ["x", "w"], ["y"])], [vi("x", TP.INT64, [1, 16, 8, 8])], [vi("y", TP.FLOAT, None)],
              [ini("w", np.ones((16, 16, 3, 3), np.float32))]),
       [np.ones((1, 16, 8, 8), np.int64)])
ataque("entrada_declarada_mal", 4,
       modelo([h.make_node("Conv", ["x", "w"], ["c"]), h.make_node("Relu", ["c"], ["y"])],
              [vi("x", TP.INT64, [1, 16, 8, 8])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((16, 16, 3, 3), np.float32))]),
       [np.ones((1, 16, 8, 8), np.float32)], "declarada int64, llega f32")
ataque("nodo_sin_salidas", 4,
       modelo([h.make_node("Relu", ["x"], []), h.make_node("Neg", ["x"], ["y"])], [vi("x", TP.FLOAT, [4])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("if_cond_vacia", 4,
       modelo([h.make_node("If", ["c"], ["y"],
                           then_branch=h.make_graph([h.make_node("Relu", ["x"], ["r"])], "t", [], [vi("r", TP.FLOAT, None)]),
                           else_branch=h.make_graph([h.make_node("Neg", ["x"], ["n"])], "e", [], [vi("n", TP.FLOAT, None)]))],
              [vi("c", TP.BOOL, [None]), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.zeros(0, bool), np.ones(4, np.float32)])
ataque("if_ramas_desiguales", 4,
       modelo([h.make_node("If", ["c"], ["y", "z"],
                           then_branch=h.make_graph([h.make_node("Relu", ["x"], ["r"])], "t", [], [vi("r", TP.FLOAT, None)]),
                           else_branch=h.make_graph([h.make_node("Neg", ["x"], ["n"])], "e", [], [vi("n", TP.FLOAT, None)]))],
              [vi("c", TP.BOOL, []), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None), vi("z", TP.FLOAT, None)]),
       [np.array(True), np.ones(4, np.float32)])
ataque("loop_max_vacio", 4,
       modelo([h.make_node("Loop", ["m", "", "x"], ["y"], body=h.make_graph(
           [h.make_node("Identity", ["c_in"], ["c_out"]), h.make_node("Neg", ["x_in"], ["x_out"])], "c",
           [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, []), vi("x_in", TP.FLOAT, None)],
           [vi("c_out", TP.BOOL, []), vi("x_out", TP.FLOAT, None)]))],
              [vi("m", TP.INT64, [None]), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.zeros(0, np.int64), np.ones(4, np.float32)])
ataque("loop_cond_cuerpo_vacia", 4,
       modelo([h.make_node("Loop", ["m", "", "x"], ["y"], body=h.make_graph(
           [h.make_node("Constant", [], ["c_out"], value=nh.from_array(np.zeros(0, bool))), h.make_node("Neg", ["x_in"], ["x_out"])], "c",
           [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, []), vi("x_in", TP.FLOAT, None)],
           [vi("c_out", TP.BOOL, None), vi("x_out", TP.FLOAT, None)]))],
              [vi("m", TP.INT64, []), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.array(3, np.int64), np.ones(4, np.float32)])
ataque("loop_cuerpo_sin_salidas", 4,
       modelo([h.make_node("Loop", ["m", "", "x"], ["y"], body=h.make_graph(
           [h.make_node("Identity", ["c_in"], ["c_out"])], "c",
           [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, []), vi("x_in", TP.FLOAT, None)], [vi("c_out", TP.BOOL, [])]))],
              [vi("m", TP.INT64, []), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.array(3, np.int64), np.ones(4, np.float32)])
ataque("loop_cuerpo_sin_entradas", 4,
       modelo([h.make_node("Loop", ["m", "", "x"], ["y"], body=h.make_graph(
           [h.make_node("Constant", [], ["c_out"], value=nh.from_array(np.array(True))),
            h.make_node("Neg", ["x"], ["x_out"])], "c", [], [vi("c_out", TP.BOOL, []), vi("x_out", TP.FLOAT, None)]))],
              [vi("m", TP.INT64, []), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.array(3, np.int64), np.ones(4, np.float32)])
ataque("captura_con_nombre_de_entrada", 4,
       modelo([h.make_node("If", ["c"], ["y"],
                           then_branch=h.make_graph([h.make_node("Relu", ["c"], ["r"])], "t", [], [vi("r", TP.FLOAT, None)]),
                           else_branch=h.make_graph([h.make_node("Neg", ["x"], ["n"])], "e", [], [vi("n", TP.FLOAT, None)]))],
              [vi("c", TP.BOOL, []), vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.array(True), np.ones(4, np.float32)], "la rama lee la condición")
ataque("op_desconocida", 4,
       modelo([h.make_node("NoExiste", ["x"], ["y"])], [vi("x", TP.FLOAT, [4])], [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32)])
ataque("atributo_eje_enorme", 4,
       modelo([h.make_node("Softmax", ["x"], ["y"], axis=(1 << 62))], [vi("x", TP.FLOAT, [2, 4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((2, 4), np.float32)])
ataque("transpose_perm_mala", 4,
       modelo([h.make_node("Transpose", ["x"], ["y"], perm=[0, 0, 5])], [vi("x", TP.FLOAT, [2, 3, 4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((2, 3, 4), np.float32)])
ataque("gather_indice_fuera", 4,
       modelo([h.make_node("Gather", ["x", "i"], ["y"], axis=0)], [vi("x", TP.FLOAT, [4]), vi("i", TP.INT64, [2])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(4, np.float32), i64(1 << 40, -(1 << 62))])
ataque("slice_pasos_extremos", 4,
       modelo([h.make_node("Slice", ["x", "a", "b", "e", "p"], ["y"])],
              [vi("x", TP.FLOAT, [8]), vi("a", TP.INT64, [1]), vi("b", TP.INT64, [1]), vi("e", TP.INT64, [1]), vi("p", TP.INT64, [1])],
              [vi("y", TP.FLOAT, None)]),
       [np.ones(8, np.float32), i64(-(1 << 63)), i64((1 << 63) - 1), i64(0), i64(-(1 << 63))])
ataque("conv_atributos_vacios", 4,
       modelo([h.make_node("Conv", ["x", "w"], ["y"], strides=[0, 0], dilations=[0, 0])], [vi("x", TP.FLOAT, [1, 16, 8, 8])],
              [vi("y", TP.FLOAT, None)], [ini("w", np.ones((16, 16, 3, 3), np.float32))]),
       [np.ones((1, 16, 8, 8), np.float32)])
ataque("conv_grupos_cero", 4,
       modelo([h.make_node("Conv", ["x", "w"], ["y"], group=0)], [vi("x", TP.FLOAT, [1, 16, 8, 8])],
              [vi("y", TP.FLOAT, None)], [ini("w", np.ones((16, 16, 3, 3), np.float32))]),
       [np.ones((1, 16, 8, 8), np.float32)])

# ---------------------------------------------------------------- H5: caché de nodos de los cuerpos If
def if_con_cache():
    """If dentro de un Loop: la rama lee el valor llevado (cambia en cada vuelta) y un peso constante."""
    then_b = h.make_graph([h.make_node("MatMul", ["v_in", "w"], ["mm"]), h.make_node("Add", ["mm", "w0"], ["r"])], "t", [],
                          [vi("r", TP.FLOAT, None)])
    else_b = h.make_graph([h.make_node("Sub", ["v_in", "w0"], ["n"])], "e", [], [vi("n", TP.FLOAT, None)])
    cuerpo = h.make_graph([h.make_node("Identity", ["c_in"], ["c_out"]),
                           h.make_node("If", ["c_in"], ["v_out"], then_branch=then_b, else_branch=else_b)],
                          "c", [vi("it", TP.INT64, []), vi("c_in", TP.BOOL, []), vi("v_in", TP.FLOAT, None)],
                          [vi("c_out", TP.BOOL, []), vi("v_out", TP.FLOAT, None)])
    return h.make_node("Loop", ["m", "", "v"], ["y"], body=cuerpo)


# ---------------------------------------------------------------- hallazgos del fuzzer `ejecutor` y de la revisión
# de la referencia (segunda vuelta): escalares vacíos, formas que salen de dos entradas, bias de Gemm por largo.
def cs(nombre, forma_ent):
    """ConstantOfShape desde una entrada: la forma (y el tensor de cero elementos) llega en ejecución."""
    return h.make_node("ConstantOfShape", [forma_ent], [nombre])


ataque("topk_k_vacio", 4,
       modelo([h.make_node("TopK", ["x", "k"], ["v", "i"])], [vi("x", TP.FLOAT, [4]), vi("k", TP.INT64, [0])],
              [vi("v", TP.FLOAT, None), vi("i", TP.INT64, None)]),
       [np.arange(4, dtype=np.float32), np.zeros(0, np.int64)], "k vacío: índice [0] sobre un tensor vacío")
ataque("nms_max_vacio", 4,
       modelo([h.make_node("NonMaxSuppression", ["b", "s", "m"], ["y"])],
              [vi("b", TP.FLOAT, [1, 2, 4]), vi("s", TP.FLOAT, [1, 1, 2]), vi("m", TP.INT64, [0])], [vi("y", TP.INT64, None)]),
       [np.array([[[0, 0, 1, 1], [0, 0, 2, 2]]], np.float32), np.array([[[0.9, 0.8]]], np.float32), np.zeros(0, np.int64)])
ataque("onehot_prof_vacia", 4,
       modelo([h.make_node("OneHot", ["i", "d", "v"], ["y"])],
              [vi("i", TP.INT64, [3]), vi("d", TP.INT64, [0]), vi("v", TP.FLOAT, [2])], [vi("y", TP.FLOAT, None)]),
       [i64(0, 1, 2), np.zeros(0, np.int64), np.array([0, 1], np.float32)])
ataque("cumsum_eje_vacio", 4,
       modelo([h.make_node("CumSum", ["x", "a"], ["y"])], [vi("x", TP.FLOAT, [4]), vi("a", TP.INT64, [0])],
              [vi("y", TP.FLOAT, None)]),
       [np.arange(4, dtype=np.float32), np.zeros(0, np.int64)])
ataque("pad_valor_vacio", 4,
       modelo([h.make_node("Pad", ["x", "p", "v"], ["y"])],
              [vi("x", TP.FLOAT, [4]), vi("p", TP.INT64, [2]), vi("v", TP.FLOAT, [0])], [vi("y", TP.FLOAT, None)]),
       [np.arange(4, dtype=np.float32), i64(1, 1), np.zeros(0, np.float32)])
ataque("gemm_c_no_transmisible", 1,
       modelo([h.make_node("Gemm", ["a", "b", "c"], ["y"])],
              [vi("a", TP.FLOAT, [3, 4]), vi("b", TP.FLOAT, [4, 5]), vi("c", TP.FLOAT, [3, 4])], [vi("y", TP.FLOAT, None)]),
       [np.ones((3, 4), np.float32), np.ones((4, 5), np.float32), np.ones((3, 4), np.float32)],
       "C [3,4] no se transmite a [3,5]: la referencia indexaba fuera")
_a, _b, _c = (np.arange(16, dtype=np.float32).reshape(4, 4) / 8, np.eye(4, dtype=np.float32),
              np.array([[1], [2], [3], [4]], np.float32))
ataque("gemm_c_columna", 1,
       modelo([h.make_node("Gemm", ["a", "b", "c"], ["y"])],
              [vi("a", TP.FLOAT, [4, 4]), vi("b", TP.FLOAT, [4, 4]), vi("c", TP.FLOAT, [4, 1])], [vi("y", TP.FLOAT, None)]),
       [_a, _b, _c], "C [n,1] con m == n: la vía rápida lo sumaba por columnas (por largo, no por forma)",
       esperado=_a @ _b + _c)
ataque("gemm_cero_elementos_mn", 2,
       modelo([cs("a", "sa"), cs("b", "sb"), h.make_node("Gemm", ["a", "b"], ["y"])],
              [vi("sa", TP.INT64, [2]), vi("sb", TP.INT64, [2])], [vi("y", TP.FLOAT, None)]),
       [i64(G, 0), i64(0, G)], "[2^20,0] x [0,2^20]: cada entrada cabe, la salida (2^40) no")
ataque("matmul_cero_elementos_mn", 2,
       modelo([cs("a", "sa"), cs("b", "sb"), h.make_node("MatMul", ["a", "b"], ["y"])],
              [vi("sa", TP.INT64, [3]), vi("sb", TP.INT64, [3])], [vi("y", TP.FLOAT, None)]),
       [i64(1 << 10, G, 0), i64(1, 0, G)], "lotes·m·n = 2^50 desde dos entradas de cero elementos")
ataque("gridsample_lotes_distintos", 4,
       modelo([h.make_node("GridSample", ["x", "g"], ["y"])],
              [vi("x", TP.FLOAT, [2, 1, 4, 4]), vi("g", TP.FLOAT, [1, 3, 3, 2])], [vi("y", TP.FLOAT, None)], opset=16),
       [np.ones((2, 1, 4, 4), np.float32), np.zeros((1, 3, 3, 2), np.float32)], "la referencia leía la rejilla fuera")
ataque("gridsample_x_vacia_borde", 4,
       modelo([cs("x", "s"), h.make_node("GridSample", ["x", "g"], ["y"], padding_mode="border")],
              [vi("s", TP.INT64, [4]), vi("g", TP.FLOAT, [1, 2, 2, 2])], [vi("y", TP.FLOAT, None)], opset=16),
       [i64(1, 1, 0, 0), np.zeros((1, 2, 2, 2), np.float32)], "clamp(0, -1) hace pánico")
ataque("gridsample_grande", 2,
       modelo([cs("x", "s"), h.make_node("GridSample", ["x", "g"], ["y"])],
              [vi("s", TP.INT64, [4]), vi("g", TP.FLOAT, [1, 64, 64, 2])], [vi("y", TP.FLOAT, None)], opset=16),
       [i64(1, 1 << 30, 0, 0), np.zeros((1, 64, 64, 2), np.float32)], "canales de X por píxeles de la rejilla: 2^42")
ataque("gridsample_salida_vacia", 2,
       modelo([cs("x", "s"), cs("g", "sg"), h.make_node("GridSample", ["x", "g"], ["y"])],
              [vi("s", TP.INT64, [4]), vi("sg", TP.INT64, [4])], [vi("y", TP.FLOAT, None)], opset=16),
       [i64(1, 1 << 28, 0, 1), i64(1, 4, 0, 2)], "salida [1,2^28,4,0] vacía: la vía rápida reservaba 16 GiB de porciones")


# ---------------------------------------------------------------- tercera vuelta: hallazgos del fuzzer
# `ejecutor` (pánicos con ejes vacíos y pendientes que no se transmiten) y geometría de convolución que desborda.
ataque("prelu_pendiente_no_transmisible", 4,
       modelo([h.make_node("PRelu", ["x", "s"], ["y"])], [vi("x", TP.FLOAT, [1, 2, 4, 4]), vi("s", TP.FLOAT, [3, 1, 1])],
              [vi("y", TP.FLOAT, None)]),
       [-np.ones((1, 2, 4, 4), np.float32), np.ones((3, 1, 1), np.float32)], "la referencia indexaba la pendiente fuera")
ataque("prelu_x_vacia", 1,
       modelo([cs("x", "sx"), h.make_node("PRelu", ["x", "s"], ["y"])], [vi("sx", TP.INT64, [4]), vi("s", TP.FLOAT, [1, 2, 1, 1])],
              [vi("y", TP.FLOAT, None)]),
       [i64(1, 2, 0, 4), np.ones((1, 2, 1, 1), np.float32)], "planos de 0 píxeles: la vía rápida partía en trozos de 0")
ataque("topk_x_vacia", 4,
       modelo([cs("x", "sx"), h.make_node("TopK", ["x", "k"], ["v", "i"])], [vi("sx", TP.INT64, [2]), vi("k", TP.INT64, [1])],
              [vi("v", TP.FLOAT, None), vi("i", TP.INT64, None)]),
       [i64(3, 0), i64(0)], "X vacía con k = 0: tomaba el primer valor como relleno")
for _modo in ("reflect", "edge"):
    ataque(f"pad_{_modo}_eje_vacio", 4,
           modelo([cs("x", "sx"), h.make_node("Pad", ["x", "p"], ["y"], mode=_modo)], [vi("sx", TP.INT64, [2]), vi("p", TP.INT64, [4])],
                  [vi("y", TP.FLOAT, None)]),
           [i64(0, 3), i64(1, 0, 1, 0)], "copiar desde un eje vacío: índice -2 o clamp(0, -1)")
ataque("convtrans_kernel_cero", 4,
       modelo([h.make_node("ConvTranspose", ["x", "w"], ["y"])],
              [vi("x", TP.FLOAT, [1, 1, 4, 4])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((1, 1, 0, 1), np.float32))]),
       [np.ones((1, 1, 4, 4), np.float32)], "k − 1 con k = 0 desborda (pánico con overflow-checks, basura sin ellos)")
ataque("conv_dilacion_desborda", 2,
       modelo([h.make_node("Conv", ["x", "w"], ["y"], dilations=[1 << 62, 1])],
              [vi("x", TP.FLOAT, [1, 1, 4, 4])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((1, 1, 5, 1), np.float32))]),
       [np.ones((1, 1, 4, 4), np.float32)], "d·(k−1)+1 = 2^64+1 vuelve a 1: la ventana «cabe» y la salida es basura")


for _op in ("MaxPool", "AveragePool"):
    ataque(f"{_op.lower()}_nucleo_enorme_same", 2,
           modelo([h.make_node(_op, ["x"], ["y"], kernel_shape=[2, (1 << 31) - 1], auto_pad="SAME_UPPER")],
                  [vi("x", TP.FLOAT, [1, 8, 6, 6])], [vi("y", TP.FLOAT, None)]),
           [np.arange(288, dtype=np.float32).reshape(1, 8, 6, 6)],
           "núcleo de 2^31 sin datos detrás: SAME lo hace caber a fuerza de relleno y se recorría entero (no terminaba)")


# Cuarta vuelta del fuzzer: tramos de Split que dan la vuelta, pasos de Slice que desbordan y umbrales vacíos.
ataque("split_tramos_dan_la_vuelta", 4,
       modelo([cs("x", "sx"), h.make_node("Split", ["x", "t"], ["a", "b"], axis=1)], [vi("sx", TP.INT64, [2]), vi("t", TP.INT64, [2])],
              [vi("a", TP.FLOAT, None), vi("b", TP.FLOAT, None)]),
       [i64(2, 0), i64(1, -1)], "1 + (2^64 − 1) «suma» 0: el segundo tramo medía 2^64 − 1")
ataque("split_num_outputs_enorme", 2,
       modelo([h.make_node("Split", ["x"], ["a", "b"], axis=0, num_outputs=1 << 40)], [vi("x", TP.FLOAT, [4])],
              [vi("a", TP.FLOAT, None), vi("b", TP.FLOAT, None)], opset=18),
       [np.arange(4, dtype=np.float32)], "num_outputs = 2^40 reservaba 2^40 tramos")
ataque("slice_paso_enorme", 4,
       modelo([h.make_node("Slice", ["x", "i", "f", "e", "p"], ["y"])],
              [vi("x", TP.INT64, [31]), vi("i", TP.INT64, [1]), vi("f", TP.INT64, [1]), vi("e", TP.INT64, [1]), vi("p", TP.INT64, [1])],
              [vi("y", TP.INT64, None)]),
       [np.arange(31, dtype=np.int64), i64(3), i64((1 << 63) - 1), i64(0), i64((1 << 63) - 1)], "3 + (2^63 − 1) da la vuelta y vuelve a entrar")
ataque("slice_eje_vacio_paso_negativo", 4,
       modelo([cs("x", "sx"), h.make_node("Slice", ["x", "i", "f", "e", "p"], ["y"])],
              [vi("sx", TP.INT64, [2]), vi("i", TP.INT64, [1]), vi("f", TP.INT64, [1]), vi("e", TP.INT64, [1]), vi("p", TP.INT64, [1])],
              [vi("y", TP.FLOAT, None)]),
       [i64(3, 0), i64(-1), i64(-10), i64(1), i64(-1)], "clamp(0, −1) sobre un eje vacío")
ataque("nms_umbral_vacio", 4,
       modelo([h.make_node("NonMaxSuppression", ["b", "s", "m", "u", "p"], ["y"])],
              [vi("b", TP.FLOAT, [1, 2, 4]), vi("s", TP.FLOAT, [1, 1, 2]), vi("m", TP.INT64, [1]), vi("u", TP.FLOAT, [1]),
               vi("p", TP.FLOAT, [0])], [vi("y", TP.INT64, None)]),
       [np.array([[[0, 0, 1, 1], [0, 0, 2, 2]]], np.float32), np.array([[[0.9, 0.8]]], np.float32), i64(10),
        np.array([0.5], np.float32), np.zeros(0, np.float32)], "score_threshold vacío: v[0]")


# Quinta vuelta: Pad con `axes` y pads cortos, Pow de un escalar por un exponente [1], -1 de Reshape cuyo resto
# desborda al inferir y kernel_shape de ConvTranspose distinto de los pesos.
ataque("pad_ejes_pads_cortos", 4,
       modelo([h.make_node("Pad", ["x", "p", "", "a"], ["y"])],
              [vi("x", TP.FLOAT, [2, 3]), vi("p", TP.INT64, [2]), vi("a", TP.INT64, [2])], [vi("y", TP.FLOAT, None)], opset=18),
       [np.ones((2, 3), np.float32), i64(1, 1), i64(0, 1)], "2 ejes y 2 pads: leía pads[k + j] fuera")
ataque("pow_escalar_exponente_1", 1,
       modelo([h.make_node("Pow", ["x", "e"], ["y"])], [vi("x", TP.FLOAT, [])], [vi("y", TP.FLOAT, None)],
              [ini("e", np.array([2.0], np.float32))]),
       [np.array(3.0, np.float32)], "la vía rápida daba forma [] y la referencia (y ONNX) [1]", esperado=np.array([9.0], np.float32))
ataque("reshape_resto_desborda", 4,
       modelo([h.make_node("Reshape", ["x", "s"], ["y"])], [vi("x", TP.FLOAT, [1, 8, 6, 6])], [vi("y", TP.FLOAT, None)],
              [ini("s", i64(0, -1, (1 << 63) - 1, 8, 15))]),
       [np.ones((1, 8, 6, 6), np.float32)], "el producto del resto desbordaba al inferir la forma")
ataque("convtrans_kernel_shape_distinto", 4,
       modelo([h.make_node("ConvTranspose", ["x", "w"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
              [vi("x", TP.FLOAT, [1, 2, 4, 4])], [vi("y", TP.FLOAT, None)], [ini("w", np.ones((2, 2, 2, 64), np.float32))]),
       [np.ones((1, 2, 4, 4), np.float32)], "kernel_shape [2,2] con pesos de 2×64: Conv lo rechaza, ConvTranspose no")


w = (np.arange(16, dtype=np.float32).reshape(4, 4) / 16.0)
ataque("if_cache_en_loop", 5,
       modelo([if_con_cache()], [vi("m", TP.INT64, []), vi("v", TP.FLOAT, [1, 4])], [vi("y", TP.FLOAT, None)],
              [ini("w", w), ini("w0", np.full((1, 4), 0.5, np.float32))]),
       [np.array(5, np.int64), np.array([[1, 2, 3, 4]], np.float32)], "comparar con numpy")


def esperado_if_cache(m, v):
    for _ in range(int(m)):
        v = v @ w + 0.5
    return v


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    lista = []
    for a in ATAQUES:
        nombre = a["nombre"]
        ruta = os.path.join(out, nombre + ".onnx")
        onnx.save(a["modelo"], ruta)
        ents = []
        for k, e in enumerate(a["entradas"]):
            p = os.path.join(out, f"{nombre}_{k}.npy")
            e = np.asarray(e)
            np.save(p, e.astype(np.int64) if e.dtype == bool else e)  # el motor guarda bool como i64
            ents.append(p)
        item = {"nombre": nombre, "hipotesis": a["hipotesis"], "modelo": ruta, "entradas": ents, "nota": a["nota"]}
        esp = esperado_if_cache(*a["entradas"]) if nombre == "if_cache_en_loop" else a["esperado"]
        if esp is not None:
            np.save(os.path.join(out, nombre + "_esperado.npy"), np.asarray(esp, np.float32))
        lista.append(item)
    with open(os.path.join(out, "ataques.json"), "w", encoding="utf-8") as f:
        json.dump(lista, f, indent=1, ensure_ascii=False)
    print(f"{len(lista)} ataques en {out}")


if __name__ == "__main__":
    main()
