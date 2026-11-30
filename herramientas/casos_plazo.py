"""Modelos chicos para `crates/ejecutor/tests/plazo_en_operaciones_caras/`: operaciones cuyo costo no lo ponen los datos
sino un atributo o el producto de varias entradas, y que no miraban `TESELA_PLAZO_MS` (al plegar ni al ejecutar), más el
Einsum cuya salida se reservaba sin comprobar su forma y el ConstantOfShape con la forma de salida declarada mentirosa.

Requisitos: `onnx`.
Uso: python -I herramientas/casos_plazo.py [--semillas CARPETA]
     (con --semillas escribe además cada modelo como .onnx, para darlos al fuzz `ejecutor` con TESELA_MODELOS=CARPETA)
"""
import os
import sys

from onnx import TensorProto as TP
from onnx import helper as h

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "crates", "ejecutor", "tests", "plazo_en_operaciones_caras", "modelos.rs")


def vi(n, t, f):
    return h.make_tensor_value_info(n, t, f)


def modelo(nodos, ent, sal):
    g = h.make_graph(nodos, "plazo", ent, sal)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    return m.SerializeToString()


def forma(nombre, dims):
    return h.make_node("Constant", [], [nombre], value=h.make_tensor(nombre + "_v", TP.INT64, [len(dims)], dims))


def lleno(nombre, dims, v=1.0):
    return [forma(nombre + "_f", dims), h.make_node("ConstantOfShape", [nombre + "_f"], [nombre], value=h.make_tensor("v", TP.FLOAT, [1], [v]))]


def escalar_i64(nombre, v):
    return h.make_node("Constant", [], [nombre], value=h.make_tensor(nombre + "_v", TP.INT64, [1], [v]))


def escalar_f32(nombre, v):
    return h.make_node("Constant", [], [nombre], value=h.make_tensor(nombre + "_v", TP.FLOAT, [1], [v]))


D = [vi("d", TP.FLOAT, [1])]
Y = [vi("y", TP.FLOAT, None)]
MODELOS = {}

# Einsum de tres operandos constantes [1024]: 2^30 pasos al plegar, para una salida escalar.
MODELOS["EINSUM_CONSTANTE"] = modelo(lleno("a", [1024]) + [h.make_node("Einsum", ["a", "a", "a"], ["e"], equation="i,j,k->"), h.make_node("Add", ["e", "d"], ["y"])], D, Y)
# El mismo en la ejecución: la entrada es `a`.
MODELOS["EINSUM_ENTRADA"] = modelo([h.make_node("Einsum", ["a", "a", "a"], ["y"], equation="i,j,k->")], [vi("a", TP.FLOAT, [1024])], Y)
# "i,j->ij" de dos [2^20]: 2^40 elementos de salida (8 TiB en f64), que se reservaban antes de comprobar la forma.
MODELOS["EINSUM_EXTERIOR"] = modelo([h.make_node("Einsum", ["a", "a"], ["y"], equation="i,j->ij")], [vi("a", TP.FLOAT, [1 << 20])], Y)
# MaxPool de X constante 64x64 con núcleo 1500 y relleno 1499: (64·1500)^2 = 9.2·10^9 comparaciones al plegar.
MODELOS["POOL_CONSTANTE"] = modelo(
    lleno("x", [1, 1, 64, 64]) + [h.make_node("MaxPool", ["x"], ["p"], kernel_shape=[1500, 1500], pads=[1499] * 4, strides=[1, 1]), h.make_node("Add", ["p", "d"], ["y"])],
    D, Y)
# El mismo en la ejecución (ruta rápida: MaxPoolRapida): núcleo 6000, 1.5·10^11 comparaciones.
MODELOS["POOL_ENTRADA"] = modelo([h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[6000, 6000], pads=[5999] * 4, strides=[1, 1])], [vi("x", TP.FLOAT, [1, 1, 64, 64])], Y)
# NonMaxSuppression de n cajas que no se tapan: n^2/2 IoU.
MODELOS["NMS_ENTRADA"] = modelo(
    [escalar_i64("m", 1 << 30), escalar_f32("u", 0.5), h.make_node("NonMaxSuppression", ["b", "s", "m", "u"], ["y"])],
    [vi("b", TP.FLOAT, [1, None, 4]), vi("s", TP.FLOAT, [1, 1, None])], [vi("y", TP.INT64, None)])
# LSTM de 1024 de estado oculto: 4.2·10^6 MAC por paso; la entrada da los pasos.
HID = 1024
MODELOS["LSTM_ENTRADA"] = modelo(
    lleno("w", [1, 4 * HID, 1], 0.01) + lleno("r", [1, 4 * HID, HID], 0.001) + [h.make_node("LSTM", ["x", "w", "r"], ["y"], hidden_size=HID)],
    [vi("x", TP.FLOAT, [None, 1, 1])], Y)
# LSTM rápida: reservaba la salida [seq, 1, 1, hid] sin comprobar su forma; con 2^20 pasos y hid 4096 son 2^32 f32.
MODELOS["LSTM_SALIDA_ENORME"] = modelo(
    lleno("w", [1, 4 * 4096, 1], 0.01) + lleno("r", [1, 4 * 4096, 4096], 0.001) + [h.make_node("LSTM", ["x", "w", "r"], ["y"], hidden_size=4096)],
    [vi("x", TP.FLOAT, [None, 1, 1])], Y)
# LRN: la ventana (`size`) es un atributo; con [1, 65536, 1, 1] y size 131071 son 2^32 sumas en un solo nodo.
MODELOS["LRN_ENTRADA"] = modelo([h.make_node("LRN", ["x"], ["y"], size=131071)], [vi("x", TP.FLOAT, [1, None, 1, 1])], Y)
# ConstantOfShape [2^27] con la salida del grafo DECLARADA [1]: sin inferencia previa (compilador del rec), el plegado
# tomaba la forma declarada como cierta y lo evaluaba entero (512 MiB) para descartarlo.
MODELOS["CONSTANTE_DECLARADA_CHICA"] = modelo(lleno("y", [1 << 27]), [], [vi("y", TP.FLOAT, [1])])


def main():
    with open(SALIDA, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Generado por herramientas/casos_plazo.py: no editar a mano.\n")
        for nombre, b in MODELOS.items():
            f.write(f"pub const {nombre}: &[u8] = &[{', '.join(str(x) for x in b)}];\n")
    if "--semillas" in sys.argv:
        dest = sys.argv[sys.argv.index("--semillas") + 1]
        os.makedirs(dest, exist_ok=True)
        for nombre, b in MODELOS.items():
            with open(os.path.join(dest, nombre.lower() + ".onnx"), "wb") as f:
                f.write(b)
    print("ok", {k: len(v) for k, v in MODELOS.items()})


if __name__ == "__main__":
    main()
