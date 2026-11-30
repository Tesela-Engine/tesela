r"""Genera con ONNX Runtime 1.31 los casos de `crates/ejecutor/tests/conv1d_lstm_contra_ort/casos.rs`: Conv de una dimensión
(reescrita a 2D por `ir::conv1d_a_2d`) y LSTM (bidireccional con `sequence_lens`, `layout` 1). Todo sintético.
Requisitos: `numpy`, `onnx` y `onnxruntime==1.31`.
Uso:  python -I herramientas/casos_conv1d_lstm.py > crates/ejecutor/tests/conv1d_lstm_contra_ort/casos.rs"""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(11)
F = TensorProto.FLOAT


def r(*forma):
    return np.round(rng.normal(0, 1, forma), 2).astype(np.float32)


def modelo(nodos, entradas, inits, salidas):
    g = helper.make_graph(nodos, "g", [helper.make_tensor_value_info(n, t, s) for n, t, s in entradas],
                          [helper.make_tensor_value_info(n, F, None) for n in salidas], [numpy_helper.from_array(v, k) for k, v in inits.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    return m


def correr(m, feed):
    so = ort.SessionOptions(); so.log_severity_level = 3
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(None, feed)


def lista(a):
    return "&[" + ", ".join(repr(float(v)) for v in np.asarray(a, np.float64).ravel()) + "]"


def bytes_rs(b):
    return "&[" + ",".join(str(x) for x in b) + "]"


casos = []


def anotar(nombre, m, feed, salidas, sal=None):
    sal = correr(m, feed) if sal is None else sal
    ents = []
    for k, v in feed.items():
        kind = "I" if v.dtype.kind == "i" else "F"
        ents.append("(\"%s\", vec!%s, '%s', %s)" % (k, list(v.shape), kind, lista(v)))
    casos.append(f'    Caso {{ nombre: "{nombre}", modelo: {bytes_rs(m.SerializeToString())}, entradas: vec![{", ".join(ents)}], '
                 f'salidas: vec![{", ".join(f"(vec!{list(s.shape)}, {lista(s)})" for s in sal)}] }},')


# A: conv1d con relleno, stride 2 y sesgo
x = r(1, 3, 11); w = r(4, 3, 3); b = r(4)
m = modelo([helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1], strides=[2])], [("x", F, list(x.shape))], {"w": w, "b": b}, ["y"])
anotar("conv1d_k3_s2_p1_sesgo", m, {"x": x}, ["y"])
# B: conv1d depthwise con dilatación y relleno asimétrico, lote 2
x = r(2, 3, 9); w = r(3, 1, 3)
m = modelo([helper.make_node("Conv", ["x", "w"], ["y"], pads=[2, 1], dilations=[2], group=3)], [("x", F, list(x.shape))], {"w": w}, ["y"])
anotar("conv1d_depthwise_dilatada", m, {"x": x}, ["y"])
# C: conv1d - Relu - conv1d (la ruta rápida fusiona)
x = r(1, 2, 16); w1 = r(5, 2, 3); b1 = r(5); w2 = r(3, 5, 1); b2 = r(3)
m = modelo([helper.make_node("Conv", ["x", "w1", "b1"], ["h"], pads=[1, 1]), helper.make_node("Relu", ["h"], ["a"]),
            helper.make_node("Conv", ["a", "w2", "b2"], ["y"])], [("x", F, list(x.shape))], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, ["y"])
anotar("conv1d_relu_conv1d", m, {"x": x}, ["y"])
# D: LSTM bidireccional, sesgo, estados iniciales y sequence_lens
seq, lote, ent, hid, dirs = 5, 2, 2, 3, 2
x = r(seq, lote, ent); W = r(dirs, 4 * hid, ent); R = r(dirs, 4 * hid, hid); B = r(dirs, 8 * hid)
h0 = r(dirs, lote, hid); c0 = r(dirs, lote, hid); lens = np.array([5, 3], np.int32)
nodo = helper.make_node("LSTM", ["x", "W", "R", "B", "lens", "h0", "c0"], ["Y", "Yh", "Yc"], hidden_size=hid, direction="bidirectional")
m = modelo([nodo], [("x", F, list(x.shape)), ("lens", TensorProto.INT32, [lote]), ("h0", F, list(h0.shape)), ("c0", F, list(c0.shape))],
           {"W": W, "R": R, "B": B}, ["Y", "Yh", "Yc"])
anotar("lstm_bidireccional_lens", m, {"x": x, "lens": lens.astype(np.int32), "h0": h0, "c0": c0}, ["Y", "Yh", "Yc"])
# E: LSTM hacia atrás con layout 1 y puentes (peepholes)
seq, lote, ent, hid = 4, 2, 3, 2
x = r(lote, seq, ent); W = r(1, 4 * hid, ent); R = r(1, 4 * hid, hid); P = r(1, 3 * hid)
nodo = helper.make_node("LSTM", ["x", "W", "R", "", "", "", "", "P"], ["Y", "Yh", "Yc"], hidden_size=hid, direction="reverse", layout=1)
m = modelo([nodo], [("x", F, list(x.shape))], {"W": W, "R": R, "P": P}, ["Y", "Yh", "Yc"])
# ORT no implementa layout=1: el esperado sale del mismo cálculo con layout 0 y los ejes permutados a mano.
nodo0 = helper.make_node("LSTM", ["x", "W", "R", "", "", "", "", "P"], ["Y", "Yh", "Yc"], hidden_size=hid, direction="reverse")
m0 = modelo([nodo0], [("x", F, [seq, lote, ent])], {"W": W, "R": R, "P": P}, ["Y", "Yh", "Yc"])
y0, h0_, c0_ = correr(m0, {"x": x.transpose(1, 0, 2).copy()})
esperado = [y0.transpose(2, 0, 1, 3).copy(), h0_.transpose(1, 0, 2).copy(), c0_.transpose(1, 0, 2).copy()]
anotar("lstm_reverse_layout1_peepholes", m, {"x": x}, ["Y", "Yh", "Yc"], sal=esperado)

# F: Pow con exponente 2, 3 y 0.5 (ruta rápida) y exponente entero
x = np.round(np.abs(r(2, 3, 5)) + 0.1, 2).astype(np.float32)
for nombre, e in (("pow_2", 2.0), ("pow_3", 3.0), ("pow_media", 0.5)):
    m = modelo([helper.make_node("Pow", ["x", "e"], ["y"])], [("x", F, list(x.shape))], {"e": np.array(e, np.float32)}, ["y"])
    anotar(nombre, m, {"x": x}, ["y"])
# G: Conv - Clip(0, 6) (relu6 fusionado en el epílogo) con valores que saturan por ambos lados
x = r(1, 2, 6, 6) * 4; w = r(3, 2, 3, 3); b = r(3)
m = modelo([helper.make_node("Conv", ["x", "w", "b"], ["h"], pads=[1, 1, 1, 1]), helper.make_node("Clip", ["h", "lo", "hi"], ["y"])],
           [("x", F, list(x.shape))], {"w": w, "b": b, "lo": np.array(0.0, np.float32), "hi": np.array(6.0, np.float32)}, ["y"])
anotar("conv_clip_0_6", m, {"x": x}, ["y"])
# H: Softmax de un eje corto (el umbral libre de los grafos sin TopK)
x = r(3, 7)
m = modelo([helper.make_node("Softmax", ["x"], ["y"], axis=-1)], [("x", F, list(x.shape))], {}, ["y"])
anotar("softmax_corto", m, {"x": x}, ["y"])

# I: Expand con rango mayor, Slice con paso negativo y DepthToSpace en los dos modos (rutas de movimiento de datos)
x = r(2, 1, 3)
m = modelo([helper.make_node("Expand", ["x", "f"], ["y"])], [("x", F, list(x.shape))], {"f": np.array([2, 2, 4, 3], np.int64)}, ["y"])
anotar("expand_rango_mayor", m, {"x": x}, ["y"])
x = r(2, 5, 6)
m = modelo([helper.make_node("Slice", ["x", "i", "f", "a", "p"], ["y"])], [("x", F, list(x.shape))],
           {"i": np.array([4, 1], np.int64), "f": np.array([0, 6], np.int64), "a": np.array([1, 2], np.int64), "p": np.array([-2, 2], np.int64)}, ["y"])
anotar("slice_paso_negativo", m, {"x": x}, ["y"])
x = r(1, 8, 2, 3)
for modo in ("DCR", "CRD"):
    m = modelo([helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode=modo)], [("x", F, list(x.shape))], {}, ["y"])
    anotar("depth_to_space_" + modo.lower(), m, {"x": x}, ["y"])

# J: Transpose de un peso mayor de 65 536 elementos (se pliega al compilar) y MatMul (lm_head)
w = np.zeros((257, 257), np.float32)
w[np.arange(257), (np.arange(257) * 7) % 257] = np.round(rng.normal(0, 1, 257), 2)
w[3, 5] = 1.5; w[200, 4] = -2.0
x = r(2, 257)
m = modelo([helper.make_node("Transpose", ["w"], ["wt"], perm=[1, 0]), helper.make_node("MatMul", ["x", "wt"], ["y"])],
           [("x", F, list(x.shape))], {"w": w}, ["y"])
anotar("transpose_peso_grande_matmul", m, {"x": x}, ["y"])

print("// Generado por herramientas/casos_conv1d_lstm.py con ONNX Runtime 1.31 (no editar a mano).")
print("use super::Caso;\n\npub fn casos() -> Vec<Caso> {\n    vec![")
print("\n".join(casos))
print("    ]\n}")
