r"""Genera con ONNX Runtime 1.31 los casos de `crates/ejecutor/tests/precision_bf16/casos.rs`: Conv 1x1 y 3x3 (con tallo de 3
canales que se queda en f32, depthwise intercalado), MatMul con `B` constante (K impar, lote) y Gemm (transB, alfa/beta, sesgo).
Todo sintético.  Requisitos: `numpy`, `onnx` y `onnxruntime==1.31`.
Uso:  python -I herramientas/casos_bf16.py > crates/ejecutor/tests/precision_bf16/casos.rs"""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(23)
F = TensorProto.FLOAT


def r(*forma, s=1.0):
    return np.round(rng.normal(0, s, forma), 2).astype(np.float32)


def modelo(nodos, entradas, inits, salidas):
    g = helper.make_graph(nodos, "g", [helper.make_tensor_value_info(n, F, s) for n, s in entradas],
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


def caso(nombre, m, feed):
    sal = correr(m, feed)
    ents = ", ".join(f'("{k}", vec!{list(v.shape)}, \'F\', {lista(v)})' for k, v in feed.items())
    sals = ", ".join(f"(vec!{list(s.shape)}, {lista(s)})" for s in sal)
    casos.append(f'    Caso {{ nombre: "{nombre}", modelo: {bytes_rs(m.SerializeToString())}, entradas: vec![{ents}], salidas: vec![{sals}] }},')


def conv(nombre_in, nombre_out, w, b, k, s=1, p=0, grupo=1):
    return helper.make_node("Conv", [nombre_in, w, b], [nombre_out], kernel_shape=[k, k], strides=[s, s], pads=[p, p, p, p], group=grupo)


# 1) Conv 1x1 + Relu, 32 -> 48 en 8x8
caso("conv1x1_relu", modelo([conv("x", "y0", "w", "b", 1), helper.make_node("Relu", ["y0"], ["y"])], [("x", [1, 32, 8, 8])],
     {"w": r(48, 32, 1, 1, s=0.3), "b": r(48, s=0.1)}, ["y"]), {"x": r(1, 32, 8, 8)})
# 2) tallo de 3 canales (f32) -> 3x3 s2 -> depthwise 3x3 -> 1x1
caso("tallo_3x3_dw_1x1", modelo([conv("x", "a", "w1", "b1", 3, 2, 1), helper.make_node("Relu", ["a"], ["a1"]),
     conv("a1", "c", "w2", "b2", 3, 1, 1, 16), helper.make_node("Relu", ["c"], ["c1"]), conv("c1", "y", "w3", "b3", 1)],
     [("x", [1, 3, 20, 20])], {"w1": r(16, 3, 3, 3, s=0.3), "b1": r(16, s=0.1), "w2": r(16, 1, 3, 3, s=0.3), "b2": r(16, s=0.1), "w3": r(40, 16, 1, 1, s=0.3), "b3": r(40, s=0.1)}, ["y"]),
     {"x": r(1, 3, 20, 20)})
# 3) 3x3 stride 2 con relleno, 16 -> 32 en 9x9, lote 2
caso("conv3x3_s2_lote2", modelo([conv("x", "y", "w", "b", 3, 2, 1)], [("x", [2, 16, 9, 9])], {"w": r(32, 16, 3, 3, s=0.2), "b": r(32, s=0.1)}, ["y"]), {"x": r(2, 16, 9, 9)})
# 4) MatMul con B constante, K impar, A de rango 3
caso("matmul_const_k_impar", modelo([helper.make_node("MatMul", ["x", "b"], ["y"])], [("x", [2, 5, 131])], {"b": r(131, 100, s=0.2)}, ["y"]), {"x": r(2, 5, 131)})
# 5) MatMul + sesgo (como en un Linear exportado)
caso("matmul_mas_sesgo", modelo([helper.make_node("MatMul", ["x", "b"], ["m"]), helper.make_node("Add", ["m", "c"], ["y"])], [("x", [1, 7, 64])],
     {"b": r(64, 80, s=0.2), "c": r(80, s=0.1)}, ["y"]), {"x": r(1, 7, 64)})
# 6) Gemm transB con sesgo [N]
caso("gemm_transb_sesgo", modelo([helper.make_node("Gemm", ["x", "b", "c"], ["y"], transB=1)], [("x", [3, 70])], {"b": r(64, 70, s=0.2), "c": r(64, s=0.1)}, ["y"]), {"x": r(3, 70)})
# 7) Gemm con alfa, beta y C de [M, N]
caso("gemm_alfa_beta_c_mn", modelo([helper.make_node("Gemm", ["x", "b", "c"], ["y"], alpha=0.5, beta=2.0)], [("x", [4, 90])], {"b": r(90, 64, s=0.2), "c": r(4, 64, s=0.1)}, ["y"]), {"x": r(4, 90)})
print("// Generado por herramientas/casos_bf16.py con ONNX Runtime 1.31 (no editar a mano).")
print("use super::Caso;\n\npub fn casos() -> Vec<Caso> {\n    vec![")
print("\n".join(casos))
print("    ]\n}")
