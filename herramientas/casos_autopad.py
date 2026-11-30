"""genera con ONNX Runtime los casos de `auto_pad` de `crates/ops_ref/tests/auto_pad/` (Conv, MaxPool, AveragePool;
SAME_UPPER, SAME_LOWER, VALID, NOTSET; stride 1 y 2; tamaños pares e impares; dilatación). Imprime el cuerpo de `CASOS`.
Requisitos: `numpy`, `onnx` y `onnxruntime==1.31`.
Uso: python -I herramientas/casos_autopad.py > casos.rs"""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

rng = np.random.default_rng(7)


def correr(op, attrs, x, w=None):
    ins = ["x"] + (["w"] if w is not None else [])
    nodo = helper.make_node(op, ins, ["y"], **attrs)
    g = helper.make_graph(
        [nodo], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [onnx.numpy_helper.from_array(w, "w")] if w is not None else [],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return s.run(None, {"x": x})[0]


def lista(a):
    return "&[" + ", ".join(f"{float(v):.1f}" if float(v) == int(v) else repr(float(v)) for v in a.ravel()) + "]"


casos = []
for (h, w_) in [(5, 6), (6, 7)]:
    x = rng.integers(-4, 5, (1, 1, h, w_)).astype(np.float32)
    for auto in ["SAME_UPPER", "SAME_LOWER", "VALID", "NOTSET"]:
        for k, s, d in [((3, 3), (2, 2), (1, 1)), ((2, 2), (1, 1), (1, 1)), ((3, 2), (2, 1), (1, 1)), ((3, 3), (1, 1), (2, 2)), ((1, 1), (2, 2), (1, 1))]:
            wt = rng.integers(-2, 3, (3, 1, k[0], k[1])).astype(np.float32)
            at = dict(kernel_shape=list(k), strides=list(s), dilations=list(d), auto_pad=auto)
            if auto == "NOTSET":
                at["pads"] = [1, 0, 0, 1]
            try:
                y = correr("Conv", at, x, wt)
            except Exception:
                continue
            casos.append(("Conv", auto, k, s, d, 0, x, wt, y))
        for k, s in [((3, 3), (2, 2)), ((2, 2), (1, 1)), ((3, 2), (2, 1))]:
            for op in ["MaxPool", "AveragePool"]:
                for cip in ([0, 1] if op == "AveragePool" else [0]):
                    at = dict(kernel_shape=list(k), strides=list(s), auto_pad=auto)
                    if op == "AveragePool":
                        at["count_include_pad"] = cip
                    if auto == "NOTSET":
                        at["pads"] = [1, 0, 0, 1]
                    try:
                        y = correr(op, at, x)
                    except Exception:
                        continue
                    casos.append((op, auto, k, s, (1, 1), cip, x, None, y))

print("// Generado por herramientas/casos_autopad.py con ONNX Runtime 1.31 (no editar a mano).")
print("use super::Caso;\n")
print("pub fn casos() -> Vec<Caso> {\n    vec![")
for (op, auto, k, s, d, cip, x, wt, y) in casos:
    print(f"        Caso {{ op: \"{op}\", auto: \"{auto}\", k: [{k[0]}, {k[1]}], s: [{s[0]}, {s[1]}], d: [{d[0]}, {d[1]}], cip: {cip}, "
          f"xf: [{x.shape[1]}, {x.shape[2]}, {x.shape[3]}], x: {lista(x)}, wf: &{list(wt.shape) if wt is not None else []}, w: {lista(wt) if wt is not None else '&[]'}, "
          f"yf: &{list(y.shape[1:])}, y: {lista(y)} }},")
print("    ]\n}")
