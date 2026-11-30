"""Genera los casos de la suite de nodos de ONNX (los que en el repo de ONNX están en backend/test/data/node).

El paquete `onnx` pip ya no trae esos datos: se regeneran desde `onnx.backend.test.case.node` (los mismos casos que usa
la suite oficial). Cada caso queda como carpeta con `model.onnx`, `input_K.npy`, `output_K.npy` y `tol.txt`
(`rtol atol`). Se aplican las dos familias del motor: enteros y booleanos como int64; f16/f64 como float32.
Los casos con cadenas, complejos, secuencias u opcionales se omiten y se anotan en `omitidos.tsv`.

Requisitos: `numpy` y `onnx`.
Uso: python -I herramientas/casos_nodos.py DIRECTORIO_SALIDA   y después   tesela suite DIRECTORIO_SALIDA [filtro]
"""
import os, sys, json
import numpy as np
import onnx
from onnx.backend.test.case import node as casos_nodo
import onnx.backend.test.case.node.abs  # noqa: F401  (importa los módulos de casos)
from onnx.backend.test.case.utils import import_recursive

salida = sys.argv[1]
os.makedirs(salida, exist_ok=True)
import_recursive(casos_nodo)
casos = casos_nodo.collect_testcases()


def convertir(a):
    if not isinstance(a, np.ndarray):
        return None
    k = a.dtype.kind
    if k in "iu":
        return a.astype(np.int64, order="C")
    if k == "b":
        return a.astype(np.int64, order="C")
    if k == "f":
        return a.astype(np.float32, order="C")
    if a.dtype.name in ("bfloat16", "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        return a.astype(np.float32, order="C")
    return None


omitidos = []
n_ok = 0
for c in casos:
    d = os.path.join(salida, c.name)
    os.makedirs(d, exist_ok=True)
    ins, outs = c.data_sets[0]
    ci = [convertir(x) for x in ins]
    co = [convertir(x) for x in outs]
    if any(x is None for x in ci + co):
        omitidos.append((c.name, "tipo no numérico (cadena, complejo, secuencia u opcional)"))
        continue
    op = c.model.graph.node[0].op_type if c.model.graph.node else ""
    dom = c.model.graph.node[0].domain if c.model.graph.node else ""
    with open(os.path.join(d, "model.onnx"), "wb") as f:
        f.write(c.model.SerializeToString())
    for k, x in enumerate(ci):
        np.save(os.path.join(d, f"input_{k}.npy"), x)
    for k, x in enumerate(co):
        np.save(os.path.join(d, f"output_{k}.npy"), x)
    with open(os.path.join(d, "tol.txt"), "w") as f:
        f.write(f"{c.rtol} {c.atol}\n")
    with open(os.path.join(d, "op.txt"), "w") as f:
        f.write(f"{dom}\t{op}\t{c.model_name}\n")
    n_ok += 1
with open(os.path.join(salida, "omitidos.tsv"), "w") as f:
    for n, m in omitidos:
        f.write(f"{n}\t{m}\n")
print("casos generados:", n_ok, "omitidos:", len(omitidos), "total:", len(casos), "onnx", onnx.__version__)
