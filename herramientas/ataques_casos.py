"""pasa los ataques de `ataques_modelos.py` a casos de prueba de Rust (`crates/ejecutor/tests/modelos_hostiles/casos.rs`).

Uso: python -I herramientas/ataques_casos.py DIR SALIDA_RS

Lee `DIR/ataques.json` y `DIR/resultados.json` (de `ataques_correr.py`, ya con las correcciones): el resultado
esperado de cada caso y vía es el que dio el CLI (`ok` o `error`); un caso que no terminó así no se exporta. Quedan
fuera los modelos de más de 20 KB y los casos cuyo pico pasó de 256 MB (la prueba corre sin tope de memoria). De
cada entrada de más de 4096 valores se guardan los primeros 64 y la prueba repite el último hasta llenar la forma (en
esas el valor exacto no decide si el ataque se rechaza, la forma sí: una forma `[4, 1, 1, ...]` sigue dando 4). Las
más chicas (formas, índices, pasos) van enteras.
"""
import json
import os
import re
import sys

import numpy as np
import onnx

MAX_MODELO = 20 << 10
MAX_PICO_GB = 0.25
MAX_VALORES = 64
MAX_COMPLETA = 4096


def rust_f64(v):
    if np.isnan(v):
        return "f64::NAN"
    if np.isinf(v):
        return "f64::INFINITY" if v > 0 else "f64::NEG_INFINITY"
    return repr(float(v))


def main():
    d, salida = sys.argv[1], sys.argv[2]
    ataques = json.load(open(os.path.join(d, "ataques.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(d, "resultados.json"), encoding="utf-8"))
    clase = {(r["nombre"], r["modo"]): r for r in res}
    casos, fuera = [], []
    for a in ataques:
        n = a["nombre"]
        rr = [clase.get((n, m)) for m in ("referencia", "rapido")]
        if any(r is None or r["clase"] not in ("ok", "error") for r in rr):
            fuera.append(f"{n} (sin resultado limpio)")
            continue
        pico = max(float(m.group(1)) if (m := re.search(r"pico del trabajo: ([\d.]+) GB", r["pico"])) else 0.0 for r in rr)
        b = open(a["modelo"], "rb").read()
        if len(b) > MAX_MODELO or pico > MAX_PICO_GB:
            fuera.append(f"{n} ({len(b)} B, pico {pico} GB)")
            continue
        m = onnx.load_from_string(b)
        inis = {t.name for t in m.graph.initializer}
        nombres = [i.name for i in m.graph.input if i.name not in inis]
        ents = []
        for nombre, p in zip(nombres, a["entradas"]):
            x = np.load(p)
            tipo = "I" if x.dtype.kind in "iub" else "F"
            plano = x.reshape(-1)
            vals = ", ".join(rust_f64(v) for v in (plano if plano.size <= MAX_COMPLETA else plano[:MAX_VALORES]).astype(np.float64))
            ents.append(f'("{nombre}", vec!{list(x.shape)}, \'{tipo}\', &[{vals}])')
        esp = os.path.join(d, n + "_esperado.npy")
        esperado = "None"
        if os.path.exists(esp):
            e = np.load(esp)
            esperado = f"Some((vec!{list(e.shape)}, &[{', '.join(rust_f64(v) for v in e.reshape(-1).astype(np.float64))}]))"
        ok = [r["clase"] == "ok" for r in rr]
        casos.append(
            f'    Caso {{ nombre: "{n}", hipotesis: {a["hipotesis"]}, modelo: &[{",".join(map(str, b))}], '
            f'entradas: vec![{", ".join(ents)}], ok_referencia: {str(ok[0]).lower()}, ok_rapida: {str(ok[1]).lower()}, '
            f"esperado: {esperado} }},"
        )
    with open(salida, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Generado por herramientas/ataques_casos.py a partir de herramientas/ataques_modelos.py (no editar a mano).\n")
        f.write("use super::Caso;\n\npub fn casos() -> Vec<Caso> {\n    vec![\n")
        f.write("\n".join(casos))
        f.write("\n    ]\n}\n")
    print(f"{len(casos)} casos en {salida}; fuera {len(fuera)}: {', '.join(fuera)}")


if __name__ == "__main__":
    main()
