"""corre los modelos de `ataques_modelos.py` con `tesela correr` (ruta rápida y referencia), cada uno bajo con_tope.

Uso: python -I herramientas/ataques_correr.py DIR TESELA_EXE [--gb 4] [--seg 60] [--filtro TEXTO] [--modos rapido,referencia]

Clasifica cada corrida: `ok` (código 0), `error` (código 1, error limpio), `panico` (101), `aborto` (0xC0000409:
reserva fallida o abort), `pila` (0xC00000FD), `tiempo` (pasó de --seg) u `otro`.
"""
import json
import os
import subprocess
import sys
import time

L = os.environ.get("LEGERE_REPO")   # clon de LegereOCR: de ahí sale benchmark/con_tope.py, que limita la memoria
if not L:
    sys.exit("falta la variable de entorno LEGERE_REPO (clon de LegereOCR, para su benchmark/con_tope.py)")
CT = os.path.join(L, "benchmark", "con_tope.py")

CODIGOS = {0: "ok", 1: "error", 101: "panico", 0xC0000409: "aborto", 0xC00000FD: "pila", 0xC0000005: "violacion"}


def main():
    args = sys.argv[1:]
    d, exe = args[0], args[1]
    gb, seg, filtro, modos = "4", 60.0, None, ["rapido", "referencia"]
    i = 2
    while i < len(args):
        if args[i] == "--gb":
            gb = args[i + 1]
        elif args[i] == "--seg":
            seg = float(args[i + 1])
        elif args[i] == "--filtro":
            filtro = args[i + 1]
        elif args[i] == "--modos":
            modos = args[i + 1].split(",")
        i += 2
    lista = json.load(open(os.path.join(d, "ataques.json"), encoding="utf-8"))
    res = []
    for a in lista:
        if filtro and filtro not in a["nombre"]:
            continue
        for modo in modos:
            sal = os.path.join(d, f"{a['nombre']}_{modo}_salida.npy")
            if os.path.exists(sal):
                os.remove(sal)
            cmd = [sys.executable, "-I", CT, "--gb", gb, "--", exe, "correr", a["modelo"], *a["entradas"], f"--{modo}", "--salida", sal]
            t0 = time.time()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=seg, encoding="utf-8", errors="replace")
                cod = p.returncode & 0xFFFFFFFF
                texto = (p.stderr + p.stdout).strip().splitlines()
                clase = CODIGOS.get(cod, f"otro({cod:#x})")
            except subprocess.TimeoutExpired:
                texto, clase, cod = ["(tiempo agotado)"], "tiempo", -1
            dt = time.time() - t0
            pico = next((l for l in texto if "pico" in l.lower()), "")
            msg = next((l for l in texto if "rror" in l or "panicked" in l or "memory" in l.lower()), texto[-1] if texto else "")
            extra = ""
            esp = os.path.join(d, a["nombre"] + "_esperado.npy")
            if clase == "ok" and os.path.exists(esp) and os.path.exists(sal):
                import numpy as np
                e, s = np.load(esp), np.load(sal)
                extra = f" max|dif|={float(np.max(np.abs(e - s))):.3g}" if e.shape == s.shape else f" forma {s.shape} != {e.shape}"
            r = {"nombre": a["nombre"], "hip": a["hipotesis"], "modo": modo, "clase": clase, "seg": round(dt, 2),
                 "msg": msg[:160], "pico": pico[:80], "extra": extra}
            res.append(r)
            print(f"H{a['hipotesis']} {a['nombre']:32s} {modo:10s} {clase:8s} {dt:6.1f}s {msg[:110]}{extra} | {pico[:50]}", flush=True)
    with open(os.path.join(d, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
