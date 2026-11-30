r"""Utilidades comunes de la medición de la página completa (carga ajena, celdas del motor y de los rivales).

Variables: LEGERE_REPO (clon de LegereOCR; se reutiliza su `benchmark/comparativa/correr_recursos.py` sin modificarlo),
TESELA_EXE, TESELA_MODELOS, COMPARATIVA_TMP, COMPARATIVA_PY_OV, COMPARATIVA_PY_PADDLE y COMPARATIVA_PY_PADDLE_STD.
Para las celdas de Legere y Paddle se reutiliza ese módulo y
su lanzador `benchmark/comparativa/medir_proceso.py` (afinidad por Job Object, CPU y RAM pico del árbol) para las celdas del motor.
La carga AJENA de una celda = (CPU ocupada del sistema durante la celda - CPU del propio Job) / (lógicos x pared).
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

def _req(nombre):
    v = os.environ.get(nombre)
    if not v:
        sys.exit(f"falta la variable de entorno {nombre} (ver el docstring de este módulo)")
    return v


LEG = Path(_req("LEGERE_REPO"))   # clon de LegereOCR, con su benchmark/comparativa
EXE = Path(os.environ.get("TESELA_EXE") or str(Path(__file__).resolve().parents[1] / "target" / "release" / ("tesela.exe" if os.name == "nt" else "tesela")))
TMP = Path(os.environ.get("COMPARATIVA_TMP") or (Path(tempfile.gettempdir()) / "tesela_comparativa"))
SALIDA = TMP / "pagina"
SALIDA.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("COMPARATIVA_TMP", str(TMP))
os.environ.setdefault("COMPARATIVA_PY_OV", sys.executable)   # con openvino
os.environ.setdefault("COMPARATIVA_PY_PADDLE", sys.executable)   # con paddlepaddle y onnxruntime
os.environ.setdefault("COMPARATIVA_PY_PADDLE_STD", sys.executable)   # con paddlepaddle nativo
os.environ["LEGERE_PAQUETE"] = str(LEG)
sys.path.insert(0, str(LEG / "benchmark" / "comparativa"))
import correr_recursos as cr  # noqa: E402

cr.CELDAS["paddle-v5mobile-nativo"] = ("paddle", cr.PY_PADDLE_STD, "mejor", "nativo")
LOGICOS = psutil.cpu_count(logical=True)


def snap():
    t = psutil.cpu_times()
    busy = t.user + t.system + getattr(t, "interrupt", 0) + getattr(t, "dpc", 0)
    return busy, time.time()


def ajena(s0, s1, cpu_propia_s):
    b = s1[0] - s0[0]
    w = s1[1] - s0[1]
    return round(max(0.0, 100 * (b - cpu_propia_s) / (LOGICOS * w)), 1) if w > 0 else None


def carga_reposo(seg=4.0):
    """% de CPU total del sistema con nada nuestro corriendo (carga ajena de la máquina)."""
    return round(psutil.cpu_percent(interval=seg), 1)


def libre_gb():
    return round(psutil.virtual_memory().available / 2 ** 30, 1)


def estad(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    p90 = v[min(len(v) - 1, int(round(0.9 * (len(v) - 1) + 0.4999)))] if len(v) > 1 else v[0]
    return {"min": round(v[0], 4), "med": round(statistics.median(v), 4), "p90": round(p90, 4), "max": round(v[-1], 4), "n": len(v)}


def celda_competidor(nombre, trabajos, etiqueta, mascara, hilos, calentar=True):
    """Celda de Legere o Paddle (correr_recursos.celda) con carga ajena medida."""
    s0 = snap()
    r = cr.celda(nombre, trabajos, etiqueta, mascara, hilos, calentar)
    s1 = snap()
    r["ajena_pct"] = ajena(s0, s1, sum(r.get("cpu_proceso_s", [0])))
    return r


def celda_motor(etiqueta, lista, mascara, trabajadores, args=(), env=None, json_sal=None):
    """Una corrida de `motor ocr @lista` bajo medir_proceso. Devuelve cifras + ruta del JSON del motor."""
    meta = SALIDA / "raw" / f"{etiqueta}.meta.json"
    meta.parent.mkdir(exist_ok=True)
    js = json_sal or (SALIDA / "raw" / f"{etiqueta}.json")
    e = dict(os.environ)
    e["TESELA_MODELOS"] = os.environ.get("TESELA_MODELOS") or str(LEG / "modelos")
    if trabajadores <= 12 and mascara:
        e["TESELA_FIJAR"] = "2"
    e.update(env or {})
    cmd = [str(cr.PY_PADDLE), str(cr.LANZADOR), "--afinidad", mascara, "--salida", str(meta), "--etiqueta", etiqueta,
           "--tope-ram-mb", "8192", "--", str(EXE), "ocr", f"@{lista}", "--json", str(js), "--trabajadores",
           str(trabajadores), *args]
    s0 = snap()
    p = subprocess.run(cmd, env=e, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    s1 = snap()
    m = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    out = {"celda": etiqueta, "rc": p.returncode, "pared_proceso_s": m.get("pared_s"), "cpu_proceso_s": m.get("cpu_s"),
           "ram_pico_ws_mb": m.get("ram_pico_ws_mb"), "commit_pico_mb": m.get("commit_pico_mb"),
           "ajena_pct": ajena(s0, s1, m.get("cpu_s") or 0), "json": str(js)}
    if p.returncode == 0 and Path(js).exists():
        d = json.loads(Path(js).read_text(encoding="utf-8"))
        n = len(d["paginas"])
        out.update({"n_paginas": n, "s_pag": d["s_por_pagina"], "pared_motor_s": d["pared_s"],
                    "ms_pag": [p_["ms"] for p_ in d["paginas"]], "errores": sum(1 for p_ in d["paginas"] if p_.get("error"))})
    else:
        out["stderr"] = (p.stderr or "")[-300:]
    return out


def lista_paginas(ruta_trabajo: Path, destino: Path):
    t = json.loads(Path(ruta_trabajo).read_text(encoding="utf-8"))
    destino.write_text("\n".join(x["ruta"] for x in t) + "\n", encoding="utf-8")
    return len(t)


def trabajo(n_imgs, nombre, paso=9, reparto=0, de=1):
    p = cr.TMP / f"trab_{nombre}_{n_imgs}_{reparto}de{de}.json"
    subprocess.run([sys.executable, "-I", str(cr.AQUI / "preparar_muestra.py"), str(p), "--paso", str(paso), "--max",
                    str(n_imgs), "--reparto", str(reparto), "--de", str(de)], check=True, stdout=subprocess.DEVNULL)
    return p


def volcar(ruta, obj):
    Path(ruta).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
