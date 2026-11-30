r"""¿Compila y corre? y paridad del motor (ejecutor general, ruta por defecto) contra ORT 1.31 con las entradas de modelos_entradas.py.

  python -I herramientas/modelos_paridad.py [id ...] [--referencia]   (primero modelos_entradas.py)
Por modelo: error absoluto máximo, relativo a la escala (max|dif| / max(1, max|ORT|)) y relativo
puro (max|dif| / max|ORT|), y la métrica de la tarea (top-1, argmax por píxel, coseno...). Escribe evidencia/modelos/paridad.json.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos_entradas as E

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
def _exe():
    ruta = os.environ.get("TESELA_EXE")
    if ruta:
        return ruta
    return str(RAIZ / "target" / "release" / ("tesela.exe" if os.name == "nt" else "tesela"))


EXE = _exe()
SALJSON = Path(__file__).resolve().parents[1] / "evidencia" / "modelos" / "paridad.json"


def coseno(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def metrica(tarea, m, o):
    """m = salidas del motor, o = salidas de ORT (listas de arreglos). Devuelve un dict legible."""
    a, b = m[0], o[0]
    if tarea == "cls":
        ta, tb = np.argsort(-a.ravel())[:5], np.argsort(-b.ravel())[:5]
        return {"top1_igual": bool(ta[0] == tb[0]), "top5_comun": int(len(set(ta) & set(tb))), "top1": int(tb[0])}
    if tarea == "seg":
        pa, pb = a.argmax(1), b.argmax(1)
        return {"pixeles_iguales": float((pa == pb).mean()), "clases_ort": sorted(set(map(int, np.unique(pb))))}
    if tarea == "profundidad":
        return {"coseno": coseno(a, b), "pearson": float(np.corrcoef(a.ravel(), b.ravel())[0, 1])}
    if tarea == "emb":
        va, vb = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        cs = (va * vb).sum(1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1) + 1e-30)
        return {"coseno_medio_fila": float(cs.mean()), "coseno_min_fila": float(cs.min()),
                "coseno_global": coseno(a, b), "coseno_promedio_vector": coseno(va.mean(0), vb.mean(0))}
    if tarea == "tokens":
        return {"argmax_igual": bool((a.argmax(-1) == b.argmax(-1)).all()), "tokens_ort": b.argmax(-1).ravel().tolist()[:8]}
    if tarea == "vad":
        return {"prob_motor": float(a.ravel()[0]), "prob_ort": float(b.ravel()[0]), "estado_max_dif": float(np.abs(m[1] - o[1]).max())}
    if tarea == "sr":
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        pico = float(max(np.abs(b).max(), 1e-9))
        return {"psnr_db": float(10 * np.log10(pico ** 2 / mse)) if mse > 0 else float("inf")}
    if tarea == "yolox":
        def det(x):
            p = x[0]; s = p[:, 4] * p[:, 5:].max(1)
            k = np.argsort(-s)[:10]
            return [(int(p[j, 5:].argmax()), round(float(s[j]), 4), p[j, :4]) for j in k]
        da, db = det(a), det(b)
        return {"top10_clase_igual": int(sum(x[0] == y[0] for x, y in zip(da, db))), "score_max_dif": float(max(abs(x[1] - y[1]) for x, y in zip(da, db))),
                "mejor": [db[0][0], db[0][1]]}
    if tarea == "ssd":
        n = int(o[3][0]) if len(o) > 3 else b.shape[1]
        sc_m, sc_o = m[2][0][:10], o[2][0][:10]
        return {"clases_top10_iguales": bool((m[1][0][:10] == o[1][0][:10]).all()), "score_max_dif": float(np.abs(sc_m - sc_o).max()),
                "caja_max_dif": float(np.abs(m[0][0][:10] - o[0][0][:10]).max()), "n_det": [int(m[3][0]) if len(m) > 3 else None, n]}
    if tarea == "detr":
        cl_m, cl_o = m[0][0].argmax(-1), o[0][0].argmax(-1)
        return {"clase_igual_queries": float((cl_m == cl_o).mean()), "caja_max_dif": float(np.abs(m[1] - o[1]).max())}
    return {"coseno": coseno(a, b)}


def comparar(a, b):
    if a.shape != b.shape:
        return {"forma": [list(a.shape), list(b.shape)], "ok": False}
    if a.dtype.kind in "iub" or b.dtype.kind in "iub":
        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
        return {"max_abs": d, "ok": d == 0.0, "entero": True}
    af, bf = a.astype(np.float64), b.astype(np.float64)
    d = float(np.abs(af - bf).max()) if af.size else 0.0
    mx = float(np.abs(bf).max()) if bf.size else 0.0
    return {"max_abs": d, "rel_escala": d / max(1.0, mx), "rel_pura": d / mx if mx > 0 else None, "max_ort": mx,
            "ok": d / max(1.0, mx) <= 1e-3}


def correr_uno(i, referencia=False, hilos=1):
    d = E.SAL / i
    meta = json.load(open(d / "meta.json"))
    n_in = len(meta["formas"])
    ent = [str(d / f"in{k}.npy") for k in range(n_in)]
    sal = d / "motor"
    env = dict(os.environ); env["TESELA_EJEC_HILOS"] = str(hilos)
    cmd = [EXE, "correr", meta["modelo"], *ent, "--salidas", str(sal), "--repeticiones", "1"] + (["--referencia"] if referencia else [])
    t0 = time.time()
    pr = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
    res = {"modelo": i, "s": round(time.time() - t0, 2)}
    if pr.returncode != 0:
        res["corre"] = False
        res["error"] = (pr.stderr or pr.stdout).strip().replace("\n", " ")[:400]
        return res
    res["corre"] = True
    nsal = len(meta["salidas"])
    ms = [np.load(sal / f"salida_{k}.npy") for k in range(nsal)]
    os_ = [np.load(d / f"ort_{k}.npy") for k in range(nsal)]
    res["salidas"] = [comparar(x, y) for x, y in zip(ms, os_)]
    res["ok"] = all(r["ok"] for r in res["salidas"])
    res["max_abs"] = max((r.get("max_abs", 0) for r in res["salidas"] if "max_abs" in r), default=None)
    res["rel_escala"] = max((r.get("rel_escala", 0) for r in res["salidas"] if "rel_escala" in r), default=None)
    res["rel_pura"] = max((r["rel_pura"] for r in res["salidas"] if r.get("rel_pura") is not None), default=None)
    try:
        res["tarea"] = metrica(E.MODELOS[i][1], ms, os_)
    except Exception as e:
        res["tarea_error"] = str(e)[:100]
    m = re.search(r"ejecucion_ms=([\d.]+)", pr.stdout)
    res["ms_1h"] = float(m.group(1)) if m else None
    return res


if __name__ == "__main__":
    ids = [a for a in sys.argv[1:] if not a.startswith("--")] or list(E.MODELOS)
    ref = "--referencia" in sys.argv
    SALJSON.parent.mkdir(parents=True, exist_ok=True)
    previo = json.load(open(SALJSON)) if SALJSON.exists() else {}
    for i in ids:
        r = correr_uno(i, ref)
        previo[i] = r
        json.dump(previo, open(SALJSON, "w"), indent=1)
        print(json.dumps({k: v for k, v in r.items() if k != "salidas"})[:700], flush=True)
