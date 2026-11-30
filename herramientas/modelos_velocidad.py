r"""Velocidad de los modelos públicos, motor frente a ORT 1.31 y OpenVINO, con 1 y 8 hilos, ABAB intercalado.

  python -I herramientas/modelos_velocidad.py [--rondas 3] [--objetivo-s 2.0] [--hilos 1,8] [id ...]
Un trabajador por llamada, con afinidad fija (fijar_afinidad.py): 1 hilo = CPU lógica 0; 8 hilos = 8 núcleos físicos (0x5555).
Pide Windows y una CPU con SMT de al menos 16 lógicas, con los hermanos contiguos (lógicas 2k y 2k+1 en el mismo núcleo,
como en un Ryzen 9 9900X): la máscara 0x5555 toma una lógica de cada uno de los 8 primeros núcleos.
Cada llamada hace N repeticiones (tras calentar) y devuelve la mediana en ms; el resultado de la celda es la mediana
de las rondas. Se toma un candado (TESELA_CANDADO; creación exclusiva) y se espera a que la carga ajena
baje de 15 % antes de cada modelo. Escribe evidencia/modelos/velocidad.json.
Trabajadores internos:  --trabajador ort|ov|ov32 ID HILOS N   (los lanza este mismo script)
"""
import argparse, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import modelos_entradas as E

RAIZ = AQUI.parent
def _exe():
    ruta = os.environ.get("TESELA_EXE")
    if ruta:
        return ruta
    return str(RAIZ / "target" / "release" / ("tesela.exe" if os.name == "nt" else "tesela"))


EXE = _exe()
# Intérpretes con onnxruntime y con openvino (pueden ser el mismo): TESELA_PY_ORT y TESELA_PY_OV.
PYL = os.environ.get("TESELA_PY_ORT", sys.executable)
PYOV = os.environ.get("TESELA_PY_OV", sys.executable)
CANDADO = os.environ.get("TESELA_CANDADO", os.path.join(tempfile.gettempdir(), "tesela_candado_velocidad.txt"))
SAL = AQUI.parent / "evidencia" / "modelos" / "velocidad.json"
MASCARA = {1: "1", 8: "5555"}


def trabajador(kind, i, hilos, n):
    import numpy as np
    d = E.SAL / i
    meta = json.load(open(d / "meta.json"))
    ent = [np.load(d / f"in{k}.npy") for k in range(len(meta["formas"]))]
    if kind == "ort":  # noqa
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = hilos; so.inter_op_num_threads = 1; so.log_severity_level = 3
        sess = ort.InferenceSession(meta["modelo"], so, providers=["CPUExecutionProvider"])
        feed = dict(zip(meta["entradas"], ent))
        correr = lambda: sess.run(None, feed)
    else:
        import openvino as ov
        core = ov.Core()
        m = core.read_model(meta["modelo"])
        m.reshape({p: ov.PartialShape(list(a.shape)) for p, a in zip(m.inputs, ent)})
        cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": hilos, "NUM_STREAMS": 1, "ENABLE_HYPER_THREADING": False}
        if kind == "ov32":  # sin bf16: la comparación justa con el motor f32 (por defecto OpenVINO baja a bf16 en Zen 5)
            cfg["INFERENCE_PRECISION_HINT"] = "f32"
        c = core.compile_model(m, "CPU", cfg)
        req = c.create_infer_request()
        feed = {k: a for k, a in enumerate(ent)}
        correr = lambda: req.infer(feed)
    for _ in range(2):
        correr()
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); correr(); t.append((time.perf_counter() - t0) * 1e3)
    print(json.dumps({"ms": statistics.median(t), "min": min(t)}))


def pinned(mascara, cmd, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, str(AQUI / "fijar_afinidad.py"), mascara, "--", *cmd], env=e, capture_output=True, text=True, timeout=1800)


def llamar(kind, i, hilos, n):
    m = MASCARA[hilos]
    if kind in ("motor", "motorbf"):
        meta = json.load(open(E.SAL / i / "meta.json"))
        ents = [str(E.SAL / i / f"in{k}.npy") for k in range(len(meta["formas"]))]
        p = pinned(m, [EXE, "correr", meta["modelo"], *ents, "--repeticiones", str(n)], {"TESELA_EJEC_HILOS": str(hilos), **({"TESELA_EJEC_PREC": "bf16"} if kind == "motorbf" else {})})
        if p.returncode != 0:
            return {"error": (p.stderr or p.stdout)[:200]}
        import re
        mm = re.search(r"ejecucion_ms=([\d.]+)", p.stdout)
        return {"ms": float(mm.group(1))}
    py = PYL if kind == "ort" else PYOV
    p = pinned(m, [py, "-I", str(Path(__file__).resolve()), "--trabajador", kind, i, str(hilos), str(n)])
    if p.returncode != 0:
        return {"error": (p.stderr or p.stdout).strip().splitlines()[-1][:200] if (p.stderr or p.stdout).strip() else "?"}
    return json.loads(p.stdout.strip().splitlines()[-1])


def esperar_carga(psutil, umbral=15.0, max_s=1800):
    t0 = time.time()
    while True:
        c = psutil.cpu_percent(interval=3.0)
        if c < umbral or time.time() - t0 > max_s:
            return c, round(time.time() - t0)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--trabajador":
        return trabajador(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    import psutil
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--rondas", type=int, default=3)
    ap.add_argument("--objetivo-s", type=float, default=2.0)
    ap.add_argument("--hilos", default="1,8")
    ap.add_argument("--clases", default="motor,ort,ov32,ov", help="qué medir; motorbf = el motor con TESELA_EJEC_PREC=bf16")
    a = ap.parse_args()
    ids = a.ids or list(E.MODELOS)
    hilos_l = [int(h) for h in a.hilos.split(",")]
    while True:
        try:
            os.close(os.open(CANDADO, os.O_CREAT | os.O_EXCL)); break
        except FileExistsError:
            time.sleep(15)
    try:
        SAL.parent.mkdir(parents=True, exist_ok=True)
        res = json.load(open(SAL)) if SAL.exists() else {}
        par = json.load(open(SAL.with_name("paridad.json")))
        for i in ids:
            for h in hilos_l:
                base_ms = par.get(i, {}).get("ms_1h") or 100.0
                est = base_ms / (h if h > 1 else 1) / 1e3
                n = max(3, min(200, int(a.objetivo_s / max(est, 1e-4))))
                carga, espera = esperar_carga(psutil)
                clases = a.clases.split(",")
                celdas = {k: [] for k in clases}
                errores = {}
                for r in range(a.rondas):
                    for kind in clases:
                        out = llamar(kind, i, h, n)
                        if "ms" in out:
                            celdas[kind].append(out["ms"])
                        else:
                            errores[kind] = out["error"]
                carga_fin = psutil.cpu_percent(interval=1.0)
                fila = {"hilos": h, "n": n, "rondas": a.rondas, "carga_ini": carga, "carga_fin": carga_fin, "espera_s": espera}
                for kind in celdas:
                    if celdas[kind]:
                        fila[kind + "_ms"] = statistics.median(celdas[kind]); fila[kind + "_rondas"] = [round(x, 3) for x in celdas[kind]]
                fila["errores"] = errores
                res.setdefault(i, {}).setdefault(f"{h}h", {}).update(fila)
                json.dump(res, open(SAL, "w"), indent=1)
                print(i, h, {k: (round(fila[k + "_ms"], 2) if k + "_ms" in fila else None) for k in clases}, errores or "", f"carga {carga}->{carga_fin}", flush=True)
    finally:
        try:
            os.remove(CANDADO)
        except OSError:
            pass


main()
