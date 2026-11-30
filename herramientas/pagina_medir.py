r"""Página completa. Fases: vel (latencia y rendimiento, ABAB), cer (172 págs), paddle_nativo.

  python -I herramientas/pagina_medir.py vel|cer|paddle_nativo [--rondas 5]   (con psutil; ver pagina_comun.py)
Salida: <COMPARATIVA_TMP>/pagina/pagina_<fase>.json. Cada celda corre con un tope de RAM de 8 GB.

Requisitos (todo fuera de este repositorio):
  - un clon de LegereOCR (LEGERE_REPO), con sus modelos en `modelos/` y su corpus de páginas con texto de referencia
    (`benchmark/fase0/construir_corpus.py`; sus páginas salen en parte de documentos privados que no se publican);
  - intérpretes con openvino (COMPARATIVA_PY_OV) y con paddlepaddle/paddleocr (COMPARATIVA_PY_PADDLE*) para las
    columnas de los rivales;
  - Windows con 16 lógicas o más y SMT (la máscara 0x5555 elige 8 núcleos físicos) y unos 8 GB de RAM libre.
La latencia usa 20 páginas (una de cada 9 del corpus) y el rendimiento 48 (una de cada 2, repartidas entre 8 trabajadores).
"""
import argparse, sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pagina_comun as c
cr = c.cr

M8 = "0x5555"
cr.PADDLE_LADO = "1600:max"   # el brazo -1600 de la comparativa (el de defecto no cabe en 8 GB)
ap = argparse.ArgumentParser()
ap.add_argument("fase")
ap.add_argument("--rondas", type=int, default=5)
ap.add_argument("--tipos", default="lat,rend")
a = ap.parse_args()

res = {"fase": a.fase, "hora_ini": time.strftime("%H:%M:%S"), "reposo_ini": c.carga_reposo(), "libre_gb": c.libre_gb(), "celdas": []}
out = c.SALIDA / f"pagina_{a.fase}{'' if a.tipos == 'lat,rend' else '_' + a.tipos.replace(',', '')}.json"


def guardar():
    c.volcar(out, res)


def reg(r, **kw):
    r.update(kw)
    r["hora"] = time.strftime("%H:%M:%S")
    res["celdas"].append(r)
    guardar()
    k = {x: r.get(x) for x in ("celda", "tipo", "ronda", "s_pag_mediana", "s_pag", "pagina_s_tp", "ram_pico_ws_mb", "ajena_pct")}
    print(json.dumps(k), flush=True)


if a.fase == "vel":
    t20 = c.trabajo(20, "m")
    c.lista_paginas(t20, c.SALIDA / "lista20.txt")
    L20 = str(c.SALIDA / "lista20.txt")
    # rendimiento: 8 procesos x 1 hilo, 6 págs cada uno (48 págs, paso 2) para competidores; el motor lee la unión
    trs = [c.trabajo(6 * 8, "rend8", paso=2, reparto=k, de=8) for k in range(8)]
    union = []
    for tr in trs:
        union += [x["ruta"] for x in json.loads(Path(tr).read_text(encoding="utf-8"))]
    (c.SALIDA / "lista48.txt").write_text("\n".join(union) + "\n", encoding="utf-8")
    L48 = str(c.SALIDA / "lista48.txt")
    for ronda in range(1, a.rondas + 1):
        res["reposo_ronda%d" % ronda] = c.carga_reposo(2)
        # --- latencia: una página a la vez, 8 hilos / 8 núcleos físicos
        for n in () if "lat" not in a.tipos else ("paddle-v5mobile-ort", "legere-equilibrado-ort", "legere-equilibrado-ov"):
            r = c.celda_competidor(n, [t20], f"vel_lat_{n}_r{ronda}", M8, 8)
            reg(r, tipo="latencia", ronda=ronda)
        for prec in () if "lat" not in a.tipos else ("bf16", "f32"):
            r = c.celda_motor(f"vel_lat_motor_{prec}_r{ronda}", L20, M8, 8, ["--calentar", "--en-vuelo", "1", "--precision", prec])
            r["celda"] = f"motor-{prec}"
            r["s_pag_mediana"] = sorted(r.get("ms_pag", [0]))[len(r.get("ms_pag", [0])) // 2] / 1000
            reg(r, tipo="latencia", ronda=ronda)
        # --- rendimiento: 8 trabajadores de 1 hilo, 48 páginas
        for n in () if "rend" not in a.tipos else ("paddle-v5mobile-ort", "legere-equilibrado-ort", "legere-equilibrado-ov"):
            if n.startswith("paddle"):   # 8 procesos de Paddle no caben en 8 GB: 4 procesos x 2 hilos
                trp = [c.trabajo(48, "rend4", paso=2, reparto=k, de=4) for k in range(4)]
                r = c.celda_competidor(n, trp, f"vel_rend_{n}_r{ronda}", M8, 2)
            else:
                r = c.celda_competidor(n, trs, f"vel_rend_{n}_r{ronda}", M8, 1)
            r["pagina_s_tp"] = round(60 / r["paginas_por_min"], 4) if r.get("paginas_por_min") else None
            reg(r, tipo="rendimiento", ronda=ronda)
        for prec in () if "rend" not in a.tipos else ("bf16", "f32"):
            r = c.celda_motor(f"vel_rend_motor_{prec}_r{ronda}", L48, M8, 8, ["--calentar", "--precision", prec])
            r["celda"] = f"motor-{prec}"
            r["pagina_s_tp"] = r.get("s_pag")
            reg(r, tipo="rendimiento", ronda=ronda)
elif a.fase == "paddle_nativo":
    t = c.trabajo(3, "h3")
    for ronda in range(1, a.rondas + 1):
        r = c.celda_competidor("paddle-v5mobile-nativo", [t], f"vel_lat_pn_r{ronda}", M8, 8)
        reg(r, tipo="latencia", ronda=ronda)
elif a.fase == "cer":
    t172 = c.trabajo(172, "gt172", paso=1)
    res["n172"] = c.lista_paginas(t172, c.SALIDA / "lista172.txt")
    for n in ("legere-equilibrado-ort", "legere-equilibrado-ov", "paddle-v5mobile-ort"):
        r = c.celda_competidor(n, [t172], f"cer_{n}", M8, 8)
        reg(r, tipo="cer172")
    for prec in ("bf16", "f32"):
        r = c.celda_motor(f"cer_motor_{prec}", str(c.SALIDA / "lista172.txt"), M8, 8, ["--calentar", "--precision", prec],
                          json_sal=c.SALIDA / f"cer_motor_{prec}.json")
        r["celda"] = f"motor-{prec}"
        reg(r, tipo="cer172")
res["hora_fin"] = time.strftime("%H:%M:%S")
res["reposo_fin"] = c.carga_reposo()
guardar()
