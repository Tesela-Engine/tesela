r"""Descarga los modelos y los datos públicos de `modelos_publicos.json` a MODELOS_PUBLICOS y verifica su sha256.

  python -I herramientas/modelos_descargar.py [--fijar]     (--fijar escribe el sha256 y el tamaño medidos en el JSON)
Solo descarga sin cuenta; los pesos nunca entran al repositorio. Cada URL está fijada a un commit o a una versión.
Los datos (audio, filtros mel, vocabulario) van a MODELOS_PUBLICOS/datos, donde los lee modelos_entradas.py.
"""
import argparse, hashlib, json, os, tempfile, urllib.request
from pathlib import Path

JSON = Path(__file__).with_name("modelos_publicos.json")
DEST = Path(os.environ.get("MODELOS_PUBLICOS", Path(tempfile.gettempdir()) / "tesela" / "modelos_publicos"))


def traer(arch, carpeta, fijar):
    ruta = carpeta / arch["nombre"]
    if not ruta.exists():
        print("bajando", arch["nombre"], flush=True)
        urllib.request.urlretrieve(arch["url"], ruta)
    h = hashlib.sha256(ruta.read_bytes()).hexdigest()
    if fijar:
        arch["sha256"] = h
        arch["bytes"] = ruta.stat().st_size
    elif arch.get("sha256") and arch["sha256"] != h:
        raise SystemExit("sha256 distinto en " + arch["nombre"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fijar", action="store_true"); a = ap.parse_args()
    (DEST / "datos").mkdir(parents=True, exist_ok=True)
    datos = json.loads(JSON.read_text(encoding="utf-8"))
    for m in datos["modelos"]:
        for arch in m["archivos"]:
            traer(arch, DEST, a.fijar)
    for arch in datos["datos"]:
        traer(arch, DEST / "datos", a.fijar)
    if a.fijar:
        JSON.write_text(json.dumps(datos, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ok")


main()
