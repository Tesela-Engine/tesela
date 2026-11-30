r"""Entradas por modelo y modelos recortados. Datos públicos en MODELOS_PUBLICOS/datos, que baja `modelos_descargar.py`
(jfk.wav: muestra de whisper.cpp; mel_filters.npz: de openai/whisper; vocab.txt: BERT uncased). La imagen de entrada de
los modelos de visión es SINTÉTICA (se genera aquí, con semilla fija): no hay que bajar ninguna fotografía.

  python -I herramientas/modelos_entradas.py [id ...]
Escribe TESELA_MODELOS_TMP/<id>/in<k>.npy (entradas), ort_<k>.npy (salidas de ORT 1.31, 1 hilo) y meta.json.
Los modelos con salidas auxiliares enormes (atenciones de Whisper, caché `present.*`, cabeza auxiliar de FCN) se recortan a
la primera salida con onnx.utils.Extractor (poda real del grafo) y se guardan como `<nombre>_s.onnx` junto a los originales.
"""
import json, os, re, sys, tempfile, wave
from pathlib import Path
import numpy as np
import onnx
import onnx.utils
import onnxruntime as ort

_TMP = Path(tempfile.gettempdir()) / "tesela"
MOD = Path(os.environ.get("MODELOS_PUBLICOS", _TMP / "modelos_publicos"))
DAT = MOD / "datos"
SAL = Path(os.environ.get("TESELA_MODELOS_TMP", _TMP / "modelos"))
MEDIA, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

# id de la prueba -> (archivo, tarea de métrica, recortar a la primera salida)
MODELOS = {
    "resnet50": ("resnet50.onnx", "cls", False),
    "mobilenetv2": ("mobilenetv2-12.onnx", "cls", False),
    "efficientnet_lite4": ("efficientnet-lite4-11.onnx", "cls", False),
    "deit_tiny": ("deit_tiny.onnx", "cls", False),
    "convnext_tiny": ("convnext_tiny.onnx", "cls", False),
    "yolox_nano": ("yolox_nano.onnx", "yolox", False),
    "ssd_mobilenet_v1": ("ssd_mobilenet_v1_12.onnx", "ssd", False),
    "detr_resnet50": ("detr_resnet50.onnx", "detr", False),
    "fcn_resnet50": ("fcn-resnet50-12.onnx", "seg", True),
    "depth_anything_small": ("depth_anything_small.onnx", "profundidad", False),
    "minilm_l6": ("minilm_l6.onnx", "emb", False),
    "whisper_tiny_enc": ("whisper_tiny_enc.onnx", "emb", True),
    "whisper_tiny_dec": ("whisper_tiny_dec.onnx", "tokens", True),
    "t5_small_enc": ("t5_small_enc.onnx", "emb", False),
    "t5_small_dec": ("t5_small_dec.onnx", "tokens", True),
    "silero_vad": ("silero_vad.onnx", "vad", False),
    "swin2sr_x2": ("swin2sr_x2.onnx", "sr", False),
    "sr_subpixel": ("super-resolution-10.onnx", "sr", False),
}


def ruta_modelo(i):
    arch, _, recortar = MODELOS[i]
    p = MOD / arch
    if not recortar:
        return p
    q = MOD / (p.stem + "_s.onnx")
    if not q.exists():
        m = onnx.load(str(p))
        ent = [x.name for x in m.graph.input]
        sub = onnx.utils.Extractor(m).extract_model(ent, [m.graph.output[0].name])
        onnx.save(sub, str(q))
    return q


def imagen_rgb():
    """Imagen RGB sintética y determinista de 960 x 1280: degradados, figuras, tramas y ruido (semilla fija)."""
    import cv2
    rng = np.random.default_rng(20260101)
    h, w = 960, 1280
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    im = np.stack([60 + 120 * x / w, 90 + 100 * y / h, 150 - 80 * (x + y) / (w + h)], axis=2)
    im += 18 * np.sin(x / 23.0)[..., None] * np.cos(y / 31.0)[..., None]
    im = np.clip(im, 0, 255).astype(np.uint8)
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        t = int(rng.integers(0, 3))
        if t == 0:
            cv2.circle(im, p, int(rng.integers(12, 90)), c, -1)
        elif t == 1:
            cv2.rectangle(im, p, (p[0] + int(rng.integers(20, 200)), p[1] + int(rng.integers(20, 160))), c, -1)
        else:
            cv2.ellipse(im, p, (int(rng.integers(15, 120)), int(rng.integers(10, 70))), int(rng.integers(0, 180)), 0, 360, c, 3)
    im = np.clip(im.astype(np.int16) + rng.integers(-6, 7, im.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(im)


def redim(im, h, w):
    import cv2
    return cv2.resize(np.ascontiguousarray(im), (w, h), interpolation=cv2.INTER_AREA if im.shape[0] > h else cv2.INTER_LINEAR)


def corte_224(im, corto=256, lado=224):
    h, w = im.shape[:2]
    e = corto / min(h, w)
    r = redim(im, round(h * e), round(w * e))
    y, x = (r.shape[0] - lado) // 2, (r.shape[1] - lado) // 2
    return r[y:y + lado, x:x + lado]


def nchw_norm(im, media=MEDIA, std=STD):
    x = (im.astype(np.float32) / 255.0 - media) / std
    return x.transpose(2, 0, 1)[None].copy()


def audio():
    with wave.open(str(DAT / "jfk.wav")) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def log_mel(a):
    """Log-mel de Whisper (80 bandas, 30 s) con numpy; filtros oficiales de openai/whisper."""
    n_fft, hop = 400, 160
    a = np.pad(a, (0, 480000 - len(a)))
    x = np.pad(a, (n_fft // 2, n_fft // 2), mode="reflect")
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(n)[:, None]
    ven = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    mag = np.abs(np.fft.rfft(x[idx] * ven, axis=1)) ** 2
    mag = mag[:-1].T
    fil = np.load(DAT / "mel_filters.npz")["mel_80"]
    m = np.log10(np.maximum(fil @ mag, 1e-10))
    m = np.maximum(m, m.max() - 8.0)
    return ((m + 4.0) / 4.0).astype(np.float32)[None]


def wordpiece(texto, largo):
    vocab = {l.rstrip("\n"): i for i, l in enumerate(open(DAT / "vocab.txt", encoding="utf-8"))}
    ids = [vocab["[CLS]"]]
    for pal in re.findall(r"\w+|[^\w\s]", texto.lower()):
        ini, parte = 0, []
        while ini < len(pal):
            fin = len(pal)
            hallado = None
            while fin > ini:
                s = ("##" if ini else "") + pal[ini:fin]
                if s in vocab:
                    hallado = vocab[s]
                    break
                fin -= 1
            if hallado is None:
                parte = [vocab["[UNK]"]]
                break
            parte.append(hallado)
            ini = fin
        ids += parte
    ids = ids[:largo - 1] + [vocab["[SEP]"]]
    return np.array([ids], np.int64)


TEXTO = ("The committee reviewed the proposal for the new public library and agreed that the building should be finished "
         "before the end of the year. Funding will come from the city budget and from private donations, while the "
         "architects promised to keep the old reading room open to visitors during the construction works. ") * 2


def entradas(i):
    """Lista de arreglos en el orden de las entradas del modelo."""
    im = imagen_rgb()
    if i in ("resnet50", "deit_tiny", "convnext_tiny", "mobilenetv2"):
        return [nchw_norm(corte_224(im))]
    if i == "efficientnet_lite4":
        return [((corte_224(im).astype(np.float32) - 127.0) / 128.0)[None].copy()]
    if i == "yolox_nano":
        bgr = redim(im, 416, 416)[:, :, ::-1]
        return [bgr.astype(np.float32).transpose(2, 0, 1)[None].copy()]
    if i == "ssd_mobilenet_v1":
        return [redim(im, 480, 640)[None].astype(np.uint8)]
    if i == "detr_resnet50":
        h, w = 480, 640
        return [nchw_norm(redim(im, h, w)), np.ones((1, 64, 64), np.int64)]
    if i == "fcn_resnet50":
        return [nchw_norm(redim(im, 384, 512))]
    if i == "depth_anything_small":
        return [nchw_norm(redim(im, 518, 518))]
    if i == "swin2sr_x2":
        c = redim(im, 256, 256)[96:160, 96:160]
        return [(c.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()]
    if i == "sr_subpixel":
        y = redim(im, 224, 224).astype(np.float32)
        yy = (0.299 * y[:, :, 0] + 0.587 * y[:, :, 1] + 0.114 * y[:, :, 2]) / 255.0
        return [yy[None, None].astype(np.float32)]
    if i == "minilm_l6":
        ids = wordpiece(TEXTO, 128)
        return [ids, np.ones_like(ids), np.zeros_like(ids)]
    if i == "t5_small_enc":
        ids = np.array([[13959, 1566, 12, 2968, 10, 37, 629, 19, 1627, 5] * 12 + [1]], np.int64)
        return [ids, np.ones_like(ids)]
    if i == "whisper_tiny_enc":
        return [log_mel(audio())]
    if i == "silero_vad":
        au = audio()
        ini = int(np.argmax([np.sqrt(np.mean(au[k:k + 576] ** 2)) for k in range(0, len(au) - 576, 576)])) * 576  # tramo con más voz
        a = au[ini:ini + 576][None]
        return [a, np.zeros((2, 1, 128), np.float32), np.array(16000, np.int64)]
    raise KeyError(i)


def generar(i, destino):
    """Escribe entradas y salidas de ORT de `i`. Los decodificadores toman la salida del codificador."""
    d = destino / i
    d.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(ruta_modelo(i)), so, providers=["CPUExecutionProvider"])
    nombres = [x.name for x in sess.get_inputs()]
    if i == "whisper_tiny_dec":
        h = np.load(destino / "whisper_tiny_enc" / "ort_0.npy")
        mapa = {"input_ids": np.array([[50258, 50259, 50359, 50363]], np.int64), "encoder_hidden_states": h}
        ent = [mapa[n] for n in nombres]
    elif i == "t5_small_dec":
        h = np.load(destino / "t5_small_enc" / "ort_0.npy")
        mapa = {"input_ids": np.array([[0, 644, 4598, 229, 19250, 5]], np.int64), "encoder_hidden_states": h,
                "encoder_attention_mask": np.ones(h.shape[:2], np.int64)}
        ent = [mapa[n] for n in nombres]
    else:
        ent = entradas(i)
    sal = sess.run(None, dict(zip(nombres, ent)))
    for k, x in enumerate(ent):
        np.save(d / f"in{k}.npy", x)
    for k, x in enumerate(sal):
        np.save(d / f"ort_{k}.npy", x)
    json.dump({"modelo": str(ruta_modelo(i)), "entradas": nombres, "formas": [list(x.shape) for x in ent],
               "salidas": [o.name for o in sess.get_outputs()]}, open(d / "meta.json", "w"))
    return [x.shape for x in ent], [x.shape for x in sal]


if __name__ == "__main__":
    orden = ["whisper_tiny_enc", "t5_small_enc"] + [k for k in MODELOS if k not in ("whisper_tiny_enc", "t5_small_enc")]
    for i in orden:
        if sys.argv[1:] and i not in sys.argv[1:]:
            continue
        try:
            print(i, *generar(i, SAL), flush=True)
        except Exception as e:
            print(i, "ERROR", type(e).__name__, str(e)[:200], flush=True)
