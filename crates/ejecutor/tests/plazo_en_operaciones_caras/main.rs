//! Regresiones: el plazo y el plegado con plazo
//! dependen de que cada operación cara mire `presupuesto::comprobar()`; solo lo hacían Conv, ConvTranspose, MatMul,
//! Gemm y Loop. Einsum (el producto de todas sus etiquetas), MaxPool/AveragePool (el núcleo es un atributo),
//! NonMaxSuppression (n²), LSTM y LRN (la ventana es un atributo) corrían horas en un solo nodo, al plegar o al
//! ejecutar, con cualquier `TESELA_PLAZO_MS`. Además, Einsum reservaba su salida sin comprobar la forma (aborto del
//! proceso) y el plegado sin inferencia previa creía la forma de salida declarada en el modelo.
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ejecutor::Plan;
use nucleo::presupuesto;
use nucleo::{Resultado, Tensor};
use ops_ref::Registro;

mod modelos;

/// Los límites del entorno son globales: estas pruebas van en serie.
static SERIE: Mutex<()> = Mutex::new(());

fn compilar(bytes: &[u8], rapida: bool) -> Resultado<Plan> {
    let m = onnx::cargar_bytes(bytes, &onnx::Limites::default())?;
    let reg = Registro::referencia();
    if rapida { Plan::desde_modelo_rapido(&m, &reg, 2) } else { Plan::desde_modelo(&m, &reg) }
}

fn con_plazo(ms: u64) -> presupuesto::Limites {
    presupuesto::Limites { plazo: Some(Duration::from_millis(ms)), ..Default::default() }
}

/// Corre `f` en otro hilo y espera hasta 10 s: sin el arreglo, varios casos tardan horas y la prueba debe poder decir
/// cuáles fallan (el hilo que no termina queda suelto hasta que el proceso de la prueba acaba).
fn con_reloj(f: impl FnOnce() -> Result<String, String> + Send + 'static) -> (Option<Result<String, String>>, f64) {
    let t = Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    let r = rx.recv_timeout(Duration::from_secs(10) * entorno::saneado::HOLGURA_RELOJ).ok();
    (r, t.elapsed().as_secs_f64())
}

/// Anota en `fallos` lo que no cortó por plazo en menos de 3 s (con 150 ms de plazo).
fn revisar(fallos: &mut Vec<String>, que: String, (r, dt): (Option<Result<String, String>>, f64)) {
    let linea = match r {
        None => format!("{que}: no terminó en {dt:.0} s"),
        Some(r) => {
            let e = r.err().unwrap_or_else(|| "sin error".into());
            format!("{que}: «{e}» en {dt:.2} s")
        }
    };
    println!("{linea}");
    if !(linea.contains("plazo vencido") && dt < 3.0) {
        fallos.push(linea);
    }
}

/// Al compilar: un Einsum de tres constantes [1024] (2^30 pasos para una salida escalar) y un MaxPool de núcleo 1500
/// con relleno 1499 sobre 64x64 constante (9.2·10^9 comparaciones) corrían enteros, sin mirar el plazo de 150 ms.
#[test]
fn el_plazo_corta_lo_que_no_lo_miraba_al_plegar() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    presupuesto::fijar_plazo_ms(150);
    let mut fallos = Vec::new();
    for (nombre, bytes) in [("einsum", modelos::EINSUM_CONSTANTE), ("maxpool", modelos::POOL_CONSTANTE)] {
        for rapida in [false, true] {
            let r = con_reloj(move || compilar(bytes, rapida).map(|_| String::new()).map_err(|e| e.to_string()));
            revisar(&mut fallos, format!("{nombre}, rápida={rapida}"), r);
        }
    }
    presupuesto::fijar_plazo_ms(0);
    assert!(fallos.is_empty(), "{}", fallos.join("\n"));
}

/// Al ejecutar, con `Limites { plazo: 150 ms }`: Einsum de tres [1024], MaxPool de núcleo 6000 (por la ruta rápida
/// también: el núcleo rápido no tiene puntos de control y ahora deja lo absurdo a la referencia), NonMaxSuppression de
/// 40 000 cajas que no se tapan (8·10^8 IoU), LSTM de 16 384 pasos con 1024 de estado (6.9·10^10 MAC; la rápida no
/// tenía puntos de control y ahora deja lo absurdo a la referencia) y LRN de ventana 131 071 sobre 65 536 canales (2^32
/// sumas).
#[test]
fn el_plazo_corta_lo_que_no_lo_miraba_al_ejecutar() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let unos = Tensor::desde_f32(&[1024], &vec![1.0; 1024]).unwrap();
    let x = Tensor::desde_f32(&[1, 1, 64, 64], &vec![0.5; 4096]).unwrap();
    let n = 40_000usize;
    let cajas: Vec<f32> = (0..n).flat_map(|i| {
        let (f, c) = ((i / 200) as f32 * 2.0, (i % 200) as f32 * 2.0);
        [f, c, f + 1.0, c + 1.0]
    }).collect();
    let b = Tensor::desde_f32(&[1, n, 4], &cajas).unwrap();
    let s = Tensor::desde_f32(&[1, 1, n], &(0..n).map(|i| 1.0 - i as f32 / n as f32).collect::<Vec<_>>()).unwrap();
    let pasos = Tensor::desde_f32(&[16384, 1, 1], &vec![0.1; 16384]).unwrap();
    let canales = Tensor::desde_f32(&[1, 65536, 1, 1], &vec![0.5; 65536]).unwrap();
    let casos: Vec<(&str, &'static [u8], Vec<(&'static str, Tensor)>)> = vec![
        ("einsum", modelos::EINSUM_ENTRADA, vec![("a", unos)]),
        ("maxpool", modelos::POOL_ENTRADA, vec![("x", x)]),
        ("nms", modelos::NMS_ENTRADA, vec![("b", b), ("s", s)]),
        ("lstm", modelos::LSTM_ENTRADA, vec![("x", pasos)]),
        ("lrn", modelos::LRN_ENTRADA, vec![("x", canales)]),
    ];
    let mut fallos = Vec::new();
    for (nombre, bytes, ent) in casos {
        for rapida in [false, true] {
            let p = compilar(bytes, rapida).unwrap_or_else(|e| panic!("{nombre}: {e}"));
            let ent = ent.clone();
            let r = con_reloj(move || p.correr_con(&ent, None, &con_plazo(150)).map(|_| String::new()).map_err(|e| e.to_string()));
            revisar(&mut fallos, format!("{nombre}, rápida={rapida}"), r);
        }
    }
    assert!(fallos.is_empty(), "{}", fallos.join("\n"));
}

/// Con plazo holgado, lo mismo en chico da lo de siempre: NMS de 4 cajas, dos de ellas tapadas.
#[test]
fn con_plazo_holgado_lo_chico_da_lo_de_siempre() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let lim = con_plazo(60_000);
    let p = compilar(modelos::NMS_ENTRADA, false).unwrap();
    let b = Tensor::desde_f32(&[1, 4, 4], &[0., 0., 1., 1., 0., 0., 1., 1.05, 5., 5., 6., 6., 9., 9., 10., 10.]).unwrap();
    let s = Tensor::desde_f32(&[1, 1, 4], &[0.9, 0.8, 0.7, 0.6]).unwrap();
    let (sal, _) = p.correr_con(&[("b", b), ("s", s)], None, &lim).unwrap();
    assert_eq!(sal[0].1.i64s(), &[0, 0, 0, 0, 0, 2, 0, 0, 3], "la caja 1 se tapa con la 0");
}

/// Sin plazo, el MaxPool rápido de núcleo 6000 sigue por la ruta rápida (1.3 s); la referencia tardaría horas. Solo con
/// plazo o cancelación lo desmesurado pasa a la referencia.
#[test]
fn sin_plazo_el_maxpool_rapido_no_cambia_de_ruta() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let x = Tensor::desde_f32(&[1, 1, 64, 64], &vec![0.5; 4096]).unwrap();
    let p = compilar(modelos::POOL_ENTRADA, true).unwrap();
    let (r, dt) = con_reloj(move || p.correr(&[("x", x)], None).map(|(s, _)| format!("{:?}", s[0].1.forma())).map_err(|e| e.to_string()));
    let r = r.unwrap_or_else(|| panic!("no terminó en {dt:.0} s: fue por la referencia"));
    assert!(r.is_ok(), "{r:?}");
    assert!(dt < 8.0 * f64::from(entorno::saneado::HOLGURA_RELOJ), "tardó {dt:.1} s");
}

/// Einsum "i,j->ij" de dos [2^20]: la salida (2^40 elementos, 8 TiB en f64) se reservaba ANTES de comprobar la forma;
/// la reserva fallaba y el proceso abortaba (`memory allocation failed`). Ahora es un error de forma.
#[test]
fn einsum_exterior_no_reserva_lo_que_no_cabe() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let a = Tensor::desde_f32(&[1 << 20], &vec![1.0; 1 << 20]).unwrap();
    for rapida in [false, true] {
        let p = compilar(modelos::EINSUM_EXTERIOR, rapida).unwrap();
        let e = p.correr(&[("a", a.clone())], None).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("forma demasiado grande"), "rápida={rapida}: {e}");
    }
}

/// La LSTM rápida reservaba su salida sin comprobar la forma (la referencia sí): 2^20 pasos con 4096 de estado son 2^32
/// f32, 16 GiB; la reserva fallaba y el proceso abortaba. Ahora es un error de forma por las dos rutas.
#[test]
fn lstm_rapida_no_reserva_lo_que_no_cabe() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let x = Tensor::desde_f32(&[1 << 20, 1, 1], &vec![0.0; 1 << 20]).unwrap();
    for rapida in [false, true] {
        let p = compilar(modelos::LSTM_SALIDA_ENORME, rapida).unwrap();
        let e = p.correr(&[("x", x.clone())], None).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("forma demasiado grande"), "rápida={rapida}: {e}");
    }
}

/// El compilador del rec pliega SIN inferir antes: la forma de una salida del grafo es la declarada en el modelo. Un
/// ConstantOfShape [2^27] declarado [1] se evaluaba entero (512 MiB) para descartarlo. La cota por valores manda.
#[test]
fn el_plegado_no_cree_la_forma_declarada() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = onnx::cargar_bytes(modelos::CONSTANTE_DECLARADA_CHICA, &onnx::Limites::default()).unwrap();
    let reg = Registro::referencia();
    let mut g = ir::Grafo::desde_onnx(&m).unwrap();
    ir::quitar_identity(&mut g);
    ir::plegar_constantes(&mut g, None, 0).unwrap();
    let evaluados = AtomicUsize::new(0);
    let base = ops_ref::evaluador(&reg);
    let ev = |n: &ir::Nodo, ins: &[Option<&Tensor>]| {
        if n.op.tipo() == "ConstantOfShape" {
            evaluados.fetch_add(1, Ordering::Relaxed);
        }
        base(n, ins)
    };
    ir::plegar_constantes(&mut g, Some(&ev), 1 << 16).unwrap();
    assert_eq!(evaluados.load(Ordering::Relaxed), 0, "el ConstantOfShape de 2^27 declarado [1] se evaluó al compilar");
    assert!(g.nodos.iter().any(|n| n.op.tipo() == "ConstantOfShape"), "debía quedar para la ejecución");
}
