//! los búferes del hilo de la Conv densa en INT8 (`CUANT`, la entrada cuantizada) y la conversión a bf16
//! que hace la ventana (`ESCRATCH` desde `ejecutar_ventana`: det por franjas y cola) crecían con la entrada con `resize`
//! dentro del núcleo y quedaban retenidos en el hilo tras la llamada. Con un tope del hilo (`con_tope_hilo`, lo que pone
//! el ejecutor con un tope de memoria M: M/16), lo que queda vivo tras la llamada no pasa de ese tope.
//!
//! El asignador cuenta todo el montón del proceso: las pruebas de este binario van en serie (`SERIE`).
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use rutinas::*;

struct Contador;
static VIVOS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Contador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: se delega en el asignador del sistema con el mismo `Layout`.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            VIVOS.fetch_add(l.size(), Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: ídem.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            VIVOS.fetch_add(l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` salió de este asignador con este `Layout`.
        unsafe { System.dealloc(p, l) };
        VIVOS.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        // SAFETY: `p` salió de este asignador con `l`; el sistema copia y libera.
        let q = unsafe { System.realloc(p, l, nuevo) };
        if !q.is_null() {
            if nuevo >= l.size() {
                VIVOS.fetch_add(nuevo - l.size(), Relaxed);
            } else {
                VIVOS.fetch_sub(l.size() - nuevo, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

fn mib(b: usize) -> f64 {
    b as f64 / MIB as f64
}

/// Conv 1x1 de 16 a 16 canales en NCHWc16, en INT8 o en bf16.
fn capa(int8: bool) -> ConvDensa {
    let (cin, cout) = (16usize, 16usize);
    let g = Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let p = Params { pesos: vec![0.01; cout * cin], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let c = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
    if int8 { c.con_int8(&vec![1i8; cout * cin], &vec![0.01; cout]).unwrap() } else { c.con_bf16().unwrap() }
}

/// Corre la capa (por `ejecutar` o por `ejecutar_ventana`) en `lado x lado` con el tope del hilo en 1 MiB y devuelve lo
/// que quedó vivo tras la llamada (sin la reserva de búferes, que tiene su tope aparte). Antes, una llamada chica en el
/// mismo hilo: lo que el hilo retiene por ser chico va a la base. Cada medida va en un hilo nuevo (búferes del hilo vacíos).
fn retenido(c: &ConvDensa, lado: usize, ventana: bool) -> usize {
    std::thread::scope(|s| s.spawn(|| retenido_en_hilo(c, lado, ventana)).join().unwrap())
}

fn retenido_en_hilo(c: &ConvDensa, lado: usize, ventana: bool) -> usize {
    let correr = |n: usize, x: &[f32], y: &mut [f32]| {
        let _t = con_tope_hilo(MIB);
        let pl = n * n * 16;
        if ventana { c.ejecutar_ventana(n, n, x, pl, y, pl, None).unwrap() } else { c.ejecutar(n, n, x, y, None).unwrap() }
    };
    let (xc, mut yc) = (vec![0.5f32; 16 * 16 * 16], vec![0f32; 16 * 16 * 16]);
    let (x, mut y) = (vec![0.5f32; lado * lado * 16], vec![0f32; lado * lado * 16]);
    correr(16, &xc, &mut yc);
    vaciar_reserva();
    let base = VIVOS.load(Relaxed);
    correr(lado, &x, &mut y);
    vaciar_reserva();
    let r = VIVOS.load(Relaxed).saturating_sub(base);
    assert!(y.iter().any(|v| *v != 0.0), "la capa no escribió la salida");
    r
}

/// `CUANT` (u8 por elemento NCHWc16 + 8 B por píxel) crecía dentro del núcleo y quedaba en el hilo. A 512x512 con
/// 16 canales son 6 MiB.
#[test]
fn int8_no_retiene_la_entrada_cuantizada() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    if !hay_vnni() {
        eprintln!("sin VNNI: se salta");
        return;
    }
    let c = capa(true);
    assert!(c.es_int8());
    let (r, rv) = (retenido(&c, 512, false), retenido(&c, 512, true));
    eprintln!("INT8: retenido {:.2} MiB por `ejecutar`, {:.2} MiB por la ventana", mib(r), mib(rv));
    assert!(r <= MIB, "tras la Conv INT8 (`ejecutar`) quedaron {:.1} MiB en el hilo con un tope de 1 MiB", mib(r));
    assert!(rv <= MIB, "tras la Conv INT8 (ventana) quedaron {:.1} MiB en el hilo con un tope de 1 MiB", mib(rv));
}

/// por la ventana, la conversión a bf16 (`ESCRATCH`, 2 B por elemento NCHWc16) crecía dentro del núcleo y quedaba
/// en el hilo ( solo lo había cerrado en `ejecutar`). A 512x512 con 16 canales son 8 MiB.
#[test]
fn bf16_por_ventana_no_retiene_la_entrada_convertida() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let c = capa(false);
    if !c.es_bf16() {
        eprintln!("sin AVX512_BF16 (o con TESELA_ISA más bajo): se salta");
        return;
    }
    let r = retenido(&c, 512, true);
    eprintln!("bf16 (ventana): retenido {:.2} MiB", mib(r));
    assert!(r <= MIB, "tras la Conv bf16 por ventana quedaron {:.1} MiB en el hilo con un tope de 1 MiB", mib(r));
}

/// la A convertida del lote bf16 (`AESC`, 2 B por elemento de A y por entrada del lote) crecía
/// con `resize`: si el sistema no daba la memoria, el proceso abortaba. Un lote cuyas entradas leen todas la misma A
/// (permitido: solo las regiones de C deben ser disjuntas) pide 2 TiB con A de 16 MiB y C de 64 MiB; ahora es un
/// `SinMemoria` de la llamada y el proceso sigue.
#[test]
fn bf16_lote_que_no_cabe_es_un_error_y_no_un_aborto() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    if !hay_bf16() {
        eprintln!("sin AVX512_BF16 (o con TESELA_ISA más bajo): se salta");
        return;
    }
    let (m, k, n) = (64usize, 65536usize, 1usize);
    let Some(bp) = empaquetar_b_bf16(k, n, &vec![0.01f32; k * n]) else {
        eprintln!("la B no se empaquetó en bf16: se salta");
        return;
    };
    let a = vec![0.5f32; m * k];
    let l = 1usize << 18; // 2^18 · 64 · 65536 · 2 B = 2 TiB de A convertida
    let lote: Vec<(usize, usize)> = (0..l).map(|i| (0, i * m * n)).collect();
    let mut c = vec![0f32; l * m * n];
    let r = sgemm_lote_emp(m, &lote, &a, &bp, &mut c, 1);
    assert!(matches!(r, Err(ErrorRutinas::SinMemoria(_))), "un lote bf16 de 2 TiB de A convertida dio {r:?}");
}

/// la depthwise 3x3 rápida usa una fila de ceros fija de `ANCHO_MAX` = 8192 columnas; una entrada más ancha va por
/// la ruta general. En 8193 la salida es la de la ruta general bit a bit (antes iba por la rápida, que redondea distinto);
/// en 8192 sigue la rápida, igual a la general dentro de la tolerancia de las pruebas de dw3.
#[test]
fn depthwise_3x3_mas_ancha_que_la_fila_de_ceros_va_por_la_ruta_general() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (cin, h) = (32usize, 4usize);
    let g = Geom { cin, cout: cin, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let pesos: Vec<f32> = (0..cin * 9).map(|i| ((i * 37 % 101) as f32 - 50.0) / 97.0).collect();
    let p = Params { pesos, sesgo: Some(vec![0.125; cin]), escala: None, desplazamiento: None, activacion: Activacion::HardSwish, residual_antes: false };
    for w in [8192usize, 8193] {
        let rapida = Depthwise::nueva(g, p.clone()).unwrap();
        let general = Depthwise::nueva(g, p.clone()).unwrap().sin_ruta_dw3();
        let mut e = Buf64::ceros(tam_c16(cin, h, w));
        for (i, v) in e.como_mut().iter_mut().enumerate() {
            *v = ((i * 7919 % 1009) as f32 - 504.0) / 251.0;
        }
        let corre = |c: &Depthwise| {
            let mut s = Buf64::ceros(tam_c16(cin, h, w));
            c.ejecutar_par(h, w, e.como_ref(), s.como_mut(), None, 4).unwrap();
            s.como_ref().to_vec()
        };
        let (a, b) = (corre(&rapida), corre(&general));
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in a.iter().zip(&b) {
            num += ((*x as f64) - (*y as f64)).powi(2);
            den += (*y as f64).powi(2);
        }
        let rel = (num / den.max(1e-30)).sqrt();
        if w > 8192 {
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "w={w}: no fue por la ruta general (error relativo {rel:.2e})");
        } else {
            assert!(rel < 1e-5, "w={w}: la ruta rápida se aparta de la general: {rel:.2e}");
        }
    }
}
