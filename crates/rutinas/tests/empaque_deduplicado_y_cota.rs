//! Robustez: deduplicación, retención y cota del panel.
use rutinas::atencion::{GeomAtencion, MAX_EMPAQUE, atencion_teselas_tope, bytes_empaque};
use rutinas::{Corte, ErrorRutinas, ancho_panel_actual, bytes_panel_gemm, con_tope_hilo, estado_reserva, vaciar_reserva};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

struct Contador;
static VIVOS: AtomicUsize = AtomicUsize::new(0);
static PICO: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Contador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PICO.fetch_max(VIVOS.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            PICO.fetch_max(VIVOS.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        VIVOS.fetch_sub(l.size(), Relaxed);
    }
}
#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());
fn serie() -> std::sync::MutexGuard<'static, ()> {
    SERIE.lock().unwrap_or_else(|e| e.into_inner())
}

struct Az(u64);
impl Az {
    fn s(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn u(&mut self, n: usize) -> usize {
        (self.s() >> 33) as usize % n
    }
    fn de(&mut self, l: &[usize]) -> usize {
        l[self.u(l.len())]
    }
    fn v(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| ((self.s() >> 40) as u32 as f32 / 16777216.0 - 0.5) * 8.0).collect()
    }
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}

/// K y V de varias vistas: repetidas, disjuntas, solapadas (a un elemento de distancia) y con zancada mayor que la cabeza.
/// El empaque deduplicado debe dar los mismos bits que empaquetar en cada tesela, y su tamaño debe contar solo los distintos.
#[test]
fn dedup_con_vistas_repetidas_y_solapadas() {
    let _s = serie();
    let w = ancho_panel_actual();
    let mut r = Az(0x9e37_79b9_7f4a_7c15);
    let (mut con_rep, mut con_solape) = (0, 0);
    for _ in 0..600 {
        let (m, n, dh, dv) = (r.de(&[33, 64, 65, 129, 200]), r.de(&[64, 96, 97, 480]), r.de(&[2, 3, 12, 33]), r.de(&[2, 17, 33, 64]));
        let (ldk, ldv) = (dh + r.de(&[0, 3]), dv + r.de(&[0, 5]));
        let l = 1 + r.u(10);
        let filas = r.de(&[32, 64]);
        let nvistas = 1 + r.u(4);
        // vistas: 0 = base; una a un elemento (solape); el resto, disjuntas
        let solape = r.u(3) == 0;
        let desp = |paso: usize, i: usize| if solape && i == 1 { 1 } else { i * paso };
        let (pk, pv) = (n * ldk + dh, n * ldv + dv);
        let vk: Vec<usize> = (0..nvistas).map(|i| desp(pk, i)).collect();
        let vv: Vec<usize> = (0..nvistas).map(|i| desp(pv, i)).collect();
        let (ldq, ldo) = (dh, dv);
        let lote: Vec<_> = (0..l).map(|e| (e * m * ldq, vk[r.u(nvistas)], vv[r.u(nvistas)], e * m * ldo)).collect();
        let (q, k, v) = (r.v(l * m * ldq), r.v((nvistas + 1) * pk), r.v((nvistas + 1) * pv));
        let g = GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo };
        let (mut a, mut b) = (vec![0f32; l * m * ldo], vec![0f32; l * m * ldo]);
        atencion_teselas_tope(g, &lote, &q, &k, &v, &mut a, filas, 1 + r.u(4), None, None, 0).unwrap();
        atencion_teselas_tope(g, &lote, &q, &k, &v, &mut b, filas, 1 + r.u(4), None, None, MAX_EMPAQUE).unwrap();
        assert_eq!(bits(&a), bits(&b), "m{m} n{n} dh{dh} dv{dv} ldk{ldk} ldv{ldv} L{l} {lote:?}");
        if m.div_ceil(filas) >= 2 {
            let cuenta = |f: &dyn Fn(&(usize, usize, usize, usize)) -> usize| {
                let mut u: Vec<usize> = lote.iter().map(f).collect();
                u.sort();
                u.dedup();
                u.len()
            };
            let (uk, uv) = (cuenta(&|x| x.1), cuenta(&|x| x.2));
            if uk < l || uv < l {
                con_rep += 1;
            }
            con_solape += solape as usize;
            let esp = uk * (n.div_ceil(w) * w * dh * 4 + 64) + uv * (dv.div_ceil(w) * w * n * 4 + 64);
            assert_eq!(bytes_empaque(g, &lote, filas), Some(esp));
        }
    }
    eprintln!("dedup: {con_rep} casos con repetidas, {con_solape} con solape");
    assert!(con_rep > 50 && con_solape > 50);
}

#[allow(clippy::too_many_arguments)]
fn caso(m: usize, n: usize, dh: usize, dv: usize, l: usize, filas: usize, hilos: usize, corte: Option<&Corte<'_>>) -> Result<(), ErrorRutinas> {
    let g = GeomAtencion { m, n, dh, dv, ldq: l * dh, ldk: l * dh, ldv: l * dv, ldo: l * dv };
    let lote: Vec<_> = (0..l).map(|e| (e * dh, e * dh, e * dv, e * dv)).collect();
    let (q, k, v) = (vec![0.25f32; m * l * dh], vec![0.5f32; n * l * dh], vec![0.75f32; n * l * dv]);
    let mut sal = vec![0f32; m * l * dv];
    atencion_teselas_tope(g, &lote, &q, &k, &v, &mut sal, filas, hilos, None, corte, MAX_EMPAQUE)
}

#[test]
fn reciclar_muchas_veces_no_crece() {
    let _s = serie();
    vaciar_reserva();
    let (u0, ..) = estado_reserva();
    caso(300, 512, 64, 64, 6, 64, 4, None).unwrap();
    let (u1, l1, ..) = estado_reserva();
    assert_eq!(u1, u0, "cuenta en uso tras la primera");
    assert!(l1 > 0 && l1 <= 2 << 20, "libres {l1}");
    for _ in 0..300 {
        caso(300, 512, 64, 64, 6, 64, 4, None).unwrap();
    }
    let (u2, l2, ..) = estado_reserva();
    eprintln!("reciclar: libres {l1} -> {l2}, en uso {u0} -> {u2}");
    assert_eq!((u2, l2), (u0, l1));
}

#[test]
fn varias_atenciones_se_estabilizan() {
    let _s = serie();
    vaciar_reserva();
    let formas = [(300, 512, 64, 64), (300, 480, 48, 64), (200, 640, 32, 96), (129, 1024, 16, 16)];
    let mut libres = Vec::new();
    for _ in 0..40 {
        for &(m, n, dh, dv) in formas.iter().chain(formas.iter().rev()) {
            caso(m, n, dh, dv, 4, 64, 4, None).unwrap();
        }
        libres.push(estado_reserva().1);
    }
    eprintln!("varias: libres tras pasada 1 {}, pasada 40 {}", libres[0], libres[39]);
    assert_eq!(libres[1], libres[39]);
    assert!(libres[39] <= 16 << 20);
}

/// Formas que crecen (un Loop con la secuencia creciente): cada llamada deja un bloque que no cabe en la siguiente.
#[test]
fn formas_crecientes_cuanto_queda() {
    let _s = serie();
    vaciar_reserva();
    let l0 = estado_reserva().1;
    for i in 0..60 {
        caso(129, 480 + 32 * i, 64, 64, 6, 64, 4, None).unwrap();
    }
    let l1 = estado_reserva().1;
    eprintln!("crecientes: retenido {:.1} MiB tras 60 llamadas", (l1 - l0) as f64 / (1 << 20) as f64);
    let _g = con_tope_hilo(1 << 20);
    vaciar_reserva();
    for i in 0..60 {
        caso(129, 480 + 32 * i, 64, 64, 6, 64, 4, None).unwrap();
    }
    let l2 = estado_reserva().1;
    eprintln!("crecientes con tope 1 MiB: retenido {:.2} MiB", l2 as f64 / (1 << 20) as f64);
    assert!(l2 <= 1 << 20);
}

#[test]
fn mayor_de_16_mib_no_queda() {
    let _s = serie();
    vaciar_reserva();
    let (u0, ..) = estado_reserva();
    for _ in 0..3 {
        caso(300, 2048, 128, 128, 12, 48, 4, None).unwrap();
        let (u, l, ..) = estado_reserva();
        assert_eq!((u, l), (u0, 0), "en uso y libres tras un temporal > 16 MiB");
    }
}

/// Un temporal > 16 MiB no se retiene. Con el corte a mitad de la fase de empaque se sale por la vuelta temprana.
#[test]
fn corte_en_la_fase_de_empaque_tampoco_retiene() {
    let _s = serie();
    vaciar_reserva();
    let bandera = AtomicBool::new(false);
    let (u0, ..) = estado_reserva();
    let fin = AtomicBool::new(false);
    let r = std::thread::scope(|s| {
        s.spawn(|| {
            while !fin.load(Relaxed) {
                if estado_reserva().0 > u0 + (8 << 20) {
                    bandera.store(true, Relaxed);
                }
                std::hint::spin_loop();
            }
        });
        let c = Corte { bandera: Some(&bandera), plazo: None };
        let r = caso(300, 2048, 128, 128, 12, 48, 2, Some(&c));
        fin.store(true, Relaxed);
        r
    });
    let (_, l, ..) = estado_reserva();
    eprintln!("corte: {r:?}, retenido {:.1} MiB", l as f64 / (1 << 20) as f64);
    assert!(matches!(r, Err(ErrorRutinas::Cortado)));
    assert_eq!(l, 0, "quedó retenido un temporal mayor que RETENER_MAX");
}

/// Sin panel (B por filas, `n` múltiplo del ancho, `m <= mr`) no se cuenta nada; con B traspuesta, igual que antes.
#[test]
fn panel_no_se_cuenta_si_no_se_usa() {
    let w = ancho_panel_actual();
    assert_eq!(rutinas::bytes_panel_gemm_b(1, 2 * w, 8192, 1, 8, false), 0);
    assert_eq!(rutinas::bytes_panel_gemm_b(6, 2 * w, 8192, 3, 8, false), 0);
    assert_eq!(rutinas::bytes_panel_gemm_b(1, 2 * w, 8192, 1, 8, true), bytes_panel_gemm(1, 2 * w, 8192, 1, 8));
    assert_eq!(rutinas::bytes_panel_gemm_b(1, 2 * w + 1, 8192, 1, 8, false), bytes_panel_gemm(1, 2 * w + 1, 8192, 1, 8));
    assert_eq!(rutinas::bytes_panel_gemm_b(64, 2 * w, 8192, 1, 8, false), bytes_panel_gemm(64, 2 * w, 8192, 1, 8));
}
