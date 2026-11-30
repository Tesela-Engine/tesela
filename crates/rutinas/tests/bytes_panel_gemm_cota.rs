//! `bytes_panel_gemm` es cota real: se mide en un binario de prueba PROPIO, con una sola prueba, porque el contador de bytes
//! vivos es global y las demás pruebas de `empaque_deduplicado_y_cota` reservan en paralelo (la medición salía intermitente dentro de la suite).
use rutinas::{ancho_panel_actual, bytes_panel_gemm, sgemm_lote_epi, sgemm_lote_vista};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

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

/// `bytes_panel_gemm` es cota de lo que el GEMM de B por filas pide de verdad: por hilo, con k grande y con el reparto de filas.
#[test]
fn bytes_panel_es_cota_real() {
    rutinas::pool::en_paralelo(2, &|| {});
    let mut r = Az(0xdead_beef_cafe_f00d);
    let w = ancho_panel_actual();
    let (mut justos, mut pasados, mut peor) = (0, Vec::new(), 0f64);
    let (mut exceso_max, mut peor_caso) = (0usize, String::new());
    for _ in 0..1500 {
        let (m, n, k) = (r.de(&[1, 2, 7, 8, 9, 33, 200, 800]), r.de(&[2, 3, 15, 16, 17, 32, 33, 64, 97, 480]), r.de(&[1, 2, 33, 500, 4096, 40000]));
        let (l, hilos) = (r.de(&[1, 1, 2, 3, 9, 64]), r.de(&[1, 2, 3, 8, 16, 32]));
        let trans = r.u(2) == 0;
        let (la, lb, lc) = (l * m * k, l * n * k, l * m * n);
        if la.max(lb).max(lc) > 16 << 20 {
            continue;
        }
        let (a, b) = (vec![1f32; la], vec![1f32; lb]);
        let mut c = vec![0f32; lc];
        let ldb = if trans { k } else { n };
        let lote: Vec<_> = (0..l).map(|e| (e * m * k, e * n * k, e * m * n)).collect();
        let base = VIVOS.load(Relaxed);
        PICO.store(base, Relaxed);
        if trans || r.u(2) == 0 {
            sgemm_lote_vista(m, n, k, &lote, &a, k, &b, ldb, trans, &mut c, n, hilos, None).unwrap();
        } else {
            sgemm_lote_epi(m, n, k, &lote, &a, &b, &mut c, hilos, None).unwrap();
        }
        let med = PICO.load(Relaxed).saturating_sub(base);
        let cota = bytes_panel_gemm(m, n, k, l, hilos);
        if med > cota {
            exceso_max = exceso_max.max(med - cota);
            pasados.push(format!("m{m} n{n} k{k} L{l} h{hilos} trans{trans}: {med} > {cota}"));
        }
        if med == cota {
            justos += 1;
        }
        if med > 0 && cota as f64 / med as f64 > peor {
            peor = cota as f64 / med as f64;
            peor_caso = format!("m{m} n{n} k{k} L{l} h{hilos} trans{trans}: medido {med}, cota {cota}");
        }
    }
    eprintln!("panel (w {w}): {justos} justos, razón cota/medido máx {peor:.1} en {peor_caso}, {} pasados: {:?}, exceso máx {exceso_max} B", pasados.len(), pasados.first());
    assert!(exceso_max <= 1024, "{} casos pasan de la cota; primero: {:?}", pasados.len(), pasados.first());
}

