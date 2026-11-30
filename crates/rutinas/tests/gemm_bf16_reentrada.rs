//! Revisión: el epílogo es código del llamador y corre DENTRO de `gemm_bf16::lote`; si llama a otro GEMM
//! bf16 en el mismo hilo, no puede pisar ni reasignar la A convertida de la llamada externa.
use rutinas::*;
use std::sync::atomic::{AtomicU32, Ordering};

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| ((self.sig() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
    }
}

/// `grande`: la interna necesita un búfer mucho mayor (fuerza a reasignar el del hilo); si no, misma K (lo sobrescribiría).
fn reentrada(grande: bool, hilos: usize) {
    let mut r = Rng(0x5EED);
    let (m, k, n) = (64usize, if grande { 1 << 16 } else { 4096usize }, 64usize);
    let a = r.vec(m * k);
    let b = r.vec(k * n);
    let bp = empaquetar_b_bf16(k, n, &b).expect("bf16");
    let (mi, ki) = if grande { (16usize, 1 << 20) } else { (m, k) };
    let ai: Vec<f32> = r.vec(mi * ki).iter().map(|x| x * 100.0).collect();
    let bi = r.vec(ki * 32);
    let bpi = empaquetar_b_bf16(ki, 32, &bi).expect("bf16");
    let mut ref_c = vec![0.0f32; m * n];
    sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut ref_c, 1).unwrap();
    let llamadas = AtomicU32::new(0);
    let epi = |_f: usize, _c: usize, _d: &mut [f32]| {
        if llamadas.fetch_add(1, Ordering::Relaxed) == 0 {
            let mut ci = vec![0.0f32; mi * 32];
            sgemm_lote_emp(mi, &[(0, 0)], &ai, &bpi, &mut ci, 1).unwrap();
        }
    };
    let mut c = vec![0.0f32; m * n];
    sgemm_lote_emp_epi(m, &[(0, 0)], &a, &bp, &mut c, hilos, Some(&epi)).unwrap();
    assert!(llamadas.load(Ordering::Relaxed) > 0, "el epílogo no corrió");
    let malas = ref_c.iter().zip(&c).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(malas, 0, "grande={grande} hilos={hilos}: {malas} de {} elementos distintos", m * n);
}

#[test]
fn un_epilogo_que_llama_a_otro_gemm_bf16_no_pisa_la_a_convertida() {
    if !hay_bf16() {
        return;
    }
    for hilos in [1, 4] {
        reentrada(false, hilos);
        reentrada(true, hilos);
    }
}
