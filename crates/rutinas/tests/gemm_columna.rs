//! SGEMM con n = 1: producto punto con 4 acumuladores de vector. Contra una referencia f64 (todas las formas de
//! cola de k, lotes y hilos) y con un error que crece como raiz(k/64): el de la cadena única de f32 de antes lo superaba.
use rutinas::*;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn error_maximo(m: usize, k: usize, lote: usize, hilos: usize) -> f64 {
    let mut r = Rng(0xD1B54A32D192ED03 ^ (m * 131 + k * 7 + lote) as u64);
    let a: Vec<f32> = (0..lote * m * k).map(|_| r.f()).collect();
    let b: Vec<f32> = (0..lote * k).map(|_| r.f()).collect();
    let offs: Vec<(usize, usize, usize)> = (0..lote).map(|i| (i * m * k, i * k, i * m)).collect();
    let mut c = vec![f32::NAN; lote * m];
    sgemm_lote(m, 1, k, &offs, &a, &b, &mut c, hilos).unwrap();
    let mut peor = 0.0f64;
    for l in 0..lote {
        for i in 0..m {
            let exacto: f64 = (0..k).map(|j| a[l * m * k + i * k + j] as f64 * b[l * k + j] as f64).sum();
            peor = peor.max((c[l * m + i] as f64 - exacto).abs());
        }
    }
    peor
}

#[test]
fn columna_unica_contra_f64_en_todas_las_colas() {
    for &k in &[1usize, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 1000] {
        for &(m, lote, hilos) in &[(1usize, 1usize, 1usize), (5, 3, 1), (64, 2, 4)] {
            let e = error_maximo(m, k, lote, hilos);
            assert!(e <= 1e-6 * (k as f64).sqrt() + 1e-6, "k={k} m={m} lote={lote}: error {e}");
        }
    }
}

#[test]
fn columna_unica_grande_con_hilos() {
    // por encima del umbral de reparto entre hilos (flops >= 3e7)
    let e = error_maximo(4096, 4096, 1, 4);
    assert!(e <= 5e-5, "error {e}");
}

#[test]
fn columna_unica_error_menor_que_una_cadena_f32() {
    // k largo: la cadena única acumulaba ~raiz(k)*2^-24; con 64 carriles sale unas 8 veces menor.
    let k = 16384;
    let e = error_maximo(8, k, 1, 1);
    let cadena = {
        let mut r = Rng(0xD1B54A32D192ED03 ^ (8 * 131 + k * 7 + 1) as u64);
        let a: Vec<f32> = (0..8 * k).map(|_| r.f()).collect();
        let b: Vec<f32> = (0..k).map(|_| r.f()).collect();
        let mut peor = 0.0f64;
        for i in 0..8 {
            let mut s = 0.0f32;
            let mut x = 0.0f64;
            for j in 0..k {
                s = a[i * k + j].mul_add(b[j], s);
                x += a[i * k + j] as f64 * b[j] as f64;
            }
            peor = peor.max((s as f64 - x).abs());
        }
        peor
    };
    assert!(e < cadena / 2.0, "carriles {e} vs cadena {cadena}");
}
