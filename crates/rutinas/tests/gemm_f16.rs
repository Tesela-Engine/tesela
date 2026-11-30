//! GEMM con B empaquetada en binary16: con pesos ya representables en f16 da bit a bit lo mismo que la B f32
//! empaquetada (mismo orden de acumulación); con pesos f32 cualesquiera el error queda dentro de 2^-11 por peso.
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

fn a_f16_y_vuelta(x: f32) -> f32 {
    // redondeo al más cercano par a 11 bits de mantisa (rango normal de los datos de prueba)
    let b = x.to_bits();
    let bajo = b & 0x1FFF;
    let mut r = b & !0x1FFF;
    if bajo > 0x1000 || (bajo == 0x1000 && (b & 0x2000) != 0) {
        r = r.wrapping_add(0x2000);
    }
    f32::from_bits(r)
}

fn corre(m: usize, k: usize, n: usize, exacto: bool) {
    if !hay_avx512() {
        return;
    }
    let mut r = Rng(0x9E3779B97F4A7C15 ^ (m * 31 + k * 7 + n) as u64);
    let a: Vec<f32> = (0..m * k).map(|_| r.f()).collect();
    let b: Vec<f32> = (0..k * n).map(|_| if exacto { a_f16_y_vuelta(r.f()) } else { r.f() }).collect();
    let bf = empaquetar_b(k, n, &b).unwrap();
    let bh = empaquetar_b_f16(k, n, &b).unwrap();
    assert!(bh.es_f16() && !bf.es_f16());
    let (mut c1, mut c2) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
    sgemm_lote_emp(m, &[(0, 0)], &a, &bf, &mut c1, 4).unwrap();
    sgemm_lote_emp(m, &[(0, 0)], &a, &bh, &mut c2, 4).unwrap();
    if exacto {
        assert!(c1.iter().zip(&c2).all(|(x, y)| x.to_bits() == y.to_bits()), "m={m} k={k} n={n}: no es bit a bit");
    } else {
        let mut ref64 = vec![0.0f64; m * n];
        for i in 0..m {
            for kk in 0..k {
                for j in 0..n {
                    ref64[i * n + j] += a[i * k + kk] as f64 * b[kk * n + j] as f64;
                }
            }
        }
        let cota = k as f64 * 2f64.powi(-11) + 1e-4;
        let (e1, e2) = c1.iter().zip(&c2).zip(&ref64).fold((0.0f64, 0.0f64), |(m1, m2), ((x, y), z)| (m1.max((*x as f64 - z).abs()), m2.max((*y as f64 - z).abs())));
        assert!(e1 < 1e-3 && e2 < cota, "m={m} k={k} n={n}: error f32 {e1} f16 {e2} cota {cota}");
    }
}

fn hay_avx512() -> bool {
    isa() == Isa::Avx512
}

#[test]
fn f16_exacto_bit_a_bit() {
    for &(m, k, n) in &[(1, 64, 32), (3, 384, 50000), (3, 384, 100), (8, 200, 33), (13, 17, 31), (5, 1, 1), (2, 130, 513)] {
        corre(m, k, n, true);
    }
}

#[test]
fn f16_error_acotado() {
    for &(m, k, n) in &[(3, 384, 1000), (7, 129, 70)] {
        corre(m, k, n, false);
    }
}
