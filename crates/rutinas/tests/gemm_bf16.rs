//! GEMM con pesos bf16 y conv bf16 en varios hilos.
use rutinas::*;

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn rango(&mut self, a: usize, b: usize) -> usize {
        a + (self.sig() % (b - a + 1) as u64) as usize
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| ((self.sig() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
    }
}

#[test]
fn gemm_bf16_coincide_con_la_referencia() {
    if !hay_bf16() {
        return;
    }
    let mut r = Rng(0x0B16);
    for caso in 0..120 {
        let (m, k, n) = (r.rango(1, 40), r.rango(1, 300), r.rango(1, 150));
        let lote = r.rango(1, 3);
        let a = r.vec(lote * m * k);
        let b = r.vec(k * n);
        let bp = empaquetar_b_bf16(k, n, &b).expect("empaquetado bf16");
        let offs: Vec<(usize, usize)> = (0..lote).map(|i| (i * m * k, i * m * n)).collect();
        for hilos in [1, 4] {
            let mut c = vec![f32::NAN; lote * m * n];
            sgemm_lote_emp(m, &offs, &a, &bp, &mut c, hilos).unwrap();
            for i in 0..lote {
                let mut rf = vec![0.0; m * n];
                gemm_bf16_ref(m, n, k, &a[i * m * k..][..m * k], &b, &mut rf);
                let rms = (rf.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / rf.len() as f64).sqrt();
                for q in 0..m * n {
                    let d = (rf[q] as f64 - c[i * m * n + q] as f64).abs();
                    assert!(d <= 1e-5 * (rf[q].abs() as f64 + rms) + 1e-7, "caso {caso} m={m} k={k} n={n} h={hilos} q={q}: ref {} obt {}", rf[q], c[i * m * n + q]);
                }
            }
        }
    }
}

#[test]
fn gemm_bf16_es_determinista_con_cualquier_numero_de_hilos() {
    if !hay_bf16() {
        return;
    }
    let mut r = Rng(77);
    let (m, k, n) = (37, 301, 190);
    let (a, b) = (r.vec(m * k), r.vec(k * n));
    let bp = empaquetar_b_bf16(k, n, &b).unwrap();
    let mut base = vec![0.0; m * n];
    sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut base, 1).unwrap();
    for h in [2, 3, 8] {
        let mut c = vec![1.0; m * n];
        sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut c, h).unwrap();
        assert_eq!(base.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), c.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}

#[test]
fn sin_avx512_bf16_el_empaquetado_se_niega_y_se_cae_a_f32() {
    // con AVX2 forzado en este hilo no hay bf16: el llamador debe quedarse con f32 sin error
    con_isa(Isa::Avx2, || {
        assert!(!hay_bf16());
        assert!(empaquetar_b_bf16(64, 64, &vec![0.5; 64 * 64]).is_none());
    });
    con_isa(Isa::Escalar, || assert!(empaquetar_b_bf16(64, 64, &vec![0.5; 64 * 64]).is_none()));
}

#[test]
fn conv_bf16_en_varios_hilos_da_los_bits_del_serial() {
    if !hay_bf16() {
        return;
    }
    let mut r = Rng(5);
    for (cin, cout, kh, h, w) in [(64usize, 96usize, 1usize, 40usize, 50usize), (48, 64, 3, 30, 33), (32, 160, 1, 9, 9), (128, 256, 3, 14, 14)] {
        let pad = if kh == 3 { 1 } else { 0 };
        let g = Geom { cin, cout, kh, kw: kh, sh: 1, sw: 1, pt: pad, pl: pad, pb: pad, pr: pad };
        let p = Params { pesos: r.vec(cout * cin * kh * kh), sesgo: None, escala: None, desplazamiento: Some(r.vec(cout)), activacion: Activacion::Relu, residual_antes: false };
        let capa = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap().con_bf16().unwrap();
        assert!(capa.es_bf16());
        let (oh, ow) = capa.forma_salida(h, w).unwrap();
        let x = r.vec(cin * h * w);
        let mut ent = vec![0.0; tam_c16(cin, h, w)];
        nchw_a_c16(&x, cin, h, w, &mut ent).unwrap();
        let mut a = vec![f32::NAN; tam_c16(cout, oh, ow)];
        capa.ejecutar(h, w, &ent, &mut a, None).unwrap();
        for hilos in [2, 4, 8] {
            let mut b = vec![f32::NAN; a.len()];
            capa.ejecutar_par(h, w, &ent, &mut b, None, hilos).unwrap();
            assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "cin={cin} cout={cout} k={kh} hilos={hilos}");
        }
    }
}

/// el epílogo fundido (por bloque de filas, por tramo o al final) da los bits de GEMM bf16 + epílogo suelto, y recibe
/// la fila global y la columna correctas.
#[test]
fn gemm_bf16_con_epilogo_da_los_bits_del_gemm_mas_epilogo_suelto() {
    if !hay_bf16() {
        return;
    }
    let mut r = Rng(0x24B);
    // (m, k, n, lote): filas de sobra, pocas filas, n > 1024, no múltiplos de 8 ni de 32, C chica (camino serie).
    let casos = [(200, 96, 160, 1), (37, 301, 190, 2), (1, 64, 1536, 1), (5, 33, 70, 3), (130, 384, 1100, 1), (64, 512, 2048, 1), (3, 17, 31, 2)];
    for (m, k, n, lote) in casos {
        let a = r.vec(lote * m * k);
        let b = r.vec(k * n);
        let sesgo = r.vec(n);
        let bp = empaquetar_b_bf16(k, n, &b).expect("empaquetado bf16");
        let offs: Vec<(usize, usize)> = (0..lote).map(|i| (i * m * k, i * m * n)).collect();
        let epi = |fila: usize, col0: usize, d: &mut [f32]| {
            for (j, v) in d.iter_mut().enumerate() {
                *v = (*v + sesgo[col0 + j]) * 1.5 + fila as f32 * 1e-3;
            }
        };
        for hilos in [1, 3, 8] {
            let mut sep = vec![f32::NAN; lote * m * n];
            sgemm_lote_emp(m, &offs, &a, &bp, &mut sep, hilos).unwrap();
            for f in 0..lote * m {
                epi(f, 0, &mut sep[f * n..(f + 1) * n]);
            }
            let mut fus = vec![f32::NAN; lote * m * n];
            sgemm_lote_emp_epi(m, &offs, &a, &bp, &mut fus, hilos, Some(&epi)).unwrap();
            assert!(sep.iter().zip(&fus).all(|(x, y)| x.to_bits() == y.to_bits()), "m={m} k={k} n={n} lote={lote} h={hilos}");
        }
    }
}

/// A se convierte por grupos de filas dentro de la tarea; el resultado es el de siempre (mismos bits) con K chico, grande y tan
/// grande que el grupo no cabe en la pila (camino de respaldo), con y sin epílogo, a 1 y a varios hilos.
#[test]
fn gemm_bf16_conversion_por_bloque_da_los_mismos_bits() {
    if !hay_bf16() {
        return;
    }
    let mut r = Rng(0x27A);
    let casos = [(512, 180, 180), (300, 1536, 64), (100, 5000, 40), (257, 33, 17), (64, 8, 200), (9, 90, 31)];
    for (m, k, n) in casos {
        let a = r.vec(m * k);
        let b = r.vec(k * n);
        let bp = empaquetar_b_bf16(k, n, &b).expect("empaquetado bf16");
        let mut c1 = vec![f32::NAN; m * n];
        sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut c1, 1).unwrap();
        let mut refc = vec![0.0; m * n];
        gemm_bf16_ref(m, n, k, &a, &b, &mut refc);
        let tol = 1e-3 * (k as f32).sqrt();
        assert!(c1.iter().zip(&refc).all(|(x, y)| (x - y).abs() <= tol), "contra la referencia m={m} k={k} n={n}");
        for hilos in [2, 3, 8] {
            let mut c = vec![f32::NAN; m * n];
            sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut c, hilos).unwrap();
            assert!(c.iter().zip(&c1).all(|(x, y)| x.to_bits() == y.to_bits()), "m={m} k={k} n={n} h={hilos}");
            let mut ce = vec![f32::NAN; m * n];
            sgemm_lote_emp_epi(m, &[(0, 0)], &a, &bp, &mut ce, hilos, Some(&|_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|v| *v += 1.0))).unwrap();
            assert!(ce.iter().zip(&c1).all(|(x, y)| (x - (y + 1.0)).abs() == 0.0 || x.to_bits() == (y + 1.0).to_bits()), "epi m={m} k={k} n={n} h={hilos}");
        }
    }
}

/// / revisión: un epílogo que vuelve a llamar a un GEMM bf16 en el mismo hilo no pisa nada de la llamada exterior
/// (ningún búfer por hilo queda prestado mientras corre el epílogo).
#[test]
fn gemm_bf16_epilogo_que_reentra_en_el_gemm_no_pisa_la_llamada_exterior() {
    if !hay_bf16() {
        return;
    }
    let mut r = Rng(0x27B);
    for (m, k, n) in [(200, 96, 160), (37, 301, 190), (1, 64, 1536), (130, 1536, 300)] {
        let a = r.vec(m * k);
        let b = r.vec(k * n);
        let bp = empaquetar_b_bf16(k, n, &b).expect("empaquetado bf16");
        // GEMM interior de otra forma, con A grande para forzar que cualquier búfer compartido se redimensione y se pise.
        let (mi, ki, ni) = (300, 700, 40);
        let ai = r.vec(mi * ki);
        let bi = empaquetar_b_bf16(ki, ni, &r.vec(ki * ni)).expect("empaquetado bf16");
        for hilos in [1, 3, 8] {
            let mut sin = vec![f32::NAN; m * n];
            sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut sin, hilos).unwrap();
            let epi = |_f: usize, _c: usize, d: &mut [f32]| {
                let mut ci = vec![0.0f32; mi * ni];
                sgemm_lote_emp(mi, &[(0, 0)], &ai, &bi, &mut ci, 1).unwrap();
                std::hint::black_box(&ci);
                d.iter_mut().for_each(|v| *v += 1.0);
            };
            let mut con = vec![f32::NAN; m * n];
            sgemm_lote_emp_epi(m, &[(0, 0)], &a, &bp, &mut con, hilos, Some(&epi)).unwrap();
            assert!(con.iter().zip(&sin).all(|(x, y)| x.to_bits() == (y + 1.0).to_bits()), "m={m} k={k} n={n} h={hilos}");
        }
    }
}
