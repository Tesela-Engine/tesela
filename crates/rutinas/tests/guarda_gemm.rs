//! SGEMM (f32, empaquetada f32/f16/bf16, lotes y epílogo) con A, B y C en búferes con página de guarda, en
//! geometrías de borde (1, MR±1, NR±1, primos, K grande) y en cada ISA SIMD, contra `sgemm_ref`/`gemm_bf16_ref`.
//! Además, los chequeos de tamaño que desbordaban y los lotes que solapan C.
mod guarda;
use guarda::*;
use rutinas::*;

const MS: [usize; 10] = [1, 2, 5, 6, 7, 8, 9, 13, 17, 33];
const NS: [usize; 14] = [1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 97];
const KS: [usize; 14] = [1, 2, 3, 15, 16, 17, 31, 63, 64, 65, 127, 128, 129, 257];

fn referencia(m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], b: &[f32], clen: usize) -> Vec<f32> {
    let mut r = vec![f32::NAN; clen];
    for &(oa, ob, oc) in lote {
        sgemm_ref(m, n, k, &a[oa..oa + m * k], &b[ob..ob + k * n], &mut r[oc..oc + m * n]);
    }
    r
}

/// Recorre la rejilla de geometrías; `f(m, n, k, lado, isa, hilos, nlote)`.
fn rejilla(mut f: impl FnMut(usize, usize, usize, Lado, Isa, usize, usize)) {
    for isa in isas_simd() {
        for &m in &MS {
            for &n in &NS {
                for &k in &KS {
                    let hilos = if (m + n + k) % 2 == 0 { 1 } else { 3 };
                    let nlote = if (m * n + k) % 3 == 0 { 2 } else { 1 };
                    for lado in LADOS {
                        f(m, n, k, lado, isa, hilos, nlote);
                    }
                }
            }
        }
    }
}

#[test]
fn sgemm_lote_con_guardas() {
    rejilla(|m, n, k, lado, isa, hilos, nl| {
        caso(format!("sgemm_lote {isa:?} m{m} n{n} k{k} {lado:?} h{hilos} lote{nl}"));
        let a = aleatorio(nl * m * k, 1, lado);
        let b = aleatorio(nl * k * n, 2, lado);
        let mut c = Guardado::lleno(nl * m * n, lado, f32::NAN);
        let lote: Vec<Offsets> = (0..nl).map(|i| (i * m * k, i * k * n, (nl - 1 - i) * m * n)).collect();
        con_isa(isa, || sgemm_lote(m, n, k, &lote, &a, &b, &mut c, hilos)).unwrap();
        cerca(&c, &referencia(m, n, k, &lote, &a, &b, nl * m * n), 1e-4, &format!("{isa:?} {m}x{n}x{k}"));
    });
}

#[test]
fn sgemm_lote_epi_recibe_tramos_dentro_de_c() {
    rejilla(|m, n, k, lado, isa, hilos, nl| {
        if k % 2 == 0 {
            return;
        }
        caso(format!("sgemm_lote_epi {isa:?} m{m} n{n} k{k} {lado:?} h{hilos} lote{nl}"));
        let a = aleatorio(nl * m * k, 3, lado);
        let b = aleatorio(k * n, 4, lado);
        let mut c = Guardado::lleno(nl * m * n, lado, f32::NAN);
        let lote: Vec<Offsets> = (0..nl).map(|i| (i * m * k, 0, i * m * n)).collect();
        let epi = |fila: usize, col0: usize, d: &mut [f32]| {
            assert!(fila < nl * m && col0 + d.len() <= n, "epílogo fuera de C: fila {fila} col0 {col0} largo {}", d.len());
            d.iter_mut().enumerate().for_each(|(j, x)| *x += (fila * n + col0 + j) as f32);
        };
        con_isa(isa, || sgemm_lote_epi(m, n, k, &lote, &a, &b, &mut c, hilos, Some(&epi))).unwrap();
        let mut r = referencia(m, n, k, &lote, &a, &b, nl * m * n);
        r.iter_mut().enumerate().for_each(|(i, x)| *x += i as f32);
        cerca(&c, &r, 1e-4, &format!("epi {isa:?} {m}x{n}x{k}"));
    });
}

#[test]
fn sgemm_empaquetada_f32_con_guardas() {
    rejilla(|m, n, k, lado, isa, hilos, nl| {
        caso(format!("sgemm_lote_emp {isa:?} m{m} n{n} k{k} {lado:?} h{hilos} lote{nl}"));
        let a = aleatorio(nl * m * k, 5, lado);
        let b = aleatorio(k * n, 6, lado);
        let bp = con_isa(isa, || empaquetar_b(k, n, &b)).expect("empaquetar_b");
        let mut c = Guardado::lleno(nl * m * n, lado, f32::NAN);
        let lote: Vec<(usize, usize)> = (0..nl).map(|i| (i * m * k, i * m * n)).collect();
        con_isa(isa, || sgemm_lote_emp(m, &lote, &a, &bp, &mut c, hilos)).unwrap();
        let l3: Vec<Offsets> = lote.iter().map(|&(oa, oc)| (oa, 0, oc)).collect();
        cerca(&c, &referencia(m, n, k, &l3, &a, &b, nl * m * n), 1e-4, &format!("emp {isa:?} {m}x{n}x{k}"));
    });
}

#[test]
fn sgemm_empaquetada_f16_con_guardas() {
    if !isas_simd().contains(&Isa::Avx512) {
        return;
    }
    rejilla(|m, n, k, lado, isa, hilos, nl| {
        if isa != Isa::Avx512 {
            return;
        }
        caso(format!("sgemm_lote_emp f16 m{m} n{n} k{k} {lado:?} h{hilos} lote{nl}"));
        let a = aleatorio(nl * m * k, 7, lado);
        let b = aleatorio(k * n, 8, lado);
        let bp = con_isa(isa, || empaquetar_b_f16(k, n, &b)).expect("empaquetar_b_f16");
        let mut c = Guardado::lleno(nl * m * n, lado, f32::NAN);
        let lote: Vec<(usize, usize)> = (0..nl).map(|i| (i * m * k, i * m * n)).collect();
        let epi = |_: usize, _: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x += 1.0);
        con_isa(isa, || sgemm_lote_emp_epi(m, &lote, &a, &bp, &mut c, hilos, Some(&epi))).unwrap();
        let l3: Vec<Offsets> = lote.iter().map(|&(oa, oc)| (oa, 0, oc)).collect();
        let mut r = referencia(m, n, k, &l3, &a, &b, nl * m * n);
        r.iter_mut().for_each(|x| *x += 1.0);
        cerca(&c, &r, 4e-3 * (k as f32).sqrt(), &format!("f16 {m}x{n}x{k}"));
    });
}

#[test]
fn sgemm_empaquetada_bf16_con_guardas_y_epilogo() {
    if !(isas_simd().contains(&Isa::Avx512) && con_isa(Isa::Avx512, hay_bf16)) {
        return;
    }
    rejilla(|m, n, k, lado, isa, hilos, nl| {
        if isa != Isa::Avx512 {
            return;
        }
        caso(format!("sgemm_lote_emp bf16 m{m} n{n} k{k} {lado:?} h{hilos} lote{nl}"));
        let a = aleatorio(nl * m * k, 9, lado);
        let b = aleatorio(k * n, 10, lado);
        let bp = con_isa(isa, || empaquetar_b_bf16(k, n, &b)).expect("empaquetar_b_bf16");
        let mut c = Guardado::lleno(nl * m * n, lado, f32::NAN);
        let lote: Vec<(usize, usize)> = (0..nl).map(|i| (i * m * k, i * m * n)).collect();
        let epi = |fila: usize, col0: usize, d: &mut [f32]| {
            assert!(fila < nl * m && col0 + d.len() <= n);
            d.iter_mut().for_each(|x| *x += 1.0)
        };
        con_isa(isa, || sgemm_lote_emp_epi(m, &lote, &a, &bp, &mut c, hilos, Some(&epi))).unwrap();
        let mut r = vec![0.0f32; nl * m * n];
        for &(oa, oc) in &lote {
            gemm_bf16_ref(m, n, k, &a[oa..oa + m * k], &b, &mut r[oc..oc + m * n]);
        }
        r.iter_mut().for_each(|x| *x += 1.0);
        cerca(&c, &r, 1e-4, &format!("bf16 {m}x{n}x{k}"));
    });
}

#[test]
fn sgemm_k_grande_y_muchos_hilos() {
    for isa in isas_simd() {
        for &(m, n, k, hilos) in &[(3usize, 33usize, 4099usize, 4usize), (40, 1, 5000, 8), (1, 1, 1 << 14, 2), (70, 300, 129, 8), (9, 2000, 7, 8)] {
            for lado in LADOS {
                caso(format!("sgemm k grande {isa:?} m{m} n{n} k{k} {lado:?} h{hilos}"));
                let a = aleatorio(m * k, 11, lado);
                let b = aleatorio(k * n, 12, lado);
                let mut c = Guardado::lleno(m * n, lado, f32::NAN);
                con_isa(isa, || sgemm_lote(m, n, k, &[(0, 0, 0)], &a, &b, &mut c, hilos)).unwrap();
                cerca(&c, &referencia(m, n, k, &[(0, 0, 0)], &a, &b, m * n), 1e-3, "k grande");
                caso(format!("sgemm k grande (empaquetar) {isa:?} m{m} n{n} k{k} {lado:?} h{hilos}"));
                let bp = con_isa(isa, || empaquetar_b(k, n, &b)).unwrap();
                caso(format!("sgemm k grande (emp) {isa:?} m{m} n{n} k{k} {lado:?} h{hilos}"));
                let mut c2 = Guardado::lleno(m * n, lado, f32::NAN);
                con_isa(isa, || sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut c2, hilos)).unwrap();
                cerca(&c2, &c, 1e-5, "k grande emp");
            }
        }
    }
}

/// Control positivo del arnés: leer un elemento más allá del final tiene que tumbar el proceso.
/// `cargo test --release -p rutinas --test guarda_gemm control_positivo -- --ignored` debe terminar con 0xC0000005.
#[test]
#[ignore]
fn control_positivo_lectura_mas_alla_del_final() {
    let g = Guardado::lleno(5, Lado::Final, 1.0f32);
    caso("control positivo");
    // SAFETY: no lo es a propósito: debe disparar la guarda.
    let x = unsafe { std::ptr::read_volatile(g.as_ptr().add(5)) };
    panic!("la guarda no saltó: {x}");
}

// ---- Chequeos de tamaño y lotes que solapan C ----

const G63: usize = 1 << 63;

#[test]
fn sgemm_lote_con_geometria_que_desborda_es_error() {
    // m·k = 2^64 ≡ 0, k·n = 4, m·n = 2^64 ≡ 0: antes los tres chequeos pasaban con A y C vacíos y el núcleo
    // recorría 2^63 filas fuera de los límites.
    let mut c: [f32; 0] = [];
    assert!(sgemm_lote(G63, 2, 2, &[(0, 0, 0)], &[], &[0.0; 4], &mut c, 1).is_err());
    assert!(sgemm_lote_epi(G63, 2, 2, &[(0, 0, 0)], &[], &[0.0; 4], &mut c, 1, None).is_err());
    // desplazamiento + tamaño que envuelve
    let mut c1 = [0.0f32; 1];
    assert!(sgemm_lote(1, 1, 1, &[(usize::MAX, 0, 0)], &[0.0], &[0.0], &mut c1, 1).is_err());
    assert!(sgemm_lote(1, 1, 1, &[(0, usize::MAX, 0)], &[0.0], &[0.0], &mut c1, 1).is_err());
    assert!(sgemm_lote(1, 1, 1, &[(0, 0, usize::MAX)], &[0.0], &[0.0], &mut c1, 1).is_err());
    if let Some(bp) = empaquetar_b(1, 1, &[1.0]) {
        assert!(sgemm_lote_emp(G63, &[(0, 0)], &[], &bp, &mut c, 1).is_err());
        assert!(sgemm_lote_emp(1, &[(usize::MAX, 0)], &[0.0], &bp, &mut c1, 1).is_err());
        assert!(sgemm_lote_emp(1, &[(0, usize::MAX)], &[0.0], &bp, &mut c1, 1).is_err());
    }
}

#[test]
fn empaquetar_con_geometria_que_desborda_es_none() {
    // k·n = 2^64 ≡ 0: antes el chequeo de `b` pasaba y el empaquetado f16/bf16 escribía con punteros crudos más allá
    // del búfer de paneles (que también envolvía a casi nada).
    let b = vec![0.0f32; 1 << 12];
    assert!(empaquetar_b(1 << 59, 32, &b).is_none());
}

#[test]
fn empaquetar_f16_con_geometria_que_desborda_es_none() {
    let b = vec![0.0f32; 1 << 12];
    assert!(empaquetar_b_f16(1 << 59, 32, &b).is_none());
}

#[test]
fn empaquetar_bf16_con_geometria_que_desborda_es_none() {
    let b = vec![0.0f32; 1 << 12];
    assert!(empaquetar_b_bf16((1 << 58) + 1, 64, &b).is_none());
    assert!(empaquetar_b_bf16(1 << 59, 32, &b).is_none());
}

#[test]
fn lote_que_solapa_c_es_error() {
    // Dos elementos del lote con la misma región de C: con hilos, dos trabajos escribían el mismo C a la vez (carrera
    // de datos, UB) y el epílogo recibía `&mut` solapados.
    let (m, n, k) = (4usize, 64usize, 8usize);
    let a = vec![1.0f32; 2 * m * k];
    let b = vec![1.0f32; k * n];
    let mut c = vec![0.0f32; 2 * m * n];
    assert!(sgemm_lote(m, n, k, &[(0, 0, 0), (m * k, 0, 0)], &a, &b, &mut c, 4).is_err());
    assert!(sgemm_lote(m, n, k, &[(0, 0, 0), (m * k, 0, m * n - 1)], &a, &b, &mut c, 4).is_err());
    assert!(sgemm_lote(m, n, k, &[(0, 0, m * n), (m * k, 0, 1)], &a, &b, &mut c, 4).is_err());
    // disjuntos en cualquier orden: válidos
    sgemm_lote(m, n, k, &[(0, 0, m * n), (m * k, 0, 0)], &a, &b, &mut c, 4).unwrap();
    if let Some(bp) = empaquetar_b(k, n, &b) {
        assert!(sgemm_lote_emp(m, &[(0, 0), (m * k, 0)], &a, &bp, &mut c, 4).is_err());
        sgemm_lote_emp(m, &[(0, m * n), (m * k, 0)], &a, &bp, &mut c, 4).unwrap();
    }
}
