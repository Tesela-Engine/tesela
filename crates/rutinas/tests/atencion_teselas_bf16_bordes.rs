//! bordes de las piezas bf16 de la atención por teselas (empaque de vistas, GEMM con A en bf16, Softmax que
//! escribe bf16) contra la referencia escalar, y rechazo sin pánico de rebanadas cortas.
use rutinas::{ErrorRutinas, a_bf16, ancho_a_bf16, atencion_bf16_disponible, convertir_filas_bf16, de_bf16, empaquetar_vista_bf16, gemm_a_bf16, softmax_filas_a_bf16};

fn datos(n: usize, sem: u32, esc: f32) -> Vec<f32> {
    let mut x = sem;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (((x >> 8) as f32 / 16777216.0) - 0.5) * esc
        })
        .collect()
}

fn r(x: f32) -> f64 {
    de_bf16(a_bf16(x)) as f64
}

#[test]
fn gemm_a_bf16_coincide_con_la_referencia_en_bordes() {
    if !atencion_bf16_disponible() {
        return;
    }
    for &m in &[1usize, 2, 7, 8, 9, 17] {
        for &k in &[1usize, 2, 3, 31, 32, 33, 64, 255, 257, 300] {
            for &n in &[1usize, 2, 15, 16, 17, 31, 32, 33, 63, 65] {
                for trans in [false, true] {
                    let (ldb, ob) = (n + 3, 5usize);
                    // B como k x n (orden de filas) o, con trans, como n x k.
                    let b = if trans { datos(ob + n * (k + 3) + k, 7, 2.0) } else { datos(ob + k * ldb + n, 7, 2.0) };
                    let ldb = if trans { k + 3 } else { ldb };
                    let a = datos(m * k, 3, 2.0);
                    let bp = empaquetar_vista_bf16(k, n, &b, ob, ldb, trans).unwrap();
                    let kq = ancho_a_bf16(k);
                    let ldc = n + 2;
                    let mut a16 = vec![0xdeadu16; m * kq];
                    convertir_filas_bf16(&a, 0, k, m, k, &mut a16, kq).unwrap();
                    let mut c = vec![f32::NAN; m * ldc];
                    gemm_a_bf16(m, &a16, kq, &bp, &mut c, ldc).unwrap();
                    for i in 0..m {
                        for j in 0..n {
                            let bv = |t: usize| if trans { b[ob + j * ldb + t] } else { b[ob + t * ldb + j] };
                            let esp: f64 = (0..k).map(|t| r(a[i * k + t]) * r(bv(t))).sum();
                            let got = c[i * ldc + j] as f64;
                            assert!((got - esp).abs() <= 1e-4 * (1.0 + esp.abs()), "m={m} k={k} n={n} trans={trans} ({i},{j}): {got} contra {esp}");
                        }
                        assert!(c[i * ldc + n..(i + 1) * ldc].iter().all(|x| x.is_nan()), "escribió fuera de las columnas");
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_a_bf16_filas_y_relleno() {
    if !atencion_bf16_disponible() {
        return;
    }
    for n in (1usize..=70).chain([95, 96, 97, 127, 128, 129, 1370]) {
        let filas = 3;
        let ldp = ancho_a_bf16(n) + 2;
        let s0 = datos(filas * n, 5 + n as u32, 20.0);
        let mut s = s0.clone();
        let mut p = vec![0xbeefu16; filas * ldp];
        let escala = |_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x *= 0.5);
        softmax_filas_a_bf16(filas, n, &mut s, &mut p, ldp, Some(&escala)).unwrap();
        for f in 0..filas {
            let fila: Vec<f64> = s0[f * n..(f + 1) * n].iter().map(|&x| (x * 0.5) as f64).collect();
            let mx = fila.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = fila.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for j in 0..n {
                let got = de_bf16(p[f * ldp + j]) as f64;
                // bf16 tiene 8 bits de mantisa: error relativo <= 2^-8 más el del exp
                assert!((got - e[j] / z).abs() <= (e[j] / z) * 5e-3 + 1e-30, "n={n} fila {f} col {j}: {got} contra {}", e[j] / z);
            }
            if n % 2 == 1 {
                assert_eq!(p[f * ldp + n], 0, "n={n}: el relleno del par debe ser cero");
            }
            // lo que está más allá del par no se toca
            assert!(p[f * ldp + ancho_a_bf16(n)..(f + 1) * ldp].iter().all(|&x| x == 0xbeef), "n={n}: escribió fuera");
        }
    }
}

#[test]
fn rebanadas_cortas_son_error_no_panico() {
    if !atencion_bf16_disponible() {
        return;
    }
    let b = datos(100, 1, 1.0);
    // vista que no cabe
    assert!(matches!(empaquetar_vista_bf16(10, 11, &b, 0, 11, false), Err(ErrorRutinas::Longitud { .. })));
    assert!(matches!(empaquetar_vista_bf16(10, 11, &b, usize::MAX, 11, true), Err(ErrorRutinas::Longitud { .. })));
    assert!(empaquetar_vista_bf16(0, 4, &b, 0, 4, false).is_err());
    assert!(empaquetar_vista_bf16(usize::MAX, usize::MAX, &b, 0, 1, false).is_err());
    let bp = empaquetar_vista_bf16(4, 4, &b, 0, 4, false).unwrap();
    let a16 = vec![0u16; 8];
    let mut c = vec![0f32; 16];
    // A corta (3 filas de 4 no caben en 8), C corta, ldc < n, lda < k
    assert!(matches!(gemm_a_bf16(3, &a16, 4, &bp, &mut c, 4), Err(ErrorRutinas::Longitud { .. })));
    assert!(matches!(gemm_a_bf16(2, &a16, 4, &bp, &mut c[..5], 4), Err(ErrorRutinas::Longitud { .. })));
    assert!(gemm_a_bf16(2, &a16, 4, &bp, &mut c, 3).is_err());
    assert!(gemm_a_bf16(2, &a16, 3, &bp, &mut c, 4).is_err());
    // convertir: origen y destino cortos, paso chico
    let a = datos(6, 2, 1.0);
    let mut d = vec![0u16; 6];
    assert!(matches!(convertir_filas_bf16(&a, 0, 3, 3, 3, &mut d, 4), Err(ErrorRutinas::Longitud { .. })));
    assert!(convertir_filas_bf16(&a, 0, 3, 2, 3, &mut d, 3).is_err());
    assert!(matches!(convertir_filas_bf16(&a, usize::MAX, 3, 2, 3, &mut d, 4), Err(ErrorRutinas::Longitud { .. })));
    // softmax: p corto y paso chico
    let mut s = datos(8, 4, 1.0);
    assert!(matches!(softmax_filas_a_bf16(2, 4, &mut s, &mut vec![0u16; 5], 4, None), Err(ErrorRutinas::Longitud { .. })));
    assert!(softmax_filas_a_bf16(2, 4, &mut s, &mut vec![0u16; 8], 3, None).is_err());
    assert!(softmax_filas_a_bf16(0, 4, &mut s, &mut [], 4, None).is_ok());
}

/// Revisión: un NaN en la misma lane y el mismo acumulador que el máximo, y posterior a él, tapa el máximo; sin el
/// tope alto de `exp_sm` el Softmax bf16 daba NaN donde el f32 no (inf·0). Ahora NaN en bf16 solo si lo hay en f32.
#[test]
fn softmax_bf16_no_inventa_nan_cuando_un_nan_tapa_el_maximo() {
    if !atencion_bf16_disponible() {
        return;
    }
    for &n in &[192usize, 193, 400] {
        for &(a, b, c) in &[(0usize, 64usize, 128usize), (16, 80, 144), (0, 16, 32)] {
            let mut f = vec![0f32; n];
            f[a] = 100.0;
            f[b] = f32::NAN;
            f[c] = 1.0;
            let mut s = f.clone();
            let mut p = vec![0x7FC1u16; ancho_a_bf16(n)];
            softmax_filas_a_bf16(1, n, &mut s, &mut p, ancho_a_bf16(n), None).unwrap();
            let mut d = vec![0f32; n];
            rutinas::softmax_filas_f32(&f, &mut d, n);
            let nb = p[..n].iter().any(|&x| de_bf16(x).is_nan());
            let nf = d.iter().any(|x| x.is_nan());
            assert!(!nb || nf, "NaN nuevo en bf16 (n={n}, {a},{b},{c})");
        }
    }
}
