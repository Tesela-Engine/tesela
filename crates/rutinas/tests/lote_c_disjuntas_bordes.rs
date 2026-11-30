//! `c_disjuntas` no debe rechazar lotes legítimos en su borde: tramos vacíos (m = 0, n = 0) con el mismo
//! desplazamiento, k = 0, regiones pegadas en un orden barajado (la vía con ordenamiento) y lotes largos como los de la
//! atención (cabezas × lotes). Cada caso se compara contra la referencia escalar.
use rutinas::*;

fn datos(len: usize, semilla: usize) -> Vec<f32> {
    (0..len).map(|i| (((i * 7 + semilla * 3) % 13) as f32 - 6.0) / 8.0).collect()
}

fn referencia(m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], b: &[f32], largo_c: usize) -> Vec<f32> {
    let mut c = vec![f32::NAN; largo_c];
    for &(oa, ob, oc) in lote {
        sgemm_ref(m, n, k, &a[oa..oa + m * k], &b[ob..ob + k * n], &mut c[oc..oc + m * n]);
    }
    c
}

fn cerca(x: &[f32], y: &[f32]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(a, b)| (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-4 * (1.0 + b.abs()))
}

#[test]
fn tramos_vacios_con_el_mismo_desplazamiento_valen() {
    let (a, b) = (datos(64, 1), datos(64, 2));
    let mut c = vec![7.0f32; 16];
    // m = 0 y n = 0: C de 0 elementos por tramo; todos en el mismo sitio no se pisan
    sgemm_lote(0, 4, 4, &[(0, 0, 3), (0, 0, 3), (0, 0, 3)], &a, &b, &mut c, 8).unwrap();
    sgemm_lote(4, 0, 4, &[(0, 0, 16), (0, 0, 16)], &a, &b, &mut c, 8).unwrap();
    assert!(c.iter().all(|&v| v == 7.0), "un tramo vacío escribió C");
    if let Some(bp) = empaquetar_b(4, 4, &b) {
        sgemm_lote_emp(0, &[(0, 5), (0, 5)], &a, &bp, &mut c, 8).unwrap();
    }
}

#[test]
fn k_cero_y_regiones_pegadas_barajadas() {
    let (m, n) = (3, 5);
    let orden = [4usize, 0, 2, 5, 1, 3];
    let lote: Vec<Offsets> = orden.iter().map(|&i| (0, 0, i * m * n)).collect();
    let mut c = vec![9.0f32; 6 * m * n];
    sgemm_lote(m, n, 0, &lote, &[], &[], &mut c, 8).unwrap();
    assert!(c.iter().all(|&v| v == 0.0), "k = 0 debe dejar C en cero");
}

#[test]
fn lote_largo_permutado_como_el_de_la_atencion() {
    // 2 lotes × 12 cabezas, salida escrita en orden (cabeza, lote): no creciente, disjunta
    let (m, n, k, cabezas, lotes) = (16, 24, 32, 12, 2);
    let l = cabezas * lotes;
    let (a, b) = (datos(l * m * k, 3), datos(l * k * n, 4));
    let lote: Vec<Offsets> =
        (0..l).map(|i| (i * m * k, i * k * n, ((i % cabezas) * lotes + i / cabezas) * m * n)).collect();
    let mut c = vec![f32::NAN; l * m * n];
    sgemm_lote(m, n, k, &lote, &a, &b, &mut c, 8).unwrap();
    assert!(cerca(&c, &referencia(m, n, k, &lote, &a, &b, l * m * n)));
    // y la versión con B empaquetada (misma B para todo el lote), también barajada
    if let Some(bp) = empaquetar_b(k, n, &b[..k * n]) {
        let lote2: Vec<(usize, usize)> = lote.iter().map(|&(oa, _, oc)| (oa, oc)).collect();
        let mut c2 = vec![f32::NAN; l * m * n];
        sgemm_lote_emp(m, &lote2, &a, &bp, &mut c2, 8).unwrap();
        let lote_ref: Vec<Offsets> = lote.iter().map(|&(oa, _, oc)| (oa, 0, oc)).collect();
        assert!(cerca(&c2, &referencia(m, n, k, &lote_ref, &a, &b, l * m * n)));
    }
}

#[test]
fn solape_de_un_solo_elemento_en_un_lote_barajado_es_error() {
    let (m, n, k) = (4, 4, 4);
    let (a, b) = (datos(64, 5), datos(64, 6));
    let mut c = vec![0.0f32; 64];
    // orden no creciente (vía con ordenamiento) y el último pisa un elemento del primero
    let lote = [(0, 0, 32), (0, 0, 0), (0, 0, 16), (0, 0, 47)];
    assert!(sgemm_lote(m, n, k, &lote, &a, &b, &mut c, 8).is_err());
}
