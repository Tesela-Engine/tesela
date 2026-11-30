//! los trabajos de un lote de GEMM escriben C en paralelo a través de un puntero crudo (`PtrC`, `Send + Sync`), con
//! la promesa de que las regiones de C de los elementos del lote no se solapan. `sgemm_lote*` son funciones seguras: si
//! un llamador pasa regiones solapadas, dos hilos escribirían la misma memoria a la vez (carrera de datos = UB). Deben
//! rechazarlo con un error, una vez por llamada, antes de repartir.
use rutinas::*;

fn datos(m: usize, n: usize, k: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i * 5 % 11) as f32 - 5.0) / 8.0).collect();
    (a, b, vec![0.0; 2 * m * n])
}

#[test]
fn lote_con_regiones_de_c_solapadas_es_error() {
    let (m, n, k) = (128, 128, 128); // 8.4 MFLOP: pasa del umbral del reparto en hilos
    let (a, b, mut c) = datos(m, n, k);
    // misma región dos veces y regiones que se pisan a medias
    for lote in [vec![(0, 0, 0), (0, 0, 0)], vec![(0, 0, 0), (0, 0, m * n / 2)], vec![(0, 0, m * n), (0, 0, m * n - 1)]] {
        assert!(sgemm_lote(m, n, k, &lote, &a, &b, &mut c, 8).is_err(), "lote solapado aceptado: {lote:?}");
    }
    if let Some(bp) = empaquetar_b(k, n, &b) {
        assert!(sgemm_lote_emp(m, &[(0, 0), (0, m * n / 2)], &a, &bp, &mut c, 8).is_err());
    }
}

#[test]
fn lote_disjunto_en_cualquier_orden_sigue_valiendo() {
    let (m, n, k) = (128, 128, 128); // 8.4 MFLOP: pasa del umbral del reparto en hilos
    let (a, b, mut c) = datos(m, n, k);
    let mut c1 = c.clone();
    sgemm_lote(m, n, k, &[(0, 0, 0), (0, 0, m * n)], &a, &b, &mut c1, 8).unwrap();
    // al revés (no creciente) y pegadas: válido
    sgemm_lote(m, n, k, &[(0, 0, m * n), (0, 0, 0)], &a, &b, &mut c, 8).unwrap();
    assert_eq!(c, c1);
    if let Some(bp) = empaquetar_b(k, n, &b) {
        let mut c2 = vec![0.0; 2 * m * n];
        sgemm_lote_emp(m, &[(0, m * n), (0, 0)], &a, &bp, &mut c2, 8).unwrap();
    }
}
