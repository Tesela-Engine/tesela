//! `correr_bloque` (capa por capa) da exactamente las mismas probabilidades que `correr` línea a línea.
use rapido::{Trabajador, compilar};

#[test]
fn bloque_igual_a_linea_a_linea() {
    let Some(dir) = entorno::var_os("MODELOS") else { return };
    let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join("latin_PP-OCRv5_rec_mobile.onnx")) else { return };
    let plan = compilar(&bytes).unwrap();
    let anchos = [80usize, 320, 133, 640, 48];
    let mut s = 12345u64;
    let xs: Vec<Vec<f32>> = anchos
        .iter()
        .map(|&w| {
            (0..3 * 48 * w)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                })
                .collect()
        })
        .collect();
    let mut t0 = Trabajador::nuevo(&plan);
    let esperado: Vec<Vec<f32>> = xs.iter().zip(anchos).map(|(x, w)| plan.correr(&mut t0, x, w).unwrap().to_vec()).collect();
    let mut trs: Vec<Trabajador> = (0..anchos.len()).map(|_| Trabajador::nuevo(&plan)).collect();
    let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
    plan.correr_bloque(&mut trs, &refs, &anchos).unwrap();
    for (j, e) in esperado.iter().enumerate() {
        let got = trs[j].salida_de(plan.clases());
        assert_eq!(got.len(), e.len());
        assert!(got.iter().zip(e).all(|(a, b)| a.to_bits() == b.to_bits()), "línea {j}");
    }
}
