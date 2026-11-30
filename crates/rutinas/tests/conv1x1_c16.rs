//! `Pw16` contra la 1x1 en f64.
use rutinas::Pw16;

fn rnd_vec(n: usize, sem: u64) -> Vec<f32> {
    let mut s = sem;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        })
        .collect()
}

fn caso(cin: usize, n: usize, relu: bool) {
    let nbi = cin.div_ceil(16);
    let cbs = n * 16 + 48;
    let pesos = rnd_vec(16 * cin, 3);
    let sesgo = rnd_vec(16, 5);
    let escala: Vec<f32> = rnd_vec(16, 9).iter().map(|v| 1.0 + v).collect();
    let mut entrada = rnd_vec(nbi * cbs, 7);
    // los carriles de relleno de canales (>= cin) valen cualquier cosa: los pesos empaquetados los multiplican por cero
    for p in 0..n {
        for c in cin..nbi * 16 {
            entrada[(c / 16) * cbs + p * 16 + c % 16] = 1e3;
        }
    }
    let k = Pw16::nueva(cin, &pesos, Some(&sesgo), Some(&escala), relu).unwrap();
    let mut sal = vec![0.0f32; n * 16];
    k.ejecutar_ventana(n, &entrada, cbs, &mut sal).unwrap();
    for p in 0..n {
        for co in 0..16 {
            let acc: f64 = (0..cin).map(|ci| pesos[co * cin + ci] as f64 * entrada[(ci / 16) * cbs + p * 16 + ci % 16] as f64).sum();
            let mut y = (acc + sesgo[co] as f64) * escala[co] as f64;
            if relu {
                y = y.max(0.0);
            }
            assert!((sal[p * 16 + co] as f64 - y).abs() < 2e-5 * (1.0 + y.abs()), "cin {cin} n {n} p {p} co {co}: {} vs {y}", sal[p * 16 + co]);
        }
    }
}

#[test]
fn conv1x1_c16_igual_a_f64() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_conv1x1_c16_igual_a_f64);
    }
}

fn cuerpo_conv1x1_c16_igual_a_f64() {
    for cin in [16, 32, 48, 64, 160] {
        for n in [1, 3, 4, 5, 7, 13, 50] {
            caso(cin, n, false);
            caso(cin, n, true);
        }
    }
    caso(24, 9, false);
}
