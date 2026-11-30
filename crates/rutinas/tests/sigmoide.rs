//! `sigmoide_reparto` contra la fórmula escalar en f64.
use rutinas::sigmoide_reparto;

#[test]
fn reparto_igual_al_escalar() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_reparto_igual_al_escalar);
    }
}

fn cuerpo_reparto_igual_al_escalar() {
    let (nf, w4) = (3usize, 7usize);
    let mut s = 5u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 30.0
    };
    let t: Vec<Vec<f32>> = (0..4).map(|_| (0..nf * w4 * 16).map(|_| rnd()).collect()).collect();
    let mut mapa = vec![0.0f32; nf * 4 * 4 * w4];
    sigmoide_reparto([&t[0], &t[1], &t[2], &t[3]], 0.25, nf, w4, &mut mapa).unwrap();
    let wmap = 4 * w4;
    for y in 0..nf {
        for x in 0..w4 {
            for ij in 0..4 {
                for lane in 0..4 {
                    let (i, j, aa, bb) = (ij / 2, ij % 2, lane / 2, lane % 2);
                    let z = (t[ij][(y * w4 + x) * 16 + lane] + 0.25) as f64;
                    let esp = 1.0 / (1.0 + (-z).exp());
                    let got = mapa[(4 * y + 2 * i + aa) * wmap + 4 * x + 2 * j + bb] as f64;
                    assert!((got - esp).abs() < 2e-7, "{got} vs {esp}");
                }
            }
        }
    }
}

#[test]
fn t2_sigmoide_igual_al_escalar() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_t2_sigmoide_igual_al_escalar);
    }
}

fn cuerpo_t2_sigmoide_igual_al_escalar() {
    let (nf, w4) = (3usize, 9usize);
    let cbs1 = nf * w4 * 16 + 32; // paso entre bloques mayor que el plano
    let mut s = 11u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
    };
    let t1: Vec<f32> = (0..3 * cbs1 + nf * w4 * 16).map(|_| rnd()).collect();
    let w2: Vec<f32> = (0..64).map(|_| rnd()).collect();
    let mut mapa = vec![0.0f32; nf * 4 * 4 * w4];
    rutinas::t2_sigmoide(&t1, cbs1, &w2, -0.3, nf, w4, &mut mapa).unwrap();
    let wmap = 4 * w4;
    for y in 0..nf {
        for x in 0..w4 {
            for ij in 0..4 {
                for ab in 0..4 {
                    let (i, j, aa, bb) = (ij / 2, ij % 2, ab / 2, ab % 2);
                    let v = &t1[ij * cbs1 + (y * w4 + x) * 16..][..16];
                    let z: f64 = (0..16).map(|co| w2[ab * 16 + co] as f64 * v[co] as f64).sum::<f64>() - 0.3;
                    let esp = 1.0 / (1.0 + (-z).exp());
                    let got = mapa[(4 * y + 2 * i + aa) * wmap + 4 * x + 2 * j + bb] as f64;
                    assert!((got - esp).abs() < 3e-7, "{got} vs {esp}");
                }
            }
        }
    }
}
