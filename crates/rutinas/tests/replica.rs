//! ConvReplica3 + Conv3C16 (rama sin replica) contra ConvDensa sobre el concat replicado de verdad (la 3x3 de 64 canales de la
//! cabeza del det), en imagen entera y por tiras con ventanas de filas, con las ISA disponibles.
use rutinas::{Activacion, Buf64, Conv3C16, ConvDensa, ConvReplica3, EntRep, Formato, Geom, Params};

fn caso(h: usize, w: usize, tira: usize) {
    let mut s = 99u64 + (h * 131 + w) as u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let (cin, cout) = (64usize, 16usize);
    let pesos: Vec<f32> = (0..cout * cin * 9).map(|_| rnd() * 0.3).collect();
    let sesgo: Vec<f32> = (0..cout).map(|_| rnd()).collect();
    let p = Params { pesos: pesos.clone(), sesgo: Some(sesgo.clone()), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let g = Geom { cin, cout, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let d = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
    // ramas p0 (r=8), p1 (r=4), p2 (r=2) a su resolucion, p3 a plena
    let bajas: Vec<Vec<f32>> = [8usize, 4, 2].iter().map(|r| (0..(h / r) * (w / r) * 16).map(|_| rnd()).collect()).collect();
    let p3: Vec<f32> = (0..h * w * 16).map(|_| rnd()).collect();
    let cbs = h * w * 16;
    let mut cat = Buf64::ceros(4 * cbs);
    for (k, r) in [8usize, 4, 2].iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                let src = ((y / r) * (w / r) + x / r) * 16;
                cat.como_mut()[k * cbs + (y * w + x) * 16..][..16].copy_from_slice(&bajas[k][src..src + 16]);
            }
        }
    }
    cat.como_mut()[3 * cbs..].copy_from_slice(&p3);
    let mut ref_ = Buf64::ceros(cbs);
    d.ejecutar_ventana(h, w, cat.como_ref(), cbs, ref_.como_mut(), cbs, None).unwrap();

    // ruta nueva: rama p3 (cin 16) con el sesgo, sin activacion; luego las tres replicas con relu
    let mut p3w = vec![0.0f32; cout * 16 * 9];
    for co in 0..cout {
        for ci in 0..16 {
            for t in 0..9 {
                p3w[(co * 16 + ci) * 9 + t] = pesos[(co * 64 + 48 + ci) * 9 + t];
            }
        }
    }
    let c3 = Conv3C16::nueva(16, cout, Params { pesos: p3w, sesgo: Some(sesgo), escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false }).unwrap();
    let mut w48 = vec![0.0f32; cout * 48 * 9];
    for co in 0..cout {
        w48[co * 48 * 9..(co + 1) * 48 * 9].copy_from_slice(&pesos[co * 64 * 9..co * 64 * 9 + 48 * 9]);
    }
    let rep = ConvReplica3::nueva(&w48, true).unwrap();
    let mut sal = Buf64::ceros(cbs);
    let mut y = 0;
    while y < h {
        let y1 = (y + tira).min(h);
        c3.ejecutar_filas(h, w, y, y1, &p3, 0, cbs, sal.como_mut(), 0).unwrap();
        let e = |k: usize, r: usize| EntRep { datos: &bajas[k], lo: 0 * r };
        rep.sumar_filas(h, w, y, y1, [e(0, 8), e(1, 4), e(2, 2)], sal.como_mut(), 0).unwrap();
        y = y1;
    }
    for i in 0..cbs {
        let (a, b) = (ref_.como_ref()[i], sal.como_ref()[i]);
        assert!((a - b).abs() <= 2e-5 * (1.0 + a.abs()), "{h}x{w} tira {tira} idx {i}: {a} vs {b}");
    }
}

#[test]
fn replica_contra_concat_real() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, || {
            for &(h, w, t) in &[(16usize, 16usize, 16usize), (16, 24, 3), (24, 40, 4), (32, 32, 5), (8, 8, 1), (40, 72, 7)] {
                caso(h, w, t);
            }
        });
    }
}

#[test]
fn replica_rechaza_dimensiones_y_ventanas_invalidas() {
    let rep = ConvReplica3::nueva(&vec![0.1f32; 16 * 48 * 9], true).unwrap();
    let v = vec![0.0f32; 4096];
    let mut sal = vec![0.0f32; 16 * 12 * 16];
    let e = || EntRep { datos: &v, lo: 0 };
    assert!(rep.sumar_filas(12, 12, 0, 12, [e(), e(), e()], &mut sal, 0).is_err(), "12 no es multiplo de 8");
    assert!(ConvReplica3::nueva(&[0.0; 10], true).is_err());
    let mut chica = vec![0.0f32; 16];
    assert!(rep.sumar_filas(16, 16, 0, 16, [e(), e(), e()], &mut chica, 0).is_err());
}
