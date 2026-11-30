//! Conv3C16 contra ConvDensa (misma convolución 3x3) y contra la referencia escalar, con anchos que ejercitan todos los
//! mosaicos y bordes, y con ventanas de filas.
use rutinas::{Activacion, Buf64, Conv3C16, ConvDensa, Formato, Geom, Params};

fn caso(cin: usize, cout: usize, h: usize, w: usize) {
    let mut s = 7u64 + (h * 31 + w) as u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let p = Params {
        pesos: (0..cout * cin * 9).map(|_| rnd() * 0.3).collect(),
        sesgo: Some((0..cout).map(|_| rnd()).collect()),
        escala: None,
        desplazamiento: None,
        activacion: Activacion::Relu,
        residual_antes: false,
    };
    let g = Geom { cin, cout, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let d = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap();
    let n = Conv3C16::nueva(cin, cout, p).unwrap();
    let ncb = cin.div_ceil(16);
    let cbs = h * w * 16;
    let mut e = Buf64::ceros(ncb * cbs);
    for v in e.como_mut().iter_mut() {
        *v = rnd();
    }
    let mut so = Buf64::ceros(cbs);
    d.ejecutar_ventana(h, w, e.como_ref(), cbs, so.como_mut(), cbs, None).unwrap();
    // imagen completa y por tiras de 3 filas (ventana: la entrada completa, la salida desde su fila)
    let mut sn = Buf64::ceros(cbs);
    n.ejecutar_filas(h, w, 0, h, e.como_ref(), 0, cbs, sn.como_mut(), 0).unwrap();
    let mut st = Buf64::ceros(cbs);
    let mut y = 0;
    while y < h {
        let y1 = (y + 3).min(h);
        n.ejecutar_filas(h, w, y, y1, e.como_ref(), 0, cbs, st.como_mut(), 0).unwrap();
        y = y1;
    }
    assert_eq!(sn.como_ref(), st.como_ref(), "las tiras no coinciden con la imagen entera ({h}x{w})");
    for c in 0..cout {
        for i in 0..h * w {
            let (a, b) = (so.como_ref()[i * 16 + c], sn.como_ref()[i * 16 + c]);
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "{h}x{w} cin {cin} cout {cout} pixel {i} canal {c}: {a} vs {b}");
        }
    }
}

#[test]
fn contra_densa_en_anchos_varios() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_contra_densa_en_anchos_varios);
    }
}

fn cuerpo_contra_densa_en_anchos_varios() {
    for w in [1, 2, 3, 4, 5, 9, 17, 18, 26, 33, 50] {
        caso(64, 16, 5, w);
    }
}

#[test]
fn otros_canales() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_otros_canales);
    }
}

fn cuerpo_otros_canales() {
    caso(16, 16, 4, 20);
    caso(32, 8, 3, 37);
}
