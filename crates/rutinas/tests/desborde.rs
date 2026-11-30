//! los chequeos de tamaño de las envolturas seguras de las rutinas SIMD multiplicaban sin comprobar. En release
//! la multiplicación envuelve: con `nf = 2^62` y `w4 = 4`, `nf·w4·16 = 2^68` se volvía 0, el chequeo pasaba con
//! slices vacíos y el núcleo `unsafe` recorría 2^62 filas fuera de los límites (escritura fuera de límites desde una
//! función segura). Ahora un producto que desborda vale `usize::MAX`, que nunca coincide con un largo real.
use rutinas::*;

const G: usize = 1 << 62;

fn params(cin: usize, cout: usize, k: usize) -> Params {
    Params {
        pesos: vec![0.0; cout * cin * k * k],
        sesgo: None,
        escala: None,
        desplazamiento: None,
        activacion: Activacion::Ninguna,
        residual_antes: false,
    }
}

#[test]
fn cabeza_con_geometria_que_desborda() {
    let mut mapa: [f32; 0] = [];
    assert!(sigmoide_reparto([&[], &[], &[], &[]], 0.0, G, 4, &mut mapa).is_err());
    assert!(t2_sigmoide(&[], 0, &[0.0; 64], 0.0, G, 4, &mut mapa).is_err());
}

#[test]
fn ventanas_con_geometria_que_desborda() {
    let mut sal: [f32; 0] = [];
    assert!(maxpool2x2(1, G, 4, &[], 0, &mut sal, 0, true).is_err());
    assert!(mul_canal(1, G, 4, &[], 0, &mut sal, 0, &[0.0; 16]).is_err());
    let mut acc = [0f64; 16];
    assert!(sumar_canal(1, G, 4, &[], 0, &mut acc).is_err());
}

#[test]
fn conv1x1_c16_y_conv3_con_geometria_que_desborda() {
    let pw = Pw16::nueva(1, &[0.0; 16], None, None, false).unwrap();
    let mut sal: [f32; 0] = [];
    assert!(pw.ejecutar_ventana(1 << 60, &[], 0, &mut sal).is_err());
    let c3 = Conv3C16::nueva(16, 16, params(16, 16, 3)).unwrap();
    assert!(c3.ejecutar_filas(G, G, 0, 1, &[], 0, 0, &mut sal, 0).is_err());
}

#[test]
fn densa_y_depthwise_con_geometria_que_desborda() {
    let g1 = Geom { cin: 16, cout: 16, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let d = ConvDensa::nueva(g1, Formato::Nchwc16, params(16, 16, 1)).unwrap();
    let mut sal: [f32; 0] = [];
    assert!(d.ejecutar(G, 4, &[], &mut sal, None).is_err());
    assert!(d.ejecutar_ventana(G, 4, &[], 0, &mut sal, 0, None).is_err());
    let g3 = Geom { cin: 16, cout: 16, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let dw = Depthwise::nueva(g3, params(1, 16, 3)).unwrap();
    assert!(dw.ejecutar(G, 4, &[], &mut sal, None).is_err());
    assert!(dw.ejecutar_ventana(G, 4, &[], 0, &mut sal, 0, None).is_err());
    // relleno que desborda al sumarse a la altura
    let gp = Geom { pt: usize::MAX, ..g3 };
    if let Ok(dw) = Depthwise::nueva(gp, params(1, 16, 3)) {
        assert!(dw.ejecutar(4, 4, &[0.0; 256], &mut sal, None).is_err());
    }
}
