//! Primitivas del preprocesado contra OpenCV/Legere (volcados de referencia sobre imágenes sintéticas).
//! Sin los volcados (`evidencia/volcados/primitivas_pre` o `TESELA_PRIMITIVAS_PRE_VOLCADOS`) las pruebas que los necesitan se omiten.
use ocr::Imagen;
use ocr::npy;
use pre::cv::{afin, area, filtros, gris, morf, umbral};
use std::path::PathBuf;

fn raiz() -> Option<PathBuf> {
    let r = entorno::var("PRIMITIVAS_PRE_VOLCADOS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidencia/volcados/primitivas_pre"));
    r.is_dir().then_some(r)
}

fn cargar(n: &str) -> Imagen {
    npy::leer(&raiz().unwrap().join(format!("{n}.npy"))).unwrap().imagen().unwrap()
}

fn igual(nombre: &str, a: &Imagen, b: &Imagen) {
    assert_eq!((a.alto, a.ancho, a.canales), (b.alto, b.ancho, b.canales), "{nombre}: dimensiones");
    let malos = a.datos.iter().zip(&b.datos).filter(|(x, y)| x != y).count();
    assert_eq!(malos, 0, "{nombre}: {malos} bytes distintos");
}

macro_rules! con_volcados {
    () => {
        if raiz().is_none() {
            eprintln!("sin volcados: prueba omitida");
            return;
        }
    };
}

#[test]
fn area_identico() {
    con_volcados!();
    let base = cargar("base");
    igual("area color", &area::reducir_area(&base, 301, 377), &cargar("area_color_out"));
    igual("area entero", &area::reducir_area(&base, 170, 210), &cargar("area_entero_out"));
    igual("area gris", &area::reducir_area(&cargar("gris"), 257, 333), &cargar("area_gris_out"));
}

#[test]
fn gris_y_filtros_identicos() {
    con_volcados!();
    let (base, g) = (cargar("base"), cargar("gris"));
    igual("bgr2gris", &gris::bgr_a_gris(&base), &g);
    for s in ["1.2", "1.5", "4.0", "21.3"] {
        igual(&format!("gauss {s}"), &filtros::gauss_u8(&g, s.parse().unwrap()), &cargar(&format!("gauss_{s}_out")));
    }
    igual("mediana3", &filtros::mediana3(&g), &cargar("mediana_out"));
    igual("erode3", &morf::erosionar(&g, 3, 3), &cargar("erode3_out"));
    igual("dilate3", &morf::dilatar(&g, 3, 3), &cargar("dilate3_out"));
    let t = umbral::adaptativo_media_inv(&g, 31, 15);
    igual("adaptativo", &t, &cargar("adaptativo_out"));
    igual("cierre", &morf::cierre(&t, 15, 1), &cargar("cierre_out"));
    let esperado = npy::leer(&raiz().unwrap().join("laplaciano_desv.npy")).unwrap().f64s().unwrap()[0];
    assert!((filtros::laplaciano3_desv(&g) - esperado).abs() < 1e-9);
}

#[test]
fn rotar_identico() {
    con_volcados!();
    for g in ["1.37", "-2.9"] {
        let grados: f64 = g.parse().unwrap();
        igual(&format!("rotar color {g}"), &afin::rotar_sin_recorte(&cargar("base"), grados), &cargar(&format!("rotar_{g}_out")));
        igual(&format!("rotar gris {g}"), &afin::rotar_sin_recorte(&cargar("gris"), grados), &cargar(&format!("rotar_gris_{g}_out")));
    }
}

#[test]
fn skew_y_diagnostico() {
    con_volcados!();
    let esperado = npy::leer(&raiz().unwrap().join("skew_out.npy")).unwrap().f64s().unwrap()[0];
    assert_eq!(pre::skew::estimar_skew(&cargar("skew_in")), esperado);
    let d = pre::diag::diagnosticar(&cargar("diag_in"));
    let e = npy::leer(&raiz().unwrap().join("diag_out.npy")).unwrap().f64s().unwrap();
    for (nombre, a, b) in [("brillo", d.brillo, e[0]), ("contraste", d.contraste, e[1]), ("contraste_tinta", d.contraste_tinta, e[2]), ("nitidez", d.nitidez, e[3]), ("ruido", d.ruido, e[4]), ("sombra", d.sombra, e[5]), ("skew", d.skew, e[6])] {
        assert!((a - b).abs() < 1e-9 * b.abs().max(1.0), "{nombre}: {a} vs {b}");
    }
}

#[test]
fn escala_de_carga_como_legere() {
    use pre::escala_de_carga;
    assert_eq!(escala_de_carga(3000, 300, 3200), (1.0, 300));
    let (e, dpi) = escala_de_carga(3300, 300, 3200);
    assert_eq!(dpi, 290);
    assert!((e - 290.0 / 300.0).abs() < 1e-12);
    assert_eq!(escala_de_carga(5000, 0, 3200), (1.0, 0));
    assert_eq!(escala_de_carga(5000, 300, 0), (1.0, 300));
}

#[test]
fn percentil_como_numpy() {
    let datos: Vec<u8> = (0..=99).map(|v| v as u8).collect();
    assert_eq!(filtros::percentil_u8(&datos, 50.0), 49.5);
    assert_eq!(filtros::percentil_u8(&datos, 0.0), 0.0);
    assert!((filtros::percentil_u8(&datos, 80.0) - 79.2).abs() < 1e-12);
    let ord = [1.0, 2.0, 4.0, 8.0];
    assert!((filtros::percentil_ordenado(&ord, 75.0) - 5.0).abs() < 1e-12);
}

/// Referencia ingenua de dilate/erode rectangular con el borde por defecto de OpenCV.
fn morf_ingenua(g: &ocr::Imagen, kx: usize, ky: usize, max: bool) -> Vec<u8> {
    let (h, w) = (g.alto as isize, g.ancho as isize);
    let (ax, ay) = ((kx / 2) as isize, (ky / 2) as isize);
    let mut sal = vec![0u8; (h * w) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut m = if max { 0u8 } else { 255u8 };
            for j in 0..ky as isize {
                for i in 0..kx as isize {
                    let (yy, xx) = (y - ay + j, x - ax + i);
                    if yy >= 0 && yy < h && xx >= 0 && xx < w {
                        let v = g.datos[(yy * w + xx) as usize];
                        m = if max { m.max(v) } else { m.min(v) };
                    }
                }
            }
            sal[(y * w + x) as usize] = m;
        }
    }
    sal
}

#[test]
fn morfologia_3x3_igual_a_la_referencia_ingenua() {
    let mut e = 12345u64;
    for (h, w) in [(2usize, 2usize), (2, 9), (7, 2), (13, 31), (40, 17)] {
        let datos: Vec<u8> = (0..h * w)
            .map(|_| {
                e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (e >> 56) as u8
            })
            .collect();
        let g = ocr::Imagen { alto: h, ancho: w, canales: 1, datos };
        for max in [true, false] {
            assert_eq!(pre::cv::morf::rect(&g, 3, 3, max).datos, morf_ingenua(&g, 3, 3, max), "{h}x{w} max={max}");
        }
    }
}
