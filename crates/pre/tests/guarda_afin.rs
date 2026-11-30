//! `warp_afin_cubico` y `rotar_sin_recorte` con imágenes diminutas (lado < 4, donde la ventana
//! bicúbica no cabe), matrices NaN/Inf/singulares/enormes, lienzos de ancho o alto 0 y ángulos no finitos. El único
//! `unsafe` (la carga SSE2 de los 16 pesos) no lee la imagen; todo acceso a la imagen va por índice comprobado, así que
//! aquí se busca pánico o una `Imagen` incoherente, no violaciones de acceso. El camino de un plano (con su atajo SSE2)
//! se compara con el general de varios canales, que muestrea con comprobación completa.
use ocr::Imagen;
use pre::cv::afin::{matriz_rotacion, rotar_sin_recorte, warp_afin_cubico};

fn imagen(alto: usize, ancho: usize, canales: usize, semilla: u64) -> Imagen {
    let mut s = semilla.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let datos = (0..alto * ancho * canales)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 56) as u8
        })
        .collect();
    Imagen { alto, ancho, canales, datos }
}

fn coherente(r: &Imagen, que: &str) {
    assert_eq!(r.datos.len(), r.alto * r.ancho * r.canales, "{que}: datos incoherentes con {}x{}x{}", r.alto, r.ancho, r.canales);
}

/// El plano gris por el camino de un canal (atajo SSE2 + bordes) y como canal 0 de una imagen de 3 canales (camino
/// general) dan los mismos bytes.
fn plano_igual_a_general(g: &Imagen, m: &[f64; 6], ancho: usize, alto: usize, que: &str) {
    let mut color = imagen(g.alto, g.ancho, 3, 99);
    for p in 0..g.alto * g.ancho {
        color.datos[3 * p] = g.datos[p];
    }
    let a = warp_afin_cubico(g, m, ancho, alto, 255);
    let b = warp_afin_cubico(&color, m, ancho, alto, 255);
    coherente(&a, que);
    coherente(&b, que);
    let canal0: Vec<u8> = b.datos.iter().step_by(3).copied().collect();
    assert_eq!(a.datos, canal0, "{que}: plano distinto del general");
}

#[test]
fn rotar_imagenes_diminutas() {
    let mut casos = 0;
    for alto in 1..=9usize {
        for ancho in 1..=9usize {
            for grados in [0.5f64, 30.0, 90.0, -45.0, 179.9] {
                let que = format!("rotar {alto}x{ancho} {grados}°");
                let g = imagen(alto, ancho, 1, (alto * 10 + ancho) as u64);
                let r = rotar_sin_recorte(&g, grados);
                coherente(&r, &que);
                let r3 = rotar_sin_recorte(&imagen(alto, ancho, 3, 5), grados);
                coherente(&r3, &que);
                let mut m = matriz_rotacion(ancho as f64 / 2.0, alto as f64 / 2.0, grados);
                m[2] += 1.5;
                m[5] -= 0.75;
                plano_igual_a_general(&g, &m, ancho + 3, alto + 2, &que);
                casos += 1;
            }
        }
    }
    for (alto, ancho) in [(17usize, 23usize), (4, 64), (64, 4), (3, 40), (40, 3)] {
        let g = imagen(alto, ancho, 1, 7);
        for grados in [1.5f64, -7.0, 45.0] {
            let m = matriz_rotacion(ancho as f64 / 2.0, alto as f64 / 2.0, grados);
            plano_igual_a_general(&g, &m, ancho + 5, alto + 5, &format!("warp {alto}x{ancho} {grados}°"));
            casos += 1;
        }
    }
    eprintln!("rotar_imagenes_diminutas: {casos} casos");
}

#[test]
fn warp_matrices_no_finitas_o_enormes() {
    let (n, i) = (f64::NAN, f64::INFINITY);
    let matrices: [[f64; 6]; 8] = [
        [n; 6],
        [i; 6],
        [-i, 0.0, 0.0, 0.0, i, 0.0],
        [1e300, 0.0, 0.0, 0.0, 1e300, 0.0],
        [1.0, 0.0, -1e12, 0.0, 1.0, 1e12],
        [1.0, 0.0, 2.1e6, 0.0, 1.0, -2.1e6],
        [0.0; 6],
        [1e-300, 0.0, 0.0, 0.0, 1e-300, 0.0],
    ];
    for (k, m) in matrices.iter().enumerate() {
        for (alto, ancho) in [(1usize, 1usize), (3, 2), (6, 6), (9, 17)] {
            let que = format!("warp matriz {k} {alto}x{ancho}");
            plano_igual_a_general(&imagen(alto, ancho, 1, k as u64), m, 7, 5, &que);
        }
    }
}

#[test]
fn warp_lienzo_vacio() {
    for c in [1usize, 3] {
        let src = imagen(6, 6, c, 1);
        let m = matriz_rotacion(3.0, 3.0, 10.0);
        for (ancho, alto) in [(0usize, 5usize), (5, 0), (0, 0)] {
            let r = warp_afin_cubico(&src, &m, ancho, alto, 255);
            coherente(&r, &format!("lienzo {ancho}x{alto} c{c}"));
        }
        let sin_canales = Imagen { alto: 6, ancho: 6, canales: 0, datos: vec![] };
        coherente(&warp_afin_cubico(&sin_canales, &m, 4, 4, 9), "origen sin canales");
        let vacia = Imagen { alto: 0, ancho: 0, canales: c, datos: vec![] };
        coherente(&warp_afin_cubico(&vacia, &m, 4, 4, 9), &format!("origen vacío c{c}"));
    }
}

#[test]
fn rotar_angulo_no_finito() {
    for c in [1usize, 3] {
        let img = imagen(8, 12, c, 3);
        for grados in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            let r = rotar_sin_recorte(&img, grados);
            coherente(&r, &format!("rotar {grados} c{c}"));
        }
    }
}

/// `alto·ancho·canales` envolvía: salía una `Imagen` de 2^62 filas con `datos` vacío.
#[test]
#[should_panic]
fn warp_lienzo_que_desborda() {
    let src = imagen(6, 6, 1, 1);
    let r = warp_afin_cubico(&src, &matriz_rotacion(3.0, 3.0, 10.0), 4, 1 << 62, 255);
    coherente(&r, "lienzo 2^62 filas");
}
