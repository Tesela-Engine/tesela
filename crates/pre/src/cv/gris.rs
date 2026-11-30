//! `cv2.cvtColor(BGR2GRAY)` u8: coeficientes de punto fijo de OpenCV 4.11 (15 bits).
use ocr::Imagen;

pub fn bgr_a_gris(img: &Imagen) -> Imagen {
    if img.canales == 1 {
        return img.clone();
    }
    let mut datos = rutinas::memoria::ceros_o_panico::<u8>(img.alto * img.ancho);
    for (d, p) in datos.iter_mut().zip(img.datos.chunks_exact(img.canales)) {
        *d = ((p[0] as u32 * 3735 + p[1] as u32 * 19235 + p[2] as u32 * 9798 + (1 << 14)) >> 15) as u8;
    }
    Imagen { alto: img.alto, ancho: img.ancho, canales: 1, datos }
}

/// ¿Los tres canales son idénticos? (`gris_bgr.es_gris_bgr`: se procesa un canal y se replica.)
pub fn es_gris_bgr(img: &Imagen) -> bool {
    img.canales == 3 && img.datos.chunks_exact(3).all(|p| p[0] == p[1] && p[1] == p[2])
}

pub fn canal(img: &Imagen, k: usize) -> Imagen {
    let datos = rutinas::memoria::recoger_o_panico(img.alto * img.ancho, img.datos.chunks_exact(img.canales).map(|p| p[k]));
    Imagen { alto: img.alto, ancho: img.ancho, canales: 1, datos }
}

pub fn replicar(g: &Imagen) -> Imagen {
    let mut datos = rutinas::memoria::con_capacidad_o_panico(g.datos.len() * 3);
    for &v in &g.datos {
        datos.extend_from_slice(&[v, v, v]);
    }
    Imagen { alto: g.alto, ancho: g.ancho, canales: 3, datos }
}

pub fn plano(alto: usize, ancho: usize, datos: Vec<u8>) -> Imagen {
    Imagen { alto, ancho, canales: 1, datos }
}
