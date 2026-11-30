//! Primitivas de OpenCV 4.11 reimplementadas con su mismo redondeo (verificadas contra `cv2` en `tests/`).
pub mod contornos;
pub mod poligono;
pub mod rect;
pub mod resize;
pub mod warp;

/// `cv2.dilate(binario, np.ones((2, 2)))`: ancla (1, 1), por tanto cada salida es el máximo de (y-1..=y, x-1..=x).
pub fn dilatar_2x2(bin: &[u8], alto: usize, ancho: usize) -> Vec<u8> {
    let mut sal = rutinas::memoria::ceros_o_panico::<u8>(bin.len());
    for y in 0..alto {
        for x in 0..ancho {
            let mut m = bin[y * ancho + x];
            if x > 0 {
                m = m.max(bin[y * ancho + x - 1]);
            }
            if y > 0 {
                m = m.max(bin[(y - 1) * ancho + x]);
                if x > 0 {
                    m = m.max(bin[(y - 1) * ancho + x - 1]);
                }
            }
            sal[y * ancho + x] = m;
        }
    }
    sal
}
