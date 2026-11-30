//! `cv2.findContours(binario, RETR_LIST, CHAIN_APPROX_SIMPLE)`: seguimiento de bordes de Suzuki-Abe como en
//! OpenCV (imagen con marco de ceros, marca 2 / "2|-128" en el borde recorrido).

const DELTAS_PUNTO: [(i32, i32); 8] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];

pub type Contorno = Vec<[i32; 2]>;

/// Contornos en el orden en que OpenCV los descubre; `bin` distinto de cero = primer plano.
pub fn encontrar_contornos(bin: &[u8], alto: usize, ancho: usize) -> Vec<Contorno> {
    encontrar_contornos_con_hueco(bin, alto, ancho).into_iter().map(|(c, _)| c).collect()
}

/// Como `encontrar_contornos`, con la marca de borde de hueco (`true`) o exterior (`false`) de cada contorno.
pub fn encontrar_contornos_con_hueco(bin: &[u8], alto: usize, ancho: usize) -> Vec<(Contorno, bool)> {
    let paso = ancho + 2;
    let mut img = rutinas::memoria::ceros_o_panico::<i8>(paso * (alto + 2));
    for y in 0..alto {
        for x in 0..ancho {
            if bin[y * ancho + x] != 0 {
                img[(y + 1) * paso + x + 1] = 1;
            }
        }
    }
    let p = paso as isize;
    let deltas: [isize; 8] = [1, -p + 1, -p, -p - 1, -1, p - 1, p, p + 1];
    let mut salida = Vec::new();
    for y in 1..=alto {
        let mut prev: i8 = 0;
        for x in 1..=ancho + 1 {
            let mut v = img[y * paso + x];
            if v != prev {
                let mut es_hueco = false;
                let mut seguir = true;
                if !(prev == 0 && v == 1) {
                    if v != 0 || prev < 1 {
                        seguir = false;
                    } else {
                        es_hueco = true;
                    }
                }
                if seguir {
                    let x0 = x - es_hueco as usize;
                    let inicio = (y * paso + x0) as isize;
                    salida.push((seguir_borde(&mut img, &deltas, inicio, [x0 as i32 - 1, y as i32 - 1], es_hueco), es_hueco));
                    v = img[y * paso + x];
                }
            }
            prev = v;
        }
    }
    // cv2.findContours devuelve la lista en orden inverso al de descubrimiento
    salida.reverse();
    salida
}

fn seguir_borde(img: &mut [i8], deltas: &[isize; 8], i0: isize, mut pt: [i32; 2], hueco: bool) -> Contorno {
    let nbd: i8 = 2;
    let marca: i8 = -126; // nbd | -128
    let mut pts: Contorno = Vec::new();
    let idx = |i: isize| i as usize;
    let s_fin = if hueco { 0usize } else { 4usize };
    let mut s = s_fin;
    loop {
        s = (s.wrapping_sub(1)) & 7;
        if img[idx(i0 + deltas[s])] != 0 {
            break;
        }
        if s == s_fin {
            break;
        }
    }
    if s == s_fin {
        // dominio de un solo píxel
        img[idx(i0)] = marca;
        pts.push(pt);
        return pts;
    }
    let i1 = i0 + deltas[s];
    let mut i3 = i0;
    let mut prev_s = (s ^ 4) as i32;
    loop {
        let s_end = s;
        let mut i4;
        loop {
            s += 1;
            i4 = i3 + deltas[s & 7];
            if img[idx(i4)] != 0 {
                break;
            }
        }
        s &= 7;
        // el borde derecho
        if ((s as i64 - 1) as u64) < s_end as u64 {
            img[idx(i3)] = marca;
        } else if img[idx(i3)] == 1 {
            img[idx(i3)] = nbd;
        }
        if s as i32 != prev_s {
            pts.push(pt);
            prev_s = s as i32;
        }
        pt[0] += DELTAS_PUNTO[s].0;
        pt[1] += DELTAS_PUNTO[s].1;
        if i4 == i0 && i3 == i1 {
            break;
        }
        i3 = i4;
        s = (s + 4) & 7;
    }
    pts
}
