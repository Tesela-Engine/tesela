//! Primitivas de OpenCV contra volcados de referencia (carpeta `TESELA_VOLCADO_PRIMITIVAS` o `evidencia/volcados/primitivas`, gitignorada, con las salidas de OpenCV sobre imágenes sintéticas; si faltan, las pruebas se omiten).
use ocr::cv::contornos::encontrar_contornos;
use ocr::cv::dilatar_2x2;
use ocr::cv::poligono::rellenar_poligono;
use ocr::cv::rect::{puntos_caja, rect_area_minima};
use ocr::cv::resize::redimensionar_lineal;
use ocr::cv::warp::{transformada_perspectiva, warp_perspectiva_cubica};
use ocr::npy;
use std::path::PathBuf;

fn raiz() -> Option<PathBuf> {
    let r = entorno::var("VOLCADO_PRIMITIVAS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidencia/volcados/primitivas"));
    r.is_dir().then_some(r)
}

fn nombres(dir: &std::path::Path, sufijo: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str().map(String::from))
        .filter_map(|n| n.strip_suffix(sufijo).map(String::from))
        .collect();
    v.sort();
    v
}

#[test]
fn resize_identico() {
    let Some(r) = raiz() else { return };
    let d = r.join("resize");
    let mut malos = 0;
    for n in nombres(&d, "_src.npy") {
        let src = npy::leer(&d.join(format!("{n}_src.npy"))).unwrap().imagen().unwrap();
        let dst = npy::leer(&d.join(format!("{n}_dst.npy"))).unwrap().imagen().unwrap();
        let mio = redimensionar_lineal(&src, dst.ancho, dst.alto).unwrap();
        if mio != dst {
            malos += 1;
            eprintln!("resize {n}: distinto");
        }
    }
    assert_eq!(malos, 0);
}

#[test]
fn warp_identico() {
    let Some(r) = raiz() else { return };
    let d = r.join("warp");
    let (mut malos, mut maxd, mut maxm) = (0, 0i32, 0f64);
    for n in nombres(&d, "_img.npy") {
        let img = npy::leer(&d.join(format!("{n}_img.npy"))).unwrap().imagen().unwrap();
        let caja = npy::leer(&d.join(format!("{n}_caja.npy"))).unwrap().f32s().unwrap();
        let dst = npy::leer(&d.join(format!("{n}_dst.npy"))).unwrap().imagen().unwrap();
        let mref = npy::leer(&d.join(format!("{n}_m.npy"))).unwrap().f64s().unwrap();
        let c = [[caja[0], caja[1]], [caja[2], caja[3]], [caja[4], caja[5]], [caja[6], caja[7]]];
        let destino = [[0.0, 0.0], [dst.ancho as f32, 0.0], [dst.ancho as f32, dst.alto as f32], [0.0, dst.alto as f32]];
        let m = transformada_perspectiva(&c, &destino).unwrap();
        for k in 0..9 {
            maxm = maxm.max((m[k] - mref[k]).abs());
        }
        let mio = warp_perspectiva_cubica(&img, &m, dst.ancho, dst.alto).unwrap();
        let d = mio.datos.iter().zip(&dst.datos).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        if d > 0 {
            malos += 1;
            eprintln!("warp {n}: max|d|={d}");
        }
        maxd = maxd.max(d);
    }
    eprintln!("warp: casos distintos {malos}, max|d| {maxd}, max|dM| {maxm:e}");
    assert_eq!(malos, 0);
}

#[test]
fn dilatar_identico() {
    let Some(r) = raiz() else { return };
    let d = r.join("dilate");
    for n in nombres(&d, "_src.npy") {
        let s = npy::leer(&d.join(format!("{n}_src.npy"))).unwrap();
        let t = npy::leer(&d.join(format!("{n}_dst.npy"))).unwrap();
        let mio = dilatar_2x2(s.u8s().unwrap(), s.forma[0], s.forma[1]);
        assert_eq!(mio, t.u8s().unwrap(), "dilate {n}");
    }
}

#[test]
fn contornos_rect_y_mascara_identicos() {
    let Some(r) = raiz() else { return };
    let d = r.join("cont");
    let (mut cont_mal, mut total, mut rect_max, mut caja_max, mut mask_mal, mut mask_tot) = (0, 0, 0f32, 0f32, 0, 0);
    let mut cuenta_mal = 0;
    let mut rect_malos = 0;
    let (mut rect_malos_grandes, mut rect_malos_chicos) = (0, 0);
    for n in nombres(&d, "_img.npy") {
        let img = npy::leer(&d.join(format!("{n}_img.npy"))).unwrap();
        let (alto, ancho) = (img.forma[0], img.forma[1]);
        let mios = encontrar_contornos(img.u8s().unwrap(), alto, ancho);
        let largos = npy::leer(&d.join(format!("{n}_largos.npy"))).unwrap().i32s().unwrap();
        let pts = npy::leer(&d.join(format!("{n}_pts.npy"))).unwrap().i32s().unwrap();
        let rects = npy::leer(&d.join(format!("{n}_rect.npy"))).unwrap().f32s().unwrap();
        let cajas = npy::leer(&d.join(format!("{n}_caja.npy"))).unwrap().f32s().unwrap();
        total += largos.len();
        if mios.len() != largos.len() {
            cuenta_mal += 1;
            eprintln!("{n}: {} contornos mios, {} de cv2", mios.len(), largos.len());
        }
        let mut off = 0usize;
        for (k, &l) in largos.iter().enumerate() {
            let l = l as usize;
            let refc: Vec<[i32; 2]> = (0..l).map(|i| [pts[(off + i) * 2], pts[(off + i) * 2 + 1]]).collect();
            off += l;
            if k < mios.len() && mios[k] != refc {
                cont_mal += 1;
                if cont_mal <= 3 {
                    eprintln!(
                        "contorno {n}#{k}: ref {:?}... mio {:?}...",
                        &refc[..refc.len().min(6)],
                        &mios[k][..mios[k].len().min(6)]
                    );
                }
            }
            let fp: Vec<[f64; 2]> = refc.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
            let rr = rect_area_minima(&fp);
            let (w, h) = (rects[k * 5 + 2], rects[k * 5 + 3]);
            let dl = (rr.lado_menor() - w.min(h)).abs().max((rr.ancho.max(rr.alto) - w.max(h)).abs());
            let d_rect = dl.max((rr.cx - rects[k * 5]).abs()).max((rr.cy - rects[k * 5 + 1]).abs());
            let empate = d_rect > 1e-3; // empate exacto de área: OpenCV elige otra arista del casco
            if empate {
                if w.min(h) >= 3.0 {
                    rect_malos_grandes += 1;
                } else {
                    rect_malos_chicos += 1;
                }
            } else {
                rect_max = rect_max.max(d_rect);
            }
            if empate && rect_malos < 8 {
                rect_malos += 1;
                eprintln!("rect {n}#{k}: n={l} cv2=({:?},{:?},{:?},{:?},{:?}) mio={:?}", rects[k*5], rects[k*5+1], w, h, rects[k*5+4], rr);
            }
            let pc = puntos_caja(&rr);
            for q in pc.iter().filter(|_| !empate) {
                let dmin = (0..4)
                    .map(|j| (q[0] - cajas[k * 8 + j * 2]).abs().max((q[1] - cajas[k * 8 + j * 2 + 1]).abs()))
                    .fold(f32::MAX, f32::min);
                caja_max = caja_max.max(dmin);
            }
            if k < 60 {
                let m = npy::leer(&d.join(format!("{n}_mask{k:03}.npy"))).unwrap();
                let (mh, mw) = (m.forma[0], m.forma[1]);
                let (x0, y0) = (refc.iter().map(|p| p[0]).min().unwrap(), refc.iter().map(|p| p[1]).min().unwrap());
                let rel: Vec<[i32; 2]> = refc.iter().map(|p| [p[0] - x0, p[1] - y0]).collect();
                let mut mio = vec![0u8; mh * mw];
                rellenar_poligono(&mut mio, mh, mw, &rel);
                mask_tot += 1;
                if mio != m.u8s().unwrap() {
                    mask_mal += 1;
                }
            }
        }
    }
    eprintln!(
        "contornos: {total} total, {cont_mal} distintos, {cuenta_mal} imágenes con distinto número; rect max dif {rect_max:e}; caja max dif {caja_max:e}; máscaras distintas {mask_mal}/{mask_tot}"
    );
    eprintln!("minAreaRect distintos: {rect_malos_grandes} con lado menor >= 3, {rect_malos_chicos} con lado menor < 3, de {total}");
    assert_eq!(rect_malos_grandes + rect_malos_chicos, 0, "minAreaRect distinto de cv2");
    assert_eq!(cont_mal + cuenta_mal, 0);
    assert_eq!(mask_mal, 0);
    assert!(rect_max < 1e-3, "rect {rect_max}");
    assert!(caja_max < 1e-3, "caja {caja_max}");
}

#[test]
fn poligonos_aleatorios_identicos() {
    let Some(r) = raiz() else { return };
    let d = r.join("poli");
    let (mut malos, mut total) = (0, 0);
    for n in nombres(&d, "_pts.npy") {
        let p = npy::leer(&d.join(format!("{n}_pts.npy"))).unwrap().i32s().unwrap();
        let m = npy::leer(&d.join(format!("{n}_mask.npy"))).unwrap();
        let pts: Vec<[i32; 2]> = p.chunks(2).map(|c| [c[0], c[1]]).collect();
        let mut mio = vec![0u8; m.forma[0] * m.forma[1]];
        rellenar_poligono(&mut mio, m.forma[0], m.forma[1], &pts);
        total += 1;
        if mio != m.u8s().unwrap() {
            malos += 1;
        }
    }
    eprintln!("polígonos aleatorios distintos: {malos}/{total}");
    assert_eq!(malos, 0);
}

#[test]
fn rect_de_cuatro_puntos_flotantes() {
    let Some(r) = raiz() else { return };
    let d = r.join("rect4");
    let cajas = npy::leer(&d.join("cajas.npy")).unwrap().f32s().unwrap();
    let rects = npy::leer(&d.join("rects.npy")).unwrap().f32s().unwrap();
    let (mut max_c, mut max_s, mut max_a, mut mal) = (0f32, 0f32, 0f32, 0);
    for k in 0..rects.len() / 5 {
        let pts: Vec<[f64; 2]> = (0..4).map(|j| [cajas[k * 8 + j * 2] as f64, cajas[k * 8 + j * 2 + 1] as f64]).collect();
        let rr = rect_area_minima(&pts);
        let (cx, cy, w, h, a) = (rects[k * 5], rects[k * 5 + 1], rects[k * 5 + 2], rects[k * 5 + 3], rects[k * 5 + 4]);
        let dc = (rr.cx - cx).abs().max((rr.cy - cy).abs());
        let ds = (rr.ancho - w).abs().max((rr.alto - h).abs());
        let da = (rr.angulo - a).abs();
        if dc > 1e-3 || ds > 1e-3 || da > 1e-3 {
            mal += 1;
            if mal <= 5 {
                eprintln!("rect4 #{k}: cv2=({cx},{cy},{w},{h},{a}) mio={rr:?}");
            }
        }
        max_c = max_c.max(dc);
        max_s = max_s.max(ds);
        max_a = max_a.max(da);
    }
    eprintln!("rect4: distintos {mal}/{}, max|Δ| centro {max_c:e} lados {max_s:e} ángulo {max_a:e}", rects.len() / 5);
    assert!(mal <= 8 && max_s < 5e-3 && max_c < 5e-3 && max_a < 5e-3, "minAreaRect de cuatro puntos flotantes");
}
