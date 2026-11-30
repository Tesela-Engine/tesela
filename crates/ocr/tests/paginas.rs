//! Equivalencia de página completa contra volcados de referencia (carpeta `TESELA_VOLCADO_PAGINAS` o `evidencia/volcados/paginas`, gitignorada: mapas y probabilidades de ONNX Runtime por página; si faltan, la prueba se omite).
//! Con los MISMOS mapas y probabilidades que dio ORT, el Rust debe dar las mismas cajas, recortes y texto.
use ocr::ctc::{construir_tabla, decodificar_voraz, leer_charset};
use ocr::det::{cajas_desde_mapa, preprocesar, ParamsDet};
use ocr::npy;
use ocr::rec::{agrupar_con_relleno, agrupar_sin_relleno, ancho_a_alto_48, columnas_con_relleno, normalizar_recorte, recortar_caja};
use ocr::Imagen;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn raiz() -> Option<PathBuf> {
    let r = entorno::var("VOLCADO_PAGINAS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidencia/volcados/paginas"));
    r.is_dir().then_some(r)
}

fn charset_ruta() -> PathBuf {
    entorno::carpeta_modelos()
        .join("rec_latin_charset.txt")
}

fn meta(dir: &Path) -> HashMap<String, String> {
    let t = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    t.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.trim().to_string())).collect()
}

fn max_dif_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn paginas_equivalentes() {
    let Some(raiz) = raiz() else {
        eprintln!("sin volcados de páginas de referencia; se omite la prueba");
        return;
    };
    let charset = leer_charset(&std::fs::read_to_string(charset_ruta()).unwrap()).unwrap();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&raiz).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let mut inf = String::new();
    let (mut paginas, mut tensores_distintos, mut dif_tensor_max) = (0, 0, 0f32);
    let (mut cajas_py, mut cajas_ok_n, mut paginas_cajas_mal, mut dif_caja_max) = (0usize, 0usize, 0, 0f32);
    let (mut recortes, mut recortes_iguales, mut dif_recorte_max, mut recortes_mal_forma) = (0usize, 0usize, 0i32, 0usize);
    let mut cajas_sobre_1e3 = 0usize;
    let (mut e2e_forma_mal, mut e2e_dif_max, mut e2e_iguales) = (0usize, 0i32, 0usize);
    let (mut lotes_mal, mut rt_mal, mut rt_dif_max, mut rt_relleno_mal) = (0usize, 0usize, 0f32, 0usize);
    let (mut lineas, mut texto_ok, mut conf_dif_max, mut texto_full_igual) = (0usize, 0usize, 0f32, 0usize);
    let (mut sp_ok, mut sp_ancho_mal, mut sp_conf_dif_max, mut sp_igual_a_padded) = (0usize, 0usize, 0f32, 0usize);
    let (mut col_relleno, mut col_utiles, mut lotes_con, mut lotes_sin, mut cols_lienzo_cap) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for d in &dirs {
        let m = meta(d);
        let (ancho, alto): (usize, usize) = (m["ancho"].parse().unwrap(), m["alto"].parse().unwrap());
        let img = npy::leer(&d.join("img.npy")).unwrap().imagen().unwrap();
        assert_eq!((img.ancho, img.alto), (ancho, alto));
        let params = ParamsDet {
            umbral_binario: m["umbral_binario"].parse().unwrap(),
            umbral_caja: m["umbral_caja"].parse().unwrap(),
            ratio_unclip: m["ratio_unclip"].parse().unwrap(),
            score_lento: m["score_modo"] == "slow",
        };
        paginas += 1;
        // 1. entrada del det
        let entrada = preprocesar(&img, m["limite"].parse().unwrap()).unwrap();
        let tref = npy::leer(&d.join("det_tensor.npy")).unwrap();
        let tref_v = tref.f32s().unwrap();
        assert_eq!(entrada.tensor.len(), tref_v.len(), "forma del tensor de la página {d:?}");
        let dt = max_dif_f32(&entrada.tensor, &tref_v);
        if dt > 0.0 {
            tensores_distintos += 1;
        }
        dif_tensor_max = dif_tensor_max.max(dt);
        let (rx, ry): (f64, f64) = (m["ratio_x"].parse().unwrap(), m["ratio_y"].parse().unwrap());
        assert_eq!((entrada.ratio_x, entrada.ratio_y), (rx, ry));
        // 2. cajas desde el mapa de ORT
        let mapa = npy::leer(&d.join("det_mapa.npy")).unwrap().f32s().unwrap();
        let mias = cajas_desde_mapa(&mapa, &entrada, ancho, alto, &params).unwrap();
        let cref = npy::leer(&d.join("cajas.npy")).unwrap();
        let cref_v = cref.f32s().unwrap();
        let n_ref = cref.forma[0];
        cajas_py += n_ref;
        let mut pagina_ok = mias.len() == n_ref;
        if pagina_ok {
            for (k, c) in mias.iter().enumerate() {
                let mut dmax = 0f32;
                for p in 0..4 {
                    dmax = dmax.max((c[p][0] - cref_v[k * 8 + p * 2]).abs()).max((c[p][1] - cref_v[k * 8 + p * 2 + 1]).abs());
                }
                dif_caja_max = dif_caja_max.max(dmax);
                if dmax <= 1e-3 {
                    cajas_ok_n += 1;
                } else if dmax <= 1e-2 {
                    cajas_ok_n += 1;
                    cajas_sobre_1e3 += 1;
                } else {
                    pagina_ok = false;
                }
            }
        }
        if !pagina_ok {
            paginas_cajas_mal += 1;
            let _ = writeln!(inf, "  {d:?}: cajas mías {} frente a {n_ref} de Legere", mias.len());
        }
        if n_ref == 0 {
            continue;
        }
        // 3. recortes (desde las cajas de Legere, para aislar la etapa)
        let mut crops: Vec<Imagen> = Vec::new();
        for k in 0..n_ref {
            let c = [
                [cref_v[k * 8], cref_v[k * 8 + 1]],
                [cref_v[k * 8 + 2], cref_v[k * 8 + 3]],
                [cref_v[k * 8 + 4], cref_v[k * 8 + 5]],
                [cref_v[k * 8 + 6], cref_v[k * 8 + 7]],
            ];
            let mio = recortar_caja(&img, &c).unwrap();
            let r = npy::leer(&d.join(format!("crop_{k:03}.npy"))).unwrap().imagen().unwrap();
            recortes += 1;
            if (mio.alto, mio.ancho, mio.canales) != (r.alto, r.ancho, r.canales) {
                recortes_mal_forma += 1;
                continue;
            }
            let dif = mio.datos.iter().zip(&r.datos).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
            dif_recorte_max = dif_recorte_max.max(dif);
            if dif == 0 {
                recortes_iguales += 1;
            }
            crops.push(r);
        }
        // 3b. de punta a punta: mis cajas -> mis recortes frente a los de Legere
        if mias.len() == n_ref {
            for (k, c) in mias.iter().enumerate() {
                let mio = recortar_caja(&img, c).unwrap();
                if (mio.alto, mio.ancho) != (crops[k].alto, crops[k].ancho) {
                    e2e_forma_mal += 1;
                    continue;
                }
                let dif = mio.datos.iter().zip(&crops[k].datos).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
                e2e_dif_max = e2e_dif_max.max(dif);
                if dif == 0 {
                    e2e_iguales += 1;
                }
            }
        }
        // 4. lotes (agrupado con relleno de Legere)
        let ratios: Vec<f64> = crops.iter().map(|c| c.ancho as f64 / c.alto as f64).collect();
        let lotes = agrupar_con_relleno(&ratios, 8, 3200);
        let txt = std::fs::read_to_string(d.join("lotes.txt")).unwrap();
        let ref_lotes: Vec<(usize, Vec<usize>)> = txt
            .lines()
            .map(|l| {
                let mut it = l.trim().split(' ').map(|v| v.parse::<usize>().unwrap());
                (it.next().unwrap(), it.collect())
            })
            .collect();
        let mios: Vec<(usize, Vec<usize>)> = lotes.iter().map(|(i, a)| (*a, i.clone())).collect();
        if mios != ref_lotes {
            lotes_mal += 1;
        }
        // 5. tensores del rec y 6. CTC
        let tsv = std::fs::read_to_string(d.join("texto.tsv")).unwrap();
        let filas: Vec<Vec<String>> = tsv.lines().map(|l| l.trim_end_matches('\r').split('\t').map(String::from).collect()).collect();
        let mut anchos_sp = Vec::new();
        for f in &filas {
            let k: usize = f[0].parse().unwrap();
            let (ancho_lote, ancho_cont): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
            let ancho_sp: usize = f[3].parse().unwrap();
            anchos_sp.push(ancho_sp);
            if ancho_a_alto_48(crops[k].alto, crops[k].ancho) != ancho_sp {
                sp_ancho_mal += 1;
            }
            let (t, ac) = normalizar_recorte(&crops[k], ancho_lote).unwrap();
            let rt = npy::leer(&d.join(format!("rt_{k:03}.npy"))).unwrap().f32s().unwrap();
            if ac != ancho_cont {
                rt_mal += 1;
            } else {
                let mut dmax = 0f32;
                for c in 0..3 {
                    for y in 0..48 {
                        let a = &t[(c * 48 + y) * ancho_lote..(c * 48 + y) * ancho_lote + ac];
                        let b = &rt[(c * 48 + y) * ac..(c * 48 + y + 1) * ac];
                        dmax = dmax.max(max_dif_f32(a, b));
                        if t[(c * 48 + y) * ancho_lote + ac..(c * 48 + y + 1) * ancho_lote].iter().any(|&v| v != 0.0) {
                            rt_relleno_mal += 1;
                        }
                    }
                }
                rt_dif_max = rt_dif_max.max(dmax);
                if dmax > 0.0 {
                    rt_mal += 1;
                }
            }
            // CTC voraz sobre las probabilidades del lote (con relleno)
            let p = npy::leer(&d.join(format!("p_{k:03}.npy"))).unwrap();
            let clases = p.forma[1];
            let tabla = construir_tabla(&charset, clases).unwrap();
            let dec = decodificar_voraz(&p.f32s().unwrap(), clases, &tabla).unwrap();
            lineas += 1;
            let conf_ref: f32 = f[4].parse().unwrap();
            let conf_mia = if dec.texto.trim().is_empty() { 0.0 } else { dec.confianza_media() };
            if dec.texto == f[5] {
                texto_ok += 1;
                conf_dif_max = conf_dif_max.max((conf_mia - conf_ref).abs());
            } else {
                let _ = writeln!(inf, "  texto distinto {d:?}#{k}: [{}] frente a [{}]", dec.texto, f[5]);
            }
            if f[5] == f[7] {
                texto_full_igual += 1;
            }
            // sin relleno
            if let Ok(psp) = npy::leer(&d.join(format!("psp_{k:03}.npy"))) {
                let decs = decodificar_voraz(&psp.f32s().unwrap(), clases, &tabla).unwrap();
                if decs.texto == f[9] {
                    sp_ok += 1;
                    sp_conf_dif_max = sp_conf_dif_max.max((decs.confianza_media() - f[8].parse::<f32>().unwrap()).abs());
                }
                if f[9] == f[5] {
                    sp_igual_a_padded += 1;
                }
            }
            col_utiles += ancho_sp;
            cols_lienzo_cap += ac;
        }
        col_relleno += columnas_con_relleno(&lotes);
        lotes_con += lotes.len();
        lotes_sin += agrupar_sin_relleno(&anchos_sp, 8).len();
    }
    let mut r = String::new();
    let _ = writeln!(r, "PÁGINAS: {paginas}");
    let _ = writeln!(r, "det entrada: tensores distintos {tensores_distintos}/{paginas}, max|Δ| {dif_tensor_max:e}");
    let _ = writeln!(r, "det cajas: {cajas_ok_n}/{cajas_py} iguales (tol 1e-2 px; {cajas_sobre_1e3} pasan de 1e-3), páginas con diferencias {paginas_cajas_mal}, max|Δ| de las que coinciden en número {dif_caja_max:e} px");
    let _ = writeln!(r, "recortes: {recortes_iguales}/{recortes} idénticos, forma distinta {recortes_mal_forma}, max|Δ| {dif_recorte_max} niveles");
    let _ = writeln!(r, "recortes de punta a punta (mis cajas -> mis recortes): {e2e_iguales}/{recortes} idénticos, forma distinta {e2e_forma_mal}, max|Δ| {e2e_dif_max} niveles");
    let _ = writeln!(r, "lotes con relleno distintos a Legere: {lotes_mal}/{paginas} páginas");
    let _ = writeln!(r, "tensor rec: distintos {rt_mal}/{lineas}, max|Δ| {rt_dif_max:e}, relleno no cero {rt_relleno_mal}");
    let _ = writeln!(r, "ctc voraz con relleno: texto igual {texto_ok}/{lineas}, max|Δconfianza| {conf_dif_max:e}; (Legere completo = voraz en {texto_full_igual}/{lineas})");
    let _ = writeln!(r, "ctc voraz sin relleno: texto igual al de ORT sin relleno {sp_ok}/{lineas}, max|Δconf| {sp_conf_dif_max:e}; igual al texto CON relleno {sp_igual_a_padded}/{lineas}; ancho_sp distinto {sp_ancho_mal}");
    let _ = writeln!(r, "columnas de lienzo: con relleno {col_relleno}, útiles (a su ancho) {col_utiles} -> relleno {:.1} % del cómputo; lotes: {lotes_con} con relleno, {lotes_sin} sin relleno (solo anchos idénticos)", 100.0 * (col_relleno - col_utiles) as f64 / col_relleno as f64);
    let _ = cols_lienzo_cap;
    eprintln!("{r}{inf}");
    let _ = std::fs::write(raiz.join("../informe_paginas.txt"), format!("{r}{inf}"));
    assert_eq!(tensores_distintos, 0);
    assert_eq!(paginas_cajas_mal, 0);
    assert_eq!(recortes_mal_forma, 0);
    assert_eq!(texto_ok, lineas);
    assert_eq!(lotes_mal, 0);
    assert!(dif_caja_max < 1e-2, "cajas {dif_caja_max}");
    assert_eq!(dif_recorte_max, 0);
    assert_eq!(rt_mal, 0);
}
