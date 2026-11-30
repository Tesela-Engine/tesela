//! Banco del det completo: exactitud contra un mapa de referencia y tiempos.
//!
//! Uso: det_banco --h H --w W [--hilos N] [--rep 7] [--modelo M.onnx] [--x x.bin --ref ref.bin] [--salida ours.bin]
//! `x.bin`: f32 little endian NCHW `[3][H][W]` (ya normalizado); `ref.bin`: mapa `[H][W]`.
//! Sin `--x` usa una entrada sintética con estructura (rejilla de "texto").
#![forbid(unsafe_code)]
use det::{ConfigDet, Det};

fn leer(ruta: &str) -> Vec<f32> {
    let b = std::fs::read(ruta).unwrap_or_else(|e| panic!("{ruta}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn cfg_prec(hilos: usize) -> ConfigDet {
    let mut c = ConfigDet::con_hilos(hilos);
    if entorno::var("PREC").as_deref() == Ok("bf16") {
        c.precision = rutinas::Precision::Bf16;
    }
    if entorno::var("PREC").as_deref() == Ok("int8") {
        c.precision = rutinas::Precision::Int8;
    }
    c
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned().unwrap_or_else(|| d.to_string());
    let (h, w): (usize, usize) = (get("--h", "608").parse().unwrap(), get("--w", "800").parse().unwrap());
    let hilos: usize = get("--hilos", "1").parse().unwrap();
    let rep: usize = get("--rep", "7").parse().unwrap();
    let modelo = get("--modelo", &entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx").to_string_lossy());
    let mut cfg = cfg_prec(hilos);
    cfg.franja_a = get("--fa", "3").parse().unwrap();
    cfg.franja_b = get("--fb", "2").parse().unwrap();
    let mut det = Det::cargar(std::path::Path::new(&modelo), h, w, cfg).expect("det");
    let x: Vec<f32> = if get("--x", "").is_empty() {
        let mut s = 1234567u64;
        let mut v = vec![0.0f32; 3 * h * w];
        for y in 0..h {
            for xx in 0..w {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let r = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.3;
                let letra = ((y / 12) % 3 != 2) && ((xx / 7) % 5 < 3) && ((xx / 140) % 2 == 0);
                let val = if letra { -1.6 + r } else { 2.0 + r * 0.2 };
                for c in 0..3 {
                    v[c * h * w + y * w + xx] = val + 0.05 * c as f32;
                }
            }
        }
        v
    } else {
        leer(&get("--x", ""))
    };
    if let Some(i) = a.iter().position(|x| x == "--tput") {
        // Modo de caudal: N páginas a la vez, un hilo cada una (un Det por hilo, sin compartir nada).
        let n: usize = a[i + 1].parse().unwrap();
        let rondas = rep.max(3);
        let t0 = std::time::Instant::now();
        std::thread::scope(|sc| {
            for _ in 0..n {
                let (x, modelo) = (&x, &modelo);
                sc.spawn(move || {
                    let mut d = Det::cargar(std::path::Path::new(modelo), h, w, cfg_prec(1)).unwrap();
                    let mut m = vec![0.0f32; h * w];
                    d.ejecutar(x, &mut m).unwrap();
                    for _ in 0..rondas {
                        d.ejecutar(x, &mut m).unwrap();
                    }
                });
            }
        });
        let _ = t0;
        let ini = std::time::Instant::now();
        let tot = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for i in 0..n {
                let (x, modelo, tot) = (&x, &modelo, &tot);
                sc.spawn(move || {
                    rutinas::fijar_hilo(i);
                    let mut d = Det::cargar(std::path::Path::new(modelo), h, w, cfg_prec(1)).unwrap();
                    let mut m = vec![0.0f32; h * w];
                    d.ejecutar(x, &mut m).unwrap();
                    let t = std::time::Instant::now();
                    let mut k = 0;
                    while t.elapsed().as_secs_f64() < 6.0 {
                        d.ejecutar(x, &mut m).unwrap();
                        k += 1;
                    }
                    tot.fetch_add(k, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
        let _ = ini;
        println!("{{\"h\":{h},\"w\":{w},\"paginas_a_la_vez\":{n},\"paginas_por_s\":{:.2}}}", tot.load(std::sync::atomic::Ordering::Relaxed) as f64 / 6.0);
        return;
    }
    let mut mapa = vec![0.0f32; h * w];
    if a.iter().any(|x| x == "--u8") {
        // normalizar aparte (tabla, como el preproceso) + ejecutar, contra ejecutar_u8; intercalado
        let mut sd = 42u64;
        let img: Vec<u8> = (0..3 * h * w).map(|_| { sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17; (sd >> 33) as u8 }).collect();
        let tablas: Vec<Vec<f32>> = (0..3).map(|c| (0..256).map(|v| ((v as f32 / 255.0f32) - det::MEDIA[c]) / det::DESV[c]).collect()).collect();
        let mut xn = vec![0f32; 3 * h * w];
        let (mut ta, mut tb, mut tp) = (Vec::new(), Vec::new(), Vec::new());
        let mut m2 = vec![0.0f32; h * w];
        for r in 0..rep.max(5) + 2 {
            let t0 = std::time::Instant::now();
            for c in 0..3 {
                let dst = &mut xn[c * h * w..(c + 1) * h * w];
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = tablas[c][img[i * 3 + c] as usize];
                }
            }
            let t1 = std::time::Instant::now();
            det.ejecutar(&xn, &mut mapa).unwrap();
            let t2 = std::time::Instant::now();
            det.ejecutar_u8(&img, &mut m2).unwrap();
            let t3 = std::time::Instant::now();
            if r >= 2 {
                tp.push((t1 - t0).as_secs_f64() * 1e3);
                ta.push((t2 - t0).as_secs_f64() * 1e3);
                tb.push((t3 - t2).as_secs_f64() * 1e3);
            }
        }
        assert_eq!(mapa, m2);
        let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
        println!("{{\"h\":{h},\"w\":{w},\"hilos\":{hilos},\"pre_ms\":{:.2},\"pre+f32_ms\":{:.2},\"u8_plegado_ms\":{:.2}}}", med(&mut tp), med(&mut ta), med(&mut tb));
        return;
    }
    det.ejecutar(&x, &mut mapa).expect("ejecutar");
    let sal = get("--salida", "");
    if !sal.is_empty() {
        let bytes: Vec<u8> = mapa.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(&sal, bytes).unwrap();
    }
    let mut exacto = String::new();
    if !get("--ref", "").is_empty() {
        let r = leer(&get("--ref", ""));
        let (mut maxabs, mut pix_dif) = (0.0f64, 0usize);
        for (p, q) in mapa.iter().zip(&r) {
            maxabs = maxabs.max((*p as f64 - *q as f64).abs());
            for u in [0.2f32, 0.3, 0.5] {
                let _ = u;
            }
            if (*p > 0.2) != (*q > 0.2) {
                pix_dif += 1;
            }
        }
        let activos = r.iter().filter(|v| **v > 0.2).count();
        exacto = format!(",\"max_abs\":{maxabs:.3e},\"pix_dif_0.2\":{pix_dif},\"activos_0.2\":{activos}");
    }
    for _ in 0..2 {
        det.ejecutar(&x, &mut mapa).unwrap();
    }
    let mut ts = Vec::new();
    let (mut tr, mut tc) = (Vec::new(), Vec::new());
    for _ in 0..rep {
        let t0 = std::time::Instant::now();
        det.ejecutar(&x, &mut mapa).unwrap();
        ts.push(t0.elapsed().as_secs_f64() * 1e3);
        tr.push(det.tiempos[0] * 1e3);
        tc.push(det.tiempos[1] * 1e3);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    if a.iter().any(|x| x == "--perfil_tramo") {
        let _ = det.perfil_tramo();
        let mut mins: Vec<(String, f64, f64)> = Vec::new();
        for _ in 0..rep {
            det.ejecutar(&x, &mut mapa).unwrap();
            for (i, (n, t, f)) in det.perfil_tramo().into_iter().enumerate() {
                if i >= mins.len() {
                    mins.push((n, t, f));
                } else {
                    mins[i].1 = mins[i].1.min(t);
                }
            }
        }
        let tot: f64 = mins.iter().map(|e| e.1).sum();
        println!("suma_min_tramo_ms {:.2}", tot * 1e3);
        for (n, t, f) in mins.iter().filter(|e| e.1 > 0.0002) {
            println!("{n:<28} {:7.2} ms  {:6.3} GFLOP  {:6.1} GFLOP/s", t * 1e3, f, if *t > 0.0 { f / t } else { 0.0 });
        }
        return;
    }
    if a.iter().any(|x| x == "--perfil_capas") {
        let _ = det.perfil_capas();
        let mut mins: Vec<(&'static str, f64, f64)> = Vec::new();
        for _ in 0..rep {
            det.ejecutar(&x, &mut mapa).unwrap();
            for (i, (n, t, f)) in det.perfil_capas().into_iter().enumerate() {
                if i >= mins.len() {
                    mins.push((n, t, f));
                } else {
                    mins[i].1 = mins[i].1.min(t);
                }
            }
        }
        let tot: f64 = mins.iter().map(|e| e.1).sum();
        println!("suma_min_capas_ms {:.2}", tot * 1e3);
        for (n, t, f) in &mins {
            println!("{n:<10} {:7.2} ms {:6.3} GFLOP {:6.1} GFLOP/s", t * 1e3, f / 1e9, f / 1e9 / t);
        }
        return;
    }
    if a.iter().any(|x| x == "--perfil") {
        let _ = det.perfil_cola();
        // mínimo por paso entre repeticiones: robusto a la carga ajena
        let mut mins: Vec<(&'static str, f64)> = Vec::new();
        let mut tot_min = f64::MAX;
        for _ in 0..rep {
            let t0 = std::time::Instant::now();
            det.ejecutar(&x, &mut mapa).unwrap();
            tot_min = tot_min.min(t0.elapsed().as_secs_f64());
            for (n, v) in det.perfil_cola() {
                match mins.iter_mut().find(|e| e.0 == n) {
                    Some(e) => e.1 = e.1.min(v),
                    None => mins.push((n, v)),
                }
            }
        }
        let suma: f64 = mins.iter().map(|e| e.1).sum();
        let p: Vec<String> = mins.iter().map(|(n, s)| format!("\"{n}\":{:.2}", s * 1e3)).collect();
        println!("{{\"suma_min_cola_ms\":{:.2},\"total_min_ms\":{:.2}}}", suma * 1e3, tot_min * 1e3);
        println!("{{\"perfil_cola_hilo0_ms\":{{{}}}}}", p.join(","));
        return;
    }
    let mn = ts.iter().cloned().fold(f64::MAX, f64::min);
    let p25 = {
        let mut v = ts.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 4]
    };
    println!(
        "{{\"h\":{h},\"w\":{w},\"hilos\":{hilos},\"hilos_cola\":{},\"mediana_ms\":{:.2},\"min_ms\":{mn:.2},\"p25_ms\":{p25:.2},\"tramo_ms\":{:.2},\"cola_ms\":{:.2}{exacto}}}",
        det.hilos_cola(),
        med(&mut ts),
        med(&mut tr),
        med(&mut tc)
    );
}
