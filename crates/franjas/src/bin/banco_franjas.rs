//! Banco del tramo por franjas: exactitud contra los volcados de ORT 1.31 y tiempos (mediana de N corridas).
//!
//! Uso: banco_franjas --dir D --h H --w W [--modelo M.onnx] [--hilos N] [--fa N] [--fb N] [--capas] [--rep 7]
//! `D` contiene x.bin y ref_{dw0,mean1,add33,dw3,mean3}.bin (f32 little endian, NCHW) volcados con ONNX Runtime (el script que los genera no va en este repositorio).
//! Con `--sin-ref` solo mide tiempos (entrada sintética). Salida: una línea JSON.
#![forbid(unsafe_code)]
use franjas::{Config, Pesos, Tramo};
use rutinas::c16_a_nchw;
use std::path::PathBuf;

fn leer(ruta: &PathBuf) -> Vec<f32> {
    let b = std::fs::read(ruta).unwrap_or_else(|e| panic!("{}: {e}", ruta.display()));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// (error máximo absoluto / rms de la referencia, peor |a-b| / (|ref| + rms), cuántos elementos pasan 1e-4)
fn compara(r: &[f32], o: &[f32]) -> (f64, f64, usize) {
    assert_eq!(r.len(), o.len());
    let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
    let (mut maxabs, mut peor, mut fallan) = (0.0f64, 0.0f64, 0usize);
    for (a, b) in r.iter().zip(o) {
        let d = (*a as f64 - *b as f64).abs();
        maxabs = maxabs.max(d);
        let rel = d / (a.abs() as f64 + rms);
        peor = peor.max(rel);
        if rel > 1e-4 {
            fallan += 1;
        }
    }
    (maxabs / rms, peor, fallan)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned().unwrap_or_else(|| d.to_string());
    let tiene = |k: &str| a.iter().any(|x| x == k);
    let (h, w): (usize, usize) = (get("--h", "1664").parse().unwrap(), get("--w", "1280").parse().unwrap());
    let hilos: usize = get("--hilos", "1").parse().unwrap();
    let rep: usize = get("--rep", "7").parse().unwrap();
    let modelo = get("--modelo", &entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx").to_string_lossy());
    let cfg = if tiene("--capas") {
        Config::capa_por_capa(hilos)
    } else {
        Config { hilos, franja_a: get("--fa", "2").parse().unwrap(), franja_b: get("--fb", "1").parse().unwrap() }
    };
    let pesos = Pesos::cargar(std::path::Path::new(&modelo)).expect("pesos");
    let mut t = Tramo::nuevo(&pesos, h, w, cfg).expect("tramo");
    let dir = PathBuf::from(get("--dir", ""));
    let sin_ref = tiene("--sin-ref");
    let x: Vec<f32> = if sin_ref {
        let mut s = 12345u64;
        (0..3 * h * w)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    } else {
        leer(&dir.join("x.bin"))
    };
    t.ejecutar(&x).expect("ejecutar");
    let n = t.niv;
    let mut exact = String::new();
    if !sin_ref {
        let nchw = |src: &[f32], c: usize, hh: usize, ww: usize| {
            let mut v = vec![0.0f32; c * hh * ww];
            c16_a_nchw(src, c, hh, ww, &mut v).unwrap();
            v
        };
        if tiene("--volcar") {
            for (k, v) in [("dw0", nchw(t.dw0(), 32, n.h4, n.w4)), ("add33", nchw(t.add33(), 32, n.h4, n.w4)), ("dw3", nchw(t.dw3(), 48, n.h8, n.w8))] {
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("ours_{k}.bin")), bytes).unwrap();
            }
        }
        let r_dw0 = leer(&dir.join("ref_dw0.bin"));
        let r_m1 = leer(&dir.join("ref_mean1.bin"));
        let r_a33 = leer(&dir.join("ref_add33.bin"));
        let r_dw3 = leer(&dir.join("ref_dw3.bin"));
        let r_m3 = leer(&dir.join("ref_mean3.bin"));
        let casos = [
            ("dw0", compara(&r_dw0, &nchw(t.dw0(), 32, n.h4, n.w4))),
            ("mean1", compara(&r_m1, t.medias1())),
            ("add33", compara(&r_a33, &nchw(t.add33(), 32, n.h4, n.w4))),
            ("dw3", compara(&r_dw3, &nchw(t.dw3(), 48, n.h8, n.w8))),
            ("mean3", compara(&r_m3, t.medias3())),
        ];
        let mut casos = casos.to_vec();
        if dir.join("refx_add33.bin").exists() {
            casos.push(("mean1_x", compara(&leer(&dir.join("refx_mean1.bin")), t.medias1())));
            casos.push(("add33_x", compara(&leer(&dir.join("refx_add33.bin")), &nchw(t.add33(), 32, n.h4, n.w4))));
            casos.push(("dw3_x", compara(&leer(&dir.join("refx_dw3.bin")), &nchw(t.dw3(), 48, n.h8, n.w8))));
        }
        let partes: Vec<String> = casos
            .iter()
            .map(|(k, (m, p, f))| format!("\"{k}\":{{\"max_abs_sobre_rms\":{m:.3e},\"peor_rel\":{p:.3e},\"fallan_1e-4\":{f}}}"))
            .collect();
        exact = format!(",\"exactitud\":{{{}}}", partes.join(","));
    }
    for _ in 0..2 {
        t.ejecutar(&x).unwrap();
    }
    let mut tot = Vec::new();
    let mut fa = Vec::new();
    let mut fb = Vec::new();
    for _ in 0..rep {
        let t0 = std::time::Instant::now();
        t.ejecutar(&x).unwrap();
        tot.push(t0.elapsed().as_secs_f64());
        fa.push(t.tiempos[0]);
        fb.push(t.tiempos[2]);
    }
    if tiene("--perfil") {
        let _ = t.perfil();
        for _ in 0..rep {
            t.ejecutar(&x).unwrap();
        }
        let fl = t.flops_nodos();
        let prof = t.perfil();
        let mut partes = Vec::new();
        for ((nom, seg), f) in prof.iter().zip(fl) {
            let ms = seg / rep as f64 * 1e3;
            let gfs = if ms > 0.0 { f / (ms / 1e3) } else { 0.0 };
            partes.push(format!("{{\"nodo\":\"{nom}\",\"ms\":{ms:.3},\"gflop\":{f:.4},\"gflops\":{gfs:.1}}}"));
        }
        println!("{{\"perfil\":[{}]}}", partes.join(","));
        return;
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (mut tot2, mut fa2, mut fb2) = (tot.clone(), fa.clone(), fb.clone());
    let (m, ma, mb) = (med(&mut tot2), med(&mut fa2), med(&mut fb2));
    let (fl, bytes) = t.costo();
    let pico = rutinas::pico_fma_gflops();
    let (ba, bb) = t.bytes_por_hilo();
    println!(
        "{{\"h\":{h},\"w\":{w},\"modo\":\"{}\",\"hilos\":{hilos},\"fa\":{},\"fb\":{},\"mediana_ms\":{:.3},\"min_ms\":{:.3},\"fase_a_ms\":{:.3},\"fase_b_ms\":{:.3},\"gflop\":{:.3},\"gflops\":{:.1},\"pct_pico\":{:.1},\"gb_s_minimo\":{:.2},\"mb_busferes_hilo_a\":{:.2},\"mb_busferes_hilo_b\":{:.2},\"pico_1hilo_gflops\":{:.1}{exact}}}",
        if tiene("--capas") { "capas" } else { "franjas" },
        cfg.franja_a,
        cfg.franja_b,
        m * 1e3,
        tot.iter().cloned().fold(f64::MAX, f64::min) * 1e3,
        ma * 1e3,
        mb * 1e3,
        fl / 1e9,
        fl / m / 1e9,
        100.0 * fl / m / 1e9 / (pico * hilos as f64),
        bytes / m / 1e9,
        ba as f64 / 1e6,
        bb as f64 / 1e6,
        pico
    );
}
