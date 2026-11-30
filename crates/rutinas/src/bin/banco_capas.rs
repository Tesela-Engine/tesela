//! Banco de las rutinas. Cada argumento es una capa:
//! `tipo,cin,cout,kh,kw,sh,sw,pt,pl,pb,pr,H,W,act,res` con tipo en {c1x1, dw, densa, tallo},
//! act en {ninguna, relu, hswish, hsig} y res en {0, 1}. Imprime un JSON por línea.
//! `--pico` imprime el pico medido de FMA de un hilo.
use rutinas::*;
use std::time::Instant;

fn llena(n: usize, semilla: u64) -> Buf64 {
    Buf64::desde(&llena_v(n, semilla))
}

fn llena_v(n: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn mediana(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("--pico") {
        println!("{{\"pico_gflops\":{:.1}}}", pico_fma_gflops());
        return;
    }
    if args.first().map(|s| s.as_str()) == Some("--freq") {
        println!("{{\"freq_ghz\":{:.2}}}", freq_ghz());
        return;
    }
    for a in &args {
        let f: Vec<&str> = a.split(',').collect();
        let n = |i: usize| f[i].parse::<usize>().unwrap();
        let (tipo, cin, cout, kh, kw, sh, sw) = (f[0], n(1), n(2), n(3), n(4), n(5), n(6));
        let (pt, pl, pb, pr, h, w) = (n(7), n(8), n(9), n(10), n(11), n(12));
        let act = match f[13] {
            "relu" => Activacion::Relu,
            "hswish" => Activacion::HardSwish,
            "hsig" => Activacion::HARD_SIGMOID_ONNX,
            _ => Activacion::Ninguna,
        };
        let con_res = f[14] == "1";
        let g = Geom { cin, cout, kh, kw, sh, sw, pt, pl, pb, pr };
        let cpg = if tipo == "dw" { 1 } else { cin };
        let p = Params {
            pesos: llena_v(cout * cpg * kh * kw, 1),
            sesgo: Some(llena_v(cout, 2)),
            escala: None,
            desplazamiento: None,
            activacion: act,
            residual_antes: false,
        };
        let (oh, ow) = g.salida(h, w).unwrap();
        let res = if con_res { Some(llena(tam_c16(cout, oh, ow), 4)) } else { None };
        let mut y = Buf64::ceros(tam_c16(cout, oh, ow));
        let (ent, bytes_ent, mut ejec): (Buf64, usize, Box<dyn FnMut(&[f32], &mut [f32])>) = if tipo == "dw" {
            let c = Depthwise::nueva(g, p).unwrap();
            let r = res.clone();
            (llena(tam_c16(cin, h, w), 3), tam_c16(cin, h, w), Box::new(move |x, y| c.ejecutar(h, w, x, y, r.as_ref().map(|b| b.como_ref())).unwrap()))
        } else {
            let fmt = if tipo == "tallo" || tipo == "nchw" { Formato::Nchw } else { Formato::Nchwc16 };
            let mut c = ConvDensa::nueva(g, fmt, p).unwrap();
            if let Some(d) = std::env::var("TESELA_BANCO_DIL").ok().and_then(|s| s.parse::<usize>().ok()) {
                c = c.con_dilatacion(d, d).unwrap();
            }
            let hilos: usize = std::env::var("TESELA_BANCO_HILOS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
            if std::env::var("TESELA_BANCO_BF16").is_ok() {
                c = c.con_bf16().unwrap();
            }
            if std::env::var("TESELA_BANCO_INT8").is_ok() {
                let q: Vec<i8> = llena_v(cout * cin, 9).iter().map(|v| (v * 250.0) as i8).collect();
                c = c.con_int8(&q, &vec![0.004f32; cout]).unwrap();
                assert!(c.es_int8(), "la capa no pasó a INT8");
            }
            let r = res.clone();
            let n_ent = c.tam_entrada(h, w);
            (llena(n_ent, 3), n_ent, Box::new(move |x, y| c.ejecutar_par(h, w, x, y, r.as_ref().map(|b| b.como_ref()), hilos).unwrap()))
        };
        // calibra repeticiones por muestra (~25 ms)
        ejec(ent.como_ref(), y.como_mut());
        let t = Instant::now();
        let mut it = 1usize;
        loop {
            for _ in 0..it {
                ejec(ent.como_ref(), y.como_mut());
            }
            if t.elapsed().as_secs_f64() > 0.005 || it > 1 << 20 {
                break;
            }
            it *= 4;
        }
        let ms: f64 = std::env::var("TESELA_BANCO_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(25.0);
        let nm: usize = std::env::var("TESELA_BANCO_MUESTRAS").ok().and_then(|s| s.parse().ok()).unwrap_or(9);
        let por = (ms * 1e-3 / (t.elapsed().as_secs_f64() / (it as f64 * 1.0 + 1.0)).max(1e-9)) as usize;
        let it = por.clamp(1, 1 << 22);
        let mut muestras = Vec::new();
        let mut ghz = Vec::new();
        let situ = std::env::var("TESELA_BANCO_FREQ_SITU").is_ok();
        for _ in 0..nm {
            let t = Instant::now();
            for _ in 0..it {
                ejec(ent.como_ref(), y.como_mut());
            }
            std::hint::black_box(y.como_ref());
            muestras.push(t.elapsed().as_secs_f64() / it as f64);
            if situ {
                ghz.push(sonda_ghz());
            }
        }
        let (g_med, g_min) = if ghz.is_empty() { (0.0, 0.0) } else { (mediana(ghz.clone()), ghz.iter().cloned().fold(f64::MAX, f64::min)) };
        let smin = muestras.iter().cloned().fold(f64::MAX, f64::min);
        let s = mediana(muestras);
        let flop = 2.0 * (oh * ow * cout * cpg * kh * kw) as f64;
        let bytes = 4.0 * (bytes_ent + tam_c16(cout, oh, ow) * (1 + con_res as usize) + cout * cpg * kh * kw) as f64;
        println!(
            "{{\"spec\":\"{a}\",\"ns\":{:.0},\"ns_min\":{:.0},\"gflops\":{:.2},\"gbs\":{:.2},\"flop\":{flop:.0},\"bytes\":{bytes:.0},\"iter\":{it},\"ghz_situ\":{g_med:.3},\"ghz_situ_min\":{g_min:.3}}}",
            s * 1e9,
            smin * 1e9,
            flop / s / 1e9,
            bytes / s / 1e9
        );
    }
    #[cfg(feature = "sonda_tareas")]
    if let Ok(ruta) = std::env::var("TESELA_SONDA_TAREAS") {
        let _ = std::fs::write(ruta, rutinas::sonda_tareas::volcar());
    }
}

/// Sonda de reloj en el propio núcleo, justo tras una ráfaga: 4000 vueltas de 40 sumas dependientes (~30 us, menos del 0.1 % de una muestra).
fn sonda_ghz() -> f64 {
    let mut x: u64 = 0;
    let n = 4000u64;
    let t = Instant::now();
    for _ in 0..n {
        // SAFETY: solo suma registros; 40 sumas dependientes por vuelta.
        unsafe {
            core::arch::asm!(
                "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                inout(reg) x, options(nomem, nostack)
            );
        }
    }
    let dt = t.elapsed().as_secs_f64();
    std::hint::black_box(x);
    n as f64 * 40.0 / dt / 1e9
}

/// Frecuencia efectiva del núcleo: cadena de sumas enteras dependientes (1 ciclo cada una), mejor de 7 tandas.
fn freq_ghz() -> f64 {
    let mut mejor = 0.0f64;
    for _ in 0..7 {
        let mut x: u64 = 0;
        let n = 200_000u64;
        let t = Instant::now();
        for _ in 0..n {
            // SAFETY: solo suma registros; 100 sumas dependientes por vuelta.
            unsafe {
                core::arch::asm!(
                    "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                    "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                    "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                    "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1", "add {0}, 1",
                    inout(reg) x, options(nomem, nostack)
                );
            }
        }
        let dt = t.elapsed().as_secs_f64();
        std::hint::black_box(x);
        mejor = mejor.max(n as f64 * 40.0 / dt / 1e9);
    }
    mejor
}
