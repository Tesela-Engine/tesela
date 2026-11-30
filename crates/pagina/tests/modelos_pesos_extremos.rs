//! la página de punta a punta con modelos cuyos pesos traen valores extremos (NaN, ±Inf, enormes,
//! subnormales, -0, varianzas negativas). Los modelos se arman en memoria desde los reales (det, rec y orientación) y
//! se escriben, junto con un charset sintético del mismo largo, en una carpeta temporal propia que se borra al final.
//! Contrato: sin pánicos, un resultado por página, cajas finitas dentro de la imagen, confianzas en [0, 1] y un JSON
//! sin números no finitos. Se omite si faltan los modelos (`TESELA_MODELOS`).
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use onnx::Message;
use pagina::motor::{Config, Modo, procesar};

const DET: &str = "PP-OCRv6_tiny_det.onnx";
const REC: &str = "latin_PP-OCRv5_rec_mobile.onnx";
const ORI: &str = "ch_PP-LCNet_x0_25_textline_ori.onnx";

#[derive(Clone, Copy, Debug)]
enum Donde {
    /// El último nodo con pesos (el sesgo de la cabeza: el mapa del det, los logits del rec y de la orientación).
    Cabeza,
    /// Todos los pesos reales (los escalares, como el exponente de Pow, son la estructura del patrón y no cambian).
    Todo,
    /// El eps de cada LayerNorm (el Add escalar tras ReduceMean(Pow(..))); solo lo tiene el rec.
    EpsLn,
    /// Las varianzas de BatchNormalization (solo las tiene la orientación; en det y rec no cambia nada).
    Varianzas,
}

#[derive(Clone, Copy, Debug)]
enum Valor {
    Fijo(f32),
    Escala(f32),
    /// NaN en los elementos pares, el valor original en los impares.
    NanAlterno,
}

fn floats(t: &onnx::proto::TensorProto) -> Vec<f32> {
    match &t.raw_data {
        Some(r) if !r.is_empty() => r.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        _ => t.float_data.clone(),
    }
}

fn poner(t: &mut onnx::proto::TensorProto, v: &[f32]) {
    if t.raw_data.as_ref().is_some_and(|r| !r.is_empty()) {
        t.raw_data = Some(v.iter().flat_map(|x| x.to_le_bytes()).collect());
    } else {
        t.float_data = v.to_vec();
    }
}

fn mutar(bytes: &[u8], donde: Donde, valor: Valor) -> Vec<u8> {
    let mut m = onnx::ModelProto::decode(bytes).unwrap();
    let g = m.graph.as_mut().unwrap();
    let nombres: Vec<String> = match donde {
        Donde::Todo => g.initializer.iter().filter(|t| t.data_type() == 1 && floats(t).len() >= 2).map(|t| t.name().to_string()).collect(),
        Donde::EpsLn => {
            let prod = |o: &str| g.node.iter().find(|n| n.output.iter().any(|x| x == o));
            let es_ini = |n: &str| g.initializer.iter().any(|t| t.name() == n && t.data_type() == 1);
            g.node
                .iter()
                .filter(|n| n.op_type() == "Add")
                .filter(|n| {
                    n.input.iter().filter(|i| !es_ini(i)).filter_map(|i| prod(i)).any(|rm| {
                        rm.op_type() == "ReduceMean" && rm.input.first().and_then(|i| prod(i)).is_some_and(|p| p.op_type() == "Pow")
                    })
                })
                .flat_map(|n| n.input.iter().filter(|i| es_ini(i)).cloned())
                .collect()
        }
        Donde::Cabeza => {
            let es_ini = |n: &str| g.initializer.iter().any(|t| t.name() == n && t.data_type() == 1);
            let ultimo = g.node.iter().rev().find(|n| n.input.iter().any(|i| es_ini(i))).unwrap();
            ultimo.input.iter().filter(|i| es_ini(i)).cloned().collect()
        }
        Donde::Varianzas => g.node.iter().filter(|n| n.op_type() == "BatchNormalization").filter_map(|n| n.input.get(4).cloned()).collect(),
    };
    for t in g.initializer.iter_mut().filter(|t| t.data_type() == 1 && nombres.iter().any(|n| n == t.name())) {
        let v: Vec<f32> = floats(t)
            .iter()
            .enumerate()
            .map(|(i, &x)| match valor {
                Valor::Fijo(c) => c,
                Valor::Escala(e) => x * e,
                Valor::NanAlterno => if i % 2 == 0 { f32::NAN } else { x },
            })
            .collect();
        poner(t, &v);
    }
    m.encode_to_vec()
}

/// Carpeta temporal con los tres modelos mutados y un charset sintético del largo del real (solo 'x': el texto que
/// salga no puede formar `NaN` ni `inf` y confundir al validador del JSON).
struct Carpeta(PathBuf);
impl Drop for Carpeta {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn carpeta(base: &Path, nombre: &str, det: (Donde, Valor), rec: (Donde, Valor), ori: (Donde, Valor)) -> Carpeta {
    let d = std::env::temp_dir().join(format!("modelos_extremos_{}_{nombre}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let c = Carpeta(d.clone());
    for (archivo, (donde, valor)) in [(DET, det), (REC, rec), (ORI, ori)] {
        let b = std::fs::read(base.join(archivo)).unwrap();
        std::fs::write(d.join(archivo), mutar(&b, donde, valor)).unwrap();
    }
    let n = std::fs::read_to_string(base.join("rec_latin_charset.txt")).unwrap().replace("\r\n", "\n").trim_end_matches('\n').split('\n').count();
    std::fs::write(d.join("rec_latin_charset.txt"), "x\n".repeat(n)).unwrap();
    c
}

/// Números del JSON: fuera de las cadenas, cada símbolo que no sea true/false/null tiene que ser un real finito.
fn json_finito(s: &str) -> Result<(), String> {
    let (mut en_cadena, mut escape, mut simbolo) = (false, false, String::new());
    for ch in s.chars().chain(std::iter::once(' ')) {
        if en_cadena {
            match (escape, ch) {
                (true, _) => escape = false,
                (false, '\\') => escape = true,
                (false, '"') => en_cadena = false,
                _ => {}
            }
            continue;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '+') {
            simbolo.push(ch);
            continue;
        }
        if !simbolo.is_empty() && !matches!(simbolo.as_str(), "true" | "false" | "null") {
            match simbolo.parse::<f64>() {
                Ok(v) if v.is_finite() => {}
                _ => return Err(format!("número no finito o inválido en el JSON: {simbolo}")),
            }
        }
        simbolo.clear();
        en_cadena = ch == '"';
    }
    Ok(())
}

#[test]
fn el_validador_del_json_rechaza_no_finitos() {
    assert!(json_finito("{\"a\":[1.00,-2.5e3],\"t\":\"NaN inf\",\"b\":true}").is_ok());
    assert!(json_finito("{\"a\":NaN}").is_err());
    assert!(json_finito("{\"a\":inf}").is_err());
    assert!(json_finito("{\"a\":-inf}").is_err());
}

#[test]
fn modelos_con_valores_extremos_no_rompen_la_pagina() {
    let Ok(base) = entorno::var("MODELOS") else {
        eprintln!("TESELA_MODELOS sin definir: prueba omitida");
        return;
    };
    let base = PathBuf::from(base);
    if !base.join(DET).exists() || !base.join(REC).exists() || !base.join(ORI).exists() {
        eprintln!("faltan modelos: prueba omitida");
        return;
    }
    use Donde::*;
    use Valor::*;
    let nan = Fijo(f32::NAN);
    let (inf, minf) = (Fijo(f32::INFINITY), Fijo(f32::NEG_INFINITY));
    // (nombre, det, rec, orientación)
    let escenarios: Vec<(&str, (Donde, Valor), (Donde, Valor), (Donde, Valor))> = vec![
        ("cabeza_nan", (Cabeza, nan), (Cabeza, nan), (Cabeza, nan)),
        ("cabeza_inf", (Cabeza, inf), (Cabeza, inf), (Cabeza, inf)),
        ("cabeza_menos_inf", (Cabeza, minf), (Cabeza, minf), (Cabeza, minf)),
        // mapa entero en 1 (una caja de página) y logits con NaN en la mitad de las clases
        ("det_lleno_rec_nan_alterno", (Cabeza, inf), (Cabeza, NanAlterno), (Cabeza, NanAlterno)),
        ("det_lleno_rec_inf", (Cabeza, inf), (Cabeza, inf), (Cabeza, minf)),
        ("todo_nan", (Todo, nan), (Todo, nan), (Todo, nan)),
        ("todo_enorme", (Todo, Escala(1e30)), (Todo, Escala(1e30)), (Todo, Escala(1e30))),
        ("todo_menos_cero", (Todo, Fijo(-0.0)), (Todo, Fijo(-0.0)), (Todo, Fijo(-0.0))),
        ("todo_subnormal", (Todo, Escala(1e-39)), (Todo, Escala(1e-39)), (Todo, Escala(1e-39))),
        ("varianzas_negativas", (Varianzas, Fijo(-1.0)), (Varianzas, Fijo(-1.0)), (Varianzas, Fijo(-1.0))),
        // un solo escalar por LayerNorm vuelve NaN toda la salida del rec
        ("eps_ln_nan", (Cabeza, Escala(1.0)), (EpsLn, nan), (Cabeza, Escala(1.0))),
        ("eps_ln_negativo", (Cabeza, Escala(1.0)), (EpsLn, Fijo(-1.0)), (Cabeza, Escala(1.0))),
    ];
    let img = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/texto.png").to_string_lossy().into_owned();
    let mut fallas = Vec::new();
    for ((nombre, det, rec, ori), precision) in escenarios.iter().flat_map(|e| [(*e, rapido::Precision::F32), (*e, rapido::Precision::Bf16)]) {
        let nombre = format!("{nombre}/{precision:?}");
        let c = carpeta(&base, &nombre.replace('/', "_"), det, rec, ori);
        let mut cfg = Config::nueva(c.0.clone());
        cfg.trabajadores = 2;
        cfg.ori = Modo::Completo;
        cfg.cache = None;
        cfg.precision = precision;
        let (tx, rx) = mpsc::channel();
        let (cfg2, img2) = (cfg.clone(), img.clone());
        let t = Instant::now();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| procesar(&cfg2, &[img2.clone(), img2])));
            let _ = tx.send(r);
        });
        let r = match rx.recv_timeout(Duration::from_secs(300)) {
            Err(_) => {
                fallas.push(format!("{nombre}: se colgó (más de 300 s)"));
                continue;
            }
            Ok(Err(_)) => {
                fallas.push(format!("{nombre}: pánico"));
                continue;
            }
            Ok(Ok(r)) => r,
        };
        let s = t.elapsed().as_secs_f64();
        let r = match r {
            Err(e) => {
                eprintln!("{nombre}: error de la corrida ({e}) en {s:.1} s");
                continue;
            }
            Ok(r) => r,
        };
        if r.paginas.len() != 2 {
            fallas.push(format!("{nombre}: {} resultados para 2 páginas", r.paginas.len()));
        }
        for p in &r.paginas {
            for l in &p.lineas {
                let dentro = l.caja.iter().all(|q| q[0].is_finite() && q[1].is_finite() && q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= p.ancho as f32 && q[1] <= p.alto as f32);
                if !dentro {
                    fallas.push(format!("{nombre}: caja fuera de la imagen o no finita {:?}", l.caja));
                }
                if !(0.0..=1.0).contains(&l.confianza) {
                    fallas.push(format!("{nombre}: confianza {} fuera de [0, 1] (texto {:?})", l.confianza, l.texto));
                }
            }
        }
        if let Err(e) = json_finito(&pagina::cli::a_json(&cfg, &r)) {
            fallas.push(format!("{nombre}: {e}"));
        }
        let lineas: Vec<usize> = r.paginas.iter().map(|p| p.lineas.len()).collect();
        let errores: Vec<&str> = r.paginas.iter().filter_map(|p| p.error.as_deref()).collect();
        let muestra: Vec<String> = r.paginas[0].lineas.iter().take(2).map(|l| format!("{:?} {:.3}", l.texto.chars().take(12).collect::<String>(), l.confianza)).collect();
        eprintln!("{nombre}: {s:.1} s, líneas {lineas:?}, errores {errores:?}, muestra {muestra:?}");
    }
    assert!(fallas.is_empty(), "{} fallas:\n{}", fallas.len(), fallas.join("\n"));
}
