//! lo contado contra lo real. `TESELA_MAX_MEMORIA` vale como tope solo si cuenta lo que de verdad se
//! reserva. Aquí: el banco que mide, por operación y por modelo real del OCR, el pico del montón contra el pico de lo
//! contado (con la atribución de la diferencia a su sitio), y la prueba de los modelos hostiles: con un tope M, el pico
//! del montón de una corrida no pasa de 1.25 × M (más una holgura fija chica), pase la corrida o no.
use std::time::Instant;

#[path = "../plazo_todas_las_operaciones/casos.rs"]
#[allow(dead_code)]
mod casos;
#[path = "../plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;
mod hostiles;
mod sitios;

use ejecutor::Plan;
use nucleo::Tensor;
use nucleo::presupuesto::{self, Limites};

#[global_allocator]
static ASIGNADOR: sitios::Rastreador = sitios::Rastreador;

const MIB: f64 = 1048576.0;

/// Una corrida medida: pico del montón sobre lo vivo al empezar, pico de lo contado, error y, si se rastreó, la
/// memoria del pico por sitio (sobre la que ya tenía cada sitio al empezar).
pub struct Medida {
    pub real: usize,
    pub contado: u64,
    pub error: Option<String>,
    pub seg: f64,
    pub sitios: Vec<(String, usize)>,
}

pub fn medir(plan: &Plan, ents: &[(String, Tensor)], lim: &Limites) -> Medida {
    let ents: Vec<(&str, Tensor)> = ents.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let base = sitios::reiniciar_pico();
    let antes: std::collections::HashMap<String, usize> = sitios::foto().into_iter().collect();
    let t = Instant::now();
    let r = plan.correr_con(&ents, None, lim);
    let seg = t.elapsed().as_secs_f64();
    let real = sitios::PICO.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(base);
    let contado = presupuesto::pico();
    let error = r.err().map(|e| e.to_string());
    let mut s: Vec<(String, usize)> = sitios::foto()
        .into_iter()
        .map(|(n, b)| {
            let a = antes.get(&n).copied().unwrap_or(0);
            (n, b.saturating_sub(a))
        })
        .filter(|x| x.1 > 0)
        .collect();
    s.sort_by(|a, b| b.1.cmp(&a.1));
    Medida { real, contado, error, seg, sitios: s }
}

fn sitios_txt(m: &Medida, n: usize) -> String {
    m.sitios.iter().take(n).map(|(s, b)| format!("{} {:.0}", s, *b as f64 / MIB)).collect::<Vec<_>>().join("; ")
}

/// El banco por operación: `cargo test --release -p ejecutor --test presupuesto_contra_monton_real banco_ops -- --ignored --nocapture`
/// (bajo el candado y con_tope; `TESELA_PRESUPUESTO_FILTRO` filtra por nombre; `TESELA_PRESUPUESTO_SITIOS=1` atribuye la diferencia a su sitio).
#[test]
#[ignore]
fn banco_ops() {
    let filtro = std::env::var("TESELA_PRESUPUESTO_FILTRO").ok();
    sitios::rastrear(std::env::var("TESELA_PRESUPUESTO_SITIOS").is_ok());
    println!("| caso | ruta | real (MiB) | contado (MiB) | real/contado | real - contado (MiB) | s | sitios del pico (MiB) |");
    println!("|---|---|---:|---:|---:|---:|---:|---|");
    for hacer in casos::casos() {
        let c = hacer();
        if filtro.as_deref().is_some_and(|q| !c.nombre.contains(q)) {
            continue;
        }
        for rapida in [false, true] {
            let ruta = if rapida { "rápida" } else { "ref" };
            let plan = match comun::compilar(&c.bytes, rapida, 8) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let m = medir(&plan, &c.ents, &Limites { plazo: Some(std::time::Duration::from_secs(20)), ..Default::default() });
            println!(
                "| {} | {ruta} | {:.1} | {:.1} | {:.2} | {:.1} | {:.2}{} | {} |",
                c.nombre,
                m.real as f64 / MIB,
                m.contado as f64 / MIB,
                m.real as f64 / (m.contado.max(1) as f64),
                (m.real as f64 - m.contado as f64) / MIB,
                m.seg,
                m.error.as_deref().map(|e| format!(" ({})", e.chars().take(50).collect::<String>())).unwrap_or_default(),
                sitios_txt(&m, 3)
            );
        }
    }
}

/// Un modelo real del OCR por el ejecutor general. `TESELA_PRESUPUESTO_MODELO=<archivo.onnx>:<alto>x<ancho>` (`TESELA_PRESUPUESTO_HILOS`, 8 por
/// defecto); primera y segunda corrida en el mismo proceso. `cargo test --release -p ejecutor --test presupuesto_contra_monton_real
/// banco_modelo -- --ignored --nocapture` con `TESELA_MODELOS`.
#[test]
#[ignore]
fn banco_modelo() {
    let Ok(spec) = std::env::var("TESELA_PRESUPUESTO_MODELO") else { return };
    let dir = std::path::PathBuf::from(entorno::var("MODELOS").expect("TESELA_MODELOS"));
    let (archivo, forma) = spec.split_once(':').expect("archivo:altoxancho");
    let (h, w) = forma.split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())).unwrap();
    let hilos: usize = std::env::var("TESELA_PRESUPUESTO_HILOS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    sitios::rastrear(std::env::var("TESELA_PRESUPUESTO_SITIOS").is_ok());
    let antes_carga = sitios::VIVOS.load(std::sync::atomic::Ordering::Relaxed);
    let modelo = onnx::cargar_archivo(&dir.join(archivo), &onnx::Limites::default()).unwrap();
    let plan = Plan::desde_modelo_rapido(&modelo, &ops_ref::Registro::referencia(), hilos).unwrap();
    drop(modelo);
    let cargado = sitios::VIVOS.load(std::sync::atomic::Ordering::Relaxed) - antes_carga;
    let n = 3 * h * w;
    let x: Vec<f32> = (0..n).map(|i| ((i as u64).wrapping_mul(2654435761) % 1000) as f32 / 1000.0).collect();
    let img = Tensor::desde_f32(&[1, 3, h, w], &x).unwrap();
    let dos = Tensor::desde_f32(&[1, 2], &[h as f32, w as f32]).unwrap();
    let uno = Tensor::desde_f32(&[1, 2], &[1.0, 1.0]).unwrap();
    let ents: Vec<(String, Tensor)> = plan
        .nombres_entradas()
        .iter()
        .map(|n| (n.to_string(), if *n == "scale_factor" { uno.clone() } else if n.contains("shape") { dos.clone() } else { img.clone() }))
        .collect();
    // `TESELA_PRESUPUESTO_TOPE_MIB`: la corrida con ese tope (el menor que pasa es el pico contado), para ver real <= 1.25 × tope + base.
    let lim = Limites { memoria: std::env::var("TESELA_PRESUPUESTO_TOPE_MIB").ok().and_then(|v| v.parse::<f64>().ok()).map(|m| (m * MIB) as u64), ..Default::default() };
    let m1 = medir(&plan, &ents, &lim);
    let r1 = (nucleo::bytes_reserva_tensores(), rutinas::estado_reserva().1);
    let m2 = medir(&plan, &ents, &lim);
    println!(
        "| {archivo} {h}x{w} | {:.1} | {:.1} | {:.1} | {:.2} | {:.1} | {:.1} | {:.2} | {:.1} / {:.1} | {}",
        cargado as f64 / MIB,
        m1.real as f64 / MIB,
        m1.contado as f64 / MIB,
        m1.real as f64 / m1.contado.max(1) as f64,
        m2.real as f64 / MIB,
        m2.contado as f64 / MIB,
        m2.real as f64 / m2.contado.max(1) as f64,
        r1.0 as f64 / MIB,
        r1.1 as f64 / MIB,
        m1.error.or(m2.error).unwrap_or_default()
    );
    for (s, b) in m1.sitios.iter().take(12) {
        println!("@@SITIO {archivo} | {s} | {:.1}", *b as f64 / MIB);
    }
}

/// La meta: con un tope M, ninguna de las corridas hostiles pasa de 1.25 × M de pico (más la holgura fija de
/// lo chico: formas, listas de nodos, hilos), termine bien o con «presupuesto de memoria agotado».
#[test]
fn hostiles_no_pasan_de_1_25_veces_el_tope() {
    let tope: u64 = 64 << 20;
    let holgura: usize = 4 << 20;
    let solo = std::env::var("TESELA_PRESUPUESTO_HOSTIL").ok();
    let mut fallos = Vec::new();
    for h in hostiles::casos() {
        if solo.as_deref().is_some_and(|q| !h.nombre.contains(q)) {
            continue;
        }
        let plan = match comun::compilar(&h.bytes, h.rapida, 8) {
            Ok(p) => p,
            Err(e) => panic!("{}: no compila: {e}", h.nombre),
        };
        let m = medir(&plan, &h.ents, &Limites { memoria: Some(tope), ..Default::default() });
        let cota = (tope as f64 * 1.25) as usize + holgura;
        eprintln!(
            "{}: pico {:.1} MiB, contado {:.1} MiB, cota {:.1} MiB, {}",
            h.nombre,
            m.real as f64 / MIB,
            m.contado as f64 / MIB,
            cota as f64 / MIB,
            m.error.as_deref().unwrap_or("terminó")
        );
        if m.real > cota {
            fallos.push(format!("{} ({:.0} MiB)", h.nombre, m.real as f64 / MIB));
        }
    }
    assert!(fallos.is_empty(), "pasan de 1.25 × el tope: {fallos:?}");
}
