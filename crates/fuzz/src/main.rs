//! Fuzzer de mutación en proceso de las fronteras de entrada de Tesela, sobre Rust estable.
//!
//!   fuzz-motor <objetivo|todos> [--iter N] [--semilla S] [--seg-entrada T] [--tope-mb M] [--salida DIR]
//!   fuzz-motor <objetivo> --repetir ARCHIVO...   (vuelve a pasar entradas guardadas: regresión de hallazgos)
//!   fuzz-motor ataques                            (protobufs de amplificación hechos a mano)
//!   --desde N: mutar sin correr las iteraciones < N (para llegar a una que aborta el proceso); --volcar: antes de
//!   correr cada iteración, escribir su número y su entrada en `<salida>/<objetivo>-en_curso.bin` (lo que queda tras un
//!   aborto es la entrada culpable).
//!
//! Por objetivo: semillas válidas, mutaciones con semilla fija (reproducible: la iteración `i` es siempre la misma),
//! `catch_unwind` alrededor de cada entrada, pico de memoria por entrada (asignador contador) contra un presupuesto,
//! tiempo por entrada con un perro guardián que corta el proceso si una entrada se cuelga, y un tope duro de memoria
//! (por encima, la reserva falla: si el código no usa `try_reserve`, el proceso aborta y eso es un hallazgo).
//! Los hallazgos se guardan en `--salida` con la iteración y el mensaje.
#![deny(unsafe_code)]

mod asignador;
mod ataques;
mod mutar;
#[allow(dead_code)]
#[path = "../../cli/src/npy.rs"]
mod npy_cli;
mod objetivos;
mod pagina_e2e;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[global_allocator]
static ASIGNADOR: asignador::Contador = asignador::Contador;

static PANICO: Mutex<Option<String>> = Mutex::new(None);
static INICIO_MS: AtomicU64 = AtomicU64::new(0);
static EN_CURSO: Mutex<(String, u64, Vec<u8>)> = Mutex::new((String::new(), 0, Vec::new()));

fn ahora_ms() -> u64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

pub struct Informe {
    pub iteraciones: u64,
    pub aceptadas: u64,
    pub rechazadas: u64,
    pub panicos: BTreeMap<String, (u64, u64)>,
    pub pico_max: usize,
    pub pico_iter: u64,
    pub amplif_max: f64,
    pub sobre_presupuesto: u64,
    pub negadas: u64,
    pub t_max: f64,
    pub t_total: f64,
    pub lentas: u64,
}

/// Lo que un objetivo sabe hacer: semillas, mutar, correr una entrada y su presupuesto de memoria.
pub trait Objetivo {
    fn nombre(&self) -> &'static str;
    fn semillas(&self) -> Vec<Vec<u8>>;
    fn mutar(&self, az: &mut mutar::Azar, semillas: &[Vec<u8>]) -> Vec<u8> {
        let mut v = semillas[az.hasta(semillas.len())].clone();
        mutar::bytes(az, &mut v, semillas, 1 << 26);
        v
    }
    /// `Ok(true)` si la entrada se aceptó, `Ok(false)` si se rechazó con error limpio.
    fn correr(&self, entrada: &[u8]) -> Result<bool, String>;
    /// Bytes que puede reservar una entrada de `largo` bytes sin que sea un hallazgo.
    fn presupuesto(&self, largo: usize) -> usize;
}

fn correr_objetivo(obj: &dyn Objetivo, iter: u64, semilla: u64, salida: &std::path::Path, lento: f64, desde: u64, volcar: bool) -> Informe {
    let semillas = obj.semillas();
    let mut inf = Informe {
        iteraciones: 0,
        aceptadas: 0,
        rechazadas: 0,
        panicos: BTreeMap::new(),
        pico_max: 0,
        pico_iter: 0,
        amplif_max: 0.0,
        sobre_presupuesto: 0,
        negadas: 0,
        t_max: 0.0,
        t_total: 0.0,
        lentas: 0,
    };
    if semillas.is_empty() {
        eprintln!("{}: sin semillas (faltan modelos), se omite", obj.nombre());
        return inf;
    }
    let mut az = mutar::Azar::nuevo(semilla ^ obj.nombre().bytes().fold(0u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64)));
    for i in 0..iter {
        // las primeras entradas son las semillas sin mutar
        let entrada = if (i as usize) < semillas.len() { semillas[i as usize].clone() } else { obj.mutar(&mut az, &semillas) };
        if i < desde {
            continue;
        }
        if volcar {
            let _ = std::fs::create_dir_all(salida);
            let _ = std::fs::write(salida.join(format!("{}-en_curso.bin", obj.nombre())), &entrada);
            let _ = std::fs::write(salida.join(format!("{}-en_curso.txt", obj.nombre())), i.to_string());
        }
        if let Ok(mut g) = EN_CURSO.lock() {
            g.0 = obj.nombre().to_string();
            g.1 = i;
            g.2.clear();
            g.2.extend_from_slice(&entrada);
        }
        let base = asignador::reiniciar_pico();
        let t = Instant::now();
        INICIO_MS.store(ahora_ms(), Relaxed);
        let r = catch_unwind(AssertUnwindSafe(|| obj.correr(&entrada)));
        INICIO_MS.store(0, Relaxed);
        let dt = t.elapsed().as_secs_f64();
        let pico = asignador::pico().saturating_sub(base);
        inf.iteraciones += 1;
        inf.t_total += dt;
        inf.t_max = inf.t_max.max(dt);
        if asignador::negado() {
            inf.negadas += 1;
        }
        if pico > inf.pico_max {
            inf.pico_max = pico;
            inf.pico_iter = i;
        }
        inf.amplif_max = inf.amplif_max.max(pico as f64 / entrada.len().max(1) as f64);
        if dt > lento {
            inf.lentas += 1;
            guardar(salida, obj.nombre(), "lento", i, &entrada, &format!("{dt:.3} s"));
        }
        if pico > obj.presupuesto(entrada.len()) {
            inf.sobre_presupuesto += 1;
            guardar(salida, obj.nombre(), "memoria", i, &entrada, &format!("pico {pico} B con entrada de {} B", entrada.len()));
        }
        match r {
            Ok(Ok(true)) => inf.aceptadas += 1,
            Ok(Ok(false)) => inf.rechazadas += 1,
            Ok(Err(m)) => {
                // el objetivo detectó una violación de contrato (no un error de entrada)
                let e = inf.panicos.entry(format!("contrato: {m}")).or_insert((0, i));
                e.0 += 1;
                if e.0 == 1 {
                    guardar(salida, obj.nombre(), "contrato", i, &entrada, &m);
                }
            }
            Err(_) => {
                let m = PANICO.lock().ok().and_then(|mut g| g.take()).unwrap_or_else(|| "pánico sin mensaje".into());
                let e = inf.panicos.entry(m.clone()).or_insert((0, i));
                e.0 += 1;
                if e.0 == 1 {
                    guardar(salida, obj.nombre(), "panico", i, &entrada, &m);
                }
            }
        }
    }
    inf
}

fn guardar(dir: &std::path::Path, obj: &str, tipo: &str, i: u64, entrada: &[u8], msj: &str) {
    let _ = std::fs::create_dir_all(dir);
    let base = dir.join(format!("{obj}-{tipo}-{i}"));
    let _ = std::fs::write(base.with_extension("bin"), entrada);
    let _ = std::fs::write(base.with_extension("txt"), msj);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str, d: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| d.to_string());
    let que = args.get(1).cloned().unwrap_or_else(|| "todos".into());
    let iter: u64 = opt("--iter", "2000").parse().unwrap_or(2000);
    let semilla: u64 = opt("--semilla", "20261102").parse().unwrap_or(20261102);
    let seg: u64 = opt("--seg-entrada", "60").parse().unwrap_or(60);
    let tope_mb: usize = opt("--tope-mb", "6144").parse().unwrap_or(6144);
    let salida = PathBuf::from(opt("--salida", &std::env::temp_dir().join("tesela_fuzz").join("hallazgos").to_string_lossy()));
    let lento: f64 = opt("--lento", "1.0").parse().unwrap_or(1.0);
    let desde: u64 = opt("--desde", "0").parse().unwrap_or(0);
    let volcar = args.iter().any(|a| a == "--volcar");
    asignador::fijar_tope(tope_mb << 20);

    std::panic::set_hook(Box::new(|info| {
        let lugar = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        let msj = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_default();
        let corto: String = msj.chars().take(160).collect();
        if let Ok(mut g) = PANICO.lock() {
            *g = Some(format!("{lugar}: {corto}"));
        }
    }));

    let dir_guardia = salida.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let ini = INICIO_MS.load(Relaxed);
            if ini != 0 && ahora_ms().saturating_sub(ini) > seg * 1000 {
                if let Ok(g) = EN_CURSO.lock() {
                    guardar(&dir_guardia, &g.0, "tiempo", g.1, &g.2, &format!("más de {seg} s"));
                    eprintln!("TIEMPO: {} iteración {} pasó de {seg} s; entrada guardada", g.0, g.1);
                }
                std::process::exit(3);
            }
        }
    });

    if que == "ataques" {
        ataques::correr();
        return;
    }
    let todos = objetivos::todos();
    if let Some(p) = args.iter().position(|a| a == "--repetir") {
        let Some(o) = todos.iter().find(|o| o.nombre() == que) else {
            eprintln!("--repetir exige un solo objetivo");
            std::process::exit(2);
        };
        let mut malos = 0;
        for ruta in &args[p + 1..] {
            let Ok(entrada) = std::fs::read(ruta) else {
                eprintln!("no se pudo leer {ruta}");
                std::process::exit(2);
            };
            *PANICO.lock().unwrap_or_else(|e| e.into_inner()) = None;
            asignador::reiniciar_pico();
            let t = Instant::now();
            let r = catch_unwind(AssertUnwindSafe(|| o.correr(&entrada)));
            let pico = asignador::pico() as f64 / (1 << 20) as f64;
            let que_fue = match r {
                Ok(Ok(a)) => format!("ok ({})", if a { "aceptada" } else { "rechazada" }),
                Ok(Err(c)) => {
                    malos += 1;
                    format!("CONTRATO: {c}")
                }
                Err(_) => {
                    malos += 1;
                    format!("PÁNICO: {}", PANICO.lock().map(|g| g.clone().unwrap_or_default()).unwrap_or_default())
                }
            };
            println!("{ruta}: {que_fue}  pico {pico:.1} MiB  {:.3} s", t.elapsed().as_secs_f64());
        }
        std::process::exit(if malos == 0 { 0 } else { 1 });
    }
    let elegidos: Vec<&Box<dyn Objetivo>> = todos.iter().filter(|o| que == "todos" || que.split(',').any(|q| q == o.nombre())).collect();
    if elegidos.is_empty() {
        eprintln!("objetivos: {}", todos.iter().map(|o| o.nombre()).collect::<Vec<_>>().join(", "));
        std::process::exit(2);
    }
    for o in elegidos {
        let t = Instant::now();
        let inf = correr_objetivo(o.as_ref(), iter, semilla, &salida, lento, desde, volcar);
        println!(
            "{:<16} iter {:>6}  aceptadas {:>6}  rechazadas {:>6}  pánicos {:>3} ({} distintos)  pico {:>8.1} MiB (iter {})  amplif {:>7.1}x  sobre-presupuesto {}  negadas {}  lentas {}  t_max {:.3} s  t_medio {:.4} s  total {:.0} s",
            o.nombre(),
            inf.iteraciones,
            inf.aceptadas,
            inf.rechazadas,
            inf.panicos.values().map(|v| v.0).sum::<u64>(),
            inf.panicos.len(),
            inf.pico_max as f64 / (1 << 20) as f64,
            inf.pico_iter,
            inf.amplif_max,
            inf.sobre_presupuesto,
            inf.negadas,
            inf.lentas,
            inf.t_max,
            inf.t_total / inf.iteraciones.max(1) as f64,
            t.elapsed().as_secs_f64()
        );
        for (m, (n, i)) in &inf.panicos {
            println!("    {n:>5}x (primera en iter {i}) {m}");
        }
    }
}
