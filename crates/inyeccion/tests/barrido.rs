//! Barrido de inyección sobre los modelos reales. Para cada escenario se cuenta cuántas reservas de
//! al menos `INY_UMBRAL_BARRIDO` bytes hace la corrida (N) y se corre N veces en un proceso hijo, fallando cada vez la
//! k-ésima. Un hijo que aborta deja la pila del fallo que lo tumbó: ese es el sitio.
//!
//! `cargo test -p inyeccion --release --features barrido -- --nocapture --test-threads=1 [medir|barrido]`
//! con `TESELA_MODELOS`; `INY_ESCENARIOS=det,rec` acota, `INY_SALIDA=archivo.tsv` guarda la tabla.

mod comun;

use std::collections::BTreeMap;

use inyeccion::{Estado, Plan, correr_hijo};

#[global_allocator]
static ASIGNADOR: inyeccion::Inyector = inyeccion::Inyector;

/// El proceso hijo: prepara desarmado, arma el plan del entorno, corre e informa.
#[test]
fn hijo() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let m = comun::modelos().expect("TESELA_MODELOS");
    let mut corrida = match comun::preparar(&esc, &m) {
        Ok(c) => c,
        Err(err) => {
            inyeccion::informar(Err(format!("preparar: {err}")), Default::default());
            return;
        }
    };
    let plan = Plan::de_entorno().unwrap_or(Plan { umbral: usize::MAX, ..Default::default() });
    let base = inyeccion::reiniciar_pico();
    inyeccion::armar(&plan);
    let r = corrida();
    let cuenta = inyeccion::desarmar();
    if std::env::var("INY_MEDIR").is_ok() {
        let h = inyeccion::histograma();
        let mut linea = String::new();
        for (i, n) in h.iter().enumerate().filter(|(_, n)| **n > 0) {
            linea += &format!(" 2^{i}:{n}");
        }
        eprintln!("@@HIST{linea}");
        eprintln!("@@PICO {}", inyeccion::pico().saturating_sub(base));
    }
    inyeccion::informar(r, cuenta);
}

fn escenarios() -> Vec<String> {
    match std::env::var("INY_ESCENARIOS") {
        Ok(s) if !s.is_empty() => s.split(',').map(str::to_string).collect(),
        _ => comun::ESCENARIOS.iter().map(|s| s.to_string()).collect(),
    }
}

fn umbral() -> usize {
    std::env::var("INY_UMBRAL_BARRIDO").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 16)
}

/// Histograma de tamaños de reserva de cada escenario (sin fallos), para elegir el umbral.
#[test]
fn medir() {
    if inyeccion::escenario_hijo().is_some() || comun::modelos().is_none() {
        return;
    }
    for esc in escenarios() {
        let t = std::time::Instant::now();
        let h = correr_hijo("hijo", &esc, &[("INY_MEDIR", "1".into()), ("INY_UMBRAL", umbral().to_string()), ("INY_K", u64::MAX.to_string())]);
        let err: Vec<&str> = h.cola.lines().filter(|l| l.starts_with("@@HIST") || l.starts_with("@@PICO")).collect();
        eprintln!("{esc}: {:?} {:?} contados(>= umbral)={:?} {:.1}s {}", h.estado, h.resultado, h.contados, t.elapsed().as_secs_f64(), err.join(" | "));
    }
}

#[derive(Default)]
struct Sitio {
    abortos: usize,
    limpios: usize,
    panicos: usize,
    tam_max: usize,
    ejemplo_k: u64,
    marcos: Vec<String>,
    resultado: String,
}

#[test]
fn barrido() {
    if inyeccion::escenario_hijo().is_some() || comun::modelos().is_none() {
        return;
    }
    let u = umbral();
    let mut tabla = String::from("escenario\tsitio\tabortos\tlimpios\tpanicos\ttam_max\tk\tmarcos\tresultado\n");
    let mut total_abortos = 0;
    for esc in escenarios() {
        let t = std::time::Instant::now();
        let base = correr_hijo("hijo", &esc, &[("INY_UMBRAL", u.to_string()), ("INY_K", u64::MAX.to_string()), ("INY_REGISTRAR", "0".into())]);
        let Some(n) = base.contados.filter(|_| base.estado == Estado::Limpio) else {
            eprintln!("{esc}: la corrida sin fallos no terminó limpia: {:?} {:?}\n{}", base.estado, base.resultado, base.cola);
            continue;
        };
        let tope = std::env::var("INY_MAX_K").ok().and_then(|v| v.parse().ok()).unwrap_or(400u64);
        let mut sitios: BTreeMap<String, Sitio> = BTreeMap::new();
        let mut abortos = 0;
        for k in 1..=n.min(tope) {
            let h = correr_hijo("hijo", &esc, &[("INY_UMBRAL", u.to_string()), ("INY_K", k.to_string())]);
            let Some(iny) = h.culpable() else { continue };
            let s = sitios.entry(iny.sitio()).or_default();
            s.tam_max = s.tam_max.max(iny.tam);
            match h.estado {
                Estado::Aborto => {
                    abortos += 1;
                    if s.abortos == 0 {
                        s.ejemplo_k = k;
                        s.marcos = iny.marcos.iter().take(4).cloned().collect();
                    }
                    s.abortos += 1;
                }
                Estado::Limpio => {
                    s.limpios += 1;
                    if s.resultado.is_empty() {
                        s.resultado = h.resultado.clone().unwrap_or_default();
                        if s.marcos.is_empty() {
                            s.marcos = iny.marcos.iter().take(4).cloned().collect();
                            s.ejemplo_k = k;
                        }
                    }
                }
                _ => {
                    s.panicos += 1;
                    s.resultado = format!("{:?}: {}", h.estado, h.cola.replace('\n', " / "));
                }
            }
        }
        eprintln!("== {esc}: N={n} (umbral {u}), {abortos} abortos en {} sitios con aborto, {:.0}s", sitios.values().filter(|s| s.abortos > 0).count(), t.elapsed().as_secs_f64());
        for (nombre, s) in &sitios {
            eprintln!("  [{}a {}l {}p] {nombre} tam<={} k={}", s.abortos, s.limpios, s.panicos, s.tam_max, s.ejemplo_k);
            tabla += &format!("{esc}\t{nombre}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", s.abortos, s.limpios, s.panicos, s.tam_max, s.ejemplo_k, s.marcos.join(" <- "), s.resultado);
        }
        total_abortos += abortos;
    }
    if let Ok(ruta) = std::env::var("INY_SALIDA") {
        std::fs::write(&ruta, tabla).expect("escribir la tabla");
    }
    eprintln!("total de abortos: {total_abortos}");
    if std::env::var("INY_EXIGIR_CERO").is_ok() {
        assert_eq!(total_abortos, 0, "quedan reservas que abortan el proceso");
    }
}

/// ¿Cuenta `TESELA_MAX_MEMORIA` lo que de verdad se reserva?. Para cada modelo del ejecutor general, en
/// un proceso nuevo (la reserva de búferes vacía): el pico real de bytes vivos de la primera corrida (el asignador cuenta
/// todo: activaciones, scratch, empaquetado) contra el menor presupuesto con que la corrida pasa (bisección con
/// `Plan::correr_con`).
#[test]
fn medir_presupuesto() {
    if inyeccion::escenario_hijo().is_some() || comun::modelos().is_none() {
        return;
    }
    for esc in ["layout", "slanet", "uvdoc_plan"] {
        let h = correr_hijo("hijo_presupuesto", esc, &[]);
        let linea: Vec<&str> = h.cola.lines().filter(|l| l.starts_with("@@PRES")).collect();
        eprintln!("{esc}: {:?} {}", h.estado, linea.join(" "));
    }
}

#[test]
fn hijo_presupuesto() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let m = comun::modelos().expect("TESELA_MODELOS");
    let (plan, ent) = comun::plan_ejecutor(&esc, &m).unwrap();
    let ent: Vec<(&str, nucleo::Tensor)> = ent.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let mib = |b: usize| b as f64 / 1048576.0;
    let base = inyeccion::reiniciar_pico();
    plan.correr(&ent, None).unwrap();
    let frio = inyeccion::pico() - base;
    let base = inyeccion::reiniciar_pico();
    plan.correr(&ent, None).unwrap();
    let tibio = inyeccion::pico() - base;
    let pasa = |l: u64| plan.correr_con(&ent, None, &nucleo::presupuesto::Limites { memoria: Some(l), ..Default::default() }).is_ok();
    let (mut lo, mut hi) = (0u64, 1u64 << 34);
    while hi - lo > (1 << 16) {
        let mid = lo + (hi - lo) / 2;
        if pasa(mid) { hi = mid } else { lo = mid }
    }
    eprintln!("@@PRES pico real primera corrida {:.1} MiB, segunda {:.1} MiB; presupuesto mínimo que pasa {:.1} MiB; real/contado {:.2}", mib(frio), mib(tibio), mib(hi as usize), frio as f64 / hi as f64);
}
