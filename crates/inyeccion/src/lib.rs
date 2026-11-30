//! Banco de inyección de fallos de reserva.
//!
//! Una reserva que falla con `Vec` infalible llama a `handle_alloc_error` y ABORTA el proceso; con `try_reserve` es un
//! error que la llamada devuelve. Este crate da las dos piezas para encontrar las primeras:
//!
//! - [`Inyector`], un asignador global de prueba (lo declara cada binario de pruebas que lo quiera con
//!   `#[global_allocator]`; nunca un binario de producción). Apagado, delega en `System` y solo cuenta bytes vivos.
//!   Armado con un [`Plan`], hace fallar la k-ésima reserva de al menos `umbral` bytes (o todas, o al azar) y, si se
//!   pide, escribe en stderr la pila de cada fallo inyectado.
//! - [`correr_hijo`], que vuelve a lanzar el binario de pruebas en un proceso hijo con un plan en el entorno, y dice si
//!   el hijo terminó limpio (la reserva fallida fue un error) o abortó, con la pila del fallo que lo tumbó.
#![deny(unsafe_code)]

mod asignador;

pub use asignador::{Cuenta, Inyector, Plan, armar, desarmar, histograma, pico, reiniciar_pico, vivos};

use std::process::Command;

/// Prefijos de los crates del motor: el «sitio» de una reserva es el primer marco de la pila que cae en uno de ellos.
const CRATES: &[&str] = &[
    "det::", "rapido::", "ejecutor::", "nucleo::", "ops_ref::", "ops_f64::", "pagina::", "ocr::", "pre::", "rutinas::", "onnx::", "ir::",
    "franjas::", "c1::",
];

/// Cómo terminó un proceso hijo.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Estado {
    /// Código 0: la prueba hija terminó (con la reserva fallida convertida en error, o sin inyección).
    Limpio,
    /// «memory allocation of N bytes failed»: `handle_alloc_error` abortó el proceso.
    Aborto,
    /// Un pánico no atrapado (código 101 del arnés de pruebas).
    Panico,
    /// Cualquier otro final, con su código.
    Otro(i32),
}

/// Un fallo inyectado en el hijo: tamaño pedido y los marcos de la pila que caen en crates del motor.
#[derive(Clone, Debug)]
pub struct Inyeccion {
    pub tam: usize,
    pub marcos: Vec<String>,
}

impl Inyeccion {
    /// El sitio: el primer marco del motor (nombre y `archivo:línea`), sin los ayudantes genéricos de reserva.
    pub fn sitio(&self) -> String {
        self.marcos.first().cloned().unwrap_or_else(|| "(sin marcos del motor)".to_string())
    }
}

#[derive(Clone, Debug)]
pub struct Hijo {
    pub estado: Estado,
    /// Lo que la prueba hija informó con [`informar`] (`ok …` o `err …`), si llegó a informar.
    pub resultado: Option<String>,
    /// Reservas de al menos el umbral vistas con el plan armado (si el hijo llegó a informarlo).
    pub contados: Option<u64>,
    pub inyecciones: Vec<Inyeccion>,
    /// Las últimas líneas de stderr (para el diagnóstico de los finales raros).
    pub cola: String,
}

impl Hijo {
    /// La inyección que tumbó al hijo: la última registrada.
    pub fn culpable(&self) -> Option<&Inyeccion> {
        self.inyecciones.last()
    }
}

/// Variable que marca a un proceso como hijo del banco: sin ella, las pruebas hijas vuelven sin hacer nada.
pub const VAR_HIJO: &str = "INY_HIJO";

/// `Some(escenario)` si este proceso es un hijo del banco.
pub fn escenario_hijo() -> Option<String> {
    std::env::var(VAR_HIJO).ok().filter(|s| !s.is_empty())
}

/// Lo que la prueba hija escribe al final (el padre lo lee de stderr). `contados` sale del plan armado.
pub fn informar(resultado: Result<String, String>, cuenta: Cuenta) {
    use std::io::Write;
    let linea = match resultado {
        Ok(s) => format!("ok {s}"),
        Err(e) => format!("err {}", e.replace('\n', " ")),
    };
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "@@RES {linea}");
    let _ = writeln!(err, "@@CONT {} {}", cuenta.contados, cuenta.inyectados);
    let _ = err.flush();
}

/// Vuelve a lanzar este binario de pruebas corriendo solo `prueba`, con `INY_HIJO=escenario` y las variables dadas
/// (el plan: `INY_UMBRAL`, `INY_K`, `INY_AZAR_PPM`, `INY_SEMILLA`, `INY_REGISTRAR`), y analiza su final.
pub fn correr_hijo(prueba: &str, escenario: &str, vars: &[(&str, String)]) -> Hijo {
    let exe = std::env::current_exe().expect("ruta del binario de pruebas");
    let mut c = Command::new(exe);
    c.args([prueba, "--exact", "--nocapture", "--test-threads=1"]).env(VAR_HIJO, escenario).env("RUST_BACKTRACE", "0");
    for (k, v) in vars {
        c.env(k, v);
    }
    let salida = c.output().expect("lanzar el proceso hijo");
    let err = String::from_utf8_lossy(&salida.stderr).into_owned();
    analizar(salida.status.code(), &err)
}

/// Analiza el final y el stderr de un hijo (separado de `correr_hijo` para probarlo sin procesos).
pub fn analizar(codigo: Option<i32>, err: &str) -> Hijo {
    let mut inyecciones = Vec::new();
    let mut resultado = None;
    let mut contados = None;
    let mut actual: Option<Inyeccion> = None;
    let mut nombre_previo: Option<String> = None;
    for linea in err.lines() {
        if let Some(r) = linea.strip_prefix("@@INY ") {
            let tam = r.split_whitespace().find_map(|p| p.strip_prefix("tam=")).and_then(|t| t.parse().ok()).unwrap_or(0);
            actual = Some(Inyeccion { tam, marcos: Vec::new() });
            nombre_previo = None;
        } else if linea.starts_with("@@FIN") {
            if let Some(i) = actual.take() {
                inyecciones.push(i);
            }
        } else if let Some(r) = linea.strip_prefix("@@RES ") {
            resultado = Some(r.to_string());
        } else if let Some(r) = linea.strip_prefix("@@CONT ") {
            contados = r.split_whitespace().next().and_then(|t| t.parse().ok());
        } else if let Some(i) = actual.as_mut() {
            let t = linea.trim();
            if let Some(lugar) = t.strip_prefix("at ") {
                if let Some(n) = nombre_previo.take() {
                    let corto = lugar.rsplit(['\\', '/']).next().unwrap_or(lugar);
                    i.marcos.push(format!("{n} ({corto})"));
                }
            } else if let Some((_, nombre)) = t.split_once(": ") {
                let nombre = nombre.trim_start_matches('<');
                nombre_previo = CRATES.iter().any(|c| nombre.starts_with(c)).then(|| nombre.to_string());
            }
        }
    }
    if let Some(i) = actual.take() {
        inyecciones.push(i);
    }
    let estado = match codigo {
        Some(0) => Estado::Limpio,
        _ if err.contains("memory allocation of") => Estado::Aborto,
        Some(101) => Estado::Panico,
        Some(c) => Estado::Otro(c),
        None => Estado::Otro(-1),
    };
    let lineas: Vec<&str> = err.lines().filter(|l| !l.starts_with("  ") && !l.trim().is_empty()).collect();
    let cola = lineas[lineas.len().saturating_sub(6)..].join("\n");
    Hijo { estado, resultado, contados, inyecciones, cola }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn analiza_un_aborto_con_su_pila() {
        let err = "@@INY tam=4096 n=3 hilo=main\n   0: std::backtrace::Backtrace::force_capture\n             at /rustc/x/backtrace.rs:1\n   \
                   5: alloc::raw_vec::RawVecInner::with_capacity_in\n             at /rustc/x/raw_vec.rs:2\n   \
                   6: rapido::plan::Plan::correr\n             at C:\\x\\crates\\rapido\\src\\plan.rs:120:9\n   \
                   7: <pagina::motor::Trabajador>::leer\n             at C:\\x\\motor.rs:5\n@@FIN\nmemory allocation of 4096 bytes failed\n";
        let h = analizar(Some(-1073740791), err);
        assert_eq!(h.estado, Estado::Aborto);
        assert_eq!(h.inyecciones.len(), 1);
        assert_eq!(h.culpable().unwrap().tam, 4096);
        assert_eq!(h.culpable().unwrap().sitio(), "rapido::plan::Plan::correr (plan.rs:120:9)");
        assert_eq!(h.culpable().unwrap().marcos.len(), 2);
    }

    #[test]
    fn analiza_un_final_limpio() {
        let h = analizar(Some(0), "@@INY tam=10 n=1 hilo=x\n@@FIN\n@@RES err sin memoria\n@@CONT 7 1\n");
        assert_eq!(h.estado, Estado::Limpio);
        assert_eq!(h.resultado.as_deref(), Some("err sin memoria"));
        assert_eq!(h.contados, Some(7));
    }
}
