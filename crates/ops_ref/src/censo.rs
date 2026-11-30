//! Censo de rutas (diagnóstico): con `TESELA_CENSO_RUTAS` envuelve cada operación creada y cuenta, por tipo, cuántas
//! veces corre por la referencia («ref»: nadie la sustituyó), por una ruta rápida («rapida») o por la referencia llamada
//! desde dentro de una rápida («fb»: la rápida no aplicó). Apagado, `crear` no paga nada más que una lectura de entorno al
//! compilar el plan.
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use ir::InfoTensor;
use nucleo::{Resultado, Tensor};

use crate::Operacion;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ruta {
    Ref,
    Rapida,
    Fb,
}

static DETALLE: Mutex<BTreeMap<String, (u64, u64)>> = Mutex::new(BTreeMap::new());

static CUENTAS: Mutex<BTreeMap<(&'static str, Ruta), (u64, u64)>> = Mutex::new(BTreeMap::new());

thread_local! {
    static DENTRO: Cell<u32> = const { Cell::new(0) };
}

pub fn activo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| entorno::var_os("CENSO_RUTAS").is_some())
}

struct Contada {
    tipo: &'static str,
    ruta: Ruta,
    dentro: Box<dyn Operacion>,
}

impl Operacion for Contada {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        self.dentro.inferir_formas(e)
    }
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let ruta = if self.ruta == Ruta::Ref && DENTRO.with(|d| d.get()) > 0 { Ruta::Fb } else { self.ruta };
        let t0 = Instant::now();
        if self.ruta == Ruta::Rapida {
            DENTRO.with(|d| d.set(d.get() + 1));
        }
        let r = self.dentro.ejecutar(e);
        if self.ruta == Ruta::Rapida {
            DENTRO.with(|d| d.set(d.get() - 1));
        }
        let ns = t0.elapsed().as_nanos() as u64;
        if ruta != Ruta::Rapida {
            let firma: String = e
                .iter()
                .map(|t| match t {
                    Some(t) => format!("{:?}{:?}", t.dtype(), if t.len() <= 4 { t.forma().to_vec() } else { vec![t.rango(), t.len().ilog2() as usize] }),
                    None => "-".into(),
                })
                .collect::<Vec<_>>()
                .join(" ");
            let mut m = DETALLE.lock().unwrap_or_else(|p| p.into_inner());
            let c = m.entry(format!("{} {}", self.tipo, firma)).or_default();
            c.0 += 1;
            c.1 += ns;
        }
        let mut m = CUENTAS.lock().unwrap_or_else(|p| p.into_inner());
        let c = m.entry((self.tipo, ruta)).or_default();
        c.0 += 1;
        c.1 += ns;
        r
    }
    fn marcar_constantes(&mut self, c: &[bool]) {
        self.dentro.marcar_constantes(c)
    }
}

pub fn envolver(tipo: &'static str, ruta: Ruta, dentro: Box<dyn Operacion>) -> Box<dyn Operacion> {
    Box::new(Contada { tipo, ruta, dentro })
}

/// (firma de entradas por tipo, ejecuciones, nanosegundos) de lo que no corrió por una ruta rápida; vacía el detalle.
pub fn volcar_detalle() -> Vec<(String, u64, u64)> {
    let mut m = DETALLE.lock().unwrap_or_else(|p| p.into_inner());
    let v = m.iter().map(|(k, &(n, ns))| (k.clone(), n, ns)).collect();
    m.clear();
    v
}

/// (tipo, ruta, ejecuciones, nanosegundos) y vacía los contadores.
pub fn volcar() -> Vec<(&'static str, Ruta, u64, u64)> {
    let mut m = CUENTAS.lock().unwrap_or_else(|p| p.into_inner());
    let v = m.iter().map(|(&(t, r), &(n, ns))| (t, r, n, ns)).collect();
    m.clear();
    v
}
