use std::collections::HashMap;

use ir::{InfoTensor, Nodo};
use nucleo::{ErrorMotor, Resultado, Tensor};

/// Una operación lista para usarse: sabe inferir formas (con dimensiones simbólicas) y ejecutarse.
/// Las entradas opcionales omitidas llegan como `None`.
pub trait Operacion: Send + Sync {
    fn inferir_formas(&self, entradas: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>>;
    fn ejecutar(&self, entradas: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>>;
    /// Al compilar: qué entradas del nodo son constantes del grafo (por posición). Solo lo usan If/Loop para guardar entre
    /// llamadas lo que depende únicamente de constantes.
    fn marcar_constantes(&mut self, _constantes: &[bool]) {}
    /// Nombre del tipo que implementa la operación: para comprobar qué ruta quedó instalada (pruebas y diagnóstico).
    fn clase(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// FLOPs útiles propios de la operación para el perfil. `None` = que lo calcule quien perfila por el tipo del nodo.
    fn flops_utiles(&self, _entradas: &[Option<&Tensor>], _salidas: &[Tensor]) -> Option<f64> {
        None
    }
}

/// Construye la operación de un nodo (lee y valida sus atributos).
pub type Constructor = fn(&Nodo) -> Resultado<Box<dyn Operacion>>;

/// Registro de operaciones por (dominio, tipo, opset). Cada entrada vale «desde» una versión del opset.
#[derive(Default, Clone)]
pub struct Registro {
    mapa: HashMap<(String, String), Vec<(i64, Constructor)>>,
    /// Cuántas veces se sustituyó cada (dominio, tipo): una segunda sustitución tapa a la primera.
    sustituciones: HashMap<(String, String), u32>,
}

impl Registro {
    pub fn vacio() -> Registro {
        Registro::default()
    }

    /// Todas las operaciones de la referencia.
    pub fn referencia() -> Registro {
        let mut r = Registro::vacio();
        crate::elementales::registrar(&mut r);
        crate::conv::registrar(&mut r);
        crate::pool::registrar(&mut r);
        crate::reduccion::registrar(&mut r);
        crate::matmul::registrar(&mut r);
        crate::forma::registrar(&mut r);
        crate::resize::registrar(&mut r);
        crate::general::registrar(&mut r);
        crate::general_forma::registrar(&mut r);
        crate::general_red::registrar(&mut r);
        crate::general_esp::registrar(&mut r);
        crate::control::registrar(&mut r);
        r
    }

    pub fn registrar(&mut self, dominio: &str, tipo: &str, desde: i64, c: Constructor) {
        let v = self.mapa.entry((dominio.to_string(), tipo.to_string())).or_default();
        v.push((desde, c));
        v.sort_by_key(|(d, _)| *d);
    }

    /// Sustituye todas las versiones de `(dominio, tipo)` por un único constructor válido desde el opset 1.
    pub fn reemplazar(&mut self, dominio: &str, tipo: &str, c: Constructor) {
        *self.sustituciones.entry((dominio.to_string(), tipo.to_string())).or_default() += 1;
        self.mapa.insert((dominio.to_string(), tipo.to_string()), vec![(1, c)]);
    }

    /// Los (dominio, tipo) sustituidos más de una vez: la última sustitución deja sin efecto a las anteriores.
    pub fn sustituidos_varias_veces(&self) -> Vec<(String, String)> {
        let mut v: Vec<_> = self.sustituciones.iter().filter(|(_, n)| **n > 1).map(|(k, _)| k.clone()).collect();
        v.sort();
        v
    }

    /// La versión más reciente registrada que no pase de `opset`.
    pub fn buscar(&self, dominio: &str, tipo: &str, opset: i64) -> Option<Constructor> {
        let v = self.mapa.get(&(dominio.to_string(), tipo.to_string()))?;
        v.iter().rev().find(|(d, _)| *d <= opset).map(|(_, c)| *c)
    }

    pub fn crear(&self, nodo: &Nodo) -> Resultado<Box<dyn Operacion>> {
        let c = self.buscar(&nodo.dominio, nodo.op.tipo(), nodo.opset).ok_or_else(|| {
            ErrorMotor::NoSoportado(format!("{} con opset {} (nodo '{}')", nodo.op.tipo(), nodo.opset, nodo.nombre))
        })?;
        let op = c(nodo)?;
        if crate::censo::activo() {
            static REF: std::sync::OnceLock<Registro> = std::sync::OnceLock::new();
            let r = REF.get_or_init(Registro::referencia);
            let es_ref = r.buscar(&nodo.dominio, nodo.op.tipo(), nodo.opset).is_some_and(|rc| rc as usize == c as usize);
            let ruta = if es_ref { crate::censo::Ruta::Ref } else { crate::censo::Ruta::Rapida };
            return Ok(crate::censo::envolver(nodo.op.tipo(), ruta, op));
        }
        Ok(op)
    }

    /// Los (dominio, tipo) registrados, ordenados: para recorrer el registro completo.
    pub fn tipos(&self) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = self.mapa.keys().cloned().collect();
        v.sort();
        v
    }

    /// Cuántos (tipo, versión) hay registrados.
    pub fn cantidad(&self) -> usize {
        self.mapa.values().map(|v| v.len()).sum()
    }
}


thread_local! {
    static AMPLIACION: std::cell::Cell<Option<fn(&mut Registro)>> = const { std::cell::Cell::new(None) };
}

/// Corre `f` en este hilo con una ampliación del registro que usan los cuerpos de If/Loop al compilarse (la ruta rápida
/// la usa para que las operaciones de dentro de un Loop también sean rápidas). Se restaura al salir.
pub fn con_ampliacion<R>(amp: fn(&mut Registro), f: impl FnOnce() -> R) -> R {
    let antes = AMPLIACION.with(|c| c.replace(Some(amp)));
    let r = f();
    AMPLIACION.with(|c| c.set(antes));
    r
}

/// Aplica la ampliación activa (si la hay) al registro con que se compilan los cuerpos de If/Loop.
pub(crate) fn hook_cuerpos(r: &mut Registro) {
    if let Some(a) = AMPLIACION.with(|c| c.get()) {
        a(r);
    }
}

/// Pasada que reescribe el grafo de un cuerpo de If/Loop (fusiones de la ruta rápida) y devuelve, alineada con los
/// nodos nuevos, la operación propia de cada uno (si la hay).
pub type FusionCuerpo = fn(&ir::Grafo) -> Resultado<(Vec<ir::Nodo>, Vec<Option<Box<dyn Operacion>>>)>;

thread_local! {
    static FUSION: std::cell::Cell<Option<FusionCuerpo>> = const { std::cell::Cell::new(None) };
}

/// Corre `f` con una pasada de fusión activa para los cuerpos de If/Loop que se compilen en este hilo.
pub fn con_fusion_cuerpo<R>(fus: FusionCuerpo, f: impl FnOnce() -> R) -> R {
    let antes = FUSION.with(|c| c.replace(Some(fus)));
    let r = f();
    FUSION.with(|c| c.set(antes));
    r
}

pub(crate) fn fusion_cuerpo() -> Option<FusionCuerpo> {
    FUSION.with(|c| c.get())
}
