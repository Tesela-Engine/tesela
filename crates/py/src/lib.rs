//! Extensión de Python del rec rápido.
//!
//!   `Rec(ruta_onnx, trabajadores=N, anclar=True)`
//!   `.correr([arrays 1x3x48xW f32]) -> [arrays 1xTxC f32]`
//!
//! Cada línea se corre a su ancho exacto (sin relleno), repartida entre N trabajadores de 1 hilo, anclados a CPU lógicas
//! pares. El GIL se suelta mientras se calcula. La salida lleva el softmax, igual que la del .onnx del rec.
#![deny(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rutinas::Buf64;

const ALTO: usize = 48;
const ANCHO_MIN: usize = 8;
const ANCHO_MAX: usize = 8192;
const MODELO_MAX_BYTES: u64 = 512 * 1024 * 1024;
const TRABAJADORES_MAX: usize = 64;
/// Tope de píxeles de una entrada del det (alto x ancho). Cada píxel cuesta ~140 B vivos en el det: 24 Mpx ~ 3.4 GB; sin
/// tope, 8192x8192 pediría ~9.4 GB. La página más grande del banco de Legere es 3200x2560 (8.2 Mpx).
const DET_MAX_PIXELES: usize = 24 * 1024 * 1024;
/// Bytes libres que la reserva de búferes retiene tras cambiar de tamaño el det (el resto vuelve al sistema).
const TOPE_LIBRE_BYTES: usize = 256 * 1024 * 1024;
/// Si el scratch de un trabajador del rec pasa de esto tras una tanda (una línea descomunal), se suelta.
const TOPE_TRABAJADOR_BYTES: usize = 96 * 1024 * 1024;
/// Modo ahorro: entre páginas el proceso solo retiene esto. Cada trabajador del rec suelta su scratch si pasa de
/// `REPOSO_TRABAJADOR_BYTES` y el det vuelve a 32x32 y devuelve la reserva hasta `REPOSO_RESERVA_BYTES`. El costo es
/// pedir de nuevo esas páginas al sistema en la página siguiente.
const REPOSO_TRABAJADOR_BYTES: usize = 8 * 1024 * 1024;
const REPOSO_RESERVA_BYTES: usize = 64 * 1024 * 1024;
/// El det solo vuelve a 32x32 tras una entrada de al menos esto (1.5 Mpx ~ 210 MB vivos): las páginas chicas, que son
/// la mayoría, no pagan el volver a pedir páginas al sistema y las grandes, que fijan el pico, sí.
const DET_REPOSO_DESDE_PIXELES: usize = 1_500_000;

/// Modo ahorro por defecto; `TESELA_AHORRO` (o `TESELA_PROPIO_AHORRO`) = `0` lo apaga, `rec` o `det` lo deja solo en ese componente
/// (comparaciones A/B sin tocar el código de Python). Sin la variable: activo en ambos.
fn ahorro_por_defecto(componente: &str) -> bool {
    match entorno::var("AHORRO").or_else(|_| entorno::var("PROPIO_AHORRO")) {
        Ok(v) => match v.trim() {
            "0" => false,
            "rec" | "det" => v.trim() == componente,
            _ => true,
        },
        Err(_) => true,
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod afinidad {
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
    }
    pub fn fijar(cpu: usize) {
        if cpu >= usize::BITS as usize {
            return;
        }
        // SAFETY: kernel32 con el pseudo-manejador del hilo actual (siempre válido) y una máscara de un solo bit.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
        }
    }
}
#[cfg(not(windows))]
mod afinidad {
    pub fn fijar(_cpu: usize) {}
}

struct Tarea {
    entradas: Vec<Vec<f32>>,
    anchos: Vec<usize>,
    orden: Vec<usize>,
    siguiente: AtomicUsize,
    salidas: Mutex<Vec<Option<(usize, Vec<f32>)>>>,
    error: Mutex<Option<String>>,
}

/// Una tanda y su aviso de fin: el trabajador suelta el emisor al terminarla (también si muere desenrollando).
type Envio = (Arc<Tarea>, Sender<()>);

struct Estado {
    envios: Vec<Sender<Envio>>,
}

/// Hilo de un trabajador del rec: corre cada tanda que recibe y suelta su aviso de fin.
fn bucle_trabajador(rx: Receiver<Envio>, mut correr: impl FnMut(&Tarea)) {
    while let Ok((tarea, fin)) = rx.recv() {
        correr(&tarea);
        drop(fin);
    }
}

/// Reparte una tanda entre los primeros `activos` trabajadores y espera a que terminen. El aviso de fin es propio de la
/// tanda: un canal compartido entre llamadas esperaba para siempre si un trabajador moría sin avisar (los demás
/// conservan su emisor) y, tras un error a mitad, dejaba avisos viejos que la llamada siguiente tomaba por suyos.
fn repartir_tanda(estado: &Estado, tarea: &Arc<Tarea>, activos: usize) -> Result<(), String> {
    let (fin, esperar) = channel::<()>();
    let mut caido = false;
    for tx in &estado.envios[..activos] {
        if tx.send((tarea.clone(), fin.clone())).is_err() {
            caido = true;
            break;
        }
    }
    drop(fin);
    // nadie envía: `recv` vuelve cuando todos los que recibieron la tanda soltaron su emisor
    let _ = esperar.recv();
    if caido { Err("trabajador caído".to_string()) } else { Ok(()) }
}

/// Bytes que retiene cada trabajador del rec (lo actualiza cada uno al terminar una tanda).
static BYTES_TRABAJADORES: AtomicUsize = AtomicUsize::new(0);
/// Lo que un trabajador del rec tiene anotado en `BYTES_TRABAJADORES`. Al soltarse (el `Rec` se soltó y su hilo termina,
/// o el hilo muere desenrollando) lo descuenta:, antes quedaba sumado para siempre y el contador crecía con cada `Rec`
/// creado y soltado (65 MB por `Rec` de 4 trabajadores con `ahorro=False`) aunque la memoria ya había vuelto.
#[derive(Default)]
struct Anotados(usize);

impl Anotados {
    fn fijar(&mut self, ahora: usize) {
        if ahora >= self.0 {
            BYTES_TRABAJADORES.fetch_add(ahora - self.0, Ordering::Relaxed);
        } else {
            BYTES_TRABAJADORES.fetch_sub(self.0 - ahora, Ordering::Relaxed);
        }
        self.0 = ahora;
    }
}

impl Drop for Anotados {
    fn drop(&mut self) {
        self.fijar(0);
    }
}

static CARGAS_DET: AtomicUsize = AtomicUsize::new(0);
static REDIMENSIONES_DET: AtomicUsize = AtomicUsize::new(0);

/// `Rec` y `Det` son del proceso que los creó. Tras `fork()` (Linux; `multiprocessing` lo usa por defecto
/// hasta Python 3.13) el hijo hereda el objeto pero no sus hilos: `Rec.correr` mandaba la tanda a trabajadores que no
/// existen y esperaba para siempre, y un cerrojo tomado por otro hilo del padre en el momento del `fork` (el de la tanda
/// del rec o el del detector, que se tienen durante toda la llamada) no se suelta nunca en el hijo. Se mira antes de
/// tomar ningún cerrojo; cuesta un `getpid` por llamada.
fn mismo_proceso(creado: u32, clase: &str) -> PyResult<()> {
    if std::process::id() == creado {
        return Ok(());
    }
    Err(PyRuntimeError::new_err(format!(
        "tesela.{clase} se creó en otro proceso (fork): sus hilos y cerrojos no existen en este; créelo de nuevo en este \
         proceso o use multiprocessing con 'spawn' o 'forkserver'"
    )))
}

#[pyclass(module = "tesela")]
struct Rec {
    estado: Mutex<Estado>,
    clases: usize,
    pid: u32,
}

fn trabajar(plan: &rapido::Plan, tr: &mut rapido::Trabajador, tarea: &Tarea) {
    loop {
        let i = tarea.siguiente.fetch_add(1, Ordering::Relaxed);
        if i >= tarea.orden.len() {
            break;
        }
        let k = tarea.orden[i];
        match plan.correr(tr, &tarea.entradas[k], tarea.anchos[k]) {
            Ok(s) => {
                let t = s.len() / plan.clases();
                // la salida crece con el ancho de la línea; si no cabe es un error de esa línea, no un aborto
                match rutinas::memoria::copia(s) {
                    Ok(v) => {
                        if let Ok(mut g) = tarea.salidas.lock() {
                            g[k] = Some((t, v));
                        }
                    }
                    Err(e) => {
                        if let Ok(mut g) = tarea.error.lock() {
                            g.get_or_insert(format!("línea {k}: {e}"));
                        }
                    }
                }
            }
            Err(e) => {
                if let Ok(mut g) = tarea.error.lock() {
                    g.get_or_insert(format!("línea {k}: {e:?}"));
                }
            }
        }
    }
}

#[pymethods]
impl Rec {
    #[new]
    #[pyo3(signature = (ruta_onnx, trabajadores=1, anclar=true, ahorro=None))]
    fn nuevo(py: Python<'_>, ruta_onnx: std::path::PathBuf, trabajadores: isize, anclar: bool, ahorro: Option<bool>) -> PyResult<Self> {
        let ahorro = ahorro.unwrap_or_else(|| ahorro_por_defecto("rec"));
        let tope_trabajador = if ahorro { REPOSO_TRABAJADOR_BYTES } else { TOPE_TRABAJADOR_BYTES };
        let trabajadores = en_rango("trabajadores", trabajadores)?;
        // leer (hasta 512 MiB) y compilar el modelo no toca Python: sin soltar el GIL, el resto de los hilos de
        // Python quedaba congelado ese tiempo (como ya hacía `Pagina(...)`).
        let bytes = py
            .detach(|| nucleo::archivo::leer_acotado(&ruta_onnx, MODELO_MAX_BYTES).map_err(|e| e.to_string()))
            .map_err(|e| PyValueError::new_err(format!("no se puede leer el modelo {}: {e}", ruta_onnx.display())))?;
        let plan = py
            .detach(|| rapido::compilar(&bytes).map_err(|e| format!("{e:?}")))
            .map_err(|e| PyRuntimeError::new_err(format!("no se pudo compilar el modelo: {e}")))?;
        let clases = plan.clases();
        let plan = Arc::new(plan);
        let mut envios = Vec::with_capacity(trabajadores);
        let logicas = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
        for k in 0..trabajadores {
            let (tx, rx) = channel::<Envio>();
            let plan = plan.clone();
            std::thread::Builder::new()
                .name(format!("tesela-{k}"))
                .spawn(move || {
                    if anclar {
                        afinidad::fijar((2 * k) % logicas);
                    }
                    let mut tr = rapido::Trabajador::nuevo(&plan);
                    let mut anotados = Anotados::default();
                    bucle_trabajador(rx, |tarea| {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| trabajar(&plan, &mut tr, tarea)));
                        let ahora = tr.bytes();
                        anotados.fijar(ahora);
                        if ahora > tope_trabajador {
                            tr = rapido::Trabajador::nuevo(&plan);
                            anotados.fijar(0);
                        }
                        if r.is_err() {
                            if let Ok(mut g) = tarea.error.lock() {
                                g.get_or_insert("pánico en un trabajador".to_string());
                            }
                            // sus búferes pueden haber quedado a medias: no se reutilizan
                            tr = rapido::Trabajador::nuevo(&plan);
                            anotados.fijar(0);
                        }
                    });
                })
                .map_err(|e| PyRuntimeError::new_err(format!("no se pudo crear el hilo: {e}")))?;
            envios.push(tx);
        }
        Ok(Rec { estado: Mutex::new(Estado { envios }), clases, pid: std::process::id() })
    }

    #[getter]
    fn clases(&self) -> usize {
        self.clases
    }

    /// `correr` tiene `estado` durante toda la tanda (sin GIL); esperarlo con el GIL tomado congelaba a los demás
    /// hilos de Python hasta el final de la tanda.
    #[getter]
    fn trabajadores(&self, py: Python<'_>) -> usize {
        if mismo_proceso(self.pid, "Rec").is_err() {
            return 0;
        }
        py.detach(|| self.estado.lock().map(|e| e.envios.len()).unwrap_or(0))
    }

    /// Corre las líneas (cada una `1x3x48xW` o `3x48xW`, f32) y devuelve una lista de `1xTxC` f32 (con softmax).
    fn correr<'py>(&self, py: Python<'py>, lineas: Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        mismo_proceso(self.pid, "Rec")?;
        let lineas = lineas_de(&lineas)?;
        let mut entradas = Vec::with_capacity(lineas.len());
        let mut anchos = Vec::with_capacity(lineas.len());
        for (i, a) in lineas.iter().enumerate() {
            let f = a.shape();
            let w = match f {
                [1, 3, alto, w] | [3, alto, w] if *alto == ALTO => *w,
                _ => return Err(PyValueError::new_err(format!("línea {i}: forma {f:?}; se esperaba 1x3x48xW"))),
            };
            if !(ANCHO_MIN..=ANCHO_MAX).contains(&w) {
                return Err(PyValueError::new_err(format!("línea {i}: ancho {w} fuera de [{ANCHO_MIN}, {ANCHO_MAX}]")));
            }
            let v = con_datos_c(a, rutinas::memoria::copia)?.map_err(sin_memoria_py)?;
            if v.len() != 3 * ALTO * w {
                return Err(PyValueError::new_err(format!("línea {i}: {} valores y se esperaban {}", v.len(), 3 * ALTO * w)));
            }
            entradas.push(v);
            anchos.push(w);
        }
        let n = entradas.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut orden: Vec<usize> = (0..n).collect();
        orden.sort_by_key(|&k| std::cmp::Reverse(anchos[k]));
        let tarea = Arc::new(Tarea {
            entradas,
            anchos,
            orden,
            siguiente: AtomicUsize::new(0),
            salidas: Mutex::new((0..n).map(|_| None).collect()),
            error: Mutex::new(None),
        });
        let resultado: Result<(), String> = py.detach(|| {
            let estado = self.estado.lock().map_err(|_| "estado envenenado".to_string())?;
            let activos = n.min(estado.envios.len());
            repartir_tanda(&estado, &tarea, activos)
        });
        resultado.map_err(PyRuntimeError::new_err)?;
        // una reserva que no cupo en un trabajador (los búferes del plan crecen con el ancho) es `MemoryError`, como
        // en `Det`; antes llegaba como `RuntimeError` y Legere no la trataba como falta de memoria
        if let Some(e) = tarea.error.lock().map_err(|_| PyRuntimeError::new_err("estado envenenado"))?.take() {
            return Err(error_motor(e));
        }
        let mut salidas = tarea.salidas.lock().map_err(|_| PyRuntimeError::new_err("estado envenenado"))?;
        let mut fuera = Vec::with_capacity(n);
        for s in salidas.iter_mut() {
            let (t, v) = s.take().ok_or_else(|| PyRuntimeError::new_err("línea sin resultado"))?;
            let arr = PyArray1::from_vec(py, v).reshape([1, t, self.clases])?;
            fuera.push(arr.into_any());
        }
        Ok(fuera)
    }
}

/// Líneas por llamada de `Rec.correr` como mucho. Legere manda en una llamada todas las líneas de una página: unos
/// cientos en el banco y unos miles en una hoja de 150 Mpx llena de renglones.
const LINEAS_MAX: usize = 1 << 16;

/// las líneas de `Rec.correr` de cualquier iterable, sin mirar `__len__`. Extraer un `Vec` con pyo3
/// reserva `Vec::with_capacity(__len__)` antes de leer un solo elemento: una secuencia que declaraba 2**40 pedía 8 TiB y
/// ABORTABA el proceso (2**62: pánico «capacity overflow»), y una cuyo `__getitem__` no da `IndexError` crecía hasta
/// abortar al no caber. Aquí el vector crece con los elementos que llegan de verdad y a lo sumo hasta `LINEAS_MAX`.
fn lineas_de<'py>(lineas: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyArrayDyn<f32>>>> {
    if lineas.is_instance_of::<pyo3::types::PyString>() {
        return Err(pyo3::exceptions::PyTypeError::new_err("se esperaba una lista de arrays, no un str"));
    }
    let mut v = Vec::new();
    for x in lineas.try_iter()? {
        if v.len() == LINEAS_MAX {
            return Err(PyValueError::new_err(format!("más de {LINEAS_MAX} líneas en una llamada; repártalas en varias")));
        }
        v.push(arreglo(&x?, "float32", "una línea 1x3x48xW")?);
    }
    Ok(v)
}

/// entrega a `f` los datos de `a` en orden C (fila mayor) y alineados. Si el array ya es C contiguo y está alineado
/// (el caso de siempre) se prestan sin copiar; si no (orden Fortran, zancadas, búfer corrido), NumPy hace una copia C
/// contigua y alineada. `as_slice` de rust-numpy no basta: acepta también el orden Fortran (entrega los datos en otro
/// orden: resultado equivocado sin error) y, hasta numpy 0.28, tampoco miraba la alineación (un `&[f32]` desalineado es
/// UB, y `as_array` lee por punteros desalineados).
///
/// el préstamo de rust-numpy (`try_readonly`) se toma y se suelta DENTRO de esta función, sin código de Python ni
/// GIL suelto en medio, y `f` no puede devolver nada prestado (su resultado no lleva la vida del slice). rust-numpy
/// recalcula al soltar la clave del préstamo (puntero, rango y zancadas del array): si entre tomar y soltar el array
/// cambió (`__setstate__`, `resize(refcheck=False)`, `dtype` in situ, desde otro hilo con el GIL suelto o desde el
/// `copy` de una subclase), la busca, no la encuentra y entra en pánico dentro de una función `extern "C"`: el proceso
/// aborta (0xC0000409). Por eso las firmas reciben `Bound<PyArrayDyn<T>>` y no `PyReadonlyArrayDyn<T>` (que se queda
/// prestado hasta el final del método, `py.detach` incluido).
/// Una reserva que no cabe llega a Python como `MemoryError` con «sin memoria» en el mensaje.
/// Convierte a `usize` un conteo (hilos, trabajadores) y lo exige entre 1 y `TRABAJADORES_MAX`; los negativos y los
/// enormes dan el mismo `ValueError` claro, no un `OverflowError` de la conversión.
fn en_rango(nombre: &str, n: isize) -> PyResult<usize> {
    rango_conteo(nombre, n).map_err(PyValueError::new_err)
}

fn rango_conteo(nombre: &str, n: isize) -> Result<usize, String> {
    if n < 1 || n as usize > TRABAJADORES_MAX {
        return Err(format!("{nombre} debe estar entre 1 y {TRABAJADORES_MAX} (llegó {n})"));
    }
    Ok(n as usize)
}

/// Toma un arreglo numpy del dtype pedido. Si llega otra cosa dice qué llegó y qué se esperaba, en vez del
/// «'ndarray' object is not an instance of 'ndarray'» de la conversión automática.
fn arreglo<'py, T: numpy::Element>(x: &Bound<'py, PyAny>, dtype: &str, que: &str) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    if let Ok(a) = x.extract::<Bound<'py, PyArrayDyn<T>>>() {
        return Ok(a);
    }
    let tipo = x.get_type().name().map(|n| n.to_string()).unwrap_or_else(|_| "?".into());
    let msg = if x.is_instance_of::<numpy::PyUntypedArray>() {
        let dt = x.getattr("dtype").and_then(|d| d.str()).map(|d| d.to_string()).unwrap_or_else(|_| "?".into());
        format!("el arreglo es de dtype {dt} y se esperaba {dtype} (conviértalo con .astype('{dtype}'))")
    } else {
        format!("se esperaba un arreglo numpy {dtype}: {que}; llegó {tipo}")
    };
    Err(pyo3::exceptions::PyTypeError::new_err(msg))
}

fn sin_memoria_py(e: rutinas::memoria::SinMemoria) -> PyErr {
    pyo3::exceptions::PyMemoryError::new_err(e.to_string())
}

/// Error de `Det` y de `Rec`: `MemoryError` si una reserva no cupo (en `Rec`), `RuntimeError` si no.
fn error_motor(m: String) -> PyErr {
    if rutinas::memoria::es_sin_memoria(&m) { pyo3::exceptions::PyMemoryError::new_err(m) } else { PyRuntimeError::new_err(m) }
}

fn con_datos_c<'py, T: numpy::Element + Copy, R>(a: &Bound<'py, PyArrayDyn<T>>, f: impl FnOnce(&[T]) -> R) -> PyResult<R> {
    fn error(e: impl std::fmt::Display) -> PyErr {
        PyValueError::new_err(e.to_string())
    }
    fn alineado<T: numpy::Element>(a: &Bound<'_, PyArrayDyn<T>>) -> bool {
        (a.data() as usize).is_multiple_of(std::mem::align_of::<T>())
    }
    fn prestado<T: numpy::Element + Copy, R>(a: &Bound<'_, PyArrayDyn<T>>, f: impl FnOnce(&[T]) -> R) -> PyResult<R> {
        let ro = a.try_readonly().map_err(error)?;
        let r = f(ro.as_slice().map_err(error)?);
        Ok(r)
    }
    if a.is_c_contiguous() && alineado(a) {
        return prestado(a, f);
    }
    // `copy` es código de Python (una subclase lo redefine): corre sin ningún préstamo tomado
    let c: Bound<'py, PyArrayDyn<T>> = a.call_method1("copy", ("C",))?.extract()?;
    // una subclase puede devolver un array Fortran (que `as_slice` acepta y el motor leía en otro orden, sin
    // error) o de otra forma. Lo devuelto se comprueba como la entrada.
    if !c.is_c_contiguous() || c.shape() != a.shape() || !alineado(&c) {
        return Err(PyValueError::new_err("la copia en orden C del array no es C contigua ni de su forma"));
    }
    prestado(&c, f)
}

/// la entrada del det se COPIA con el GIL tomado a un bloque de la reserva de rutinas antes de soltarlo. Prestar el
/// búfer de NumPy no tiene defensa: `ndarray.__setstate__` libera los datos de su dueño sin mirar referencias débiles,
/// vistas, búferes exportados ni `writeable` (y en una vista suelta la base: el dueño muere si nadie más lo tiene), así que
/// ninguna comprobación previa demuestra que el dueño seguirá vivo mientras el motor lee sin GIL (
///). La copia también quita la carrera de datos con otro hilo que escribe en el array. El bloque sale de la
/// reserva (sin fallos de página tras la primera llamada de ese tamaño) y vuelve a ella al soltarse: el modo ahorro y
/// `liberar` lo recortan con el resto.
fn copiar_f32(a: &Bound<'_, PyArrayDyn<f32>>, n: usize, hilos: usize) -> PyResult<Buf64> {
    con_datos_c(a, |datos| {
        if datos.len() != n {
            return Err(PyValueError::new_err(format!("la entrada tiene {} valores y se esperaban {n}", datos.len())));
        }
        // falible como las (con `sin_iniciar`, un pánico: `PanicException` en vez de `MemoryError`)
        let mut b = Buf64::probar_sin_iniciar(n).map_err(sin_memoria_py)?;
        rutinas::copia::copiar_f32(b.como_mut(), datos, hilos, rutinas::copia::Modo::Auto);
        Ok(b)
    })?
}

/// Como `copiar_f32` para las entradas u8 (BGR o gris): los bytes van en un bloque f32 de la reserva.
fn copiar_u8(a: &Bound<'_, PyArrayDyn<u8>>, n: usize, hilos: usize) -> PyResult<Buf64> {
    con_datos_c(a, |datos| {
        if datos.len() != n {
            return Err(PyValueError::new_err(format!("la entrada tiene {} bytes y se esperaban {n}", datos.len())));
        }
        let mut b = Buf64::probar_sin_iniciar(n.div_ceil(4)).map_err(sin_memoria_py)?;
        rutinas::copia::copiar(&mut b.como_mut_bytes()[..n], datos, hilos, rutinas::copia::Modo::Auto);
        Ok(b)
    })?
}

/// Forma válida de una entrada del det: múltiplos de 32 entre 32 y 8192 por lado y, además, a lo sumo `DET_MAX_PIXELES`
/// píxeles (la memoria del det crece con el área; el error es claro en vez de pedir gigas al sistema).
fn validar_forma_det(alto: usize, ancho: usize) -> Result<(), String> {
    if alto % 32 != 0 || ancho % 32 != 0 || alto < 32 || ancho < 32 || alto > 8192 || ancho > 8192 {
        return Err(format!("{alto}x{ancho}: deben ser múltiplos de 32 entre 32 y 8192"));
    }
    if alto * ancho > DET_MAX_PIXELES {
        return Err(format!(
            "{alto}x{ancho} ({:.1} Mpx) supera el tope de {} Mpx del detector (~140 B por píxel de memoria); reduzca la imagen o divídala en franjas",
            (alto * ancho) as f64 / 1e6,
            DET_MAX_PIXELES / (1024 * 1024)
        ));
    }
    Ok(())
}

/// Detector PP-OCRv6 tiny nativo: `Det(ruta_onnx, hilos=N, cache=8)`; `.correr(x 1x3xHxW f32, H y W múltiplos de 32)`
/// devuelve el mapa de probabilidad `1x1xHxW` f32. Se compila UNA vez (la primera llamada) y cada tamaño nuevo
/// reutiliza instancias y memoria (`det::Det::redimensionar`): sin recompilar por página y con la RAM de un solo tamaño.
/// `cache` se acepta por compatibilidad y no hace nada.
#[pyclass(module = "tesela")]
struct Det {
    ruta: std::path::PathBuf,
    hilos: usize,
    ahorro: bool,
    det: Mutex<Option<det::Det>>,
    pid: u32,
}

#[pymethods]
impl Det {
    #[new]
    #[pyo3(signature = (ruta_onnx, hilos=1, cache=8, ahorro=None))]
    fn nuevo(ruta_onnx: std::path::PathBuf, hilos: isize, cache: isize, ahorro: Option<bool>) -> PyResult<Self> {
        let hilos = en_rango("hilos", hilos)?;
        if cache < 1 {
            return Err(PyValueError::new_err("cache debe ser al menos 1"));
        }
        let ruta = ruta_onnx;
        if !ruta.is_file() {
            return Err(PyValueError::new_err(format!("no existe el modelo {}", ruta.display())));
        }
        Ok(Det { ruta, hilos, ahorro: ahorro.unwrap_or_else(|| ahorro_por_defecto("det")), det: Mutex::new(None), pid: std::process::id() })
    }

    fn correr<'py>(&self, py: Python<'py>, x: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        mismo_proceso(self.pid, "Det")?;
        let x: Bound<'py, PyArrayDyn<f32>> = arreglo(&x, "float32", "un tensor 1x3xHxW")?;
        let (alto, ancho) = match x.shape() {
            [1, 3, h, w] => (*h, *w),
            f => return Err(PyValueError::new_err(format!("forma {f:?}; se esperaba 1x3xHxW"))),
        };
        validar_forma_det(alto, ancho).map_err(PyValueError::new_err)?;
        let copia = copiar_f32(&x, 3 * alto * ancho, self.hilos)?;
        let r: Result<Vec<f32>, String> = py.detach(|| {
            // un pánico más abajo no debe dejar el detector inservible: se recupera el `Mutex` y el `Det` que falló se
            // descarta (se vuelve a cargar en la próxima llamada).
            let mut g = self.det.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                let d = det::Det::cargar(&self.ruta, alto, ancho, det::ConfigDet::con_hilos(self.hilos))
                    .map_err(|e| format!("no se pudo preparar el detector: {e:?}"))?;
                CARGAS_DET.fetch_add(1, Ordering::Relaxed);
                *g = Some(d);
            }
            let d = g.as_mut().ok_or("detector ausente")?;
            if d.alto != alto || d.ancho != ancho {
                if let Err(e) = d.redimensionar(alto, ancho) {
                    *g = None;
                    return Err(format!("no se pudo cambiar el tamaño del detector: {e:?}"));
                }
                REDIMENSIONES_DET.fetch_add(1, Ordering::Relaxed);
                // lo que sobró de los tamaños anteriores no se queda ocioso: solo se retiene hasta el tope
                rutinas::recortar_reserva(if self.ahorro { REPOSO_RESERVA_BYTES } else { TOPE_LIBRE_BYTES });
            }
            let d = g.as_mut().ok_or("detector ausente")?;
            // el mapa crece con la entrada (hasta 96 MiB): con `vec!` abortaba el proceso si no cabía
            let mut mapa = rutinas::memoria::ceros::<f32>(alto * ancho).map_err(|e| format!("det: mapa: {e}"))?;
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.ejecutar(copia.como_ref(), &mut mapa)));
            // la copia vuelve a la reserva antes del recorte del reposo, que la cuenta con el resto
            drop(copia);
            match r {
                Ok(r) => r.map_err(|e| format!("{e:?}"))?,
                Err(_) => {
                    *g = None;
                    return Err("pánico en el detector; se descartó y se recargará".to_string());
                }
            }
            if self.ahorro && alto * ancho >= DET_REPOSO_DESDE_PIXELES {
                // reposo: la geometría mínima suelta las activaciones del tamaño usado (pesos e instancias se conservan)
                let d = g.as_mut().ok_or("detector ausente")?;
                if d.redimensionar(32, 32).is_ok() {
                    REDIMENSIONES_DET.fetch_add(1, Ordering::Relaxed);
                } else {
                    *g = None;
                }
                rutinas::recortar_reserva(REPOSO_RESERVA_BYTES);
            }
            Ok(mapa)
        });
        let mapa = r.map_err(error_motor)?;
        Ok(PyArray1::from_vec(py, mapa).reshape([1, 1, alto, ancho])?.into_any())
    }

    /// igual que `correr` desde una imagen en GRIS u8 (`H x W`, `1 x H x W` o `1 x 1 x H x W`) que vale por los tres
    /// canales (R=G=B): 1 byte por píxel de entrada en vez de 12. Mismos bits que `correr` con la imagen BGR normalizada
    /// con las constantes del det (`det::MEDIA`/`DESV`).
    fn correr_gris<'py>(&self, py: Python<'py>, gris: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let gris: Bound<'py, PyArrayDyn<u8>> = arreglo(&gris, "uint8", "una imagen en grises HxW")?;
        let (alto, ancho) = match gris.shape() {
            [h, w] | [1, h, w] | [1, 1, h, w] => (*h, *w),
            f => return Err(PyValueError::new_err(format!("forma {f:?}; se esperaba HxW, 1xHxW o 1x1xHxW"))),
        };
        self.correr_u8_comun(py, &gris, alto, ancho, true)
    }

    /// igual que `correr` desde una imagen BGR u8 HWC (`H x W x 3` o `1 x H x W x 3`) con la normalización plegada
    /// en la primera capa: 3 bytes por píxel de entrada en vez de 12.
    fn correr_bgr<'py>(&self, py: Python<'py>, img: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let img: Bound<'py, PyArrayDyn<u8>> = arreglo(&img, "uint8", "una imagen BGR HxWx3")?;
        let (alto, ancho) = match img.shape() {
            [h, w, 3] | [1, h, w, 3] => (*h, *w),
            f => return Err(PyValueError::new_err(format!("forma {f:?}; se esperaba HxWx3 o 1xHxWx3"))),
        };
        self.correr_u8_comun(py, &img, alto, ancho, false)
    }

    /// Suelta el detector y devuelve la memoria al sistema (el siguiente `correr` lo vuelve a compilar).
    /// otra llamada tiene el `Mutex` del det durante todo el det (sin GIL); esperarlo con el GIL tomado congelaba
    /// a todos los hilos de Python ese tiempo. Un `Mutex` envenenado se recupera: lo que guarda se suelta igual.
    fn liberar(&self, py: Python<'_>) -> PyResult<()> {
        // en el hijo de un `fork` el `Mutex` del det puede estar tomado por un hilo del padre que no existe
        mismo_proceso(self.pid, "Det")?;
        py.detach(|| {
            *self.det.lock().unwrap_or_else(|e| e.into_inner()) = None;
            rutinas::vaciar_reserva();
        });
        Ok(())
    }
}

impl Det {
    fn correr_u8_comun<'py>(&self, py: Python<'py>, a: &Bound<'py, PyArrayDyn<u8>>, alto: usize, ancho: usize, gris: bool) -> PyResult<Bound<'py, PyAny>> {
        // lo puso solo en `correr`; `correr_gris` y `correr_bgr` tomaban en el hijo de un `fork` el `Mutex` del
        // det que un hilo del padre tenía durante su llamada, y esperaban para siempre
        mismo_proceso(self.pid, "Det")?;
        validar_forma_det(alto, ancho).map_err(PyValueError::new_err)?;
        let n = if gris { alto * ancho } else { 3 * alto * ancho };
        let copia = copiar_u8(a, n, self.hilos)?;
        let r: Result<Vec<f32>, String> = py.detach(|| {
            let entrada = &copia.como_bytes()[..n];
            let mut g = self.det.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                let d = det::Det::cargar(&self.ruta, alto, ancho, det::ConfigDet::con_hilos(self.hilos))
                    .map_err(|e| format!("no se pudo preparar el detector: {e:?}"))?;
                CARGAS_DET.fetch_add(1, Ordering::Relaxed);
                *g = Some(d);
            }
            let d = g.as_mut().ok_or("detector ausente")?;
            if d.alto != alto || d.ancho != ancho {
                if let Err(e) = d.redimensionar(alto, ancho) {
                    *g = None;
                    return Err(format!("no se pudo cambiar el tamaño del detector: {e:?}"));
                }
                REDIMENSIONES_DET.fetch_add(1, Ordering::Relaxed);
                rutinas::recortar_reserva(TOPE_LIBRE_BYTES);
            }
            let d = g.as_mut().ok_or("detector ausente")?;
            // el mapa crece con la entrada (hasta 96 MiB): con `vec!` abortaba el proceso si no cabía
            let mut mapa = rutinas::memoria::ceros::<f32>(alto * ancho).map_err(|e| format!("det: mapa: {e}"))?;
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| if gris { d.ejecutar_gris(entrada, &mut mapa) } else { d.ejecutar_u8(entrada, &mut mapa) }));
            match r {
                Ok(r) => r.map_err(|e| format!("{e:?}"))?,
                Err(_) => {
                    *g = None;
                    return Err("pánico en el detector; se descartó y se recargará".to_string());
                }
            }
            Ok(mapa)
        });
        let mapa = r.map_err(error_motor)?;
        Ok(PyArray1::from_vec(py, mapa).reshape([1, 1, alto, ancho])?.into_any())
    }
}


/// Página completa en una llamada nativa: `Pagina(modelos).ocr(img_bgr, lado, dpi, pre, imagen)`.
///
/// Decodificación ya hecha por quien llama (píxeles BGR u8 HxWx3), det, cajas, recortes, rec, orientación, orden y
/// posproceso, todo en proceso y con el GIL suelto. Devuelve un dict con las líneas en píxeles de la imagen recibida
/// (o de la corregida si `pre=True`, que se devuelve con `imagen=True`).
/// Bandera de cancelación de una llamada a `Pagina.ocr`: se pasa como `cancelar=` y otro hilo llama a
/// `cancelar()`; la llamada termina en la siguiente página o línea con `RuntimeError("página: llamada cancelada")`.
#[pyclass(module = "tesela")]
struct Cancelacion {
    bandera: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[pymethods]
impl Cancelacion {
    #[new]
    fn nueva() -> Self {
        Cancelacion { bandera: Default::default() }
    }

    fn cancelar(&self) {
        self.bandera.store(true, Ordering::Relaxed);
    }

    #[getter]
    fn cancelada(&self) -> bool {
        self.bandera.load(Ordering::Relaxed)
    }
}

#[pyclass(module = "tesela")]
struct Pagina {
    motor: pagina::Motor,
}

fn caja_a_dict<'py>(py: Python<'py>, r: pagina::ResultadoPagina, ms_llamada: f64) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use pyo3::types::{PyDict, PyList, PyTuple};
    let d = PyDict::new(py);
    if let Some(e) = &r.error {
        // como `Det` y `Rec`; Legere reconoce las dos formas (`es_sin_memoria`)
        return Err(error_motor(format!("página: {e}")));
    }
    let n = r.lineas.len();
    let mut cajas = Vec::with_capacity(n * 4);
    let mut confs = Vec::with_capacity(n);
    let textos = PyList::empty(py);
    let detalles = PyList::empty(py);
    let mut dudosas = 0usize;
    let mut volteadas = 0usize;
    for l in &r.lineas {
        let e = pagina::post::envolvente(l);
        cajas.extend_from_slice(&e);
        confs.push(l.confianza);
        textos.append(&l.texto)?;
        if l.dudosa {
            dudosas += 1;
        }
        if l.volteada {
            volteadas += 1;
        }
        let det = PyList::empty(py);
        for x in &l.detalle {
            let t = PyTuple::new(
                py,
                [
                    PyList::new(py, &x.caracteres)?.into_any(),
                    PyArray1::from_vec(py, x.confianzas.clone()).into_any(),
                    PyArray1::from_vec(py, x.pasos.clone()).into_any(),
                    x.t.into_pyobject(py)?.into_any(),
                    x.ancho_lote.into_pyobject(py)?.into_any(),
                    x.ancho_contenido.into_pyobject(py)?.into_any(),
                    PyTuple::new(py, x.caja)?.into_any(),
                ],
            )?;
            det.append(t)?;
        }
        detalles.append(det)?;
    }
    d.set_item("alto", r.alto)?;
    d.set_item("ancho", r.ancho)?;
    d.set_item("det", (r.det_alto, r.det_ancho))?;
    d.set_item("cajas", PyArray1::from_vec(py, cajas).reshape([n, 4])?)?;
    d.set_item("confianzas", PyArray1::from_vec(py, confs))?;
    d.set_item("textos", textos)?;
    d.set_item("detalles", detalles)?;
    d.set_item("n_dudosas", dudosas)?;
    d.set_item("n_volteadas", volteadas)?;
    d.set_item("ms", r.ms)?;
    d.set_item("ms_llamada", ms_llamada)?;
    if let Some(p) = &r.pre {
        let pd = PyDict::new(py);
        pd.set_item("deskew_grados", p.deskew_grados)?;
        pd.set_item("skew", p.skew)?;
        pd.set_item("foto", p.foto)?;
        pd.set_item("ruido", p.ruido)?;
        pd.set_item("aplanado", p.aplanado)?;
        pd.set_item("niveles", p.niveles)?;
        pd.set_item("afilado", p.afilado)?;
        pd.set_item("rechazada", p.rechazada)?;
        pd.set_item("oscura", p.oscura)?;
        pd.set_item("lavada", p.lavada)?;
        pd.set_item("bajo_contraste", p.bajo_contraste)?;
        pd.set_item("tinta_tenue", p.tinta_tenue)?;
        pd.set_item("borrosa", p.borrosa)?;
        pd.set_item("ruidosa", p.ruidosa)?;
        pd.set_item("iluminacion_desigual", p.iluminacion_desigual)?;
        d.set_item("pre", pd)?;
    }
    if let Some(im) = r.imagen.filter(|i| !i.datos.is_empty()) {
        let a = PyArray1::from_vec(py, im.datos).reshape([im.alto, im.ancho, im.canales])?;
        d.set_item("imagen", a)?;
    }
    Ok(d)
}

#[pymethods]
impl Pagina {
    #[new]
    #[pyo3(signature = (modelos, hilos=8, umbral=0.5, foto=true, detalle=true))]
    fn nuevo(py: Python<'_>, modelos: std::path::PathBuf, hilos: isize, umbral: f32, foto: bool, detalle: bool) -> PyResult<Self> {
        let hilos = en_rango("hilos", hilos)?;
        let mut cfg = pagina::Config::nueva(modelos);
        cfg.trabajadores = hilos;
        cfg.det_hilos = hilos;
        cfg.umbral = umbral;
        cfg.foto = foto;
        cfg.detalle = detalle;
        cfg.en_vuelo = 1;
        cfg.det_trabajadores = 1;
        let motor = py.detach(|| pagina::Motor::nuevo(cfg)).map_err(|e| PyRuntimeError::new_err(format!("no se pudo preparar el motor de página: {e}")))?;
        Ok(Pagina { motor })
    }

    /// OCR de una página BGR u8 (`H x W x 3`). `lado`: lado de detección (0 = el adaptativo de 150 DPI, A4);
    /// `dpi`: de la imagen (para el pre); `pre`: preprocesado nativo; `imagen`: devolver la imagen corregida;
    /// `hilos`: hilos de esta llamada (0 = los del constructor).
    /// `plazo_ms`: plazo de esta llamada (0 = sin plazo); `cancelar`: una `Cancelacion` que otro hilo puede levantar.
    /// Al vencer o cancelarse, la llamada termina con `RuntimeError` sin matar el proceso.
    #[pyo3(signature = (img, lado=0, dpi=0, pre=false, imagen=false, hilos=0, estricto=false, plazo_ms=0, cancelar=None))]
    #[allow(clippy::too_many_arguments)]
    fn ocr<'py>(
        &self,
        py: Python<'py>,
        img: Bound<'py, PyAny>,
        lado: usize,
        dpi: u32,
        pre: bool,
        imagen: bool,
        hilos: isize,
        estricto: bool,
        plazo_ms: u64,
        cancelar: Option<PyRef<'py, Cancelacion>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let img: Bound<'py, PyArrayDyn<u8>> = arreglo(&img, "uint8", "una imagen BGR (por ejemplo la de cv2.imread; con PIL, np.asarray(img.convert('RGB'))[:, :, ::-1].copy())")?;
        let (alto, ancho) = match img.shape() {
            [h, w, 3] => (*h, *w),
            f => return Err(PyValueError::new_err(format!("forma {f:?}; se esperaba HxWx3 BGR u8 (3 canales; una imagen en grises o con alfa se convierte antes, p. ej. con cv2.cvtColor)"))),
        };
        if alto == 0 || ancho == 0 {
            return Err(PyValueError::new_err("la imagen está vacía (alto o ancho 0); ¿cv2.imread devolvió None por una ruta errónea?"));
        }
        if alto.saturating_mul(ancho) > 150_000_000 {
            return Err(PyValueError::new_err("tamaño de imagen fuera de rango (más de 150 Mpx)"));
        }
        // cancelada antes de llamar, ni se copia la imagen (hasta 450 MB con el GIL tomado)
        if let Some(m) = (pagina::Corte { plazo: None, cancelar: cancelar.as_ref().map(|c| c.bandera.clone()) }).vencido() {
            return Err(PyRuntimeError::new_err(format!("página: {m}")));
        }
        // hasta 450 MB; si no cabe es `MemoryError` (Legere lo trata como respaldo de memoria), no un aborto
        let datos: Vec<u8> = con_datos_c(&img, rutinas::memoria::copia)?.map_err(sin_memoria_py)?;
        if datos.len() != alto * ancho * 3 {
            return Err(PyValueError::new_err(format!("la imagen tiene {} bytes y se esperaban {}", datos.len(), alto * ancho * 3)));
        }
        let im = ocr::Imagen { alto, ancho, canales: 3, datos };
        let t0 = std::time::Instant::now();
        let e = pagina::Entrada { nombre: "memoria".to_string(), imagen: Some(im), lado, dpi, pre, devolver: imagen, estricto };
        let hilos = if hilos == 0 { self.motor.cfg().trabajadores } else { en_rango("hilos", hilos.min(TRABAJADORES_MAX as isize))? };
        let corte = pagina::Corte {
            plazo: (plazo_ms > 0).then(|| t0.checked_add(std::time::Duration::from_millis(plazo_ms))).flatten(),
            cancelar: cancelar.map(|c| c.bandera.clone()),
        };
        let res = py.detach(|| self.motor.procesar_cortable(vec![e], hilos, corte)).map_err(PyRuntimeError::new_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let r = res.paginas.into_iter().next().ok_or_else(|| PyRuntimeError::new_err("sin resultado"))?;
        caja_a_dict(py, r, ms)
    }

    /// Suelta los estados guardados de los trabajadores (det, búferes del rec) y las reservas de búferes, y devuelve la
    /// memoria al sistema.: antes soltaba solo los det; los búferes del rec de cada trabajador que alguna vez corrió
    /// (hasta 64 por llamada, más los de las llamadas simultáneas) y la reserva de tensores de UVDoc se quedaban.
    fn liberar(&self) {
        self.motor.soltar_estados();
        rutinas::vaciar_reserva();
        nucleo::vaciar_reserva_tensores();
    }

    /// Estados de trabajador guardados (diagnóstico): el máximo de trabajadores que corrieron a la vez.
    #[getter]
    fn estados(&self) -> usize {
        self.motor.estados()
    }
}

/// Contadores del proceso: compilaciones y cambios de tamaño del det, bytes del scratch del rec y estado de la reserva
/// de búferes grandes (`en_uso`, `libre`, aciertos y fallos), todo en bytes o conteos.
#[pyfunction]
fn contadores(py: Python<'_>) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    let (en_uso, libre, aciertos, fallos, pico) = rutinas::estado_reserva();
    d.set_item("det_cargas", CARGAS_DET.load(Ordering::Relaxed))?;
    d.set_item("det_redimensionados", REDIMENSIONES_DET.load(Ordering::Relaxed))?;
    d.set_item("rec_scratch_bytes", BYTES_TRABAJADORES.load(Ordering::Relaxed))?;
    d.set_item("reserva_en_uso_bytes", en_uso)?;
    d.set_item("reserva_libre_bytes", libre)?;
    d.set_item("reserva_pico_en_uso_bytes", pico)?;
    d.set_item("reserva_aciertos", aciertos)?;
    d.set_item("reserva_fallos", fallos)?;
    // el presupuesto de píxeles en vuelo del proceso; entre llamadas debe volver a 0 (un camino de error que no lo
    // devolviera dejaría esperando para siempre a las páginas que no caben)
    let v = pagina::vuelo::Presupuesto::global().estado();
    d.set_item("vuelo_usado_px", v.usado)?;
    d.set_item("vuelo_admitidas", v.admitidas)?;
    d.set_item("vuelo_esperando", v.esperando)?;
    Ok(d)
}

/// Devuelve al sistema los búferes libres de las reservas (la de las rutinas y la de tensores del ejecutor).
#[pyfunction]
fn liberar_memoria() {
    rutinas::vaciar_reserva();
    nucleo::vaciar_reserva_tensores();
}

/// banco de fallos de reserva desde Python, solo con la feature `inyeccion` (nunca en un build normal).
/// El asignador de `crates/inyeccion` y `_iny_armar(umbral, k, registrar)` / `_iny_desarmar()`: falla la
/// k-ésima reserva de al menos `umbral` bytes (lo usan las pruebas de inyección de fallos de la extensión).
#[cfg(feature = "inyeccion")]
mod banco_inyeccion {
    use pyo3::prelude::*;

    #[global_allocator]
    static ASIGNADOR: inyeccion::Inyector = inyeccion::Inyector;

    #[pyfunction]
    #[pyo3(signature = (umbral, k, registrar=false))]
    pub fn _iny_armar(umbral: usize, k: u64, registrar: bool) {
        inyeccion::armar(&inyeccion::Plan { umbral, k, azar_ppm: 0, semilla: 1, registrar, sitio: String::new() });
    }

    /// `(reservas contadas, fallos inyectados)` desde el último `_iny_armar`.
    #[pyfunction]
    pub fn _iny_desarmar() -> (u64, u64) {
        let c = inyeccion::desarmar();
        (c.contados, c.inyectados)
    }
}

#[pymodule]
fn tesela(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "inyeccion")]
    {
        m.add_function(wrap_pyfunction!(banco_inyeccion::_iny_armar, m)?)?;
        m.add_function(wrap_pyfunction!(banco_inyeccion::_iny_desarmar, m)?)?;
    }
    // quien carga la extensión (Legere) puede comprobar que es la versión que espera antes de usarla
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Rec>()?;
    m.add_class::<Det>()?;
    m.add_class::<Pagina>()?;
    m.add_class::<Cancelacion>()?;
    m.add_function(wrap_pyfunction!(contadores, m)?)?;
    m.add_function(wrap_pyfunction!(liberar_memoria, m)?)?;
    Ok(())
}

#[cfg(test)]
mod pruebas {
    #[test]
    fn conteos_fuera_de_rango_dan_valueerror_claro() {
        assert_eq!(rango_conteo("hilos", 1).unwrap(), 1);
        assert_eq!(rango_conteo("hilos", TRABAJADORES_MAX as isize).unwrap(), TRABAJADORES_MAX);
        for malo in [0, -1, isize::MIN, TRABAJADORES_MAX as isize + 1, isize::MAX] {
            let e = rango_conteo("hilos", malo).unwrap_err();
            assert!(e.contains("entre 1 y 64"), "{e}");
        }
    }

    use super::*;

    fn tarea_vacia() -> Arc<Tarea> {
        Arc::new(Tarea {
            entradas: Vec::new(),
            anchos: Vec::new(),
            orden: Vec::new(),
            siguiente: AtomicUsize::new(0),
            salidas: Mutex::new(Vec::new()),
            error: Mutex::new(None),
        })
    }

    /// un `Rec` o un `Det` usado en otro proceso (el hijo de un `fork`) es un error, no una espera sin fin.
    #[test]
    fn otro_proceso_es_error() {
        assert!(mismo_proceso(std::process::id(), "Rec").is_ok());
        // el texto del error se comprueba desde Python: formatear un `PyErr` pide el intérprete
        assert!(mismo_proceso(std::process::id().wrapping_add(1), "Det").is_err());
    }

    /// Dos trabajadores; el 0 muere (pánico fuera de `catch_unwind`) en su primera tanda. Ni esa tanda ni la siguiente
    /// pueden quedarse esperando para siempre: la siguiente debe dar «trabajador caído».
    #[test]
    fn un_trabajador_muerto_no_cuelga_la_tanda() {
        let mut envios = Vec::new();
        for k in 0..2 {
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                bucle_trabajador(rx, |_| {
                    if k == 0 {
                        panic!("inyectado: trabajador muerto");
                    }
                })
            });
            envios.push(tx);
        }
        let estado = Arc::new(Mutex::new(Estado { envios }));
        let tanda = |estado: Arc<Mutex<Estado>>| {
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let e = estado.lock().unwrap();
                let _ = tx.send(repartir_tanda(&e, &tarea_vacia(), 2));
            });
            rx.recv_timeout(std::time::Duration::from_secs(10))
        };
        let r1 = tanda(estado.clone()).expect("la tanda se colgó esperando al trabajador muerto");
        assert!(r1.is_ok() || r1 == Err("trabajador caído".to_string()), "{r1:?}");
        let r2 = tanda(estado).expect("la segunda tanda se colgó");
        assert_eq!(r2, Err("trabajador caído".to_string()));
    }

    /// el hilo de un trabajador que termina (su `Rec` se soltó) descuenta lo que tenía anotado.
    #[test]
    fn los_bytes_de_un_trabajador_que_termina_se_descuentan() {
        let (tx, rx) = channel::<Envio>();
        let h = std::thread::spawn(move || {
            let mut anotados = Anotados::default();
            bucle_trabajador(rx, |_| anotados.fijar(64 << 20));
        });
        repartir_tanda(&Estado { envios: vec![tx.clone()] }, &tarea_vacia(), 1).unwrap();
        assert!(BYTES_TRABAJADORES.load(Ordering::Relaxed) >= 64 << 20);
        drop(tx);
        h.join().unwrap();
        assert_eq!(BYTES_TRABAJADORES.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn forma_det_dentro_del_tope() {
        assert!(validar_forma_det(32, 32).is_ok());
        assert!(validar_forma_det(3200, 2560).is_ok());
        assert!(validar_forma_det(4096, 4096).is_ok());
    }

    #[test]
    fn forma_det_sobre_el_tope_da_error_claro() {
        let e = validar_forma_det(8192, 8192).unwrap_err();
        assert!(e.contains("supera el tope") && e.contains("67.1 Mpx"), "{e}");
        assert!(validar_forma_det(8192, 3104).is_err()); // 25.4 Mpx
        assert!(validar_forma_det(8192, 3072).is_ok()); // justo el tope
    }

    #[test]
    fn forma_det_invalida() {
        assert!(validar_forma_det(33, 64).is_err());
        assert!(validar_forma_det(0, 64).is_err());
        assert!(validar_forma_det(64, 8224).is_err());
    }
}
