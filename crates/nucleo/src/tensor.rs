use crate::error::{ErrorMotor, Resultado};

const ALINEACION: usize = 64;
/// Tope de elementos por tensor por defecto (4 GiB en f32): una forma hostil da error, nunca una reserva que pagine la
/// máquina. Se cambia con `TESELA_MAX_ELEMENTOS` o `fijar_max_elementos`.
const MAX_ELEMENTOS_DEFECTO: usize = 1 << 30;
/// Tope vigente; 0 = todavía no se leyó `TESELA_MAX_ELEMENTOS`.
static MAX_ELEMENTOS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tope de elementos por tensor: `TESELA_MAX_ELEMENTOS` si es un entero positivo, si no 2^30.
pub fn max_elementos() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let v = MAX_ELEMENTOS.load(Relaxed);
    if v != 0 {
        return v;
    }
    let n = entorno::var("MAX_ELEMENTOS").ok().and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(MAX_ELEMENTOS_DEFECTO);
    MAX_ELEMENTOS.store(n, Relaxed);
    n
}

/// Fija el tope de elementos por tensor para todo el proceso (mínimo 1).
pub fn fijar_max_elementos(n: usize) {
    MAX_ELEMENTOS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// Elementos de `forma` si un tensor de esa forma es aceptable: el volumen nominal (el producto con cada dimensión 0
/// contada como 1) no pasa de `max_elementos()`. Así ningún producto parcial de las dimensiones de un tensor válido
/// desborda ni pasa del tope, aunque el tensor tenga 0 elementos: `[2^40, 0, 5]` ya no existe, y nadie reserva
/// `2^40·5` al reducir su eje vacío. Las operaciones que calculan una forma de salida la comprueban con esto ANTES de
/// reservar.
pub fn comprobar_forma(forma: &[usize]) -> Resultado<usize> {
    let tope = max_elementos();
    let mut nominal = 1usize;
    let mut n = 1usize;
    for &d in forma {
        nominal = match nominal.checked_mul(d.max(1)) {
            Some(v) if v <= tope => v,
            _ => return Err(ErrorMotor::Entrada(format!("forma demasiado grande: {forma:?} (tope de {tope} elementos por tensor)"))),
        };
        // n <= nominal: no desborda
        n *= d;
    }
    Ok(n)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
    I8,
    U8,
    I64,
    /// Solo para el oráculo de doble precisión (`ops_f64`); el onnx nunca lo declara.
    F64,
}

impl DType {
    pub fn bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::BF16 => 2,
            DType::I8 | DType::U8 => 1,
            DType::I64 | DType::F64 => 8,
        }
    }

    /// Tipo de almacenamiento para un código de `TensorProto.DataType` de ONNX. El motor guarda solo dos familias:
    /// f32 (f32, f16, bf16, f64: se ensanchan o estrechan al cargar) e i64 (todos los enteros y bool).
    pub fn desde_onnx(codigo: i32) -> Option<DType> {
        match codigo {
            1 | 10 | 11 | 16 => Some(DType::F32),
            2..=7 | 9 | 12 | 13 => Some(DType::I64),
            _ => None,
        }
    }
}

/// Disposición declarada de un tensor 4D. El tensor solo la anota; reordenar es cosa de las rutinas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Layout {
    #[default]
    Nchw,
    /// Canales en bloques de 16: [N, C/16, H, W, 16].
    Nchwc16,
    Nhwc,
}

use std::sync::Arc;

/// Los datos se comparten entre clones (`Arc`) y se copian al escribir (`Arc::make_mut`): clonar un tensor es O(1).
/// Búfer cuyo primer elemento queda en una dirección múltiplo de 64 B (línea de caché y registro AVX-512).
/// Sin `unsafe`: se reserva de más y se usa la parte alineada. El montículo no se mueve al mover el `Vec`.
struct Alineado<T: Reserva> {
    v: Vec<T>,
    desfase: usize,
    n: usize,
    /// ficha del nodo en que se contó en el presupuesto (0 = sin contexto, no se contó).
    ficha: u64,
}

/// Reserva de búferes grandes de f32 liberados, para no pedir memoria fresca al sistema (y pagar sus fallos de página)
/// en cada tensor intermedio: un búfer que se libera se reutiliza para el siguiente tensor del mismo tamaño. Es el
/// equivalente práctico de un plan de memoria por vida útil: el total retenido nunca pasa de `TOPE_RESERVA`.
pub trait Reserva: Copy + Default + 'static {
    /// El valor que llena lo reutilizado en el banco de aislamiento.
    #[cfg(feature = "veneno")]
    fn veneno(byte: u8) -> Self;

    /// ¿Pasa por la reserva? Redondea el tamaño de los búferes grandes a su clase.
    const EN_RESERVA: bool = false;

    fn tomar(_total: usize) -> Option<Vec<Self>> {
        None
    }
    fn devolver(_v: Vec<Self>) {}
}

impl Reserva for f64 {
    #[cfg(feature = "veneno")]
    fn veneno(byte: u8) -> f64 {
        f64::from_ne_bytes([byte; 8])
    }
}
impl Reserva for i64 {
    #[cfg(feature = "veneno")]
    fn veneno(byte: u8) -> i64 {
        i64::from_ne_bytes([byte; 8])
    }

    const EN_RESERVA: bool = true;

    fn tomar(total: usize) -> Option<Vec<i64>> {
        if total < MIN_RESERVA || TOPE_RESERVA.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return None;
        }
        let clase = clase_de(total);
        let mut l = libres().lock().ok()?;
        let v = l.por_clase_i64.get_mut(&clase)?.pop()?;
        l.bytes -= v.len() * 8;
        entorno::saneado::desenvenenar(v.as_ptr(), v.len());
        Some(v)
    }

    fn devolver(v: Vec<i64>) {
        if v.len() < MIN_RESERVA || clase_de(v.len()) != v.len() {
            return;
        }
        let tope = TOPE_RESERVA.load(std::sync::atomic::Ordering::Relaxed);
        let m = crate::presupuesto::tope_activo().unwrap_or_else(crate::presupuesto::max_memoria);
        let tope = tope.min((m / FRACCION_RESERVA) as usize);
        if let Ok(mut l) = libres().lock()
            && l.bytes + v.len() * 8 <= tope
            && cupo_libre(&mut l.por_clase_i64, v.len())
        {
            l.bytes += v.len() * 8;
            entorno::saneado::envenenar(v.as_ptr(), v.len());
            l.por_clase_i64.entry(v.len()).or_default().push(v);
        }
    }
}

/// Elementos mínimos (f32) para que un búfer pase por la reserva.
/// bajó de 64 K a 8 K elementos: los tensores de 32 a 256 KB (swin2sr: ~370 por inferencia) volvían al montículo del
/// sistema en cada nodo y costaban ~3000 faltas de página por inferencia.
const MIN_RESERVA: usize = 1 << 13;
/// Redondeo de tamaño (elementos) de los búferes de la reserva desde `GRANDE_RESERVA`.
const CLASE_RESERVA: usize = 1 << 14;
/// Entre `MIN_RESERVA` y este tamaño la clase es más fina (`CLASE_CHICA`) para no inflar los búferes medianos.
const GRANDE_RESERVA: usize = 1 << 16;
const CLASE_CHICA: usize = 1 << 11;

/// Tamaño (elementos) de la clase de un búfer de `total` elementos (`total >= MIN_RESERVA`).
fn clase_de(total: usize) -> usize {
    let c = if total < GRANDE_RESERVA { CLASE_CHICA } else { CLASE_RESERVA };
    total.div_ceil(c) * c
}

/// Sitio para un búfer más de la clase, sin abortar: esto corre al soltar un tensor y `handle_alloc_error` tumbaría el proceso
/// (la frontera de pánicos no lo ataja). Sin memoria para la contabilidad, el búfer no se retiene, y soltarlo alivia la falta.
fn cupo_libre<T>(mapa: &mut std::collections::HashMap<usize, Vec<Vec<T>>>, clase: usize) -> bool {
    mapa.try_reserve(1).is_ok() && mapa.entry(clase).or_default().try_reserve(1).is_ok()
}
/// Con un tope de memoria abierto, la reserva retiene a lo sumo esta fracción de él.
pub const FRACCION_RESERVA: u64 = 16;
/// Bytes máximos retenidos en la reserva.
static TOPE_RESERVA: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1 << 30);

#[derive(Default)]
struct Libres {
    por_clase: std::collections::HashMap<usize, Vec<Vec<f32>>>,
    /// lo mismo para los tensores i64 (máscaras booleanas): 2 MB de ceros frescos costaban 270 us por tensor.
    por_clase_i64: std::collections::HashMap<usize, Vec<Vec<i64>>>,
    bytes: usize,
}

fn libres() -> &'static std::sync::Mutex<Libres> {
    static L: std::sync::OnceLock<std::sync::Mutex<Libres>> = std::sync::OnceLock::new();
    L.get_or_init(Default::default)
}

/// Fija los bytes máximos que retiene la reserva de búferes (0 la desactiva y la vacía).
pub fn fijar_tope_reserva_tensores(bytes: usize) {
    TOPE_RESERVA.store(bytes, std::sync::atomic::Ordering::Relaxed);
    if bytes == 0 {
        vaciar_reserva_tensores();
    }
}

/// Bytes que retiene ahora la reserva de búferes (diagnóstico).
pub fn bytes_reserva_tensores() -> usize {
    libres().lock().map(|l| l.bytes).unwrap_or(0)
}

/// Suelta los búferes retenidos más grandes hasta que queden a lo sumo `bytes` (al abrir una ejecución con tope
/// M, lo que dejaron las llamadas anteriores queda en M/16).
pub fn recortar_reserva_tensores(bytes: usize) {
    if let Ok(mut l) = libres().lock() {
        while l.bytes > bytes {
            let mayor32 = l.por_clase.keys().max().copied();
            let mayor64 = l.por_clase_i64.keys().max().copied();
            if mayor32.is_none() && mayor64.is_none() {
                break;
            }
            if mayor32.unwrap_or(0) >= mayor64.unwrap_or(0) {
                let clase = mayor32.unwrap_or(0);
                match l.por_clase.get_mut(&clase).and_then(|v| v.pop()) {
                    Some(v) => l.bytes -= v.len() * 4,
                    None => {
                        l.por_clase.remove(&clase);
                    }
                }
            } else {
                let clase = mayor64.unwrap_or(0);
                match l.por_clase_i64.get_mut(&clase).and_then(|v| v.pop()) {
                    Some(v) => l.bytes -= v.len() * 8,
                    None => {
                        l.por_clase_i64.remove(&clase);
                    }
                }
            }
        }
    }
}

/// Suelta todos los búferes retenidos.
pub fn vaciar_reserva_tensores() {
    if let Ok(mut l) = libres().lock() {
        l.por_clase.clear();
        l.por_clase_i64.clear();
        l.bytes = 0;
    }
}

impl Reserva for f32 {
    #[cfg(feature = "veneno")]
    fn veneno(byte: u8) -> f32 {
        f32::from_ne_bytes([byte; 4])
    }

    const EN_RESERVA: bool = true;

    fn tomar(total: usize) -> Option<Vec<f32>> {
        if total < MIN_RESERVA || TOPE_RESERVA.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return None;
        }
        let clase = clase_de(total);
        let mut l = libres().lock().ok()?;
        let v = l.por_clase.get_mut(&clase)?.pop()?;
        l.bytes -= v.len() * 4;
        entorno::saneado::desenvenenar(v.as_ptr(), v.len());
        Some(v)
    }

    fn devolver(v: Vec<f32>) {
        if v.len() < MIN_RESERVA || clase_de(v.len()) != v.len() {
            return;
        }
        let tope = TOPE_RESERVA.load(std::sync::atomic::Ordering::Relaxed);
        // lo retenido no es de ningún tensor y el presupuesto no lo ve; con un tope de memoria abierto en este hilo
        // la reserva no crece más allá de 1/16 de él (el pico real queda en 1.25 × el tope; sin tope, 1 GiB como siempre).
        // fuera de una ejecución (las salidas se sueltan después, en quien llama) vale el tope del proceso
        // (`TESELA_MAX_MEMORIA`); antes, ahí no había más tope que el global y cada llamada dejaba su salida retenida.
        let m = crate::presupuesto::tope_activo().unwrap_or_else(crate::presupuesto::max_memoria);
        let tope = tope.min((m / FRACCION_RESERVA) as usize);
        if let Ok(mut l) = libres().lock()
            && l.bytes + v.len() * 4 <= tope
            && cupo_libre(&mut l.por_clase, v.len())
        {
            l.bytes += v.len() * 4;
            entorno::saneado::envenenar(v.as_ptr(), v.len());
            l.por_clase.entry(v.len()).or_default().push(v);
        }
    }
}

impl<T: Reserva> Drop for Alineado<T> {
    fn drop(&mut self) {
        crate::presupuesto::devolver_bufer((self.v.len() * std::mem::size_of::<T>()) as u64, self.ficha);
        #[cfg(feature = "veneno")]
        if let Some(b) = entorno::veneno::byte() {
            self.v.fill(T::veneno(b));
        }
        T::devolver(std::mem::take(&mut self.v));
    }
}

impl<T: Reserva> Alineado<T> {
    fn nuevo(n: usize) -> Resultado<Alineado<T>> {
        Self::crear(n, true)
    }

    /// Con `poner_ceros = false`, un búfer reciclado de la reserva conserva su contenido anterior (valores f32
    /// válidos pero arbitrarios): solo para quien escribe TODOS los elementos antes de leerlos.
    fn crear(n: usize, poner_ceros: bool) -> Resultado<Alineado<T>> {
        let tam = std::mem::size_of::<T>();
        let extra = ALINEACION / tam;
        let total = n + extra;
        let largo = if total >= MIN_RESERVA && T::EN_RESERVA { clase_de(total) } else { total };
        // el búfer cuenta en el presupuesto de la ejecución de este hilo ANTES de reservarse (antes, la salida de un
        // nodo se contaba al volver: un nodo podía reservar el tope por tensor con cualquier TESELA_MAX_MEMORIA).
        let bytes = (largo * tam) as u64;
        let ficha = crate::presupuesto::cargar_bufer(bytes)?;
        #[cfg_attr(not(feature = "veneno"), allow(unused_mut))]
        let mut v: Vec<T> = if let Some(mut v) = T::tomar(total) {
            if poner_ceros {
                v.fill(T::default());
            }
            v
        } else {
            let mut v: Vec<T> = Vec::new();
            if v.try_reserve_exact(largo).is_err() {
                crate::presupuesto::devolver_bufer(bytes, ficha);
                return Err(ErrorMotor::Ejecucion(format!("sin memoria para {n} elementos")));
            }
            v.resize(largo, T::default());
            v
        };
        let dir = v.as_ptr() as usize;
        let falta = (ALINEACION - dir % ALINEACION) % ALINEACION;
        // Los tipos usados (f32, i64) tienen alineación 4 u 8, que divide a `falta`.
        let desfase = falta / tam;
        // en el banco, lo que no debería leerse lleva veneno: todo si es sin iniciar; si no, lo que queda fuera de `n`.
        #[cfg(feature = "veneno")]
        if let Some(b) = entorno::veneno::byte() {
            let x = T::veneno(b);
            if poner_ceros {
                v[..desfase].fill(x);
                v[desfase + n..].fill(x);
            } else {
                v.fill(x);
            }
        }
        // la holgura de alineación no es de nadie; bajo ASan queda envenenada (`entorno::saneado`).
        if !poner_ceros {
            entorno::saneado::sin_iniciar(v.as_ptr().wrapping_add(desfase), n);
        }
        entorno::saneado::envenenar(v.as_ptr(), desfase);
        entorno::saneado::envenenar(v.as_ptr().wrapping_add(desfase + n), v.len() - desfase - n);
        Ok(Alineado { v, desfase, n, ficha })
    }

    fn dir(&self) -> usize {
        self.v.as_ptr() as usize + self.desfase * std::mem::size_of::<T>()
    }

    fn datos(&self) -> &[T] {
        &self.v[self.desfase..self.desfase + self.n]
    }

    fn datos_mut(&mut self) -> &mut [T] {
        let (d, n) = (self.desfase, self.n);
        &mut self.v[d..d + n]
    }
}

impl<T: Reserva> Clone for Alineado<T> {
    fn clone(&self) -> Self {
        // Copia al escribir de un tensor compartido: la frontera de la ejecución atrapa el pánico (sin memoria o
        // presupuesto agotado) y lo devuelve como error.
        let mut nuevo = Alineado::nuevo(self.n).unwrap_or_else(|e| panic!("copia de un tensor compartido: {e}"));
        nuevo.datos_mut().copy_from_slice(self.datos());
        nuevo
    }
}

#[derive(Clone)]
enum Datos {
    F32(Arc<Alineado<f32>>),
    F64(Arc<Alineado<f64>>),
    I64(Arc<Alineado<i64>>),
}

#[derive(Clone)]
pub struct Tensor {
    forma: Dims,
    strides: Dims,
    dtype: DType,
    layout: Layout,
    datos: Datos,
}

/// Huella de un tensor que NO retiene su búfer: dice si otro tensor es este mismo (el mismo búfer, todavía vivo,
/// en la misma dirección y con la misma forma) sin mantenerlo vivo. Para cachés que se guardan entre llamadas: un clon
/// del tensor dejaba vivo su búfer (una activación del tamaño de la entrada) hasta la llamada siguiente.
pub struct Huella {
    datos: HuellaDatos,
    dir: usize,
    forma: Dims,
}

enum HuellaDatos {
    F32(std::sync::Weak<Alineado<f32>>),
    F64(std::sync::Weak<Alineado<f64>>),
    I64(std::sync::Weak<Alineado<i64>>),
}

impl Huella {
    /// ¿`t` es el tensor de esta huella? Falso si el búfer original ya se soltó (su dirección pudo reutilizarse).
    pub fn es(&self, t: &Tensor) -> bool {
        let mismo = match (&self.datos, &t.datos) {
            (HuellaDatos::F32(w), Datos::F32(a)) => std::ptr::eq(w.as_ptr(), Arc::as_ptr(a)) && w.strong_count() > 0,
            (HuellaDatos::F64(w), Datos::F64(a)) => std::ptr::eq(w.as_ptr(), Arc::as_ptr(a)) && w.strong_count() > 0,
            (HuellaDatos::I64(w), Datos::I64(a)) => std::ptr::eq(w.as_ptr(), Arc::as_ptr(a)) && w.strong_count() > 0,
            _ => false,
        };
        mismo && self.dir == t.direccion() && self.forma.como_slice() == t.forma()
    }

    /// ¿Sigue vivo el búfer del tensor original?
    pub fn viva(&self) -> bool {
        match &self.datos {
            HuellaDatos::F32(w) => w.strong_count() > 0,
            HuellaDatos::F64(w) => w.strong_count() > 0,
            HuellaDatos::I64(w) => w.strong_count() > 0,
        }
    }
}

/// Lista corta de dimensiones: hasta `DIMS_EN_LINEA` ejes viven dentro del tensor (sin pedir memoria al sistema por cada
/// forma y cada stride; un tensor pequeño se crea y se clona muchas veces por inferencia).
const DIMS_EN_LINEA: usize = 6;

#[derive(Clone)]
enum Dims {
    EnLinea([usize; DIMS_EN_LINEA], u8),
    Monton(Vec<usize>),
}

impl Dims {
    fn desde(v: &[usize]) -> Dims {
        if v.len() <= DIMS_EN_LINEA {
            let mut a = [0usize; DIMS_EN_LINEA];
            a[..v.len()].copy_from_slice(v);
            Dims::EnLinea(a, v.len() as u8)
        } else {
            Dims::Monton(v.to_vec())
        }
    }

    /// Strides contiguos de `forma` (igual que `strides_contiguos`).
    fn contiguos(forma: &[usize]) -> Dims {
        if forma.len() <= DIMS_EN_LINEA {
            let mut a = [1usize; DIMS_EN_LINEA];
            for i in (0..forma.len().saturating_sub(1)).rev() {
                a[i] = a[i + 1].saturating_mul(forma[i + 1]);
            }
            Dims::EnLinea(a, forma.len() as u8)
        } else {
            Dims::Monton(strides_contiguos(forma))
        }
    }

    fn como_slice(&self) -> &[usize] {
        match self {
            Dims::EnLinea(a, n) => &a[..*n as usize],
            Dims::Monton(v) => v,
        }
    }
}

/// Número de elementos; `None` si desborda.
pub fn elementos(forma: &[usize]) -> Option<usize> {
    forma.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
}

pub fn strides_contiguos(forma: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; forma.len()];
    for i in (0..forma.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1].saturating_mul(forma[i + 1]);
    }
    s
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor({:?} {:?} {:?})", self.dtype, self.forma(), self.layout)
    }
}

impl Tensor {
    fn comprobar(forma: &[usize]) -> Resultado<usize> {
        comprobar_forma(forma)
    }

    fn armar(forma: &[usize], dtype: DType, datos: Datos) -> Tensor {
        Tensor { forma: Dims::desde(forma), strides: Dims::contiguos(forma), dtype, layout: Layout::Nchw, datos }
    }

    pub fn ceros_f32(forma: &[usize]) -> Resultado<Tensor> {
        let n = Self::comprobar(forma)?;
        Ok(Self::armar(forma, DType::F32, Datos::F32(Arc::new(Alineado::nuevo(n)?))))
    }

    /// Como `ceros_f32`, pero un búfer reciclado conserva sus valores anteriores (f32 válidos, arbitrarios): solo para
    /// quien escribe todos los elementos antes de leerlos. Ahorra la pasada de ceros (un hilo) sobre cada activación.
    pub fn sin_iniciar_f32(forma: &[usize]) -> Resultado<Tensor> {
        let n = Self::comprobar(forma)?;
        Ok(Self::armar(forma, DType::F32, Datos::F32(Arc::new(Alineado::crear(n, false)?))))
    }

    /// Como `sin_iniciar_f32` (la versión f64 de `ops_ref` la genera `ops_f64` reemplazando `f32` por `f64`).
    pub fn sin_iniciar_f64(forma: &[usize]) -> Resultado<Tensor> {
        let n = Self::comprobar(forma)?;
        Ok(Self::armar(forma, DType::F64, Datos::F64(Arc::new(Alineado::crear(n, false)?))))
    }

    pub fn ceros_f64(forma: &[usize]) -> Resultado<Tensor> {
        let n = Self::comprobar(forma)?;
        Ok(Self::armar(forma, DType::F64, Datos::F64(Arc::new(Alineado::nuevo(n)?))))
    }

    pub fn desde_f64(forma: &[usize], datos: &[f64]) -> Resultado<Tensor> {
        let mut t = Self::ceros_f64(forma)?;
        if t.len() != datos.len() {
            return Err(ErrorMotor::Entrada(format!("la forma {forma:?} pide {} elementos y hay {}", t.len(), datos.len())));
        }
        t.f64s_mut().copy_from_slice(datos);
        Ok(t)
    }

    /// Mismos valores en doble precisión (los f32 se ensanchan sin pérdida); el resto de tipos queda igual.
    pub fn a_f64(&self) -> Resultado<Tensor> {
        match &self.datos {
            Datos::F32(a) => {
                let v: Vec<f64> = a.datos().iter().map(|&x| x as f64).collect();
                Ok(Self::desde_f64(self.forma(), &v)?.con_layout(self.layout))
            }
            _ => Ok(self.clone()),
        }
    }

    /// Como `ceros_i64`, pero un búfer reciclado conserva sus valores anteriores: solo para quien escribe TODOS los elementos
    /// antes de leerlos (máscaras: Cast, Not, Equal).
    pub fn sin_iniciar_i64(forma: &[usize]) -> Resultado<Tensor> {
        let n = Self::comprobar(forma)?;
        Ok(Self::armar(forma, DType::I64, Datos::I64(Arc::new(Alineado::crear(n, false)?))))
    }

    pub fn ceros_i64(forma: &[usize]) -> Resultado<Tensor> {
        let n = Self::comprobar(forma)?;
        Ok(Self::armar(forma, DType::I64, Datos::I64(Arc::new(Alineado::nuevo(n)?))))
    }

    pub fn desde_f32(forma: &[usize], datos: &[f32]) -> Resultado<Tensor> {
        let mut t = Self::ceros_f32(forma)?;
        if t.len() != datos.len() {
            return Err(ErrorMotor::Entrada(format!(
                "la forma {forma:?} pide {} elementos y hay {}",
                t.len(),
                datos.len()
            )));
        }
        t.f32s_mut().copy_from_slice(datos);
        Ok(t)
    }

    pub fn desde_i64(forma: &[usize], datos: &[i64]) -> Resultado<Tensor> {
        let mut t = Self::ceros_i64(forma)?;
        if t.len() != datos.len() {
            return Err(ErrorMotor::Entrada(format!(
                "la forma {forma:?} pide {} elementos y hay {}",
                t.len(),
                datos.len()
            )));
        }
        t.i64s_mut().copy_from_slice(datos);
        Ok(t)
    }

    pub fn escalar_f32(x: f32) -> Tensor {
        Self::desde_f32(&[], &[x]).expect("escalar")
    }

    /// Huella que reconoce este tensor sin retener su búfer (ver `Huella`).
    pub fn huella(&self) -> Huella {
        let datos = match &self.datos {
            Datos::F32(a) => HuellaDatos::F32(Arc::downgrade(a)),
            Datos::F64(a) => HuellaDatos::F64(Arc::downgrade(a)),
            Datos::I64(a) => HuellaDatos::I64(Arc::downgrade(a)),
        };
        Huella { datos, dir: self.direccion(), forma: self.forma.clone() }
    }

    pub fn forma(&self) -> &[usize] {
        self.forma.como_slice()
    }
    pub fn strides(&self) -> &[usize] {
        self.strides.como_slice()
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn con_layout(mut self, l: Layout) -> Tensor {
        self.layout = l;
        self
    }
    pub fn rango(&self) -> usize {
        self.forma.como_slice().len()
    }
    pub fn len(&self) -> usize {
        match &self.datos {
            Datos::F32(a) => a.n,
            Datos::F64(a) => a.n,
            Datos::I64(a) => a.n,
        }
    }
    /// Bytes de los datos según su almacenamiento (los enteros y bool viven en i64): lo que cuenta el presupuesto.
    pub fn bytes_datos(&self) -> u64 {
        let (n, b) = match &self.datos {
            Datos::F32(a) => (a.n, 4),
            Datos::F64(a) => (a.n, 8),
            Datos::I64(a) => (a.n, 8),
        };
        (n as u64).saturating_mul(b)
    }
    pub fn es_vacio(&self) -> bool {
        self.len() == 0
    }

    /// Dirección del primer elemento (para comprobar la alineación).
    pub fn direccion(&self) -> usize {
        match &self.datos {
            Datos::F32(a) => a.dir(),
            Datos::F64(a) => a.dir(),
            Datos::I64(a) => a.dir(),
        }
    }

    pub fn f32s(&self) -> &[f32] {
        match &self.datos {
            Datos::F32(a) => a.datos(),
            _ => &[],
        }
    }

    pub fn f32s_mut(&mut self) -> &mut [f32] {
        match &mut self.datos {
            Datos::F32(a) => Arc::make_mut(a).datos_mut(),
            _ => &mut [],
        }
    }

    pub fn f64s(&self) -> &[f64] {
        match &self.datos {
            Datos::F64(a) => a.datos(),
            _ => &[],
        }
    }

    pub fn f64s_mut(&mut self) -> &mut [f64] {
        match &mut self.datos {
            Datos::F64(a) => Arc::make_mut(a).datos_mut(),
            _ => &mut [],
        }
    }

    pub fn exigir_f64(&self) -> Resultado<&[f64]> {
        match &self.datos {
            Datos::F64(a) => Ok(a.datos()),
            _ => Err(ErrorMotor::Ejecucion(format!("se esperaba f64 y el tensor es {:?}", self.dtype))),
        }
    }

    pub fn i64s(&self) -> &[i64] {
        match &self.datos {
            Datos::I64(a) => a.datos(),
            _ => &[],
        }
    }

    pub fn i64s_mut(&mut self) -> &mut [i64] {
        match &mut self.datos {
            Datos::I64(a) => Arc::make_mut(a).datos_mut(),
            _ => &mut [],
        }
    }

    pub fn exigir_f32(&self) -> Resultado<&[f32]> {
        match &self.datos {
            Datos::F32(a) => Ok(a.datos()),
            _ => Err(ErrorMotor::Ejecucion(format!("se esperaba f32 y el tensor es {:?}", self.dtype))),
        }
    }

    pub fn exigir_i64(&self) -> Resultado<&[i64]> {
        match &self.datos {
            Datos::I64(a) => Ok(a.datos()),
            _ => Err(ErrorMotor::Ejecucion(format!("se esperaba i64 y el tensor es {:?}", self.dtype))),
        }
    }

    /// Mismos datos con otra forma (mismo número de elementos).
    pub fn con_forma(mut self, forma: &[usize]) -> Resultado<Tensor> {
        if comprobar_forma(forma).ok() != Some(self.len()) {
            return Err(ErrorMotor::Ejecucion(format!("no se puede cambiar {:?} a {forma:?}", self.forma())));
        }
        self.forma = Dims::desde(forma);
        self.strides = Dims::contiguos(forma);
        Ok(self)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn alineado_a_64() {
        for n in [0usize, 1, 7, 16, 1000] {
            let t = Tensor::ceros_f32(&[n]).unwrap();
            assert_eq!(t.direccion() % 64, 0);
            assert_eq!(t.f32s().len(), n);
            let u = Tensor::ceros_i64(&[n]).unwrap();
            assert_eq!(u.direccion() % 64, 0);
        }
    }

    #[test]
    fn clon_conserva_datos_y_alineacion() {
        let t = Tensor::desde_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let c = t.clone();
        assert_eq!(c.f32s(), t.f32s());
        assert_eq!(c.direccion() % 64, 0);
        assert_eq!(c.strides(), &[3, 1]);
    }

    #[test]
    fn forma_incoherente_es_error() {
        assert!(Tensor::desde_f32(&[2, 2], &[1.0]).is_err());
        assert!(Tensor::ceros_f32(&[usize::MAX, 2]).is_err());
        assert!(Tensor::ceros_f32(&[1 << 30, 1 << 30]).is_err());
        assert!(Tensor::ceros_f32(&[(1 << 30) + 1]).is_err());
    }

    /// un tensor de 0 elementos con dimensiones enormes ya no existe (sus productos parciales reservaban TB).
    #[test]
    fn cero_elementos_con_dimensiones_enormes_es_error() {
        assert!(Tensor::ceros_f32(&[1 << 40, 0, 5]).is_err());
        assert!(Tensor::ceros_i64(&[0, 1 << 31]).is_err());
        assert!(Tensor::desde_f32(&[1 << 62, 0], &[]).is_err());
        assert!(Tensor::ceros_f32(&[0]).unwrap().con_forma(&[1 << 40, 0]).is_err());
        assert_eq!(Tensor::ceros_f32(&[0, 3, 1 << 20]).unwrap().len(), 0);
        assert_eq!(comprobar_forma(&[0, 1 << 30]).unwrap(), 0);
        assert!(comprobar_forma(&[2, 1 << 30]).is_err());
        assert!(comprobar_forma(&[usize::MAX, 0, usize::MAX]).is_err());
    }

    #[test]
    fn cambio_de_forma() {
        let t = Tensor::desde_i64(&[4], &[1, 2, 3, 4]).unwrap().con_forma(&[2, 2]).unwrap();
        assert_eq!(t.forma(), &[2, 2]);
        assert!(t.clone().con_forma(&[3]).is_err());
        assert_eq!(t.exigir_i64().unwrap(), &[1, 2, 3, 4]);
        assert!(t.exigir_f32().is_err());
    }
}

#[cfg(test)]
fn guardia_reserva() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod reserva_i64 {
    use super::*;

    #[test]
    fn el_i64_reciclado_pasa_por_la_reserva_y_ceros_i64_sigue_en_ceros() {
        let _g = guardia_reserva();
        fijar_tope_reserva_tensores(1 << 30);
        vaciar_reserva_tensores();
        let forma = [64, 64, 64];
        {
            let mut t = Tensor::sin_iniciar_i64(&forma).unwrap();
            t.i64s_mut().fill(7);
        }
        assert!(bytes_reserva_tensores() >= 262_144 * 8, "el búfer i64 no volvió a la reserva");
        // el reciclado de ceros_i64 se pone a cero aunque el anterior tuviera 7
        let t = Tensor::ceros_i64(&forma).unwrap();
        assert!(t.i64s().iter().all(|&v| v == 0));
        drop(t);
        let t = Tensor::sin_iniciar_i64(&forma).unwrap();
        assert_eq!(t.len(), 262_144);
        drop(t);
        recortar_reserva_tensores(0);
        assert_eq!(bytes_reserva_tensores(), 0);
        vaciar_reserva_tensores();
    }
}

#[cfg(test)]
mod clases_reserva {
    use super::*;

    #[test]
    fn clase_de_en_los_bordes() {
        let (m, g, ch, cg) = (MIN_RESERVA, GRANDE_RESERVA, CLASE_CHICA, CLASE_RESERVA);
        assert_eq!((m, g), (8192, 65536));
        assert_eq!(clase_de(8191), 8192); // por debajo del mínimo (no entra, pero la función es total)
        assert_eq!(clase_de(8192), 8192);
        assert_eq!(clase_de(8193), 8192 + ch);
        assert_eq!(clase_de(65535), 65536);
        assert_eq!(clase_de(65536), 65536);
        assert_eq!(clase_de(65537), 65536 + cg);
        for t in (m..4 * g).step_by(997).chain([m, m + 1, g - 1, g, g + 1, 3 * g, 3 * g + 1]) {
            let c = clase_de(t);
            let paso = if t < g { ch } else { cg };
            assert!(c >= t && c - t < paso, "t={t} c={c}");
            assert_eq!(c % paso, 0);
            assert_eq!(clase_de(c), c, "la clase es punto fijo (devolver la reconoce): t={t}");
        }
    }

    #[test]
    fn tomar_y_devolver_respetan_el_tope_y_los_minimos() {
        let _g = guardia_reserva();
        fijar_tope_reserva_tensores(1 << 30);
        vaciar_reserva_tensores();
        // por debajo del mínimo no pasa por la reserva
        <f32 as Reserva>::devolver(vec![0.0; 8191]);
        <f32 as Reserva>::devolver(vec![0.0; 4096]);
        assert_eq!(bytes_reserva_tensores(), 0);
        // un tamaño que no es clase no se retiene
        <f32 as Reserva>::devolver(vec![0.0; 8193]);
        <f32 as Reserva>::devolver(vec![0.0; 65537]);
        assert_eq!(bytes_reserva_tensores(), 0);
        // clases exactas sí
        <f32 as Reserva>::devolver(vec![0.0; 8192]);
        <f32 as Reserva>::devolver(vec![0.0; 65536]);
        assert_eq!(bytes_reserva_tensores(), (8192 + 65536) * 4);
        let v = <f32 as Reserva>::tomar(8100 + 92).expect("clase 8192");
        assert_eq!(v.len(), 8192);
        assert!(<f32 as Reserva>::tomar(8193).is_none());
        assert_eq!(bytes_reserva_tensores(), 65536 * 4);
        // tope: con tope menor que el búfer no se retiene; con 0 no se toma
        vaciar_reserva_tensores();
        fijar_tope_reserva_tensores(8192 * 4 - 1);
        <f32 as Reserva>::devolver(vec![0.0; 8192]);
        assert_eq!(bytes_reserva_tensores(), 0);
        fijar_tope_reserva_tensores(8192 * 4 * 2);
        for _ in 0..5 {
            <f32 as Reserva>::devolver(vec![0.0; 8192]);
        }
        assert!(bytes_reserva_tensores() <= 8192 * 4 * 2, "{}", bytes_reserva_tensores());
        fijar_tope_reserva_tensores(0);
        assert_eq!(bytes_reserva_tensores(), 0);
        assert!(<f32 as Reserva>::tomar(8192).is_none());
        fijar_tope_reserva_tensores(1 << 30);
        vaciar_reserva_tensores();
    }

    #[test]
    fn un_bufer_reciclado_nunca_sale_como_ceros_sin_ponerlo_a_cero() {
        let _g = guardia_reserva();
        fijar_tope_reserva_tensores(1 << 30);
        vaciar_reserva_tensores();
        // tamaños en la zona fina (8 K a 64 K), en el borde y en la zona gruesa
        for n in [8000usize, 8192, 9000, 30_000, 65_000, 70_000, 200_000] {
            {
                let mut t = Tensor::sin_iniciar_f32(&[n]).unwrap();
                t.f32s_mut().fill(7.0);
                let mut u = Tensor::sin_iniciar_i64(&[n]).unwrap();
                u.i64s_mut().fill(7);
            }
            let t = Tensor::ceros_f32(&[n]).unwrap();
            assert!(t.f32s().iter().all(|&v| v == 0.0), "ceros_f32 n={n}");
            drop(t);
            let u = Tensor::ceros_i64(&[n]).unwrap();
            assert!(u.i64s().iter().all(|&v| v == 0), "ceros_i64 n={n}");
        }
        vaciar_reserva_tensores();
    }
}
