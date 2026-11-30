//! Pipeline de página y planificador.
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use det::{ConfigDet, Det};
use ocr::cv::resize::redimensionar_lineal;
use ocr::det::{Caja, EntradaDet, ParamsDet, cajas_desde_mapa};
use ocr::rec::{ALTO_REC, ancho_a_alto_48, recortar_caja};
use ocr::{Imagen, ctc};

use crate::cache::{self, CacheRec};
use crate::espacios;
use crate::ori::Orientacion;
use crate::vuelo::{Presupuesto, Reserva, Turno};

pub const UMBRAL_VOLTEO: f32 = 0.9;
pub const RATIO_MIN_VOLTEO: f64 = 2.0;
pub const MARGEN_VOLTEO: f32 = 0.05;
pub const UMBRAL_RESCATE: f32 = 0.6;
pub const PISO_RESCATE: f32 = 0.85;
pub const RATIO_MIN_RESCATE: f64 = 1.2;
const ANCHO_MIN_REC: usize = 8;
const ANCHO_TOPE_REC: usize = 1600;
/// Ancho de la linea de calentamiento del rec (toca pesos y buferes antes de la primera linea real).
const ANCHO_CALENTAMIENTO: usize = 640;
/// Tope de líneas (cajas tras partir en las reglas) de una página, por defecto (`TESELA_MAX_CAJAS`).: el det da a
/// lo sumo 1000 cajas más las rescatadas, pero `partir_en_reglas` multiplica cada una; una página de renglones cruzados
/// por reglas dio 2943 líneas (6.2 s). La página más densa del banco de 40 tiene 126.
pub const MAX_CAJAS: usize = 4000;
/// Tope de los píxeles de todos los recortes de una página, en veces los píxeles de la página (`TESELA_MAX_RECORTES`).
/// cajas anidadas (anillos de texto concéntricos) suman 12-22 veces la página; la más cargada del banco, 0.47.
pub const MAX_RECORTES: f64 = 4.0;
/// Piso del tope de recortes (píxeles): en páginas chicas unas pocas cajas solapadas pueden pasar de 4 veces la página.
const PISO_RECORTES: f64 = 4.0e6;
/// Tope de píxeles de la entrada del det de una página (el de `Det.correr` en `py`). Con `lado` enorme el det corría a
/// la resolución de la imagen: 150 Mpx pedían 6.6 GB. Legere llega como mucho a 2560 de lado (6.6 Mpx).
pub const MAX_PIXELES_DET: usize = 24 * 1024 * 1024;
/// Tope del lado de la entrada del det (el de `Det.correr` en `py`). Sin él, una imagen de 3x262140 con `lado` enorme
/// pasaba el tope de píxeles y el det corría a 32x262144 (el lado corto sube a 32): 2 GB.
pub const MAX_LADO_DET: usize = 8192;
/// Bytes del mapa del det que un trabajador conserva entre páginas: cubre el lado techo por defecto (2560, unos
/// 18 MiB en A4); un mapa mayor (lado pedido hasta `MAX_LADO_DET`) se suelta tras su página.
const MAPA_RETENIDO: usize = 32 << 20;

fn tope_de_entorno<T: std::str::FromStr + PartialOrd + Default>(nombre: &str, defecto: T) -> T {
    entorno::var(nombre).ok().and_then(|v| v.trim().parse::<T>().ok()).filter(|v| *v > T::default()).unwrap_or(defecto)
}

/// Escala de la imagen a la entrada del det: el lado `limite`, sin agrandar y sin pasar de `MAX_LADO_DET` ni de
/// `MAX_PIXELES_DET`.
fn escala_det(limite: usize, alto: usize, ancho: usize) -> f64 {
    let e = (limite.min(MAX_LADO_DET) as f64 / alto.max(ancho).max(1) as f64).min(1.0);
    e.min((MAX_PIXELES_DET as f64 / (alto.max(1) as f64 * ancho.max(1) as f64)).sqrt())
}

/// Píxeles que tendrá el recorte de `caja` (sus lados, como en `recortar_caja`), sin recortar.
fn px_recorte(caja: &Caja) -> f64 {
    let d = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]) as f64).hypot((a[1] - b[1]) as f64);
    let ancho = d(caja[0], caja[1]).max(d(caja[2], caja[3])).max(1.0);
    let alto = d(caja[0], caja[3]).max(d(caja[1], caja[2])).max(1.0);
    ancho * alto
}

/// Ancho del lienzo del rec. Legere rellena cada línea hasta el lienzo de su lote; el relleno (ceros = gris medio tras la
/// normalización) cambia lo que lee el rec en el borde derecho.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lienzo {
    /// Ancho exacto de la línea, sin relleno.
    Exacto,
    /// El lienzo del lote de Legere (`agrupar_con_relleno`): igual que Legere.
    Lote,
    /// El lienzo de la propia línea en la rejilla de 64 columnas (sin depender de las otras líneas).
    Propio,
    /// El ancho de la línea más `n` columnas.
    Extra(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modo {
    /// Sin volteo de línea.
    Off,
    /// Solo el rescate de líneas flojas (lectura volteada si la directa tiene confianza < 0.6).
    Rescate,
    /// Clasificador textline_ori (en `ejecutor`) sobre los recortes con ancho >= 2 altos, más el rescate.
    Completo,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub modelos: PathBuf,
    pub trabajadores: usize,
    /// Páginas en proceso a la vez (0 = automático).
    pub en_vuelo: usize,
    /// Hilos del det por página (1 = un hilo por trabajador; más = latencia de una página).
    pub det_hilos: usize,
    pub lado_min: usize,
    pub dpi_min: usize,
    pub lado_techo: usize,
    /// Lado fijo del det (0 = el adaptativo de Legere).
    pub lado_fijo: usize,
    pub ori: Modo,
    pub espacios: bool,
    pub umbral: f32,
    /// Formas distintas de det que cada trabajador conserva (cada una tiene sus búferes).
    pub det_cache: usize,
    /// Trabajadores que pueden tomar páginas (det): cada uno guarda un det con sus búferes. 0 = todos.
    pub det_trabajadores: usize,
    /// Lado de detección por ruta (el que Legere calcula con el DPI de la página); manda sobre el adaptativo.
    pub lados: std::collections::HashMap<String, usize>,
    /// Ajuste vertical del recorte a la banda de tinta (`ajustar_vertical` de Legere).
    pub ajuste_vertical: bool,
    /// Orden de lectura XY-cut (si no, el orden de detección: arriba-abajo).
    pub ordenar: bool,
    /// Des-guionado de fin de renglón (`post.fusion`).
    pub fusionar: bool,
    /// Parte las cajas en las reglas verticales que las cruzan (`partir_en_reglas`).
    pub partir_reglas: bool,
    /// Lienzo del rec (cuánto relleno de ceros a la derecha recibe cada línea).
    pub lienzo: Lienzo,
    /// Tamaño de lote del rec de Legere `equilibrado` (solo para calcular los lienzos).
    pub lote_rec: usize,
    /// Calienta el rec en el hilo preparador (solo con >= 4 hilos disponibles). Medido: sin ganancia, apagado por defecto.
    pub calentar: bool,
    /// Directorio del caché en disco del rec compilado (None = sin caché). Por defecto `TESELA_CACHE`.
    pub cache: Option<PathBuf>,
    /// Preprocesado de Legere en Rust (`crates/pre`): ingesta al tope de trabajo, deskew, ruido, fondo y afilado.
    pub pre: bool,
    /// Con `pre`: las fotos de página (fondo oscuro alrededor) pasan por UVDoc si hay `uvdoc.onnx` en la carpeta de modelos.
    pub foto: bool,
    /// Precisión del rec: f32, bf16 o int8. Por defecto `TESELA_PRECISION`; sin ella, bf16 si la CPU tiene AVX512_BF16 y f32 si no
    /// (`--precision f32` vuelve a f32). Con bf16/int8 no se usa el caché de planes.
    pub precision: rapido::Precision,
    /// Archivo lateral de pesos INT8 del rec (ligado por sha256). Por defecto `TESELA_INT8_LATERAL`, o `<rec>.int8` junto al modelo.
    pub lateral_int8: Option<PathBuf>,
    /// Tope (MB) de la caché exacta de la lectura del rec por línea (0 = apagada, el defecto). Ver `cache.rs`.
    pub cache_rec_mb: usize,
    /// Guarda en cada línea la lectura por carácter (`Lineas::detalle`) para armar palabras fuera.
    pub detalle: bool,
    /// Líneas de una página como mucho; más es un error de la página (`TESELA_MAX_CAJAS`, defecto `MAX_CAJAS`).
    pub max_cajas: usize,
    /// Píxeles de todos los recortes de una página como mucho, en veces los de la página (`TESELA_MAX_RECORTES`).
    pub max_recortes: f64,
    /// Presupuesto de píxeles en vuelo: por defecto el del proceso (`TESELA_MAX_PIXELES_VUELO`), compartido por
    /// todas las llamadas a la vez. Ver `vuelo.rs`.
    pub presupuesto: Arc<Presupuesto>,
    /// Pruebas del planificador sin modelos: páginas y líneas simuladas.
    #[cfg(test)]
    pub(crate) simular: Option<Arc<pruebas::Simulacion>>,
}

impl Config {
    pub fn nueva(modelos: PathBuf) -> Config {
        Config {
            modelos,
            trabajadores: 8,
            en_vuelo: 0,
            det_hilos: 1,
            lado_min: 960,
            dpi_min: 150,
            lado_techo: 2560,
            lado_fijo: 0,
            ori: Modo::Completo,
            espacios: true,
            pre: false,
            foto: true,
            detalle: false,
            cache_rec_mb: 0, // opt-in (`--cache-rec MB`): en escaneos casi no acierta
            umbral: 0.5,
            det_cache: 1,
            det_trabajadores: 3,
            lados: std::collections::HashMap::new(),
            ajuste_vertical: true,
            ordenar: true,
            fusionar: true,
            partir_reglas: true,
            lienzo: Lienzo::Lote,
            lote_rec: 8,
            calentar: false,
            cache: cache_de_entorno(None),
            precision: precision_por_defecto(rapido::precision_de_env()),
            lateral_int8: entorno::var_os("INT8_LATERAL").filter(|v| !v.is_empty()).map(PathBuf::from),
            max_cajas: tope_de_entorno("MAX_CAJAS", MAX_CAJAS),
            max_recortes: tope_de_entorno("MAX_RECORTES", MAX_RECORTES),
            presupuesto: Presupuesto::global(),
            #[cfg(test)]
            simular: None,
        }
    }
    fn en_vuelo_efectivo(&self) -> usize {
        if self.en_vuelo > 0 { self.en_vuelo } else { (self.trabajadores * 3).div_ceil(4).clamp(2, 6) }
    }
}

#[derive(Clone, Debug)]
pub struct Lineas {
    pub caja: Caja,
    pub texto: String,
    pub confianza: f32,
    pub volteada: bool,
    /// Marcada por el filtro de dudosas (`post.filtrar`); las dudosas van al final de la página.
    pub dudosa: bool,
    /// Lectura CTC por carácter de cada detección que forma la línea (una, o varias si el des-guionado las unió). Solo con
    /// `Config::detalle`; vacío si no (el consumidor arma las palabras con ellas, como `construir_palabras` de Legere).
    pub detalle: Vec<Detalle>,
}

/// Lectura carácter a carácter de una detección: lo que Legere necesita para las cajas de palabra.
#[derive(Clone, Debug)]
pub struct Detalle {
    /// Envolvente `[x0, y0, x1, y1]` de la caja detectada.
    pub caja: [f64; 4],
    pub caracteres: Vec<String>,
    pub confianzas: Vec<f32>,
    /// Paso de tiempo de cada carácter (los espacios insertados llevan el punto medio de sus vecinos).
    pub pasos: Vec<f64>,
    /// Pasos de tiempo totales de la salida del rec.
    pub t: usize,
    pub ancho_lote: usize,
    pub ancho_contenido: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ResultadoPagina {
    pub ruta: String,
    pub alto: usize,
    pub ancho: usize,
    pub det_alto: usize,
    pub det_ancho: usize,
    pub lineas: Vec<Lineas>,
    pub error: Option<String>,
    /// Desde que un trabajador toma la página hasta que termina su última línea.
    pub ms: f64,
    /// Con `Entrada::pre`: lo que el preprocesado nativo hizo a la página.
    pub pre: Option<InfoPre>,
    /// Con `Entrada::devolver`: la imagen sobre la que están expresadas las cajas (tras el pre).
    pub imagen: Option<Imagen>,
}

/// Qué hizo el preprocesado nativo (para armar la `Transformacion` de Legere).
#[derive(Clone, Debug, Default)]
pub struct InfoPre {
    /// Grados aplicados por el deskew (`-skew` si corrió; 0 si no).
    pub deskew_grados: f64,
    pub foto: bool,
    pub ruido: bool,
    pub aplanado: bool,
    pub niveles: bool,
    pub afilado: bool,
    /// Banderas del diagnóstico nativo que el pre no sabe tratar (la página sale como si la receta no aplicara).
    pub skew: f64,
    /// Con `Entrada::estricto`: la página queda para el camino de siempre (no se leyó).
    pub rechazada: bool,
    /// Banderas del diagnóstico nativo (para quien las quiera en su diagnóstico).
    pub oscura: bool,
    pub lavada: bool,
    pub bajo_contraste: bool,
    pub tinta_tenue: bool,
    pub borrosa: bool,
    pub ruidosa: bool,
    pub iluminacion_desigual: bool,
}

/// Una página para `Motor::procesar`: un archivo (`imagen: None`, se decodifica desde `nombre`) o píxeles ya en memoria.
#[derive(Clone)]
pub struct Entrada {
    pub nombre: String,
    pub imagen: Option<Imagen>,
    /// Lado de detección (0 = el de la `Config`: por `lados[nombre]` o adaptativo).
    pub lado: usize,
    /// DPI de la imagen (0 = 300) para el pre.
    pub dpi: u32,
    /// Corre el preprocesado nativo sobre esta página (además de `Config::pre`).
    pub pre: bool,
    /// Devuelve la imagen corregida en `ResultadoPagina::imagen`.
    pub devolver: bool,
    /// Con `pre`: solo corrige las páginas que el pre nativo trata igual que el de Legere (sin foto, sin oscura, lavada,
    /// bajo contraste, tinta tenue ni borrosa); las demás vuelven sin leer, con `InfoPre::rechazada`.
    pub estricto: bool,
}

impl Entrada {
    pub fn ruta(nombre: &str) -> Entrada {
        Entrada { nombre: nombre.to_string(), imagen: None, lado: 0, dpi: 0, pre: false, devolver: false, estricto: false }
    }
}

/// Segundos acumulados por etapa (suma sobre todos los trabajadores).
#[derive(Clone, Debug, Default)]
pub struct Tiempos {
    pub decodificar: f64,
    pub pre: f64,
    pub det_redim: f64,
    pub det_red: f64,
    pub det_post: f64,
    pub recorte: f64,
    pub norm: f64,
    pub rec: f64,
    pub ctc: f64,
    pub espacios: f64,
    pub ori: f64,
    pub revoltear: f64,
    pub espera: f64,
    pub det_construir: f64,
    pub lineas: usize,
    pub volteadas: usize,
    pub det_nuevos: usize,
}

impl Tiempos {
    fn suma(&mut self, o: &Tiempos) {
        self.decodificar += o.decodificar;
        self.pre += o.pre;
        self.det_redim += o.det_redim;
        self.det_red += o.det_red;
        self.det_post += o.det_post;
        self.recorte += o.recorte;
        self.norm += o.norm;
        self.rec += o.rec;
        self.ctc += o.ctc;
        self.espacios += o.espacios;
        self.ori += o.ori;
        self.revoltear += o.revoltear;
        self.espera += o.espera;
        self.det_construir += o.det_construir;
        self.lineas += o.lineas;
        self.volteadas += o.volteadas;
        self.det_nuevos += o.det_nuevos;
    }
}

pub struct Resultado {
    pub paginas: Vec<ResultadoPagina>,
    pub tiempos: Tiempos,
    pub pared: f64,
    /// Segundos de trabajo útil sumados sobre los trabajadores (sin esperar).
    pub ocupado: f64,
    /// Estado final de la caché del rec: (entradas, bytes, aciertos, fallos, descartes).
    pub cache_rec: cache::Resumen,
}

/// Lo que el hilo preparador deja listo mientras la primera página se decodifica y se detecta: el rec compilado, su
/// tabla de caracteres y, si se pide, el clasificador de orientación.
struct RecListo {
    /// Identidad del modelo (hash de sus bytes) para la clave de la caché.
    id: cache::Clave,
    plan: rapido::Plan,
    tabla: Vec<String>,
    clases: usize,
    ori: Option<Orientacion>,
}

/// Valor que un hilo produce una vez y otros esperan (el rec compilado).
struct Listo<T> {
    valor: Mutex<Option<Result<Arc<T>, String>>>,
    aviso: Condvar,
}

impl<T> Listo<T> {
    fn nuevo() -> Listo<T> {
        Listo { valor: Mutex::new(None), aviso: Condvar::new() }
    }
    fn poner(&self, v: Result<Arc<T>, String>) {
        if let Ok(mut g) = self.valor.lock() {
            *g = Some(v);
        }
        self.aviso.notify_all();
    }
    fn esperar(&self) -> Result<Arc<T>, String> {
        let mut g = self.valor.lock().map_err(|_| "estado envenenado".to_string())?;
        loop {
            if let Some(v) = g.as_ref() {
                return v.clone();
            }
            g = self.aviso.wait(g).map_err(|_| "estado envenenado".to_string())?;
        }
    }
}

/// Corte de una llamada: un plazo y una bandera que otro hilo puede levantar. Cooperativo: se mira antes
/// de abrir cada página y de leer cada línea (unos ms de trabajo cada una), así que quien llama recupera el control sin
/// matar el proceso; lo que ya estaba en curso termina su página o su línea.
#[derive(Clone, Debug, Default)]
pub struct Corte {
    pub plazo: Option<Instant>,
    pub cancelar: Option<Arc<AtomicBool>>,
}

impl Corte {
    /// El motivo, si la llamada ya no debe seguir.
    pub fn vencido(&self) -> Option<&'static str> {
        if self.cancelar.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Some("llamada cancelada");
        }
        if self.plazo.is_some_and(|p| Instant::now() >= p) {
            return Some("plazo de la llamada vencido");
        }
        None
    }

    /// Los límites de una ejecución del `ejecutor` dentro de esta llamada (UVDoc): los del entorno, con el plazo que
    /// quede de la llamada si es más corto y su bandera de cancelación.
    pub fn limites(&self) -> nucleo::presupuesto::Limites {
        let mut lim = nucleo::presupuesto::Limites::del_entorno();
        if let Some(p) = self.plazo {
            let resta = p.saturating_duration_since(Instant::now());
            lim.plazo = Some(lim.plazo.map_or(resta, |d| d.min(resta)));
        }
        lim.cancelar = self.cancelar.clone();
        lim
    }
}

struct Compartido {
    cfg: Config,
    corte: Corte,
    /// Páginas a las que el corte les dejó líneas sin leer: terminan con error, no con un texto a medias.
    cortadas: Vec<AtomicBool>,
    rec: Listo<RecListo>,
    /// Trabajadores del rec ya calentados por el preparador (con sus búferes tocados).
    calientes: Mutex<Vec<rapido::Trabajador>>,
    det_ruta: PathBuf,
    uvdoc: Arc<crate::uvdoc::Perezoso<crate::uvdoc::Uvdoc>>,
    norm_tabla: Vec<f32>,
    rutas: Vec<String>,
    /// Píxeles ya en memoria (se toman una vez) y opciones por página.
    entradas: Vec<Mutex<Option<Imagen>>>,
    lados_entrada: Vec<usize>,
    dpis: Vec<u32>,
    pre_entrada: Vec<bool>,
    devolver: Vec<bool>,
    estricto: Vec<bool>,
    cache_rec: Arc<CacheRec>,
    /// Estados de trabajador que sobreviven entre llamadas (solo en el motor persistente).
    pool: Option<Arc<Mutex<Vec<Trabajador>>>>,
}

fn rutas_de(c: &Compartido, i: usize) -> String {
    c.rutas[i].clone()
}

struct PaginaEnCurso {
    idx: usize,
    img: Imagen,
    cajas: Vec<Caja>,
    /// Recortes ya ajustados (uno por caja); la línea que los lee los toma.
    recortes: Mutex<Vec<Option<Imagen>>>,
    /// Ancho del lienzo del rec de cada línea (0 = a su ancho exacto).
    lienzos: Vec<usize>,
    lineas: Mutex<Vec<Option<Lineas>>>,
    restantes: AtomicUsize,
    t0: Instant,
    det_dim: (usize, usize),
    info_pre: Option<InfoPre>,
    /// Píxeles que la página tiene reservados en el presupuesto; se sueltan al terminarla (`Ctx::terminar`).
    reserva: Mutex<Option<Reserva>>,
    /// una línea cuya reserva no cupo. La página termina con este error en vez de salir sin esa línea.
    sin_memoria: Mutex<Option<String>>,
}

impl PaginaEnCurso {
    fn soltar_reserva(&self) -> Option<Reserva> {
        self.reserva.lock().ok().and_then(|mut g| g.take())
    }
}

/// Una página que se abre con su reserva (si ya se sabía su tamaño) o sin ella (un archivo: la pide en cuanto lee su
/// cabecera), y su turno en la fila del presupuesto si ya esperaba.
enum Tarea {
    Pagina(usize, Option<Reserva>, Option<Turno>),
    Linea(Arc<PaginaEnCurso>, usize),
    /// Página de una llamada ya cortada, que sale de la cola sin admitirse.
    Cortada(usize, &'static str, Option<Turno>),
}

/// Lo que puede salir de abrir una página.
enum Fallo {
    /// La página termina con este error.
    Error(String),
    /// Su cabecera dice `px` píxeles y no caben en el presupuesto: vuelve a la cola, con su tamaño ya sabido.
    NoCabe(u64),
}

impl From<String> for Fallo {
    fn from(e: String) -> Fallo {
        Fallo::Error(e)
    }
}

/// el corte de la llamada entre las etapas de una página. Antes se miraba solo al abrirla y en cada
/// línea: una página de 150 Mpx sin DPI pasaba segundos en el pre sin mirarlo.
fn mirar_corte(c: &Compartido) -> Result<(), Fallo> {
    c.corte.vencido().map_or(Ok(()), |m| Err(Fallo::Error(m.into())))
}

/// Espera de un trabajador cuya página no cabe: el presupuesto lo sueltan también otras llamadas, que no avisan a esta
/// cola, así que se vuelve a mirar cada tanto (solo mientras haya una página esperando presupuesto).
const ESPERA_PRESUPUESTO: std::time::Duration = std::time::Duration::from_millis(2);

struct Estado {
    lineas: VecDeque<(Arc<PaginaEnCurso>, usize)>,
    /// Páginas por abrir: primero las que esperan presupuesto, por su número de turno; después las demás, en orden.
    paginas: VecDeque<usize>,
    /// Píxeles de cada página, si ya se saben (en memoria, o un archivo cuya cabecera ya se leyó).
    costos: Vec<Option<u64>>,
    /// Turno en la fila del presupuesto de cada página que espera.
    turnos: Vec<Option<Turno>>,
    en_vuelo: usize,
    terminadas: usize,
    total: usize,
    /// Un trabajador murió por un pánico fuera de `catch_unwind`: los demás salen en vez de esperar su trabajo.
    abortado: bool,
}

struct Cola {
    estado: Mutex<Estado>,
    aviso: Condvar,
    max_vuelo: usize,
}

/// al soltar el det viejo antes de construir el nuevo, sus búferes pasan a la reserva de `rutinas`; tras el cambio lo
/// libre que pase de esto se devuelve al sistema (lo retenido sigue acotado).
const RESERVA_TRAS_DET: usize = 4 << 20;

pub struct Trabajador {
    rec: Option<Arc<RecListo>>,
    tr: Option<rapido::Trabajador>,
    dets: Vec<((usize, usize, usize), Det)>,
    mapa: Vec<f32>,
    tensor: Vec<f32>,
    tr_ori: Option<rapido::Trabajador>,
    t: Tiempos,
}

fn multiplo_32(v: usize, escala: f64) -> usize {
    let truncado = (v as f64 * escala) as i64 as f64;
    let m = ((truncado / 32.0).round_ties_even() as i64) * 32;
    m.max(32) as usize
}

/// Lado de detección de la página: el piso del perfil, subido para no detectar bajo `dpi_min` DPI (A4 si no hay DPI).
pub fn limite_deteccion(cfg: &Config) -> usize {
    if cfg.lado_fijo > 0 {
        return cfg.lado_fijo;
    }
    if cfg.dpi_min == 0 {
        return cfg.lado_min;
    }
    let objetivo = (11.69f64 * cfg.dpi_min as f64).ceil() as usize;
    cfg.lado_min.max(objetivo.min(cfg.lado_techo))
}

/// Cajas definitivas y sus recortes ya ajustados: parte las cajas horizontales en las reglas verticales
/// (`partir_en_reglas`), recorta por perspectiva y ajusta a la banda de tinta (`ajustar_vertical`).
///
/// Topes de la página (documento hostil): más de `max_cajas` líneas, o recortes que sumen más de `max_recortes`
/// veces los píxeles de la página, son un error de la página. Las cajas del det se suman antes de recortar nada (el
/// costo de la página hostil es el del det); las piezas de `partir_en_reglas` se cuentan antes de reservarlas.
///
/// `cortar` se mira antes de cada caja: hasta `max_cajas` recortes de una página grande suman segundos.
fn preparar_recortes(cfg: &Config, img: &Imagen, cajas: Vec<Caja>, cortar: &dyn Fn() -> Option<&'static str>) -> Result<(Vec<Caja>, Vec<Option<Imagen>>), String> {
    if cajas.len() > cfg.max_cajas {
        return Err(format!("la página pasa de {} líneas (TESELA_MAX_CAJAS): el det dio {} cajas", cfg.max_cajas, cajas.len()));
    }
    let tope_px = (cfg.max_recortes * img.alto as f64 * img.ancho as f64).max(PISO_RECORTES);
    let pasado = || format!("los recortes de la página pasan de {} veces sus píxeles (TESELA_MAX_RECORTES): cajas anidadas o solapadas", cfg.max_recortes);
    if cajas.iter().map(px_recorte).sum::<f64>() > tope_px {
        return Err(pasado());
    }
    let mut px = 0f64;
    let mut gastar = |caja: &Caja| -> Result<(), String> {
        px += px_recorte(caja);
        if px > tope_px {
            return Err(pasado());
        }
        Ok(())
    };
    let mut salida_cajas = Vec::with_capacity(cajas.len());
    let mut salida_rc = Vec::with_capacity(cajas.len());
    let mut poner = |caja: Caja, rc: Option<Imagen>| -> Result<(), String> {
        if salida_cajas.len() >= cfg.max_cajas {
            return Err(format!("la página pasa de {} líneas (TESELA_MAX_CAJAS)", cfg.max_cajas));
        }
        let rc = rc.map(|r| if cfg.ajuste_vertical { crate::recorte::ajustar_vertical(r, crate::recorte::MARGEN_TINTA) } else { r });
        salida_cajas.push(caja);
        salida_rc.push(rc);
        Ok(())
    };
    for caja in cajas {
        if let Some(m) = cortar() {
            return Err(m.into());
        }
        gastar(&caja)?;
        let rc = recorte_o_sin_memoria(img, &caja)?;
        if cfg.partir_reglas && !crate::recorte::es_vertical(&caja) {
            if let Some(piezas) = rc.as_ref().and_then(|r| crate::recorte::partir_en_reglas(&caja, r)) {
                drop(rc);
                for p in piezas {
                    gastar(&p)?;
                    let r = recorte_o_sin_memoria(img, &p)?;
                    poner(p, r)?;
                }
                continue;
            }
        }
        poner(caja, rc)?;
    }
    Ok((salida_cajas, salida_rc))
}

/// El recorte de la caja, o `None` si su geometría no da recorte (la línea queda vacía, como antes).: que el
/// recorte no quepa en memoria NO es una línea vacía (sería texto perdido en silencio) sino el error de la página.
fn recorte_o_sin_memoria(img: &Imagen, caja: &Caja) -> Result<Option<Imagen>, String> {
    match recortar_caja(img, caja) {
        Ok(r) => Ok(Some(r)),
        Err(e @ ocr::Error::SinMemoria(_)) => Err(format!("recorte: {e}")),
        Err(_) => Ok(None),
    }
}

/// Lienzo de cada recorte según los lotes de Legere (`_lotes` + `_partir_por_pixeles`).
fn lienzos_de(recortes: &[Option<Imagen>], lienzo: Lienzo, lote: usize) -> Vec<usize> {
    let ratios: Vec<f64> = recortes.iter().map(|r| r.as_ref().map_or(1.0, |r| r.ancho as f64 / r.alto.max(1) as f64)).collect();
    match lienzo {
        Lienzo::Exacto => vec![0; ratios.len()],
        Lienzo::Lote => {
            let mut lienzos = vec![0usize; ratios.len()];
            for (idx, ancho) in ocr::rec::agrupar_con_relleno(&ratios, lote, 3200) {
                for i in idx {
                    lienzos[i] = ancho;
                }
            }
            lienzos
        }
        Lienzo::Propio => ratios.iter().map(|&r| ocr::rec::ancho_lote_bucket(r)).collect(),
        Lienzo::Extra(n) => recortes
            .iter()
            .map(|r| r.as_ref().map_or(0, |r| ancho_a_alto_48(r.alto, r.ancho).saturating_add(n).min(ANCHO_TOPE_REC)))
            .collect(),
    }
}

fn rot180(r: &Imagen) -> Imagen {
    let mut d = r.clone();
    let n = r.ancho * r.alto;
    for i in 0..n {
        let j = n - 1 - i;
        d.datos[i * 3..i * 3 + 3].copy_from_slice(&r.datos[j * 3..j * 3 + 3]);
    }
    d
}

struct Lectura {
    texto: String,
    confianza: f32,
    detalle: Option<Detalle>,
}

fn finalizar(texto: String, confs: &[f32], detalle: Option<Detalle>) -> Lectura {
    if confs.is_empty() || texto.trim().is_empty() {
        return Lectura { texto: String::new(), confianza: 0.0, detalle: None };
    }
    Lectura { texto, confianza: confs.iter().sum::<f32>() / confs.len() as f32, detalle }
}

impl Trabajador {
    fn det_para(&mut self, c: &Compartido, alto: usize, ancho: usize) -> Result<(), String> {
        let clave = (alto, ancho, c.cfg.det_hilos);
        if let Some(p) = self.dets.iter().position(|(k, _)| *k == clave) {
            let e = self.dets.remove(p);
            self.dets.insert(0, e);
            return Ok(());
        }
        self.dets.truncate(c.cfg.det_cache.max(1) - 1);
        let t = Instant::now();
        let d = Det::cargar(&c.det_ruta, alto, ancho, ConfigDet::desde_entorno(c.cfg.det_hilos)).map_err(|e| format!("det {alto}x{ancho}: {e:?}"))?;
        self.t.det_construir += t.elapsed().as_secs_f64();
        self.t.det_nuevos += 1;
        self.dets.insert(0, (clave, d));
        self.dets.truncate(c.cfg.det_cache.max(1));
        rutinas::recortar_reserva(RESERVA_TRAS_DET);
        Ok(())
    }

    /// Decodifica, redimensiona, detecta y saca las cajas. Las líneas las reparte la cola.
    ///
    /// Presupuesto: con `reserva` la página ya está admitida (su tamaño se sabía). Sin ella (un archivo que aún no
    /// se leyó) la reserva se pide en cuanto la cabecera da las dimensiones, antes de reservar los píxeles, con `turno`;
    /// si no cabe, sale `Fallo::NoCabe` y la página vuelve a la cola sin haber decodificado nada.
    fn pagina(&mut self, c: &Compartido, idx: usize, ruta: &str, reserva: Option<Reserva>, turno: &mut Option<Turno>) -> Result<Arc<PaginaEnCurso>, Fallo> {
        #[cfg(test)]
        if let Some(s) = c.cfg.simular.clone() {
            return pruebas::pagina_simulada(&s, c, idx, reserva, turno);
        }
        let mut reserva = reserva;
        let mut no_cabe = None;
        let t0 = Instant::now();
        let t = Instant::now();
        let limite = if c.lados_entrada[idx] > 0 { c.lados_entrada[idx] } else { c.cfg.lados.get(ruta).copied().unwrap_or_else(|| limite_deteccion(&c.cfg)) };
        let en_memoria = c.entradas[idx].lock().map_err(|_| "entrada envenenada".to_string())?.take();
        let desde_memoria = en_memoria.is_some();
        let forma_det = |alto: usize, ancho: usize| {
            let escala = escala_det(limite, alto, ancho);
            (multiplo_32(alto, escala), multiplo_32(ancho, escala))
        };
        // Si el det de esta forma no está en la caché del trabajador, se construye en otro hilo mientras se decodifican
        // los píxeles (la forma sale de la cabecera). Con un solo hilo disponible se construye después, como antes.
        let paralelo = paralelismo_disponible() > 1;
        let mut dets = std::mem::take(&mut self.dets);
        let (img, hijo) = std::thread::scope(|sc| {
            let mut hijo = None;
            let dets = &mut dets;
            let r = match en_memoria {
                Some(img) => Ok(img),
                None => crate::decod::leer_cortable(std::path::Path::new(ruta), &mut |alto, ancho| {
                    let px = alto as u64 * ancho as u64;
                    match reserva.as_mut() {
                        // el archivo ya rebotó una vez y su tamaño se sabía; solo cambia si lo reescribieron entre lecturas
                        Some(r) => {
                            if !r.subir(px) {
                                return Err("el archivo cambió de tamaño entre dos lecturas y ya no cabe en el presupuesto de píxeles en vuelo".into());
                            }
                        }
                        None => match c.cfg.presupuesto.pedir(px, turno) {
                            Some(r) => reserva = Some(r),
                            None => {
                                no_cabe = Some(px);
                                return Err(String::new());
                            }
                        },
                    }
                    let (ah, aw) = forma_det(alto, ancho);
                    if paralelo && !dets.iter().any(|(k, _)| *k == (ah, aw, c.cfg.det_hilos)) {
                        // el det viejo ya no sirve y el nuevo aún no existe: se suelta ANTES de construir, no después
                        dets.truncate(c.cfg.det_cache.max(1) - 1);
                        hijo = Some(((ah, aw), sc.spawn(move || {
                            let t = Instant::now();
                            let d = Det::cargar(&c.det_ruta, ah, aw, ConfigDet::desde_entorno(c.cfg.det_hilos)).map_err(|e| format!("det {ah}x{aw}: {e:?}"));
                            (d, t.elapsed().as_secs_f64())
                        })));
                    }
                    Ok(())
                }, &|| c.corte.vencido()),
            };
            (r, hijo.map(|(forma, h)| (forma, h.join())))
        });
        self.dets = dets;
        if let Some(px) = no_cabe {
            return Err(Fallo::NoCabe(px));
        }
        let img = img?;
        if reserva.is_none() {
            // un formato que no avisó de su cabecera: la reserva se pide con la imagen ya decodificada
            let px = img.alto as u64 * img.ancho as u64;
            match c.cfg.presupuesto.pedir(px, turno) {
                Some(r) => reserva = Some(r),
                None => {
                    if desde_memoria {
                        *c.entradas[idx].lock().map_err(|_| "entrada envenenada".to_string())? = Some(img);
                    }
                    return Err(Fallo::NoCabe(px));
                }
            }
        }
        crate::traza::marca("pagina: decodificada");
        if let Some((forma, h)) = hijo {
            let (d, seg) = h.map_err(|_| "pánico al construir el det".to_string())?;
            self.t.det_construir += seg;
            self.t.det_nuevos += 1;
            self.dets.insert(0, ((forma.0, forma.1, c.cfg.det_hilos), d?));
            self.dets.truncate(c.cfg.det_cache.max(1));
            rutinas::recortar_reserva(RESERVA_TRAS_DET);
        }
        self.t.decodificar += t.elapsed().as_secs_f64();
        mirar_corte(c)?;
        let mut info_pre = None;
        let img = if c.cfg.pre || c.pre_entrada[idx] {
            let t = Instant::now();
            let uv = |i: &Imagen| -> Result<Imagen, String> {
                // el corte de la llamada entra en la espera de la carga (de otra llamada) y en la ejecución de UVDoc.
                // Cortada, la página sigue como escaneo sin ensuciar el log (error vacío) y el corte la termina antes del det.
                let cortado = || c.corte.vencido();
                let r = if cortado().is_some() {
                    Err(String::new())
                } else {
                    c.uvdoc
                        .obtener_cortable(crate::uvdoc::REINTENTO, &cortado, || crate::uvdoc::Uvdoc::cargar(&c.cfg.modelos.join("uvdoc.onnx")))
                        .map_err(|e| format!("no hay uvdoc.onnx utilizable en la carpeta de modelos: {e}"))
                        .and_then(|u| u.enderezar_con(i, &c.corte.limites()))
                };
                if cortado().is_some() {
                    return Err(String::new());
                }
                r
            };
            let estricto = c.estricto[idx];
            let foto_vista = std::sync::atomic::AtomicBool::new(false);
            let ver_foto = |_: &Imagen| -> Result<Imagen, String> {
                foto_vista.store(true, Ordering::Relaxed);
                Err(String::new())
            };
            let rechazo = |d: &pre::diag::Diagnostico| d.oscura || d.lavada || d.bajo_contraste || d.tinta_tenue || d.borrosa;
            let cortar = || c.corte.vencido().is_some();
            let opts = if estricto {
                pre::Opciones { uvdoc: Some(&ver_foto), rechazar: Some(&rechazo), cortar: Some(&cortar) }
            } else {
                pre::Opciones { uvdoc: if c.cfg.foto { Some(&uv) } else { None }, rechazar: None, cortar: Some(&cortar) }
            };
            // píxeles que vienen de memoria: la ingesta ya la hizo quien llama (sin DPI no se reduce)
            let dpi = if desde_memoria { c.dpis[idx] } else if c.dpis[idx] > 0 { c.dpis[idx] } else { pre::recetas::DPI_DEFECTO };
            let (corr, inf) = pre::procesar_imagen_con(&img, dpi, &opts);
            self.t.pre += t.elapsed().as_secs_f64();
            if inf.cortada {
                return Err(Fallo::Error(c.corte.vencido().unwrap_or("plazo de la llamada vencido").into()));
            }
            let rechazada = estricto && (inf.rechazada || foto_vista.load(Ordering::Relaxed));
            let d = &inf.diag;
            info_pre = Some(InfoPre {
                deskew_grados: if inf.deskew { -d.skew } else { 0.0 },
                foto: inf.foto,
                ruido: inf.ruido,
                aplanado: inf.aplanado,
                niveles: inf.niveles,
                afilado: inf.afilado,
                skew: d.skew,
                rechazada,
                oscura: d.oscura,
                lavada: d.lavada,
                bajo_contraste: d.bajo_contraste,
                tinta_tenue: d.tinta_tenue,
                borrosa: d.borrosa,
                ruidosa: d.ruidosa,
                iluminacion_desigual: d.iluminacion_desigual,
            });
            if rechazada {
                return Ok(Arc::new(PaginaEnCurso {
                    idx,
                    img: Imagen { alto: img.alto, ancho: img.ancho, canales: img.canales, datos: Vec::new() },
                    cajas: Vec::new(),
                    recortes: Mutex::new(Vec::new()),
                    lienzos: Vec::new(),
                    lineas: Mutex::new(Vec::new()),
                    restantes: AtomicUsize::new(0),
                    t0,
                    det_dim: (0, 0),
                    info_pre,
                    reserva: Mutex::new(reserva),
                    sin_memoria: Mutex::new(None),
                }));
            }
            // el original decodificado ya no hace falta (el pre devolvió su copia de trabajo): no vive durante el det y el rec
            drop(img);
            corr
        } else {
            img
        };
        // la ingesta del pre baja las imágenes grandes a su tamaño de trabajo (la original ya se soltó): lo que queda en
        // vuelo es esto
        if let Some(r) = reserva.as_mut() {
            r.reducir(img.alto as u64 * img.ancho as u64);
        }
        mirar_corte(c)?;

        let t = Instant::now();
        // desde memoria con DPI y sin lado: el lado sale del tamaño FINAL (tras el pre) y del DPI, como `_limite_deteccion`
        let limite = if desde_memoria && c.lados_entrada[idx] == 0 && c.dpis[idx] > 0 {
            let objetivo = (img.alto.max(img.ancho) as f64 * c.cfg.dpi_min as f64 / c.dpis[idx] as f64).ceil() as usize;
            c.cfg.lado_min.max(objetivo.min(c.cfg.lado_techo))
        } else {
            limite
        };
        let escala = escala_det(limite, img.alto, img.ancho);
        let (alto_r, ancho_r) = (multiplo_32(img.alto, escala), multiplo_32(img.ancho, escala));
        let redim = redimensionar_lineal(&img, ancho_r, alto_r).map_err(|e| format!("{e:?}"))?;
        self.t.det_redim += t.elapsed().as_secs_f64();

        // el det no mira el corte por dentro; se mira justo antes (tras la decodificación, el pre y UVDoc)
        if let Some(m) = c.corte.vencido() {
            return Err(Fallo::Error(m.to_string()));
        }
        let t = Instant::now();
        crate::traza::marca("pagina: redimensionada");
        self.det_para(c, alto_r, ancho_r)?;
        crate::traza::marca("pagina: det construido");
        rutinas::memoria::redimensionar(&mut self.mapa, alto_r * ancho_r, 0.0).map_err(|e| format!("det: mapa: {e}"))?;
        #[cfg(feature = "veneno")]
        entorno::veneno::rociar_f32(&mut self.mapa);
        #[cfg(feature = "veneno")]
        entorno::veneno::anotar_si(entorno::veneno::FAM_DET, &redim.datos);
        // el corte entra en el det (antes de cada franja del tramo y antes de la cola); sin plazo ni bandera, `None`
        let corte_det = (c.corte.plazo.is_some() || c.corte.cancelar.is_some()).then(|| rutinas::Corte { bandera: c.corte.cancelar.as_deref(), plazo: c.corte.plazo });
        if let Err(e) = self.dets[0].1.ejecutar_u8_con(&redim.datos, &mut self.mapa, corte_det.as_ref()) {
            if let Some(m) = c.corte.vencido()
                && matches!(&e, nucleo::ErrorMotor::Ejecucion(t) if t == det::CORTADO)
            {
                // cortado entre franjas: el det sigue utilizable y se queda en la caché
                return Err(Fallo::Error(m.to_string()));
            }
            // un det que falló a mitad (p. ej. sin memoria) queda inutilizable: fuera de la caché, se recarga
            self.dets.remove(0);
            return Err(format!("det: {e:?}").into());
        }
        if let Some(m) = c.corte.vencido() {
            return Err(Fallo::Error(m.to_string()));
        }
        drop(redim);
        #[cfg(test)]
        if INYECTAR.load(Ordering::Relaxed) == 3 {
            panic!("inyectado: tras correr el det");
        }
        crate::traza::marca("pagina: det ejecutado");
        self.t.det_red += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let entrada = EntradaDet { tensor: Vec::new(), alto: alto_r, ancho: ancho_r, ratio_x: img.ancho as f64 / ancho_r as f64, ratio_y: img.alto as f64 / alto_r as f64 };
        let cajas = cajas_desde_mapa(&self.mapa, &entrada, img.ancho, img.alto, &ParamsDet::V6_TINY);
        // el mapa es del trabajador y vive entre llamadas; crecía hasta la página más grande vista (hasta
        // `MAX_PIXELES_DET` · 4 B = 96 MiB por trabajador) y no se encogía. Pasado `MAPA_RETENIDO`, se suelta tras usarlo.
        if self.mapa.capacity().saturating_mul(4) > MAPA_RETENIDO {
            self.mapa = Vec::new();
        }
        let cajas = cajas.map_err(|e| format!("{e:?}"))?;
        self.t.det_post += t.elapsed().as_secs_f64();

        let t = Instant::now();
        mirar_corte(c)?;
        let (cajas, recortes) = preparar_recortes(&c.cfg, &img, cajas, &|| c.corte.vencido())?;
        let lienzos = lienzos_de(&recortes, c.cfg.lienzo, c.cfg.lote_rec);
        self.t.recorte += t.elapsed().as_secs_f64();
        let n = cajas.len();
        crate::traza::marca(&format!("pagina: {n} cajas"));
        Ok(Arc::new(PaginaEnCurso {
            idx,
            img,
            cajas,
            recortes: Mutex::new(recortes),
            lienzos,
            lineas: Mutex::new((0..n).map(|_| None).collect()),
            restantes: AtomicUsize::new(n),
            t0,
            det_dim: (alto_r, ancho_r),
            info_pre,
            reserva: Mutex::new(reserva),
            sin_memoria: Mutex::new(None),
        }))
    }

    /// Lee un recorte a su ancho exacto: normaliza al tensor del trabajador, corre el rec y decodifica el CTC voraz.
    fn obtener_rec(&mut self, c: &Compartido) -> Result<Arc<RecListo>, String> {
        if let Some(r) = &self.rec {
            return Ok(r.clone());
        }
        let r = c.rec.esperar()?;
        let tr = c.calientes.lock().ok().and_then(|mut g| g.pop()).unwrap_or_else(|| rapido::Trabajador::nuevo(&r.plan));
        self.tr = Some(tr);
        self.tr_ori = r.ori.as_ref().map(|o| o.trabajador());
        self.rec = Some(r.clone());
        Ok(r)
    }

    fn leer(&mut self, c: &Compartido, rec: &RecListo, recorte: &Imagen, lienzo: usize) -> Result<Lectura, String> {
        let t = Instant::now();
        let natural = ancho_a_alto_48(recorte.alto, recorte.ancho);
        let ancho = if lienzo > 0 { lienzo } else { natural.clamp(ANCHO_MIN_REC, ANCHO_TOPE_REC) };
        let ancho_r = natural.min(ancho).max(1);
        let redim = redimensionar_lineal(recorte, ancho_r, ALTO_REC).map_err(|e| format!("{e:?}"))?;
        let n = 3 * ALTO_REC * ancho;
        if self.tensor.len() < n {
            rutinas::memoria::redimensionar(&mut self.tensor, n, 0.0).map_err(|e| format!("rec: entrada: {e}"))?;
        }
        let x = &mut self.tensor[..n];
        x.fill(0.0);
        for ch in 0..3 {
            for y in 0..ALTO_REC {
                let fila = &mut x[(ch * ALTO_REC + y) * ancho..(ch * ALTO_REC + y) * ancho + ancho_r];
                for (xx, d) in fila.iter_mut().enumerate() {
                    *d = c.norm_tabla[redim.datos[(y * ancho_r + xx) * 3 + ch] as usize];
                }
            }
        }
        #[cfg(feature = "veneno")]
        {
            entorno::veneno::anotar_si(entorno::veneno::FAM_RECORTE, &redim.datos);
            entorno::veneno::anotar_f32_si(entorno::veneno::FAM_TENSOR, x);
        }
        self.t.norm += t.elapsed().as_secs_f64();

        let t = Instant::now();
        // Caché exacta (cache.rs): una línea idéntica bit a bit ya leída en este proceso no se vuelve a correr en el rec.
        let clave = if c.cache_rec.activa() { Some(cache::clave(&rec.id, ancho, ancho_r, &redim.datos)) } else { None };
        let guardada = clave.as_ref().and_then(|k| c.cache_rec.obtener(k, ancho));
        let lectura = match guardada {
            Some(l) => l,
            None => {
                let tr = self.tr.as_mut().ok_or("rec sin preparar")?;
                let probs = rec.plan.correr(tr, &self.tensor[..n], ancho).map_err(|e| format!("rec: {e:?}"))?;
                self.t.rec += t.elapsed().as_secs_f64();
                crate::traza::marca("linea: rec corrido");
                let t = Instant::now();
                let clases = rec.clases;
                let mut l = cache::Lectura { pasos: probs.len() / clases, idxs: Vec::new(), confs: Vec::new(), ts: Vec::new() };
                let mut previo = usize::MAX;
                for (tt, fila) in probs.chunks_exact(clases).enumerate() {
                    let (mut mejor, mut valor) = (0usize, fila[0]);
                    for (i, &v) in fila.iter().enumerate().skip(1) {
                        if v > valor {
                            mejor = i;
                            valor = v;
                        }
                    }
                    if mejor != 0 && mejor != previo {
                        l.idxs.push(mejor);
                        l.confs.push(valor);
                        l.ts.push(tt);
                    }
                    previo = mejor;
                }
                self.t.ctc += t.elapsed().as_secs_f64();
                let l = Arc::new(l);
                if let Some(k) = clave {
                    c.cache_rec.poner(k, l.clone());
                }
                l
            }
        };
        let (pasos_t, idxs, confs, ts) = (lectura.pasos, &lectura.idxs, &lectura.confs, &lectura.ts);

        if c.cfg.espacios && idxs.len() >= 2 {
            let t = Instant::now();
            let cars: Vec<&str> = idxs.iter().map(|&i| rec.tabla[i].as_str()).collect();
            let ins = espacios::indices_a_insertar(&cars, ts, pasos_t, &self.tensor[..n], ancho, ancho_r, espacios::UMBRAL_DEFECTO);
            if !ins.is_empty() {
                let mut texto = String::new();
                let mut nc: Vec<f32> = Vec::new();
                let mut marcados = ins.iter().peekable();
                for i in 0..idxs.len() {
                    texto.push_str(cars[i]);
                    nc.push(confs[i]);
                    if marcados.peek() == Some(&&i) {
                        marcados.next();
                        texto.push(' ');
                        nc.push(confs[i].min(confs[i + 1]));
                    }
                }
                self.t.espacios += t.elapsed().as_secs_f64();
                let detalle = if c.cfg.detalle {
                    let mut caracteres = Vec::with_capacity(nc.len());
                    let mut pasos = Vec::with_capacity(nc.len());
                    let mut marcados = ins.iter().peekable();
                    for i in 0..idxs.len() {
                        caracteres.push(cars[i].to_string());
                        pasos.push(ts[i] as f64);
                        if marcados.peek() == Some(&&i) {
                            marcados.next();
                            caracteres.push(" ".to_string());
                            pasos.push((ts[i] as f64 + ts[i + 1] as f64) / 2.0);
                        }
                    }
                    Some(Detalle { caja: [0.0; 4], caracteres, confianzas: nc.clone(), pasos, t: pasos_t, ancho_lote: ancho, ancho_contenido: ancho_r })
                } else {
                    None
                };
                return Ok(finalizar(texto, &nc, detalle));
            }
            self.t.espacios += t.elapsed().as_secs_f64();
        }
        let texto: String = idxs.iter().map(|&i| rec.tabla[i].as_str()).collect();
        let detalle = if c.cfg.detalle {
            Some(Detalle {
                caja: [0.0; 4],
                caracteres: idxs.iter().map(|&i| rec.tabla[i].clone()).collect(),
                confianzas: confs.to_vec(),
                pasos: ts.iter().map(|&x| x as f64).collect(),
                t: pasos_t,
                ancho_lote: ancho,
                ancho_contenido: ancho_r,
            })
        } else {
            None
        };
        Ok(finalizar(texto, &confs, detalle))
    }

    fn linea(&mut self, c: &Compartido, pag: &PaginaEnCurso, k: usize) -> Result<Lineas, String> {
        #[cfg(test)]
        if let Some(s) = &c.cfg.simular {
            return Ok(pruebas::linea_simulada(s, pag, k));
        }
        let caja = pag.cajas[k];
        let rec = self.obtener_rec(c)?;
        let recorte = pag.recortes.lock().map_err(|_| "recortes envenenados".to_string())?[k].take().ok_or("recorte no disponible")?;
        let lienzo = pag.lienzos[k];
        let razon = recorte.ancho as f64 / recorte.alto.max(1) as f64;

        let mut lect = self.leer(c, &rec, &recorte, lienzo)?;
        #[cfg(test)]
        if INYECTAR.load(Ordering::Relaxed) == 4 && k == 0 {
            panic!("inyectado: tras correr el rec");
        }
        let mut volteada = false;
        if c.cfg.ori != Modo::Off {
            // Legere consulta textline_ori ANTES de leer y solo voltea si la lectura volteada supera a la directa en
            // MARGEN_VOLTEO; con una directa >= 1 - MARGEN_VOLTEO eso es imposible, así que se consulta solo después de
            // leer y solo si la directa no llega a ese piso: mismo resultado, sin clasificar las líneas seguras.
            let mut propuesta_180 = false;
            if c.cfg.ori == Modo::Completo && razon >= RATIO_MIN_VOLTEO && lect.confianza < 1.0 - MARGEN_VOLTEO {
                if let (Some(o), Some(tr)) = (&rec.ori, self.tr_ori.as_mut()) {
                    let t = Instant::now();
                    let (es180, p) = o.clasificar(tr, &recorte)?;
                    propuesta_180 = es180 && p >= UMBRAL_VOLTEO;
                    self.t.ori += t.elapsed().as_secs_f64();
                }
            }
            let rescate = !propuesta_180 && lect.confianza < UMBRAL_RESCATE && razon >= RATIO_MIN_RESCATE;
            if propuesta_180 || rescate {
                let t = Instant::now();
                let v = self.leer(c, &rec, &rot180(&recorte), lienzo)?;
                let piso = if propuesta_180 { 0.0 } else { PISO_RESCATE };
                if v.confianza > lect.confianza + MARGEN_VOLTEO && v.confianza >= piso {
                    lect = v;
                    volteada = true;
                    self.t.volteadas += 1;
                }
                self.t.revoltear += t.elapsed().as_secs_f64();
            }
        }
        self.t.lineas += 1;
        let mut detalle: Vec<Detalle> = lect.detalle.into_iter().collect();
        if let Some(d) = detalle.first_mut() {
            d.caja = crate::post::envolvente_caja(&caja);
        }
        Ok(Lineas { caja, texto: lect.texto, confianza: lect.confianza, volteada, dudosa: false, detalle })
    }
}

struct Ctx {
    comp: Compartido,
    cola: Cola,
    resultados: Mutex<Vec<ResultadoPagina>>,
    t_total: Mutex<Tiempos>,
    ocupado: Mutex<f64>,
    lanzados: AtomicUsize,
}

/// Pruebas: 1 = pánico al cerrar una página (posproceso), 2 = pánico de un trabajador con una línea en la mano,
/// 3 = pánico atrapado en la página tras correr el det, 4 = pánico atrapado en la línea 0 tras correr el rec.
#[cfg(test)]
static INYECTAR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Las pruebas que usan `INYECTAR` van en serie: el interruptor es global.
#[cfg(test)]
static SERIE: Mutex<()> = Mutex::new(());

impl Ctx {
    fn terminar(&self, idx: usize, r: ResultadoPagina, reserva: Option<Reserva>) {
        // el presupuesto se suelta antes de avisar: quien despierte ya lo ve libre
        drop(reserva);
        if let Ok(mut g) = self.resultados.lock() {
            g[idx] = r;
        }
        if let Ok(mut e) = self.cola.estado.lock() {
            e.terminadas += 1;
            e.en_vuelo -= 1;
        }
        self.cola.aviso.notify_all();
    }

    /// La página no cupo en el presupuesto al leer su cabecera: vuelve a la cola con su tamaño ya sabido, detrás de las
    /// páginas de esta llamada que esperaban desde antes (orden de turno) y delante de las que nunca se intentaron.
    fn devolver(&self, idx: usize, px: u64, turno: Option<Turno>) {
        if let Ok(mut g) = self.cola.estado.lock() {
            let e = &mut *g;
            e.costos[idx] = Some(px);
            let n = turno.as_ref().map_or(u64::MAX, Turno::numero);
            let pos = e.paginas.iter().position(|&q| e.turnos[q].as_ref().is_none_or(|t| t.numero() > n)).unwrap_or(e.paginas.len());
            e.turnos[idx] = turno;
            e.paginas.insert(pos, idx);
            e.en_vuelo -= 1;
        }
        self.cola.aviso.notify_all();
    }
}

/// Precisión del rec cuando nadie la pidió: bf16 con AVX512_BF16 (CER igual a f32 en 542 páginas ajenas y propias, rec ~1.3x),
/// f32 en cualquier otra CPU. Una precisión pedida (`TESELA_PRECISION`, `--precision`) manda siempre.
pub fn precision_por_defecto(pedida: Option<rapido::Precision>) -> rapido::Precision {
    pedida.unwrap_or(if rutinas::hay_bf16() { rapido::Precision::Bf16 } else { rapido::Precision::F32 })
}

/// Carpeta del caché de planes del rec según `TESELA_CACHE`: una ruta la fija; vacía, `0`, `off` o `no` lo apagan; sin
/// definir, `defecto` (la biblioteca: sin caché; la CLI: la carpeta privada del usuario).
pub fn cache_de_entorno(defecto: Option<PathBuf>) -> Option<PathBuf> {
    cache_de_valor(entorno::var_os("CACHE"), defecto)
}

/// `cache_de_entorno` con el valor de `TESELA_CACHE` ya leído (probable sin tocar el entorno del proceso).
pub fn cache_de_valor(valor: Option<std::ffi::OsString>, defecto: Option<PathBuf>) -> Option<PathBuf> {
    match valor {
        None => defecto,
        Some(v) => {
            let s = v.to_string_lossy().trim().to_ascii_lowercase();
            if s.is_empty() || s == "0" || s == "off" || s == "no" { None } else { Some(PathBuf::from(v)) }
        }
    }
}

/// Lee, compila y deja a punto el rec (y el clasificador de orientación si se pide).
fn preparar_rec(cfg: &Config) -> Result<RecListo, String> {
    let rec_ruta = cfg.modelos.join("latin_PP-OCRv5_rec_mobile.onnx");
    let bytes = nucleo::archivo::leer_acotado(&rec_ruta, nucleo::archivo::MAX_BYTES_MODELO).map_err(|e| format!("no se puede leer {}: {e}", rec_ruta.display()))?;
    crate::traza::marca("rec: leido");
    let mut id_lateral = [0; 32];
    let plan = match (cfg.precision, &cfg.cache) {
        (rapido::Precision::Int8, _) => {
            let lat_ruta = cfg.lateral_int8.clone().unwrap_or_else(|| rec_ruta.with_extension("int8"));
            let lateral = nucleo::archivo::leer_acotado(&lat_ruta, nucleo::archivo::MAX_BYTES_MODELO).ok();
            if let Some(l) = &lateral {
                id_lateral = cache::id_modelo(l);
            }
            let (plan, info) = rapido::compilar_int8(&bytes, lateral.as_deref()).map_err(|e| format!("rec: {e:?}"))?;
            if let Some(m) = &info.motivo {
                eprintln!("[motor] INT8 no disponible, el rec va en f32: {m}");
            }
            crate::traza::marca(&format!("rec: int8 {}/{} capas", info.capas_int8, info.capas_lateral));
            plan
        }
        (rapido::Precision::Bf16, _) => rapido::compilar_con(&bytes, rapido::Precision::Bf16).map_err(|e| format!("rec: {e:?}"))?,
        (_, Some(dir)) => {
            let (plan, origen) = rapido::compilar_con_cache(&bytes, &dir.join("latin_PP-OCRv5_rec_mobile.mpc")).map_err(|e| format!("rec: {e:?}"))?;
            crate::traza::marca(&format!("rec: cache {origen:?}"));
            plan
        }
        (_, None) => rapido::compilar(&bytes).map_err(|e| format!("rec: {e:?}"))?,
    };
    // con varios trabajadores, el tramo 13-20 de las líneas anchas corre en profundidad (menos tráfico de memoria)
    let plan = plan.con_profundidad(rapido::ConfigProf::para_trabajadores(cfg.trabajadores));
    crate::traza::marca("rec: compilado");
    let clases = plan.clases();
    let charset = nucleo::archivo::leer_acotado(&cfg.modelos.join("rec_latin_charset.txt"), 16 << 20).map_err(|e| format!("charset: {e}"))?;
    let charset = String::from_utf8(charset).map_err(|e| format!("charset: {e}"))?;
    let charset = ctc::leer_charset(&charset).map_err(|e| format!("{e:?}"))?;
    let tabla = ctc::construir_tabla(&charset, clases).map_err(|e| format!("{e:?}"))?;
    let ori = if cfg.ori == Modo::Completo { Some(Orientacion::cargar(&cfg.modelos.join("ch_PP-LCNet_x0_25_textline_ori.onnx"))?) } else { None };
    let id = cache::id_rec(&bytes, cfg.precision as u8, &id_lateral);
    Ok(RecListo { id, plan, tabla, clases, ori })
}

/// Hilos que puede aprovechar el arranque en paralelo (preparador del rec, det en paralelo a la decodificación).
pub fn paralelismo_disponible() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Lanza trabajadores hasta que haya `hasta` (sin pasar de `cfg.trabajadores`). Los trabajadores se crean a demanda:
/// una página sola no paga el arranque ni la espera de hilos que no va a usar.
fn lanzar<'sc, 'env>(sc: &'sc std::thread::Scope<'sc, 'env>, ctx: &'env Ctx, hasta: usize) {
    let tope = hasta.min(ctx.comp.cfg.trabajadores.max(1));
    loop {
        let l = ctx.lanzados.load(Ordering::Acquire);
        if l >= tope {
            return;
        }
        if ctx.lanzados.compare_exchange(l, l + 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            sc.spawn(move || trabajador(sc, ctx, l));
        }
    }
}

/// Si el trabajador muere desenrollando un pánico que nadie atrapó, avisa a los demás para que salgan: si no, esperarían
/// para siempre la página o la línea que llevaba (y `thread::scope` no volvería). El pánico llega a quien llama.
struct Caida<'a>(&'a Cola);

impl Drop for Caida<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.estado.lock().unwrap_or_else(std::sync::PoisonError::into_inner).abortado = true;
            self.0.aviso.notify_all();
        }
    }
}

/// La página no se pudo cerrar.: una reserva que no cupo (la imagen que se devuelve) es falta de memoria, no un fallo
/// del motor; sin su texto Legere apagaba el motor en vez de reintentar la página.
fn error_al_cerrar(comp: &Compartido, idx: usize, p: &(dyn std::any::Any + Send)) -> ResultadoPagina {
    let m = rutinas::memoria::mensaje_de_panico(p).filter(|m| rutinas::memoria::es_sin_memoria(m));
    ResultadoPagina {
        ruta: rutas_de(comp, idx),
        error: Some(m.map_or_else(|| "pánico al posprocesar la página".to_string(), |m| format!("al cerrar la página: {m}"))),
        ..Default::default()
    }
}

fn trabajador<'sc, 'env>(sc: &'sc std::thread::Scope<'sc, 'env>, ctx: &'env Ctx, id: usize) {
    let (comp, cola) = (&ctx.comp, &ctx.cola);
    let _caida = Caida(cola);
    rutinas::fijar_hilo(id);
    crate::traza::marca(&format!("trab {id}: arranca"));
    let puede_det = comp.cfg.det_trabajadores == 0 || id < comp.cfg.det_trabajadores;
    let mut w = tomar_estado(comp, puede_det);
    let mut ocup = 0f64;
    loop {
        let t_espera = Instant::now();
        let tarea = {
            let Ok(mut e) = cola.estado.lock() else { break };
            loop {
                // los trabajadores de det prefieren abrir páginas (mantienen la cola de líneas llena); el resto lee líneas.
                // Solo se mira la primera página: si no cabe en el presupuesto, se sigue con las líneas, nunca se espera
                // con líneas por leer (las de las páginas en vuelo son las que sueltan el presupuesto).
                let mut sin_presupuesto = false;
                // con la llamada cortada, la página sale sin pedir presupuesto ni esperar su turno. Antes el corte
                // se miraba solo tras la admisión: una llamada cancelada seguía en la fila mientras otra tuviera el
                // presupuesto tomado (un det de una página gigante, segundos), y su turno frenaba a las de detrás.
                if !e.paginas.is_empty()
                    && let Some(m) = comp.corte.vencido()
                    && let Some(p) = e.paginas.pop_front()
                {
                    e.en_vuelo += 1;
                    let turno = e.turnos[p].take();
                    break Some(Tarea::Cortada(p, m, turno));
                }
                if puede_det && e.en_vuelo < cola.max_vuelo {
                    if let Some(&p) = e.paginas.front() {
                        let est = &mut *e;
                        let mut turno = est.turnos[p].take();
                        let abrir = match est.costos[p] {
                            Some(px) => comp.cfg.presupuesto.pedir(px, &mut turno).map(Some),
                            None => comp.cfg.presupuesto.puede_abrir(&mut turno).then_some(None),
                        };
                        match abrir {
                            Some(reserva) => {
                                est.paginas.pop_front();
                                est.en_vuelo += 1;
                                break Some(Tarea::Pagina(p, reserva, turno));
                            }
                            // la página que espera presupuesto también mira el corte; antes el plazo y la
                            // cancelación solo se miraban al admitirla, y si otras llamadas no soltaban el presupuesto
                            // (o eran hilos del padre de un `fork`) la llamada esperaba sin fin
                            None if comp.corte.vencido().is_some() => {
                                est.paginas.pop_front();
                                est.en_vuelo += 1;
                                break Some(Tarea::Pagina(p, None, turno));
                            }
                            None => {
                                est.turnos[p] = turno;
                                sin_presupuesto = true;
                            }
                        }
                    }
                }
                if let Some((p, k)) = e.lineas.pop_front() {
                    break Some(Tarea::Linea(p, k));
                }
                if e.terminadas >= e.total || e.abortado {
                    break None;
                }
                e = if sin_presupuesto {
                    match cola.aviso.wait_timeout(e, ESPERA_PRESUPUESTO) {
                        Ok((g, _)) => g,
                        Err(_) => break None,
                    }
                } else {
                    match cola.aviso.wait(e) {
                        Ok(g) => g,
                        Err(_) => break None,
                    }
                };
            }
        };
        w.t.espera += t_espera.elapsed().as_secs_f64();
        let Some(tarea) = tarea else { break };
        crate::traza::marca(&format!("trab {id}: tarea {}", match &tarea { Tarea::Pagina(..) | Tarea::Cortada(..) => "pagina", Tarea::Linea(..) => "linea" }));
        let t_ocup = Instant::now();
        match tarea {
            Tarea::Cortada(i, m, turno) => {
                // su turno (si esperaba presupuesto) se suelta aquí: sale de la fila y no frena a los de detrás
                drop(turno);
                ctx.terminar(i, ResultadoPagina { ruta: rutas_de(comp, i), error: Some(m.into()), ..Default::default() }, None);
            }
            Tarea::Pagina(i, reserva, mut turno) => {
                if let Some(m) = comp.corte.vencido() {
                    drop(turno);
                    ctx.terminar(i, ResultadoPagina { ruta: rutas_de(comp, i), error: Some(m.into()), ..Default::default() }, reserva);
                    continue;
                }
                let r = catch_unwind(AssertUnwindSafe(|| w.pagina(comp, i, &rutas_de(comp, i), reserva, &mut turno)));
                // salvo al rebotar, el turno ya no sirve (atendido o página terminada): soltarlo lo saca de la fila
                let turno = if matches!(r, Ok(Err(Fallo::NoCabe(_)))) { turno } else { None };
                match r {
                    Ok(Ok(pag)) => {
                        let n = pag.cajas.len();
                        if n == 0 {
                            let reserva = pag.soltar_reserva();
                            // sin cajas la página se cierra aquí, fuera del `catch_unwind` de `cerrar_pagina`
                            let imagen = catch_unwind(AssertUnwindSafe(|| comp.devolver[i].then(|| pag.img.clone())));
                            let r = imagen.map_or_else(|p| error_al_cerrar(comp, i, p.as_ref()), |imagen| ResultadoPagina {
                                ruta: rutas_de(comp, i),
                                alto: pag.img.alto,
                                ancho: pag.img.ancho,
                                det_alto: pag.det_dim.0,
                                det_ancho: pag.det_dim.1,
                                ms: pag.t0.elapsed().as_secs_f64() * 1e3,
                                pre: pag.info_pre.clone(),
                                imagen,
                                ..Default::default()
                            });
                            ctx.terminar(i, r, reserva);
                        } else if let Ok(mut e) = cola.estado.lock() {
                            for k in 0..n {
                                e.lineas.push_back((pag.clone(), k));
                            }
                            let pendientes = e.lineas.len();
                            drop(e);
                            lanzar(sc, ctx, pendientes);
                            cola.aviso.notify_all();
                        }
                    }
                    Ok(Err(Fallo::NoCabe(px))) => ctx.devolver(i, px, turno),
                    Ok(Err(Fallo::Error(m))) => ctx.terminar(i, ResultadoPagina { ruta: rutas_de(comp, i), error: Some(m), ..Default::default() }, None),
                    Err(p) => {
                        w.descartar();
                        // el preprocesado y los recortes, sin `Result`, entran en pánico si una reserva no cabe
                        let m = rutinas::memoria::mensaje_de_panico(p.as_ref()).filter(|m| rutinas::memoria::es_sin_memoria(m));
                        let error = m.map_or_else(|| "pánico en la página".to_string(), |m| format!("página: {m}"));
                        ctx.terminar(i, ResultadoPagina { ruta: rutas_de(comp, i), error: Some(error), ..Default::default() }, None)
                    }
                }
            }
            Tarea::Linea(pag, k) => {
                let r = match comp.corte.vencido() {
                    Some(m) => {
                        comp.cortadas[pag.idx].store(true, Ordering::Relaxed);
                        Ok(Err(m.to_string()))
                    }
                    None => catch_unwind(AssertUnwindSafe(|| w.linea(comp, &pag, k))),
                };
                #[cfg(test)]
                if INYECTAR.load(Ordering::Relaxed) == 2 && k == 0 {
                    panic!("inyectado: trabajador con una línea en la mano");
                }
                let falta = match &r {
                    Ok(Err(m)) => Some(m.as_str()),
                    Err(p) => rutinas::memoria::mensaje_de_panico(p.as_ref()),
                    Ok(Ok(_)) => None,
                }
                .filter(|m| rutinas::memoria::es_sin_memoria(m));
                if let Some(m) = falta {
                    if let Ok(mut g) = pag.sin_memoria.lock() {
                        g.get_or_insert_with(|| format!("línea {k}: {m}"));
                    }
                }
                let l = match r {
                    Ok(Ok(l)) => Some(l),
                    Ok(Err(_)) => None,
                    Err(_) => {
                        w.descartar();
                        None
                    }
                };
                if let Ok(mut g) = pag.lineas.lock() {
                    g[k] = l;
                }
                if pag.restantes.fetch_sub(1, Ordering::AcqRel) == 1 {
                    // el cierre de la página también va protegido: un pánico aquí dejaba la página sin terminar y a los
                    // demás trabajadores esperándola para siempre
                    let r = catch_unwind(AssertUnwindSafe(|| cerrar_pagina(comp, &pag))).unwrap_or_else(|p| error_al_cerrar(comp, pag.idx, p.as_ref()));
                    ctx.terminar(pag.idx, r, pag.soltar_reserva());
                }
            }
        }
        ocup += t_ocup.elapsed().as_secs_f64();
    }
    if let Ok(mut g) = ctx.t_total.lock() {
        g.suma(&w.t);
    }
    if let Ok(mut g) = ctx.ocupado.lock() {
        *g += ocup;
    }
    devolver_estado(comp, w);
}

/// Reúne las líneas leídas de una página terminada, las posprocesa y arma su resultado.
fn cerrar_pagina(comp: &Compartido, pag: &PaginaEnCurso) -> ResultadoPagina {
    #[cfg(test)]
    if INYECTAR.load(Ordering::Relaxed) == 1 {
        panic!("inyectado: al cerrar la página");
    }
    if let Some(m) = pag.sin_memoria.lock().ok().and_then(|g| g.clone()) {
        return ResultadoPagina { ruta: rutas_de(comp, pag.idx), alto: pag.img.alto, ancho: pag.img.ancho, error: Some(m), ..Default::default() };
    }
    if comp.cortadas[pag.idx].load(Ordering::Relaxed) {
        let m = comp.corte.vencido().unwrap_or("plazo de la llamada vencido");
        return ResultadoPagina { ruta: rutas_de(comp, pag.idx), error: Some(m.into()), ..Default::default() };
    }
    let lineas: Vec<Lineas> = pag.lineas.lock().map(|g| g.iter().flatten().cloned().collect()).unwrap_or_default();
    let (mut lineas, n_dud) = crate::post::posprocesar(lineas, comp.cfg.umbral, pag.img.ancho, pag.img.alto, comp.cfg.ordenar, comp.cfg.fusionar);
    let corte = lineas.len() - n_dud;
    lineas.iter_mut().skip(corte).for_each(|l| l.dudosa = true);
    ResultadoPagina {
        ruta: rutas_de(comp, pag.idx),
        alto: pag.img.alto,
        ancho: pag.img.ancho,
        det_alto: pag.det_dim.0,
        det_ancho: pag.det_dim.1,
        lineas,
        error: None,
        ms: pag.t0.elapsed().as_secs_f64() * 1e3,
        pre: pag.info_pre.clone(),
        imagen: if comp.devolver[pag.idx] { Some(pag.img.clone()) } else { None },
    }
}

impl Trabajador {
    /// Tras un pánico atrapado, los búferes y el det de este trabajador pueden haber quedado a medias: se sueltan y se
    /// rehacen a demanda (conserva solo los tiempos), en vez de reutilizarlos ni devolverlos al motor persistente.
    fn descartar(&mut self) {
        let t = std::mem::take(&mut self.t);
        *self = estado_nuevo();
        self.t = t;
    }
}

fn estado_nuevo() -> Trabajador {
    Trabajador { rec: None, tr: None, dets: Vec::new(), mapa: Vec::new(), tensor: Vec::new(), tr_ori: None, t: Tiempos::default() }
}

/// Estado de un trabajador: uno guardado por el motor persistente (con su rec compilado, sus búferes y su det ya tibios) o
/// uno nuevo. Quien abre páginas prefiere un estado con det; quien solo lee líneas, uno sin él.
fn tomar_estado(c: &Compartido, con_det: bool) -> Trabajador {
    if let Some(pool) = &c.pool {
        if let Ok(mut g) = pool.lock() {
            let pos = g.iter().position(|w| w.dets.is_empty() != con_det).or(if g.is_empty() { None } else { Some(g.len() - 1) });
            if let Some(p) = pos {
                return g.swap_remove(p);
            }
        }
    }
    estado_nuevo()
}

fn devolver_estado(c: &Compartido, mut w: Trabajador) {
    if let Some(pool) = &c.pool {
        w.t = Tiempos::default();
        if let Ok(mut g) = pool.lock() {
            g.push(w);
        }
    }
}

/// Procesa las rutas con hasta `cfg.trabajadores` trabajadores de 1 hilo y una sola cola de páginas y líneas.
///
/// Arranque: el rec se compila en un hilo aparte mientras el primer trabajador decodifica la página y corre el det; los
/// trabajadores nacen a demanda (los de det al empezar, el resto cuando hay líneas).
pub fn procesar(cfg: &Config, rutas: &[String]) -> Result<Resultado, String> {
    ejecutar(cfg, rutas.iter().map(|r| Entrada::ruta(r)).collect(), None, Corte::default())
}

/// Motor persistente (para la extensión de Python): el rec compilado, el UVDoc y los estados de los trabajadores (búferes y
/// det tibios) sobreviven entre llamadas; cada llamada a `procesar` puede venir de un hilo distinto y varias a la vez.
pub struct Motor {
    cfg: Config,
    rec: Arc<RecListo>,
    uvdoc: Arc<crate::uvdoc::Perezoso<crate::uvdoc::Uvdoc>>,
    pool: Arc<Mutex<Vec<Trabajador>>>,
}

impl Motor {
    pub fn nuevo(cfg: Config) -> Result<Motor, String> {
        let rec = Arc::new(catch_unwind(AssertUnwindSafe(|| preparar_rec(&cfg))).unwrap_or_else(|_| Err("pánico al preparar el rec".to_string()))?);
        Ok(Motor { cfg, rec, uvdoc: Arc::default(), pool: Arc::new(Mutex::new(Vec::new())) })
    }

    pub fn cfg(&self) -> &Config {
        &self.cfg
    }

    /// Procesa las entradas con los hilos de `cfg.trabajadores` (los toma y los suelta al terminar).
    pub fn procesar(&self, entradas: Vec<Entrada>) -> Result<Resultado, String> {
        ejecutar(&self.cfg, entradas, Some(self), Corte::default())
    }

    /// Como `procesar`, con `hilos` trabajadores (y det de `hilos` hilos) en esta llamada: una página sola usa todos los
    /// núcleos; varias llamadas a la vez se reparten los suyos.
    pub fn procesar_con(&self, entradas: Vec<Entrada>, hilos: usize) -> Result<Resultado, String> {
        self.procesar_cortable(entradas, hilos, Corte::default())
    }

    /// Como `procesar_con`, con un plazo o una bandera de cancelación para esta llamada: al vencer, las páginas
    /// que faltan vuelven con error y la llamada termina sin matar el proceso.
    pub fn procesar_cortable(&self, entradas: Vec<Entrada>, hilos: usize, corte: Corte) -> Result<Resultado, String> {
        let mut cfg = self.cfg.clone();
        cfg.trabajadores = hilos.max(1);
        cfg.det_hilos = hilos.max(1);
        ejecutar(&cfg, entradas, Some(self), corte)
    }

    /// Cuántos estados de trabajador hay guardados. Crecen hasta el máximo de trabajadores que corrieron a la vez (la
    /// suma de los `hilos` de las llamadas simultáneas) y no bajan solos; `soltar_estados` los suelta.
    pub fn estados(&self) -> usize {
        self.pool.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Suelta todos los estados guardados (det, búferes del rec, de la orientación y de la línea): la memoria vuelve y la
    /// próxima llamada los rehace. Los que usa una llamada en curso no se tocan (vuelven al pool cuando termina).
    pub fn soltar_estados(&self) {
        let viejos = self.pool.lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default();
        drop(viejos);
    }

    /// Suelta los det guardados (la memoria vuelve; el siguiente uso los reconstruye).
    pub fn soltar_det(&self) {
        if let Ok(mut g) = self.pool.lock() {
            for w in g.iter_mut() {
                w.dets.clear();
                w.mapa = Vec::new();
            }
        }
    }
}

fn ejecutar(cfg: &Config, entradas: Vec<Entrada>, motor: Option<&Motor>, corte: Corte) -> Result<Resultado, String> {
    crate::traza::marca("procesar: inicio");
    // con la llamada ya cortada (bandera levantada antes de llamar o plazo vencido) no se lanza ningún trabajador
    // ni se toma ningún estado del motor: cada página vuelve con el motivo.
    if let Some(m) = corte.vencido() {
        let paginas = entradas.iter().map(|e| ResultadoPagina { ruta: e.nombre.clone(), error: Some(m.into()), ..Default::default() }).collect();
        return Ok(Resultado { paginas, tiempos: Tiempos::default(), pared: 0.0, ocupado: 0.0, cache_rec: cache::Resumen::default() });
    }
    let norm_tabla: Vec<f32> = (0..256).map(|v| ((v as f32 / 255.0f32) - 0.5f32) / 0.5f32).collect();
    let rutas: Vec<String> = entradas.iter().map(|e| e.nombre.clone()).collect();
    // píxeles de las páginas ya en memoria; las de archivo se sabrán al leer su cabecera
    #[allow(unused_mut)]
    let mut costos: Vec<Option<u64>> = entradas.iter().map(|e| e.imagen.as_ref().map(|i| i.alto as u64 * i.ancho as u64)).collect();
    #[cfg(test)]
    if let Some(s) = &cfg.simular {
        costos = s.paginas.iter().map(|p| p.en_memoria.then_some(p.px)).collect();
    }
    let estricto: Vec<bool> = entradas.iter().map(|e| e.estricto).collect();
    let (lados_entrada, dpis, pre_entrada, devolver): (Vec<usize>, Vec<u32>, Vec<bool>, Vec<bool>) = (
        entradas.iter().map(|e| e.lado).collect(),
        entradas.iter().map(|e| e.dpi).collect(),
        entradas.iter().map(|e| e.pre).collect(),
        entradas.iter().map(|e| e.devolver).collect(),
    );
    let comp = Compartido {
        cfg: cfg.clone(),
        corte,
        cortadas: (0..rutas.len()).map(|_| AtomicBool::new(false)).collect(),
        rec: Listo::nuevo(),
        calientes: Mutex::new(Vec::new()),
        det_ruta: cfg.modelos.join("PP-OCRv6_tiny_det.onnx"),
        uvdoc: motor.map_or_else(Arc::default, |m| m.uvdoc.clone()),
        norm_tabla,
        rutas: rutas.clone(),
        entradas: entradas.into_iter().map(|e| Mutex::new(e.imagen)).collect(),
        lados_entrada,
        dpis,
        pre_entrada,
        devolver,
        estricto,
        cache_rec: cache::global(cfg.cache_rec_mb),
        pool: motor.map(|m| m.pool.clone()),
    };
    if let Some(m) = motor {
        comp.rec.poner(Ok(m.rec.clone()));
    }
    let n = rutas.len();
    let ctx = Ctx {
        comp,
        cola: Cola {
            estado: Mutex::new(Estado {
                lineas: VecDeque::new(),
                paginas: (0..n).collect(),
                costos,
                turnos: (0..n).map(|_| None).collect(),
                en_vuelo: 0,
                terminadas: 0,
                total: n,
                abortado: false,
            }),
            aviso: Condvar::new(),
            max_vuelo: cfg.en_vuelo_efectivo(),
        },
        resultados: Mutex::new((0..n).map(|i| ResultadoPagina { ruta: rutas[i].clone(), ..Default::default() }).collect()),
        t_total: Mutex::new(Tiempos::default()),
        ocupado: Mutex::new(0f64),
        lanzados: AtomicUsize::new(0),
    };
    let inicio = Instant::now();
    let nucleos = paralelismo_disponible();
    let ctx_ref = &ctx;
    std::thread::scope(|sc| {
        // el rec se prepara a la vez que se decodifica la primera página
        let preparar = move || {
            let r = catch_unwind(AssertUnwindSafe(|| preparar_rec(&ctx_ref.comp.cfg))).unwrap_or_else(|_| Err("pánico al preparar el rec".to_string()));
            let calentar = ctx_ref.comp.cfg.calentar && nucleos >= 4;
            let listo = match r {
                Ok(listo) => {
                    let listo = Arc::new(listo);
                    ctx_ref.comp.rec.poner(Ok(listo.clone()));
                    Some(listo)
                }
                Err(e) => {
                    ctx_ref.comp.rec.poner(Err(e));
                    None
                }
            };
            if let (Some(listo), true) = (listo, calentar) {
                let mut tr = rapido::Trabajador::nuevo(&listo.plan);
                let w = ANCHO_CALENTAMIENTO;
                let x = vec![0f32; 3 * ALTO_REC * w];
                let _ = listo.plan.correr(&mut tr, &x, w);
                crate::traza::marca("rec: calentado");
                if let Ok(mut g) = ctx_ref.comp.calientes.lock() {
                    g.push(tr);
                }
            }
        };
        #[cfg(test)]
        let simulada = cfg.simular.is_some();
        #[cfg(not(test))]
        let simulada = false;
        if motor.is_some() || simulada {
            // el rec ya está compilado (o las líneas son simuladas)
        } else if nucleos > 1 {
            sc.spawn(preparar);
        } else {
            preparar();
        }
        let det_cap = if cfg.det_trabajadores == 0 { cfg.trabajadores } else { cfg.det_trabajadores };
        let iniciales = n.min(ctx_ref.cola.max_vuelo).min(det_cap).max(1);
        lanzar(sc, ctx_ref, iniciales);
    });
    let pared = inicio.elapsed().as_secs_f64();
    crate::traza::marca("procesar: fin");
    if let Ok(g) = ctx.comp.rec.valor.lock() {
        if let Some(Err(e)) = g.as_ref() {
            return Err(e.clone());
        }
    }
    let paginas = ctx.resultados.into_inner().map_err(|_| "estado envenenado".to_string())?;
    let tiempos = ctx.t_total.into_inner().map_err(|_| "estado envenenado".to_string())?;
    let ocupado = ctx.ocupado.into_inner().map_err(|_| "estado envenenado".to_string())?;
    let cache_rec = ctx.comp.cache_rec.resumen();
    Ok(Resultado { paginas, tiempos, pared, ocupado, cache_rec })
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::sync::atomic::Ordering::SeqCst;
    use std::time::Duration;

    /// Qué le pasa a una página simulada.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Caso {
        Normal,
        /// Error antes de leer la cabecera (archivo ilegible): nunca reservó nada.
        ErrorAntes,
        /// Error con la reserva ya tomada (decodificación rota).
        ErrorDespues,
        /// Pánico con la reserva tomada (atrapado por `catch_unwind`).
        Panico,
        /// La reserva baja a un cuarto tras la cabecera (la ingesta del pre).
        Reducir,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct PaginaSim {
        pub px: u64,
        pub lineas: usize,
        /// Tamaño sabido desde el principio (imagen en memoria) o al «leer la cabecera» (archivo).
        pub en_memoria: bool,
        pub caso: Caso,
    }

    /// Páginas y líneas simuladas para probar el planificador sin modelos: las esperas son giros cortos con `yield` de
    /// duración pseudoaleatoria (dormir en Windows es de 1-15 ms) para variar las intercalaciones.
    #[derive(Debug, Default)]
    pub(crate) struct Simulacion {
        pub paginas: Vec<PaginaSim>,
        pub semilla: u64,
        pub aperturas: AtomicUsize,
        pub rebotes: AtomicUsize,
        /// Veces que se vio, con dos o más páginas admitidas, más píxeles reservados que el tope.
        pub violaciones: AtomicUsize,
        /// Microsegundos más que tarda cada línea (pruebas del corte).
        pub lento_us: u64,
    }

    fn azar(semilla: u64, a: usize, b: usize) -> u64 {
        let mut h = semilla ^ (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 31;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^ (h >> 29)
    }

    fn girar(s: &Simulacion, a: usize, b: usize) {
        let us = azar(s.semilla, a, b) % 150;
        let fin = Instant::now() + Duration::from_micros(us);
        while Instant::now() < fin {
            std::thread::yield_now();
        }
    }

    fn vigilar(s: &Simulacion, p: &Presupuesto) {
        let e = p.estado();
        if e.admitidas >= 2 && e.usado > e.tope {
            s.violaciones.fetch_add(1, SeqCst);
        }
    }

    pub(super) fn pagina_simulada(s: &Simulacion, c: &Compartido, idx: usize, reserva: Option<Reserva>, turno: &mut Option<Turno>) -> Result<Arc<PaginaEnCurso>, Fallo> {
        let ps = s.paginas[idx];
        s.aperturas.fetch_add(1, SeqCst);
        girar(s, idx, 1000);
        if ps.caso == Caso::ErrorAntes {
            return Err(Fallo::Error("simulado: ilegible".into()));
        }
        let mut reserva = reserva;
        match reserva.as_mut() {
            Some(r) => {
                let _ = r.subir(ps.px);
            }
            None => match c.cfg.presupuesto.pedir(ps.px, turno) {
                Some(r) => reserva = Some(r),
                None => {
                    s.rebotes.fetch_add(1, SeqCst);
                    return Err(Fallo::NoCabe(ps.px));
                }
            },
        }
        vigilar(s, &c.cfg.presupuesto);
        girar(s, idx, 2000);
        match ps.caso {
            Caso::ErrorDespues => return Err(Fallo::Error("simulado: rota".into())),
            Caso::Panico => panic!("simulado: pánico en la página"),
            Caso::Reducir => reserva.as_mut().into_iter().for_each(|r| r.reducir(ps.px / 4)),
            _ => {}
        }
        let n = ps.lineas;
        Ok(Arc::new(PaginaEnCurso {
            idx,
            img: Imagen { alto: 1000, ancho: 1000, canales: 3, datos: Vec::new() },
            cajas: (0..n).map(|k| caja(10.0, 10.0 + 20.0 * k as f32, 500.0, 25.0 + 20.0 * k as f32)).collect(),
            recortes: Mutex::new((0..n).map(|_| None).collect()),
            lienzos: vec![0; n],
            lineas: Mutex::new((0..n).map(|_| None).collect()),
            restantes: AtomicUsize::new(n),
            t0: Instant::now(),
            det_dim: (0, 0),
            info_pre: None,
            reserva: Mutex::new(reserva),
            sin_memoria: Mutex::new(None),
        }))
    }

    pub(super) fn linea_simulada(s: &Simulacion, pag: &PaginaEnCurso, k: usize) -> Lineas {
        girar(s, pag.idx, k);
        let fin = Instant::now() + Duration::from_micros(s.lento_us);
        while Instant::now() < fin {
            std::thread::yield_now();
        }
        Lineas { caja: pag.cajas[k], texto: format!("p{}l{}", pag.idx, k), confianza: 0.99, volteada: false, dudosa: false, detalle: Vec::new() }
    }

    /// Páginas de todos los tamaños respecto del tope: diminutas, normales, de más de medio tope y de más del tope.
    fn paginas_sim(n: usize, tope: u64, semilla: u64, con_fallos: bool) -> Vec<PaginaSim> {
        (0..n)
            .map(|i| {
                let h = azar(semilla, i, 7);
                let px = match h % 8 {
                    0 => 1 + h % 1000,
                    1 | 2 => tope / 2 + 1 + h % (tope / 4).max(1),
                    3 => tope + 1 + h % tope.max(1),
                    _ => 1 + h % (tope / 10).max(1),
                };
                let caso = match (con_fallos, (h >> 8) % 23) {
                    (true, 0) => Caso::ErrorAntes,
                    (true, 1) => Caso::ErrorDespues,
                    (true, 2) => Caso::Panico,
                    (_, 3..=6) => Caso::Reducir,
                    _ => Caso::Normal,
                };
                PaginaSim { px, lineas: ((h >> 16) % 12) as usize, en_memoria: (h >> 24) % 3 == 0, caso }
            })
            .collect()
    }

    /// Corre una llamada simulada y comprueba cada página: sus líneas, en orden, en su lugar de la salida.
    fn llamada_simulada(cfg: &Config, sim: Arc<Simulacion>) -> Result<(), String> {
        let mut cfg = cfg.clone();
        cfg.simular = Some(sim.clone());
        let entradas = (0..sim.paginas.len()).map(|i| Entrada::ruta(&format!("sim{i}"))).collect();
        let r = ejecutar(&cfg, entradas, None, Corte::default())?;
        for (i, (p, ps)) in r.paginas.iter().zip(&sim.paginas).enumerate() {
            let esperado: Vec<String> = (0..ps.lineas).map(|k| format!("p{i}l{k}")).collect();
            match ps.caso {
                Caso::Normal | Caso::Reducir => {
                    let leido: Vec<String> = p.lineas.iter().map(|l| l.texto.clone()).collect();
                    if p.error.is_some() || leido != esperado {
                        return Err(format!("página {i}: {:?} {leido:?} en vez de {esperado:?}", p.error));
                    }
                }
                Caso::ErrorAntes | Caso::ErrorDespues | Caso::Panico => {
                    if p.error.is_none() {
                        return Err(format!("página {i} ({:?}) sin error", ps.caso));
                    }
                }
            }
            if p.ruta != format!("sim{i}") {
                return Err(format!("página {i} fuera de lugar: {}", p.ruta));
            }
        }
        if sim.violaciones.load(SeqCst) > 0 {
            return Err(format!("{} veces por encima del tope con varias páginas admitidas", sim.violaciones.load(SeqCst)));
        }
        Ok(())
    }

    /// una llamada de 6 páginas de 11 líneas de 40 ms (2.6 s de trabajo en un trabajador) se corta por plazo
    /// o por una bandera levantada desde otro hilo: vuelve enseguida, las páginas que faltan con error y ninguna con
    /// texto a medias, y el presupuesto de píxeles queda libre.
    fn llamada_cortada(corte: Corte, levantar: Option<(Arc<AtomicBool>, u64)>) -> (f64, Vec<Option<String>>, Vec<usize>) {
        let sim = Arc::new(Simulacion { paginas: (0..6).map(|_| PaginaSim { px: 1000, lineas: 11, en_memoria: true, caso: Caso::Normal }).collect(), lento_us: 40_000, ..Default::default() });
        let mut cfg = Config::nueva(PathBuf::from("."));
        cfg.trabajadores = 1;
        cfg.det_trabajadores = 0;
        cfg.presupuesto = Presupuesto::nuevo(1 << 30);
        cfg.simular = Some(sim.clone());
        if let Some((b, ms)) = levantar {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(ms));
                b.store(true, Ordering::Relaxed);
            });
        }
        let t = Instant::now();
        let entradas = (0..6).map(|i| Entrada::ruta(&format!("sim{i}"))).collect();
        let r = ejecutar(&cfg, entradas, None, corte).unwrap();
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(cfg.presupuesto.estado().usado, 0, "quedó presupuesto tomado");
        (dt, r.paginas.iter().map(|p| p.error.clone()).collect(), r.paginas.iter().map(|p| p.lineas.len()).collect())
    }

    #[test]
    fn una_llamada_se_corta_por_plazo_o_desde_otro_hilo() {
        // en serie con las pruebas que levantan INYECTAR (global): sin esto, sus pánicos inyectados caían aquí
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (dt, errores, lineas) = llamada_cortada(Corte::default(), None);
        assert!(errores.iter().all(|e| e.is_none()) && lineas.iter().all(|&n| n == 11) && dt > 2.0, "sin corte: {dt:.2} s {errores:?}");
        let (dt, errores, lineas) = llamada_cortada(Corte { plazo: Some(Instant::now() + Duration::from_millis(200)), cancelar: None }, None);
        println!("plazo de 200 ms: {dt:.2} s, {errores:?}");
        assert!(dt < 0.6, "el plazo no cortó: {dt:.2} s");
        assert!(errores.iter().any(|e| e.as_deref() == Some("plazo de la llamada vencido")));
        for (e, n) in errores.iter().zip(&lineas) {
            assert!(e.is_some() || *n == 11, "página con texto a medias: {n} líneas sin error");
        }
        let b = Arc::new(AtomicBool::new(false));
        let (dt, errores, _) = llamada_cortada(Corte { plazo: None, cancelar: Some(b.clone()) }, Some((b, 150)));
        println!("cancelada a los 150 ms: {dt:.2} s, {errores:?}");
        assert!(dt < 0.6, "la bandera no cortó: {dt:.2} s");
        assert!(errores.iter().any(|e| e.as_deref() == Some("llamada cancelada")));
    }

    /// las páginas que esperan presupuesto de píxeles (otra llamada, o un hilo del padre de un `fork` que ya no
    /// existe, lo tiene tomado) también se cortan por plazo o por bandera. Antes la llamada esperaba a que el presupuesto
    /// se soltara (aquí, 3 s; tras un `fork`, nunca) y solo entonces miraba el corte.
    #[test]
    fn la_pagina_que_espera_presupuesto_tambien_se_corta() {
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let llamada = |corte: Corte| {
            let sim = Arc::new(Simulacion { paginas: (0..3).map(|_| PaginaSim { px: 1000, lineas: 2, en_memoria: true, caso: Caso::Normal }).collect(), lento_us: 1_000, ..Default::default() });
            let mut cfg = Config::nueva(PathBuf::from("."));
            cfg.trabajadores = 1;
            cfg.det_trabajadores = 0;
            cfg.presupuesto = Presupuesto::nuevo(1000);
            cfg.simular = Some(sim);
            let ajena = cfg.presupuesto.pedir(1000, &mut None).expect("la otra llamada tiene el presupuesto");
            let suelta = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(3));
                drop(ajena);
            });
            let t = Instant::now();
            let r = ejecutar(&cfg, (0..3).map(|i| Entrada::ruta(&format!("sim{i}"))).collect(), None, corte).unwrap();
            let dt = t.elapsed().as_secs_f64();
            suelta.join().unwrap();
            assert_eq!(cfg.presupuesto.estado().usado, 0, "quedó presupuesto tomado");
            assert_eq!(cfg.presupuesto.estado().esperando, 0, "quedó un turno en la fila");
            (dt, r.paginas.iter().map(|p| p.error.clone()).collect::<Vec<_>>())
        };
        let (dt, errores) = llamada(Corte { plazo: Some(Instant::now() + Duration::from_millis(200)), cancelar: None });
        println!("esperando presupuesto, plazo de 200 ms: {dt:.2} s, {errores:?}");
        assert!(dt < 1.0, "el plazo no cortó la espera de presupuesto: {dt:.2} s");
        assert!(errores.iter().all(|e| e.as_deref() == Some("plazo de la llamada vencido")), "{errores:?}");
        let b = Arc::new(AtomicBool::new(false));
        let b2 = b.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            b2.store(true, Ordering::Relaxed);
        });
        let (dt, errores) = llamada(Corte { plazo: None, cancelar: Some(b) });
        assert!(dt < 1.0, "la bandera no cortó la espera de presupuesto: {dt:.2} s");
        assert!(errores.iter().all(|e| e.as_deref() == Some("llamada cancelada")), "{errores:?}");
        // sin corte, la llamada espera al presupuesto y lee sus páginas
        let (dt, errores) = llamada(Corte::default());
        assert!(dt >= 2.9 && errores.iter().all(Option::is_none), "{dt:.2} s {errores:?}");
    }

    /// la llamada B espera presupuesto (la A lo tiene tomado ~2 s con una página que lo llena). Cortada mientras
    /// espera (bandera a los 100 ms, plazo de 100 ms, bandera levantada antes de llamar o plazo ya vencido), B vuelve
    /// enseguida con sus páginas en error y sin turno en la fila; antes esperaba a que A soltara el presupuesto. A no
    /// se entera y termina entera; al final no queda nada tomado.
    #[test]
    fn el_corte_entra_en_la_espera_de_admision() {
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let p = Presupuesto::nuevo(1000);
        let cfg_de = |sim: Arc<Simulacion>| {
            let mut cfg = Config::nueva(PathBuf::from("."));
            cfg.trabajadores = 2;
            cfg.det_trabajadores = 0;
            cfg.presupuesto = p.clone();
            cfg.simular = Some(sim);
            cfg
        };
        let pag = |px, lineas, en_memoria| PaginaSim { px, lineas, en_memoria, caso: Caso::Normal };
        let cfg_a = cfg_de(Arc::new(Simulacion { paginas: vec![pag(1000, 20, true)], lento_us: 100_000, ..Default::default() }));
        let a = std::thread::spawn(move || ejecutar(&cfg_a, vec![Entrada::ruta("sim0")], None, Corte::default()));
        let t = Instant::now();
        while p.estado().admitidas == 0 {
            assert!(t.elapsed().as_secs() < 10, "A no entró");
            std::thread::yield_now();
        }
        let bandera = |levantada: bool| Arc::new(AtomicBool::new(levantada));
        let casos: Vec<(&str, Corte, Option<u64>)> = vec![
            ("bandera a los 100 ms", Corte { plazo: None, cancelar: Some(bandera(false)) }, Some(100)),
            ("plazo de 100 ms", Corte { plazo: Some(Instant::now() + Duration::from_millis(100)), cancelar: None }, None),
            ("bandera antes de llamar", Corte { plazo: None, cancelar: Some(bandera(true)) }, None),
            ("plazo ya vencido", Corte { plazo: Some(Instant::now()), cancelar: None }, None),
        ];
        for (nombre, mut corte, levantar) in casos {
            if nombre == "plazo de 100 ms" {
                corte.plazo = Some(Instant::now() + Duration::from_millis(100));
            }
            if let (Some(ms), Some(b)) = (levantar, corte.cancelar.clone()) {
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(ms));
                    b.store(true, Ordering::Relaxed);
                });
            }
            // una en memoria (tamaño sabido: pide presupuesto) y una por leer (pregunta si puede abrir): ninguna cabe
            let cfg_b = cfg_de(Arc::new(Simulacion { paginas: vec![pag(600, 3, true), pag(600, 3, false)], ..Default::default() }));
            let t = Instant::now();
            let r = ejecutar(&cfg_b, vec![Entrada::ruta("sim0"), Entrada::ruta("sim1")], None, corte).expect("B");
            let dt = t.elapsed().as_secs_f64();
            let e = p.estado();
            println!("{nombre}: {dt:.3} s, {:?}, {e:?}", r.paginas.iter().map(|p| p.error.clone()).collect::<Vec<_>>());
            assert!(!a.is_finished(), "{nombre}: A ya terminó; la prueba no prueba nada");
            assert!(dt < 0.5, "{nombre}: B esperó a que A soltara el presupuesto ({dt:.2} s)");
            assert!(r.paginas.iter().all(|p| p.error.is_some() && p.lineas.is_empty()), "{nombre}: {:?}", r.paginas);
            assert_eq!((e.admitidas, e.esperando), (1, 0), "{nombre}: B dejó su turno en la fila");
        }
        let ra = a.join().expect("A").expect("A");
        assert!(ra.paginas[0].error.is_none() && ra.paginas[0].lineas.len() == 20, "A: {:?}", ra.paginas[0].error);
        let e = p.estado();
        assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "{e:?}");
    }

    /// una sola `Cancelacion` (la misma bandera) en dos llamadas simultáneas: levantada desde un tercer hilo, corta
    /// las dos. Es de un solo uso: una llamada nueva con la bandera ya levantada sale cortada sin trabajar.
    #[test]
    fn la_misma_bandera_en_dos_llamadas_corta_las_dos() {
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let p = Presupuesto::nuevo(1 << 30);
        let b = Arc::new(AtomicBool::new(false));
        let llamada = |b: Arc<AtomicBool>| {
            let p = p.clone();
            std::thread::spawn(move || {
                let sim = Arc::new(Simulacion { paginas: (0..4).map(|_| PaginaSim { px: 1000, lineas: 10, en_memoria: true, caso: Caso::Normal }).collect(), lento_us: 40_000, ..Default::default() });
                let mut cfg = Config::nueva(PathBuf::from("."));
                cfg.trabajadores = 2;
                cfg.det_trabajadores = 0;
                cfg.presupuesto = p;
                cfg.simular = Some(sim);
                let t = Instant::now();
                let r = ejecutar(&cfg, (0..4).map(|i| Entrada::ruta(&format!("sim{i}"))).collect(), None, Corte { plazo: None, cancelar: Some(b) }).expect("llamada");
                (t.elapsed().as_secs_f64(), r.paginas.iter().map(|p| p.error.clone()).collect::<Vec<_>>())
            })
        };
        let (h1, h2) = (llamada(b.clone()), llamada(b.clone()));
        std::thread::sleep(Duration::from_millis(100));
        b.store(true, Ordering::Relaxed);
        for h in [h1, h2] {
            let (dt, errores) = h.join().expect("hilo");
            assert!(dt < 0.5 && errores.iter().any(|e| e.as_deref() == Some("llamada cancelada")), "{dt:.2} s {errores:?}");
        }
        let (dt, errores) = llamada(b).join().expect("hilo");
        assert!(dt < 0.05 && errores.iter().all(|e| e.as_deref() == Some("llamada cancelada")), "reusada: {dt:.3} s {errores:?}");
        let e = p.estado();
        assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "{e:?}");
    }

    /// el det no miraba el corte. Una página de 4096^2 en memoria con lado 4096 y un trabajador: su det dura más
    /// de medio segundo; con plazo de 150 ms o la bandera levantada a los 100 ms, la llamada vuelve antes de 0.4 s
    /// (antes, al terminar el det). El det cortado se queda en la caché del motor y la lectura siguiente es la misma.
    #[test]
    fn el_corte_entra_en_el_det() {
        let Some(m) = modelos() else {
            eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
            return;
        };
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cfg = Config::nueva(m);
        cfg.cache = None;
        cfg.trabajadores = 1;
        cfg.presupuesto = Presupuesto::nuevo(0);
        let motor = Motor::nuevo(cfg).expect("motor");
        let lado = 4096usize;
        let mut datos = vec![235u8; lado * lado * 3];
        for y in (200..lado - 200).step_by(96) {
            for x in 200..lado - 600 {
                if (x / 37) % 6 != 5 {
                    datos[(y * lado + x) * 3..][..3].fill(20);
                    datos[((y + 20) * lado + x) * 3..][..3].fill(20);
                }
            }
        }
        let img = Imagen { alto: lado, ancho: lado, canales: 3, datos };
        let entrada = || vec![Entrada { nombre: "m".into(), imagen: Some(img.clone()), lado, dpi: 0, pre: false, devolver: false, estricto: false }];
        let antes = motor.procesar_cortable(entrada(), 1, Corte::default()).expect("primera");
        let t = Instant::now();
        let limpio = motor.procesar_cortable(entrada(), 1, Corte::default()).expect("sin corte");
        let sin = t.elapsed().as_secs_f64();
        let det_s = limpio.tiempos.det_red;
        assert_eq!(textos(&antes), textos(&limpio));
        let t = Instant::now();
        let r = motor.procesar_cortable(entrada(), 1, Corte { plazo: Some(Instant::now() + Duration::from_millis(150)), cancelar: None }).expect("plazo");
        let plazo = t.elapsed().as_secs_f64();
        let b = Arc::new(AtomicBool::new(false));
        let b2 = b.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            b2.store(true, Ordering::Relaxed);
        });
        let t = Instant::now();
        let r2 = motor.procesar_cortable(entrada(), 1, Corte { plazo: None, cancelar: Some(b) }).expect("bandera");
        let bandera = t.elapsed().as_secs_f64();
        h.join().unwrap();
        println!("página {lado}^2: sin corte {sin:.3} s (det {det_s:.3} s); plazo 150 ms {plazo:.3} s {:?}; bandera a 100 ms {bandera:.3} s {:?}", r.paginas[0].error, r2.paginas[0].error);
        // el det de 4096^2 duraba 0.89 s en la base y 0.52-0.56 s tras el pool: el umbral fijo de 0.5 s caía
        // por poco; lo que importa es que el corte vuelva bastante antes de lo que dura el det
        assert!(det_s > 0.3, "el det debe durar bastante más que el corte ({det_s:.3} s)");
        let holgura = f64::from(entorno::saneado::HOLGURA_RELOJ);
        let tope = (0.4 * holgura).min(det_s * 0.6);
        assert!(plazo < tope && r.paginas[0].error.as_deref() == Some("plazo de la llamada vencido"), "plazo: {plazo:.3} s");
        assert!(bandera < tope && r2.paginas[0].error.as_deref() == Some("llamada cancelada"), "bandera: {bandera:.3} s");
        let despues = motor.procesar_cortable(entrada(), 1, Corte::default()).expect("después");
        assert_eq!(textos(&despues), textos(&limpio), "el motor leyó otra cosa tras el corte del det");
        assert_eq!(motor.cfg().presupuesto.estado().usado, 0);
        // cancelada antes de llamar: vuelve sin lanzar trabajadores ni tomar estados (antes, cada trabajador tomaba uno)
        motor.soltar_estados();
        let e = entrada();
        let t = Instant::now();
        let r3 = motor.procesar_cortable(e, 4, Corte { plazo: None, cancelar: Some(Arc::new(AtomicBool::new(true))) }).expect("antes");
        let antes_s = t.elapsed().as_secs_f64();
        assert!(antes_s < 0.005 * holgura && r3.paginas[0].error.as_deref() == Some("llamada cancelada"), "antes: {antes_s:.4} s");
        assert_eq!(motor.estados(), 0, "una llamada cancelada antes de empezar creó estados");
    }

    fn con_plazo_de<T: Send + 'static>(seg: u64, f: impl FnOnce() -> T + Send + 'static) -> Option<std::thread::Result<T>> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(catch_unwind(AssertUnwindSafe(f)));
        });
        rx.recv_timeout(Duration::from_secs(seg)).ok()
    }

    fn sin_pistas_de_panico<T>(f: impl FnOnce() -> T) -> T {
        // los pánicos simulados son esperados: no ensucian la salida de la suite
        let previo = std::panic::take_hook();
        std::panic::set_hook(Box::new(|i| {
            if !i.to_string().contains("simulado") {
                eprintln!("{i}");
            }
        }));
        let r = f();
        std::panic::set_hook(previo);
        r
    }

    /// con el presupuesto de píxeles en vuelo, el planificador no se traba con ningún número de trabajadores, de
    /// trabajadores de det ni de páginas en vuelo, con páginas de todos los tamaños (también mayores que el tope, que
    /// entran solas), tamaños sabidos o por leer, errores y pánicos con la reserva tomada. Cada página sale en su lugar
    /// con sus líneas en orden, con dos o más páginas admitidas nunca se pasa del tope, y al terminar no queda nada
    /// reservado ni nadie en la fila.
    #[test]
    fn el_planificador_con_presupuesto_no_se_traba_ni_desordena() {
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        sin_pistas_de_panico(|| {
            let tope = 1_000_000u64;
            let mut corridas = 0;
            let mut rebotes = 0;
            let mut gigante_solo = false;
            for (trab, det_trab, vuelo) in [(1usize, 1usize, 1usize), (2, 1, 0), (3, 0, 2), (4, 3, 0), (8, 3, 6), (8, 0, 8), (16, 0, 12), (16, 2, 3)] {
                for semilla in 0..6u64 {
                    let p = Presupuesto::nuevo(tope);
                    let mut cfg = Config::nueva(PathBuf::new());
                    cfg.trabajadores = trab;
                    cfg.det_trabajadores = det_trab;
                    cfg.en_vuelo = vuelo;
                    cfg.presupuesto = p.clone();
                    let sim = Arc::new(Simulacion { paginas: paginas_sim(60, tope, semilla, semilla % 2 == 1), semilla, ..Default::default() });
                    let s2 = sim.clone();
                    let r = con_plazo_de(60, move || llamada_simulada(&cfg, s2));
                    let r = r.unwrap_or_else(|| panic!("colgado: {trab} trabajadores, {det_trab} de det, en vuelo {vuelo}, semilla {semilla}"));
                    r.expect("pánico fuera de la página").unwrap_or_else(|e| panic!("{trab}/{det_trab}/{vuelo}/{semilla}: {e}"));
                    let e = p.estado();
                    assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "quedó presupuesto tomado: {e:?}");
                    assert!(e.pico_acompanado <= tope, "{e:?}");
                    gigante_solo |= e.pico > tope;
                    rebotes += sim.rebotes.load(SeqCst);
                    corridas += 1;
                }
            }
            assert_eq!(corridas, 48);
            assert!(rebotes > 0, "las pruebas debían hacer rebotar archivos que no cabían");
            assert!(gigante_solo, "alguna página mayor que el tope debía entrar sola");
        });
    }

    /// Como `Pagina.ocr` de Python desde varios hilos: varias llamadas a la vez comparten el presupuesto del proceso.
    /// Ninguna se traba esperando a otra, la página gigante de una llamada no pasa hambre detrás de las chicas de las
    /// demás, y el tope se cumple sumando todas.
    #[test]
    fn varias_llamadas_a_la_vez_comparten_el_presupuesto_sin_trabarse() {
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        sin_pistas_de_panico(|| {
            let tope = 1_000_000u64;
            for ronda in 0..4u64 {
                let p = Presupuesto::nuevo(tope);
                let hilos: Vec<_> = (0..8u64)
                    .map(|h| {
                        let mut cfg = Config::nueva(PathBuf::new());
                        cfg.presupuesto = p.clone();
                        // la mitad como `Pagina.ocr` (una página por llamada, 1 en vuelo, 1 de det), la otra como la CLI
                        let paginas = if h % 2 == 0 {
                            cfg.trabajadores = 2;
                            cfg.det_trabajadores = 1;
                            cfg.en_vuelo = 1;
                            let px = if h == 0 { 3 * tope } else { tope / 3 };
                            vec![PaginaSim { px, lineas: 3, en_memoria: true, caso: Caso::Normal }]
                        } else {
                            cfg.trabajadores = 4;
                            paginas_sim(25, tope, ronda * 100 + h, true)
                        };
                        let sim = Arc::new(Simulacion { paginas, semilla: ronda * 100 + h, ..Default::default() });
                        con_plazo_de(90, move || llamada_simulada(&cfg, sim))
                    })
                    .collect::<Vec<_>>();
                for (h, r) in hilos.into_iter().enumerate() {
                    let r = r.unwrap_or_else(|| panic!("ronda {ronda}: la llamada {h} se colgó"));
                    r.expect("pánico fuera de la página").unwrap_or_else(|e| panic!("ronda {ronda}, llamada {h}: {e}"));
                }
                let e = p.estado();
                assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "{e:?}");
                assert!(e.pico_acompanado <= tope, "{e:?}");
            }
        });
    }

    /// Otra llamada tiene tomado todo el presupuesto y esta no tiene nada en vuelo ni líneas por leer: soltarlo no avisa
    /// a la condición de esta llamada (es de cada llamada), así que sus trabajadores tienen que volver a mirar solos.
    /// Con una espera sin plazo se colgaba para siempre (mutante M3, que la prueba de varias llamadas no cazaba
    /// porque con páginas simuladas tan rápidas casi nunca quedaba una llamada esperando sin trabajo propio).
    #[test]
    fn la_llamada_sin_nada_en_vuelo_ve_el_presupuesto_que_suelta_otra() {
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        sin_pistas_de_panico(|| {
            let tope = 1_000_000u64;
            for en_memoria in [true, false] {
                let p = Presupuesto::nuevo(tope);
                let ajena = p.pedir(tope, &mut None).expect("la primera reserva siempre entra");
                let mut cfg = Config::nueva(PathBuf::new());
                cfg.presupuesto = p.clone();
                cfg.trabajadores = 2;
                cfg.det_trabajadores = 1;
                cfg.en_vuelo = 1;
                let paginas = vec![PaginaSim { px: tope / 2, lineas: 3, en_memoria, caso: Caso::Normal }];
                let sim = Arc::new(Simulacion { paginas, semilla: 7, ..Default::default() });
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let _ = tx.send(catch_unwind(AssertUnwindSafe(|| llamada_simulada(&cfg, sim))));
                });
                std::thread::sleep(Duration::from_millis(100));
                assert!(rx.try_recv().is_err(), "la llamada terminó sin presupuesto (en_memoria={en_memoria})");
                drop(ajena);
                let r = rx
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap_or_else(|_| panic!("la llamada se colgó tras soltarse el presupuesto (en_memoria={en_memoria})"));
                r.expect("pánico fuera de la página").unwrap_or_else(|e| panic!("en_memoria={en_memoria}: {e}"));
                let e = p.estado();
                assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "{e:?}");
            }
        });
    }

    /// El presupuesto pequeño solo cambia el orden en que se abren las páginas, no lo que se lee: las mismas páginas
    /// reales (archivos y en memoria) dan las mismas líneas con un presupuesto de 1 píxel (una página a la vez) que sin
    /// tope.
    #[test]
    fn el_presupuesto_no_cambia_lo_que_se_lee() {
        let Some(m) = modelos() else {
            eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
            return;
        };
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ruta = rutas().remove(0);
        let img = crate::decod::leer(std::path::Path::new(&ruta)).expect("fixture");
        let entradas = || {
            (0..6)
                .map(|i| if i % 2 == 0 { Entrada::ruta(&ruta) } else { Entrada { imagen: Some(img.clone()), ..Entrada::ruta("memoria") } })
                .collect::<Vec<_>>()
        };
        let mut cfg = Config::nueva(m);
        cfg.cache = None;
        cfg.trabajadores = 4;
        cfg.det_trabajadores = 0;
        cfg.presupuesto = Presupuesto::nuevo(0);
        let libre = ejecutar(&cfg, entradas(), None, Corte::default()).expect("sin tope");
        assert!(libre.paginas.iter().all(|p| p.error.is_none() && !p.lineas.is_empty()));
        for tope in [1u64, (img.alto * img.ancho) as u64 + 1, 2 * (img.alto * img.ancho) as u64] {
            let p = Presupuesto::nuevo(tope);
            cfg.presupuesto = p.clone();
            let r = ejecutar(&cfg, entradas(), None, Corte::default()).expect("con tope");
            assert_eq!(textos(&r), textos(&libre), "tope {tope}");
            let e = p.estado();
            assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "{e:?}");
            assert!(e.pico_acompanado <= tope, "tope {tope}: {e:?}");
        }
    }

    fn modelos() -> Option<PathBuf> {
        let d = PathBuf::from(entorno::var_os("MODELOS")?);
        d.join("latin_PP-OCRv5_rec_mobile.onnx").exists().then_some(d)
    }

    /// Corre `procesar` en otro hilo con un plazo: `None` si se colgó.
    fn con_plazo(cfg: Config, rutas: Vec<String>) -> Option<std::thread::Result<Result<Resultado, String>>> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(catch_unwind(AssertUnwindSafe(|| procesar(&cfg, &rutas))));
        });
        rx.recv_timeout(Duration::from_secs(120)).ok()
    }

    fn rutas() -> Vec<String> {
        let f = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("texto.png");
        let f = f.to_string_lossy().into_owned();
        vec![f.clone(), f.clone(), f]
    }

    /// Las dos inyecciones comparten el interruptor global: van en una sola prueba, en serie.
    #[test]
    fn un_panico_fuera_de_catch_unwind_no_cuelga_procesar() {
        let Some(m) = modelos() else {
            eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
            return;
        };
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cfg = Config::nueva(m);
        cfg.cache = None;
        cfg.trabajadores = 4;
        // 1: el posproceso de la página entra en pánico. La página sale con error y las demás se terminan.
        INYECTAR.store(1, SeqCst);
        let r = con_plazo(cfg.clone(), rutas());
        INYECTAR.store(0, SeqCst);
        let r = r.expect("procesar se colgó tras un pánico al cerrar una página");
        let r = r.expect("el pánico al cerrar una página debe quedar en la página").expect("procesar");
        assert_eq!(r.paginas.len(), 3);
        assert!(r.paginas.iter().all(|p| p.error.as_deref().is_some_and(|e| e.contains("pánico"))));
        // 2: un trabajador muere con una línea sin contar. Sin la guardia, los demás esperan esa línea para siempre.
        INYECTAR.store(2, SeqCst);
        let r = con_plazo(cfg.clone(), rutas());
        INYECTAR.store(0, SeqCst);
        let r = r.expect("procesar se colgó tras morir un trabajador");
        assert!(r.is_err(), "la muerte de un trabajador debe llegar como pánico a quien llama");
        // y el motor sigue sirviendo
        let r = con_plazo(cfg, rutas()).expect("colgado").expect("pánico").expect("procesar");
        assert!(r.paginas.iter().all(|p| p.error.is_none() && !p.lineas.is_empty()));
    }

    fn textos(r: &Resultado) -> Vec<Vec<String>> {
        r.paginas.iter().map(|p| p.lineas.iter().map(|l| l.texto.clone()).collect()).collect()
    }

    /// tras un pánico atrapado a mitad de una página (con el det ya corrido) o de una línea (con el rec ya corrido),
    /// `descartar` debe dejar al motor PERSISTENTE (estados guardados entre llamadas, det tibios) leyendo exactamente
    /// igual que antes: nada a medias en los búferes, la caché de det del trabajador ni el estado del rec.
    #[test]
    fn tras_un_panico_atrapado_el_motor_persistente_lee_igual() {
        let Some(m) = modelos() else {
            eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
            return;
        };
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cfg = Config::nueva(m);
        cfg.cache = None;
        cfg.trabajadores = 2;
        let motor = Motor::nuevo(cfg).expect("motor");
        let entradas = || rutas().iter().map(|r| Entrada::ruta(r)).collect::<Vec<_>>();
        let limpio = textos(&motor.procesar(entradas()).expect("limpio"));
        assert!(limpio.iter().all(|p| !p.is_empty()));
        for modo in [3u8, 4] {
            INYECTAR.store(modo, SeqCst);
            let r = motor.procesar(entradas());
            INYECTAR.store(0, SeqCst);
            let r = r.expect("procesar con el pánico inyectado");
            if modo == 3 {
                assert!(r.paginas.iter().all(|p| p.error.as_deref().is_some_and(|e| e.contains("pánico"))), "modo 3");
            } else {
                // la línea 0 de cada página se pierde; el resto se lee
                assert!(r.paginas.iter().all(|p| p.error.is_none() && p.lineas.len() + 1 == limpio[0].len()), "modo 4");
            }
            assert!(motor.estados() > 0, "los estados deben volver al motor");
            for _ in 0..2 {
                let despues = textos(&motor.procesar(entradas()).expect("después"));
                assert_eq!(despues, limpio, "el motor persistente cambió su lectura tras el pánico del modo {modo}");
            }
        }
    }

    fn caja(x0: f32, y0: f32, x1: f32, y1: f32) -> Caja {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn lienzo(alto: usize, ancho: usize) -> Imagen {
        Imagen { alto, ancho, canales: 3, datos: (0..alto * ancho * 3).map(|i| (i * 37 % 251) as u8).collect() }
    }

    /// cajas anidadas (anillos de texto concéntricos) pedían recortes de 12-22 veces la página, todos guardados a
    /// la vez: una imagen de 12000x12000 (PNG de 12.8 MB) pasaba de 8 GB y abortaba el proceso. Ahora es un error de la
    /// página, antes de recortar nada.
    #[test]
    fn cajas_anidadas_que_piden_recortes_de_muchas_paginas_son_un_error_de_la_pagina() {
        let mut cfg = Config::nueva(PathBuf::new());
        cfg.partir_reglas = false;
        let img = lienzo(2400, 2400);
        let anidadas: Vec<Caja> = (0..100).map(|i| { let m = 10.0 * i as f32; caja(m, m, 2399.0 - m, 2399.0 - m) }).collect();
        let pedidos: f64 = anidadas.iter().map(px_recorte).sum();
        assert!(pedidos > 30.0 * 2400.0 * 2400.0, "la prueba debe pedir decenas de páginas: {pedidos}");
        let e = preparar_recortes(&cfg, &img, anidadas, &|| None).unwrap_err();
        assert!(e.contains("TESELA_MAX_RECORTES"), "{e}");
        // una página normal (renglones sin solaparse) pasa entera, con sus recortes
        let renglones: Vec<Caja> = (0..60).map(|i| { let y = 30.0 + 38.0 * i as f32; caja(40.0, y, 2300.0, y + 30.0) }).collect();
        let (c, r) = preparar_recortes(&cfg, &img, renglones, &|| None).unwrap();
        assert_eq!((c.len(), r.iter().flatten().count()), (60, 60));
        // y el tope se puede subir
        cfg.max_recortes = 1000.0;
        let anidadas: Vec<Caja> = (0..3).map(|i| { let m = 10.0 * i as f32; caja(m, m, 599.0 - m, 599.0 - m) }).collect();
        assert_eq!(preparar_recortes(&cfg, &lienzo(600, 600), anidadas, &|| None).unwrap().0.len(), 3);
    }

    /// los recortes miran el corte antes de cada caja; cortados, la página termina con el motivo y no se
    /// recorta ni una caja más.
    #[test]
    fn los_recortes_miran_el_corte_antes_de_cada_caja() {
        let cfg = Config::nueva(PathBuf::new());
        let img = lienzo(400, 400);
        let cajas: Vec<Caja> = (0..8).map(|i| { let y = 10.0 + 40.0 * i as f32; caja(10.0, y, 300.0, y + 20.0) }).collect();
        for k in 1..=8usize {
            let n = AtomicUsize::new(0);
            let cortar = || if n.fetch_add(1, Ordering::Relaxed) + 1 >= k { Some("plazo de la llamada vencido") } else { None };
            let e = preparar_recortes(&cfg, &img, cajas.clone(), &cortar).unwrap_err();
            assert_eq!(e, "plazo de la llamada vencido");
            assert_eq!(n.load(Ordering::Relaxed), k, "se siguió recortando tras el corte");
        }
        assert_eq!(preparar_recortes(&cfg, &img, cajas, &|| None).unwrap().0.len(), 8);
    }

    /// el tope de líneas por página corta antes de recortar (cajas del det) y mientras se parten en reglas.
    #[test]
    fn mas_lineas_que_el_tope_es_un_error_de_la_pagina() {
        let mut cfg = Config::nueva(PathBuf::new());
        cfg.max_cajas = 5;
        let img = lienzo(400, 400);
        let cajas = |n: usize| -> Vec<Caja> { (0..n).map(|i| { let y = 10.0 + 30.0 * i as f32; caja(10.0, y, 300.0, y + 20.0) }).collect() };
        assert_eq!(preparar_recortes(&cfg, &img, cajas(5), &|| None).unwrap().0.len(), 5);
        let e = preparar_recortes(&cfg, &img, cajas(6), &|| None).unwrap_err();
        assert!(e.contains("TESELA_MAX_CAJAS"), "{e}");
        // una caja cruzada por reglas verticales se parte en piezas: también cuentan
        let mut rejilla = lienzo(40, 400);
        rejilla.datos.iter_mut().for_each(|v| *v = 255);
        for y in 0..40 {
            for x in 0..400 {
                let regla = x % 40 < 2;
                let letra = (x % 40) > 12 && (x % 40) < 28 && (12..28).contains(&y) && (x + y) % 3 == 0;
                if regla || letra {
                    rejilla.datos[(y * 400 + x) * 3..(y * 400 + x) * 3 + 3].fill(0);
                }
            }
        }
        let una = vec![caja(0.0, 0.0, 399.0, 39.0)];
        cfg.max_cajas = 4000;
        let piezas = preparar_recortes(&cfg, &rejilla, una.clone(), &|| None).unwrap().0.len();
        assert!(piezas > 5, "la caja debía partirse en las reglas: {piezas} piezas");
        cfg.max_cajas = 5;
        assert!(preparar_recortes(&cfg, &rejilla, una, &|| None).unwrap_err().contains("TESELA_MAX_CAJAS"));
    }

    /// con `lado` enorme (Pagina.ocr de py, `--lado` de la CLI) el det corría a la resolución de la imagen: 150 Mpx
    /// pedían 6.6 GB. La escala de siempre no cambia en tamaños reales.
    #[test]
    fn el_det_de_una_pagina_no_pasa_de_su_tope_de_pixeles() {
        // las extremas: el lado corto sube a 32 y el tope de píxeles solo no basta (3x262140 daba un det de 32x262144)
        for (alto, ancho) in [(12247usize, 12247usize), (65535, 2288), (2288, 65535), (20000, 7000), (3, 262140), (50_000_000, 3)] {
            let e = escala_det(usize::MAX, alto, ancho);
            let (h, w) = (multiplo_32(alto, e), multiplo_32(ancho, e));
            assert!(h * w <= MAX_PIXELES_DET + 64 * (h + w), "{alto}x{ancho} -> det {h}x{w}");
            assert!(h <= MAX_LADO_DET && w <= MAX_LADO_DET, "{alto}x{ancho} -> det {h}x{w}");
        }
        for (limite, alto, ancho) in [(1754usize, 3508usize, 2480usize), (2560, 3300, 2550), (960, 1000, 700), (2560, 9000, 9000), (1754, 20, 30000)] {
            assert_eq!(escala_det(limite, alto, ancho), (limite as f64 / alto.max(ancho) as f64).min(1.0), "{limite} {alto}x{ancho}");
        }
    }

    /// los estados del motor persistente crecen hasta el máximo de trabajadores que corrieron a la vez y
    /// `soltar_det` (lo que hacía `Pagina.liberar`) los dejaba todos, con sus búferes del rec; `soltar_estados` los suelta
    /// y la salida siguiente es la misma.
    #[test]
    fn soltar_estados_suelta_todo_y_no_cambia_la_salida() {
        // en serie con las pruebas que inyectan pánicos: el interruptor es global y tumbaría a estos trabajadores
        let _serie = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(m) = modelos() else {
            eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
            return;
        };
        let mut cfg = Config::nueva(m);
        cfg.cache = None;
        cfg.trabajadores = 2;
        let motor = Motor::nuevo(cfg).expect("motor");
        // 12 páginas: líneas de sobra para que nazcan los 16 trabajadores
        let entrada = || rutas().into_iter().cycle().take(12).map(|r| Entrada::ruta(&r)).collect::<Vec<_>>();
        let antes = motor.procesar_con(entrada(), 2).expect("2 hilos");
        let con_16 = motor.procesar_con(entrada(), 16).expect("16 hilos");
        assert_eq!(textos(&con_16), textos(&antes));
        let n = motor.estados();
        assert!(n > 2, "una llamada de 16 hilos deja más estados que los 2 del motor: {n}");
        motor.soltar_det();
        assert_eq!(motor.estados(), n, "soltar_det suelta solo los det");
        motor.soltar_estados();
        assert_eq!(motor.estados(), 0);
        let despues = motor.procesar_con(entrada(), 2).expect("tras soltar");
        assert_eq!(textos(&despues), textos(&antes));
        assert!(motor.estados() > 0);
    }
}
