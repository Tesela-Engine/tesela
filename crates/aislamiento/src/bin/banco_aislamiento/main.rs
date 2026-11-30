//! Un proceso del banco de aislamiento. Corre documentos por `Rec`, `Det` o `Pagina` en un escenario e
//! imprime `AISL\t<clase>\t<etiqueta>\t<doc>\t<sha256 de la salida>`; quien compara es `tests/aislamiento.rs`.
//!
//! Uso: `banco_aislamiento <rec|det|uvdoc|pagina|paginapre|paginacache> <solo:i|rot:k|pares:m|hilos|lote:k>`, `banco_aislamiento residuo x`, `banco_aislamiento errores x`.
//! Entorno: `AISL_DOCS` (carpeta), `AISL_PATRON` (byte en hex del veneno), `AISL_ROCIAR=1` (rociar las activaciones entre
//! llamadas), `AISL_SABOTAJE` (1-4), `TESELA_MODELOS`.
//!
//! Seguridad: es un binario de pruebas, no biblioteca. Usa `unsafe` en dos sitios: el asignador global que rellena con un
//! patrón los bloques nuevos o liberados (cada bloque `unsafe` dice su condición) y, en Windows, `VirtualQuery` y
//! `ReadProcessMemory` sobre el propio proceso (`residuo.rs`) para buscar restos de un documento anterior.
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU16, Ordering::Relaxed};

use det::{ConfigDet, Det};
use ocr::imagen::Imagen;
use pagina::{Config, Entrada, Motor};
use sha2::{Digest, Sha256};

mod errores;
mod residuo;

const APAGADO: u16 = 0x100;
static BYTE: AtomicU16 = AtomicU16::new(APAGADO);

/// Asignador de prueba: todo bloque nuevo o devuelto se llena con el patrón; `alloc_zeroed` sigue dando ceros.
struct Envenenador;

fn rociar(p: *mut u8, n: usize) {
    let b = BYTE.load(Relaxed);
    if b != APAGADO && !p.is_null() {
        // SAFETY: `p` apunta a un bloque de al menos `n` bytes que este asignador acaba de dar o está por liberar.
        unsafe { std::ptr::write_bytes(p, b as u8, n) };
    }
}

// SAFETY: delega en `System`; el relleno no sale del bloque y `realloc` respeta el contrato (copia, y el resto es veneno).
unsafe impl GlobalAlloc for Envenenador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        rociar(p, l.size());
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        rociar(p, l.size());
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if BYTE.load(Relaxed) == APAGADO {
            return unsafe { System.realloc(p, l, n) };
        }
        // SAFETY: `n` no desborda ni es cero por contrato de `GlobalAlloc::realloc`.
        let nuevo = unsafe { Layout::from_size_align_unchecked(n, l.align()) };
        let q = unsafe { self.alloc(nuevo) };
        if !q.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(p, q, l.size().min(n));
                self.dealloc(p, l);
            }
        }
        q
    }
}

#[global_allocator]
static ASIGNADOR: Envenenador = Envenenador;

struct Doc {
    nombre: String,
    img: Imagen,
}

fn modelos() -> PathBuf {
    entorno::var_os("MODELOS").map(PathBuf::from).expect("TESELA_MODELOS")
}

fn documentos() -> Vec<Doc> {
    let dir = std::env::var_os("AISL_DOCS").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../pagina/tests/fixtures"));
    let mut rutas: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("AISL_DOCS")
        .flatten()
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("png" | "jpg")))
        .collect();
    rutas.sort();
    rutas
        .iter()
        .map(|r| Doc { nombre: r.file_name().unwrap().to_string_lossy().into_owned(), img: pagina::decod::leer(r).expect("documento") })
        .collect()
}

/// Lo que corre un documento y devuelve el hash de su salida.
trait Banco: Send {
    fn correr(&mut self, d: &Doc) -> String;
    /// Otra instancia para el segundo hilo: comparte lo que el motor comparte entre hilos.
    fn otro(&self) -> Box<dyn Banco>;
}

fn hex(h: Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn bytes_f32(h: &mut Sha256, s: &[f32]) {
    for x in s {
        h.update(x.to_bits().to_le_bytes());
    }
}

/// Muestreo por el vecino más cercano: solo sirve para sacar entradas distintas de un documento.
fn muestrear(im: &Imagen, y0: usize, alto_o: usize, alto: usize, ancho: usize) -> Vec<u8> {
    let mut d = Vec::with_capacity(alto * ancho * 3);
    for y in 0..alto {
        let yo = (y0 + y * alto_o / alto).min(im.alto - 1);
        for x in 0..ancho {
            let xo = x * im.ancho / ancho;
            d.extend_from_slice(&im.datos[(yo * im.ancho + xo) * 3..(yo * im.ancho + xo) * 3 + 3]);
        }
    }
    d
}

struct BancoRec {
    plan: Arc<rapido::Plan>,
    tr: rapido::Trabajador,
    trs: Vec<rapido::Trabajador>,
}

/// Tiras del documento a alto 48 y anchos distintos: `(3·48·w normalizado, w)`.
fn lineas(im: &Imagen) -> Vec<(Vec<f32>, usize)> {
    const ANCHOS: [usize; 6] = [320, 96, 1280, 480, 2048, 160];
    let tira = (im.alto / 16).max(1);
    ANCHOS
        .iter()
        .enumerate()
        .map(|(k, &w)| {
            let u8s = muestrear(im, (k + 1) * im.alto / 8, tira, 48, w);
            let mut x = vec![0.0f32; 3 * 48 * w];
            for c in 0..3 {
                for p in 0..48 * w {
                    x[c * 48 * w + p] = (u8s[p * 3 + c] as f32 / 255.0 - 0.5) / 0.5;
                }
            }
            (x, w)
        })
        .collect()
}

impl BancoRec {
    fn nuevo() -> BancoRec {
        let bytes = std::fs::read(modelos().join("latin_PP-OCRv5_rec_mobile.onnx")).expect("rec");
        let plan = rapido::compilar_con(&bytes, pagina::motor::precision_por_defecto(None)).expect("compilar");
        let plan = plan.con_profundidad(rapido::ConfigProf::para_trabajadores(4));
        Self::con(Arc::new(plan))
    }
    fn con(plan: Arc<rapido::Plan>) -> BancoRec {
        let tr = rapido::Trabajador::nuevo(&plan);
        let trs = (0..3).map(|_| rapido::Trabajador::nuevo(&plan)).collect();
        BancoRec { plan, tr, trs }
    }
}

impl Banco for BancoRec {
    fn correr(&mut self, d: &Doc) -> String {
        let mut h = Sha256::new();
        let ls = lineas(&d.img);
        for (x, w) in &ls {
            bytes_f32(&mut h, self.plan.correr(&mut self.tr, x, *w).expect("rec"));
        }
        let (xs, ws): (Vec<&[f32]>, Vec<usize>) = ls[..3].iter().map(|(x, w)| (&x[..], *w)).unzip();
        self.plan.correr_bloque(&mut self.trs, &xs, &ws).expect("bloque");
        for t in &self.trs {
            bytes_f32(&mut h, t.salida_de(self.plan.clases()));
        }
        hex(h)
    }
    fn otro(&self) -> Box<dyn Banco> {
        Box::new(Self::con(self.plan.clone()))
    }
}

struct BancoDet {
    d: Option<Det>,
    mapa: Vec<f32>,
}

impl Banco for BancoDet {
    fn correr(&mut self, doc: &Doc) -> String {
        let im = &doc.img;
        let ajustar = |n: usize| (n.min(1600) / 32).max(2) * 32;
        let (alto, ancho) = (ajustar(im.alto), ajustar(im.ancho));
        let img = muestrear(im, 0, im.alto, alto, ancho);
        let ruta = modelos().join("PP-OCRv6_tiny_det.onnx");
        match &mut self.d {
            Some(d) => d.redimensionar(alto, ancho).expect("redimensionar"),
            None => self.d = Some(Det::cargar(&ruta, alto, ancho, ConfigDet::con_hilos(2)).expect("det")),
        }
        self.mapa.clear();
        self.mapa.resize(alto * ancho, 0.0);
        entorno::veneno::rociar_f32(&mut self.mapa);
        self.d.as_mut().unwrap().ejecutar_u8(&img, &mut self.mapa).expect("det");
        let mut h = Sha256::new();
        bytes_f32(&mut h, &self.mapa);
        hex(h)
    }
    fn otro(&self) -> Box<dyn Banco> {
        Box::new(BancoDet { d: None, mapa: Vec::new() })
    }
}

struct BancoPagina {
    motor: Arc<Motor>,
    pre: bool,
}

const HILOS_PAGINA: usize = 4;

fn motor() -> Motor {
    motor_con_cache(0)
}

fn motor_con_cache(cache_rec_mb: usize) -> Motor {
    motor_con(cache_rec_mb, None)
}

fn motor_con(cache_rec_mb: usize, precision: Option<rapido::Precision>) -> Motor {
    let mut cfg = Config::nueva(modelos());
    cfg.precision = precision.unwrap_or(cfg.precision);
    cfg.cache = None;
    cfg.trabajadores = HILOS_PAGINA;
    cfg.detalle = true;
    cfg.cache_rec_mb = cache_rec_mb;
    Motor::nuevo(cfg).expect("motor")
}

/// La caché del rec es de todo el proceso: un motor f32 pasa primero y uno bf16 después, con la misma caché. Cada documento
/// tiene que dar lo que da el bf16 sin caché; si no, el resultado de un motor depende de lo que corrió el otro.
fn cruce_de_precision() {
    let docs = documentos();
    let leer = |m: &Motor, d: &Doc| {
        let r = m.procesar_con(vec![entrada(d, false)], HILOS_PAGINA).expect("procesar");
        hash_pagina(&r.paginas[0])
    };
    let (solo, f32s) = (motor_con(0, Some(rapido::Precision::Bf16)), motor_con(64, Some(rapido::Precision::F32)));
    let base: Vec<String> = docs.iter().map(|d| leer(&solo, d)).collect();
    let de_f32: Vec<String> = docs.iter().map(|d| leer(&f32s, d)).collect();
    let bf16 = motor_con(64, Some(rapido::Precision::Bf16));
    let mut distintas = 0;
    for (i, d) in docs.iter().enumerate() {
        let h = leer(&bf16, d);
        distintas += usize::from(h != base[i]);
        println!("AISL\tcruce\tbf16\t{}\t{}\t{}", d.nombre, h == base[i], base[i] != de_f32[i]);
    }
    println!("AISLC\t{distintas} de {} distintas", docs.len());
    std::process::exit(i32::from(distintas != 0));
}

fn entrada(d: &Doc, pre: bool) -> Entrada {
    let mut e = Entrada::ruta(&d.nombre);
    e.imagen = Some(Imagen { alto: d.img.alto, ancho: d.img.ancho, canales: d.img.canales, datos: d.img.datos.clone() });
    e.pre = pre;
    e.devolver = pre;
    e
}

fn hash_pagina(p: &pagina::motor::ResultadoPagina) -> String {
    let mut h = Sha256::new();
    h.update(format!("{}x{} {}x{} {:?} {:?} {:?}", p.alto, p.ancho, p.det_alto, p.det_ancho, p.lineas, p.error, p.pre).as_bytes());
    if let Some(i) = &p.imagen {
        h.update(&i.datos);
    }
    hex(h)
}

impl Banco for BancoPagina {
    fn correr(&mut self, d: &Doc) -> String {
        let r = self.motor.procesar_con(vec![entrada(d, self.pre)], HILOS_PAGINA).expect("procesar");
        hash_pagina(&r.paginas[0])
    }
    fn otro(&self) -> Box<dyn Banco> {
        Box::new(BancoPagina { motor: self.motor.clone(), pre: self.pre })
    }
}

/// UVDoc: el único modelo de la página que corre por `ejecutor` y los tensores de `nucleo` (la segunda reserva).
struct BancoUvdoc {
    u: Arc<pagina::uvdoc::Uvdoc>,
}

impl Banco for BancoUvdoc {
    fn correr(&mut self, d: &Doc) -> String {
        let mut h = Sha256::new();
        h.update(&self.u.enderezar(&d.img).expect("uvdoc").datos);
        hex(h)
    }
    fn otro(&self) -> Box<dyn Banco> {
        Box::new(BancoUvdoc { u: self.u.clone() })
    }
}

fn banco(clase: &str) -> Box<dyn Banco> {
    match clase {
        "rec" => Box::new(BancoRec::nuevo()),
        "det" => Box::new(BancoDet { d: None, mapa: Vec::new() }),
        "uvdoc" => Box::new(BancoUvdoc { u: Arc::new(pagina::uvdoc::Uvdoc::cargar(&modelos().join("uvdoc.onnx")).expect("uvdoc")) }),
        "pagina" => Box::new(BancoPagina { motor: Arc::new(motor()), pre: false }),
        "paginapre" => Box::new(BancoPagina { motor: Arc::new(motor()), pre: true }),
        "paginacache" => Box::new(BancoPagina { motor: Arc::new(motor_con_cache(64)), pre: false }),
        otro => panic!("clase desconocida: {otro}"),
    }
}

fn entre_llamadas(rociar: bool) {
    if rociar {
        rutinas::veneno::rociar_activaciones();
    }
}

/// Todos los documentos en una sola llamada: el lote no debe cambiar la salida de ninguna página.
fn lote(k: usize, pre: bool) {
    let docs = documentos();
    let n = docs.len();
    let m = motor();
    let es: Vec<Entrada> = (0..n).map(|j| entrada(&docs[(j + k) % n], pre)).collect();
    let r = m.procesar_con(es, HILOS_PAGINA).expect("lote");
    for p in &r.paginas {
        println!("AISL\tpagina\tlote:{k}\t{}\t{}", p.ruta, hash_pagina(p));
    }
}

fn escenario(clase: &str, esc: &str) {
    if let Some(k) = esc.strip_prefix("lote:") {
        return lote(k.parse().unwrap(), clase == "paginapre");
    }
    let docs = documentos();
    let n = docs.len();
    let rocio = std::env::var_os("AISL_ROCIAR").is_some();
    let informa = |et: &str, d: &Doc, h: String| println!("AISL\t{clase}\t{et}\t{}\t{h}", d.nombre);
    let mut b = banco(clase);
    if let Some(i) = esc.strip_prefix("solo:") {
        let d = &docs[i.parse::<usize>().unwrap()];
        informa(esc, d, b.correr(d));
    } else if let Some(k) = esc.strip_prefix("rot:") {
        let k: usize = k.parse().unwrap();
        for j in 0..n {
            let d = &docs[(j + k) % n];
            informa(esc, d, b.correr(d));
            entre_llamadas(rocio);
        }
    } else if let Some(m) = esc.strip_prefix("pares:") {
        // `m` documentos repartidos por la lista: todos los pares A->B entre ellos, sobre la misma instancia.
        let m: usize = m.parse::<usize>().unwrap().min(n);
        let elegidos: Vec<usize> = (0..m).map(|i| i * n / m).collect();
        for &a in &elegidos {
            for &c in elegidos.iter().filter(|&&c| c != a) {
                b.correr(&docs[a]);
                entre_llamadas(rocio);
                let h = b.correr(&docs[c]);
                informa(&format!("par:{a}>{c}"), &docs[c], h);
                entre_llamadas(rocio);
            }
        }
    } else if esc == "hilos" {
        let mut b2 = b.otro();
        std::thread::scope(|s| {
            let docs = &docs;
            s.spawn(move || {
                for j in 0..2 * n {
                    let d = &docs[j % n];
                    informa("hilo:0", d, b.correr(d));
                }
            });
            s.spawn(move || {
                for j in 0..2 * n {
                    let d = &docs[(2 * n - 1 - j) % n];
                    informa("hilo:1", d, b2.correr(d));
                }
            });
        });
    } else {
        panic!("escenario desconocido: {esc}");
    }
}

fn main() {
    if let Some(p) = std::env::var_os("AISL_PATRON") {
        let b = u8::from_str_radix(p.to_str().unwrap(), 16).unwrap();
        entorno::veneno::fijar(Some(b));
        BYTE.store(b as u16, Relaxed);
    }
    if let Some(s) = std::env::var_os("AISL_SABOTAJE") {
        entorno::veneno::fijar_sabotaje(s.to_str().unwrap().parse().unwrap());
    }
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "residuo" => residuo::correr(),
        "errores" => errores::correr(),
        "cruce" => cruce_de_precision(),
        _ => escenario(&a[1], &a[2]),
    }
}
