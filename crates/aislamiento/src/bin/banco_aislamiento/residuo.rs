//! H4: qué queda de un documento en la memoria viva del proceso. Se corre una página con ruido (cada ventana de 8 bytes
//! es única), se anotan hashes de ventanas de lo que el motor maneja y se recorre toda la memoria privada legible del
//! proceso buscándolas, byte a byte: tras la llamada, tras `liberar()` y tras otra página encima.
//!
//! Lo anotado son hashes de ventanas (`entorno::veneno`): los mapas de este módulo no contienen los bytes buscados.
use std::collections::HashMap;
use std::ffi::c_void;

use entorno::veneno::{self, FAM_DET, FAM_FAMILIAS, FAM_ORIGINAL, FAM_RECORTE, FAM_TENSOR, FAM_TEXTO};
use ocr::imagen::Imagen;
use pagina::Entrada;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Mbi {
    base: usize,
    base_reserva: usize,
    proteccion_reserva: u32,
    particion: u16,
    _r0: u16,
    tam: usize,
    estado: u32,
    proteccion: u32,
    tipo: u32,
    _r1: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualQuery(p: *const c_void, b: *mut Mbi, n: usize) -> usize;
    fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(h: *mut c_void, p: *const c_void, d: *mut c_void, n: usize, leidos: *mut usize) -> i32;
}

/// Un tramo de lo recorrido: se copia con `ReadProcessMemory` porque una página puede desaparecer entre la consulta y la
/// lectura (el montón devuelve memoria en otros hilos), y leerla directamente sería un fallo de protección.
const TRAMO: usize = 1 << 20;

const MEM_COMMIT: u32 = 0x1000;
const MEM_PRIVATE: u32 = 0x20000;
const LEGIBLE: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
const PAGE_GUARD: u32 = 0x100;
const NOMBRES: [&str; FAM_FAMILIAS as usize] = ["original", "det", "recorte", "tensor", "texto"];

fn regiones() -> Vec<Mbi> {
    let (mut p, mut v) = (0usize, Vec::new());
    let mut m = Mbi::default();
    // SAFETY: `VirtualQuery` solo escribe en `m`, de `size_of::<Mbi>()` bytes.
    while unsafe { VirtualQuery(p as *const c_void, &mut m, size_of::<Mbi>()) } != 0 {
        if m.estado == MEM_COMMIT && m.tipo == MEM_PRIVATE && m.proteccion & LEGIBLE != 0 && m.proteccion & PAGE_GUARD == 0 {
            v.push(m);
        }
        p = m.base + m.tam;
    }
    v
}

struct Tabla {
    /// Por largo de ventana (8 para el texto, `VENTANA` para los píxeles): huella -> familia.
    familia: [(usize, HashMap<u64, u8>); 2],
    filtro: Vec<u64>,
    /// Muestras por familia y paso de cada una.
    total: [usize; FAM_FAMILIAS as usize],
    paso: [usize; FAM_FAMILIAS as usize],
}

fn tabla() -> Tabla {
    let mut t = Tabla { familia: [(8, HashMap::new()), (veneno::VENTANA, HashMap::new())], filtro: vec![0; 1 << 21], total: [0; 5], paso: [64, 64, 64, 64, 8] };
    for m in veneno::muestras() {
        let mapa = &mut t.familia[(m.largo as usize != 8) as usize].1;
        if mapa.insert(m.clave, m.familia).is_none() {
            t.total[m.familia as usize] += 1;
        }
        t.filtro[(m.filtro >> 6 & 0x1F_FFFF) as usize] |= 1 << (m.filtro & 63);
    }
    t
}

fn barrer(t: &Tabla, etapa: &str) {
    let mut vistos: HashMap<u64, u8> = HashMap::new();
    let mut por_region: HashMap<(u8, usize), (usize, usize)> = HashMap::new();
    let mut copia = vec![0u8; TRAMO + 8];
    let propia = copia.as_ptr() as usize;
    let rs = regiones();
    let total: usize = rs.iter().map(|r| r.tam).sum();
    for r in rs.iter().filter(|r| !(r.base..r.base + r.tam).contains(&propia)) {
        for ini in (0..r.tam).step_by(TRAMO) {
            let n = (TRAMO + 8).min(r.tam - ini);
            let mut leidos = 0usize;
            // SAFETY: `copia` tiene `TRAMO + 8` bytes; si la página ya no está, la llamada falla y no escribe de más.
            let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), (r.base + ini) as *const c_void, copia.as_mut_ptr().cast(), n, &mut leidos) };
            if ok == 0 {
                continue;
            }
            for off in 0..leidos.saturating_sub(veneno::VENTANA) {
                let h = veneno::huella_n(&copia[off..off + 8]);
                if t.filtro[(h >> 6 & 0x1F_FFFF) as usize] >> (h & 63) & 1 == 0 {
                    continue;
                }
                for (largo, mapa) in &t.familia {
                    let k = veneno::huella_n(&copia[off..off + largo]);
                    if let Some(&f) = mapa.get(&k) {
                        vistos.insert(k, f);
                        let e = por_region.entry((f, r.base_reserva)).or_insert((0, r.tam));
                        e.0 += 1;
                        e.1 = e.1.max(r.tam);
                    }
                }
            }
        }
    }
    copia.fill(0);
    let mut por_familia = [0usize; 5];
    for f in vistos.values() {
        por_familia[*f as usize] += 1;
    }
    println!("AISLR\t{etapa}\tmemoria privada legible {:.1} MiB en {} regiones", total as f64 / (1 << 20) as f64, rs.len());
    for f in 0..FAM_FAMILIAS as usize {
        let (halladas, de) = (por_familia[f], t.total[f]);
        let mut top: Vec<_> = por_region.iter().filter(|(k, _)| k.0 as usize == f).map(|(k, v)| (v.0, k.1, v.1)).collect();
        top.sort_unstable_by(|a, b| b.cmp(a));
        let donde: Vec<String> = top.iter().take(3).map(|(n, b, tam)| format!("{b:#x}+{}KiB:{n}", tam / 1024)).collect();
        println!(
            "AISLR\t{etapa}\t{}\tmuestras {halladas}/{de} ({:.2} %), unos {} KiB, regiones {}: {}",
            NOMBRES[f],
            100.0 * halladas as f64 / de.max(1) as f64,
            halladas * t.paso[f] / 1024,
            top.len(),
            donde.join(" ")
        );
    }
}

/// La página con ruido: cada byte cambia unas unidades, y el texto sigue leyéndose.
fn con_ruido(im: &Imagen, semilla: u64) -> Imagen {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ semilla;
    let datos = im
        .datos
        .iter()
        .map(|&b| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            b.saturating_add((s >> 60) as u8).saturating_sub(7)
        })
        .collect();
    Imagen { alto: im.alto, ancho: im.ancho, canales: im.canales, datos }
}

fn procesar(m: &pagina::Motor, im: Imagen) -> pagina::Resultado {
    let mut e = Entrada::ruta("residuo");
    e.imagen = Some(im);
    m.procesar_con(vec![e], crate::HILOS_PAGINA).expect("procesar")
}

pub fn correr() {
    let docs = crate::documentos();
    let m = crate::motor();
    let mut a = con_ruido(&docs[0].img, 1);
    let mut b = con_ruido(&docs[1].img, 2);
    veneno::anotar(FAM_ORIGINAL, &a.datos, 64, veneno::VENTANA);
    veneno::fijar_anotar(true);
    let copia = Imagen { alto: a.alto, ancho: a.ancho, canales: a.canales, datos: a.datos.clone() };
    a.datos.fill(0);
    let r = procesar(&m, copia);
    veneno::fijar_anotar(false);
    println!("AISLR\tlineas {}", r.paginas[0].lineas.len());
    for l in &r.paginas[0].lineas {
        veneno::anotar(FAM_TEXTO, l.texto.as_bytes(), 8, 8);
    }
    drop(r);
    drop(docs);
    let t = tabla();
    let _ = (FAM_DET, FAM_RECORTE, FAM_TENSOR);
    barrer(&t, "tras la llamada");
    // Lo que limpiar costaría: las dos reservas son lo grande que queda entre llamadas.
    let retenido = rutinas::estado_reserva().1 + nucleo::bytes_reserva_tensores();
    let mut v = vec![1u8; retenido.max(1)];
    let t0 = std::time::Instant::now();
    v.fill(0);
    std::hint::black_box(&v);
    println!("AISLR\treservas retenidas {:.1} MiB; ponerlas a cero {:.2} ms", retenido as f64 / (1 << 20) as f64, t0.elapsed().as_secs_f64() * 1e3);
    drop(v);
    m.soltar_estados();
    rutinas::vaciar_reserva();
    nucleo::vaciar_reserva_tensores();
    barrer(&t, "tras liberar");
    let copia = Imagen { alto: b.alto, ancho: b.ancho, canales: b.canales, datos: std::mem::take(&mut b.datos) };
    drop(procesar(&m, copia));
    barrer(&t, "tras otra pagina");
}
