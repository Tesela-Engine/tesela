//! lo que SOBREVIVE a la llamada en los puntos de entrada de páginas (motor persistente de `Pagina`, la
//! corrida de un disparo de la CLI, el det de `Det` y el rec de `Rec`). Secuencia [grande, chicas, formas distintas];
//! se mide el montón vivo tras cada llamada, sin las dos reservas de búferes (su tope es aparte).
//!
//! El asignador cuenta todo el montón del proceso: las pruebas de este binario van en serie (`SERIE`).
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ocr::Imagen;
use pagina::{Config, Entrada, Motor};

struct Contador;
static VIVOS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Contador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: se delega en el asignador del sistema con el mismo `Layout`.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            VIVOS.fetch_add(l.size(), Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: ídem.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            VIVOS.fetch_add(l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` salió de este asignador con este `Layout`.
        unsafe { System.dealloc(p, l) };
        VIVOS.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        // SAFETY: `p` salió de este asignador con `l`; el sistema copia y libera.
        let q = unsafe { System.realloc(p, l, nuevo) };
        if !q.is_null() {
            if nuevo >= l.size() {
                VIVOS.fetch_add(nuevo - l.size(), Relaxed);
            } else {
                VIVOS.fetch_sub(l.size() - nuevo, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

fn mib(b: usize) -> f64 {
    b as f64 / MIB as f64
}

fn vaciar_reservas() {
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
}

/// Lo vivo ahora, sin las reservas.
fn vivos() -> usize {
    vaciar_reservas();
    VIVOS.load(Relaxed)
}

fn modelos() -> Option<PathBuf> {
    let d = PathBuf::from(entorno::var_os("MODELOS")?);
    d.join("latin_PP-OCRv5_rec_mobile.onnx").exists().then_some(d)
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("texto.png")
}

/// Página blanca de `alto x ancho` con el texto del fixture pegado arriba a la izquierda (recortado si no cabe).
fn pagina_sintetica(alto: usize, ancho: usize) -> Imagen {
    let t = pagina::decod::leer(&fixture()).expect("fixture");
    let mut d = vec![255u8; alto * ancho * 3];
    for y in 0..t.alto.min(alto) {
        let n = t.ancho.min(ancho) * 3;
        d[y * ancho * 3..y * ancho * 3 + n].copy_from_slice(&t.datos[y * t.ancho * 3..y * t.ancho * 3 + n]);
    }
    Imagen { alto, ancho, canales: 3, datos: d }
}

fn entrada(alto: usize, ancho: usize, lado: usize) -> Entrada {
    let mut e = Entrada::ruta("memoria");
    e.imagen = Some(pagina_sintetica(alto, ancho));
    e.lado = lado;
    e
}

/// Formas de la secuencia: 0 = grande (lado de detección 4096: un det de ~4096 x 3072), 1..=10 chicas, 11.. distintas.
fn forma(i: usize) -> (usize, usize, usize) {
    match i {
        0 => (4096, 3072, 4096),
        1..=10 => (640, 480, 0),
        _ => (480 + 32 * (i % 13), 360 + 32 * (i % 7), 0),
    }
}

/// `Pagina` (motor persistente): tras una página grande y luego chicas, el motor no debe retener lo que la grande pidió.
#[test]
fn pagina_persistente_no_retiene_lo_de_la_grande() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = modelos() else {
        eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
        return;
    };
    let mut cfg = Config::nueva(m);
    cfg.cache = None;
    cfg.trabajadores = 2;
    let motor = Motor::nuevo(cfg).expect("motor");
    let correr = |i: usize| {
        let (a, w, l) = forma(i);
        motor.procesar_con(vec![entrada(a, w, l)], 2).expect("página");
    };
    // referencia: el motor tras solo chicas
    for i in 1..=10 {
        correr(i);
    }
    let solo_chicas = vivos();
    correr(0);
    let tras_grande = vivos();
    for i in 1..=10 {
        correr(i);
    }
    let tras_chicas = vivos();
    let mut max_distintas = 0;
    for i in 11..41 {
        correr(i);
        max_distintas = max_distintas.max(vivos());
    }
    eprintln!(
        "Pagina: solo chicas {:.1} MiB; tras la grande +{:.1}; tras chicas +{:.1}; distintas máx +{:.1} (estados {})",
        mib(solo_chicas),
        mib(tras_grande.saturating_sub(solo_chicas)),
        mib(tras_chicas.saturating_sub(solo_chicas)),
        mib(max_distintas.saturating_sub(solo_chicas)),
        motor.estados()
    );
    // Medido: tras la grande +468 MiB (el `Det` del trabajador a la forma grande, `det_cache` = 1: se
    // redimensiona con la página siguiente); tras chicas +1.6 MiB (antes, +48: el mapa de 48 MiB retenido);
    // distintas +7.9 (antes +54).
    assert!(tras_grande.saturating_sub(solo_chicas) <= 640 * MIB, "tras la página grande el motor retiene {:.1} MiB", mib(tras_grande.saturating_sub(solo_chicas)));
    assert!(tras_chicas.saturating_sub(solo_chicas) <= 16 * MIB, "tras volver a páginas chicas el motor retiene {:.1} MiB de la grande", mib(tras_chicas.saturating_sub(solo_chicas)));
    assert!(max_distintas.saturating_sub(solo_chicas) <= 24 * MIB, "páginas de formas distintas dejaron {:.1} MiB retenidos", mib(max_distintas.saturating_sub(solo_chicas)));
}

/// CLI (corrida de un disparo, `pagina::procesar`): lo que queda en el proceso tras la corrida.
#[test]
fn corrida_de_un_disparo_no_deja_nada() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = modelos() else {
        eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
        return;
    };
    let dir = std::env::temp_dir().join(format!("r8_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let guardar = |nombre: &str, a: usize, w: usize| -> String {
        let img = pagina_sintetica(a, w);
        let ruta = dir.join(nombre);
        // PPM P6 en BGR -> RGB
        let mut b = format!("P6\n{w} {a}\n255\n").into_bytes();
        for px in img.datos.chunks_exact(3) {
            b.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        std::fs::write(&ruta, b).unwrap();
        ruta.to_string_lossy().into_owned()
    };
    let grande = guardar("g.ppm", 4000, 3000);
    let chica = guardar("c.ppm", 640, 480);
    let mut cfg = Config::nueva(m);
    cfg.cache = None;
    cfg.trabajadores = 2;
    let _ = pagina::procesar(&cfg, std::slice::from_ref(&chica));
    let base = vivos();
    let r = pagina::procesar(&cfg, &[grande.clone()]);
    let tras_grande = vivos();
    for _ in 0..5 {
        let _ = pagina::procesar(&cfg, std::slice::from_ref(&chica));
    }
    let tras_chicas = vivos();
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!(
        "CLI: grande {:?}; tras la grande +{:.1} MiB; tras chicas +{:.1} MiB",
        r.as_ref().map(|r| r.paginas.len()).map_err(|e| e.clone()),
        mib(tras_grande.saturating_sub(base)),
        mib(tras_chicas.saturating_sub(base))
    );
    // Medido: +0.0 y +0.0 MiB. Una corrida de un disparo suelta todo lo suyo al volver.
    assert!(r.is_ok(), "la corrida de la página grande falló");
    assert!(tras_grande.saturating_sub(base) <= 2 * MIB, "tras la corrida grande quedaron {:.1} MiB", mib(tras_grande.saturating_sub(base)));
    assert!(tras_chicas.saturating_sub(base) <= 2 * MIB, "tras las corridas chicas quedaron {:.1} MiB", mib(tras_chicas.saturating_sub(base)));
}

/// `Det` (el det persistente que `tesela.Det` redimensiona): tras una entrada grande y luego chicas.
#[test]
fn det_redimensionado_no_retiene_lo_de_la_grande() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = modelos() else {
        eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
        return;
    };
    let ruta = det_ruta(&m);
    let mut d = det::Det::cargar(&ruta, 640, 480, det::ConfigDet::con_hilos(4)).expect("det");
    let correr = |d: &mut det::Det, a: usize, w: usize| {
        d.redimensionar(a, w).unwrap();
        let img = vec![200u8; a * w * 3];
        let mut mapa = vec![0f32; a * w];
        d.ejecutar_u8(&img, &mut mapa).unwrap();
    };
    correr(&mut d, 640, 480);
    let base = vivos();
    correr(&mut d, 3072, 2048);
    let tras_grande = vivos();
    for _ in 0..10 {
        correr(&mut d, 640, 480);
    }
    let tras_chicas = vivos();
    let mut max_d = 0;
    for i in 0..30 {
        correr(&mut d, 480 + 32 * (i % 13), 352 + 32 * (i % 7));
        max_d = max_d.max(vivos());
    }
    correr(&mut d, 640, 480);
    let fin = vivos();
    eprintln!(
        "Det: tras la grande +{:.1} MiB; tras chicas +{:.1}; distintas máx +{:.1}; fin +{:.1}",
        mib(tras_grande.saturating_sub(base)),
        mib(tras_chicas.saturating_sub(base)),
        mib(max_d.saturating_sub(base)),
        mib(fin.saturating_sub(base))
    );
    // Medido: tras la grande +269 MiB (los búferes de la forma actual, 3072x2048: se sueltan al redimensionar);
    // tras chicas +4.4; distintas +26.4 (la forma mayor de la serie, 864x544); al final +6.8.
    assert!(tras_grande.saturating_sub(base) <= 384 * MIB, "el Det a 3072x2048 retiene {:.1} MiB", mib(tras_grande.saturating_sub(base)));
    assert!(tras_chicas.saturating_sub(base) <= 16 * MIB, "tras volver a 640x480 el Det retiene {:.1} MiB de la grande", mib(tras_chicas.saturating_sub(base)));
    assert!(max_d.saturating_sub(base) <= 64 * MIB, "formas distintas dejaron {:.1} MiB retenidos", mib(max_d.saturating_sub(base)));
    assert!(fin.saturating_sub(base) <= 16 * MIB, "al volver a 640x480 el Det retiene {:.1} MiB", mib(fin.saturating_sub(base)));
}

/// Ruta de los modelos del det, como la busca el motor.
fn det_ruta(m: &std::path::Path) -> PathBuf {
    m.join("PP-OCRv6_tiny_det.onnx")
}

/// `Rec` (un trabajador del rec, como los de `tesela.Rec` y los del motor): tras una línea del ancho máximo de `Rec`
/// (8192) y luego chicas, lo que el trabajador retiene queda bajo `TOPE_TRABAJADOR_BYTES` de la extensión (96 MiB), que
/// es lo que `Rec` suelta tras cada tanda; y no crece con anchos distintos.
#[test]
fn rec_trabajador_retiene_a_lo_sumo_el_tope_de_la_extension() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = modelos() else {
        eprintln!("TESELA_MODELOS no apunta a los modelos: se omite");
        return;
    };
    let bytes = std::fs::read(m.join("latin_PP-OCRv5_rec_mobile.onnx")).unwrap();
    let plan = rapido::compilar(&bytes).expect("plan del rec");
    let mut tr = rapido::Trabajador::nuevo(&plan);
    let mut correr = |w: usize| {
        let x = vec![0.5f32; 3 * 48 * w];
        plan.correr(&mut tr, &x, w).expect("rec");
        tr.bytes()
    };
    correr(320);
    let base = vivos();
    let grande = correr(8192);
    let tras_grande = vivos();
    let chicas = (0..10).map(|_| correr(320)).max().unwrap_or(0);
    let distintas = (0..30).map(|i| correr(64 + 96 * i)).max().unwrap_or(0);
    let fin = vivos();
    eprintln!(
        "Rec: trabajador {:.1} MiB tras 8192, {:.1} tras chicas, {:.1} máx distintas; montón +{:.1} tras la grande, +{:.1} al final",
        mib(grande),
        mib(chicas),
        mib(distintas),
        mib(tras_grande.saturating_sub(base)),
        mib(fin.saturating_sub(base))
    );
    assert!(grande <= 96 * MIB, "un trabajador del rec retiene {:.1} MiB tras una línea de 8192", mib(grande));
    assert!(fin.saturating_sub(base) <= 96 * MIB + MIB);
}

/// cambiar el tope de la caché de líneas entre corridas de un mismo proceso dejaba la caché anterior reservada
/// (`Box::leak`) con todas sus entradas: alternar dos topes acumulaba una caché llena por cada cambio.
#[test]
fn alternar_el_tope_de_la_cache_de_lineas_no_acumula_caches() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    use pagina::cache::{Lectura, clave, global, id_modelo};
    let modelo = id_modelo(b"r8");
    // llena la caché del tope `mb` (16·mb entradas de 40 KiB, sin pasar del tope) y la suelta
    let llenar = |mb: usize| {
        let c = global(mb);
        for i in 0..(mb * 16) as u32 {
            c.poner(clave(&modelo, 8, 8, &i.to_le_bytes()), std::sync::Arc::new(Lectura { pasos: 10, idxs: vec![3; 2048], confs: vec![0.9; 2048], ts: vec![1; 2048] }));
        }
    };
    llenar(4);
    let base = vivos();
    for i in 0..20 {
        llenar(if i % 2 == 0 { 3 } else { 4 });
    }
    let fin = vivos().saturating_sub(base);
    eprintln!("caché de líneas: 20 cambios de tope dejaron +{:.1} MiB", mib(fin));
    assert!(fin <= 2 * MIB, "alternar el tope de la caché de líneas dejó {:.1} MiB reservados", mib(fin));
}
