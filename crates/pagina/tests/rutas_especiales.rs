//! rutas especiales de Windows en la lectura de documentos. Una tubería con nombre (`\\.\pipe\x.png`)
//! dejaba a `decod::leer` esperando a su servidor y leyendo sin tope (752 MiB en 12 s con `MAX_BYTES` = 512 MiB): ahora
//! vuelve enseguida con un error o con lo poco que la tubería ya tenía. Los dispositivos, las carpetas y los vacíos dan
//! error sin leer nada.
#![cfg(windows)]
#![allow(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type Manejador = isize;
const INVALIDO: Manejador = -1;
const PIPE_ACCESS_OUTBOUND: u32 = 0x2;
const PIPE_TYPE_BYTE_WAIT: u32 = 0;
const ERROR_PIPE_CONNECTED: u32 = 535;

unsafe extern "system" {
    fn CreateNamedPipeW(nombre: *const u16, modo: u32, tipo: u32, instancias: u32, sal: u32, ent: u32, espera: u32, seg: *const u8) -> Manejador;
    fn ConnectNamedPipe(h: Manejador, solapado: *mut u8) -> i32;
    fn WriteFile(h: Manejador, b: *const u8, n: u32, escritos: *mut u32, solapado: *mut u8) -> i32;
    fn CloseHandle(h: Manejador) -> i32;
    fn GetLastError() -> u32;
}

/// Servidor hostil: `instancias` instancias de la tubería; a cada cliente le escribe 64 KiB cada 10 ms (~6 MiB/s) hasta
/// que cierra o hasta `parar`. Devuelve los hilos para esperarlos.
fn servidor(nombre: &str, instancias: u32, parar: Arc<AtomicBool>) -> Vec<std::thread::JoinHandle<u64>> {
    let w: Vec<u16> = format!(r"\\.\pipe\{nombre}").encode_utf16().chain([0]).collect();
    let hs: Vec<Manejador> = (0..instancias)
        .map(|_| {
            // SAFETY: nombre terminado en 0; sin atributos de seguridad (los del usuario).
            let h = unsafe { CreateNamedPipeW(w.as_ptr(), PIPE_ACCESS_OUTBOUND, PIPE_TYPE_BYTE_WAIT, instancias, 1 << 16, 0, 0, std::ptr::null()) };
            assert_ne!(h, INVALIDO, "CreateNamedPipeW");
            h
        })
        .collect();
    hs.into_iter()
        .map(|h| {
            let parar = parar.clone();
            std::thread::spawn(move || {
                // SAFETY: `h` es una instancia propia; ConnectNamedPipe bloquea hasta que llega un cliente.
                let ok = unsafe { ConnectNamedPipe(h, std::ptr::null_mut()) } != 0 || unsafe { GetLastError() } == ERROR_PIPE_CONNECTED;
                let buf = vec![0x55u8; 1 << 16];
                let mut total = 0u64;
                while ok && !parar.load(Ordering::Relaxed) {
                    let mut n = 0u32;
                    // SAFETY: `buf` vive durante la llamada; escritura síncrona.
                    if unsafe { WriteFile(h, buf.as_ptr(), buf.len() as u32, &mut n, std::ptr::null_mut()) } == 0 {
                        break;
                    }
                    total += n as u64;
                    std::thread::sleep(Duration::from_millis(10));
                }
                // SAFETY: cierra la instancia propia una sola vez.
                unsafe { CloseHandle(h) };
                total
            })
        })
        .collect()
}

/// Corre `f` en otro hilo y espera como mucho `plazo`: `None` si no volvió (el hilo queda bloqueado en la tubería).
fn con_plazo<T: Send + 'static>(plazo: Duration, f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(plazo).ok()
}

fn despertar(nombre: &str) {
    // Las instancias que nadie abrió siguen en ConnectNamedPipe: una conexión de cortesía las suelta.
    for _ in 0..4 {
        let _ = std::fs::File::open(format!(r"\\.\pipe\{nombre}"));
    }
}

#[test]
fn una_tuberia_con_nombre_no_bloquea_ni_lee_sin_tope() {
    let parar = Arc::new(AtomicBool::new(false));
    let hilos = servidor("tesela_r3a_png.png", 3, parar.clone());
    let t = Instant::now();
    let r = con_plazo(Duration::from_secs(5), || pagina::decod::leer(std::path::Path::new(r"\\.\pipe\tesela_r3a_png.png")).map(|i| i.alto));
    let dt = t.elapsed();
    parar.store(true, Ordering::Relaxed);
    despertar("tesela_r3a_png.png");
    let escritos: Vec<u64> = hilos.into_iter().map(|h| h.join().unwrap_or(0)).collect();
    let r = r.unwrap_or_else(|| panic!("decod::leer sigue leyendo de la tubería tras {dt:?} (servidor: {escritos:?} bytes)"));
    assert!(r.is_err(), "una tubería no es una imagen: {r:?}");
    assert!(dt < Duration::from_secs(2), "tardó {dt:?}");
    // lo leído no pasa de lo que el servidor alcanzó a dejar en el búfer antes de que se abriera
    assert!(escritos.iter().all(|&b| b <= 4 << 20), "{escritos:?}");
}

#[test]
fn un_npy_que_es_una_tuberia_tampoco_bloquea() {
    let parar = Arc::new(AtomicBool::new(false));
    let hilos = servidor("tesela_r3a_npy.npy", 3, parar.clone());
    let r = con_plazo(Duration::from_secs(5), || pagina::decod::leer(std::path::Path::new(r"\\.\pipe\tesela_r3a_npy.npy")).map(|i| i.alto));
    parar.store(true, Ordering::Relaxed);
    despertar("tesela_r3a_npy.npy");
    for h in hilos {
        let _ = h.join();
    }
    assert!(r.expect("ocr::npy::leer sigue leyendo de la tubería").is_err());
}

/// el cargador de modelos (`onnx::cargar_archivo`: `tesela correr`, uvdoc, los pesos de la cabeza del
/// det) seguía con `File::open` + `read_to_end`: una tubería se leía hasta 512 MiB esperando a su servidor, sin plazo.
#[test]
fn un_modelo_que_es_una_tuberia_tampoco_bloquea() {
    let parar = Arc::new(AtomicBool::new(false));
    let hilos = servidor("tesela_r4a_modelo.onnx", 3, parar.clone());
    let t = Instant::now();
    let r = con_plazo(Duration::from_secs(5), || {
        onnx::cargar_archivo(std::path::Path::new(r"\\.\pipe\tesela_r4a_modelo.onnx"), &onnx::Limites::default()).map(|_| ()).map_err(|e| format!("{e:?}"))
    });
    let dt = t.elapsed();
    parar.store(true, Ordering::Relaxed);
    despertar("tesela_r4a_modelo.onnx");
    let escritos: Vec<u64> = hilos.into_iter().map(|h| h.join().unwrap_or(0)).collect();
    let r = r.unwrap_or_else(|| panic!("onnx::cargar_archivo sigue leyendo de la tubería tras {dt:?} (servidor: {escritos:?} bytes)"));
    assert!(r.is_err(), "una tubería no es un modelo");
    assert!(dt < Duration::from_secs(2), "tardó {dt:?}");
}

#[test]
fn dispositivos_carpetas_y_vacios_dan_error_sin_leer() {
    let dir = std::env::temp_dir().join(format!("tesela_r3a_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vacio = dir.join("vacio.png");
    std::fs::write(&vacio, b"").unwrap();
    let carpeta = dir.join("carpeta.png");
    std::fs::create_dir_all(&carpeta).unwrap();
    for ruta in ["NUL", r"\\.\NUL", "nul.png", "CON", "CONIN$", r"\\?\GLOBALROOT\Device\Null", vacio.to_str().unwrap(), carpeta.to_str().unwrap()] {
        let r = con_plazo(Duration::from_secs(5), {
            let ruta = ruta.to_string();
            move || pagina::decod::leer(std::path::Path::new(&ruta)).map(|i| i.alto)
        });
        assert!(r.unwrap_or_else(|| panic!("{ruta}: no volvió")).is_err(), "{ruta}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
