//! Lectura de las variables de entorno de Tesela, todas con el prefijo `TESELA_`.
//!
//! Todo el motor lee su entorno por aquí: `var("ISA")` lee `TESELA_ISA`. Es el crate más bajo del espacio de trabajo
//! (sin dependencias) para que lo use cualquiera.
#![cfg_attr(not(any(test, tesela_asan, tesela_msan)), forbid(unsafe_code))]

pub mod saneado;

#[cfg(feature = "veneno")]
pub mod veneno;

use std::env::VarError;
use std::ffi::OsString;

const PREFIJO: &str = "TESELA_";

/// Como `std::env::var`, para `TESELA_<sufijo>`.
pub fn var(sufijo: &str) -> Result<String, VarError> {
    std::env::var(format!("{PREFIJO}{sufijo}"))
}

/// Carpeta de los modelos ONNX: `TESELA_MODELOS` y, si no está, `modelos/` en la raíz del espacio
/// de trabajo. Los modelos no vienen en el repositorio.
pub fn carpeta_modelos() -> std::path::PathBuf {
    var_os("MODELOS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("modelos"))
}

/// Como `std::env::var_os`, para `TESELA_<sufijo>`.
pub fn var_os(sufijo: &str) -> Option<OsString> {
    std::env::var_os(format!("{PREFIJO}{sufijo}"))
}

/// Por qué `leer_acotado` no devolvió los bytes.
#[derive(Debug)]
pub enum ErrorLectura {
    /// No se pudo abrir o leer (incluye los dispositivos `NUL` y `CON`, que no dan metadatos).
    Io(std::io::Error),
    /// Carpeta u otra cosa que no es un archivo regular (en Unix, también una FIFO o un dispositivo).
    NoRegular,
    /// Cero bytes: un archivo vacío o una tubería con nombre de Windows sin datos esperando.
    Vacio,
    /// Pasa del tope (el tamaño que tenía al abrirlo).
    Grande { bytes: u64, tope: u64 },
}

impl std::fmt::Display for ErrorLectura {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErrorLectura::Io(e) => write!(f, "{e}"),
            ErrorLectura::NoRegular => write!(f, "no es un archivo regular"),
            ErrorLectura::Vacio => write!(f, "está vacío (o es una tubería sin datos)"),
            ErrorLectura::Grande { bytes, tope } => write!(f, "pesa {bytes} bytes y el tope es {tope}"),
        }
    }
}

/// Lee entero un archivo de datos con tope. Lo abre UNA vez y lee como mucho el tamaño que tenía al
/// abrirlo: un archivo que crece mientras se lee no pasa del tope, y una tubería con nombre de Windows (`\\.\pipe\x`,
/// que `std` da por archivo regular con el tamaño de lo que hay en su búfer) entrega solo lo que ya tiene y nunca deja
/// al proceso esperando a su servidor. Antes, `metadata` + `fs::read` leía de una tubería sin fin ni tope (752 MiB en
/// 12 s con un tope de 512). Al abrir pide `SecurityAnonymous`: el servidor de una tubería no puede suplantar al proceso.
pub fn leer_acotado(ruta: &std::path::Path, tope: u64) -> Result<Vec<u8>, ErrorLectura> {
    use std::io::Read;
    let mut op = std::fs::OpenOptions::new();
    op.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // std añade SECURITY_SQOS_PRESENT; 0 = SECURITY_ANONYMOUS
        op.security_qos_flags(0);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NONBLOCK: abrir una FIFO no espera a que aparezca un escritor
        op.custom_flags(0o4000);
    }
    let f = op.open(ruta).map_err(ErrorLectura::Io)?;
    let meta = f.metadata().map_err(ErrorLectura::Io)?;
    if !meta.is_file() {
        return Err(ErrorLectura::NoRegular);
    }
    let largo = meta.len();
    if largo == 0 {
        return Err(ErrorLectura::Vacio);
    }
    if largo > tope {
        return Err(ErrorLectura::Grande { bytes: largo, tope });
    }
    let mut datos = Vec::with_capacity(largo as usize);
    f.take(largo).read_to_end(&mut datos).map_err(ErrorLectura::Io)?;
    Ok(datos)
}

/// ¿`nombre` (un componente de ruta) es un nombre reservado de Windows? Un dispositivo (`CON`, `NUL`, `COM1`, `LPT1`...)
/// se abre por esos nombres con o sin extensión (`NUL.json` es `NUL`), con espacios o puntos al final y con un flujo
/// alterno detrás de `:`. Escribir un resultado ahí lo pierde (`NUL`), lo manda a la consola (`CON`) o a un puerto.
pub fn es_nombre_reservado(nombre: &str) -> bool {
    let base = nombre.split(':').next().unwrap_or("");
    let base = base.split('.').next().unwrap_or("").trim_end_matches([' ', '.']).to_ascii_uppercase();
    if matches!(base.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$") {
        return true;
    }
    let puerto = |p: &str| base.strip_prefix(p).is_some_and(|n| matches!(n, "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "\u{b9}" | "\u{b2}" | "\u{b3}"));
    puerto("COM") || puerto("LPT")
}

/// ¿Son `a` y `b` el mismo archivo? Por ruta canónica y, en Unix, por (dispositivo, inodo): un enlace duro o simbólico
/// al mismo archivo cuenta. Lo que no existe o no se puede abrir no es el mismo.
pub fn mismo_archivo(a: &std::path::Path, b: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return x.dev() == y.dev() && x.ino() == y.ino();
        }
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// Comprueba que `ruta` sea un destino aceptable para un resultado, ANTES de gastar el trabajo que lo
/// produce. Rechaza: un nombre de dispositivo o un flujo alterno de Windows (`NUL`, `CON`, `COM1`, `a.json:x`, `\.\...`),
/// un enlace simbólico (se escribiría en el archivo al que apunta, que puede ser de otro), algo que existe y no es un
/// archivo regular (carpeta, tubería, dispositivo) y un archivo que sea una de las `entradas` (se destruiría la entrada
/// al terminar). Un enlace duro de Windows a una entrada no se detecta: `std` estable no da el índice del archivo.
pub fn validar_salida(ruta: &std::path::Path, entradas: &[&std::path::Path]) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let malo = |m: String| Err(Error::new(ErrorKind::InvalidInput, m));
    let Some(nombre) = ruta.file_name().and_then(|n| n.to_str()) else {
        return malo(format!("{}: no es un nombre de archivo válido", ruta.display()));
    };
    if cfg!(windows) {
        let t = ruta.to_string_lossy();
        if t.starts_with(r"\\.\") || t.starts_with("//./") || es_nombre_reservado(nombre) || nombre.contains(':') {
            return malo(format!("{}: es un dispositivo o un flujo alterno de Windows, no un archivo", ruta.display()));
        }
    }
    match std::fs::symlink_metadata(ruta) {
        Ok(m) => {
            if m.file_type().is_symlink() {
                return malo(format!("{}: es un enlace simbólico; escriba en el archivo de destino directamente", ruta.display()));
            }
            if !m.is_file() {
                return malo(format!("{}: existe y no es un archivo regular", ruta.display()));
            }
            let corto = nombre.to_ascii_lowercase();
            for e in entradas {
                // Windows no tiene (inodo) estable: se canonicaliza solo lo que se llama igual
                let mismo_nombre = cfg!(unix) || e.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase() == corto);
                if mismo_nombre && mismo_archivo(ruta, e) {
                    return malo(format!("{}: es también una entrada; la salida la destruiría", ruta.display()));
                }
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    Ok(())
}

static TEMPORALES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Escribe `datos` en `ruta` de una vez o no los escribe: temporal de nombre corto y único creado en exclusiva en
/// la misma carpeta (nunca sigue un enlace plantado), escritura, `sync_all` y renombrado sobre el destino. Un lector ve
/// el archivo viejo o el nuevo entero; un disco lleno o un corte dejan el destino anterior intacto y el temporal se
/// borra. Mantiene los permisos del archivo que reemplaza (Unix); uno nuevo sale con los permisos por defecto del
/// proceso, como con `fs::write`. Aplica antes `validar_salida` sin entradas.
pub fn escribir_atomico(ruta: &std::path::Path, datos: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    validar_salida(ruta, &[])?;
    let dir = ruta.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let mut intento = 0;
    let (tmp, mut f) = loop {
        let n = TEMPORALES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let tmp = dir.join(format!(".tesela-{}-{n}-{ns:x}.tmp", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && intento < 8 => intento += 1,
            Err(e) => return Err(e),
        }
    };
    let r = (|| {
        #[cfg(unix)]
        if let Ok(m) = std::fs::metadata(ruta) {
            f.set_permissions(m.permissions())?;
        }
        f.write_all(datos)?;
        f.flush()?;
        f.sync_all()
    })();
    drop(f);
    let r = r.and_then(|_| std::fs::rename(&tmp, ruta));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

#[cfg(test)]
#[allow(unsafe_code)] // set_var exige unsafe (edition 2024); cada prueba toca solo sus propios sufijos
mod pruebas {
    use super::*;

    // Cada prueba usa sufijos propios: el entorno es del proceso y las pruebas corren en paralelo.
    #[test]
    fn leer_acotado_con_archivos_regulares_vacios_grandes_y_carpetas() {
        let dir = std::env::temp_dir().join(format!("tesela_entorno_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.bin");
        std::fs::write(&a, b"hola").unwrap();
        assert_eq!(leer_acotado(&a, 4).unwrap(), b"hola");
        assert!(matches!(leer_acotado(&a, 3), Err(ErrorLectura::Grande { bytes: 4, tope: 3 })));
        // un archivo enorme (disperso) se rechaza por su tamaño sin leerlo. En NTFS `set_len` no hace un archivo
        // disperso: RESERVA el espacio, así que 1 TiB llenaba por un instante el disco o
        // fallaba con StorageFull si quedaba menos. Allí basta con pasar del tope.
        let g = dir.join("g.bin");
        let enorme: u64 = if cfg!(windows) { (1 << 20) + 1 } else { 1 << 40 };
        std::fs::File::create(&g).unwrap().set_len(enorme).unwrap();
        assert!(matches!(leer_acotado(&g, 1 << 20), Err(ErrorLectura::Grande { .. })));
        let v = dir.join("v.bin");
        std::fs::write(&v, b"").unwrap();
        assert!(matches!(leer_acotado(&v, 10), Err(ErrorLectura::Vacio)));
        // una carpeta: en Windows no se abre para leer; en Unix se abre y no es regular
        assert!(matches!(leer_acotado(&dir, 10), Err(ErrorLectura::Io(_) | ErrorLectura::NoRegular)));
        assert!(matches!(leer_acotado(&dir.join("no_existe"), 10), Err(ErrorLectura::Io(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tesela_solo_vale_y_ausente_es_error() {
        unsafe { std::env::set_var("TESELA_PRUEBA_C", "x") };
        assert_eq!(var("PRUEBA_C").unwrap(), "x");
        assert_eq!(var("PRUEBA_NO_EXISTE"), Err(VarError::NotPresent));
        assert!(var_os("PRUEBA_NO_EXISTE").is_none());
    }

    fn carpeta(etiqueta: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("tesela_r9c_{etiqueta}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn los_nombres_de_dispositivo_de_windows_se_reconocen() {
        for n in ["NUL", "nul", "CON", "con.json", "NUL.tar.gz", "prn", "AUX.txt", "COM1", "com9.json", "LPT3", "lpt1.x", "CONOUT$", "NUL .json", "NUL...", "NUL:flujo", "COM\u{b9}"] {
            assert!(es_nombre_reservado(n), "{n}");
        }
        for n in ["salida.json", "console.json", "nulo", "COM10", "COM", "LPT", "com0x", "a.nul", "NULL.json", ""] {
            assert!(!es_nombre_reservado(n), "{n}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn en_windows_un_dispositivo_o_un_flujo_alterno_no_es_destino() {
        let d = carpeta("disp");
        for malo in ["NUL", "CON", "nul.json", "COM1", "x.json:oculto", r"\\.\pipe\salida"] {
            let ruta = if malo.starts_with(r"\\") { std::path::PathBuf::from(malo) } else { d.join(malo) };
            assert!(validar_salida(&ruta, &[]).is_err(), "{malo}");
            assert!(escribir_atomico(&ruta, b"x").is_err(), "{malo}");
        }
        assert!(validar_salida(&d.join("ok.json"), &[]).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn la_salida_no_puede_ser_una_entrada_ni_una_carpeta() {
        let d = carpeta("entrada");
        let e = d.join("pagina.png");
        std::fs::write(&e, b"imagen").unwrap();
        let err = validar_salida(&e, &[&d.join("otra.png"), &e]).unwrap_err();
        assert!(err.to_string().contains("entrada"), "{err}");
        // otra ruta al mismo archivo (con ./ y ..) también
        let rodeo = d.join(".").join("sub").join("..").join("pagina.png");
        std::fs::create_dir_all(d.join("sub")).unwrap();
        assert!(validar_salida(&rodeo, &[&e]).is_err());
        assert_eq!(std::fs::read(&e).unwrap(), b"imagen");
        // un archivo distinto, o uno que no existe, vale
        assert!(validar_salida(&d.join("salida.json"), &[&e]).is_ok());
        std::fs::write(d.join("viejo.json"), b"{}").unwrap();
        assert!(validar_salida(&d.join("viejo.json"), &[&e]).is_ok());
        // una carpeta no es destino
        assert!(validar_salida(&d.join("sub"), &[]).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn un_enlace_simbolico_no_se_sigue_ni_se_pisa_el_destino() {
        let d = carpeta("enlace");
        let victima = d.join("victima.txt");
        std::fs::write(&victima, b"importante").unwrap();
        let enlace = d.join("salida.json");
        #[cfg(unix)]
        let hecho = std::os::unix::fs::symlink(&victima, &enlace).is_ok();
        #[cfg(windows)]
        let hecho = std::os::windows::fs::symlink_file(&victima, &enlace).is_ok(); // sin privilegio, no se puede crear
        if hecho {
            assert!(escribir_atomico(&enlace, b"{}").is_err());
            assert!(validar_salida(&enlace, &[]).is_err());
            assert_eq!(std::fs::read(&victima).unwrap(), b"importante");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn escribir_atomico_reemplaza_entero_y_no_deja_temporales() {
        let d = carpeta("atomico");
        let r = d.join("salida.json");
        escribir_atomico(&r, b"primero").unwrap();
        assert_eq!(std::fs::read(&r).unwrap(), b"primero");
        escribir_atomico(&r, b"segundo, mas largo").unwrap();
        assert_eq!(std::fs::read(&r).unwrap(), b"segundo, mas largo");
        escribir_atomico(&r, b"").unwrap();
        assert_eq!(std::fs::read(&r).unwrap(), b"");
        let sobras: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(sobras, [std::ffi::OsString::from("salida.json")]);
        // el nombre del temporal no depende del del destino: uno de 250 caracteres también se escribe
        let largo = d.join(format!("{}.json", "n".repeat(240)));
        escribir_atomico(&largo, b"x").unwrap();
        assert_eq!(std::fs::read(&largo).unwrap(), b"x");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn un_fallo_deja_el_destino_anterior_y_ningun_temporal() {
        let d = carpeta("fallo");
        let r = d.join("salida.json");
        std::fs::write(&r, b"bueno").unwrap();
        // la carpeta del destino no existe: error, y nada nuevo en la carpeta de al lado
        assert!(escribir_atomico(&d.join("falta").join("s.json"), b"x").is_err());
        // el destino es una carpeta: error y la carpeta sigue ahí
        let sub = d.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        assert!(escribir_atomico(&sub, b"x").is_err());
        assert!(sub.is_dir());
        assert_eq!(std::fs::read(&r).unwrap(), b"bueno");
        let mut nombres: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        nombres.sort();
        assert_eq!(nombres, ["salida.json", "sub"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn el_reemplazo_conserva_los_permisos_del_archivo() {
        use std::os::unix::fs::PermissionsExt;
        let d = carpeta("permisos");
        let r = d.join("salida.json");
        std::fs::write(&r, b"a").unwrap();
        std::fs::set_permissions(&r, std::fs::Permissions::from_mode(0o600)).unwrap();
        escribir_atomico(&r, b"b").unwrap();
        assert_eq!(std::fs::metadata(&r).unwrap().permissions().mode() & 0o777, 0o600);
        let _ = std::fs::remove_dir_all(&d);
    }
}
