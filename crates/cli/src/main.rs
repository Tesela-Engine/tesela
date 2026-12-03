//! `tesela`: línea de órdenes de Tesela.
#![forbid(unsafe_code)]

mod npy;
mod perfil;
mod suite;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ejecutor::Plan;
use nucleo::{ErrorMotor, Resultado, Tensor};
use ops_ref::Registro;

const AYUDA: &str = "uso:
  tesela correr <modelo.onnx> <entrada.npy>... [--volcar DIR] [--salida ARCHIVO.npy] [--repeticiones N]
      Corre el modelo por la ruta rápida (la de por defecto). Las entradas .npy se asignan en orden a las entradas del modelo.
      --volcar DIR   escribe cada tensor intermedio y de salida como .npy, más indice.tsv (archivo<TAB>nombre)
      --salidas DIR  escribe solo las salidas del modelo como salida_<i>.npy
      --salida F     escribe la primera salida en F
      --precision P  f32 o bf16 (por defecto TESELA_EJEC_PREC o f32): productos bf16 con acumulación f32 en Conv densas y MatMul/Gemm de pesos constantes
      --rapido       ruta rápida, ya es la de por defecto, se acepta por compatibilidad (convoluciones fusionadas, MatMul, Resize...; hilos: TESELA_EJEC_HILOS)
      --referencia   ejecutor de referencia escalar (la verdad de las pruebas)
      --f64          oráculo en doble precisión de punta a punta (pesos ensanchados desde f32; salidas .npy en <f8)
      --repeticiones corre N veces (la primera caliente) y reporta la mediana
  tesela suite <directorio_de_casos> [filtro]
      Suite de nodos de ONNX (casos sintéticos; se generan con `python herramientas/casos_nodos.py DIR`)
  tesela info <modelo.onnx>
      Operaciones y formas inferidas
  tesela perfil <modelo.onnx> <entrada.npy>... [--repeticiones N] [--top N]
      Tiempo por tipo de operación contra el techo físico (herramienta de desarrollo)
  tesela arranque [--n N] [--modelos DIR]
      Desglose del arranque en frío, dentro de un proceso nuevo (herramienta de desarrollo)";

fn nombre_seguro(n: &str) -> String {
    n.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' { c } else { '_' }).collect()
}

/// Nombre de tensor (lo pone el modelo) como campo de `indice.tsv`: un tabulador o un salto de línea en el nombre no
/// parte la fila ni inventa otras.
fn campo_tsv(n: &str) -> String {
    n.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n").replace('\r', "\\r")
}

/// Texto ajeno (una ruta, un nombre del modelo) para la terminal: los caracteres de control (ESC de las
/// secuencias ANSI, CR, BEL, los C1 como CSI U+009B) y los de dirección del texto (U+202A-202E, U+2066-2069) salen
/// escapados, así un nombre no mueve el cursor, no reescribe la línea ni cambia el título de la ventana. `\n` y `\t`
/// pasan: los mensajes propios los usan.
fn sin_controles(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        let bidi = matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
        if (c.is_control() && c != '\n' && c != '\t') || bidi {
            o.extend(c.escape_unicode());
        } else {
            o.push(c);
        }
    }
    o
}

struct Opciones {
    modelo: PathBuf,
    entradas: Vec<PathBuf>,
    volcar: Option<PathBuf>,
    salida: Option<PathBuf>,
    repeticiones: usize,
    doble: bool,
    rapido: bool,
    prec: ejecutor::bf16::Precision,
    salidas: Option<PathBuf>,
}

fn analizar(args: &[String]) -> Resultado<Opciones> {
    let mut o = Opciones { modelo: PathBuf::new(), entradas: vec![], volcar: None, salida: None, repeticiones: 1, doble: false, rapido: true, prec: ejecutor::bf16::precision_de_env(), salidas: None };
    let mut it = args.iter();
    let mut posicionales = Vec::new();
    while let Some(a) = it.next() {
        let mut valor = |nombre: &str| it.next().cloned().ok_or_else(|| ErrorMotor::Entrada(format!("{nombre} necesita un valor")));
        match a.as_str() {
            "--volcar" => o.volcar = Some(PathBuf::from(valor("--volcar")?)),
            "--f64" => o.doble = true,
            "--rapido" => o.rapido = true,
            "--referencia" => o.rapido = false,
            "--precision" => {
                let v = valor("--precision")?;
                o.prec = ejecutor::bf16::precision_de_texto(&v).ok_or_else(|| ErrorMotor::Entrada("--precision debe ser f32 o bf16".into()))?
            }
            "--salidas" => o.salidas = Some(PathBuf::from(valor("--salidas")?)),
            "--salida" => o.salida = Some(PathBuf::from(valor("--salida")?)),
            "--repeticiones" => {
                o.repeticiones = valor("--repeticiones")?
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| (1..=1000).contains(&n))
                    .ok_or_else(|| ErrorMotor::Entrada("--repeticiones debe estar entre 1 y 1000".into()))?
            }
            s if s.starts_with("--") => return Err(ErrorMotor::Entrada(format!("opción desconocida '{s}'"))),
            s => posicionales.push(PathBuf::from(s)),
        }
    }
    if posicionales.len() < 2 {
        return Err(ErrorMotor::Entrada("faltan el modelo y al menos una entrada .npy".into()));
    }
    o.modelo = posicionales.remove(0);
    o.entradas = posicionales;
    Ok(o)
}

/// Límites del cargador con `TESELA_LIMITE_MB`.: `mb << 20` perdía los bits altos y daba un tope arbitrario
/// (17592186044416 MB = 2^64 bytes -> 0 bytes); ahora satura.
fn limites_mb(mb: Option<u64>) -> onnx::Limites {
    let mut lim = onnx::Limites::default();
    if let Some(mb) = mb {
        lim.max_bytes = mb.saturating_mul(1 << 20);
        lim.max_elementos_total = lim.max_elementos_total.max(mb.saturating_mul(1 << 18));
    }
    lim
}

fn compilar(modelo: &Path, doble: bool, rapido: bool, prec: ejecutor::bf16::Precision) -> Resultado<Plan> {
    let lim = limites_mb(entorno::var("LIMITE_MB").ok().and_then(|v| v.parse::<u64>().ok()));
    let m = onnx::cargar_archivo(modelo, &lim)?;
    if doble {
        return Plan::desde_modelo_f64(&m, &ops_f64::registro_f64());
    }
    if rapido {
        return Plan::desde_modelo_rapido_prec(&m, &Registro::referencia(), ejecutor::rapida::hilos_por_defecto(), prec);
    }
    Plan::desde_modelo(&m, &Registro::referencia())
}

fn correr(args: &[String]) -> Resultado<()> {
    let o = analizar(args)?;
    // las salidas no pueden ser un dispositivo, un enlace ni una entrada (se comprueba antes de correr)
    let entradas: Vec<&Path> = std::iter::once(o.modelo.as_path()).chain(o.entradas.iter().map(PathBuf::as_path)).collect();
    if let Some(r) = &o.salida {
        entorno::validar_salida(r, &entradas)?;
    }
    let t0 = Instant::now();
    let plan = compilar(&o.modelo, o.doble, o.rapido, o.prec)?;
    let compilacion = t0.elapsed();
    let nombres: Vec<String> = plan.nombres_entradas().iter().map(|s| s.to_string()).collect();
    if nombres.len() != o.entradas.len() {
        return Err(ErrorMotor::Entrada(format!("el modelo tiene {} entradas ({nombres:?}) y se dieron {}", nombres.len(), o.entradas.len())));
    }
    let mut entradas: Vec<(&str, Tensor)> = Vec::new();
    for (n, r) in nombres.iter().zip(&o.entradas) {
        entradas.push((n.as_str(), npy::leer(r)?));
    }
    let mut tiempos = Vec::new();
    let mut resultado = None;
    for rep in 0..o.repeticiones {
        let ultimo = rep + 1 == o.repeticiones;
        let t = Instant::now();
        if ultimo && let Some(dir) = &o.volcar {
            std::fs::create_dir_all(dir)?;
            let mut indice = String::new();
            let mut k = 0usize;
            let mut cb = |nombre: &str, t: &Tensor| -> Resultado<()> {
                let archivo = format!("{k:04}_{}.npy", nombre_seguro(nombre));
                k += 1;
                npy::escribir(&dir.join(&archivo), t)?;
                indice.push_str(&format!("{archivo}\t{}\n", campo_tsv(nombre)));
                Ok(())
            };
            let r = plan.correr(&entradas, Some(&mut cb))?;
            tiempos.push(t.elapsed());
            entorno::escribir_atomico(&dir.join("indice.tsv"), indice.as_bytes())?;
            resultado = Some(r);
        } else {
            let r = plan.correr(&entradas, None)?;
            tiempos.push(t.elapsed());
            resultado = Some(r);
        }
    }
    let (salidas, est) = resultado.ok_or_else(|| ErrorMotor::Ejecucion("sin corridas".into()))?;
    tiempos.sort();
    let mediana = tiempos[tiempos.len() / 2];
    println!(
        "compilacion_ms={:.2} ejecucion_ms={:.2} min_ms={:.2} repeticiones={} pico_intermedios_mb={:.2} nodos={} (originales {}, identity quitados {}, plegados {})",
        compilacion.as_secs_f64() * 1e3,
        mediana.as_secs_f64() * 1e3,
        tiempos[0].as_secs_f64() * 1e3,
        o.repeticiones,
        est.pico_bytes as f64 / 1048576.0,
        plan.informe.nodos_finales,
        plan.informe.nodos_originales,
        plan.informe.identity_quitados,
        plan.informe.nodos_plegados
    );
    let mut por_tipo: Vec<_> = est.por_tipo.iter().collect();
    por_tipo.sort_by(|a, b| b.1.cmp(a.1));
    let top: Vec<String> = por_tipo.iter().take(5).map(|(k, v)| format!("{k}={:.1}ms", v.as_secs_f64() * 1e3)).collect();
    println!("mayores_tiempos_ultima_corrida: {}", top.join(" "));
    if std::env::var_os("TESELA_TABLA_TIPOS").is_some() {
        for (k, v) in &por_tipo {
            let n = est.cuenta_por_tipo.get(*k).copied().unwrap_or(0);
            println!("tipo {k} n={n} ms={:.3} us_por_nodo={:.2}", v.as_secs_f64() * 1e3, v.as_secs_f64() * 1e6 / n.max(1) as f64);
        }
    }
    println!("ultima_corrida_ms={:.2} suma_ops_ms={:.2}", est.total.as_secs_f64() * 1e3, est.por_tipo.values().map(|d| d.as_secs_f64() * 1e3).sum::<f64>());
    for (n, t) in &salidas {
        println!("salida {} {:?} {:?}", sin_controles(n), t.dtype(), t.forma());
    }
    if let Some(r) = &o.salida {
        if let Some((_, t)) = salidas.first() {
            npy::escribir(r, t)?;
        }
    }
    if let Some(dir) = o.salidas.as_ref().or(o.volcar.as_ref()) {
        std::fs::create_dir_all(dir)?;
        for (i, (n, t)) in salidas.iter().enumerate() {
            let _ = n;
            npy::escribir(&dir.join(format!("salida_{i}.npy")), t)?;
        }
    }
    Ok(())
}

fn info(args: &[String]) -> Resultado<()> {
    let ruta = args.first().ok_or_else(|| ErrorMotor::Entrada("falta el modelo".into()))?;
    let plan = compilar(Path::new(ruta), false, false, ejecutor::bf16::Precision::F32)?;
    println!("entradas: {:?}", plan.nombres_entradas());
    println!("salidas: {:?}", plan.nombres_salidas());
    println!("{:?}", plan.informe);
    for (t, n) in plan.grafo.conteo_por_tipo() {
        println!("{}\t{n}", sin_controles(t));
    }
    for &s in &plan.grafo.salidas {
        let v = &plan.grafo.valores[s];
        println!("forma de {}: {}", v.nombre, v.forma.as_ref().map(|f| ir::formato_forma(f)).unwrap_or_else(|| "?".into()));
    }
    Ok(())
}

/// `std::env::args()` aborta con un argumento que no es UTF-8 (un nombre de archivo válido en Linux): aquí es un error.
fn argumentos(a: impl Iterator<Item = std::ffi::OsString>) -> Result<Vec<String>, String> {
    a.map(|o| o.into_string().map_err(|o| format!("el argumento {o:?} no es UTF-8; renombre el archivo"))).collect()
}

/// Un `println!`/`eprintln!` sobre una tubería cerrada (`tesela ... | head`) entra en pánico; eso no es un fallo del
/// programa. Sale en silencio con 141 (128 + SIGPIPE), como las herramientas de Unix; cualquier otro pánico sigue igual.
fn es_tuberia_cerrada(mensaje: &str) -> bool {
    mensaje.starts_with("failed printing to std") && (mensaje.contains("Broken pipe") || mensaje.contains("os error 32"))
}

fn instalar_gancho_tuberia() {
    let anterior = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let p = info.payload();
        let msg = p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("");
        if es_tuberia_cerrada(msg) {
            std::process::exit(141);
        }
        anterior(info);
    }));
}

fn main() -> ExitCode {
    instalar_gancho_tuberia();
    let args = match argumentos(std::env::args_os().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {}", sin_controles(&e));
            return ExitCode::from(2);
        }
    };
    let r = match args.first().map(String::as_str) {
        Some("correr") => correr(&args[1..]),
        Some("info") => info(&args[1..]),
        Some("suite") => suite::ejecutar(&args[1..]),
        Some("perfil") => perfil::ejecutar(&args[1..]),
        Some("ocr") => pagina::cli::ejecutar(&args[1..]).map_err(ErrorMotor::Entrada),
        Some("arranque") => pagina::arranque::ejecutar(&args[1..]).map_err(ErrorMotor::Entrada),
        Some("-V" | "--version" | "version") => {
            println!("tesela {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Some("-h" | "--help" | "help") => {
            println!("{AYUDA}
{}", pagina::cli::AYUDA);
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("{AYUDA}
{}", pagina::cli::AYUDA);
            return ExitCode::from(2);
        }
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}", sin_controles(&e.to_string()));
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod pruebas {
    #[test]
    fn reconoce_el_panico_de_tuberia_cerrada() {
        assert!(super::es_tuberia_cerrada("failed printing to stdout: Broken pipe (os error 32)"));
        assert!(super::es_tuberia_cerrada("failed printing to stderr: Broken pipe (os error 32)"));
        assert!(!super::es_tuberia_cerrada("failed printing to stdout: No space left on device"));
        assert!(!super::es_tuberia_cerrada("index out of bounds"));
    }

    #[test]
    fn limite_mb_enorme_satura_en_vez_de_envolver() {
        assert_eq!(super::limites_mb(Some(1 << 44)).max_bytes, u64::MAX);
        assert_eq!(super::limites_mb(Some((1 << 44) + 1)).max_bytes, u64::MAX);
        assert_eq!(super::limites_mb(Some(3)).max_bytes, 3 << 20);
        assert_eq!(super::limites_mb(None).max_bytes, onnx::Limites::default().max_bytes);
    }

    #[test]
    fn un_argumento_que_no_es_utf8_es_error_y_no_aborta() {
        #[cfg(unix)]
        let malo = <std::ffi::OsString as std::os::unix::ffi::OsStringExt>::from_vec(b"contrato_a\xf1o.png".to_vec());
        #[cfg(windows)]
        let malo = <std::ffi::OsString as std::os::windows::ffi::OsStringExt>::from_wide(&[0x61, 0xD800, 0x62]);
        let e = super::argumentos(["ocr".into(), malo].into_iter()).unwrap_err();
        assert!(e.contains("no es UTF-8"), "{e}");
        assert_eq!(super::argumentos(["ocr".into(), "a.png".into()].into_iter()).unwrap(), ["ocr", "a.png"]);
    }

    #[test]
    fn rutas_y_nombres_con_controles_no_llegan_a_la_terminal() {
        let s = super::sin_controles("a\u{1b}]0;titulo\u{7}\u{1b}[2J\rb\u{9b}31m\u{202e}gnp.exe\nc\td");
        assert!(!s.chars().any(|c| (c.is_control() && c != '\n' && c != '\t') || ('\u{202a}'..='\u{202e}').contains(&c)), "{s:?}");
        assert_eq!(s, "a\\u{1b}]0;titulo\\u{7}\\u{1b}[2J\\u{d}b\\u{9b}31m\\u{202e}gnp.exe\nc\td");
        assert_eq!(super::sin_controles(r"C:\datos\página 1.png"), r"C:\datos\página 1.png");
    }

    #[test]
    fn nombres_hostiles_no_parten_el_indice_ni_salen_de_la_carpeta() {
        let campo = super::campo_tsv("a\tb\n0001_falso.npy\tx\r\\");
        assert!(!campo.contains(['\t', '\n', '\r']), "{campo}");
        assert_eq!(campo, r"a\tb\n0001_falso.npy\tx\r\\");
        for malo in ["..", "../../x", r"C:\Windows\x", r"\\?\C:\x", "a/b"] {
            let s = format!("0000_{}.npy", super::nombre_seguro(malo));
            assert!(!s.contains(['/', '\\', ':']), "{malo} -> {s}");
        }
    }
}
