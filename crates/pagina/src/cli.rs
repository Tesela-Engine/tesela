//! `tesela ocr RUTA... [--json SALIDA] [--trabajadores N] ...`
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::motor::{Config, Lienzo, Modo, Resultado, procesar};

pub const AYUDA: &str = "  tesela ocr RUTA... [--json SALIDA.json] [--trabajadores N] [--en-vuelo N] [--det-hilos N] [--det-cache N] [--det-trabajadores K] [--modelos DIR]
            [--ori off|rescate|completo] [--lados ARCHIVO] [--sin-espacios] [--sin-pre] [--sin-foto] [--calentar] [--cache DIR] [--sin-cache] [--precision f32|bf16|int8] [--lateral-int8 ARCHIVO] [--sin-ajuste] [--sin-orden] [--sin-fusion] [--sin-reglas] [--lienzo exacto|lote|propio|extra:N] [--lado N] [--umbral X] [--repetir N] [--tiempos] [--cache-rec MB]
      OCR de página nativo (PNG, JPEG o .npy BGR u8 HxWx3). RUTA puede ser un archivo o una carpeta.
      --trabajadores  trabajadores de 1 hilo, anclables con TESELA_FIJAR=2 (8 por defecto)
      --det-trabajadores  cuántos trabajadores pueden tomar páginas (3 por defecto; 0 = todos); acota la RAM de los det
      --en-vuelo      páginas en proceso a la vez (por defecto trabajadores/2, entre 2 y 6)
      --det-hilos     hilos del det por página (>1 = latencia de una página; use --en-vuelo 1)
      --ori           volteo de línea: off, rescate (defecto) o completo (textline_ori en el ejecutor genérico)
      --lados         archivo 'ruta<TAB>lado' con el lado de detección de cada página (el que sale del DPI)
      --sin-foto      con el preprocesado, no endereza fotos con UVDoc (por defecto sí, si hay uvdoc.onnx en los modelos)
      --sin-pre       sin el preprocesado nativo (por defecto ACTIVO, crates/pre: tope de 3200 px, deskew, ruido, fondo, afilado; `--pre` se acepta)
      --lado          lado fijo de detección (por defecto el adaptativo de Legere: 1754 sin DPI)
      --cache DIR     caché del rec compilado en DIR (por defecto la carpeta privada del usuario; TESELA_CACHE=DIR u off)
      --sin-cache     compila el rec sin leer ni escribir caché
      --precision P   precisión del rec: f32, bf16 o int8 (por defecto bf16 si la CPU tiene AVX512_BF16 y f32 si no; TESELA_PRECISION=P; con bf16/int8 no hay caché)
      --repetir N     repite la corrida N veces (la primera es de calentamiento) e imprime la mediana de s/pág";

fn json_texto(s: &str, salida: &mut String) {
    salida.push('"');
    for c in s.chars() {
        match c {
            '"' => salida.push_str("\\\""),
            '\\' => salida.push_str("\\\\"),
            '\n' => salida.push_str("\\n"),
            '\r' => salida.push_str("\\r"),
            '\t' => salida.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(salida, "\\u{:04x}", c as u32);
            }
            c => salida.push(c),
        }
    }
    salida.push('"');
}

/// El JSON de `tesela ocr --json` (público para que el fuzz `pagina_e2e` lo valide).
pub fn a_json(_cfg: &Config, r: &Resultado) -> String {
    let mut s = String::from("{\"paginas\":[");
    for (i, p) in r.paginas.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"ruta\":");
        json_texto(&p.ruta, &mut s);
        let _ = write!(s, ",\"alto\":{},\"ancho\":{},\"det\":[{},{}],\"ms\":{:.2},", p.alto, p.ancho, p.det_alto, p.det_ancho, p.ms);
        if let Some(e) = &p.error {
            s.push_str("\"error\":");
            json_texto(e, &mut s);
            s.push(',');
        }
        s.push_str("\"lineas\":[");
        for (j, l) in p.lineas.iter().enumerate() {
            if j > 0 {
                s.push(',');
            }
            s.push_str("{\"caja\":[");
            for (k, pt) in l.caja.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                let _ = write!(s, "[{:.2},{:.2}]", pt[0], pt[1]);
            }
            s.push_str("],\"texto\":");
            json_texto(&l.texto, &mut s);
            let _ = write!(s, ",\"confianza\":{:.4},\"dudosa\":{},\"volteada\":{}}}", l.confianza, l.dudosa, l.volteada);
        }
        s.push_str("]}");
    }
    let t = &r.tiempos;
    let _ = write!(
        s,
        "],\"pared_s\":{:.4},\"s_por_pagina\":{:.4},\"ocupado_s\":{:.4},\"etapas_s\":{{\"decodificar\":{:.4},\"pre\":{:.4},\"det_redim\":{:.4},\"det_red\":{:.4},\"det_post\":{:.4},\"recorte\":{:.4},\"norm\":{:.4},\"rec\":{:.4},\"ctc\":{:.4},\"espacios\":{:.4},\"ori\":{:.4},\"revoltear\":{:.4},\"espera\":{:.4},\"det_construir\":{:.4}}},\"lineas\":{},\"volteadas\":{},\"det_nuevos\":{}}}",
        r.pared,
        r.pared / r.paginas.len().max(1) as f64,
        r.ocupado,
        t.decodificar, t.pre, t.det_redim, t.det_red, t.det_post, t.recorte, t.norm, t.rec, t.ctc, t.espacios, t.ori, t.revoltear, t.espera, t.det_construir,
        t.lineas, t.volteadas, t.det_nuevos
    );
    s
}

/// Tope de un archivo de texto de la CLI (`@lista`, `--lados`): ~500 mil rutas de 128 caracteres.
const MAX_TEXTO_CLI: u64 = 64 << 20;

/// Lee un archivo de texto de la CLI con tope: una lista enorme o sin fin (un dispositivo, una tubería) no agota la
/// memoria.
fn leer_texto(ruta: &str) -> Result<String, String> {
    // `leer_acotado` tampoco espera a una tubería (`@\\.\pipe\x`) ni lee de más si la lista crece.
    let b = match entorno::leer_acotado(Path::new(ruta), MAX_TEXTO_CLI) {
        Ok(b) => b,
        Err(entorno::ErrorLectura::Vacio) => Vec::new(),
        Err(entorno::ErrorLectura::Grande { .. }) => return Err(format!("{ruta}: pasa de {} MiB; divídalo", MAX_TEXTO_CLI >> 20)),
        Err(e) => return Err(format!("{ruta}: {e}")),
    };
    String::from_utf8(b).map_err(|e| format!("{ruta}: {e}"))
}

/// tope de rutas por llamada. `procesar` reserva un resultado por ruta y una lista de 64 MiB con líneas de un
/// carácter llega a ~33 millones.
const MAX_RUTAS: usize = 1_000_000;

fn expandir(rutas: &[String]) -> Result<Vec<String>, String> {
    let mut v = Vec::new();
    for r in rutas {
        if let Some(lista) = r.strip_prefix('@') {
            let t = leer_texto(lista)?;
            for l in t.lines().map(str::trim).filter(|l| !l.is_empty()) {
                if v.len() >= MAX_RUTAS {
                    return Err(format!("{lista}: más de {MAX_RUTAS} rutas; divida la lista"));
                }
                v.push(l.to_string());
            }
            continue;
        }
        let p = Path::new(r);
        if p.is_dir() {
            let mut hijos: Vec<PathBuf> = std::fs::read_dir(p)
                .map_err(|e| format!("{r}: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|q| {
                    q.extension().and_then(|e| e.to_str()).map(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "npy")).unwrap_or(false)
                })
                .collect();
            hijos.sort();
            // un nombre que no es UTF-8 (válido en Linux) no se abre por su versión con U+FFFD, que puede ser otro archivo
            if v.len() + hijos.len() > MAX_RUTAS {
                return Err(format!("{r}: más de {MAX_RUTAS} rutas; divida la carpeta"));
            }
            for q in hijos {
                match q.into_os_string().into_string() {
                    Ok(s) => v.push(s),
                    Err(o) => eprintln!("aviso: se omite {:?}: el nombre no es UTF-8", o),
                }
            }
        } else {
            v.push(r.clone());
        }
    }
    Ok(v)
}

fn resumen(r: &Resultado) {
    let n = r.paginas.len().max(1) as f64;
    let t = &r.tiempos;
    let errores = r.paginas.iter().filter(|p| p.error.is_some()).count();
    eprintln!(
        "{} páginas, {} líneas, {} errores; pared {:.3} s = {:.4} s/pág; ocupación {:.0} %",
        r.paginas.len(), t.lineas, errores, r.pared, r.pared / n, 100.0 * r.ocupado / (r.pared * 1.0).max(1e-9) / (r.ocupado / r.pared).ceil().max(1.0)
    );
    let total = (t.decodificar + t.pre + t.det_redim + t.det_red + t.det_post + t.recorte + t.norm + t.rec + t.ctc + t.espacios + t.ori + t.revoltear + t.det_construir).max(1e-12);
    let fila = |nombre: &str, v: f64| eprintln!("  {nombre:<14} {:>8.1} ms/pág  {:>5.1} %", v * 1e3 / n, 100.0 * v / total);
    fila("decodificar", t.decodificar);
    fila("pre", t.pre);
    fila("det_redim", t.det_redim);
    fila("det_red", t.det_red);
    fila("det_post", t.det_post);
    fila("recorte", t.recorte);
    fila("norm", t.norm);
    fila("rec", t.rec);
    fila("ctc", t.ctc);
    fila("espacios", t.espacios);
    fila("ori", t.ori);
    fila("revoltear", t.revoltear);
    fila("det_construir", t.det_construir);
    let c = r.cache_rec;
    eprintln!("  caché rec: {} entradas, {:.2} MB, aciertos {}, fallos {}, descartes {}", c.entradas, c.bytes as f64 / 1048576.0, c.aciertos, c.fallos, c.descartes);
    eprintln!("  caché rec: {:.1} % de las líneas y {:.1} % del ancho de lienzo (≈ trabajo del rec) evitados", 100.0 * c.aciertos as f64 / (c.aciertos + c.fallos).max(1) as f64, 100.0 * c.ancho_acierto as f64 / c.ancho_total.max(1) as f64);
    eprintln!("  espera (inactivo) {:.1} ms/pág; det nuevos {}; volteadas {}", t.espera * 1e3 / n, t.det_nuevos, t.volteadas);
}

pub fn ejecutar(args: &[String]) -> Result<(), String> {
    crate::traza::iniciar();
    let mut rutas = Vec::new();
    let modelos = entorno::var("MODELOS").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("modelos"));
    let mut cfg = Config::nueva(modelos);
    // la CLI arranca un proceso por invocación: el caché va encendido por defecto
    cfg.cache = crate::motor::cache_de_entorno(rapido::carpeta_cache_por_defecto());
    cfg.pre = true; // por defecto con preprocesado; `--sin-pre` lo apaga
    let mut json: Option<PathBuf> = None;
    let mut lados_ruta: Option<String> = None;
    let mut repetir = 1usize;
    let mut tiempos = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut valor = |n: &str| it.next().cloned().ok_or_else(|| format!("{n} necesita un valor"));
        let num = |n: &str, v: String| v.parse::<usize>().map_err(|_| format!("{n}: número inválido '{v}'"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{AYUDA}");
                return Ok(());
            }
            "--json" => json = Some(PathBuf::from(valor("--json")?)),
            "--trabajadores" => cfg.trabajadores = num("--trabajadores", valor("--trabajadores")?)?.clamp(1, 64),
            "--en-vuelo" => cfg.en_vuelo = num("--en-vuelo", valor("--en-vuelo")?)?,
            "--det-hilos" => cfg.det_hilos = num("--det-hilos", valor("--det-hilos")?)?.clamp(1, 64),
            "--det-cache" => cfg.det_cache = num("--det-cache", valor("--det-cache")?)?.clamp(1, 16),
            "--det-trabajadores" => cfg.det_trabajadores = num("--det-trabajadores", valor("--det-trabajadores")?)?.clamp(0, 64),
            "--modelos" => cfg.modelos = PathBuf::from(valor("--modelos")?),
            "--lados" => {
                let ruta = valor("--lados")?;
                let t = leer_texto(&ruta)?;
                lados_ruta = Some(ruta.clone());
                for l in t.lines().filter(|l| !l.trim().is_empty()) {
                    let (r, n) = l.rsplit_once('\t').ok_or_else(|| format!("{ruta}: línea sin tabulador"))?;
                    cfg.lados.insert(r.trim().to_string(), n.trim().parse().map_err(|_| format!("{ruta}: lado inválido '{n}'"))?);
                }
            }
            "--lado" => cfg.lado_fijo = num("--lado", valor("--lado")?)?,
            "--repetir" => repetir = num("--repetir", valor("--repetir")?)?.clamp(1, 100),
            "--umbral" => cfg.umbral = valor("--umbral")?.parse().map_err(|_| "--umbral inválido".to_string())?,
            "--sin-espacios" => cfg.espacios = false,
            "--cache-rec" => cfg.cache_rec_mb = num("--cache-rec", valor("--cache-rec")?)?.min(4096),
            "--sin-ajuste" => cfg.ajuste_vertical = false,
            "--sin-orden" => cfg.ordenar = false,
            "--sin-fusion" => cfg.fusionar = false,
            "--sin-reglas" => cfg.partir_reglas = false,
            "--lienzo" => {
                let v = valor("--lienzo")?;
                cfg.lienzo = match v.as_str() {
                    "exacto" => Lienzo::Exacto,
                    "lote" => Lienzo::Lote,
                    "propio" => Lienzo::Propio,
                    o => match o.strip_prefix("extra:").and_then(|n| n.parse().ok()) {
                        Some(n) => Lienzo::Extra(n),
                        None => return Err(format!("--lienzo: '{o}' (exacto, lote, propio o extra:N)")),
                    },
                }
            }
            "--calentar" => cfg.calentar = true,
            "--precision" => {
                cfg.precision = match valor("--precision")?.as_str() {
                    "f32" => rapido::Precision::F32,
                    "bf16" => rapido::Precision::Bf16,
                    "int8" => rapido::Precision::Int8,
                    o => return Err(format!("--precision: '{o}' no es f32, bf16 ni int8")),
                }
            }
            "--lateral-int8" => cfg.lateral_int8 = Some(PathBuf::from(valor("--lateral-int8")?)),
            "--cache" => cfg.cache = Some(PathBuf::from(valor("--cache")?)),
            "--sin-cache" => cfg.cache = None,
            "--pre" => cfg.pre = true,
            "--sin-pre" => cfg.pre = false,
            "--sin-foto" => cfg.foto = false,
            "--tiempos" => tiempos = true,
            "--ori" => {
                cfg.ori = match valor("--ori")?.as_str() {
                    "off" => Modo::Off,
                    "rescate" => Modo::Rescate,
                    "completo" => Modo::Completo,
                    o => return Err(format!("--ori: '{o}' (off, rescate o completo)")),
                }
            }
            s if s.starts_with("--") => return Err(format!("opción desconocida '{s}'")),
            s => rutas.push(s.to_string()),
        }
    }
    // la salida se valida ANTES de gastar minutos de OCR: ni un dispositivo, ni un enlace, ni una de las entradas
    // (imágenes, listas `@...` o `--lados`), que el resultado destruiría al terminar.
    let entradas_directas: Vec<PathBuf> = rutas.iter().map(|r| PathBuf::from(r.strip_prefix('@').unwrap_or(r))).chain(lados_ruta.map(PathBuf::from)).collect();
    let rutas = expandir(&rutas)?;
    if rutas.is_empty() {
        return Err("no hay nada que procesar: tesela ocr RUTA... (un archivo PNG/JPEG/.npy, o una carpeta que los contenga); `tesela ocr --help` lista las opciones".into());
    }
    if let Some(j) = &json {
        let todas: Vec<&Path> = entradas_directas.iter().map(PathBuf::as_path).chain(rutas.iter().map(Path::new)).collect();
        entorno::validar_salida(j, &todas).map_err(|e| format!("--json: {e}"))?;
    }
    let mut ultimo = None;
    let mut s_pag = Vec::new();
    for r in 0..repetir {
        let res = procesar(&cfg, &rutas)?;
        s_pag.push(res.pared / res.paginas.len().max(1) as f64);
        if repetir > 1 {
            eprintln!("corrida {r}: {:.4} s/pág", s_pag[r]);
        }
        ultimo = Some(res);
    }
    let res = ultimo.ok_or("sin corridas")?;
    if repetir > 1 {
        let mut v = s_pag[1.min(repetir - 1)..].to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        eprintln!("mediana (sin la primera) {:.4} s/pág; mínimo {:.4}", v[v.len() / 2], v[0]);
    }
    if tiempos || repetir == 1 {
        resumen(&res);
    }
    if let Some(j) = json {
        // temporal + renombrado; un disco lleno no deja el JSON a medias ni destruye el anterior
        entorno::escribir_atomico(&j, a_json(&cfg, &res).as_bytes()).map_err(|e| format!("{}: {e}", j.display()))?;
    }
    errores_de_paginas(&res)
}

/// Las páginas que fallaron (ruta que no existe, archivo que no es una imagen) se dicen una a una, no solo como un
/// «N errores» en el resumen; si fallaron TODAS el código de salida es 1 (con una sola página rota entre muchas, el
/// resto del lote sí es útil y sale 0).
fn errores_de_paginas(r: &Resultado) -> Result<(), String> {
    let malas: Vec<_> = r.paginas.iter().filter_map(|p| p.error.as_ref().map(|e| (&p.ruta, e))).collect();
    for (ruta, e) in malas.iter().take(20) {
        eprintln!("error: {ruta}: {e}");
    }
    if malas.len() > 20 {
        eprintln!("... y {} errores más (están en el JSON de --json)", malas.len() - 20);
    }
    if !malas.is_empty() && malas.len() == r.paginas.len() {
        return Err(format!("no se pudo leer ninguna de las páginas pedidas ({})", malas.len()));
    }
    Ok(())
}

#[cfg(test)]
mod pruebas {
    #[test]
    fn el_json_no_puede_ser_una_entrada_ni_un_dispositivo_y_se_rechaza_antes_de_correr() {
        let d = std::env::temp_dir().join(format!("tesela_r9c_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let img = d.join("p.png");
        let lista = d.join("lista.txt");
        let lados = d.join("lados.tsv");
        std::fs::write(&img, b"imagen").unwrap();
        std::fs::write(&lista, format!("{}
", img.display())).unwrap();
        std::fs::write(&lados, "").unwrap();
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (i, l, ld) = (img.display().to_string(), lista.display().to_string(), lados.display().to_string());
        // la imagen, la lista (@...) y el archivo de --lados: ninguno puede ser la salida
        for (args, destruido) in [
            (a(&[&i, "--json", &i]), &img),
            (a(&[&format!("@{l}"), "--json", &l]), &lista),
            (a(&[&i, "--lados", &ld, "--json", &ld]), &lados),
        ] {
            let e = ejecutar(&args).unwrap_err();
            assert!(e.contains("--json") && e.contains("entrada"), "{e}");
            assert!(std::fs::metadata(destruido).unwrap().len() > 0 || destruido == &lados, "{destruido:?}");
        }
        assert_eq!(std::fs::read(&img).unwrap(), b"imagen");
        #[cfg(windows)]
        for dev in ["NUL", "CON", "nul.json"] {
            let e = ejecutar(&a(&[&i, "--json", dev])).unwrap_err();
            assert!(e.contains("dispositivo"), "{dev}: {e}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    use super::*;

    #[test]
    fn si_fallan_todas_las_paginas_sale_con_error_y_si_falla_una_no() {
        use crate::motor::ResultadoPagina;
        let mala = |r: &str| ResultadoPagina { ruta: r.into(), error: Some("no se puede abrir".into()), ..Default::default() };
        let buena = ResultadoPagina { ruta: "b.png".into(), ..Default::default() };
        let r = |paginas| Resultado { paginas, tiempos: Default::default(), pared: 0.0, ocupado: 0.0, cache_rec: Default::default() };
        let e = errores_de_paginas(&r(vec![mala("a.png"), mala("c.png")])).unwrap_err();
        assert!(e.contains("ninguna de las páginas pedidas (2)"), "{e}");
        assert!(errores_de_paginas(&r(vec![mala("a.png"), buena.clone()])).is_ok());
        assert!(errores_de_paginas(&r(vec![buena])).is_ok());
    }

    #[test]
    fn una_lista_sobre_el_tope_se_rechaza_sin_leerla_entera() {
        let d = std::env::temp_dir().join(format!("tesela_lista_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ruta = d.join("lista.txt");
        let f = std::fs::File::create(&ruta).unwrap();
        f.set_len(MAX_TEXTO_CLI + 1).unwrap();
        drop(f);
        let e = expandir(&[format!("@{}", ruta.display())]).unwrap_err();
        assert!(e.contains("MiB"), "{e}");
        std::fs::write(&ruta, "a.png\n\n  b.jpg  \n").unwrap();
        assert_eq!(expandir(&[format!("@{}", ruta.display())]).unwrap(), vec!["a.png", "b.jpg"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn una_lista_con_mas_de_un_millon_de_rutas_se_rechaza() {
        let d = std::env::temp_dir().join(format!("tesela_rutas_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ruta = d.join("lista.txt");
        std::fs::write(&ruta, "a
".repeat(MAX_RUTAS)).unwrap();
        assert_eq!(expandir(&[format!("@{}", ruta.display())]).unwrap().len(), MAX_RUTAS);
        std::fs::write(&ruta, "a
".repeat(MAX_RUTAS + 1)).unwrap();
        let e = expandir(&[format!("@{}", ruta.display())]).unwrap_err();
        assert!(e.contains("divida la lista"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn un_nombre_que_no_es_utf8_no_se_cambia_por_otro_archivo() {
        use std::os::unix::ffi::OsStrExt;
        let d = std::env::temp_dir().join(format!("tesela_utf8_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(std::ffi::OsStr::from_bytes(b"a\xf1o.png")), b"x").unwrap();
        std::fs::write(d.join("a\u{fffd}o.png"), b"y").unwrap();
        let v = expandir(&[d.display().to_string()]).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(v, vec![d.join("a\u{fffd}o.png").display().to_string()], "antes salía dos veces el mismo archivo");
    }
}
