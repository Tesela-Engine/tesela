//! Escenarios del banco: cada uno prepara su modelo con el plan DESARMADO (la carga y la compilación quedan fuera) y
//! devuelve la corrida que se hace con el plan armado: lo que el motor hace por cada entrada externa (imagen, línea,
//! página). Las entradas son sintéticas.
#![allow(dead_code)]

use std::path::PathBuf;

use ocr::Imagen;

pub type Corrida = Box<dyn FnMut() -> Result<String, String>>;

pub fn modelos() -> Option<PathBuf> {
    let base = entorno::var("MODELOS").ok()?;
    let p = PathBuf::from(base);
    p.join("latin_PP-OCRv5_rec_mobile.onnx").exists().then_some(p)
}

/// Página BGR con renglones de «tinta» (bloques oscuros en franjas), fondo claro. Determinista.
pub fn pagina_bgr(alto: usize, ancho: usize) -> Imagen {
    let mut s: u64 = 0x2545_F491_4F6C_DD1D;
    let mut azar = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as u32
    };
    let mut datos = vec![235u8; alto * ancho * 3];
    for y in 0..alto {
        let renglon = (y % 40) >= 12 && (y % 40) < 30 && y > 40 && y + 40 < alto;
        for x in 40..ancho.saturating_sub(40) {
            if renglon && (x / 9) % 7 != 0 && azar() % 10 > 3 {
                let i = (y * ancho + x) * 3;
                datos[i..i + 3].copy_from_slice(&[30, 30, 30]);
            }
        }
    }
    Imagen { alto, ancho, canales: 3, datos }
}

/// La fixture de texto de `pagina` (900×200, «Hola mundo», 202600000926) pegada `veces` veces en un lienzo claro.
pub fn pagina_texto(alto: usize, ancho: usize) -> Imagen {
    let ruta = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../pagina/tests/fixtures/texto.png");
    let f = pagina::decod::leer(&ruta).expect("fixture de texto");
    let mut datos = vec![240u8; alto * ancho * 3];
    let mut y0 = 30;
    while y0 + f.alto + 30 <= alto {
        let mut x0 = 30;
        while x0 + f.ancho + 30 <= ancho {
            for y in 0..f.alto {
                let o = ((y0 + y) * ancho + x0) * 3;
                datos[o..o + f.ancho * 3].copy_from_slice(&f.datos[y * f.ancho * 3..(y + 1) * f.ancho * 3]);
            }
            x0 += f.ancho + 60;
        }
        y0 += f.alto + 40;
    }
    Imagen { alto, ancho, canales: 3, datos }
}

fn e<E: std::fmt::Debug>(x: E) -> String {
    format!("{x:?}")
}

/// El plan rápido (1 hilo) de un modelo del ejecutor general y sus entradas sintéticas: layout (480×480 fijo), SLANet
/// (488×488) o UVDoc (512×384) por el `Plan` directo.
pub fn plan_ejecutor(esc: &str, m: &std::path::Path) -> Result<(ejecutor::Plan, Vec<(String, nucleo::Tensor)>), String> {
    let (archivo, h, w) = match esc {
        "layout" => ("pp_doclayout_s.onnx", 480, 480),
        "slanet" => ("slanet_plus.onnx", 488, 488),
        _ => ("uvdoc.onnx", 512, 384),
    };
    let modelo = onnx::cargar_archivo(&m.join(archivo), &onnx::Limites::default()).map_err(e)?;
    let plan = ejecutor::Plan::desde_modelo_rapido(&modelo, &ops_ref::Registro::referencia(), 1).map_err(e)?;
    let img = pagina_bgr(h, w);
    let x: Vec<f32> = (0..3 * h * w).map(|i| img.datos[(i % (h * w)) * 3 + i / (h * w)] as f32 / 255.0).collect();
    let img = nucleo::Tensor::desde_f32(&[1, 3, h, w], &x).map_err(e)?;
    let escala = nucleo::Tensor::desde_f32(&[1, 2], &[1.0, 1.0]).map_err(e)?;
    let ent = plan.nombres_entradas().iter().map(|n| (n.to_string(), if *n == "scale_factor" { escala.clone() } else { img.clone() })).collect();
    Ok((plan, ent))
}

pub const ESCENARIOS: &[&str] = &["det", "det_redim", "det_redim2", "skew", "rec", "rec_ancho", "ori", "uvdoc", "layout", "slanet", "png", "jpeg", "jpeg_prog", "pagina", "pagina_pre", "pagina_dev", "pagina_blanca_dev"];

/// Prepara el escenario (plan desarmado) y devuelve su corrida (que se hace con el plan armado).
pub fn preparar(esc: &str, m: &std::path::Path) -> Result<Corrida, String> {
    match esc {
        // El det de una página nueva: `pagina` lo carga con la forma de la página (Det::cargar) y lo corre.
        "det" => {
            let ruta = m.join("PP-OCRv6_tiny_det.onnx");
            let (h, w) = (1280, 960);
            let img = pagina_bgr(h, w);
            let mut mapa = vec![0f32; h * w];
            Ok(Box::new(move || {
                let mut d = det::Det::cargar(&ruta, h, w, det::ConfigDet::con_hilos(1)).map_err(e)?;
                d.ejecutar_u8(&img.datos, &mut mapa).map_err(e)?;
                Ok(format!("mapa {}", mapa.iter().filter(|&&v| v > 0.3).count()))
            }))
        }
        // Solo lo que depende de la forma: el det ya cargado se redimensiona y corre.
        // `det_redim2`, con dos bandas: lo que hace `Det` de Python en modo ahorro al volver del reposo, con el
        // intercambio de fantasmas entre ellas.
        "det_redim" | "det_redim2" => {
            let ruta = m.join("PP-OCRv6_tiny_det.onnx");
            let (h, w) = (1280, 960);
            let img = pagina_bgr(h, w);
            let mut mapa = vec![0f32; h * w];
            let hilos = if esc == "det_redim" { 1 } else { 2 };
            let mut d = det::Det::cargar(&ruta, 64, 64, det::ConfigDet::con_hilos(hilos)).map_err(e)?;
            Ok(Box::new(move || {
                d.redimensionar(h, w).map_err(e)?;
                d.ejecutar_u8(&img.datos, &mut mapa).map_err(e)?;
                Ok(format!("mapa {}", mapa.iter().filter(|&&v| v > 0.3).count()))
            }))
        }
        // el skew de una hoja con mucha tinta (ruido: más de `MAX_PUNTOS`, así que los puntos se submuestrean). Corre
        // dentro del `catch_unwind` de la página: una reserva que no cabe es un pánico con «sin memoria», no un aborto.
        "skew" => {
            let mut img = Imagen::nueva(1400, 1000, 1).map_err(e)?;
            for (i, v) in img.datos.iter_mut().enumerate() {
                *v = (i.wrapping_mul(2654435761) >> 11) as u8;
            }
            Ok(Box::new(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| format!("{:.2}", pre::skew::estimar_skew(&img))))
                    .map_err(|p| rutinas::memoria::mensaje_de_panico(p.as_ref()).unwrap_or("pánico sin texto").to_string())
            }))
        }
        // Una línea del rec (ancho 320) con un trabajador nuevo, como el primero de cada hilo de `pagina`.
        "rec" | "rec_ancho" => {
            let bytes = nucleo::archivo::leer_acotado(&m.join("latin_PP-OCRv5_rec_mobile.onnx"), nucleo::archivo::MAX_BYTES_MODELO).map_err(e)?;
            let plan = rapido::compilar(&bytes).map_err(e)?;
            let w = if esc == "rec" { 320 } else { 1600 };
            let x: Vec<f32> = (0..3 * 48 * w).map(|i| ((i * 7919) % 255) as f32 / 127.5 - 1.0).collect();
            Ok(Box::new(move || {
                let mut tr = rapido::Trabajador::nuevo(&plan);
                let p = plan.correr(&mut tr, &x, w).map_err(e)?;
                Ok(format!("probs {}", p.len()))
            }))
        }
        "ori" => {
            let o = pagina::ori::Orientacion::cargar(&m.join("ch_PP-LCNet_x0_25_textline_ori.onnx"))?;
            let recorte = pagina_bgr(48, 400);
            Ok(Box::new(move || {
                let mut tr = o.trabajador();
                let (v, p) = o.clasificar(&mut tr, &recorte)?;
                Ok(format!("{v} {p:.3}"))
            }))
        }
        "uvdoc" => {
            let u = pagina::uvdoc::Uvdoc::cargar(&m.join("uvdoc.onnx"))?;
            let img = pagina_bgr(512, 384);
            Ok(Box::new(move || {
                let r = u.enderezar(&img)?;
                Ok(format!("{}x{}", r.alto, r.ancho))
            }))
        }
        "layout" | "slanet" | "uvdoc_plan" => {
            let (plan, ent) = plan_ejecutor(esc, m)?;
            // con la reserva de tensores desde 8 K elementos, un tensor mediano se recicla y no llega al asignador; el banco
            // prueba la falla de ESE pedido, así que la desactiva (la producción sigue pidiendo al asignador cuando la reserva está vacía).
            nucleo::fijar_tope_reserva_tensores(0);
            Ok(Box::new(move || {
                let ent: Vec<(&str, nucleo::Tensor)> = ent.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
                let (sal, _) = plan.correr(&ent, None).map_err(e)?;
                Ok(format!("{} salidas", sal.len()))
            }))
        }
        // La página completa: decodificada en memoria, det, recortes, ori, rec y CTC, con 2 trabajadores.
        // `*_dev`: con la imagen de vuelta, que se reserva al cerrar la página, con cajas o sin ellas.
        "pagina" | "pagina_pre" | "pagina_dev" | "pagina_blanca_dev" => {
            let mut cfg = pagina::Config::nueva(m.to_path_buf());
            cfg.trabajadores = 2;
            cfg.cache = None;
            cfg.precision = rapido::Precision::F32;
            cfg.presupuesto = pagina::vuelo::Presupuesto::nuevo(u64::MAX);
            let motor = pagina::Motor::nuevo(cfg)?;
            let (pre, devolver) = (esc == "pagina_pre", esc.ends_with("_dev"));
            // La entrada se arma desarmado: con el plan armado solo reserva el motor.
            let mut imagen = pagina_texto(1400, 1000);
            if esc == "pagina_blanca_dev" {
                imagen.datos.fill(240);
            }
            let mut ent = Some(vec![pagina::Entrada { nombre: "p".into(), imagen: Some(imagen), lado: 0, dpi: 300, pre, devolver, estricto: false }]);
            Ok(Box::new(move || {
                let r = motor.procesar(ent.take().ok_or("la corrida se hace una vez")?)?;
                let p = &r.paginas[0];
                match &p.error {
                    Some(err) => Err(format!("página: {err}")),
                    None => Ok(format!("{} líneas", p.lineas.len())),
                }
            }))
        }
        // Decodificación de un archivo (la ruta de la CLI y de `Pagina` con rutas).
        "png" | "jpeg" | "jpeg_prog" => {
            let raiz = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let ruta = match esc {
                "png" => raiz.join("../pagina/tests/fixtures/texto.png"),
                "jpeg" => raiz.join("tests/fixtures/sintetica.jpg"),
                _ => raiz.join("tests/fixtures/sintetica_prog.jpg"),
            };
            let bytes = std::fs::read(ruta).map_err(e)?;
            let tope = pagina::decod::tope_pixeles();
            Ok(Box::new(move || {
                let img = pagina::decod::decodificar(&bytes, tope)?;
                Ok(format!("{}x{}", img.alto, img.ancho))
            }))
        }
        //fallos a mitad de varias páginas no dejan nada tomado. Con el plan armado se procesan 3 páginas
        // (las que caigan en un fallo vuelven con error); ya desarmado, el presupuesto en vuelo debe estar libre y una
        // página testigo debe leerse igual que en un motor que nunca falló.
        "pagina_estado" => {
            let mut cfg = pagina::Config::nueva(m.to_path_buf());
            cfg.trabajadores = 3;
            cfg.cache = None;
            cfg.precision = rapido::Precision::F32;
            let presupuesto = pagina::vuelo::Presupuesto::nuevo(3_000_000);
            cfg.presupuesto = presupuesto.clone();
            let motor = pagina::Motor::nuevo(cfg)?;
            let entrada = |n: usize, pre: bool| pagina::Entrada { nombre: format!("p{n}"), imagen: Some(pagina_texto(1400, 1000)), lado: 0, dpi: 300, pre, devolver: false, estricto: false };
            let textos = |r: &pagina::Resultado| -> Vec<String> { r.paginas.iter().flat_map(|p| p.lineas.iter().map(|l| l.texto.clone())).collect() };
            // calienta los det de las dos formas (con y sin pre). Cada trabajador guarda los suyos: uno frío los carga con
            // el plan armado (la prueba lo tolera)
            motor.procesar(vec![entrada(9, false)])?;
            let limpio = textos(&motor.procesar(vec![entrada(0, true)])?);
            let mut varias = Some(vec![entrada(1, true), entrada(2, false), entrada(3, true)]);
            let mut testigo = Some(vec![entrada(4, true)]);
            Ok(Box::new(move || {
                let r = motor.procesar(varias.take().ok_or("una vez")?);
                let cuenta = inyeccion::desarmar();
                let con_error = r.as_ref().map(|r| r.paginas.iter().filter(|p| p.error.is_some()).count()).unwrap_or(3);
                let est = presupuesto.estado();
                if est.usado != 0 || est.admitidas != 0 || est.esperando != 0 {
                    return Err(format!("quedó presupuesto tomado: {est:?}"));
                }
                let t = textos(&motor.procesar(testigo.take().ok_or("una vez")?)?);
                if t != limpio {
                    return Err(format!("la página testigo cambió tras los fallos: {t:?} contra {limpio:?}"));
                }
                Ok(format!("{con_error}/3 páginas con error, {} fallos inyectados, presupuesto libre, testigo igual, {} estados", cuenta.inyectados, motor.estados()))
            }))
        }
        otro => Err(format!("escenario desconocido: {otro}")),
    }
}
