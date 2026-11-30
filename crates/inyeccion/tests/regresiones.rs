//! Regresiones. Cada sitio de reserva que abortaba el proceso (`handle_alloc_error`) con una entrada
//! externa se fuerza a fallar con el banco de inyección: el asignador de prueba hace fallar la primera reserva de al
//! menos 64 KiB cuya pila pasa por ese sitio, en un proceso hijo. Antes el hijo abortaba («memory allocation of … bytes
//! failed»); ahora la corrida devuelve un error de esa llamada o página y el proceso sigue.
//!
//! Se saltan sin `TESELA_MODELOS`.

mod comun;

use inyeccion::{Estado, Plan, correr_hijo};

#[global_allocator]
static ASIGNADOR: inyeccion::Inyector = inyeccion::Inyector;

/// El proceso hijo: prepara desarmado, arma el plan del entorno, corre e informa.
#[test]
fn hijo() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let m = comun::modelos().expect("TESELA_MODELOS");
    let mut corrida = match comun::preparar(&esc, &m) {
        Ok(c) => c,
        Err(err) => return inyeccion::informar(Err(format!("preparar: {err}")), Default::default()),
    };
    let plan = Plan::de_entorno().unwrap_or(Plan { umbral: usize::MAX, ..Default::default() });
    inyeccion::armar(&plan);
    let r = corrida();
    let cuenta = inyeccion::desarmar();
    inyeccion::informar(r, cuenta);
}

/// Falla la primera reserva de al menos `umbral` bytes que pasa por `sitio` en el escenario `esc`: el hijo debe terminar
/// limpio, con un error que diga que faltó memoria, y la reserva debe haberse alcanzado (si no, la prueba no prueba nada).
fn sitio_falla_limpio(esc: &str, sitio: &str, umbral: usize) {
    if inyeccion::escenario_hijo().is_some() || comun::modelos().is_none() {
        return;
    }
    let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", umbral.to_string()), ("INY_K", "1".into()), ("INY_SITIO", sitio.into())]);
    assert!(!h.inyecciones.is_empty(), "{esc} / {sitio}: ninguna reserva pasó por el sitio ({:?}, {:?})
{}", h.estado, h.resultado, h.cola);
    assert_eq!(h.estado, Estado::Limpio, "{esc} / {sitio}: el proceso no terminó limpio (sitio {})
{}", h.culpable().map(|i| i.sitio()).unwrap_or_default(), h.cola);
    let r = h.resultado.unwrap_or_default();
    assert!(r.starts_with("err") && r.contains("memoria"), "{esc} / {sitio}: se esperaba el error de memoria y salió «{r}»");
}

/// como `sitio_falla_limpio`, para CADA una de las reservas de al menos `umbral` que pasan por `sitio`
/// (hasta `max`). La primera no basta cuando delante de la que abortaba hay otras que ya eran falibles.
fn todas_fallan_limpio(esc: &str, sitio: &str, umbral: usize, max: usize) {
    if inyeccion::escenario_hijo().is_some() || comun::modelos().is_none() {
        return;
    }
    let mut probadas = 0;
    for k in 1..=max {
        let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", umbral.to_string()), ("INY_K", k.to_string()), ("INY_SITIO", sitio.into())]);
        if h.inyecciones.is_empty() {
            break;
        }
        assert_eq!(h.estado, Estado::Limpio, "{esc} / {sitio} / k = {k}: el proceso no terminó limpio (sitio {})
{}", h.culpable().map(|i| i.sitio()).unwrap_or_default(), h.cola);
        let r = h.resultado.unwrap_or_default();
        assert!(r.starts_with("err") && r.contains("memoria"), "{esc} / {sitio} / k = {k}: se esperaba el error de memoria y salió «{r}»");
        probadas += 1;
    }
    assert!(probadas > 0, "{esc} / {sitio}: ninguna reserva pasó por el sitio");
}

// El `clone` de la imagen, que es lo que se reserva al devolverla: en Windows las implementaciones de un rasgo salen numeradas.
const IMAGEN_DEVUELTA: &str = if cfg!(windows) { "ocr::imagen::impl$" } else { "ocr::imagen::Imagen as core::clone::Clone" };

/// La carga del modelo aborta sin memoria (`prost` no da reservas falibles).
const SITIOS_DE_CARGA: [&str; 5] = ["leer_acotado", "prost::", "onnx::", "de_modelo", "Det::nuevo"];

macro_rules! sitio {
    ($nombre:ident, $esc:expr, $sitio:expr) => {
        sitio!($nombre, $esc, $sitio, 1 << 16);
    };
    ($nombre:ident, $esc:expr, $sitio:expr, $umbral:expr) => {
        #[test]
        fn $nombre() {
            sitio_falla_limpio($esc, $sitio, $umbral);
        }
    };
}

// Un sitio por reserva que abortaba en el barrido de antes; el texto es una función de su pila.
sitio!(det_bandas_de_la_cola, "det", "det::cola::Ob::nuevo");
sitio!(det_hilos_del_tramo, "det", "franjas::ejec::Hilo::nuevo");
sitio!(det_redimensionar, "det_redim", "franjas::tramo::Tramo::redimensionar");
sitio!(rec_buferes_del_plan, "rec", "rapido::plan::asegurar");
sitio!(rec_paso_ancho, "rec_ancho", "rapido::plan::Plan::paso");
sitio!(ori_entrada, "ori", "pagina::ori::Orientacion::clasificar");
sitio!(uvdoc_enderezar, "uvdoc", "pagina::uvdoc::Uvdoc::enderezar");
sitio!(layout_split, "layout", "ops_ref::general_forma::dividir");
sitio!(slanet_constant_of_shape, "slanet", "ops_ref::general_forma::constante_de_forma");
// el umbral deja fuera los búferes del lector del crate png (128 y 256 KiB; los prueba aparte)
sitio!(png_salida, "png", "pagina::decod::png", 1 << 19);
sitio!(jpeg_salida, "jpeg", "pagina::decod::jpeg");
// las reservas que hacen por dentro los decodificadores de terceros (parcheados en `terceros/`): los
// coeficientes del JPEG progresivo (crecen con el área del SOF) y los búferes del lector PNG (crecen con la fila)
sitio!(jpeg_prog_coeficientes, "jpeg_prog", "decode_mcu_ycbcr_progressive");
sitio!(png_lector_inflado, "png", "UnfilteringBuffer::new");
// la fila de `next_interlaced_row` y el crecimiento del inflado reservan en `redimensionar` (parche de terceros/png)
sitio!(png_lector_fila, "png", "unfiltering_buffer::redimensionar");
sitio!(pagina_recortes, "pagina", "pagina::motor::preparar_recortes");
sitio!(pagina_linea, "pagina", "pagina::motor::Trabajador::leer");
sitio!(pagina_pre, "pagina_pre", "pre::recetas::procesar_imagen_con");
sitio!(pagina_pre_skew, "pagina_pre", "pre::skew::estimar_skew");

///fallos al azar (5 % de las reservas de 256 KiB o más) a mitad de tres páginas con 3 trabajadores: el proceso
/// sigue, el presupuesto en vuelo queda libre y la página testigo se lee igual que antes de los fallos.
// rehacer el plan del det en plena llamada, que es lo que hace el modo ahorro de Python. Antes abortaban
// la copia de `Params`, el empaquetado de cada capa y el búfer de intercambio entre bandas (14 de 29 k en `det_ahorro`).
#[test]
fn det_replan_instancias_de_la_cola() {
    todas_fallan_limpio("det_redim2", "det::util::Cache::conv", 1 << 16, 40);
}

#[test]
fn det_replan_instancias_del_tramo() {
    // a 4 KiB: aquí están los `Params` de las capas del tramo, más chicos que los de la cola
    todas_fallan_limpio("det_redim", "franjas::ejec::", 1 << 12, 60);
}

#[test]
fn det_replan_intercambio_entre_bandas() {
    todas_fallan_limpio("det_redim2", "det::util::Com::intercambiar", 1 << 15, 40);
}

// lo que abortaba con `pre=True`: los puntos del skew y el plano de gris de los espacios (este, de 43 KiB aquí).
// A 16 KiB entra la muestra de hasta `MAX_PUNTOS` puntos, de 18 a 80 KiB según lo que se salte.
#[test]
fn pre_puntos_del_skew() {
    todas_fallan_limpio("pagina_pre", "pre::skew::estimar_skew", 1 << 16, 12);
    todas_fallan_limpio("skew", "pre::skew::estimar_skew", 1 << 14, 30);
}

// la última reserva de `Pagina.ocr(imagen=True)`: su pánico llegaba como «pánico al posprocesar la página». Sin
// cajas la página se cierra por otro camino, y ese pánico cruzaba el `catch_unwind` y mataba la llamada.
#[test]
fn cierre_de_pagina_dice_que_falto_memoria() {
    todas_fallan_limpio("pagina_dev", IMAGEN_DEVUELTA, 1 << 16, 6);
    todas_fallan_limpio("pagina_blanca_dev", IMAGEN_DEVUELTA, 1 << 16, 6);
}

#[test]
fn espacios_plano_de_la_linea() {
    todas_fallan_limpio("pagina", "pagina::espacios::indices_a_insertar", 1 << 12, 3);
}

#[test]
fn fallos_a_mitad_de_pagina_no_dejan_nada_tomado() {
    if inyeccion::escenario_hijo().is_some() || comun::modelos().is_none() {
        return;
    }
    let mut inyectados = 0;
    for semilla in 1..=6u64 {
        let h = correr_hijo("hijo", "pagina_estado", &[("INY_UMBRAL", (1usize << 18).to_string()), ("INY_AZAR_PPM", "50000".into()), ("INY_SEMILLA", semilla.to_string())]);
        let culpable = h.culpable().map(|i| i.sitio()).unwrap_or_default();
        // un trabajador sin su det lo carga con el plan armado; qué trabajador toca depende del reparto entre hilos
        if h.estado == Estado::Aborto && SITIOS_DE_CARGA.iter().any(|s| culpable.contains(s)) {
            eprintln!("semilla {semilla}: la carga del modelo abortó en {culpable} (R5A-9)");
            continue;
        }
        assert_eq!(h.estado, Estado::Limpio, "semilla {semilla}: sitio {culpable}
{}", h.cola);
        let r = h.resultado.unwrap_or_default();
        assert!(r.starts_with("ok"), "semilla {semilla}: {r}");
        inyectados += h.inyecciones.len();
        eprintln!("semilla {semilla}: {r}");
    }
    assert!(inyectados > 0, "ninguna semilla inyectó un fallo");
}
