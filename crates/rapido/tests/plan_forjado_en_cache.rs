//! Un plan del caché forjado por quien tiene la clave. La carga revalida cada paso como si
//! viniera de compilar (geometría, canales, alto de salida, residuales, pesos por geometría) y las mutaciones de un campo
//! ya las barre `cuerpo_mutado_en_cada_posicion_no_panica`. Aquí, dos forjas coordinadas que una mutación de un byte
//! no da, y la cota de memoria por columna que un plan forjado puede pedir frente a la de un plan legítimo.
use rapido::cache::{cuerpo_de, cuerpo_sintetico, flotantes_por_columna_de, leer_plan};
use std::path::PathBuf;

fn rec() -> Option<Vec<u8>> {
    let d = entorno::carpeta_modelos();
    std::fs::read(d.join("latin_PP-OCRv5_rec_mobile.onnx")).ok()
}

fn correr(plan: &rapido::Plan) -> Vec<bool> {
    [1usize, 8, 37]
        .iter()
        .map(|&w| {
            let x = vec![0.25f32; 3 * 48 * w]; // el alto del cuerpo sintético y del rec real
            let mut t = rapido::Trabajador::nuevo(plan);
            plan.correr(&mut t, &x, w).is_ok()
        })
        .collect()
}

/// El cuerpo del plan real se vuelve a leer igual y su memoria por columna queda lejos del tope que admite la carga: el
/// tope no corta planes legítimos y acota lo que uno forjado puede pedir por columna de la imagen.
#[test]
fn el_plan_real_cabe_holgado_bajo_el_tope_por_columna() {
    let Some(b) = rec() else {
        eprintln!("omitida: no está el rec");
        return;
    };
    let plan = rapido::compilar(&b).unwrap();
    let cuerpo = cuerpo_de(&plan).unwrap();
    let legit = flotantes_por_columna_de(&cuerpo).expect("el cuerpo del plan real debe validar");
    eprintln!("rec real: {legit} flotantes por columna (tope de la carga 65536, {:.1}x)", 65536.0 / legit as f64);
    assert!(legit * 2 <= 1 << 16, "{legit}");
    let releido = leer_plan(&cuerpo).unwrap();
    assert_eq!(cuerpo_de(&releido).unwrap(), cuerpo);
}

/// Forjas coordinadas sobre el cuerpo sintético: todos los pares de posiciones de un mismo paso (las primeras 600 B,
/// donde están la cabecera, la conv de entrada y el depthwise) con los valores que más rompen (0, 1, 16, 255). Nada entra
/// en pánico al leer ni al correr lo aceptado.
#[test]
fn forjas_de_dos_campos_no_entran_en_panico() {
    let base = cuerpo_sintetico();
    let posiciones: Vec<usize> = (0..base.len().min(600)).filter(|p| p % 4 == 0).collect();
    let (mut aceptados, mut rechazados) = (0usize, 0usize);
    for (k, &a) in posiciones.iter().enumerate() {
        for &b in &posiciones[k + 1..(k + 9).min(posiciones.len())] {
            for (va, vb) in [(0u8, 1u8), (1, 16), (16, 1), (255, 0), (16, 16), (2, 255)] {
                let mut m = base.clone();
                m[a] = va;
                m[b] = vb;
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| leer_plan(&m).map(|p| correr(&p))));
                match r {
                    Err(_) => panic!("pánico con la forja ({a}={va}, {b}={vb})"),
                    Ok(Ok(_)) => aceptados += 1,
                    Ok(Err(_)) => rechazados += 1,
                }
            }
        }
    }
    eprintln!("forjas de dos campos: {aceptados} aceptadas, {rechazados} rechazadas");
    assert!(aceptados > 100 && rechazados > 100, "{aceptados} / {rechazados}");
}
