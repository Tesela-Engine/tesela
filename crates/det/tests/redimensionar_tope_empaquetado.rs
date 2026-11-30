//! el tope de empaquetado se abría solo en `Det::cargar`. `redimensionar` vuelve a armar
//! el tramo y la cola de cada tamaño (`Det.correr` de `py` y la página lo llaman en cada forma nueva) y empaquetaba fuera
//! de ese tope: un det hostil que pasaba la carga a un tamaño chico no tenía cota al crecer.
use std::path::PathBuf;

use det::{ConfigDet, Det};

fn ruta() -> Option<PathBuf> {
    let r = PathBuf::from(entorno::var("MODELO_DET").unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx").to_string_lossy().into_owned()));
    r.is_file().then_some(r)
}

#[test]
fn redimensionar_empaqueta_dentro_del_tope_del_det() {
    let Some(r) = ruta() else {
        eprintln!("sin modelo del det: se omite");
        return;
    };
    // cuánto empaqueta cargar a un tamaño chico y cuánto un cambio de tamaño (con un tope de afuera que solo cuenta)
    let (carga, cambio) = {
        let _t = rutinas::empaquetado::con_tope(usize::MAX);
        let mut d = Det::cargar(&r, 64, 64, ConfigDet::con_hilos(8)).unwrap();
        let carga = rutinas::empaquetado::usados();
        d.redimensionar(2048, 2048).unwrap();
        (carga, rutinas::empaquetado::usados() - carga)
    };
    eprintln!("flotantes empaquetados: carga 64x64 {carga}, cambio a 2048x2048 {cambio}");
    assert!(cambio > 0, "redimensionar no empaquetó: la prueba no prueba nada");
    // el tope del det también vale al cambiar de tamaño
    let mut d = Det::cargar(&r, 64, 64, ConfigDet::con_hilos(2)).unwrap();
    assert!(d.tope_empaquetado >= cambio, "el tope del det real ({}) debe cubrir lo que empaqueta", d.tope_empaquetado);
    d.tope_empaquetado = 1;
    let e = d.redimensionar(96, 128).expect_err("redimensionar empaquetó sin mirar el tope del det");
    assert!(format!("{e:?}").contains("tope"), "{e:?}");
    // y con su tope de verdad redimensiona y corre igual que uno cargado a ese tamaño
    let mut d = Det::cargar(&r, 64, 64, ConfigDet::con_hilos(2)).unwrap();
    d.redimensionar(96, 128).unwrap();
    let mut directo = Det::cargar(&r, 96, 128, ConfigDet::con_hilos(2)).unwrap();
    let x: Vec<f32> = (0..3 * 96 * 128).map(|i| ((i * 37 % 251) as f32 / 251.0) - 0.5).collect();
    let (mut a, mut b) = (vec![0f32; 96 * 128], vec![0f32; 96 * 128]);
    d.ejecutar(&x, &mut a).unwrap();
    directo.ejecutar(&x, &mut b).unwrap();
    assert_eq!(a, b, "el det redimensionado no da lo mismo que uno cargado a ese tamaño");
}
