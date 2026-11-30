//! Carga los modelos reales (si están en TESELA_MODELOS o en la ruta de Legere) y revisa el IR.
use ir::{Grafo, plegar_constantes, quitar_identity};

fn ruta(nombre: &str) -> Option<std::path::PathBuf> {
    let base = entorno::carpeta_modelos().to_string_lossy().into_owned();
    let p = std::path::Path::new(&base).join(nombre);
    p.exists().then_some(p)
}

fn cargar(nombre: &str) -> Option<Grafo> {
    let p = ruta(nombre)?;
    let m = onnx::cargar_archivo(&p, &onnx::Limites::default()).expect("cargar");
    Some(Grafo::desde_onnx(&m).expect("grafo"))
}

#[test]
fn conteos_de_los_cuatro_modelos() {
    let casos = [
        ("PP-OCRv6_tiny_det.onnx", 242, 0),
        ("latin_PP-OCRv5_rec_mobile.onnx", 550, 191),
        ("ch_PP-LCNet_x0_25_textline_ori.onnx", 143, 7),
        ("PP-LCNet_x1_0_doc_ori.onnx", 267, 0),
    ];
    for (nombre, nodos, ident) in casos {
        let Some(mut g) = cargar(nombre) else { eprintln!("sin {nombre}, se omite"); continue };
        assert_eq!(g.nodos.len(), nodos, "{nombre}");
        g.validar().unwrap();
        let q = quitar_identity(&mut g);
        assert_eq!(q, ident, "{nombre}");
        assert!(!g.conteo_por_tipo().contains_key("Identity"));
        g.validar().unwrap();
        plegar_constantes(&mut g, None, 0).unwrap();
        assert!(!g.conteo_por_tipo().contains_key("Constant"));
        g.validar().unwrap();
    }
}
