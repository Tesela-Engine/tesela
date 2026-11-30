//! un det mutado que pasa la carga pero cuyas formas no casan con el programa fijo de la cola (aquí el
//! sesgo de `Conv.78` con 16 valores en vez de 64, como dio el fuzz `onnx_estructura`) entraba en pánico al ejecutar:
//! con un hilo el pánico llegaba al llamador, y con varios el hilo de la banda moría sin abrir la barrera y los demás
//! se quedaban esperando para siempre. Ahora `ejecutar` devuelve error, en ambos casos y sin colgarse.
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use det::{ConfigDet, Det};
use onnx::Message;

fn modelo() -> Option<Vec<u8>> {
    let ruta = PathBuf::from(entorno::var("MODELO_DET").unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx").to_string_lossy().into_owned()));
    std::fs::read(&ruta).ok()
}

/// El sesgo de `nodo` queda con `n` valores.
fn recortar_sesgo(bytes: &[u8], nodo: &str, n: usize) -> Vec<u8> {
    let mut m = onnx::ModelProto::decode(bytes).unwrap();
    let g = m.graph.as_mut().unwrap();
    let sesgo = g.node.iter().find(|x| x.name() == nodo).unwrap().input[2].clone();
    let t = g.initializer.iter_mut().find(|t| t.name() == sesgo).unwrap();
    t.dims = vec![n as i64];
    if t.raw_data.is_some() {
        t.raw_data.as_mut().unwrap().truncate(4 * n);
    } else {
        t.float_data.truncate(n);
    }
    m.encode_to_vec()
}

#[test]
fn un_det_con_formas_que_no_casan_da_error_y_no_se_cuelga() {
    let Some(b) = modelo() else {
        eprintln!("omitida: no está el det");
        return;
    };
    let ruta = std::env::temp_dir().join(format!("r2b_det_mutado_{}.onnx", std::process::id()));
    std::fs::write(&ruta, recortar_sesgo(&b, "Conv.78", 16)).unwrap();
    for hilos in [1usize, 4] {
        let r = ruta.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let res = std::panic::catch_unwind(|| match Det::cargar(&r, 224, 224, ConfigDet::con_hilos(hilos)) {
                Err(e) => Err(format!("carga: {e}")),
                Ok(mut d) => {
                    let mut mapa = vec![0f32; 224 * 224];
                    let primera = d.ejecutar(&vec![0.5f32; 3 * 224 * 224], &mut mapa).map_err(|e| e.to_string());
                    let segunda = d.ejecutar(&vec![0.5f32; 3 * 224 * 224], &mut mapa).map_err(|e| e.to_string());
                    Ok((primera, segunda))
                }
            });
            let _ = tx.send(res.map_err(|_| "pánico".to_string()));
        });
        let res = rx.recv_timeout(Duration::from_secs(60)).unwrap_or_else(|_| panic!("{hilos} hilos: el det se colgó"));
        match res {
            Err(e) => panic!("{hilos} hilos: {e}"),
            Ok(Err(e)) => eprintln!("{hilos} hilos: rechazado al cargar ({e})"),
            Ok(Ok((primera, segunda))) => {
                let e = primera.expect_err("se esperaba un error al ejecutar");
                assert!(e.contains("pánico") || e.contains("Conv.78"), "{hilos} hilos: {e}");
                assert!(segunda.is_err(), "{hilos} hilos: tras el pánico el det queda inutilizable");
            }
        }
    }
    let _ = std::fs::remove_file(&ruta);
}
