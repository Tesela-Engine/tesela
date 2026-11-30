//! `tesela arranque [--n N] [--modelos DIR]`: desglose del arranque en frío, dentro de un proceso nuevo.
use std::path::PathBuf;
use std::time::Instant;

use det::{ConfigDet, Det};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

pub fn ejecutar(args: &[String]) -> Result<(), String> {
    let mut modelos = entorno::var("MODELOS").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("modelos"));
    let (mut alto, mut ancho) = (1760usize, 1344usize);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--modelos" => modelos = PathBuf::from(it.next().ok_or("--modelos necesita valor")?),
            "--forma" => {
                let v = it.next().ok_or("--forma necesita AxB")?;
                let (a, b) = v.split_once('x').ok_or("--forma AxB")?;
                alto = a.parse().map_err(|_| "forma inválida")?;
                ancho = b.parse().map_err(|_| "forma inválida")?;
            }
            o => return Err(format!("opción desconocida '{o}'")),
        }
    }
    let rec_ruta = modelos.join("latin_PP-OCRv5_rec_mobile.onnx");
    let det_ruta = modelos.join("PP-OCRv6_tiny_det.onnx");

    let t = Instant::now();
    let bytes = std::fs::read(&rec_ruta).map_err(|e| format!("{}: {e}", rec_ruta.display()))?;
    println!("rec.leer_archivo        {:8.2} ms", ms(t));
    let t = Instant::now();
    let _m = onnx::cargar_bytes(&bytes, &onnx::Limites::default()).map_err(|e| format!("{e:?}"))?;
    println!("rec.prost_decode+valid  {:8.2} ms", ms(t));
    drop(_m);
    let t = Instant::now();
    let plan = rapido::compilar(&bytes).map_err(|e| format!("{e:?}"))?;
    println!("rec.compilar_total      {:8.2} ms (incluye un decode)", ms(t));

    let t = Instant::now();
    let _ = onnx::cargar_archivo(&det_ruta, &onnx::Limites::default()).map_err(|e| format!("{e:?}"))?;
    println!("det.leer+decode (x2 en Det::cargar) {:8.2} ms", ms(t));
    let t = Instant::now();
    let mut d = Det::cargar(&det_ruta, alto, ancho, ConfigDet::con_hilos(1)).map_err(|e| format!("{e:?}"))?;
    println!("det.cargar_total {alto}x{ancho}  {:8.2} ms", ms(t));
    let t = Instant::now();
    let mut d2 = Det::cargar(&det_ruta, alto, ancho, ConfigDet::con_hilos(1)).map_err(|e| format!("{e:?}"))?;
    println!("det.cargar_total (2a, tibia) {:8.2} ms", ms(t));
    drop(d2.ejecutar_u8(&vec![200u8; alto * ancho * 3], &mut vec![0f32; alto * ancho]));

    let img = vec![200u8; alto * ancho * 3];
    let mut mapa = vec![0f32; alto * ancho];
    for i in 0..4 {
        let t = Instant::now();
        d.ejecutar_u8(&img, &mut mapa).map_err(|e| format!("{e:?}"))?;
        println!("det.ejecutar #{i}          {:8.2} ms", ms(t));
    }

    let mut tr = rapido::Trabajador::nuevo(&plan);
    let clases = plan.clases();
    for w in [320usize, 320, 640, 160, 320] {
        let x = vec![0.1f32; 3 * 48 * w];
        let t = Instant::now();
        let p = plan.correr(&mut tr, &x, w).map_err(|e| format!("{e:?}"))?;
        let n = p.len() / clases;
        println!("rec.correr w={w:<4} (T={n})  {:8.2} ms", ms(t));
    }
    Ok(())
}
