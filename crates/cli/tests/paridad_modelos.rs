//! Regresiones de exactitud de la ruta rápida sobre modelos reales. Se saltan si no están los modelos
//! (`TESELA_MODELOS`). Las entradas son sintéticas.
//!
//! - SLANet plus: el error de la ruta rápida contra el oráculo f64 queda bajo una cota medida (el gate contra ORT es
//!   la paridad por modelo de `herramientas/modelos_paridad.py`, <= 2x). Antes un MatMul con n = 1 (puntaje de atención) acumulaba todo k en una sola
//!   cadena de f32 y la segunda salida salía a 3.4 veces el error de ORT.
//! - tabla_celdas_wireless: las 300 detecciones de la ruta rápida son las mismas que las del oráculo f64 como conjunto.
//!   El ORDEN de las filas con puntaje casi empatado (huecos de 1e-7, por debajo del error de cualquier f32, también el
//!   de ORT) no es estable: el barrido de paridad comparaba ordenando por puntaje redondeado y fallaba por eso.

use ejecutor::Plan;
use nucleo::Tensor;
use ops_ref::Registro;

fn ruta(nombre: &str) -> Option<std::path::PathBuf> {
    let base = entorno::carpeta_modelos().to_string_lossy().into_owned();
    let p = std::path::Path::new(&base).join(nombre);
    p.exists().then_some(p)
}

fn pagina(h: usize, w: usize) -> Vec<f32> {
    let mut s: u64 = 0x2545F4914F6CDD1D;
    let mut azar = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut img = vec![0.0f32; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            let trazo = (y / 12) % 2 == 0 && (x / 7) % 3 != 0 && azar() > 0.3;
            let v = if trazo { 60.0 + 40.0 * azar() } else { 235.0 + 3.0 * azar() };
            let n = (v / 255.0 - 0.5) / 0.5;
            for c in 0..3 {
                img[c * h * w + y * w + x] = n;
            }
        }
    }
    img
}

fn salidas(modelo: &std::path::Path, tipo: &str, entradas: &[(&str, Tensor)]) -> Vec<Vec<f64>> {
    let m = onnx::cargar_archivo(modelo, &onnx::Limites::default()).unwrap();
    let plan = match tipo {
        "f64" => Plan::desde_modelo_f64(&m, &ops_f64::registro_f64()).unwrap(),
        "rapido" => Plan::desde_modelo_rapido(&m, &Registro::referencia(), 4).unwrap(),
        _ => Plan::desde_modelo(&m, &Registro::referencia()).unwrap(),
    };
    let (sal, _) = plan.correr(entradas, None).unwrap();
    sal.iter()
        .map(|(_, t)| match t.dtype() {
            nucleo::DType::F64 => t.f64s().to_vec(),
            nucleo::DType::F32 => t.f32s().iter().map(|&x| x as f64).collect(),
            _ => t.i64s().iter().map(|&x| x as f64).collect(),
        })
        .collect()
}

fn max_dif(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn slanet_plus_error_de_la_ruta_rapida_contra_f64() {
    let Some(p) = ruta("slanet_plus.onnx") else { return };
    let img = Tensor::desde_f32(&[1, 3, 384, 384], &pagina(384, 384)).unwrap();
    let ent = [("x", img)];
    let m = onnx::cargar_archivo(&p, &onnx::Limites::default()).unwrap();
    let nombre = Plan::desde_modelo(&m, &Registro::referencia()).unwrap().nombres_entradas()[0].to_string();
    let ent = [(nombre.as_str(), ent[0].1.clone())];
    let oraculo = salidas(&p, "f64", &ent);
    let rapido = salidas(&p, "rapido", &ent);
    // Cotas medidas con esta entrada (avx512: 1.4e-6 y 2.4e-6; avx2: 1.9e-6 y similar) con el dot de 4 acumuladores; 2.4e-6 y 4.2e-6 con la
    // cadena única de f32 de antes. La referencia f32 acumula en f64 y no sirve de vara (2.8e-7 y 1.1e-6).
    let cotas = [2.2e-6, 3.3e-6];
    for k in 0..oraculo.len() {
        let ep = max_dif(&rapido[k], &oraculo[k]);
        eprintln!("salida {k}: rapido contra f64 {ep:.3e} (cota {:.1e})", cotas[k]);
        assert!(ep <= cotas[k], "salida {k}: error {ep:.3e} contra el oráculo f64, cota {:.1e}", cotas[k]);
    }
}

#[test]
fn tabla_celdas_wireless_mismas_detecciones_que_el_oraculo() {
    let Some(p) = ruta("tabla_celdas_wireless.onnx") else { return };
    let m = onnx::cargar_archivo(&p, &onnx::Limites::default()).unwrap();
    let plan = Plan::desde_modelo(&m, &Registro::referencia()).unwrap();
    let mut ent: Vec<(String, Tensor)> = Vec::new();
    for n in plan.nombres_entradas() {
        let t = match n {
            "image" => Tensor::desde_f32(&[1, 3, 640, 640], &pagina(640, 640)).unwrap(),
            "im_shape" => Tensor::desde_f32(&[1, 2], &[640.0, 640.0]).unwrap(),
            _ => Tensor::desde_f32(&[1, 2], &[1.0, 1.0]).unwrap(),
        };
        ent.push((n.to_string(), t));
    }
    let ent: Vec<(&str, Tensor)> = ent.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let oraculo = salidas(&p, "f64", &ent);
    let rapido = salidas(&p, "rapido", &ent);
    let (a, b) = (&rapido[0], &oraculo[0]);
    assert_eq!(a.len(), b.len());
    let cols = 6;
    let n = a.len() / cols;
    let fila = |v: &[f64], i: usize| v[i * cols..(i + 1) * cols].to_vec();
    let mut peor = 0.0f64;
    for i in 0..n {
        let fa = fila(a, i);
        let mejor = (0..n).map(|j| max_dif(&fa, &fila(b, j))).fold(f64::MAX, f64::min);
        peor = peor.max(mejor);
    }
    eprintln!("filas {n}: peor distancia a la fila más cercana del oráculo {peor:.3e}");
    assert!(peor < 0.05, "una detección de la ruta rápida no está en el oráculo: {peor}");
    assert_eq!(rapido[1], oraculo[1], "conteo de detecciones");
}
