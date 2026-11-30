//! los rec de otros idiomas (exportados con Reshape de constantes como sesgo, `Slice` con atributos del opset < 10 y un
//! `Add x + 0` de `assign`) compilan con `rapido` y dan lo mismo que el ejecutor general (que a su vez coincide con ONNX Runtime,
//! verificado con un script de paridad que no va en este repositorio). Se omite si falta `TESELA_MODELOS`.
use ejecutor::Plan as PlanGeneral;
use nucleo::Tensor;
use ops_ref::Registro;

const IDIOMAS: [&str; 11] = ["latin", "cyrillic", "eslav", "el", "arabic", "devanagari", "ta", "te", "th", "korean", "ch"];

fn linea(w: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla;
    let mut ruido = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    // trazos verticales con ruido: da salidas con margen claro entre clases
    let mut x = vec![0f32; 3 * 48 * w];
    for c in 0..3 {
        for i in 0..48 {
            for j in 0..w {
                let trazo = if (j / 5) % 3 == 0 && (8..40).contains(&i) { -1.0 } else { 1.0 };
                x[(c * 48 + i) * w + j] = trazo * 0.9 + (ruido() - 0.5) * 0.1;
            }
        }
    }
    x
}

#[test]
fn rec_de_otros_idiomas_compilan_y_coinciden_con_el_ejecutor_general() {
    let Some(dir) = entorno::var_os("MODELOS") else { return };
    let mut probados = 0;
    for idioma in IDIOMAS {
        let ruta = std::path::Path::new(&dir).join(format!("{idioma}_PP-OCRv5_rec_mobile.onnx"));
        let Ok(bytes) = std::fs::read(&ruta) else { continue };
        let plan = rapido::compilar(&bytes).unwrap_or_else(|e| panic!("{idioma}: no compila: {e}"));
        let m = onnx::cargar_bytes(&bytes, &onnx::Limites::default()).unwrap();
        let general = PlanGeneral::desde_modelo(&m, &Registro::referencia()).unwrap();
        let nombre = general.nombres_entradas()[0].to_string();
        let mut tr = rapido::Trabajador::nuevo(&plan);
        for (k, w) in [48usize, 133, 320].into_iter().enumerate() {
            let x = linea(w, 0x9e37_79b9 + k as u64);
            let ours = plan.correr(&mut tr, &x, w).unwrap().to_vec();
            let (sal, _) = general.correr(&[(nombre.as_str(), Tensor::desde_f32(&[1, 3, 48, w], &x).unwrap())], None).unwrap();
            let refe = sal[0].1.f32s();
            assert_eq!(ours.len(), refe.len(), "{idioma} w={w}: largo");
            let v = plan.clases();
            let max = ours.iter().zip(refe).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max <= 1e-3, "{idioma} w={w}: max|dif| {max}");
            for t in 0..ours.len() / v {
                let am = |s: &[f32]| s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let (a, b) = (&ours[t * v..(t + 1) * v], &refe[t * v..(t + 1) * v]);
                let mut o = b.to_vec();
                o.sort_by(|p, q| q.total_cmp(p));
                if o[0] - o[1] > 2e-3 {
                    assert_eq!(am(a), am(b), "{idioma} w={w} paso {t}");
                }
            }
        }
        probados += 1;
    }
    assert!(probados == 0 || probados >= 5, "se esperaban los rec de varios idiomas");
}

/// Los clasificadores que ahora también compilan (`doc_ori`, `table_cls`) y el que ya compilaba (`textline_ori`).
#[test]
fn clasificadores_coinciden_con_el_ejecutor_general() {
    let Some(dir) = entorno::var_os("MODELOS") else { return };
    for (archivo, alto, ancho) in [("PP-LCNet_x1_0_doc_ori.onnx", 224usize, 224usize), ("table_cls.onnx", 224, 224), ("ch_PP-LCNet_x0_25_textline_ori.onnx", 80, 160)] {
        let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join(archivo)) else { continue };
        let plan = rapido::compilar(&bytes).unwrap_or_else(|e| panic!("{archivo}: no compila: {e}"));
        let m = onnx::cargar_bytes(&bytes, &onnx::Limites::default()).unwrap();
        let general = PlanGeneral::desde_modelo(&m, &Registro::referencia()).unwrap();
        let nombre = general.nombres_entradas()[0].to_string();
        let mut s = 0x2545_f491u64;
        let x: Vec<f32> = (0..3 * alto * ancho)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let mut tr = rapido::Trabajador::nuevo(&plan);
        let ours = plan.correr(&mut tr, &x, ancho).unwrap().to_vec();
        let (sal, _) = general.correr(&[(nombre.as_str(), Tensor::desde_f32(&[1, 3, alto, ancho], &x).unwrap())], None).unwrap();
        let refe = sal[0].1.f32s();
        assert_eq!(ours.len(), refe.len(), "{archivo}: largo");
        let max = ours.iter().zip(refe).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max <= 1e-3, "{archivo}: max|dif| {max}");
    }
}
