//! el rec rápido (la vía de `tesela.Rec.correr`) con entradas NumPy de valores extremos (NaN, ±Inf,
//! subnormales, -0, enormes) en f32 y bf16. Debe terminar sin error y su salida es un softmax: cada valor en [0, 1] o
//! NaN y nunca un infinito; ninguna fila suma más de 1 (con un margen de redondeo). Se omite si falta el modelo.
use rapido::{Precision, Trabajador, compilar_con};

#[test]
fn rec_con_entradas_extremas_da_probabilidades() {
    let base = entorno::carpeta_modelos().to_string_lossy().into_owned();
    let Ok(bytes) = std::fs::read(std::path::Path::new(&base).join("latin_PP-OCRv5_rec_mobile.onnx")) else {
        eprintln!("omitida: falta el rec");
        return;
    };
    let w = 160usize;
    let valores: [(&str, f32); 8] = [
        ("NaN", f32::NAN),
        ("-NaN", -f32::NAN),
        ("+Inf", f32::INFINITY),
        ("-Inf", f32::NEG_INFINITY),
        ("subnormal", 1e-40),
        ("-0", -0.0),
        ("enorme", 3e38),
        ("-enorme", -3e38),
    ];
    let mut fallas = Vec::new();
    for prec in [Precision::F32, Precision::Bf16] {
        let plan = compilar_con(&bytes, prec).unwrap();
        let clases = plan.clases();
        let mut tr = Trabajador::nuevo(&plan);
        for (nv, v) in valores {
            // todo el valor, un píxel de cada 7 y una sola columna
            for (patron, x) in [
                ("todo", vec![v; 3 * 48 * w]),
                ("1 de 7", (0..3 * 48 * w).map(|i| if i % 7 == 0 { v } else { ((i % 13) as f32) / 13.0 - 0.5 }).collect()),
                ("columna", (0..3 * 48 * w).map(|i| if i % w == w / 2 { v } else { ((i % 13) as f32) / 13.0 - 0.5 }).collect::<Vec<f32>>()),
            ] {
                let sal = match plan.correr(&mut tr, &x, w) {
                    Ok(s) => s.to_vec(),
                    Err(e) => {
                        fallas.push(format!("{prec:?} {nv} {patron}: error {e:?}"));
                        continue;
                    }
                };
                let malos = sal.iter().filter(|p| !(p.is_nan() || (0.0..=1.0).contains(*p))).count();
                let filas_mal = sal.chunks_exact(clases).filter(|f| f.iter().filter(|p| !p.is_nan()).sum::<f32>() > 1.0 + 1e-3).count();
                let nan = sal.iter().filter(|p| p.is_nan()).count();
                if malos > 0 || filas_mal > 0 {
                    fallas.push(format!("{prec:?} {nv} {patron}: {malos} valores fuera de [0, 1], {filas_mal} filas que suman > 1"));
                }
                if nan > 0 {
                    eprintln!("{prec:?} {nv} {patron}: {nan}/{} NaN en la salida", sal.len());
                }
            }
        }
    }
    assert!(fallas.is_empty(), "{} fallas:\n{}", fallas.len(), fallas.join("\n"));
}
