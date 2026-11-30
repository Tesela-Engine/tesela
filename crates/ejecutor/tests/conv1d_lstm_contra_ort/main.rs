//! Conv de una dimensión (reescrita a 2D) y LSTM contra ONNX Runtime 1.31, por la referencia y por la ruta rápida.
//! Los casos son sintéticos y los genera `herramientas/casos_conv1d_lstm.py`.
use ejecutor::Plan;
use nucleo::Tensor;
use onnx::{Limites, cargar_bytes};
use ops_ref::Registro;

pub struct Caso {
    pub nombre: &'static str,
    pub modelo: &'static [u8],
    /// (nombre, forma, 'I' entero / 'F' real, datos)
    pub entradas: Vec<(&'static str, Vec<usize>, char, &'static [f64])>,
    pub salidas: Vec<(Vec<usize>, &'static [f64])>,
}

mod casos;

fn tensor(forma: &[usize], tipo: char, datos: &[f64]) -> Tensor {
    if tipo == 'I' {
        let v: Vec<i64> = datos.iter().map(|&x| x as i64).collect();
        Tensor::desde_i64(forma, &v).unwrap()
    } else {
        let v: Vec<f32> = datos.iter().map(|&x| x as f32).collect();
        Tensor::desde_f32(forma, &v).unwrap()
    }
}

fn verificar(c: &Caso, plan: &Plan, via: &str) {
    let ent: Vec<(&str, Tensor)> = c.entradas.iter().map(|(n, f, t, d)| (*n, tensor(f, *t, d))).collect();
    let (sal, _) = plan.correr(&ent, None).unwrap_or_else(|e| panic!("{} ({via}): {e}", c.nombre));
    assert_eq!(sal.len(), c.salidas.len(), "{} ({via}): número de salidas", c.nombre);
    for (k, ((_, t), (forma, esp))) in sal.iter().zip(&c.salidas).enumerate() {
        assert_eq!(t.forma(), forma.as_slice(), "{} ({via}): forma de la salida {k}", c.nombre);
        for (i, (a, b)) in t.f32s().iter().zip(*esp).enumerate() {
            assert!((*a as f64 - b).abs() <= 1e-5, "{} ({via}): salida {k}, elemento {i}: {a} contra {b}", c.nombre);
        }
    }
}

#[test]
fn conv1d_y_lstm_igual_a_ort() {
    let casos = casos::casos();
    assert!(casos.len() >= 15);
    let reg = Registro::referencia();
    for c in &casos {
        let m = cargar_bytes(c.modelo, &Limites::default()).unwrap();
        verificar(c, &Plan::desde_modelo(&m, &reg).unwrap(), "referencia");
        verificar(c, &Plan::desde_modelo_rapido(&m, &reg, 1).unwrap(), "rápida 1 hilo");
        verificar(c, &Plan::desde_modelo_rapido(&m, &reg, 4).unwrap(), "rápida 4 hilos");
    }
}
