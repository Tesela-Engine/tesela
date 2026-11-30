//! Oráculo en doble precisión: las mismas operaciones de `ops_ref` compiladas con f64 de punta a punta (sin redondear
//! a f32 entre operaciones). El código se genera en `build.rs` desde `ops_ref`, así que no puede divergir de la
//! referencia. Sirve de vara para medir quién se desvía (ORT, OpenVINO, las rutinas rápidas, bf16, INT8).
#![forbid(unsafe_code)]

/// Los tipos del registro son los de `ops_ref`: un único `Registro`, otro juego de operaciones.
pub(crate) mod registro {
    pub use ops_ref::{Operacion, Registro};
}

include!(concat!(env!("OUT_DIR"), "/generado.rs"));

/// Registro con todas las operaciones en f64.
/// Gancho de ampliación de cuerpos de Loop/If (ops_ref lo usa en la ruta rápida; aquí no hace nada).
pub(crate) fn hook_cuerpos(_: &mut ops_ref::Registro) {}

/// Sin fusión de cuerpos en el oráculo.
pub(crate) fn fusion_cuerpo() -> Option<ops_ref::FusionCuerpo> {
    None
}

pub fn registro_f64() -> ops_ref::Registro {
    let mut r = ops_ref::Registro::vacio();
    elementales::registrar(&mut r);
    conv::registrar(&mut r);
    pool::registrar(&mut r);
    reduccion::registrar(&mut r);
    matmul::registrar(&mut r);
    forma::registrar(&mut r);
    resize::registrar(&mut r);
    general::registrar(&mut r);
    general_forma::registrar(&mut r);
    general_red::registrar(&mut r);
    general_esp::registrar(&mut r);
    control::registrar(&mut r);
    r
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{Nodo, Op};
    use nucleo::{DType, Tensor};

    fn nodo(op: Op) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op, entradas: vec![], salidas: vec![] }
    }

    #[test]
    fn f64_concuerda_con_f32_y_conserva_la_precision() {
        let xs: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.173).collect();
        let x32 = Tensor::desde_f32(&[2, 12], &xs).unwrap();
        let x64 = x32.a_f64().unwrap();
        assert_eq!(x64.dtype(), DType::F64);
        let (r32, r64) = (ops_ref::Registro::referencia(), registro_f64());
        for op in [Op::Erf, Op::Sigmoid, Op::Relu] {
            let a = r32.crear(&nodo(op.clone())).unwrap().ejecutar(&[Some(&x32)]).unwrap();
            let b = r64.crear(&nodo(op)).unwrap().ejecutar(&[Some(&x64)]).unwrap();
            assert_eq!(b[0].dtype(), DType::F64);
            for (u, v) in a[0].f32s().iter().zip(b[0].f64s()) {
                assert!((*u as f64 - v).abs() < 1e-6, "{u} vs {v}");
            }
        }
        // El f64 no redondea a f32: sigmoid(0.3) exacto a 1e-15
        let y = r64.crear(&nodo(Op::Sigmoid)).unwrap().ejecutar(&[Some(&Tensor::desde_f64(&[1], &[0.3]).unwrap())]).unwrap();
        assert!((y[0].f64s()[0] - 1.0 / (1.0 + (-0.3f64).exp())).abs() < 1e-15);
    }
}
