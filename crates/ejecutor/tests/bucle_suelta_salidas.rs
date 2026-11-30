//! el bucle del ejecutor suelta las salidas que nadie lee sin recorrer el grafo, y conserva las que sí se leen.
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use comun::*;
use nucleo::Tensor;
use nucleo::presupuesto::Limites;
use onnx::proto::*;

fn modelo_split(x: &Tensor, leer_b: bool) -> Vec<u8> {
    let mut nodos = vec![
        nodo("Split", &["x"], &["a", "b"], vec![ai("axis", 0)]),
        nodo("Add", &["a", "a"], &["c"], vec![]),
        nodo("Concat", &["a", "c"], &["d"], vec![ai("axis", 0)]),
    ];
    if leer_b {
        nodos.push(nodo("Concat", &["d", "b"], &["e"], vec![ai("axis", 0)]));
    }
    let g = GraphProto {
        name: Some("g".into()),
        node: nodos,
        input: vec![info("x", Some(x))],
        output: vec![info(if leer_b { "e" } else { "d" }, None)],
        ..Default::default()
    };
    codificar(g, 14)
}

#[test]
fn la_salida_sin_lector_se_suelta_y_la_leida_se_conserva() {
    let n = 1usize << 20;
    let x = Tensor::desde_f32(&[n], &vec![1.0; n]).unwrap();
    // Una mitad en bytes: x = 2u; en el Split viven x + a + b = 4u. Si `b` se quedara viva, el Concat final llegaría a 5u.
    let u = 2 * n;
    for rapida in [false, true] {
        let p = compilar(&modelo_split(&x, false), rapida, 2).unwrap();
        let (sal, est) = p.correr_con(&[("x", x.clone())], None, &Limites::default()).unwrap();
        assert_eq!(sal[0].1.forma(), &[n], "rapida={rapida}");
        assert!(est.pico_bytes <= 4 * u, "rapida={rapida}: pico {} con tope {}", est.pico_bytes, 4 * u);
        let p = compilar(&modelo_split(&x, true), rapida, 2).unwrap();
        let (sal, _) = p.correr_con(&[("x", x.clone())], None, &Limites::default()).unwrap();
        assert_eq!(sal[0].1.forma(), &[n + n / 2], "rapida={rapida}");
        assert!(sal[0].1.f32s()[n..].iter().all(|&v| v == 1.0), "rapida={rapida}: `b` se soltó antes de leerse");
    }
}
