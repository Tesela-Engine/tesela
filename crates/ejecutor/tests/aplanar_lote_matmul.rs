//! con B 2D el lote de A se aplana en un solo producto; las filas dan los mismos bits que con A ya aplanada.
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use comun::*;
use nucleo::Tensor;
use onnx::proto::*;

#[global_allocator]
static CONTADOR: Contador = Contador;

fn modelo(forma_a: &[usize], k: usize, n: usize) -> (Vec<u8>, Tensor) {
    let a = f(forma_a);
    let b = f(&[k, n]);
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.node.push(nodo("MatMul", &["a", "b"], &["c"], vec![]));
    g.input.push(info("a", Some(&a)));
    g.initializer.push(proto_de("b", &b));
    g.output = vec![info("c", None)];
    (codificar(g, 13), a)
}

#[test]
fn el_lote_aplanado_da_los_bits_del_lote_separado() {
    for &(lote, m, k, n) in &[(5usize, 7usize, 64usize, 48usize), (3, 1, 33, 17), (64, 64, 180, 180), (2, 5, 96, 130)] {
        for hilos in [1usize, 3, 8] {
            for rapida in [true] {
                let (b3, a3) = modelo(&[lote, m, k], k, n);
                let (b2, _) = modelo(&[1, lote * m, k], k, n);
                let a2 = Tensor::desde_f32(&[1, lote * m, k], a3.f32s()).unwrap();
                let r3 = compilar(&b3, rapida, hilos).unwrap().correr(&[("a", a3)], None).unwrap().0;
                let r2 = compilar(&b2, rapida, hilos).unwrap().correr(&[("a", a2)], None).unwrap().0;
                let bits = |t: &Tensor| t.f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&r3[0].1), bits(&r2[0].1), "lote {lote} m {m} k {k} n {n} hilos {hilos}");
                assert_eq!(r3[0].1.forma(), &[lote, m, n]);
            }
        }
    }
}
