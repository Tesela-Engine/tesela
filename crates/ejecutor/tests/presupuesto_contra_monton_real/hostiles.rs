//! Modelos hostiles: cada uno arma lo que el presupuesto no contaba (la salida de un nodo antes de contarse, el
//! scratch de la Conv rápida, la reserva de búferes, la memoria de trabajo de la referencia) con lo contado por debajo
//! del tope de la prueba (64 MiB).
use nucleo::Tensor;
use onnx::proto::GraphProto;

use super::comun::*;

pub struct Hostil {
    pub nombre: String,
    pub bytes: Vec<u8>,
    pub ents: Vec<(String, Tensor)>,
    pub rapida: bool,
}

fn uno(nombre: &str, op: &str, opset: i64, ents: Vec<Ent>, n_sal: usize, atr: Vec<onnx::proto::AttributeProto>, rapida: bool) -> Hostil {
    let run = ents.iter().enumerate().filter_map(|(i, x)| if let Ent::Run(t) = x { Some((format!("e{i}"), t.clone())) } else { None }).collect();
    Hostil { nombre: nombre.into(), bytes: modelo(op, opset, &ents, n_sal, atr), ents: run, rapida }
}

/// Elementos de los casos de memoria de trabajo: con entradas y salidas de 16 B por elemento, lo contado queda en 48 MiB.
const N: usize = 3 << 20;

pub fn casos() -> Vec<Hostil> {
    use Ent::{Cte, Run};
    let mut v = Vec::new();
    // La salida de un nodo se reservaba entera antes de contarse: 256 MiB desde una forma de 8 bytes.
    v.push(uno("salida antes de contarse (ConstantOfShape)", "ConstantOfShape", 13, vec![Run(e(&[1], |_| 1 << 26))], 1, vec![], false));
    v.push(uno("salida antes de contarse (Expand)", "Expand", 13, vec![Run(fv(&[1], 0.5)), Run(e(&[1], |_| 1 << 26))], 1, vec![], false));
    // Scratch de la Conv rápida: la entrada y la salida pasan a NCHWc16 (16 canales de relleno por cada uno real).
    for (cin, cout, k, lado) in [(1usize, 1usize, 1usize, 2048usize), (3, 1, 3, 1536)] {
        let w = fv(&[cout, cin, k, k], 0.1);
        let pad = (k / 2) as i64;
        v.push(uno(
            &format!("scratch de la Conv rápida ({cin}->{cout}, {k}x{k}, {lado}^2)"),
            "Conv",
            13,
            vec![Run(f(&[1, cin, lado, lado])), Cte(w)],
            1,
            vec![ais("pads", &[pad, pad, pad, pad])],
            true,
        ));
    }
    // La reserva de búferes retiene lo que se suelta: 60 Slice de tamaños distintos (clases de 64 KiB) sobre 2^22 dejaban
    // 918 MiB de pico con 32 contados (y las listas por eje de la referencia, 16 B por elemento, sin contar). Sobre 2^20,
    // cada nodo cabe en el tope con sus listas contadas y lo que queda es la reserva: unos 210 MiB retenidos sin su tope.
    for s in [1usize << 22, 1 << 20] {
        let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
        let x = f(&[s]);
        g.input.push(info("x", Some(&x)));
        let mut prev = "x".to_string();
        for i in 0..60 {
            let fin = (s - (i + 1) * (1 << 14)) as i64;
            let (ini, fi, sal) = (format!("i{i}"), format!("f{i}"), format!("s{i}"));
            g.initializer.push(proto_de(&ini, &e(&[1], |_| 0)));
            g.initializer.push(proto_de(&fi, &e(&[1], |_| fin)));
            g.node.push(nodo("Slice", &[&prev, &ini, &fi], &[&sal], vec![]));
            prev = sal;
        }
        g.output = vec![info(&prev, None)];
        let nombre = format!("reserva de búferes (60 Slice sobre 2^{})", s.trailing_zeros());
        v.push(Hostil { nombre, bytes: codificar(g, 13), ents: vec![("x".into(), x)], rapida: false });
    }
    // Memoria de trabajo de la referencia: de 32 a 60 B por elemento fuera del presupuesto.
    let idx = |n: usize| e(&[n], move |i| ((i as u64).wrapping_mul(2654435761) % n as u64) as i64);
    v.push(uno("trabajo de Gather", "Gather", 13, vec![Run(f(&[N])), Run(idx(N))], 1, vec![], false));
    v.push(uno("trabajo de ScatterND", "ScatterND", 13, vec![Run(f(&[N])), Run(e(&[N / 2, 1], |i| (2 * i) as i64)), Run(f(&[N / 2]))], 1, vec![], false));
    v.push(uno("trabajo de NonZero", "NonZero", 13, vec![Run(fv(&[N], 1.0))], 1, vec![], false));
    v.push(uno("trabajo de CumSum", "CumSum", 14, vec![Run(f(&[N])), Cte(e(&[], |_| 0))], 1, vec![], false));
    v.push(uno("trabajo de TopK", "TopK", 11, vec![Run(f(&[N])), Cte(e(&[1], |_| N as i64))], 2, vec![], false));
    // la caché de B del MatMul rápido (`CacheB`) retiene un clon de cada B de ejecución que ve. Cada
    // B_i = x + c_i (4 MiB) muere tras su MatMul, pero el clon la deja viva. Dentro de la llamada sigue contada (su
    // búfer devuelve lo suyo al soltarse): la cota se cumple y la llamada se corta por presupuesto en el nodo 14 de 40,
    // con unos 12 MiB de necesidad real. Tras la llamada queda fuera del presupuesto.
    {
        let (k, n) = (1024usize, 1024usize);
        let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
        let x = f(&[k, n]);
        let a = f(&[1, k]);
        g.input.push(info("x", Some(&x)));
        g.input.push(info("a", Some(&a)));
        let mut acc = String::new();
        for i in 0..40 {
            let (c, b, y, s) = (format!("c{i}"), format!("b{i}"), format!("y{i}"), format!("s{i}"));
            g.initializer.push(proto_de(&c, &fv(&[1], i as f32 * 0.5)));
            g.node.push(nodo("Add", &["x", &c], &[&b], vec![]));
            g.node.push(nodo("MatMul", &["a", &b], &[&y], vec![]));
            if acc.is_empty() {
                acc = y;
            } else {
                g.node.push(nodo("Add", &[&acc, &y], &[&s], vec![]));
                acc = s;
            }
        }
        g.output = vec![info(&acc, None)];
        v.push(Hostil { nombre: "B de ejecución retenida por la caché del MatMul (40 x 4 MiB)".into(), bytes: codificar(g, 13), ents: vec![("x".into(), x), ("a".into(), a)], rapida: true });
    }
    v
}
