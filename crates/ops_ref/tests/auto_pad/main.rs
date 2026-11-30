//! `auto_pad` (SAME_UPPER, SAME_LOWER, VALID, NOTSET) de Conv, MaxPool y AveragePool contra ONNX Runtime 1.31.
//! Los casos los genera `herramientas/casos_autopad.py` (ORT no admite dilatación con SAME, por eso no hay casos así).
use ir::{AtribConv, AtribPool, AutoPad, Nodo, Op};
use nucleo::Tensor;
use ops_ref::Registro;

pub struct Caso {
    pub op: &'static str,
    pub auto: &'static str,
    pub k: [usize; 2],
    pub s: [usize; 2],
    pub d: [usize; 2],
    pub cip: i32,
    pub xf: [usize; 3],
    pub x: &'static [f32],
    pub wf: &'static [usize],
    pub w: &'static [f32],
    pub yf: &'static [usize],
    pub y: &'static [f32],
}

mod casos;

fn auto(a: &str) -> AutoPad {
    match a {
        "SAME_UPPER" => AutoPad::MismoSuperior,
        "SAME_LOWER" => AutoPad::MismoInferior,
        "VALID" => AutoPad::Valido,
        _ => AutoPad::NoUsado,
    }
}

#[test]
fn auto_pad_igual_a_ort() {
    let casos = casos::casos();
    assert!(casos.len() > 60);
    for (n, c) in casos.iter().enumerate() {
        let pads = if c.auto == "NOTSET" { Some(vec![1, 0, 0, 1]) } else { None };
        let (op, ents): (Op, Vec<Tensor>) = {
            let x = Tensor::desde_f32(&[1, c.xf[0], c.xf[1], c.xf[2]], c.x).unwrap();
            match c.op {
                "Conv" => {
                    let a = AtribConv { auto_pad: auto(c.auto), dilaciones: Some(c.d.to_vec()), grupo: 1, kernel: Some(c.k.to_vec()), pads, strides: Some(c.s.to_vec()), output_padding: None };
                    (Op::Conv(a), vec![x, Tensor::desde_f32(c.wf, c.w).unwrap()])
                }
                otro => {
                    let a = AtribPool { auto_pad: auto(c.auto), ceil_mode: false, count_include_pad: c.cip == 1, dilaciones: None, kernel: c.k.to_vec(), pads, strides: Some(c.s.to_vec()) };
                    (if otro == "MaxPool" { Op::MaxPool(a) } else { Op::AveragePool(a) }, vec![x])
                }
            }
        };
        let nodo = Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op, entradas: vec![], salidas: vec![] };
        let refs: Vec<Option<&Tensor>> = ents.iter().map(Some).collect();
        let o = Registro::referencia().crear(&nodo).unwrap().ejecutar(&refs).unwrap();
        let desc = format!("caso {n}: {} {} k{:?} s{:?} x{:?} cip{}", c.op, c.auto, c.k, c.s, c.xf, c.cip);
        let mut forma = vec![1];
        forma.extend(c.yf);
        assert_eq!(o[0].forma(), forma.as_slice(), "{desc}");
        for (i, (a, b)) in o[0].f32s().iter().zip(c.y).enumerate() {
            assert!((a - b).abs() <= 1e-5, "{desc}: elemento {i}: {a} contra {b}");
        }
    }
}
