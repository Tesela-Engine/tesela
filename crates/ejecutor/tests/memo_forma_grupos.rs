//! Pruebas de memo_forma por GRUPOS: lo calculado al compilar y lo retenido siguen acotados con un
//! modelo hostil de anclas encadenadas, y los grupos de varias anclas dan lo mismo con la memoria encendida y apagada.
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use comun::*;
use ejecutor::Plan;
use nucleo::Tensor;
use onnx::proto::*;

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());

fn serie() -> MutexGuard<'static, ()> {
    SERIE.lock().unwrap_or_else(|e| e.into_inner())
}

fn din(nombre: &str, rango: usize) -> ValueInfoProto {
    use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
    let dim = (0..rango).map(|k| Dimension { value: Some(Value::DimParam(format!("{nombre}_{k}"))), ..Default::default() }).collect();
    ValueInfoProto {
        name: Some(nombre.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor { elem_type: Some(1), shape: Some(TensorShapeProto { dim }) })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn compilar_memo(bytes: &[u8], memo: bool) -> Plan {
    // SAFETY: las pruebas van en serie (SERIE) y nadie más lee el entorno a la vez.
    unsafe {
        if memo {
            std::env::remove_var("TESELA_SIN_MEMO_FORMA");
        } else {
            std::env::set_var("TESELA_SIN_MEMO_FORMA", "1");
        }
    }
    let p = compilar(bytes, true, 1);
    unsafe { std::env::remove_var("TESELA_SIN_MEMO_FORMA") };
    p.unwrap()
}

/// `m` etapas: u_i = Relu(u_{i-1}); s_i = Shape(u_i); acc_i = acc_{i-1} + s_i. El conjunto de anclas de acc_i crece con i:
/// pasado MAX_ANCLAS el nodo deja de ser de forma (corre siempre) y el plan no guarda ni anota más que lo acotado.
fn anclas_encadenadas(m: usize) -> Vec<u8> {
    let mut nodos = vec![nodo("Relu", &["x"], &["u0"], vec![]), nodo("Shape", &["u0"], &["acc0"], vec![])];
    for i in 1..m {
        let (up, u, s, a, ap) = (format!("u{}", i - 1), format!("u{i}"), format!("s{i}"), format!("acc{i}"), format!("acc{}", i - 1));
        nodos.push(nodo("Relu", &[&up], &[&u], vec![]));
        nodos.push(nodo("Shape", &[&u], &[&s], vec![]));
        nodos.push(nodo("Add", &[&ap, &s], &[&a], vec![]));
    }
    let ult = format!("acc{}", m - 1);
    codificar(
        GraphProto { name: Some("g".into()), node: nodos, input: vec![din("x", 2)], output: vec![info(&ult, None)], ..Default::default() },
        14,
    )
}

#[test]
fn b1_anclas_encadenadas_acotadas() {
    let _g = serie();
    for m in [200usize, 3000] {
        let b = anclas_encadenadas(m);
        let t0 = Instant::now();
        let on = compilar_memo(&b, true);
        let t_on = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let off = compilar_memo(&b, false);
        let t_off = t0.elapsed().as_secs_f64();
        println!("B1 m={m} compilar con memo {t_on:.3} s, sin memo {t_off:.3} s");
        assert!(t_on < 3.0 * t_off + 1.0 * f64::from(entorno::saneado::HOLGURA_RELOJ), "la memo domina la compilación: {t_on:.3} contra {t_off:.3}");
        let x = fv(&[8, 4], 1.0);
        let (a, _) = on.correr(&[("x", x.clone())], None).unwrap();
        let (c, _) = off.correr(&[("x", x)], None).unwrap();
        assert_eq!(a[0].1.forma(), c[0].1.forma());
        assert_eq!(a[0].1.i64s(), c[0].1.i64s());
        assert_eq!(a[0].1.i64s(), &[8 * m as i64, 4 * m as i64]);
    }
}

/// Lo vivo tras varias llamadas con formas distintas no crece con el número de formas vistas.
#[test]
fn b2_retenido_con_muchas_formas_distintas_acotado() {
    let _g = serie();
    let b = anclas_encadenadas(60);
    let on = compilar_memo(&b, true);
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
    let base = VIVOS.load(Relaxed);
    for n in 1..200usize {
        let (s, _) = on.correr(&[("x", fv(&[n, 4], 1.0))], None).unwrap();
        drop(s);
    }
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
    let ret = VIVOS.load(Relaxed).saturating_sub(base);
    println!("B2 retenido tras 199 formas: {ret} B");
    assert!(ret < 1 << 20, "retenido {ret} B");
}
