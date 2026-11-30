//! INT8 del rec: contrato del archivo lateral y de los respaldos a f32, con el modelo real (si está en
//! `TESELA_MODELOS` o en la ruta de Legere; si no, se saltan). El lateral de la prueba se genera aquí con pesos al más
//! cercano (la herramienta real de cuantización usa GPTQ); lo que se prueba es el cableado.
use std::collections::HashMap;

use ir::{Grafo, Op};
use rapido::lateral::{Capa8, Lateral, sha256_de};

fn modelo() -> Option<Vec<u8>> {
    let base = entorno::carpeta_modelos().to_string_lossy().into_owned();
    std::fs::read(std::path::Path::new(&base).join("latin_PP-OCRv5_rec_mobile.onnx")).ok()
}

/// Lateral con pesos al más cercano para toda 1x1 y MatMul con peso del grafo.
fn lateral_de(bytes: &[u8]) -> Lateral {
    let m = onnx::cargar_bytes(bytes, &onnx::Limites::default()).unwrap();
    let g = Grafo::desde_onnx(&m).unwrap();
    let mut capas = HashMap::new();
    for n in &g.nodos {
        let (wid, trasp) = match &n.op {
            Op::Conv(_) => (n.entradas[1].unwrap(), false),
            Op::MatMul => (n.entradas[1].unwrap(), true),
            _ => continue,
        };
        let Some(t) = g.constantes.get(&wid) else { continue };
        let f = t.forma().to_vec();
        let (cout, cin) = match (trasp, f.len()) {
            (false, 4) if f[2] == 1 && f[3] == 1 => (f[0], f[1]),
            (true, 2) => (f[1], f[0]),
            _ => continue,
        };
        if matches!(&n.op, Op::Conv(a) if a.grupo.max(1) != 1) {
            continue;
        }
        let w = t.exigir_f32().unwrap();
        let at = |o: usize, i: usize| if trasp { w[i * cout + o] } else { w[o * cin + i] };
        let (mut q, mut esc) = (vec![0i8; cout * cin], vec![0f32; cout]);
        for o in 0..cout {
            let amax = (0..cin).map(|i| at(o, i).abs()).fold(1e-12f32, f32::max);
            esc[o] = amax / 127.0;
            for i in 0..cin {
                q[o * cin + i] = (at(o, i) / esc[o]).round().clamp(-127.0, 127.0) as i8;
            }
        }
        capas.insert(g.valores[wid].nombre.clone(), Capa8 { cout, cin, esc, q });
    }
    Lateral { capas }
}

fn entrada(w: usize) -> Vec<f32> {
    let mut s = 0x9e37_79b9u32;
    (0..3 * 48 * w).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 }).collect()
}

fn corre(plan: &rapido::Plan, w: usize) -> Vec<f32> {
    let mut tr = rapido::Trabajador::nuevo(plan);
    plan.correr(&mut tr, &entrada(w), w).unwrap().to_vec()
}

#[test]
fn int8_con_lateral_valido() {
    let Some(b) = modelo() else { return };
    if !rutinas::hay_vnni() {
        eprintln!("sin AVX512-VNNI: omitida");
        return;
    }
    let lat = lateral_de(&b);
    assert!(lat.capas.len() >= 28, "capas del lateral: {}", lat.capas.len());
    let (plan, info) = rapido::compilar_int8(&b, Some(&lat.a_bytes(&sha256_de(&b)))).unwrap();
    assert_eq!(info.motivo, None);
    assert_eq!(info.capas_int8, info.capas_lateral, "{info:?}");
    let (y8, y32) = (corre(&plan, 100), corre(&rapido::compilar(&b).unwrap(), 100));
    assert_eq!(y8.len(), y32.len());
    assert!(y8.iter().all(|v| v.is_finite()));
    assert!(y8.iter().zip(&y32).any(|(a, b)| a != b), "INT8 no cambió nada: no se usó");
    let v = plan.clases();
    for fila in y8.chunks(v) {
        assert!((fila.iter().sum::<f32>() - 1.0).abs() < 1e-3);
    }
    // determinismo
    assert_eq!(y8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), corre(&plan, 100).iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn respaldo_a_f32_sin_error() {
    let Some(b) = modelo() else { return };
    let ref32 = corre(&rapido::compilar(&b).unwrap(), 80);
    let iguales = |plan: &rapido::Plan| ref32.iter().map(|v| v.to_bits()).eq(corre(plan, 80).iter().map(|v| v.to_bits()));
    // sin archivo
    let (p, info) = rapido::compilar_int8(&b, None).unwrap();
    assert!(info.motivo.is_some() && info.capas_int8 == 0);
    assert!(iguales(&p));
    if !rutinas::hay_vnni() {
        return;
    }
    let lat = lateral_de(&b);
    // sha256 de otro modelo
    let (p, info) = rapido::compilar_int8(&b, Some(&lat.a_bytes(&sha256_de(b"otro modelo")))).unwrap();
    assert!(info.motivo.as_deref().unwrap_or("").contains("sha256"), "{info:?}");
    assert!(iguales(&p));
    // archivo basura / truncado
    let bueno = lat.a_bytes(&sha256_de(&b));
    for malo in [vec![1u8, 2, 3], bueno[..bueno.len() / 2].to_vec(), Vec::new()] {
        let (p, info) = rapido::compilar_int8(&b, Some(&malo)).unwrap();
        assert!(info.motivo.is_some() && info.capas_int8 == 0);
        assert!(iguales(&p));
    }
    // lateral con nombres que no existen en el modelo: nada pasa a INT8
    let mut ajeno = lat.clone();
    ajeno.capas = ajeno.capas.into_iter().map(|(k, v)| (format!("x_{k}"), v)).collect();
    let (p, info) = rapido::compilar_int8(&b, Some(&ajeno.a_bytes(&sha256_de(&b)))).unwrap();
    assert_eq!(info.capas_int8, 0);
    assert!(iguales(&p));
}
