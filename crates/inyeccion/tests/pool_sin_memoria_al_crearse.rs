//! Inyección de fallos: el pool sin memoria al crearse y el `SinMemoria` del panel en el camino de MatMul.
use inyeccion::{Estado, correr_hijo};
use nucleo::Tensor;
use nucleo::presupuesto::Limites;
use onnx::Message as _;
use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
use onnx::proto::*;
use ops_ref::Registro;
use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[global_allocator]
static ASIGNADOR: inyeccion::Inyector = inyeccion::Inyector;

fn info_f(nombre: &str, forma: &[usize]) -> ValueInfoProto {
    let dim = forma.iter().map(|&d| Dimension { value: Some(Value::DimValue(d as i64)), ..Default::default() }).collect();
    ValueInfoProto {
        name: Some(nombre.into()),
        r#type: Some(TypeProto { value: Some(type_proto::Value::TensorType(type_proto::Tensor { elem_type: Some(1), shape: Some(TensorShapeProto { dim }) })), ..Default::default() }),
        ..Default::default()
    }
}

fn nodo(op: &str, ins: &[&str], out: &str) -> NodeProto {
    NodeProto { input: ins.iter().map(|s| s.to_string()).collect(), output: vec![out.into()], op_type: Some(op.into()), name: Some(out.into()), ..Default::default() }
}

/// MatMul A·B, con o sin un Mul por escalar detrás (MatMulEpi).
fn plan_matmul(fa: &[usize], fb: &[usize], epi: bool) -> ejecutor::Plan {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info_f("A", fa), info_f("B", fb)];
    g.node = vec![nodo("MatMul", &["A", "B"], "S")];
    if epi {
        g.initializer.push(TensorProto { dims: vec![], data_type: Some(1), name: Some("esc".into()), raw_data: Some(0.5f32.to_le_bytes().to_vec()), ..Default::default() });
        g.node.push(nodo("Mul", &["S", "esc"], "Y"));
    }
    g.output = vec![ValueInfoProto { name: Some(if epi { "Y" } else { "S" }.into()), ..Default::default() }];
    let m = ModelProto { ir_version: Some(8), opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }], graph: Some(g), ..Default::default() };
    let bytes = m.encode_to_vec();
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let mdl = onnx::cargar_bytes(&bytes, &lim).unwrap();
    ejecutor::Plan::desde_modelo_rapido(&mdl, &Registro::referencia(), 8).unwrap()
}

fn modelo_de(g: GraphProto) -> ejecutor::Plan {
    let m = ModelProto { ir_version: Some(8), opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }], graph: Some(g), ..Default::default() };
    let bytes = m.encode_to_vec();
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let mdl = onnx::cargar_bytes(&bytes, &lim).unwrap();
    ejecutor::Plan::desde_modelo_rapido(&mdl, &Registro::referencia(), 8).unwrap()
}

/// A·Bᵀ·escala: un MatMulEpi con la vista de B.
fn plan_vista(fa: &[usize], fb: &[usize]) -> ejecutor::Plan {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info_f("A", fa), info_f("B", fb)];
    g.initializer.push(TensorProto { dims: vec![], data_type: Some(1), name: Some("esc".into()), raw_data: Some(0.5f32.to_le_bytes().to_vec()), ..Default::default() });
    let perm = AttributeProto { name: Some("perm".into()), r#type: Some(7), ints: vec![1, 0], ..Default::default() };
    let mut t = nodo("Transpose", &["B"], "Bt");
    t.attribute = vec![perm];
    g.node = vec![t, nodo("MatMul", &["A", "Bt"], "S"), nodo("Mul", &["S", "esc"], "Y")];
    g.output = vec![ValueInfoProto { name: Some("Y".into()), ..Default::default() }];
    modelo_de(g)
}

fn plan_conv() -> ejecutor::Plan {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info_f("X", &[1, 1, 1, 4096]), info_f("W", &[4, 1, 1, 1024])];
    let mut c = nodo("Conv", &["X", "W"], "Y");
    c.attribute = vec![
        AttributeProto { name: Some("kernel_shape".into()), r#type: Some(7), ints: vec![1, 1024], ..Default::default() },
        AttributeProto { name: Some("strides".into()), r#type: Some(7), ints: vec![1, 1], ..Default::default() },
    ];
    g.node = vec![c];
    g.output = vec![ValueInfoProto { name: Some("Y".into()), ..Default::default() }];
    modelo_de(g)
}

/// Cuántos hilos entran a un `en_paralelo(4, ..)`: cada participante espera hasta ver dos o agotar 3 s.
fn hilos_en_paralelo() -> usize {
    let vistos: Mutex<HashSet<std::thread::ThreadId>> = Mutex::new(HashSet::new());
    let t0 = Instant::now();
    rutinas::pool::en_paralelo(4, &|| {
        vistos.lock().unwrap().insert(std::thread::current().id());
        while vistos.lock().unwrap().len() < 2 && t0.elapsed() < Duration::from_secs(3) {
            std::thread::yield_now();
        }
    });
    vistos.into_inner().unwrap().len()
}

#[test]
fn hijo() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let plan = inyeccion::Plan::de_entorno().unwrap_or(inyeccion::Plan { umbral: usize::MAX, ..Default::default() });
    let r: Result<String, String> = match esc.as_str() {
        // la primera región paralela del proceso, con la reserva de 8 KiB del pool sin memoria
        "pool" => {
            inyeccion::armar(&plan);
            let p = std::panic::catch_unwind(|| rutinas::pool::en_paralelo(4, &|| {}));
            let _ = inyeccion::desarmar();
            Ok(format!("panico={} hilos={}", p.is_err(), hilos_en_paralelo()))
        }
        // igual, por la API normal: la primera inferencia de un servicio
        "pool_plan" => {
            let (a, b) = (Tensor::desde_f32(&[64, 512], &vec![0.5; 64 * 512]).unwrap(), Tensor::desde_f32(&[512, 64], &vec![0.25; 512 * 64]).unwrap());
            let p = plan_matmul(&[64, 512], &[512, 64], false);
            let ents = vec![("A", a), ("B", b)];
            inyeccion::armar(&plan);
            let r1 = p.correr_con(&ents, None, &Limites::default());
            let _ = inyeccion::desarmar();
            let r2 = p.correr_con(&ents, None, &Limites::default());
            Ok(format!("primera={:?} segunda_ok={} hilos={}", r1.err().map(|e| e.to_string()), r2.is_ok(), hilos_en_paralelo()))
        }
        "matmul" | "matmul_epi" => {
            let (m, k, n) = (64usize, 1usize << 13, 100usize);
            let (a, b) = (Tensor::desde_f32(&[m, k], &vec![0.5; m * k]).unwrap(), Tensor::desde_f32(&[k, n], &vec![0.25; k * n]).unwrap());
            let p = plan_matmul(&[m, k], &[k, n], esc == "matmul_epi");
            rutinas::pool::en_paralelo(2, &|| {});
            let ents = vec![("A", a), ("B", b)];
            inyeccion::armar(&plan);
            p.correr_con(&ents, None, &Limites::default()).map(|s| format!("ok {}", s.0.len())).map_err(|e| e.to_string())
        }
        // MatMulEpi con vistas: su `is_err` cae a la secuencia original (Transpose + MatMul + Mul)
        "vista_epi" => {
            let (m, k, n) = (64usize, 1usize << 13, 64usize);
            let (a, b) = (Tensor::desde_f32(&[m, k], &vec![0.5; m * k]).unwrap(), Tensor::desde_f32(&[n, k], &vec![0.25; k * n]).unwrap());
            let p = plan_vista(&[m, k], &[n, k]);
            rutinas::pool::en_paralelo(2, &|| {});
            let ents = vec![("A", a), ("B", b)];
            inyeccion::armar(&plan);
            p.correr_con(&ents, None, &Limites::default()).map(|s| format!("ok {}", s.0.len())).map_err(|e| e.to_string())
        }
        // `ConvGemm`: `cols` de ow·k, con `vec!`
        "conv_gemm" => {
            let (x, w) = (Tensor::desde_f32(&[1, 1, 1, 4096], &vec![0.5; 4096]).unwrap(), Tensor::desde_f32(&[4, 1, 1, 1024], &vec![0.25; 4096]).unwrap());
            let p = plan_conv();
            rutinas::pool::en_paralelo(2, &|| {});
            let ents = vec![("X", x), ("W", w)];
            inyeccion::armar(&plan);
            p.correr_con(&ents, None, &Limites::default()).map(|s| format!("ok {}", s.0.len())).map_err(|e| e.to_string())
        }
        o => panic!("{o}"),
    };
    let cuenta = inyeccion::desarmar();
    inyeccion::informar(r, cuenta);
}

/// El pool no debe entrar en pánico por 8 KiB, y el proceso debe recuperar sus hilos cuando vuelva a haber memoria.
#[test]
fn pool_sin_memoria_no_deja_el_proceso_en_serie() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let vars = |u: &str| [("INY_UMBRAL", u.to_string()), ("INY_K", "1".to_string()), ("INY_REGISTRAR", "1".to_string())];
    let h = correr_hijo("hijo", "pool", &vars("4096"));
    eprintln!("pool: {:?} {:?} inyecciones {} sitio {:?}", h.estado, h.resultado, h.inyecciones.len(), h.inyecciones.first().map(|i| (i.tam, i.sitio())));
    let p = correr_hijo("hijo", "pool_plan", &vars("4096"));
    eprintln!("pool_plan: {:?} {:?} sitio {:?}", p.estado, p.resultado, p.inyecciones.first().map(|i| (i.tam, i.sitio())));
    let varios = |r: &str| r.rsplit("hilos=").next().and_then(|n| n.parse::<usize>().ok()).is_some_and(|n| n > 1);
    assert!(h.resultado.as_deref().is_some_and(|r| r.contains("panico=false") && varios(r)), "pool: {:?}", h.resultado);
    assert!(p.resultado.as_deref().is_some_and(|r| r.contains("primera=None") && varios(r)), "pool_plan: {:?}", p.resultado);
}

/// `SinMemoria` del panel en MatMul y en MatMulEpi (cuyo `is_err` cae a la secuencia original): limpio, sin pánico ni cuelgue.
#[test]
fn sin_memoria_del_panel_en_matmul() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let mut malos = Vec::new();
    for esc in ["matmul", "matmul_epi", "vista_epi"] {
        let (mut k, mut err, mut ok) = (1u64, 0, 0);
        while k <= 60 {
            let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", "65536".to_string()), ("INY_K", k.to_string()), ("INY_REGISTRAR", "1".to_string())]);
            if h.inyecciones.is_empty() {
                assert_eq!(h.estado, Estado::Limpio);
                break;
            }
            match (&h.estado, h.resultado.as_deref()) {
                (Estado::Limpio, Some(r)) if r.starts_with("ok") => ok += 1,
                (Estado::Limpio, Some(r)) if r.contains("emoria") => err += 1,
                _ => malos.push(format!("{esc} k={k}: {:?} {:?} en {:?}", h.estado, h.resultado, h.culpable().map(|i| i.sitio()))),
            }
            k += 1;
        }
        eprintln!("{esc}: {} reservas, {err} con error de memoria, {ok} con salida buena", k - 1);
        for sem in 1..=12u64 {
            let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", "65536".to_string()), ("INY_AZAR_PPM", "400000".to_string()), ("INY_SEMILLA", sem.to_string()), ("INY_REGISTRAR", "1".to_string())]);
            if h.estado != Estado::Limpio {
                malos.push(format!("{esc} sem={sem}: {:?} en {:?}", h.estado, h.culpable().map(|i| i.sitio())));
            }
        }
    }
    for m in &malos {
        eprintln!("MAL {m}");
    }
    assert!(malos.is_empty(), "{} sucios", malos.len());
}

/// `ConvGemm` (`cols`, `c`, `wt`) y el resto de lo que hay junto al panel contado: un `vec!` sin memoria aborta el proceso.
#[test]
fn conv_gemm_sin_memoria_no_aborta() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let mut malos = Vec::new();
    let mut k = 1u64;
    while k <= 12 {
        let h = correr_hijo("hijo", "conv_gemm", &[("INY_UMBRAL", "65536".to_string()), ("INY_K", k.to_string()), ("INY_REGISTRAR", "1".to_string())]);
        if h.inyecciones.is_empty() {
            break;
        }
        if h.estado != Estado::Limpio {
            malos.push(format!("k={k}: {:?} {} B en {:?}", h.estado, h.inyecciones.last().map(|i| i.tam).unwrap_or(0), h.culpable().map(|i| i.sitio())));
        }
        k += 1;
    }
    eprintln!("conv_gemm: {} reservas, {} sucias", k - 1, malos.len());
    for m in &malos {
        eprintln!("MAL {m}");
    }
    assert!(malos.is_empty(), "{} sucios", malos.len());
}
