//! Inyección de fallos: la SEGUNDA ejecución de ConvGemm y de GemmRapida(transB) con los mismos
//! pesos entra en `empaquetar_con_cache`, que traspone con un `vec!` infalible: sin memoria aborta el proceso.
use inyeccion::{Estado, correr_hijo};
use nucleo::Tensor;
use nucleo::presupuesto::Limites;
use onnx::Message as _;
use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
use onnx::proto::*;
use ops_ref::Registro;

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

fn ini(nombre: &str, forma: &[usize], v: f32) -> TensorProto {
    let n: usize = forma.iter().product();
    let raw: Vec<u8> = (0..n).flat_map(|i| (v + (i % 7) as f32 * 0.01).to_le_bytes()).collect();
    TensorProto { dims: forma.iter().map(|&d| d as i64).collect(), data_type: Some(1), name: Some(nombre.into()), raw_data: Some(raw), ..Default::default() }
}

fn nodo(op: &str, ins: &[&str], out: &str) -> NodeProto {
    NodeProto { input: ins.iter().map(|s| s.to_string()).collect(), output: vec![out.into()], op_type: Some(op.into()), name: Some(out.into()), ..Default::default() }
}

fn modelo_de(g: GraphProto) -> ejecutor::Plan {
    let m = ModelProto { ir_version: Some(8), opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }], graph: Some(g), ..Default::default() };
    let bytes = m.encode_to_vec();
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let mdl = onnx::cargar_bytes(&bytes, &lim).unwrap();
    ejecutor::Plan::desde_modelo_rapido(&mdl, &Registro::referencia(), 8).unwrap()
}

/// Conv de altura 1 con W [16, 1, 1, 1024] como inicializador: k·m = 16384 (= MIN_B_EMPAQUETADA), ConvGemm.
fn plan_conv() -> ejecutor::Plan {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info_f("X", &[1, 1, 1, 4096])];
    g.initializer.push(ini("W", &[16, 1, 1, 1024], 0.25));
    let mut c = nodo("Conv", &["X", "W"], "Y");
    c.attribute = vec![
        AttributeProto { name: Some("kernel_shape".into()), r#type: Some(7), ints: vec![1, 1024], ..Default::default() },
        AttributeProto { name: Some("strides".into()), r#type: Some(7), ints: vec![1, 1], ..Default::default() },
    ];
    g.node = vec![c];
    g.output = vec![ValueInfoProto { name: Some("Y".into()), ..Default::default() }];
    modelo_de(g)
}

/// Gemm A[64,1024] · B[64,1024]ᵀ (transB = 1): GemmRapida con tb. B inicializador o entrada (la misma `Tensor` dos veces).
fn plan_gemm(b_entrada: bool) -> ejecutor::Plan {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info_f("A", &[64, 1024])];
    if b_entrada {
        g.input.push(info_f("B", &[64, 1024]));
    } else {
        g.initializer.push(ini("B", &[64, 1024], 0.5));
    }
    let mut n = nodo("Gemm", &["A", "B"], "Y");
    n.attribute = vec![AttributeProto { name: Some("transB".into()), r#type: Some(2), i: Some(1), ..Default::default() }];
    g.node = vec![n];
    g.output = vec![ValueInfoProto { name: Some("Y".into()), ..Default::default() }];
    modelo_de(g)
}

#[test]
fn hijo() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let plan = inyeccion::Plan::de_entorno().unwrap_or(inyeccion::Plan { umbral: usize::MAX, ..Default::default() });
    let (p, ents) = match esc.as_str() {
        "conv2" => (plan_conv(), vec![("X", Tensor::desde_f32(&[1, 1, 1, 4096], &vec![0.5; 4096]).unwrap())]),
        "gemm2" => (plan_gemm(false), vec![("A", Tensor::desde_f32(&[64, 1024], &vec![0.5; 64 * 1024]).unwrap())]),
        "gemm2e" => (plan_gemm(true), vec![("A", Tensor::desde_f32(&[64, 1024], &vec![0.5; 64 * 1024]).unwrap()), ("B", Tensor::desde_f32(&[64, 1024], &vec![0.25; 64 * 1024]).unwrap())]),
        o => panic!("{o}"),
    };
    rutinas::pool::en_paralelo(2, &|| {});
    // primera ejecución sin inyectar: marca los pesos como vistos
    let r0 = p.correr_con(&ents, None, &Limites::default());
    let primera_ok = r0.is_ok();
    drop(r0);
    inyeccion::armar(&plan);
    let r = p.correr_con(&ents, None, &Limites::default()).map(|s| format!("primera_ok={primera_ok} ok {}", s.0.len())).map_err(|e| e.to_string());
    let cuenta = inyeccion::desarmar();
    inyeccion::informar(r, cuenta);
}

/// Tras un pánico de `Buf64` dentro de `empaquetar_con_cache` (k = 3 de conv2) el `Mutex` de la caché queda envenenado:
/// desde entonces ConvGemm no empaqueta nunca más y traspone W en cada llamada (una reserva de >= 64 KiB más por llamada).
#[test]
fn hijo_veneno() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let p = plan_conv();
    let ents = vec![("X", Tensor::desde_f32(&[1, 1, 1, 4096], &vec![0.5; 4096]).unwrap())];
    rutinas::pool::en_paralelo(2, &|| {});
    drop(p.correr_con(&ents, None, &Limites::default()));
    let fallar = esc == "veneno";
    inyeccion::armar(&inyeccion::Plan { umbral: 65536, k: if fallar { 3 } else { 1 << 40 }, ..Default::default() });
    let r2 = p.correr_con(&ents, None, &Limites::default()).is_ok();
    let _ = inyeccion::desarmar();
    for _ in 0..3 {
        drop(p.correr_con(&ents, None, &Limites::default()));
    }
    inyeccion::armar(&inyeccion::Plan { umbral: 65536, k: 1 << 40, ..Default::default() });
    let r = p.correr_con(&ents, None, &Limites::default()).is_ok();
    let c = inyeccion::desarmar();
    inyeccion::informar(Ok(format!("segunda_ok={r2} ultima_ok={r} contadas_en_la_ultima={}", c.contados)), c);
}

#[test]
fn cache_envenenada_no_vuelve_a_empaquetar() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let contadas = |esc: &str| {
        let h = correr_hijo("hijo_veneno", esc, &[]);
        assert_eq!(h.estado, Estado::Limpio, "{esc}: {:?} {:?}", h.estado, h.resultado);
        let r = format!("{:?}", h.resultado);
        assert!(r.contains("ultima_ok=true"), "{esc}: {r}");
        let n: u64 = r.split("contadas_en_la_ultima=").nth(1).and_then(|t| t.split(|c: char| !c.is_ascii_digit()).next()).and_then(|t| t.parse().ok()).expect(&r);
        n
    };
    // con la reserva de la 2.a llamada fallando (k = 3), la caché sigue sana y la última llamada reserva lo mismo que sin fallo
    assert_eq!(contadas("veneno"), contadas("limpio"));
}

#[test]
fn segunda_ejecucion_sin_memoria_no_aborta() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let mut malos = Vec::new();
    for esc in ["conv2", "gemm2", "gemm2e"] {
        let mut k = 1u64;
        while k <= 12 {
            let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", "65536".to_string()), ("INY_K", k.to_string()), ("INY_REGISTRAR", "1".to_string())]);
            eprintln!("{esc} k={k}: {:?} {:?} {} B en {:?}", h.estado, h.resultado, h.inyecciones.last().map(|i| i.tam).unwrap_or(0), h.culpable().map(|i| i.sitio()));
            if h.inyecciones.is_empty() {
                break;
            }
            if h.estado != Estado::Limpio {
                malos.push(format!("{esc} k={k}: {:?}", h.estado));
            }
            k += 1;
        }
    }
    assert!(malos.is_empty(), "sucios: {malos:?}");
}
