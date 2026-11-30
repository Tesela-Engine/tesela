//! Inyección de fallos: cada reserva de `atencion_teselas` (y del nodo por el ejecutor) falla, una
//! por una, en un hijo; el hijo debe terminar limpio con un error de memoria o con la salida buena.
use ejecutor::Plan;
use inyeccion::{Estado, correr_hijo};
use nucleo::Tensor;
use onnx::Message as _;
use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
use onnx::proto::*;
use ops_ref::Registro;
use rutinas::atencion::{GeomAtencion, atencion_teselas};

#[global_allocator]
static ASIGNADOR: inyeccion::Inyector = inyeccion::Inyector;

struct Caso {
    m: usize,
    n: usize,
    dh: usize,
    dv: usize,
    l: usize,
    filas: usize,
    compartida: bool,
}

fn caso(esc: &str) -> Caso {
    let c = |m, n, dh, dv, l, filas, compartida| Caso { m, n, dh, dv, l, filas, compartida };
    match esc {
        // la ruta nueva
        "emp" => c(300, 512, 64, 64, 6, 64, false),
        // la forma de whisper: S de 54 MiB, por teselas también en el plan
        "real" => c(1500, 1500, 64, 64, 6, 64, false),
        // S >= 16 MiB y empaque > 64 MiB: ruta vieja por tesela, también en el plan
        "grande2" => c(2100, 2048, 4097, 4096, 1, 88, false),
        // lote grande: el vector de OnceLock pasa de 64 KiB
        "lote" => c(9, 480, 2, 2, 1024, 64, true),
        // más de 64 MiB: la ruta vieja por tesela
        "grande" => c(130, 2048, 4097, 4096, 1, 64, false),
        // una sola tarea: no empaqueta
        "una_tarea" => c(32, 1500, 64, 64, 1, 64, false),
        otro => panic!("{otro}"),
    }
}

fn datos(n: usize, sem: u32) -> Vec<f32> {
    let mut x = sem;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / 16777216.0) - 0.5
        })
        .collect()
}

fn info(nombre: &str) -> ValueInfoProto {
    ValueInfoProto { name: Some(nombre.into()), ..Default::default() }
}

fn info_f(nombre: &str, forma: &[usize]) -> ValueInfoProto {
    let dim = forma.iter().map(|&d| Dimension { value: Some(Value::DimValue(d as i64)), ..Default::default() }).collect();
    ValueInfoProto {
        name: Some(nombre.into()),
        r#type: Some(TypeProto { value: Some(type_proto::Value::TensorType(type_proto::Tensor { elem_type: Some(1), shape: Some(TensorShapeProto { dim }) })), ..Default::default() }),
        ..Default::default()
    }
}

fn nodo(op: &str, ins: &[&str], out: &str, atr: Vec<AttributeProto>) -> NodeProto {
    NodeProto { input: ins.iter().map(|s| s.to_string()).collect(), output: vec![out.into()], op_type: Some(op.into()), name: Some(out.into()), attribute: atr, ..Default::default() }
}

fn plan_atencion(fq: &[usize], fk: &[usize], fv: &[usize]) -> Plan {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info_f("Q", fq), info_f("K", fk), info_f("V", fv)];
    g.initializer.push(TensorProto { dims: vec![], data_type: Some(1), name: Some("esc".into()), raw_data: Some(0.125f32.to_le_bytes().to_vec()), ..Default::default() });
    let perm = AttributeProto { name: Some("perm".into()), r#type: Some(7), ints: (0..fk.len() as i64 - 2).chain([fk.len() as i64 - 1, fk.len() as i64 - 2]).collect(), ..Default::default() };
    let eje = AttributeProto { name: Some("axis".into()), r#type: Some(2), i: Some(-1), ..Default::default() };
    g.node = vec![
        nodo("Transpose", &["K"], "Kt", vec![perm]),
        nodo("MatMul", &["Q", "Kt"], "S0", vec![]),
        nodo("Mul", &["S0", "esc"], "S1", vec![]),
        nodo("Softmax", &["S1"], "P", vec![eje]),
        nodo("MatMul", &["P", "V"], "Y", vec![]),
    ];
    g.output = vec![info("Y")];
    let m = ModelProto { ir_version: Some(8), opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }], graph: Some(g), ..Default::default() };
    let bytes = m.encode_to_vec();
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let mdl = onnx::cargar_bytes(&bytes, &lim).unwrap();
    Plan::desde_modelo_rapido(&mdl, &Registro::referencia(), 8).unwrap()
}

/// El hijo: prepara desarmado, arma el plan del entorno, corre e informa.
#[test]
fn hijo() {
    let Some(esc) = inyeccion::escenario_hijo() else { return };
    let (nombre, por_plan) = match esc.strip_prefix("plan_") {
        Some(n) => (n.to_string(), true),
        None => (esc.clone(), false),
    };
    let c = caso(&nombre);
    let (nk, nv) = if c.compartida { (c.n * c.dh, c.n * c.dv) } else { (c.n * c.l * c.dh, c.n * c.l * c.dv) };
    let (q, k, v) = (datos(c.m * c.l * c.dh, 1), datos(nk, 2), datos(nv, 3));
    let plan = inyeccion::Plan::de_entorno().unwrap_or(inyeccion::Plan { umbral: usize::MAX, ..Default::default() });
    let r: Result<String, String> = if por_plan {
        let (fq, fk, fv) = if c.compartida {
            (vec![c.l, c.m, c.dh], vec![c.n, c.dh], vec![c.n, c.dv])
        } else {
            (vec![c.l, c.m, c.dh], vec![c.l, c.n, c.dh], vec![c.l, c.n, c.dv])
        };
        // K sin compartir: [L, n, dh] con perm [0, 2, 1]; V: [L, n, dv]
        let p = plan_atencion(&fq, &fk, &fv);
        let ents = vec![("Q", Tensor::desde_f32(&fq, &q).unwrap()), ("K", Tensor::desde_f32(&fk, &k).unwrap()), ("V", Tensor::desde_f32(&fv, &v).unwrap())];
        // una corrida desarmada: fija lo que el plan guarda la primera vez
        p.correr(&ents, None).unwrap();
        inyeccion::armar(&plan);
        p.correr(&ents, None).map(|s| format!("ok {}", s.0.len())).map_err(|e| e.to_string())
    } else {
        let g = GeomAtencion { m: c.m, n: c.n, dh: c.dh, dv: c.dv, ldq: c.l * c.dh, ldk: if c.compartida { c.dh } else { c.l * c.dh }, ldv: if c.compartida { c.dv } else { c.l * c.dv }, ldo: c.l * c.dv };
        let lote: Vec<_> = (0..c.l).map(|e| (e * c.dh, if c.compartida { 0 } else { e * c.dh }, if c.compartida { 0 } else { e * c.dv }, e * c.dv)).collect();
        let mut sal = vec![0f32; c.m * c.l * c.dv];
        let epi = |_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x *= 0.125);
        inyeccion::armar(&plan);
        atencion_teselas(g, &lote, &q, &k, &v, &mut sal, c.filas, 8, Some(&epi), None).map(|_| "ok".to_string()).map_err(|e| format!("{e:?}"))
    };
    let cuenta = inyeccion::desarmar();
    inyeccion::informar(r, cuenta);
}

/// Barrido por escenario y umbral. `TESELA_RESERVAS_ESCENARIOS`, `TESELA_RESERVAS_UMBRALES` (con 4096 el pool sin memoria entra en pánico: abierto, `critico`), `TESELA_RESERVAS_MAX`.
#[test]
fn barrido() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let lista = std::env::var("TESELA_RESERVAS_ESCENARIOS").unwrap_or("emp,lote,grande,una_tarea,plan_emp,plan_lote,plan_grande".into());
    let umbrales = std::env::var("TESELA_RESERVAS_UMBRALES").unwrap_or("65536".into());
    let max: u64 = std::env::var("TESELA_RESERVAS_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(120);
    let mut malos = Vec::new();
    for esc in lista.split(',') {
        for u in umbrales.split(',') {
            let (mut limpios, mut errores, mut buenos) = (0, 0, 0);
            let mut k = 1u64;
            while k <= max {
                let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", u.to_string()), ("INY_K", k.to_string())]);
                if h.inyecciones.is_empty() {
                    assert_eq!(h.estado, Estado::Limpio, "{esc} sin fallo: {:?} {}", h.resultado, h.cola);
                    break;
                }
                match h.estado {
                    Estado::Limpio => {
                        limpios += 1;
                        let r = h.resultado.clone().unwrap_or_default();
                        if r.starts_with("ok") {
                            buenos += 1
                        } else if r.contains("emoria") {
                            errores += 1
                        } else {
                            malos.push(format!("{esc} u={u} k={k}: error raro «{r}»"));
                        }
                    }
                    ref e => {
                        let tam = h.inyecciones.last().map(|i| i.tam).unwrap_or(0);
                        malos.push(format!("{esc} u={u} k={k}: {e:?} {tam} B en {}", h.culpable().map(|i| i.sitio()).unwrap_or_default()));
                    }
                }
                k += 1;
            }
            eprintln!("{esc} umbral {u}: {} reservas, {limpios} limpios ({errores} error de memoria, {buenos} salida buena)", k - 1);
        }
    }
    for m in &malos {
        eprintln!("MAL {m}");
    }
    assert!(malos.is_empty(), "{} fallos sucios", malos.len());
}

/// Con fallos al azar en todos los hilos a la vez (la reserva falla a mitad de la fase de empaque).
#[test]
fn azar_en_varios_hilos() {
    if inyeccion::escenario_hijo().is_some() {
        return;
    }
    let (mut sucios, mut limpios) = (Vec::new(), 0);
    for sem in 1..=20u64 {
        for esc in ["emp", "real", "plan_real"] {
            let h = correr_hijo("hijo", esc, &[("INY_UMBRAL", "65536".into()), ("INY_AZAR_PPM", "250000".into()), ("INY_SEMILLA", sem.to_string()), ("INY_REGISTRAR", "1".into())]);
            if h.estado == Estado::Limpio {
                limpios += 1;
            } else {
                sucios.push(format!("{esc} sem={sem} {:?} en {}", h.estado, h.culpable().map(|i| i.sitio()).unwrap_or_default()));
            }
        }
    }
    eprintln!("azar: {limpios} limpios, {} sucios", sucios.len());
    for s in &sucios {
        eprintln!("MAL {s}");
    }
    assert!(sucios.is_empty());
}
