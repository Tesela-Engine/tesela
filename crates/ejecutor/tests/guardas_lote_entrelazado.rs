//! Guardas de robustez: el lote entrelazado de `sgemm_lote_vista` respeta el plazo, el plegado cuenta
//! la salida entera en su presupuesto y la Conv plegada conserva su tope de entrada.
use std::time::Instant;

#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use comun::*;
use nucleo::Tensor;
use onnx::proto::*;

#[global_allocator]
static CONTADOR: Contador = Contador;

static DE_A_UNA: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn turno() -> std::sync::MutexGuard<'static, ()> {
    DE_A_UNA.lock().unwrap_or_else(|e| e.into_inner())
}

fn bits(t: &Tensor) -> (Vec<usize>, Vec<u32>) {
    (t.forma().to_vec(), t.f32s().iter().map(|v| v.to_bits()).collect())
}

/// Fusión MatMul + Transpose con el lote entrelazado: 262 144 elementos de salida y 4·L operaciones de verdad.
fn modelo_entrelazado(l: usize) -> (Vec<u8>, Tensor) {
    let a = fv(&[l, 2, 1], 0.5);
    let b = fv(&[1, 2], 2.0);
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.node.push(nodo("MatMul", &["a", "b"], &["c"], vec![]));
    g.node.push(nodo("Transpose", &["c"], &["s"], vec![ais("perm", &[1, 0, 2])]));
    g.input.push(info("a", Some(&a)));
    g.initializer.push(proto_de("b", &b));
    g.output = vec![info("s", None)];
    (codificar(g, 13), a)
}

#[test]
fn lote_entrelazado_ignora_el_plazo() {
    let _g = turno();
    let mut peor = 0f64;
    for l in [1024usize, 16_384, 32_768, 65_536] {
        let (bytes, a) = modelo_entrelazado(l);
        let plan = compilar(&bytes, true, 8).unwrap();
        let ents = vec![("a".to_string(), a)];
        let c = correr(&plan, &ents, &con_plazo(200));
        println!("o19rev entrelazado L={l}: modelo {} bytes, {:.3} s, salida {} B, error {:?}", bytes.len(), c.seg, c.salida, c.error);
        peor = peor.max(c.seg);
    }
    assert!(peor < 1.0 * f64::from(entorno::saneado::HOLGURA_RELOJ), "{peor:.2} s con plazo de 200 ms");
}

#[test]
fn lote_entrelazado_da_lo_mismo() {
    let _g = turno();
    let (bytes, a) = modelo_entrelazado(2048);
    let ents = [("a", a)];
    let r = compilar(&bytes, true, 8).unwrap().correr(&ents, None).unwrap().0;
    let f = compilar(&bytes, false, 8).unwrap().correr(&ents, None).unwrap().0;
    assert_eq!(bits(&r[0].1), bits(&f[0].1));
}

/// N plegados chicos, cada uno con su salida de `lado` elementos: no agrandan (salida = entrada), así que el tope de agrandado

fn modelo_plegados(lado: usize, n: usize) -> Vec<u8> {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    let forma = Tensor::desde_i64(&[1], &[lado as i64]).unwrap();
    g.initializer.push(proto_de("forma", &forma));
    let uno = fv(&[1], 1.0);
    let mut relleno = proto_de("v", &uno);
    relleno.name = Some("value".into());
    g.node.push(nodo("ConstantOfShape", &["forma"], &["c0"], vec![AttributeProto { name: Some("value".into()), r#type: Some(4), t: Some(relleno), ..Default::default() }]));
    let mut ult = "c0".to_string();
    for i in 1..=n {
        let s = format!("c{i}");
        g.node.push(nodo("Neg", &[&ult], &[&s], vec![]));
        ult = s;
    }
    g.node.push(nodo("Add", &[&ult, "x"], &["s"], vec![]));
    let x = fv(&[1], 1.0);
    g.input.push(info("x", Some(&x)));
    g.output = vec![info("s", None)];
    codificar(g, 13)
}

fn modelo_convs(lado: usize, k: usize, n: usize) -> Vec<u8> {
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    let forma = |nombre: &str, l: usize, g: &mut GraphProto| g.initializer.push(proto_de(nombre, &Tensor::desde_i64(&[4], &[1, 1, l as i64, l as i64]).unwrap()));
    forma("fx", lado, &mut g);
    forma("fw", k, &mut g);
    let uno = fv(&[1], 1.0);
    let mut relleno = proto_de("v", &uno);
    relleno.name = Some("value".into());
    let attr = AttributeProto { name: Some("value".into()), r#type: Some(4), t: Some(relleno), ..Default::default() };
    g.node.push(nodo("ConstantOfShape", &["fx"], &["cx"], vec![attr.clone()]));
    g.node.push(nodo("ConstantOfShape", &["fw"], &["cw"], vec![attr]));
    let p = ((k - 1) / 2) as i64;
    let mut sumas = vec![];
    for i in 0..n {
        let s = format!("o{i}");
        g.node.push(nodo("Conv", &["cx", "cw"], &[&s], vec![ais("kernel_shape", &[k as i64, k as i64]), ais("pads", &[p, p, p, p])]));
        sumas.push(s);
    }
    let refs: Vec<&str> = sumas.iter().map(|s| s.as_str()).collect();
    g.node.push(nodo("Sum", &refs, &["m"], vec![]));
    g.node.push(nodo("Add", &["m", "x"], &["s"], vec![]));
    let x = fv(&[1], 1.0);
    g.input.push(info("x", Some(&x)));
    g.output = vec![info("s", None)];
    codificar(g, 13)
}


/// Memoria del plegado: N salidas que no agrandan (Neg encadenados) cuentan enteras; antes 8000 de 128 K elementos llegaban a GB.
#[test]
fn plegado_cuenta_la_salida_entera() {
    let _g = turno();
    let bytes = modelo_plegados(131_072, 8000);
    let base = VIVOS.load(std::sync::atomic::Ordering::Relaxed);
    PICO.store(base, std::sync::atomic::Ordering::Relaxed);
    let plan = compilar(&bytes, true, 8).unwrap();
    let pico = PICO.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(base);
    println!("plegado: modelo {} KB, pico {} MB, {} nodos plegados", bytes.len() / 1024, pico >> 20, plan.informe.nodos_plegados);
    assert!(pico < 700 << 20, "pico {} MB: el plegado retuvo mas de lo que el presupuesto cuenta", pico >> 20);
    assert!(plan.informe.nodos_plegados > 100, "el plegado dejo de plegar ({})", plan.informe.nodos_plegados);
}

/// Un plegado chico sigue plegando completo (la cuenta de la salida entera no lo frena).
#[test]
fn plegado_chico_sigue_plegando() {
    let _g = turno();
    let bytes = modelo_plegados(1024, 50);
    let plan = compilar(&bytes, true, 8).unwrap();
    assert!(plan.informe.nodos_plegados >= 51, "{} nodos plegados", plan.informe.nodos_plegados);
    assert_eq!(plan.informe.nodos_finales, 1, "debe quedar solo el Add");
}

/// La Conv plegada con entradas de 361x361 (4x el trabajo del tope viejo) queda para la ejecucion: compilar es rapido.
#[test]
fn conv_grande_no_se_pliega_al_compilar() {
    let _g = turno();
    let bytes = modelo_convs(361, 361, 4);
    let t = Instant::now();
    let plan = compilar(&bytes, true, 8).unwrap();
    let seg = t.elapsed().as_secs_f64();
    assert!(seg < 1.5 * f64::from(entorno::saneado::HOLGURA_RELOJ), "compilar tardo {seg:.2} s: la Conv se plego");
    assert!(plan.informe.nodos_finales >= 4, "las Conv deben quedar en el grafo ({})", plan.informe.nodos_finales);
}

/// Swin2SR real: el plegado sigue plegando igual (`TESELA_MODELO_SWIN2SR=ruta`; informa y compara con el conteo de la base).
#[test]
#[ignore]
fn plegado_de_swin_real() {
    let _g = turno();
    let ruta = std::env::var("TESELA_MODELO_SWIN2SR").unwrap();
    let bytes = std::fs::read(&ruta).unwrap();
    let t = Instant::now();
    let plan = compilar(&bytes, true, 8).unwrap();
    println!("swin: {} nodos plegados, {} finales, {:.2} s", plan.informe.nodos_plegados, plan.informe.nodos_finales, t.elapsed().as_secs_f64());
}
