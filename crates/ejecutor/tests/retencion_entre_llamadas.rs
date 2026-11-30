//! Regresiones de lo que la contabilidad
//! no veía: lo que las reservas retienen ENTRE llamadas y el scratch bf16 de la Conv rápida.
//!
//! El asignador cuenta todo el montón del proceso: las pruebas de este binario van en serie (`SERIE`).
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

use comun::*;
use ejecutor::Plan;
use nucleo::presupuesto::Limites;

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

fn vivos() -> usize {
    VIVOS.load(Relaxed)
}

fn vaciar_reservas() {
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
}

/// con un tope M, limita lo que retiene la reserva de tensores a M/16, pero solo mientras el hilo corre la
/// ejecución. Las salidas vuelven a quien llama y se sueltan FUERA de ella: ahí el tope era el global (1 GiB). Cada
/// llamada con una salida de otra clase dejaba la suya retenida, fuera de todo presupuesto: 40 llamadas con M = 16 MiB
/// dejaban unos 210 MiB en la reserva.
#[test]
fn la_reserva_no_acumula_las_salidas_de_llamadas_con_tope() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let m: u64 = 16 << 20;
    let bytes = modelo("ConstantOfShape", 13, &[Ent::Run(e(&[1], |_| 1))], 1, vec![]);
    let plan = compilar(&bytes, false, 1).unwrap();
    vaciar_reservas();
    let base = vivos();
    let lim = Limites { memoria: Some(m), ..Default::default() };
    let mut max_retenido = 0usize;
    for k in 0..40usize {
        // 4 MiB + k·64 KiB: una clase distinta de la reserva en cada llamada (nada se reutiliza)
        let n = MIB + k * (1 << 14);
        let (sal, _) = plan.correr_con(&[("e0", e(&[1], move |_| n as i64))], None, &lim).unwrap();
        assert_eq!(sal[0].1.len(), n);
        drop(sal);
        max_retenido = max_retenido.max(vivos().saturating_sub(base));
    }
    let en_reserva = nucleo::bytes_reserva_tensores();
    vaciar_reservas();
    // Lo que queda entre llamadas: lo de M/16 más la última salida (que nadie ha recortado aún) y una holgura chica.
    let cota = (m / 16) as usize + 7 * MIB + MIB;
    assert!(
        max_retenido <= cota,
        "entre llamadas quedaron hasta {:.1} MiB retenidos (reserva de tensores {:.1} MiB) con un tope de {} MiB; cota {:.1} MiB",
        max_retenido as f64 / MIB as f64,
        en_reserva as f64 / MIB as f64,
        m >> 20,
        cota as f64 / MIB as f64
    );
}

fn plan_bf16(bytes: &[u8], hilos: usize) -> Plan {
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let m = onnx::cargar_bytes(bytes, &lim).unwrap();
    Plan::desde_modelo_rapido_prec(&m, &ops_ref::Registro::referencia(), hilos, rutinas::Precision::Bf16).unwrap()
}

/// la entrada bf16 de la Conv densa se convierte en un búfer del hilo (`ESCRATCH`, 2 B por elemento NCHWc16) que
/// crece con la entrada. lo daba por «fijo por hilo»: no entraba en lo contado, se reservaba con
/// `resize` (aborto si no cabe) y quedaba retenido para siempre. Con 16 canales a 1024^2 son 32 MiB que siguen vivos
/// tras la llamada, por encima del M/16 que promete para lo retenido.
#[test]
fn el_scratch_bf16_de_la_conv_se_cuenta_y_no_queda_retenido() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    if !rutinas::hay_bf16() {
        eprintln!("sin AVX512_BF16 (o con TESELA_ISA=avx2): se salta");
        return;
    }
    let (cin, cout, lado) = (16usize, 16usize, 1024usize);
    let bytes = modelo("Conv", 13, &[Ent::Run(f(&[1, cin, lado, lado])), Ent::Cte(fv(&[cout, cin, 3, 3], 0.01))], 1, vec![]);
    let plan = plan_bf16(&bytes, 4);
    let x = f(&[1, cin, lado, lado]);
    let m: u64 = 384 << 20;
    let lim = Limites { memoria: Some(m), ..Default::default() };
    vaciar_reservas();
    let base = vivos();
    let (sal, _) = plan.correr_con(&[("e0", x.clone())], None, &lim).unwrap();
    let contado = nucleo::presupuesto::pico();
    drop(sal);
    vaciar_reservas();
    let retenido = vivos().saturating_sub(base);
    let escratch = 2 * cin.div_ceil(16) * 16 * lado * lado;
    eprintln!("retenido tras la llamada {:.1} MiB; contado {:.1} MiB", retenido as f64 / MIB as f64, contado as f64 / MIB as f64);
    assert!(
        retenido <= (m / 16) as usize,
        "tras la llamada siguen vivos {:.1} MiB (el scratch bf16 son {:.1}) con un tope de {} MiB: más que M/16",
        retenido as f64 / MIB as f64,
        escratch as f64 / MIB as f64,
        m >> 20
    );
    // lo contado incluye el scratch bf16: entrada y salida (64 B/px cada una), NCHWc16 de las dos (128) y bf16 (32)
    let px = (lado * lado) as u64;
    assert!(contado >= 64 * px * 4 + 32 * px - 4 * MIB as u64, "lo contado ({:.1} MiB) no incluye el scratch bf16", contado as f64 / MIB as f64);
}

/// Punto 3 del criterio: llamadas que fallan a mitad (presupuesto agotado en el segundo nodo, con la salida del
/// primero ya contada; plazo vencido; cancelación) no dejan nada contado ni retenido. La llamada que cabe justo sigue
/// pasando con el mismo pico contado tras 200 fallos, y el montón vuelve a la base.
#[test]
fn errores_a_mitad_de_llamada_no_dejan_nada_contado_ni_retenido() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    // Relu (barato) y Concat de 4 (el que pesa): con el tope justo para n, la llamada con 1.5 n pasa el primer nodo y
    // falla en el segundo, con la salida del primero ya contada y viva.
    let mut g = onnx::proto::GraphProto { name: Some("g".into()), ..Default::default() };
    g.input.push(info("x", Some(&fv(&[1], 0.5))));
    g.node.push(nodo("Relu", &["x"], &["y"], vec![]));
    g.node.push(nodo("Concat", &["y", "y", "y", "y"], &["z"], vec![ai("axis", 0)]));
    g.output = vec![info("z", None)];
    let plan = compilar(&codificar(g, 13), false, 1).unwrap();
    let correr = |n: usize, lim: &Limites| plan.correr_con(&[("x", fv(&[n], 0.5))], None, lim).map(|(s, _)| s);
    let pico_libre = {
        let s = correr(MIB, &Limites::default()).expect("sin tope");
        drop(s);
        nucleo::presupuesto::pico()
    };
    // Al menos z (16 MiB); con y viva, 20. Lo que importa es que pase de lo que cuenta el Relu con 1.5 n (12 MiB).
    assert!(pico_libre >= 16 * MIB as u64, "la llamada que cabe cuenta {pico_libre} bytes: menos que su salida");
    let tope = Limites { memoria: Some(pico_libre), ..Default::default() };
    vaciar_reservas();
    let base = vivos();
    let pico_ok = {
        let s = correr(MIB, &tope).expect("la llamada que cabe justo");
        drop(s);
        nucleo::presupuesto::pico()
    };
    assert_eq!(pico_ok, pico_libre);
    let e = correr(MIB * 3 / 2, &tope).err().expect("la de 1.5 n no cabe").to_string();
    eprintln!("contado sin tope {:.1} MiB; la de 1.5 n falla con: {e}", pico_libre as f64 / MIB as f64);
    assert!(e.contains("Concat"), "debía fallar en el segundo nodo: {e}");
    let bandera = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    for i in 0..200 {
        let r = match i % 3 {
            0 => correr(MIB * 3 / 2, &tope),
            1 => correr(MIB, &Limites { plazo: Some(std::time::Duration::ZERO), ..Default::default() }),
            _ => correr(MIB, &Limites { cancelar: Some(bandera.clone()), ..Default::default() }),
        };
        assert!(r.is_err(), "la llamada {i} debía fallar");
        let s = correr(MIB, &tope).unwrap_or_else(|e| panic!("tras {i} fallos, la llamada que cabe falla: {e}"));
        drop(s);
        assert_eq!(nucleo::presupuesto::pico(), pico_ok, "tras {i} fallos lo contado cambió");
    }
    vaciar_reservas();
    let resto = vivos().saturating_sub(base);
    assert!(resto <= MIB, "tras los fallos quedan {resto} bytes vivos sobre la base");
}

/// el ejecutor descuenta él mismo cada valor muerto; el búfer de la salida de un nodo anterior que se
/// suelta después lleva la ficha de su nodo y `devolver_bufer` no lo descuenta otra vez. Sin la ficha, cada Relu de la
/// cadena restaba dos veces su entrada y al llegar al Concat lo contado ya no incluía la entrada viva: con un tope 1 MiB
/// por debajo de lo que de verdad hace falta, la llamada pasaba.
#[test]
fn lo_soltado_de_un_nodo_anterior_no_se_descuenta_dos_veces() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let mut g = onnx::proto::GraphProto { name: Some("g".into()), ..Default::default() };
    g.input.push(info("x", Some(&fv(&[1], 0.5))));
    let cadena = ["x", "a1", "a2", "a3", "a4"];
    for par in cadena.windows(2) {
        g.node.push(nodo("Relu", &[par[0]], &[par[1]], vec![]));
    }
    g.node.push(nodo("Concat", &["a4", "a4", "a4", "a4"], &["z"], vec![ai("axis", 0)]));
    g.output = vec![info("z", None)];
    let plan = compilar(&codificar(g, 13), false, 1).unwrap();
    let correr = |lim: &Limites| plan.correr_con(&[("x", fv(&[MIB], 0.5))], None, lim).map(|(s, _)| s);
    drop(correr(&Limites::default()).expect("sin tope"));
    let hace_falta = nucleo::presupuesto::pico();
    // en el Concat viven a4 (4 MiB) y z (16 MiB)
    assert!(hace_falta >= 20 * MIB as u64, "lo contado ({hace_falta} B) no llega a a4 + z");
    drop(correr(&Limites { memoria: Some(hace_falta), ..Default::default() }).expect("con el tope justo cabe"));
    let corto = Limites { memoria: Some(hace_falta - MIB as u64), ..Default::default() };
    let e = correr(&corto).err().expect("con 1 MiB menos de lo que hace falta, la llamada debía fallar (¿descuento doble?)");
    assert!(e.to_string().contains("Concat"), "debía fallar en el Concat: {e}");
}
