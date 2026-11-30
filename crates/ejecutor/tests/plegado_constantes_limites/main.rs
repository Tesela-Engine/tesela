//! el plegado de constantes EJECUTA los nodos de entradas constantes al compilar. Ahí no había ejecución
//! abierta: `TESELA_PLAZO_MS` y `TESELA_MAX_MEMORIA` no valían, y un Loop abría la suya sin tope ni plazo. Además,
//! el tope de lo que agranda el plegado se miraba DESPUÉS de evaluar el nodo (lo descartado ya se había calculado).
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ejecutor::Plan;
use nucleo::presupuesto;
use nucleo::{Resultado, Tensor};
use ops_ref::Registro;

mod modelos;

/// Los límites del entorno son globales: estas pruebas van en serie.
static SERIE: Mutex<()> = Mutex::new(());

fn compilar(bytes: &[u8], rapida: bool) -> Resultado<Plan> {
    let m = onnx::cargar_bytes(bytes, &onnx::Limites::default())?;
    let reg = Registro::referencia();
    if rapida { Plan::desde_modelo_rapido(&m, &reg, 2) } else { Plan::desde_modelo(&m, &reg) }
}

/// Un Loop de 2^20 MatMul 32x32 con todas sus entradas constantes se plegaba al compilar sin mirar el plazo (decenas de
/// segundos con `TESELA_PLAZO_MS=150`). Ahora el plegado es una ejecución más: corta en el plazo, por las dos rutas.
#[test]
fn el_plazo_corta_un_loop_constante_al_compilar() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    presupuesto::fijar_plazo_ms(150);
    for rapida in [false, true] {
        let t = Instant::now();
        let r = compilar(modelos::LOOP_CONSTANTE, rapida);
        let dt = t.elapsed().as_secs_f64();
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("plazo vencido"), "rápida={rapida}: se esperaba «plazo vencido» al compilar y dio «{e}» en {dt:.1} s");
        assert!(dt < 3.0, "rápida={rapida}: el plazo de 150 ms cortó a los {dt:.1} s");
    }
    // con plazo holgado el mismo Loop corto se pliega y da lo de siempre
    presupuesto::fijar_plazo_ms(60_000);
    let p = compilar(modelos::LOOP_CONSTANTE_CORTO, false).unwrap();
    let (sal, _) = p.correr(&[("d", Tensor::desde_f32(&[1], &[1.0]).unwrap())], None).unwrap();
    assert!(sal[0].1.f32s().iter().all(|&v| v == 1.125), "0.5^3 + 1");
    presupuesto::fijar_plazo_ms(0);
}

/// Un ConstantOfShape de forma constante [2^27] pasa del tope de lo que agranda el plegado: se deja para la ejecución.
/// Antes se evaluaba igual (512 MiB reservados y llenados al compilar) y recién entonces se descartaba; ahora, con la
/// forma ya inferida, no se llega a evaluar. Y en la ejecución lo cuenta el presupuesto.
#[test]
fn el_plegado_no_evalua_lo_que_va_a_descartar() {
    let _s = SERIE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = onnx::cargar_bytes(modelos::CONSTANTE_GRANDE, &onnx::Limites::default()).unwrap();
    let reg = Registro::referencia();
    let mut g = ir::Grafo::desde_onnx(&m).unwrap();
    ir::plegar_constantes(&mut g, None, 0).unwrap();
    ops_ref::inferir_grafo(&mut g, &reg).unwrap();
    let evaluados = AtomicUsize::new(0);
    let base = ops_ref::evaluador(&reg);
    let ev = |n: &ir::Nodo, ins: &[Option<&Tensor>]| {
        if n.op.tipo() == "ConstantOfShape" {
            evaluados.fetch_add(1, Ordering::Relaxed);
        }
        base(n, ins)
    };
    ir::plegar_constantes(&mut g, Some(&ev), 1 << 16).unwrap();
    assert_eq!(evaluados.load(Ordering::Relaxed), 0, "el ConstantOfShape de 2^27 se evaluó al compilar para descartarlo");
    assert!(g.nodos.iter().any(|n| n.op.tipo() == "ConstantOfShape"), "debía quedar para la ejecución");
    assert!(g.constantes.values().all(|t| t.len() < 1 << 26), "no debía plegarse");
    // en la ejecución, el presupuesto lo cuenta: 512 MiB no caben en 64 MiB
    let p = compilar(modelos::CONSTANTE_GRANDE, false).unwrap();
    let lim = presupuesto::Limites { memoria: Some(64 << 20), ..Default::default() };
    let e = p.correr_con(&[("d", Tensor::desde_f32(&[1], &[1.0]).unwrap())], None, &lim).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("presupuesto de memoria"), "{e}");
}
