//! presupuesto de memoria, plazo, cancelación y red de pánicos de `Plan::correr`. Cada caso es un
//! modelo chico (generado en `modelos.rs`) que, sin estos arreglos, abortaba el proceso, no terminaba o
//! entraba en pánico; ahora tiene que dar un error limpio, y con límites holgados el resultado correcto.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ejecutor::Plan;
use ir::InfoTensor;
use nucleo::presupuesto::Limites;
use nucleo::{DType, Resultado, Tensor};
use ops_ref::{Operacion, Registro};

mod modelos;

fn plan(bytes: &[u8], rapida: bool, reg: &Registro) -> Plan {
    let m = onnx::cargar_bytes(bytes, &onnx::Limites::default()).unwrap();
    if rapida { Plan::desde_modelo_rapido(&m, reg, 2).unwrap() } else { Plan::desde_modelo(&m, reg).unwrap() }
}

fn mem(bytes: u64) -> Limites {
    Limites { memoria: Some(bytes), ..Default::default() }
}

fn plazo(ms: u64) -> Limites {
    Limites { plazo: Some(Duration::from_millis(ms)), ..Default::default() }
}

fn texto_err(r: Resultado<(Vec<(String, Tensor)>, ejecutor::Estadisticas)>) -> String {
    match r {
        Ok(_) => panic!("se esperaba un error"),
        Err(e) => e.to_string(),
    }
}

/// ocho tensores de 2^18 f32 (1 MiB) vivos a la vez, cada uno muy por debajo del tope por tensor.
#[test]
fn muchos_tensores_bajo_el_tope_dan_error_de_presupuesto() {
    let reg = Registro::referencia();
    for rapida in [false, true] {
        let p = plan(modelos::MUCHOS_TENSORES, rapida, &reg);
        let s = Tensor::desde_i64(&[1], &[1 << 18]).unwrap();
        let e = texto_err(p.correr_con(&[("s", s.clone())], None, &mem(4 << 20)));
        assert!(e.contains("presupuesto de memoria"), "{e}");
        let (sal, est) = p.correr_con(&[("s", s)], None, &mem(64 << 20)).unwrap();
        assert_eq!(sal[0].1.f32s()[0], 36.0, "1 + 2 + ... + 8");
        assert!(est.pico_bytes >= 8 << 20);
    }
}

/// Lo que agranda el plegado de constantes está acotado para todo el grafo: 12 ConstantOfShape de forma constante
/// [2^26] ya no se pliegan todos al compilar (eran 3 GiB) y en la ejecución los cuenta el presupuesto.
#[test]
fn el_plegado_no_agranda_sin_tope_y_la_ejecucion_cuenta_lo_que_queda() {
    let reg = Registro::referencia();
    let p = plan(modelos::MUCHAS_CONSTANTES, false, &reg);
    let grandes = p.grafo.constantes.values().filter(|t| t.len() >= 1 << 26).count();
    assert!(grandes <= 1, "se plegaron {grandes} tensores de 2^26 al compilar");
    let x = Tensor::desde_f32(&[1], &[0.5]).unwrap();
    let e = texto_err(p.correr_con(&[("x", x)], None, &mem(1 << 30)));
    assert!(e.contains("presupuesto de memoria"), "{e}");
}

/// un Loop que acumula salidas scan las cuenta (antes solo valía el tope de elementos, 2^30 en total).
#[test]
fn loop_que_acumula_salidas_scan_cuenta_contra_el_presupuesto() {
    let reg = Registro::referencia();
    for rapida in [false, true] {
        let p = plan(modelos::LOOP_ACUMULA, rapida, &reg);
        let m = Tensor::desde_i64(&[], &[4096]).unwrap();
        let e = texto_err(p.correr_con(&[("M", m.clone())], None, &mem(2 << 20)));
        assert!(e.contains("presupuesto de memoria") && e.contains("Loop"), "{e}");
        let (sal, _) = p.correr_con(&[("M", m)], None, &mem(256 << 20)).unwrap();
        assert_eq!(sal[0].1.forma(), &[4096, 256]);
    }
}

/// 2^22 vueltas de un MatMul 32x32 tardaban minutos; con plazo, error en cuanto vence.
#[test]
fn el_plazo_corta_un_loop_lento() {
    let reg = Registro::referencia();
    for rapida in [false, true] {
        let p = plan(modelos::LOOP_LENTO, rapida, &reg);
        let m = Tensor::desde_i64(&[], &[1 << 22]).unwrap();
        let x = Tensor::desde_f32(&[32, 32], &[1.0; 1024]).unwrap();
        let t0 = Instant::now();
        let e = texto_err(p.correr_con(&[("M", m), ("x0", x.clone())], None, &plazo(150)));
        let dt = t0.elapsed();
        assert!(e.contains("plazo vencido"), "{e}");
        assert!(dt < Duration::from_secs(3), "tardó {dt:?} en cortar");
        // y sin pasarse del plazo, el resultado de siempre
        let (sal, _) = p.correr_con(&[("M", Tensor::desde_i64(&[], &[3]).unwrap()), ("x0", x)], None, &plazo(60_000)).unwrap();
        assert_eq!(sal[0].1.forma(), &[32, 32]);
    }
}

/// una sola ConvTranspose válida de ~10^9 multiplicaciones por la referencia; el plazo se mira por fila de la
/// entrada, no solo entre nodos.
#[test]
fn el_plazo_corta_una_convtranspose_de_referencia() {
    let reg = Registro::referencia();
    let p = plan(modelos::CONVTRANSPOSE, false, &reg);
    let x = Tensor::desde_f32(&[1, 1, 128, 128], &vec![0.5; 128 * 128]).unwrap();
    let w = Tensor::desde_f32(&[1, 64, 32, 32], &vec![0.01; 64 * 32 * 32]).unwrap();
    let t0 = Instant::now();
    let e = texto_err(p.correr_con(&[("x", x), ("w", w)], None, &plazo(100)));
    let dt = t0.elapsed();
    assert!(e.contains("plazo vencido"), "{e}");
    assert!(dt < Duration::from_millis(1500), "tardó {dt:?} en cortar");
}

/// La bandera de cancelación corta desde otro hilo.
#[test]
fn cancelar_desde_otro_hilo() {
    let reg = Registro::referencia();
    let p = plan(modelos::LOOP_LENTO, false, &reg);
    let bandera = Arc::new(AtomicBool::new(false));
    let b2 = bandera.clone();
    let h = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        b2.store(true, Ordering::Relaxed);
    });
    let m = Tensor::desde_i64(&[], &[1 << 22]).unwrap();
    let x = Tensor::desde_f32(&[32, 32], &[1.0; 1024]).unwrap();
    let t0 = Instant::now();
    let lim = Limites { cancelar: Some(bandera), ..Default::default() };
    let e = texto_err(p.correr_con(&[("M", m), ("x0", x)], None, &lim));
    h.join().unwrap();
    assert!(e.contains("cancelada"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(3));
}

struct Panico;

impl Operacion for Panico {
    fn inferir_formas(&self, _e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        Ok(vec![InfoTensor::desconocido(DType::F32)])
    }
    fn ejecutar(&self, _e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let v: Vec<usize> = Vec::new();
        Ok(vec![Tensor::ceros_f32(&[v[3]])?]) // índice fuera de rango: el pánico que todavía no conocemos
    }
}

/// `Plan::correr` es la frontera de la API: un pánico de cualquier operación vuelve como error (antes tumbaba al
/// llamador), y el plan sigue usable.
#[test]
fn un_panico_de_una_operacion_vuelve_como_error() {
    let mut reg = Registro::referencia();
    reg.reemplazar("", "Abs", |_| Ok(Box::new(Panico)));
    let p = plan(modelos::PANICO, false, &reg);
    let x = Tensor::desde_f32(&[4], &[1.0, -1.0, 2.0, -2.0]).unwrap();
    for _ in 0..2 {
        let e = texto_err(p.correr(&[("x", x.clone())], None));
        assert!(e.contains("pánico interno"), "{e}");
    }
}

/// Con los límites del entorno (sin plazo, 16 GiB) un modelo normal corre igual y sin contexto abierto después.
#[test]
fn los_limites_por_defecto_no_cambian_nada() {
    let reg = Registro::referencia();
    let p = plan(modelos::LOOP_ACUMULA, false, &reg);
    let (sal, _) = p.correr(&[("M", Tensor::desde_i64(&[], &[10]).unwrap())], None).unwrap();
    assert_eq!(sal[0].1.forma(), &[10, 256]);
    assert_eq!(nucleo::presupuesto::usados(), 0, "la guarda cierra el contexto al salir");
}

/// Hallazgo del fuzz: el largo declarado de la forma de un Reshape (`int64[2^40]`, lo máximo que acepta el
/// cargador) se usaba como rango de la salida al inferir, y `vec![Dim; 2^40]` (32 TiB) abortaba el proceso al compilar.
#[test]
fn reshape_con_forma_de_largo_enorme_compila_sin_abortar() {
    let reg = Registro::referencia();
    let m = onnx::cargar_bytes(modelos::RESHAPE_RANGO_ENORME, &onnx::Limites::default()).unwrap();
    let p = Plan::desde_modelo(&m, &reg).unwrap();
    let x = Tensor::desde_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    if let Ok((sal, _)) = p.correr(&[("x", x), ("s", Tensor::desde_i64(&[2], &[2, 2]).unwrap())], None) {
        assert_eq!(sal[0].1.forma(), &[2, 2]);
    }
}

/// lo empaquetado al compilar tiene un tope por compilación (4x los pesos del modelo + 64 MB). Con un tope chico
/// fijado desde afuera, lo que no entra va por el camino sin empaquetar y el resultado es el de la referencia.
#[test]
fn el_tope_de_empaquetado_cae_al_camino_sin_empaquetar_con_el_mismo_resultado() {
    let reg = Registro::referencia();
    let m = onnx::cargar_bytes(modelos::CONV_COMPARTIDA, &onnx::Limites::default()).unwrap();
    let datos: Vec<f32> = (0..4096).map(|i| (i % 7) as f32 * 0.1).collect();
    let x = Tensor::desde_f32(&[1, 1, 64, 64], &datos).unwrap();
    let referencia = Plan::desde_modelo(&m, &reg).unwrap().correr(&[("x", x.clone())], None).unwrap().0;
    let tope = 2 << 20; // flotantes: entran dos de las 64 copias de 1 M
    let _g = rutinas::empaquetado::con_tope(tope);
    let p = Plan::desde_modelo_rapido(&m, &reg, 2).unwrap();
    let usados = rutinas::empaquetado::usados();
    assert!(usados > 0 && usados <= tope, "{usados}");
    let r = p.correr(&[("x", x)], None).unwrap().0;
    let (a, b) = (referencia[0].1.f32s()[0], r[0].1.f32s()[0]);
    assert!((a - b).abs() <= 1e-4 * a.abs().max(1.0), "{a} vs {b}");
}
