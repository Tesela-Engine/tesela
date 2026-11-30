//! la precisión bf16 opt-in del ejecutor general. Casos sintéticos (herramientas/casos_bf16.py) con la salida de
//! ORT 1.31 f32: la ruta f32 sigue igual a ORT; la bf16 queda cerca (error RMS relativo) y de verdad cambia los números
//! donde hay AVX512_BF16; con AVX2/escalar forzado cae a f32 sin error y da los mismos bits que f32.
use ejecutor::Plan;
use ejecutor::bf16::Precision;
use nucleo::Tensor;
use onnx::{Limites, cargar_bytes};
use ops_ref::Registro;

pub struct Caso {
    pub nombre: &'static str,
    pub modelo: &'static [u8],
    pub entradas: Vec<(&'static str, Vec<usize>, char, &'static [f64])>,
    pub salidas: Vec<(Vec<usize>, &'static [f64])>,
}

mod casos;

fn correr(c: &Caso, plan: &Plan) -> Vec<Vec<f32>> {
    let ent: Vec<(&str, Tensor)> = c.entradas.iter().map(|(n, f, _, d)| (*n, Tensor::desde_f32(f, &d.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap())).collect();
    let (sal, _) = plan.correr(&ent, None).unwrap_or_else(|e| panic!("{}: {e}", c.nombre));
    sal.iter().map(|(_, t)| t.f32s().to_vec()).collect()
}

fn rms_rel(a: &[f32], r: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(r).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
    let den: f64 = r.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter().map(|x| x.iter().map(|f| f.to_bits()).collect()).collect()
}

#[test]
fn bf16_cerca_de_ort_y_f32_intacta() {
    let reg = Registro::referencia();
    for c in &casos::casos() {
        let m = cargar_bytes(c.modelo, &Limites::default()).unwrap();
        for hilos in [1usize, 4] {
            let f = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, hilos, Precision::F32).unwrap());
            let b = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, hilos, Precision::Bf16).unwrap());
            for (k, (fo, esp)) in f.iter().zip(&c.salidas).enumerate() {
                assert!(rms_rel(fo, esp.1) < 1e-5, "{} f32 vs ORT, salida {k}", c.nombre);
                let e = rms_rel(&b[k], esp.1);
                assert!(e < 1.5e-2, "{} bf16 {hilos} hilos: RMS relativo {e}", c.nombre);
            }
            if rutinas::hay_bf16() {
                assert_ne!(bits(&f), bits(&b), "{}: con AVX512_BF16 la ruta bf16 debe cambiar los números", c.nombre);
            }
            // determinismo
            let b2 = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, hilos, Precision::Bf16).unwrap());
            assert_eq!(bits(&b), bits(&b2), "{} bf16 determinista", c.nombre);
        }
    }
}

#[test]
fn bf16_con_hilos_da_los_bits_de_un_hilo() {
    if !rutinas::hay_bf16() {
        return;
    }
    let reg = Registro::referencia();
    for c in &casos::casos() {
        let m = cargar_bytes(c.modelo, &Limites::default()).unwrap();
        let a = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, 1, Precision::Bf16).unwrap());
        let b = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, 4, Precision::Bf16).unwrap());
        assert_eq!(bits(&a), bits(&b), "{}: 1 hilo contra 4", c.nombre);
    }
}

/// Sin AVX512_BF16 (aquí forzado con AVX2 en este hilo; en la suite `TESELA_ISA=avx2` lo hace todo el proceso) la petición
/// de bf16 no da error y el resultado es el de f32 bit a bit.
#[test]
fn sin_bf16_cae_a_f32_sin_error() {
    let reg = Registro::referencia();
    for isa in [rutinas::Isa::Avx2, rutinas::Isa::Escalar] {
        rutinas::con_isa(isa, || {
            assert!(!rutinas::hay_bf16());
            for c in &casos::casos() {
                let m = cargar_bytes(c.modelo, &Limites::default()).unwrap();
                let f = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, 1, Precision::F32).unwrap());
                let b = correr(c, &Plan::desde_modelo_rapido_prec(&m, &reg, 1, Precision::Bf16).unwrap());
                assert_eq!(bits(&f), bits(&b), "{} con {isa:?}", c.nombre);
            }
        });
    }
}
