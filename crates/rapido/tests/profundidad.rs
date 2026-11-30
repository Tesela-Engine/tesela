//! el rec con los pasos 13-20 en profundidad (teselas de columnas con acarreo) da exactamente los bits del camino de
//! siempre, a muchos anchos (módulo de la tesela, bordes, tesela mayor que la línea, anchos 1, impares y enormes), con f32 y
//! bf16 y en las dos ISA; y también por `correr_bloque`.
use rapido::{ConfigProf, Plan, Precision, Trabajador, compilar_con};

fn xs(w: usize, sem: u64) -> Vec<f32> {
    let mut s = sem ^ (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..3 * 48 * w)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn plan(prec: Precision, cfg: ConfigProf) -> Option<Plan> {
    let dir = entorno::var_os("MODELOS")?;
    let bytes = std::fs::read(std::path::Path::new(&dir).join("latin_PP-OCRv5_rec_mobile.onnx")).ok()?;
    Some(compilar_con(&bytes, prec).unwrap().con_profundidad(cfg))
}

const NUNCA: ConfigProf = ConfigProf { ancho_min: usize::MAX, tesela: 16 };

fn comparar(prec: Precision, anchos: &[usize], teselas: &[usize]) {
    let Some(base) = plan(prec, NUNCA) else { return };
    assert_eq!(base.tramos_profundos(), vec![(12, 22), (26, 28), (32, 37)], "los tramos 12-21, 26-27 y 32-36 deben detectarse");
    let mut t0 = Trabajador::nuevo(&base);
    let esperado: Vec<(usize, Vec<f32>)> = anchos.iter().map(|&w| (w, base.correr(&mut t0, &xs(w, 7), w).unwrap().to_vec())).collect();
    for &tc in teselas {
        let p = plan(prec, ConfigProf { ancho_min: 0, tesela: tc }).unwrap();
        let mut t = Trabajador::nuevo(&p);
        for (w, e) in &esperado {
            let got = p.correr(&mut t, &xs(*w, 7), *w).unwrap();
            assert_eq!(got.len(), e.len());
            assert!(got.iter().zip(e).all(|(a, b)| a.to_bits() == b.to_bits()), "{prec:?} tc={tc} w={w}");
        }
        // por bloque, mezclando anchos
        let mut trs: Vec<Trabajador> = anchos.iter().map(|_| Trabajador::nuevo(&p)).collect();
        let datos: Vec<Vec<f32>> = anchos.iter().map(|&w| xs(w, 7)).collect();
        let refs: Vec<&[f32]> = datos.iter().map(|d| d.as_slice()).collect();
        p.correr_bloque(&mut trs, &refs, anchos).unwrap();
        for (j, (w, e)) in esperado.iter().enumerate() {
            let got = trs[j].salida_de(p.clases());
            assert!(got.iter().zip(e).all(|(a, b)| a.to_bits() == b.to_bits()), "bloque {prec:?} tc={tc} w={w}");
        }
    }
}

const ANCHOS: [usize; 28] = [8, 9, 10, 11, 12, 13, 15, 16, 17, 21, 31, 33, 37, 48, 63, 64, 65, 100, 127, 129, 250, 333, 400, 641, 1000, 1001, 1537, 2501];

fn en_isas(f: impl Fn(Precision) + Copy) {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, || {
            if rutinas::Depthwise::tesela_disponible() {
                f(Precision::F32);
                f(Precision::Bf16);
            }
        });
    }
}

#[test]
fn profundidad_igual_bit_a_bit() {
    en_isas(|prec| comparar(prec, &ANCHOS, &[8, 16, 24, 32, 100]));
}

#[test]
fn profundidad_anchos_enormes() {
    en_isas(|prec| comparar(prec, &[4001, 6000], &[16, 64]));
}

#[test]
fn el_tramo_corre_de_verdad_solo_pasando_la_compuerta() {
    let Some(p) = plan(Precision::F32, ConfigProf { ancho_min: 500, tesela: 16 }) else { return };
    let mut t = Trabajador::nuevo(&p);
    for (w, activo) in [(499usize, false), (500, true), (800, true)] {
        p.correr_perfil(&mut t, &xs(w, 3), w).unwrap();
        // activo: el primer paso del tramo carga con todo el tiempo y los demás quedan en cero
        assert_eq!(t.perfil[12] > 0.0 && t.perfil[13] == 0.0 && t.perfil[26] > 0.0 && t.perfil[27] == 0.0 && t.perfil[32] > 0.0 && t.perfil[33] == 0.0, activo, "w={w}");
    }
}

#[test]
fn la_compuerta_depende_de_los_trabajadores() {
    if entorno::var("PROFUNDIDAD").is_ok() {
        return; // el entorno manda
    }
    assert_eq!(ConfigProf::para_trabajadores(1).ancho_min, usize::MAX);
    assert_eq!(ConfigProf::para_trabajadores(3).ancho_min, usize::MAX);
    assert_eq!(ConfigProf::para_trabajadores(4).ancho_min, rapido::PROF_ANCHO_POCOS);
    assert_eq!(ConfigProf::para_trabajadores(5).ancho_min, rapido::PROF_ANCHO_POCOS);
    assert_eq!(ConfigProf::para_trabajadores(6).ancho_min, rapido::PROF_ANCHO_MIN);
    assert_eq!(ConfigProf::para_trabajadores(8).ancho_min, rapido::PROF_ANCHO_MIN);
    assert_eq!(ConfigProf::de_entorno().ancho_min, usize::MAX);
}

/// Cada tramo solo y las ventanas intermedias (con el stride vertical del paso 21 y los tramos que empiezan en una 1x1) dan los mismos bits.
#[test]
fn cada_ventana_de_tramos_igual_bit_a_bit() {
    en_isas(|prec| {
        let Some(base) = plan(prec, NUNCA) else { return };
        let anchos = [8usize, 13, 33, 100, 129, 333, 1001];
        let mut t0 = Trabajador::nuevo(&base);
        let esperado: Vec<Vec<f32>> = anchos.iter().map(|&w| base.correr(&mut t0, &xs(w, 11), w).unwrap().to_vec()).collect();
        for (d, h, tramos) in [(13usize, 21usize, 1usize), (13, 22, 1), (26, 28, 1), (32, 37, 1), (21, 38, 2), (12, 22, 1)] {
            let p = plan(prec, ConfigProf { ancho_min: 0, tesela: 16 }).unwrap().con_tramos(d, h);
            assert!(p.tramos_profundos().len() >= tramos, "ventana {d}-{h}");
            let mut t = Trabajador::nuevo(&p);
            for (w, e) in anchos.iter().zip(&esperado) {
                let got = p.correr(&mut t, &xs(*w, 11), *w).unwrap();
                assert!(got.iter().zip(e).all(|(a, b)| a.to_bits() == b.to_bits()), "{prec:?} ventana {d}-{h} w={w}");
            }
        }
    });
}
