//! Selección de ISA (`TESELA_ISA`), exactitud de `exp_v2` y ausencia de reducciones horizontales del hardware en AVX2.
use rutinas::{Isa, con_isa, isa, isa_hardware, isa_pedida, isas_disponibles};

#[test]
fn la_variable_baja_pero_no_sube() {
    for hw in [Isa::Escalar, Isa::Avx2, Isa::Avx512] {
        assert_eq!(isa_pedida(None, hw), hw);
        assert_eq!(isa_pedida(Some("auto"), hw), hw);
        assert_eq!(isa_pedida(Some("escalar"), hw), Isa::Escalar);
        assert_eq!(isa_pedida(Some(" AVX2 "), hw), Isa::Avx2.min(hw));
        assert_eq!(isa_pedida(Some("avx512"), hw), hw);
    }
}

#[test]
fn con_isa_fuerza_en_este_hilo_y_restaura() {
    let antes = isa();
    for i in isas_disponibles() {
        con_isa(i, || assert_eq!(isa(), i));
    }
    // pedir más de lo que hay deja lo que hay
    con_isa(Isa::Avx512, || assert_eq!(isa(), isa_hardware().min(Isa::Avx512)));
    assert_eq!(isa(), antes);
}

#[test]
fn sin_reducciones_horizontales_en_avx2() {
    for (n, src) in [
        ("avx2", include_str!("../src/avx2.rs")),
        ("densa/avx2", include_str!("../src/densa/avx2.rs")),
        ("depthwise/avx2", include_str!("../src/depthwise/avx2.rs")),
        ("conv3/avx2", include_str!("../src/conv3/avx2.rs")),
        ("rapido/avx2", include_str!("../../rapido/src/kernels/avx2.rs")),
    ] {
        let usos = src.lines().filter(|l| !l.trim_start().starts_with("//") && (l.contains("_mm256_hadd") || l.contains("reduce_"))).count();
        assert_eq!(usos, 0, "{n} usa reducciones horizontales del hardware");
    }
}

#[test]
fn exp_v2_precision() {
    if isa_hardware() < Isa::Avx2 {
        return;
    }
    let mut peor = 0.0f64;
    let mut x = -87.0f32;
    while x < 88.0 {
        let entrada: [f32; 16] = core::array::from_fn(|i| x + i as f32 * 0.00137);
        let mut e = [0.0f32; 16];
        // SAFETY: AVX2+FMA confirmados arriba; punteros a arreglos de 16 f32.
        unsafe { exp_avx2(entrada.as_ptr(), e.as_mut_ptr()) };
        for i in 0..16 {
            let v = entrada[i] as f64;
            if v > 88.0 {
                continue;
            }
            let rf = v.exp();
            if rf.is_finite() && rf > 1e-37 && rf < 3e38 {
                peor = peor.max(((e[i] as f64 - rf) / rf).abs());
            }
        }
        x += 0.0237;
    }
    assert!(peor < 1.3e-7, "error relativo máximo {peor:e}");
    println!("exp_v2: error relativo máximo {peor:e}");
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp_avx2(src: *const f32, dst: *mut f32) {
    use rutinas::avx2::*;
    // SAFETY: AVX2+FMA habilitados en esta función; `src` y `dst` admiten 16 f32.
    unsafe { v_storeu_ps(dst, rutinas::exp_v2(v_loadu_ps(src))) };
}
