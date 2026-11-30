//!revisión: `banco_conv` y `banco_kernel` son seguras, así que con entradas hostiles devuelven error y no tocan memoria
//! (antes: productos que envolvían en release, B f16 sin comprobar y CPU sin BF16 -> lectura/escritura fuera de rango).
#![cfg(target_arch = "x86_64")]
use rutinas::*;

#[test]
fn banco_conv_rechaza_desborde_y_tamanos() {
    let a = vec![0f32; 8];
    let mut out = vec![0u16; 64];
    // m·k envuelve a 2 (m = 2^63 + 1, k = 2): antes pasaba la comprobación y leía fuera de A.
    assert!(banco_conv((1usize << 63) + 1, 2, &a, &mut out, 1).is_err());
    assert!(banco_conv(usize::MAX, 1, &a, &mut out, 1).is_err());
    // salida corta
    assert!(banco_conv(4, 2, &a, &mut out[..8], 1).is_err());
}

#[test]
fn banco_kernel_rechaza_desborde_f16_y_tamanos() {
    let (k, n) = (4usize, 32usize);
    let b = vec![0.5f32; k * n];
    let abf = vec![0u16; 64];
    let mut c = vec![0f32; 64];
    // B f16 (bf = false): antes se leía como bf16 y se salía de los paneles.
    // (sin f16 en esta ISA, el empaquetado f32 también tiene bf = false y debe rechazarse igual)
    let no_bf16 = empaquetar_b_f16(k, n, &b).or_else(|| empaquetar_b(k, n, &b));
    if let Some(bp) = no_bf16 {
        assert!(banco_kernel(2, &abf, &bp, &mut c, 1).is_err());
    }
    if let Some(bp) = empaquetar_b_bf16(k, n, &b) {
        // m·kpad y m·n envuelven: antes escribía fuera de C.
        assert!(banco_kernel((1usize << 62) + 1, &abf, &bp, &mut c, 1).is_err());
        assert!(banco_kernel(usize::MAX, &abf, &bp, &mut c, 1).is_err());
        assert!(banco_kernel(1000, &abf, &bp, &mut c, 1).is_err());
        // caso válido: coincide con el lote
        let (m, kpad) = (3usize, k);
        let a = vec![0.25f32; m * k];
        let mut abf = vec![0u16; m * kpad + 32];
        banco_conv(m, k, &a, &mut abf, 1).unwrap();
        let mut c1 = vec![0f32; m * n];
        banco_kernel(m, &abf, &bp, &mut c1, 1).unwrap();
        let mut c2 = vec![0f32; m * n];
        sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut c2, 1).unwrap();
        assert_eq!(c1, c2);
    }
}
