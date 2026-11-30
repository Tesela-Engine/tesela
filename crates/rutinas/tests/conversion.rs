//! Las conversiones de diseño por mosaicos (con y sin hilos) coinciden con la definición escalar.
use rutinas::{c16_a_nchw, c16_a_nchw_par, nchw_a_c16, nchw_a_c16_par, tam_c16};

fn ref_a_c16(src: &[f32], c: usize, hw: usize) -> Vec<f32> {
    let nb = c.div_ceil(16);
    let mut d = vec![0.0f32; nb * hw * 16];
    for ch in 0..c {
        for p in 0..hw {
            d[(ch / 16) * hw * 16 + p * 16 + ch % 16] = src[ch * hw + p];
        }
    }
    d
}

#[test]
fn mosaicos_coinciden_con_la_definicion() {
    for &(c, h, w) in &[(1usize, 1usize, 1usize), (3, 5, 7), (16, 4, 4), (17, 13, 19), (48, 33, 31), (192, 122, 122), (35, 70, 80)] {
        let hw = h * w;
        let src: Vec<f32> = (0..c * hw).map(|i| (i % 251) as f32 + 1.0).collect();
        let esperado = ref_a_c16(&src, c, hw);
        for &hilos in &[1usize, 4] {
            let mut d = vec![f32::NAN; tam_c16(c, h, w)];
            nchw_a_c16_par(&src, c, h, w, &mut d, hilos).unwrap();
            assert_eq!(d, esperado, "{c}x{h}x{w} h{hilos}");
            let mut atras = vec![f32::NAN; c * hw];
            c16_a_nchw_par(&d, c, h, w, &mut atras, hilos).unwrap();
            assert_eq!(atras, src, "ida y vuelta {c}x{h}x{w} h{hilos}");
        }
        let mut d = vec![0.0f32; tam_c16(c, h, w)];
        nchw_a_c16(&src, c, h, w, &mut d).unwrap();
        assert_eq!(d, esperado);
        let mut atras = vec![0.0f32; c * hw];
        c16_a_nchw(&d, c, h, w, &mut atras).unwrap();
        assert_eq!(atras, src);
    }
}
