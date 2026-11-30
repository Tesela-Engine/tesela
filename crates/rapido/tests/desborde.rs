//! los `assert!` de tamaño de los núcleos del rec multiplicaban sin comprobar; en release un producto que
//! desborda envolvía a 0 y el núcleo `unsafe` recorría la geometría absurda fuera de los slices. Ahora deben fallar
//! con pánico (que es seguro) antes de llegar al código `unsafe`.
use rapido::kernels::*;

const G: usize = 1 << 62;

#[test]
#[should_panic]
fn afin_que_desborda() {
    afin(&mut [], G, 4, &[], &[]);
}

#[test]
#[should_panic]
fn gap_que_desborda() {
    gap(&[], G, 4, &mut []);
}

#[test]
#[should_panic]
fn layernorm_que_desborda() {
    layernorm(&[], &mut [], G, 4, 16, &[], &[], 1e-5);
}

#[test]
#[should_panic]
fn atencion_que_desborda() {
    atencion(&[], &mut [], G, 1, 8, 1.0, &mut []);
}

#[test]
#[should_panic]
fn softmax_que_desborda() {
    softmax_salida(&[], &mut [], 1, G, 16, &mut [0.0; 16]);
}

#[test]
#[should_panic]
#[cfg(target_arch = "x86_64")]
fn avgpool_nucleo_mayor_que_la_imagen() {
    if !hay_avx512() {
        panic!("sin AVX-512: el caso no aplica");
    }

    avgpool(&[0.0; 16], 1, 1, 1, 2, 1, 2, 1, &mut []);
}
