//! La variable `TESELA_ISA` es la que el motor lee de verdad (`entorno::var("ISA")`): con `TESELA_ISA=avx2` la ISA activa de
//! todo el proceso es AVX2 (si el hardware la ofrece), y lo mismo con `escalar`. Sin la variable, la del hardware. Los
//! arneses que corren la suite por ISA (`herramientas/sanitizadores.sh`, el banco de aislamiento) dependen de este nombre.
use rutinas::{Isa, isa, isa_hardware, isa_pedida};

#[test]
fn la_variable_tesela_isa_fija_la_isa_activa() {
    let hw = isa_hardware();
    let pedida = std::env::var("TESELA_ISA").ok();
    let esperada = isa_pedida(pedida.as_deref(), hw);
    eprintln!("TESELA_ISA={:?} hardware={} activa={}", pedida, hw.nombre(), isa().nombre());
    assert_eq!(isa(), esperada);
    match pedida.as_deref() {
        Some("avx2") if hw >= Isa::Avx2 => assert_eq!(isa().nombre(), "avx2"),
        Some("escalar") => assert_eq!(isa(), Isa::Escalar),
        _ => {}
    }
}

#[test]
fn un_nombre_viejo_de_la_variable_no_cambia_la_isa() {
    // `isa_pedida` solo mira el valor que le pasa `entorno::var("ISA")`; otro nombre de variable no llega a ella.
    assert_eq!(isa_pedida(Some("avx2"), Isa::Avx512), Isa::Avx2);
    assert_eq!(isa_pedida(None, Isa::Avx512), Isa::Avx512);
    assert_eq!(isa_pedida(Some("avx512"), Isa::Avx2), Isa::Avx2);
}
