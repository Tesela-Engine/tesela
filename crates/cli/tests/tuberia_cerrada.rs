//! `tesela ... | head` no debe terminar con pánico (código 101): sale en silencio con 141 (o 0 si la salida cabía antes de cerrar).
#![cfg(unix)]

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::Duration;

#[test]
fn tuberia_cerrada_sale_en_silencio() {
    let mut hijo = Command::new(env!("CARGO_BIN_EXE_tesela"))
        .arg("--help")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // El lector cierra antes de que el hijo imprima: su println! recibe EPIPE.
    drop(hijo.stdout.take());
    std::thread::sleep(Duration::from_millis(50));
    let mut err = String::new();
    hijo.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    let st = hijo.wait().unwrap();
    assert!(!err.contains("panicked"), "no debe haber mensaje de pánico: {err}");
    assert!(st.code() == Some(141) || st.code() == Some(0), "código inesperado: {st:?}");
}
