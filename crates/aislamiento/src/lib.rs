//! Banco de aislamiento entre trabajos. Todo está en el binario `banco_aislamiento` y en sus pruebas, que solo
//! existen con la característica `banco`: `cargo test -p aislamiento --release --features banco -- --ignored`.
#![forbid(unsafe_code)]
