//! las copias parcheadas de `terceros/` son el `.crate` publicado (sha256 fijado) más
//! su parche versionado. `terceros/regenerar.sh --verificar` lo comprueba byte a byte (un byte cambiado, un archivo de
//! más o un fin de línea distinto dan «DIFIERE»), pero solo corría a mano: una copia alterada pasaba la suite. Esta prueba
//! lo corre. Sin red: si el `.crate` no está en la caché de cargo o no hay bash, se salta con aviso.
use std::path::{Path, PathBuf};
use std::process::Command;

const CRATES: &[&str] = &["png-0.18.1.crate", "zune-jpeg-0.5.15.crate"];

fn bash() -> Option<PathBuf> {
    // En Windows, `bash` del PATH puede ser el de WSL (otro sistema de archivos): solo el de Git.
    let candidatos: &[&str] = if cfg!(windows) { &[r"C:\Program Files\Git\bin\bash.exe"] } else { &["/bin/bash", "/usr/bin/bash"] };
    candidatos.iter().map(PathBuf::from).find(|p| p.is_file())
}

fn en_cache(nombre: &str) -> bool {
    let Some(casa) = std::env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(|h| Path::new(&h).join(".cargo")))
    else {
        return false;
    };
    std::fs::read_dir(casa.join("registry").join("cache")).map(|d| d.flatten().any(|r| r.path().join(nombre).is_file())).unwrap_or(false)
}

#[test]
fn las_copias_de_terceros_son_el_crate_publicado_mas_su_parche() {
    let guion = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../terceros/regenerar.sh");
    let Some(bash) = bash() else {
        eprintln!("sin bash de Git: no se verifica terceros/");
        return;
    };
    if let Some(falta) = CRATES.iter().find(|c| !en_cache(c)) {
        eprintln!("{falta} no está en la caché de cargo (y la prueba no baja nada): no se verifica terceros/");
        return;
    }
    let s = Command::new(bash).arg(&guion).arg("--verificar").output().expect("lanzar regenerar.sh");
    let texto = String::from_utf8_lossy(&s.stdout);
    assert!(s.status.success(), "terceros/ no es el .crate + parche:\n{texto}\n{}", String::from_utf8_lossy(&s.stderr));
    assert_eq!(texto.matches("igual al .crate + parche").count(), CRATES.len(), "{texto}");
}
