//! Aislamiento entre trabajos. Cada prueba lanza procesos de `banco_aislamiento` y compara hashes bit a bit: el
//! veneno no cambia nada (H1), el orden, el vecino y el otro hilo tampoco (H2), un documento roto no deja su contenido en
//! los errores (H3), y el banco muerde cuando se le mete una lectura indebida.
//!
//! `TESELA_MODELOS=... AISL_DOCS=... TESELA_ISA=avx512 cargo test -p aislamiento --release --features banco -- --ignored --nocapture`
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

const CLASES: [&str; 5] = ["rec", "det", "uvdoc", "pagina", "paginapre"];
const BIN: &str = env!("CARGO_BIN_EXE_banco_aislamiento");

#[derive(Clone, Debug)]
struct Fila {
    etiqueta: String,
    doc: String,
    hash: String,
}

fn lanzar(a: &[&str], entorno: &[(&str, &str)]) -> std::process::Output {
    let mut c = Command::new(BIN);
    c.args(a);
    for (k, v) in entorno {
        c.env(k, v);
    }
    c.output().expect("no arranca banco_aislamiento")
}

fn correr(clase: &str, esc: &str, entorno: &[(&str, &str)]) -> Vec<Fila> {
    let s = lanzar(&[clase, esc], entorno);
    assert!(s.status.success(), "{clase} {esc} {entorno:?}: {:?}\n{}", s.status, String::from_utf8_lossy(&s.stderr));
    String::from_utf8_lossy(&s.stdout)
        .lines()
        .filter_map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            (c.len() == 5 && c[0] == "AISL").then(|| Fila { etiqueta: c[2].into(), doc: c[3].into(), hash: c[4].into() })
        })
        .collect()
}

fn n_docs() -> usize {
    let dir = std::env::var_os("AISL_DOCS").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../pagina/tests/fixtures"));
    std::fs::read_dir(dir).unwrap().flatten().filter(|e| matches!(e.path().extension().and_then(|x| x.to_str()), Some("png" | "jpg"))).count()
}

/// Los hashes de referencia: cada documento solo, en su propio proceso.
fn referencia(clase: &str) -> BTreeMap<String, String> {
    (0..n_docs())
        .flat_map(|i| correr(clase, &format!("solo:{i}"), &[]))
        .map(|f| (f.doc, f.hash))
        .collect()
}

fn comparar(clase: &str, r: &BTreeMap<String, String>, filas: &[Fila], malas: &mut Vec<String>) -> usize {
    for f in filas {
        if r.get(&f.doc) != Some(&f.hash) {
            malas.push(format!("{clase} {} {}: {} != {}", f.etiqueta, f.doc, &f.hash[..12], r.get(&f.doc).map_or("(sin ref)", |h| &h[..12])));
        }
    }
    filas.len()
}

fn cerrar(nombre: &str, comparadas: usize, malas: &[String]) {
    println!("{nombre}: {comparadas} salidas comparadas, {} distintas", malas.len());
    for m in malas.iter().take(40) {
        println!("  {m}");
    }
    assert!(malas.is_empty(), "{nombre}: {} salidas distintas de {comparadas}", malas.len());
}

/// H1: la salida no depende del contenido de lo no iniciado ni de lo reutilizado. Tres patrones: 00, FF (un NaN, que `max`
/// se traga) y 3F (un número normal, que nada descarta).
#[test]
#[ignore = "lanza procesos con los modelos"]
fn h1_el_veneno_no_cambia_ni_un_bit() {
    let (mut n, mut malas) = (0, Vec::new());
    for clase in CLASES {
        let r = referencia(clase);
        for p in ["00", "ff", "3f"] {
            let e = [("AISL_PATRON", p), ("AISL_ROCIAR", "1")];
            n += comparar(clase, &r, &correr(clase, "rot:0", &e), &mut malas);
            n += comparar(clase, &r, &correr(clase, "solo:0", &e), &mut malas);
            n += comparar(clase, &r, &correr(clase, "pares:5", &e), &mut malas);
        }
    }
    cerrar("H1", n, &malas);
}

/// H2: ni el orden, ni el documento anterior, ni el otro hilo cambian un bit.
#[test]
#[ignore = "lanza procesos con los modelos"]
fn h2_el_orden_y_el_vecino_no_cambian_ni_un_bit() {
    let (mut n, mut malas) = (0, Vec::new());
    for clase in CLASES {
        let r = referencia(clase);
        for k in 0..n_docs() {
            n += comparar(clase, &r, &correr(clase, &format!("rot:{k}"), &[]), &mut malas);
        }
        n += comparar(clase, &r, &correr(clase, "pares:7", &[]), &mut malas);
        n += comparar(clase, &r, &correr(clase, "hilos", &[]), &mut malas);
        if clase.starts_with("pagina") {
            for k in 0..3 {
                n += comparar(clase, &r, &correr(clase, &format!("lote:{k}"), &[]), &mut malas);
            }
        }
    }
    // La caché de líneas (opt-in) comparte lo leído entre documentos: la salida debe ser la misma que sin ella.
    let r = referencia("pagina");
    for esc in ["rot:0", "pares:7", "hilos"] {
        n += comparar("paginacache", &r, &correr("paginacache", esc, &[]), &mut malas);
    }
    cerrar("H2", n, &malas);
}

/// El banco muerde: con cada lectura indebida metida adrede, sale alguna diferencia. El sabotaje 1 es una lectura sin
/// iniciar de verdad (`memoria::ceros` sin poner a cero); 2, las filas fantasma del det sin recibir; 3, un tensor «en
/// ceros» que no lo está; 4, la salida del rec depende del final de un búfer de activación.
#[test]
#[ignore = "lanza procesos con los modelos"]
fn el_banco_muerde() {
    let mut informe = Vec::new();
    for (sab, clase, esc) in [("1", "pagina", "rot:0"), ("2", "det", "rot:0"), ("2", "det", "pares:5"), ("3", "uvdoc", "rot:0"), ("4", "rec", "rot:0")] {
        let r = referencia(clase);
        // Con veneno, entre dos patrones; sin veneno, contra el documento solo (el contenido de otro documento aparece).
        let mut por_patron: Vec<BTreeSet<String>> = Vec::new();
        for p in ["00", "ff", "3f"] {
            por_patron.push(correr(clase, esc, &[("AISL_PATRON", p), ("AISL_SABOTAJE", sab), ("AISL_ROCIAR", "1")]).into_iter().map(|f| f.doc + "|" + &f.hash).collect());
        }
        let veneno = por_patron.windows(2).map(|w| w[0].symmetric_difference(&w[1]).count()).sum::<usize>();
        let mut malas = Vec::new();
        let n = comparar(clase, &r, &correr(clase, esc, &[("AISL_SABOTAJE", sab)]), &mut malas);
        informe.push(format!("sabotaje {sab} ({clase} {esc}): {veneno} hashes distintos entre patrones; sin veneno {}/{n} distintas del documento solo", malas.len()));
        println!("{}", informe.last().unwrap());
        assert!(veneno > 0 || !malas.is_empty(), "el sabotaje {sab} no se detectó");
    }
}

/// H3: el contenido de un documento roto no sale ni en los errores ni en stderr, tampoco con la pila completa.
/// Ver `cruce_de_precision` en el banco. Sin AVX-512 BF16 las dos precisiones son la misma y no hay nada que cruzar.
#[test]
#[ignore = "lanza procesos con los modelos"]
fn h2_la_cache_del_rec_no_cruza_precisiones() {
    let s = lanzar(&["cruce", "x"], &[]);
    assert!(s.status.success(), "{}", String::from_utf8_lossy(&s.stdout));
}

#[test]
#[ignore = "lanza procesos con los modelos"]
fn h3_el_contenido_no_sale_por_los_errores() {
    let marca = "MARCA-SECRETA-7F3A";
    let s = lanzar(&["errores", "x"], &[("RUST_BACKTRACE", "full")]);
    let (o, e) = (String::from_utf8_lossy(&s.stdout), String::from_utf8_lossy(&s.stderr));
    println!("{o}");
    println!("stderr: {} bytes", e.len());
    assert!(s.status.success(), "{e}");
    assert!(!o.contains(marca), "la marca salió por los errores");
    assert!(!e.contains(marca), "la marca salió por stderr");
    let lote: Vec<&str> = o.lines().filter(|l| l.starts_with("AISLL")).collect();
    assert_eq!(lote.len(), 3);
    assert!(lote[0].ends_with("None") && lote[2].ends_with("None"), "el error de una página salió en otra: {lote:?}");
    assert!(!lote[1].ends_with("None"), "{lote:?}");
}
