//! Pruebas de robustez del caché de planes: manipulación con y sin la clave, otra compilación del motor, otra
//! ISA, carreras entre escritores y lectores, archivos que no son regulares o enormes, y fallos de escritura. Las que usan
//! el rec real se omiten si `TESELA_MODELOS` no apunta a él.
use std::path::{Path, PathBuf};

use rapido::cache::{Clave, contenido_cache, cuerpo_de, leer_plan, refirmar};
use rapido::{Origen, Plan, Trabajador, compilar, compilar_con_cache_y_clave};

const CLAVE: Clave = [0x5A; 32];

fn rec() -> Option<Vec<u8>> {
    let d = PathBuf::from(entorno::var_os("MODELOS")?);
    std::fs::read(d.join("latin_PP-OCRv5_rec_mobile.onnx")).ok()
}

fn carpeta(nombre: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tesela_cache_adversarial_{nombre}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn entrada(w: usize) -> Vec<f32> {
    (0..3 * 48 * w).map(|i| ((i * 31 % 255) as f32 / 255.0 - 0.5) * 2.0).collect()
}

fn bits(plan: &Plan, w: usize) -> Vec<u32> {
    let mut t = Trabajador::nuevo(plan);
    plan.correr(&mut t, &entrada(w), w).unwrap().iter().map(|v| v.to_bits()).collect()
}

fn es_descartado(o: &Origen) -> bool {
    matches!(o, Origen::Descartado(_))
}

fn temporales(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().contains(".tmp-")).count()
}

#[test]
fn acierto_da_el_mismo_plan_bit_a_bit() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("acierto");
    let ruta = dir.join("rec.mpc");
    let (p1, o1) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
    assert_eq!(o1, Origen::Fallo);
    let (p2, o2) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
    assert_eq!(o2, Origen::Acierto);
    for w in [8usize, 37, 320, 901] {
        assert_eq!(bits(&p1, w), bits(&p2, w), "w={w}");
    }
    assert_eq!(temporales(&dir), 0);
    let _ = std::fs::remove_dir_all(dir);
}

/// Sin la clave: cualquier byte cambiado (cabecera, HMAC o cuerpo) o una clave distinta (otro usuario) se descarta.
#[test]
fn sin_la_clave_ningun_cambio_pasa() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("sin_clave");
    let ruta = dir.join("rec.mpc");
    let bueno = contenido_cache(&bytes, &CLAVE).unwrap();
    let n = bueno.len();
    let mut posiciones: Vec<usize> = (0..200.min(n)).collect();
    posiciones.extend((0..64).map(|i| 200 + (n - 200) * i / 64));
    posiciones.push(n - 1);
    let mut descartados = 0;
    for &p in &posiciones {
        let mut m = bueno.clone();
        m[p] ^= 0x01;
        std::fs::write(&ruta, &m).unwrap();
        let (_, o) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
        assert!(es_descartado(&o), "posición {p}: {o:?}");
        descartados += 1;
    }
    // el caché intacto, leído con otra clave
    std::fs::write(&ruta, &bueno).unwrap();
    let (_, o) = compilar_con_cache_y_clave(&bytes, &ruta, &[0xA5; 32]).unwrap();
    match o {
        Origen::Descartado(m) => assert!(m.contains("HMAC"), "{m}"),
        o => panic!("otra clave no debe acertar: {o:?}"),
    }
    eprintln!("sin clave: {descartados} cambios de un bit, todos descartados");
    let _ = std::fs::remove_dir_all(dir);
}

/// Con la clave (el peor caso: el propio usuario o quien la robó): cuerpos mutados y re-firmados. Nada entra en pánico,
/// ni al cargar ni al correr el plan aceptado.
#[test]
fn con_la_clave_el_cuerpo_mutado_no_panica() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("con_clave");
    let ruta = dir.join("rec.mpc");
    let bueno = contenido_cache(&bytes, &CLAVE).unwrap();
    let mut estado = 0x9E37_79B9_7F4A_7C15u64;
    let mut azar = |n: usize| {
        estado ^= estado << 13;
        estado ^= estado >> 7;
        estado ^= estado << 17;
        (estado % n as u64) as usize
    };
    let (mut aciertos, mut descartes) = (0, 0);
    for i in 0..300 {
        let mut m = bueno.clone();
        // la mitad de las mutaciones en los primeros 4 KB del cuerpo (estructura del primer paso), el resto en todo él
        let inicio = 200;
        let tramo = if i % 2 == 0 { 4096 } else { m.len() - inicio };
        for _ in 0..1 + azar(3) {
            let p = inicio + azar(tramo);
            let v = [0u8, 1, 0x10, 0x7F, 0x80, 0xFF][azar(6)];
            m[p] = v;
        }
        assert!(refirmar(&mut m, &CLAVE));
        std::fs::write(&ruta, &m).unwrap();
        let r = std::panic::catch_unwind(|| compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE));
        let (plan, o) = r.expect("pánico al cargar un caché re-firmado").unwrap();
        if o == Origen::Acierto {
            aciertos += 1;
            for w in [8usize, 64] {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut t = Trabajador::nuevo(&plan);
                    plan.correr(&mut t, &entrada(w), w).is_ok()
                }));
                assert!(r.is_ok(), "pánico al correr un plan re-firmado (mutación {i}, w={w})");
            }
        } else {
            descartes += 1;
        }
    }
    eprintln!("con clave: {aciertos} aceptados (pesos cambiados, corren sin pánico), {descartes} descartados");
    let _ = std::fs::remove_dir_all(dir);
}

/// Un caché de otra compilación del motor o de otro formato se descarta aunque esté bien firmado.
#[test]
fn otra_version_u_otro_formato_se_descarta() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("version");
    let ruta = dir.join("rec.mpc");
    let bueno = contenido_cache(&bytes, &CLAVE).unwrap();
    // la huella va al final del texto del motor (cabecera: magia 8, formato 4, largo 8, texto)
    let largo = u64::from_le_bytes(bueno[12..20].try_into().unwrap()) as usize;
    let mut otra = bueno.clone();
    let ultimo = 20 + largo - 1;
    otra[ultimo] = if otra[ultimo] == b'0' { b'1' } else { b'0' };
    // no hace falta re-firmar: la versión se compara antes del HMAC
    std::fs::write(&ruta, &otra).unwrap();
    match compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap().1 {
        Origen::Descartado(m) => assert!(m.contains("otra compilación"), "{m}"),
        o => panic!("{o:?}"),
    }
    let mut viejo = bueno.clone();
    viejo[8..12].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&ruta, &viejo).unwrap();
    match compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap().1 {
        Origen::Descartado(m) => assert!(m.contains("formato"), "{m}"),
        o => panic!("{o:?}"),
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// El contenido del caché no depende de la ISA, y un caché escrito con una ISA, cargado con otra, da bit a bit lo mismo
/// que compilar con esa otra.
#[test]
fn cache_igual_en_toda_isa() {
    let Some(bytes) = rec() else { return };
    let isas = rutinas::isas_disponibles();
    let cuerpos: Vec<Vec<u8>> = isas.iter().map(|&i| rutinas::con_isa(i, || cuerpo_de(&compilar(&bytes).unwrap()).unwrap())).collect();
    assert!(cuerpos.iter().all(|c| *c == cuerpos[0]), "el cuerpo cambia con la ISA");
    let cuerpo = &cuerpos[cuerpos.len() - 1]; // escrito con la ISA más alta
    for &i in &isas {
        rutinas::con_isa(i, || {
            let cargado = leer_plan(cuerpo).unwrap();
            let fresco = compilar(&bytes).unwrap();
            for w in [8usize, 320] {
                assert_eq!(bits(&cargado, w), bits(&fresco, w), "{i:?} w={w}");
            }
        });
    }
    eprintln!("ISA probadas: {isas:?}");
}

/// Escritores y lectores a la vez sobre el mismo archivo, más un escritor hostil que deja archivos a medias: nadie entra
/// en pánico, todo plan devuelto da lo mismo que compilar, y al final no quedan temporales.
#[test]
fn carreras_entre_escritores_y_lectores() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("carreras");
    let ruta = dir.join("rec.mpc");
    let referencia = bits(&compilar(&bytes).unwrap(), 64);
    let bueno = contenido_cache(&bytes, &CLAVE).unwrap();
    let fin = std::sync::atomic::AtomicBool::new(false);
    let cuentas = std::thread::scope(|s| {
        let hostil = s.spawn(|| {
            let mut k = 0usize;
            while !fin.load(std::sync::atomic::Ordering::Relaxed) {
                // escritura NO atómica, como un proceso que muere a mitad (o un escritor sin el temporal)
                let corte = (k * 7919) % bueno.len();
                let _ = std::fs::write(&ruta, &bueno[..corte]);
                k += 1;
                std::thread::yield_now();
            }
            k
        });
        let hs: Vec<_> = (0..8)
            .map(|_| {
                s.spawn(|| {
                    let mut origenes = [0usize; 3];
                    for _ in 0..6 {
                        let (plan, o) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
                        assert_eq!(bits(&plan, 64), referencia, "un lector recibió un plan distinto ({o:?})");
                        origenes[match o {
                            Origen::Acierto => 0,
                            Origen::Fallo => 1,
                            _ => 2,
                        }] += 1;
                    }
                    origenes
                })
            })
            .collect();
        let r: Vec<[usize; 3]> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        fin.store(true, std::sync::atomic::Ordering::Relaxed);
        (r, hostil.join().unwrap())
    });
    let total = cuentas.0.iter().fold([0usize; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
    eprintln!("carreras: aciertos {}, fallos {}, descartes {}; escrituras hostiles {}", total[0], total[1], total[2], cuentas.1);
    // sin el escritor hostil, el siguiente acierta y no quedan temporales
    let _ = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
    assert_eq!(compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap().1, Origen::Acierto);
    assert_eq!(temporales(&dir), 0, "quedaron temporales");
    let _ = std::fs::remove_dir_all(dir);
}

/// Una carpeta en lugar del archivo, un archivo enorme y una carpeta del caché imposible de crear: se compila igual, no
/// se lee el archivo enorme y no quedan temporales.
#[test]
fn archivos_raros_y_escritura_fallida() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("raros");
    let ruta = dir.join("rec.mpc");
    std::fs::create_dir_all(&ruta).unwrap();
    let (_, o) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
    assert!(es_descartado(&o), "{o:?}");
    std::fs::remove_dir_all(&ruta).unwrap();

    let f = std::fs::File::create(&ruta).unwrap();
    f.set_len((256u64 << 20) + 1).unwrap();
    drop(f);
    let t = std::time::Instant::now();
    match compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap().1 {
        Origen::Descartado(m) => assert!(m.contains("tamaño"), "{m}"),
        o => panic!("{o:?}"),
    }
    eprintln!("archivo de 256 MB + 1 descartado en {:.1} ms (sin leerlo)", t.elapsed().as_secs_f64() * 1e3);

    // la «carpeta» del caché es un archivo: no se puede escribir, se compila igual
    let archivo = dir.join("soy_archivo");
    std::fs::write(&archivo, b"x").unwrap();
    let (_, o) = compilar_con_cache_y_clave(&bytes, &archivo.join("rec.mpc"), &CLAVE).unwrap();
    assert!(matches!(o, Origen::Fallo | Origen::Descartado(_)), "{o:?}");
    assert_eq!(temporales(&dir), 0);
    let _ = std::fs::remove_dir_all(dir);
}

/// El rec real cabe con holgura en los topes del caché (pasos, flotantes por columna).
#[test]
fn el_rec_real_cabe_en_los_topes() {
    let Some(bytes) = rec() else { return };
    let plan = compilar(&bytes).unwrap();
    let cuerpo = cuerpo_de(&plan).unwrap();
    let por_columna = rapido::cache::flotantes_por_columna_de(&cuerpo).expect("el cuerpo real debe ser válido");
    eprintln!("rec real: {} pasos, cuerpo {} bytes, {por_columna} flotantes por columna (tope 65536)", plan.n_pasos(), cuerpo.len());
    assert!(por_columna * 4 < 1 << 16);
}

#[test]
fn un_plan_bf16_no_se_guarda_como_f32() {
    let Some(bytes) = rec() else { return };
    if !rutinas::hay_bf16() {
        return; // sin AVX512_BF16 (o con TESELA_ISA más bajo) el plan bf16 queda en f32 y sí se puede volcar
    }
    let plan = rapido::compilar_con(&bytes, rapido::Precision::Bf16).unwrap();
    let e = cuerpo_de(&plan).expect_err("un plan bf16 no debe volcarse");
    assert!(format!("{e:?}").contains("f32"), "{e:?}");
}

/// varios PROCESOS (no hilos: otro PID, otro contador de temporales, otra semilla) escriben y leen el mismo caché a la
/// vez. Cada hijo es este mismo binario de pruebas relanzado con `TESELA_HIJO_CACHE`; ninguno recibe un plan distinto, y al
/// final el caché acierta y no quedan temporales.
#[test]
fn procesos_escribiendo_a_la_vez() {
    let Some(bytes) = rec() else { return };
    if let Some(ruta) = std::env::var_os("TESELA_HIJO_CACHE") {
        let ruta = PathBuf::from(ruta);
        let referencia = bits(&compilar(&bytes).unwrap(), 64);
        for _ in 0..6 {
            let (plan, o) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
            assert_eq!(bits(&plan, 64), referencia, "un proceso recibió un plan distinto ({o:?})");
            println!("origen {o:?}");
        }
        return;
    }
    let dir = carpeta("procesos");
    let ruta = dir.join("rec.mpc");
    let yo = std::env::current_exe().unwrap();
    let hijos: Vec<_> = (0..4)
        .map(|_| {
            std::process::Command::new(&yo)
                .args(["--exact", "procesos_escribiendo_a_la_vez", "--nocapture", "--test-threads", "1"])
                .env("TESELA_HIJO_CACHE", &ruta)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut origenes = std::collections::BTreeMap::<String, usize>::new();
    // libtest escribe «test ... » sin salto de línea antes de la salida del hijo: la primera línea viene pegada.
    for h in hijos {
        let s = h.wait_with_output().unwrap();
        assert!(s.status.success(), "un proceso hijo falló: {}", String::from_utf8_lossy(&s.stdout));
        for l in String::from_utf8_lossy(&s.stdout).lines().filter_map(|l| l.split_once("origen ").map(|(_, o)| o)) {
            *origenes.entry(l.split('(').next().unwrap_or(l).to_string()).or_default() += 1;
        }
    }
    eprintln!("procesos: {origenes:?}");
    assert_eq!(origenes.values().sum::<usize>(), 24, "{origenes:?}");
    assert_eq!(compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap().1, Origen::Acierto);
    assert_eq!(temporales(&dir), 0, "quedaron temporales");
    let _ = std::fs::remove_dir_all(dir);
}

/// otro usuario planta en la ruta del caché un enlace simbólico a un archivo de la víctima, o una junction a una
/// carpeta de la víctima. El caché se lee a través del enlace (el HMAC lo descarta sin filtrar nada), y el renombrado
/// final reemplaza el ENLACE, nunca escribe en lo que apunta.
#[test]
fn un_enlace_o_junction_en_el_destino_no_se_sigue_al_escribir() {
    let Some(bytes) = rec() else { return };
    let dir = carpeta("enlace_destino");
    let victima = dir.join("victima.bin");
    std::fs::write(&victima, b"INTACTA").unwrap();
    let ruta = dir.join("rec.mpc");
    #[cfg(windows)]
    let plantado = std::os::windows::fs::symlink_file(&victima, &ruta).is_ok();
    #[cfg(unix)]
    let plantado = std::os::unix::fs::symlink(&victima, &ruta).is_ok();
    if plantado {
        let (_, o) = compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap();
        assert!(es_descartado(&o), "{o:?}");
        assert_eq!(std::fs::read(&victima).unwrap(), b"INTACTA");
        assert!(std::fs::symlink_metadata(&ruta).unwrap().is_file(), "el enlace debía quedar reemplazado por el caché");
        assert_eq!(compilar_con_cache_y_clave(&bytes, &ruta, &CLAVE).unwrap().1, Origen::Acierto);
    } else {
        eprintln!("sin privilegio para enlaces simbólicos: se prueba solo la junction");
    }
    #[cfg(windows)]
    {
        let carpeta_victima = dir.join("carpeta_victima");
        std::fs::create_dir_all(&carpeta_victima).unwrap();
        let ruta_j = dir.join("rec_j.mpc");
        let ok = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(&ruta_j).arg(&carpeta_victima).output().unwrap();
        assert!(ok.status.success(), "mklink /J: {}", String::from_utf8_lossy(&ok.stderr));
        let (_, o) = compilar_con_cache_y_clave(&bytes, &ruta_j, &CLAVE).unwrap();
        assert!(es_descartado(&o), "{o:?}");
        assert_eq!(std::fs::read_dir(&carpeta_victima).unwrap().count(), 0, "se escribió dentro de la carpeta de la víctima");
        let _ = std::fs::remove_dir(&ruta_j);
    }
    assert_eq!(temporales(&dir), 0, "quedaron temporales");
    let _ = std::fs::remove_dir_all(dir);
}
