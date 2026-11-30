//! Pruebas del arranque: caché del rec compilado (acierto, corrupción, truncado, origen distinto), aviso de
//! dimensiones antes de decodificar y resultados iguales con trabajadores a demanda. Las que usan modelos se omiten si
//! `TESELA_MODELOS` no apunta a ellos.
use std::path::{Path, PathBuf};

use pagina::decod::leer_con;
use pagina::motor::{Config, procesar};
use rapido::{Origen, compilar_con_cache};

fn modelos() -> Option<PathBuf> {
    let d = PathBuf::from(entorno::var_os("MODELOS")?);
    d.join("latin_PP-OCRv5_rec_mobile.onnx").exists().then_some(d)
}

fn carpeta_tmp(nombre: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tesela_arranque_{nombre}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fixture(nombre: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(nombre).to_string_lossy().into_owned()
}

fn texto(r: &pagina::Resultado) -> Vec<(String, u32)> {
    r.paginas.iter().flat_map(|p| p.lineas.iter().map(|l| (l.texto.clone(), l.confianza.to_bits()))).collect()
}

#[test]
fn cache_acierta_y_da_el_mismo_plan_que_compilar() {
    let Some(m) = modelos() else { return };
    let bytes = std::fs::read(m.join("latin_PP-OCRv5_rec_mobile.onnx")).unwrap();
    let dir = carpeta_tmp("acierto");
    let ruta = dir.join("rec.mpc");
    let (p1, o1) = compilar_con_cache(&bytes, &ruta).unwrap();
    assert_eq!(o1, Origen::Fallo);
    let (p2, o2) = compilar_con_cache(&bytes, &ruta).unwrap();
    assert_eq!(o2, Origen::Acierto);
    assert_eq!(p1.n_pasos(), p2.n_pasos());
    // misma salida bit a bit para la misma entrada
    let w = 96;
    let x: Vec<f32> = (0..3 * 48 * w).map(|i| ((i * 31 % 255) as f32 / 255.0 - 0.5) * 2.0).collect();
    let (mut t1, mut t2) = (rapido::Trabajador::nuevo(&p1), rapido::Trabajador::nuevo(&p2));
    let a = p1.correr(&mut t1, &x, w).unwrap().to_vec();
    let b = p2.correr(&mut t2, &x, w).unwrap().to_vec();
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()), "el plan cargado difiere del compilado");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn cache_danado_truncado_o_de_otro_origen_se_descarta_y_se_reescribe() {
    let Some(m) = modelos() else { return };
    let bytes = std::fs::read(m.join("latin_PP-OCRv5_rec_mobile.onnx")).unwrap();
    let dir = carpeta_tmp("danos");
    let ruta = dir.join("rec.mpc");
    compilar_con_cache(&bytes, &ruta).unwrap();
    let bueno = std::fs::read(&ruta).unwrap();

    // 1) un byte cambiado en el cuerpo
    let mut malo = bueno.clone();
    let i = malo.len() / 2;
    malo[i] ^= 0x40;
    std::fs::write(&ruta, &malo).unwrap();
    assert!(matches!(compilar_con_cache(&bytes, &ruta).unwrap().1, Origen::Descartado(_)));
    assert_eq!(compilar_con_cache(&bytes, &ruta).unwrap().1, Origen::Acierto, "tras descartar debe reescribirse");

    // 2) truncado, en varios puntos (incluida la cabecera)
    for corte in [0usize, 5, 20, 60, bueno.len() / 3, bueno.len() - 1] {
        std::fs::write(&ruta, &bueno[..corte]).unwrap();
        assert!(matches!(compilar_con_cache(&bytes, &ruta).unwrap().1, Origen::Descartado(_)), "corte {corte}");
    }

    // 3) basura que empieza con la magia
    let mut basura = vec![0xA5u8; 4096];
    basura[..8].copy_from_slice(b"MOTORPLN");
    std::fs::write(&ruta, &basura).unwrap();
    assert!(matches!(compilar_con_cache(&bytes, &ruta).unwrap().1, Origen::Descartado(_)));

    // 4) un caché válido pero de otro .onnx (se simula cambiando un byte del origen)
    let mut otro = bytes.clone();
    let k = otro.len() - 1;
    otro[k] ^= 1;
    std::fs::write(&ruta, &bueno).unwrap();
    match compilar_con_cache(&otro, &ruta) {
        Ok((_, Origen::Descartado(motivo))) => assert!(motivo.contains("sha256"), "{motivo}"),
        Ok((_, o)) => panic!("no debió usar el caché de otro origen: {o:?}"),
        Err(_) => {} // el .onnx alterado puede no ser decodificable: tampoco se ejecutó el caché
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn leer_con_avisa_las_dimensiones_antes_de_decodificar() {
    let mut vistas = Vec::new();
    let img = leer_con(Path::new(&fixture("texto.png")), &mut |alto, ancho| {
        vistas.push((alto, ancho));
        Ok(())
    }).unwrap();
    assert_eq!(vistas, vec![(img.alto, img.ancho)]);
    // un archivo que no se puede decodificar no avisa
    let dir = carpeta_tmp("aviso");
    let malo = dir.join("x.png");
    std::fs::write(&malo, b"\x89PNG\r\n\x1a\nbasura").unwrap();
    let mut n = 0;
    assert!(leer_con(&malo, &mut |_, _| {
        n += 1;
        Ok(())
    }).is_err());
    assert_eq!(n, 0);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn trabajadores_a_demanda_y_cache_dan_el_mismo_texto() {
    let Some(m) = modelos() else { return };
    let rutas = vec![fixture("texto.png")];
    let mut base = Config::nueva(m.clone());
    base.cache = None;
    base.precision = rapido::Precision::F32; // el caché de planes solo guarda f32
    base.trabajadores = 1;
    let r1 = procesar(&base, &rutas).unwrap();
    assert!(r1.paginas[0].error.is_none());
    let mut varios = base.clone();
    varios.trabajadores = 8;
    let r8 = procesar(&varios, &rutas).unwrap();
    assert_eq!(texto(&r1), texto(&r8), "1 trabajador y 8 a demanda deben coincidir");
    let dir = carpeta_tmp("pagina");
    let mut con_cache = varios.clone();
    con_cache.cache = Some(dir.clone());
    let a = procesar(&con_cache, &rutas).unwrap();
    let b = procesar(&con_cache, &rutas).unwrap();
    assert_eq!(texto(&r1), texto(&a));
    assert_eq!(texto(&r1), texto(&b));
    assert!(dir.join("latin_PP-OCRv5_rec_mobile.mpc").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn un_rec_ausente_es_error_y_no_cuelga() {
    let dir = carpeta_tmp("sinrec");
    let mut cfg = Config::nueva(dir.clone());
    cfg.cache = None;
    let r = procesar(&cfg, &[fixture("texto.png")]);
    assert!(r.is_err(), "sin el modelo del rec debe devolver Err");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn motor_cache_apaga_fija_o_deja_el_defecto() {
    use pagina::motor::cache_de_valor;
    let d = Some(PathBuf::from("defecto"));
    assert_eq!(cache_de_valor(None, d.clone()), d);
    assert_eq!(cache_de_valor(None, None), None);
    for apaga in ["", "0", "off", "OFF", " no "] {
        assert_eq!(cache_de_valor(Some(apaga.into()), d.clone()), None, "{apaga:?}");
    }
    assert_eq!(cache_de_valor(Some("/x/planes".into()), None), Some(PathBuf::from("/x/planes")));
}

#[test]
fn precision_int8_sin_lateral_cae_a_f32_sin_error_y_bf16_responde() {
    let Some(m) = modelos() else { return };
    let rutas = vec![fixture("texto.png")];
    let mut base = Config::nueva(m.clone());
    base.trabajadores = 1;
    base.cache = None;
    base.precision = rapido::Precision::F32;
    let f32_ = procesar(&base, &rutas).unwrap();
    // INT8 con un archivo lateral inexistente: todo en f32, mismo texto bit a bit
    let mut int8 = base.clone();
    int8.precision = rapido::Precision::Int8;
    int8.lateral_int8 = Some(std::env::temp_dir().join("no_existe_o8g.int8"));
    let r = procesar(&int8, &rutas).unwrap();
    assert_eq!(texto(&r), texto(&f32_));
    // bf16 devuelve texto de la misma página (sin error)
    let mut bf = base.clone();
    bf.precision = rapido::Precision::Bf16;
    let r = procesar(&bf, &rutas).unwrap();
    assert!(r.paginas.iter().all(|p| p.error.is_none()));
}

#[test]
fn precision_por_defecto_es_bf16_solo_con_avx512_bf16_y_lo_pedido_manda() {
    use pagina::motor::precision_por_defecto;
    let esperada = if rutinas::hay_bf16() { rapido::Precision::Bf16 } else { rapido::Precision::F32 };
    assert_eq!(precision_por_defecto(None), esperada);
    assert_eq!(precision_por_defecto(Some(rapido::Precision::F32)), rapido::Precision::F32);
    assert_eq!(precision_por_defecto(Some(rapido::Precision::Int8)), rapido::Precision::Int8);
}

#[test]
fn bf16_pedido_sin_avx512_bf16_da_el_mismo_texto_que_f32() {
    // con TESELA_ISA=avx2 (o sin la extensión) bf16 cae a f32 sin error; con ella, solo se exige que responda
    let Some(m) = modelos() else { return };
    let rutas = vec![fixture("texto.png")];
    let mut a = Config::nueva(m);
    a.trabajadores = 1;
    a.cache = None;
    a.precision = rapido::Precision::F32;
    let f = procesar(&a, &rutas).unwrap();
    a.precision = rapido::Precision::Bf16;
    let b = procesar(&a, &rutas).unwrap();
    assert!(b.paginas.iter().all(|p| p.error.is_none()));
    if !rutinas::hay_bf16() {
        assert_eq!(texto(&b), texto(&f));
    }
}
