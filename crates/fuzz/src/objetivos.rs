//! Objetivos del fuzzer: una frontera de entrada cada uno.
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;

use crate::Objetivo;
use crate::mutar::{self, Azar};
use onnx::Message;
use onnx::proto::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto, TypeProto, ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension::Value as ValorDim},
    type_proto::{Tensor as TipoTensor, Value as ValorTipo},
};

pub(crate) fn modelos() -> PathBuf {
    PathBuf::from(entorno::carpeta_modelos().to_string_lossy().into_owned())
}

fn leer_modelo(nombre: &str) -> Option<Vec<u8>> {
    std::fs::read(modelos().join(nombre)).ok()
}

fn info(nombre: &str, dims: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: Some(nombre.into()),
        r#type: Some(TypeProto {
            value: Some(ValorTipo::TensorType(TipoTensor {
                elem_type: Some(1),
                shape: Some(TensorShapeProto {
                    dim: dims.iter().map(|&d| Dimension { value: Some(ValorDim::DimValue(d)), ..Default::default() }).collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn ini_f32(nombre: &str, dims: &[i64], v: f32) -> TensorProto {
    let n: i64 = dims.iter().product();
    TensorProto {
        name: Some(nombre.into()),
        dims: dims.to_vec(),
        data_type: Some(1),
        raw_data: Some((0..n).flat_map(|i| (v + i as f32 * 0.01).to_le_bytes()).collect()),
        ..Default::default()
    }
}

fn ini_i64(nombre: &str, v: &[i64]) -> TensorProto {
    TensorProto {
        name: Some(nombre.into()),
        dims: vec![v.len() as i64],
        data_type: Some(7),
        raw_data: Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        ..Default::default()
    }
}

fn ints(nombre: &str, v: &[i64]) -> AttributeProto {
    AttributeProto { name: Some(nombre.into()), r#type: Some(7), ints: v.to_vec(), ..Default::default() }
}

fn entero(nombre: &str, v: i64) -> AttributeProto {
    AttributeProto { name: Some(nombre.into()), r#type: Some(2), i: Some(v), ..Default::default() }
}

fn nodo(op: &str, ent: &[&str], sal: &[&str], attrs: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: Some(op.into()),
        input: ent.iter().map(|s| s.to_string()).collect(),
        output: sal.iter().map(|s| s.to_string()).collect(),
        attribute: attrs,
        ..Default::default()
    }
}

fn modelo(nodos: Vec<NodeProto>, inis: Vec<TensorProto>, x: &[i64]) -> Vec<u8> {
    ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }],
        graph: Some(GraphProto {
            node: nodos,
            initializer: inis,
            input: vec![info("x", x)],
            output: vec![info("y", &[])],
            name: Some("g".into()),
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

/// Modelos sintéticos chicos que cubren las operaciones con atributos de forma (conv, pool, reshape, slice, etc.).
fn modelos_sinteticos() -> Vec<Vec<u8>> {
    vec![
        modelo(
            vec![nodo(
                "Conv",
                &["x", "w", "b"],
                &["y"],
                vec![ints("kernel_shape", &[3, 3]), ints("pads", &[1, 1, 1, 1]), ints("strides", &[2, 2]), ints("dilations", &[1, 1]), entero("group", 1)],
            )],
            vec![ini_f32("w", &[4, 2, 3, 3], 0.1), ini_f32("b", &[4], 0.0)],
            &[1, 2, 8, 8],
        ),
        modelo(
            vec![
                nodo("MaxPool", &["x"], &["p"], vec![ints("kernel_shape", &[2, 2]), ints("strides", &[2, 2])]),
                nodo("Reshape", &["p", "s"], &["y"], vec![]),
            ],
            vec![ini_i64("s", &[1, -1])],
            &[1, 2, 8, 8],
        ),
        modelo(
            vec![
                nodo("Shape", &["x"], &["sh"], vec![]),
                nodo("Gather", &["sh", "i"], &["g"], vec![entero("axis", 0)]),
                nodo("Slice", &["x", "st", "en", "ax"], &["s"], vec![]),
                nodo("Transpose", &["s"], &["t"], vec![ints("perm", &[0, 2, 1, 3])]),
                nodo("Concat", &["t", "t"], &["y"], vec![entero("axis", 1)]),
            ],
            vec![ini_i64("i", &[2]), ini_i64("st", &[0]), ini_i64("en", &[4]), ini_i64("ax", &[2])],
            &[1, 2, 8, 8],
        ),
        modelo(
            vec![
                nodo("GlobalAveragePool", &["x"], &["a"], vec![]),
                nodo("Mul", &["x", "a"], &["m"], vec![]),
                nodo("Softmax", &["m"], &["y"], vec![entero("axis", -1)]),
            ],
            vec![],
            &[1, 2, 8, 8],
        ),
        modelo(
            vec![
                nodo("AveragePool", &["x"], &["a"], vec![ints("kernel_shape", &[2, 2]), ints("strides", &[2, 2]), ints("pads", &[0, 0, 0, 0])]),
                nodo("Resize", &["a", "", "esc"], &["r"], vec![]),
                nodo("ReduceMean", &["r"], &["y"], vec![ints("axes", &[-1]), entero("keepdims", 1)]),
            ],
            vec![ini_f32("esc", &[4], 1.0)],
            &[1, 2, 8, 8],
        ),
        modelo(
            vec![
                nodo("MatMul", &["x", "w"], &["m"], vec![]),
                nodo("Add", &["m", "b"], &["a"], vec![]),
                nodo("Squeeze", &["a", "ax"], &["y"], vec![]),
            ],
            vec![ini_f32("w", &[8, 4], 0.2), ini_f32("b", &[4], 0.0), ini_i64("ax", &[0])],
            &[1, 2, 8, 8],
        ),
    ]
}

fn registro() -> &'static ops_ref::Registro {
    static R: std::sync::OnceLock<ops_ref::Registro> = std::sync::OnceLock::new();
    R.get_or_init(ops_ref::Registro::referencia)
}

/// Carga, valida, convierte inicializadores, arma el grafo e infiere formas (plan). Si el modelo es chico, además lo
/// ejecuta con una entrada de la forma declarada.
fn onnx_completo(b: &[u8]) -> Result<bool, String> {
    // la cota previa debe cubrir lo que de verdad reserva prost (se mide aparte: reinicia el pico)
    if let Ok(c) = onnx::estimar::estimar(b) {
        let base = crate::asignador::reiniciar_pico();
        let m = ModelProto::decode(b);
        let pico = crate::asignador::pico().saturating_sub(base) as u64;
        drop(m);
        if pico > c.bytes {
            return Err(format!("la cota previa ({} B) no cubre lo reservado por prost ({pico} B)", c.bytes));
        }
    }
    let Ok(m) = onnx::cargar_bytes(b, &onnx::Limites::default()) else { return Ok(false) };
    if let Some(g) = &m.graph {
        for t in &g.initializer {
            let _ = onnx::tensor_a_nucleo(t);
        }
    }
    let Ok(plan) = ejecutor::Plan::desde_modelo(&m, registro()) else { return Ok(false) };
    let g = m.graph.as_ref().ok_or("sin grafo tras aceptar")?;
    if g.node.len() <= 50 {
        for vi in &g.input {
            let forma: Vec<usize> = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
                Some(ValorTipo::TensorType(tt)) => tt
                    .shape
                    .as_ref()
                    .map(|s| s.dim.iter().map(|d| if let Some(ValorDim::DimValue(v)) = d.value { (v.clamp(0, 64)) as usize } else { 4 }).collect())
                    .unwrap_or_default(),
                _ => continue,
            };
            if nucleo::elementos(&forma).is_none_or(|n| n > 1 << 20) {
                continue;
            }
            if let Ok(x) = nucleo::Tensor::ceros_f32(&forma) {
                let _ = plan.correr(&[(vi.name(), x)], None);
            }
        }
    }
    Ok(true)
}

pub struct Onnx;

impl Objetivo for Onnx {
    fn nombre(&self) -> &'static str {
        "onnx"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        let mut s = modelos_sinteticos();
        s.extend(leer_modelo("ch_PP-LCNet_x0_25_textline_ori.onnx"));
        s
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        onnx_completo(e)
    }
    fn presupuesto(&self, largo: usize) -> usize {
        16 * largo + (256 << 20)
    }
}

pub struct OnnxEstructura {
    semillas: Vec<Vec<u8>>,
    decodificados: Vec<ModelProto>,
    tmp: PathBuf,
}

impl OnnxEstructura {
    fn nuevo() -> OnnxEstructura {
        let mut semillas = modelos_sinteticos();
        for n in ["PP-OCRv6_tiny_det.onnx", "latin_PP-OCRv5_rec_mobile.onnx", "ch_PP-LCNet_x0_25_textline_ori.onnx"] {
            semillas.extend(leer_modelo(n));
        }
        let decodificados = semillas.iter().filter_map(|b| ModelProto::decode(b.as_slice()).ok()).collect();
        let tmp = std::env::temp_dir().join("tesela_fuzz");
        let _ = std::fs::create_dir_all(&tmp);
        // un nombre por proceso: varias corridas a la vez no se pisan el modelo mutado
        OnnxEstructura { semillas, decodificados, tmp: tmp.join(format!("modelo_mutado_{}.onnx", std::process::id())) }
    }
}

impl Objetivo for OnnxEstructura {
    fn nombre(&self) -> &'static str {
        "onnx_estructura"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        self.semillas.clone()
    }
    fn mutar(&self, az: &mut Azar, _: &[Vec<u8>]) -> Vec<u8> {
        let mut m = self.decodificados[az.hasta(self.decodificados.len())].clone();
        mutar::modelo(az, &mut m);
        m.encode_to_vec()
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        let base = onnx_completo(e)?;
        let mut otro = false;
        if let Ok(plan) = rapido::compilar(e) {
            otro = true;
            let mut tr = rapido::Trabajador::nuevo(&plan);
            for w in [8usize, 37] {
                let x = vec![0.25f32; 3 * 48 * w];
                // los clasificadores (2 clases, como la orientación de línea) dan un vector por imagen, no pasos de tiempo
                if let Ok(p) = plan.correr(&mut tr, &x, w)
                    && plan.clases() > 2
                    && p.len() != rapido::Plan::pasos_de_tiempo(w) * plan.clases()
                {
                    return Err(format!("rec: salida de {} valores", p.len()));
                }
            }
        }
        if std::fs::write(&self.tmp, e).is_ok()
            && let Ok(mut d) = det::Det::cargar(&self.tmp, 64, 96, det::ConfigDet::con_hilos(1))
        {
            otro = true;
            let mut mapa = vec![0f32; 64 * 96];
            let _ = d.ejecutar(&vec![0.5f32; 3 * 64 * 96], &mut mapa);
        }
        Ok(base || otro)
    }
    fn presupuesto(&self, largo: usize) -> usize {
        16 * largo + (512 << 20)
    }
}

pub struct Npy;

fn cabecera_npy(descr: &str, forma: &str, datos: &[u8]) -> Vec<u8> {
    let mut enc = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {forma}, }}");
    let total = 10 + enc.len() + 1;
    enc.push_str(&" ".repeat((64 - total % 64) % 64));
    enc.push('\n');
    let mut v = b"\x93NUMPY\x01\x00".to_vec();
    v.extend_from_slice(&(enc.len() as u16).to_le_bytes());
    v.extend_from_slice(enc.as_bytes());
    v.extend_from_slice(datos);
    v
}

impl Objetivo for Npy {
    fn nombre(&self) -> &'static str {
        "npy"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        let f: Vec<u8> = (0..24).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let l: Vec<u8> = (0..6i64).flat_map(|i| i.to_le_bytes()).collect();
        vec![
            cabecera_npy("<f4", "(2, 3, 4)", &f),
            cabecera_npy("<f8", "(2, 6)", &f[..96.min(f.len())]),
            cabecera_npy("<i8", "(6,)", &l),
            cabecera_npy("|u1", "(4, 2, 3)", &[7u8; 24]),
            cabecera_npy("|u1", "(4, 6)", &[9u8; 24]),
            cabecera_npy("<f4", "()", &1f32.to_le_bytes()),
        ]
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        let a = crate::npy_cli::decodificar(e);
        if let Ok(t) = &a {
            let b = crate::npy_cli::codificar(t).map_err(|e| format!("codificar lo leído: {e}"))?;
            let t2 = crate::npy_cli::decodificar(&b).map_err(|e| format!("releer lo escrito: {e}"))?;
            if t2.forma() != t.forma() {
                return Err("la ida y vuelta cambió la forma".into());
            }
        }
        let b = ocr::npy::desde_bytes(e.to_vec());
        if let Ok(n) = &b {
            if let Ok(img) = n.imagen()
                && img.datos.len() != img.alto * img.ancho * img.canales
            {
                return Err("imagen con datos que no cuadran".into());
            }
            let _ = n.f32s();
            let _ = n.f64s();
            let _ = n.i32s();
        }
        Ok(a.is_ok() || b.is_ok())
    }
    fn presupuesto(&self, largo: usize) -> usize {
        8 * largo + (64 << 20)
    }
}

/// Tope de píxeles con que se corre el decodificador en el fuzzer (el de producción es 150 MPx).
pub const TOPE_PX: u64 = 4_000_000;

pub struct ImagenObj;

fn png_de(ancho: u32, alto: u32, color: png::ColorType, prof: png::BitDepth, paleta: bool, entrelazado: bool) -> Vec<u8> {
    let mut v = Vec::new();
    {
        let mut e = png::Encoder::new(&mut v, ancho, alto);
        e.set_color(color);
        e.set_depth(prof);
        if paleta {
            e.set_palette((0..48u8).collect::<Vec<u8>>());
            e.set_trns(vec![0u8, 128]);
        }
        let _ = entrelazado;
        let canales = match color {
            png::ColorType::Grayscale | png::ColorType::Indexed => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
        };
        let bits = canales * prof as usize;
        let linea = (ancho as usize * bits).div_ceil(8);
        let datos: Vec<u8> = (0..linea * alto as usize).map(|i| (i * 37 % 16) as u8).collect();
        if let Ok(mut w) = e.write_header() {
            let _ = w.write_image_data(&datos);
        }
    }
    v
}

impl Objetivo for ImagenObj {
    fn nombre(&self) -> &'static str {
        "imagen"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        use png::{BitDepth as B, ColorType as C};
        let mut s = Vec::new();
        let raiz = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../pagina/tests/fixtures");
        for f in ["texto.png", "color.jpg"] {
            s.extend(std::fs::read(raiz.join(f)));
        }
        // JPEG progresivos y de bases (4:2:0, 4:2:2, 4:4:4, gris, CMYK) de 24x17, para que las
        // mutaciones caigan en el SOF (lados, muestreo, componentes), los barridos y las tablas de Huffman
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("semillas");
        let mut extra: Vec<PathBuf> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
        extra.sort();
        for f in extra {
            s.extend(std::fs::read(f));
        }
        for (c, b, p) in [
            (C::Grayscale, B::One, false),
            (C::Grayscale, B::Four, false),
            (C::Grayscale, B::Eight, false),
            (C::Grayscale, B::Sixteen, false),
            (C::GrayscaleAlpha, B::Eight, false),
            (C::GrayscaleAlpha, B::Sixteen, false),
            (C::Rgb, B::Eight, false),
            (C::Rgb, B::Sixteen, false),
            (C::Rgba, B::Eight, false),
            (C::Rgba, B::Sixteen, false),
            (C::Indexed, B::Two, true),
            (C::Indexed, B::Eight, true),
        ] {
            s.push(png_de(13, 7, c, b, p, false));
        }
        s
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        match pagina::decod::decodificar(e, TOPE_PX) {
            Ok(img) => {
                if img.canales != 3 || img.datos.len() != img.alto * img.ancho * 3 || (img.alto * img.ancho) as u64 > TOPE_PX {
                    return Err(format!("imagen {}x{}x{} con {} bytes", img.alto, img.ancho, img.canales, img.datos.len()));
                }
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }
    fn presupuesto(&self, largo: usize) -> usize {
        // salida BGR + búfer RGBA de 16 bits como mucho, más el archivo
        (TOPE_PX as usize) * 16 + 4 * largo + (64 << 20)
    }
}

/// Posproceso del det y recorte de líneas: mapas con NaN/Inf, geometrías y razones hostiles, cajas degeneradas.
pub struct Post {
    arbitrarias: bool,
}

const VALORES_MAPA: [f32; 12] = [0.0, 0.1, 0.25, 0.5, 0.9, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 2.0, 0.39];
const RAZONES: [f64; 9] = [1.0, 0.5, 2.0, 3.7, 0.0, 1e6, 1e-9, f64::NAN, f64::INFINITY];

impl Objetivo for Post {
    fn nombre(&self) -> &'static str {
        if self.arbitrarias { "recorte" } else { "post" }
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        let mut az = Azar::nuevo(7);
        (0..16).map(|_| (0..64 + az.hasta(400)).map(|_| az.u64() as u8).collect()).collect()
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        if e.len() < 12 {
            return Ok(false);
        }
        let alto = 32 * (1 + e[0] as usize % 6);
        let ancho = 32 * (1 + e[1] as usize % 6);
        let (rx, ry) = (RAZONES[e[2] as usize % RAZONES.len()], RAZONES[e[3] as usize % RAZONES.len()]);
        let ao = 1 + u16::from_le_bytes([e[4], e[5]]) as usize % 700;
        let ho = 1 + u16::from_le_bytes([e[6], e[7]]) as usize % 700;
        let cuerpo = &e[8..];
        // el mapa: bloques rectangulares de valores elegidos por los bytes (para que haya regiones conexas)
        let mut mapa = vec![0f32; alto * ancho];
        for (k, ch) in cuerpo.chunks(4).enumerate() {
            if ch.len() < 4 {
                break;
            }
            let (y0, x0) = (ch[0] as usize % alto, ch[1] as usize % ancho);
            let (hh, ww) = (1 + ch[2] as usize % 24, 1 + ch[3] as usize % 64);
            let v = VALORES_MAPA[(k + ch[0] as usize) % VALORES_MAPA.len()];
            for y in y0..(y0 + hh).min(alto) {
                mapa[y * ancho + x0..y * ancho + (x0 + ww).min(ancho)].fill(v);
            }
        }
        let ent = ocr::det::EntradaDet { tensor: Vec::new(), alto, ancho, ratio_x: rx, ratio_y: ry };
        let img = ocr::Imagen::desde_datos(ho, ao, 3, (0..ho * ao * 3).map(|i| (i % 251) as u8).collect()).map_err(|e| format!("{e:?}"))?;
        let mut cajas = match ocr::det::cajas_desde_mapa(&mapa, &ent, ao, ho, &ocr::det::ParamsDet::V6_TINY) {
            Ok(c) => c,
            Err(_) => Vec::new(),
        };
        // con `recorte`, además cajas arbitrarias sacadas de los bytes (f32 crudos: NaN, Inf, negativos, enormes)
        for ch in cuerpo.chunks(32).take(if self.arbitrarias { 4 } else { 0 }) {
            if ch.len() == 32 {
                let f = |i: usize| f32::from_le_bytes([ch[4 * i], ch[4 * i + 1], ch[4 * i + 2], ch[4 * i + 3]]);
                cajas.push([[f(0), f(1)], [f(2), f(3)], [f(4), f(5)], [f(6), f(7)]]);
                let g = |i: usize| (ch[i] as f32 - 64.0) * 6.0;
                cajas.push([[g(0), g(1)], [g(2), g(3)], [g(4), g(5)], [g(6), g(7)]]);
            }
        }
        let mut n = 0;
        for c in cajas.iter().take(64) {
            if let Ok(r) = ocr::rec::recortar_caja(&img, c) {
                if r.datos.len() != r.alto * r.ancho * r.canales {
                    return Err("recorte con datos que no cuadran".into());
                }
                if r.alto * r.ancho * 3 > ocr::imagen::MAX_ELEMENTOS {
                    return Err(format!("recorte de {}x{} desde una imagen de {ho}x{ao}", r.alto, r.ancho));
                }
                let natural = ocr::rec::ancho_a_alto_48(r.alto, r.ancho);
                let w = natural.clamp(1, 3200);
                ocr::cv::resize::redimensionar_lineal(&r, w, 48).map_err(|e| format!("redimensionar: {e:?}"))?;
                n += 1;
            }
        }
        Ok(n > 0)
    }
    fn presupuesto(&self, _: usize) -> usize {
        256 << 20
    }
}

/// Entradas del det: tamaños en los bordes y valores no finitos.
pub struct DetObj {
    dets: RefCell<HashMap<(usize, usize, usize), det::Det>>,
}

const VALORES: [f32; 8] = [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -f32::MAX, 1e-40, 0.5];

impl Objetivo for DetObj {
    fn nombre(&self) -> &'static str {
        "det"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        if !modelos().join("PP-OCRv6_tiny_det.onnx").exists() {
            return vec![];
        }
        vec![vec![0, 0, 0, 0, 0, 0], vec![1, 1, 1, 1, 1, 1], vec![5, 0, 2, 3, 0, 9]]
    }
    fn mutar(&self, az: &mut Azar, _: &[Vec<u8>]) -> Vec<u8> {
        (0..6).map(|_| az.u64() as u8).collect()
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        const TAM: [(usize, usize); 9] = [(32, 32), (32, 64), (64, 32), (96, 160), (32, 1024), (1024, 32), (64, 64), (128, 96), (0, 32)];
        let (h, w) = TAM[e[0] as usize % TAM.len()];
        let hilos = [1usize, 2, 3, 8][e[1] as usize % 4];
        let v = VALORES[e[2] as usize % VALORES.len()];
        let modo = e[3] % 4;
        let mut dets = self.dets.borrow_mut();
        if !dets.contains_key(&(h, w, hilos)) {
            match det::Det::cargar(&modelos().join("PP-OCRv6_tiny_det.onnx"), h, w, det::ConfigDet::con_hilos(hilos)) {
                Ok(d) => {
                    dets.insert((h, w, hilos), d);
                }
                Err(_) => return Ok(false),
            }
        }
        let d = dets.get_mut(&(h, w, hilos)).ok_or("det perdido")?;
        let mut mapa = vec![0f32; h * w];
        // modo 0: todo el valor; 1: un píxel; 2: largo equivocado (debe dar error); 3: u8
        let r = match modo {
            0 => d.ejecutar(&vec![v; 3 * h * w], &mut mapa),
            1 => {
                let mut x = vec![0.3f32; 3 * h * w];
                let k = e[4] as usize * 31 % x.len();
                x[k] = v;
                d.ejecutar(&x, &mut mapa)
            }
            2 => {
                let r1 = d.ejecutar(&vec![0.0; 3 * h * w - 1], &mut mapa);
                let r2 = d.ejecutar(&vec![0.0; 3 * h * w], &mut mapa[1..]);
                let r3 = d.ejecutar_u8(&vec![0u8; 3 * h * w + 1], &mut mapa);
                if r1.is_ok() || r2.is_ok() || r3.is_ok() {
                    return Err(format!("det {h}x{w}: aceptó un largo equivocado ({} {} {})", r1.is_ok(), r2.is_ok(), r3.is_ok()));
                }
                return Ok(false);
            }
            _ => d.ejecutar_u8(&vec![e[5]; 3 * h * w], &mut mapa),
        };
        if r.is_ok() {
            let ent = ocr::det::EntradaDet { tensor: Vec::new(), alto: h, ancho: w, ratio_x: 1.0, ratio_y: 1.0 };
            let _ = ocr::det::cajas_desde_mapa(&mapa, &ent, w, h, &ocr::det::ParamsDet::V6_TINY);
        }
        Ok(r.is_ok())
    }
    fn presupuesto(&self, _: usize) -> usize {
        2 << 30
    }
}

/// Entradas del rec rápido: anchos en los bordes, largos equivocados y valores no finitos.
pub struct RecObj {
    plan: Option<rapido::Plan>,
    tr: RefCell<Option<rapido::Trabajador>>,
}

impl Objetivo for RecObj {
    fn nombre(&self) -> &'static str {
        "rec"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        if self.plan.is_none() {
            return vec![];
        }
        vec![vec![0, 0, 0, 0], vec![3, 1, 2, 0]]
    }
    fn mutar(&self, az: &mut Azar, _: &[Vec<u8>]) -> Vec<u8> {
        (0..4).map(|_| az.u64() as u8).collect()
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        const ANCHOS: [usize; 20] = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 320, 1601, 3200, 8192];
        let plan = self.plan.as_ref().ok_or("sin plan")?;
        let mut g = self.tr.borrow_mut();
        let tr = g.get_or_insert_with(|| rapido::Trabajador::nuevo(plan));
        let w = ANCHOS[e[0] as usize % ANCHOS.len()];
        let v = VALORES[e[1] as usize % VALORES.len()];
        let n = 3 * 48 * w;
        let x: Vec<f32> = match e[2] % 3 {
            0 => vec![v; n],
            1 => (0..n).map(|i| if i % 97 == e[3] as usize % 97 { v } else { 0.2 }).collect(),
            _ => vec![0.0; n + 1 + e[3] as usize % 5],
        };
        match plan.correr(tr, &x, w) {
            Ok(p) => {
                if x.len() != n || w < 8 {
                    return Err(format!("rec aceptó w={w} con {} valores", x.len()));
                }
                if p.len() != rapido::Plan::pasos_de_tiempo(w) * plan.clases() {
                    return Err(format!("rec w={w}: salida de {} valores", p.len()));
                }
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }
    fn presupuesto(&self, _: usize) -> usize {
        512 << 20
    }
}

/// Cuerpo del caché de planes, como lo vería quien tiene la clave del HMAC: se lee, se valida y, si se acepta, se
/// corre en varios anchos. Ni leer ni correr pueden entrar en pánico ni pedir memoria sin tope.
pub struct CachePlan;

impl Objetivo for CachePlan {
    fn nombre(&self) -> &'static str {
        "cache_plan"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        vec![rapido::cache::cuerpo_sintetico()]
    }
    fn mutar(&self, az: &mut Azar, semillas: &[Vec<u8>]) -> Vec<u8> {
        let mut v = semillas[az.hasta(semillas.len())].clone();
        // mutaciones de estructura: un entero de 8 bytes de borde en cualquier posición (conteos, índices, geometrías)
        if az.hasta(2) == 0 && v.len() >= 8 {
            let p = az.hasta(v.len() - 7);
            let x: u64 = [0, 1, 2, 3, 15, 16, 17, 47, 48, 255, 4096, 1 << 31, u64::MAX][az.hasta(13)];
            v[p..p + 8].copy_from_slice(&x.to_le_bytes());
        } else {
            mutar::bytes(az, &mut v, semillas, 1 << 20);
        }
        v
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        let Ok(plan) = rapido::cache::leer_plan(e) else { return Ok(false) };
        let mut tr = rapido::Trabajador::nuevo(&plan);
        for w in [8usize, 9, 33, 64] {
            let x = vec![0.25f32; 3 * 48 * w];
            let _ = plan.correr(&mut tr, &x, w);
        }
        Ok(true)
    }
    fn presupuesto(&self, largo: usize) -> usize {
        // pesos empaquetados (hasta 256 veces lo leído) más activaciones de 64 columnas (tope por columna del caché)
        (256 << 20) + 300 * largo
    }
}

/// el ejecutor general como frontera hostil. Las semillas son nodos sueltos de los modelos reales (con sus
/// inicializadores) y el modelo real chico entero; se mutan las formas y los tipos de las entradas, los atributos, las
/// dimensiones y los datos de los inicializadores, y los valores enteros que llegan como datos (formas de Reshape,
/// Expand, Tile, Range, Pad, Resize...). Cada entrada se corre por la referencia y por la ruta rápida; si las dos
/// aceptan, las formas y los tipos de las salidas deben coincidir.
pub struct EjecutorObj {
    semillas: std::sync::OnceLock<Vec<ModelProto>>,
}

/// Valores enteros que reciben las entradas i64: los del mutador más los que rompen formas.
const DATOS_I64: [i64; 16] = [1, 2, 3, 0, -1, 4, 16, 1, 2, 1 << 20, 1 << 31, i64::MAX, i64::MIN, -(1 << 40), 7, 1 << 62];
/// Tope de elementos por tensor mientras corre una entrada (el de producción, 2^30, reserva 4 GiB en f32).
const TOPE_ELEMENTOS_FUZZ: usize = 1 << 24;
/// Elementos de las entradas que arma el objetivo (las entradas no son el ataque; las formas que deriva el grafo sí).
const MAX_ENTRADA: usize = 1 << 16;

impl EjecutorObj {
    fn nuevo() -> EjecutorObj {
        EjecutorObj { semillas: std::sync::OnceLock::new() }
    }

    fn decodificadas(&self) -> &Vec<ModelProto> {
        self.semillas.get_or_init(|| {
            let mut v = Vec::new();
            let mut por_tipo: HashMap<String, usize> = HashMap::new();
            let mut archivos = Vec::new();
            listar_onnx(&modelos(), &mut archivos);
            archivos.sort();
            for ruta in archivos {
                // los grandes (det/rec server, tablas, fórmulas) repiten operadores de los chicos y pesan cientos de MB
                if std::fs::metadata(&ruta).map_or(true, |m| m.len() > 32 << 20) {
                    continue;
                }
                let Ok(b) = std::fs::read(&ruta) else { continue };
                let Ok(m) = ModelProto::decode(b.as_slice()) else { continue };
                if ruta.file_name().is_some_and(|n| n == "ch_PP-LCNet_x0_25_textline_ori.onnx") {
                    v.push(m.clone());
                }
                v.extend(nodos_sueltos(&m, &mut por_tipo));
            }
            v
        })
    }
}

fn listar_onnx(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            listar_onnx(&p, out);
        } else if p.extension().is_some_and(|x| x == "onnx") {
            out.push(p);
        }
    }
}

fn tipo_y_forma(elem: i32, dims: &[i64]) -> TypeProto {
    TypeProto {
        value: Some(ValorTipo::TensorType(TipoTensor {
            elem_type: Some(elem),
            shape: Some(TensorShapeProto {
                dim: dims.iter().map(|&d| Dimension { value: Some(ValorDim::DimValue(d)), ..Default::default() }).collect(),
            }),
        })),
        ..Default::default()
    }
}

/// Un modelo de un solo nodo por cada nodo de `m` (hasta 8 por tipo de operador entre todos los modelos), con los
/// inicializadores que lee y el resto de sus entradas como entradas del grafo de una forma plausible.
fn nodos_sueltos(m: &ModelProto, por_tipo: &mut HashMap<String, usize>) -> Vec<ModelProto> {
    let Some(g) = &m.graph else { return Vec::new() };
    let inis: HashMap<&str, &TensorProto> = g.initializer.iter().map(|t| (t.name(), t)).collect();
    let declaradas: HashMap<&str, &ValueInfoProto> = g.input.iter().chain(&g.value_info).map(|v| (v.name(), v)).collect();
    let mut out = Vec::new();
    for n in &g.node {
        let cuenta = por_tipo.entry(n.op_type().to_string()).or_insert(0);
        if *cuenta >= 8 || n.output.is_empty() {
            continue;
        }
        let mut nodo_inis = Vec::new();
        let mut entradas = Vec::new();
        let mut peso = 0usize;
        for (k, nombre) in n.input.iter().enumerate() {
            if nombre.is_empty() || nodo_inis.iter().any(|t: &TensorProto| t.name() == nombre) || entradas.iter().any(|v: &ValueInfoProto| v.name() == nombre) {
                continue;
            }
            if let Some(t) = inis.get(nombre.as_str()) {
                peso += t.raw_data.as_ref().map_or(0, |r| r.len()) + 4 * t.float_data.len() + 8 * t.int64_data.len();
                nodo_inis.push((*t).clone());
                continue;
            }
            let mut vi = declaradas.get(nombre.as_str()).map(|v| (*v).clone()).unwrap_or_default();
            vi.name = Some(nombre.clone());
            let con_forma = matches!(vi.r#type.as_ref().and_then(|t| t.value.as_ref()),
                Some(ValorTipo::TensorType(tt)) if tt.shape.as_ref().is_some_and(|s| s.dim.iter().all(|d| matches!(d.value, Some(ValorDim::DimValue(_))))));
            if !con_forma {
                // forma plausible: los canales de Conv salen del peso; el resto, un mapa chico de rango 4
                let w = n.input.get(1).and_then(|w| inis.get(w.as_str()));
                let grupos = n.attribute.iter().find(|a| a.name() == "group").and_then(|a| a.i).unwrap_or(1).max(1);
                let dims: Vec<i64> = match (n.op_type(), k, w) {
                    ("Conv", 0, Some(w)) if w.dims.len() >= 3 => {
                        let mut d = vec![1, w.dims[1] * grupos];
                        d.extend(std::iter::repeat_n(12, w.dims.len() - 2));
                        d
                    }
                    ("MatMul", 0, Some(w)) if w.dims.len() == 2 => vec![1, 6, w.dims[0]],
                    ("Gemm", 0, Some(w)) if w.dims.len() == 2 => vec![3, w.dims[0]],
                    _ => vec![1, 8, 6, 6],
                };
                vi.r#type = Some(tipo_y_forma(1, &dims));
            }
            entradas.push(vi);
        }
        if peso > 4 << 20 || entradas.is_empty() {
            continue;
        }
        *cuenta += 1;
        let salidas = n.output.iter().filter(|s| !s.is_empty()).map(|s| ValueInfoProto { name: Some(s.clone()), ..Default::default() }).collect();
        out.push(ModelProto {
            ir_version: m.ir_version,
            opset_import: m.opset_import.clone(),
            graph: Some(GraphProto {
                node: vec![n.clone()],
                initializer: nodo_inis,
                input: entradas,
                output: salidas,
                name: Some("s2".into()),
                ..Default::default()
            }),
            ..Default::default()
        });
    }
    out
}

/// Mutación de las entradas del grafo: dimensiones (cero, uno, grandes), rango y tipo (f32, i64, bool).
fn mutar_entradas(az: &mut Azar, m: &mut ModelProto) {
    let Some(g) = m.graph.as_mut() else { return };
    if g.input.is_empty() {
        return;
    }
    let k = az.hasta(g.input.len());
    let Some(ValorTipo::TensorType(tt)) = g.input[k].r#type.as_mut().and_then(|t| t.value.as_mut()) else { return };
    match az.hasta(5) {
        0 => tt.elem_type = Some([1, 7, 9][az.hasta(3)]),
        1 => {
            let r = az.hasta(6);
            let dims: Vec<i64> = (0..r).map(|_| [0, 1, 1, 2, 3, 4, 5, 8, 16, 17][az.hasta(10)]).collect();
            tt.shape = Some(TensorShapeProto { dim: dims.iter().map(|&d| Dimension { value: Some(ValorDim::DimValue(d)), ..Default::default() }).collect() });
        }
        _ => {
            if let Some(sh) = tt.shape.as_mut()
                && !sh.dim.is_empty()
            {
                let d = az.hasta(sh.dim.len());
                sh.dim[d].value = Some(ValorDim::DimValue([0, 1, 2, 3, 7, 16, 31, 64, 255, 1 << 12][az.hasta(10)]));
            }
        }
    }
}

/// Restituye el tope de elementos al soltarse (también si la entrada hace pánico).
struct TopeFuzz(usize);

impl Drop for TopeFuzz {
    fn drop(&mut self) {
        nucleo::fijar_max_elementos(self.0);
    }
}

/// Entradas del grafo armadas de su forma declarada; `None` si alguna no se puede armar (tipo raro, forma enorme).
fn entradas_de(m: &ModelProto) -> Option<Vec<(String, nucleo::Tensor)>> {
    let g = m.graph.as_ref()?;
    let semilla = m.doc_string.as_deref().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0) as usize;
    let mut out = Vec::new();
    for vi in &g.input {
        if g.initializer.iter().any(|t| t.name() == vi.name()) {
            continue;
        }
        let Some(ValorTipo::TensorType(tt)) = vi.r#type.as_ref().and_then(|t| t.value.as_ref()) else { return None };
        let forma: Vec<usize> = match &tt.shape {
            Some(s) => s.dim.iter().map(|d| match d.value {
                Some(ValorDim::DimValue(v)) => usize::try_from(v).ok(),
                _ => Some(3),
            }).collect::<Option<_>>()?,
            None => vec![],
        };
        let n = nucleo::elementos(&forma).filter(|&n| n <= MAX_ENTRADA)?;
        let t = match tt.elem_type() {
            1 => nucleo::Tensor::desde_f32(&forma, &(0..n).map(|i| ((i * 37 + semilla) % 101) as f32 / 25.0 - 2.0).collect::<Vec<_>>()),
            7 => nucleo::Tensor::desde_i64(&forma, &(0..n).map(|i| DATOS_I64[(i + semilla) % DATOS_I64.len()]).collect::<Vec<_>>()),
            9 => nucleo::Tensor::desde_i64(&forma, &(0..n).map(|i| ((i + semilla) % 2) as i64).collect::<Vec<_>>()),
            _ => return None,
        };
        out.push((vi.name().to_string(), t.ok()?));
    }
    Some(out)
}

impl Objetivo for EjecutorObj {
    fn nombre(&self) -> &'static str {
        "ejecutor"
    }
    fn semillas(&self) -> Vec<Vec<u8>> {
        self.decodificadas().iter().map(|m| m.encode_to_vec()).collect()
    }
    fn mutar(&self, az: &mut Azar, _: &[Vec<u8>]) -> Vec<u8> {
        let base = self.decodificadas();
        if base.is_empty() {
            return Vec::new();
        }
        let mut m = base[az.hasta(base.len())].clone();
        for _ in 0..1 + az.hasta(3) {
            if az.moneda(0.5) {
                mutar_entradas(az, &mut m);
            } else {
                mutar::modelo(az, &mut m);
            }
        }
        m.doc_string = Some(az.hasta(1 << 16).to_string());
        m.encode_to_vec()
    }
    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        let Ok(m) = onnx::cargar_bytes(e, &onnx::Limites::default()) else { return Ok(false) };
        let Some(ents) = entradas_de(&m) else { return Ok(false) };
        let _tope = TopeFuzz(nucleo::max_elementos());
        nucleo::fijar_max_elementos(TOPE_ELEMENTOS_FUZZ);
        let refs: Vec<(&str, nucleo::Tensor)> = ents.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
        let firma = |s: &[(String, nucleo::Tensor)]| -> Vec<(Vec<usize>, nucleo::DType)> { s.iter().map(|(_, t)| (t.forma().to_vec(), t.dtype())).collect() };
        let mut acepto = false;
        let mut de_ref = None;
        if let Ok(plan) = ejecutor::Plan::desde_modelo(&m, registro()) {
            acepto = true;
            if let Ok((s, _)) = plan.correr(&refs, None) {
                de_ref = Some(firma(&s));
            }
        }
        if let Ok(plan) = ejecutor::Plan::desde_modelo_rapido(&m, registro(), 2) {
            acepto = true;
            if let Ok((s, _)) = plan.correr(&refs, None)
                && let Some(r) = &de_ref
                && *r != firma(&s)
            {
                return Err(format!("la ruta rápida da {:?} y la referencia {r:?}", firma(&s)));
            }
        }
        Ok(acepto)
    }
    fn presupuesto(&self, largo: usize) -> usize {
        // varios tensores al tope de 2^24 elementos (64 MiB en f32) más la compilación de la ruta rápida
        16 * largo + (768 << 20)
    }
}

pub fn todos() -> Vec<Box<dyn Objetivo>> {
    let plan = leer_modelo("latin_PP-OCRv5_rec_mobile.onnx").and_then(|b| rapido::compilar(&b).ok());
    vec![
        Box::new(Npy),
        Box::new(ImagenObj),
        Box::new(Post { arbitrarias: false }),
        Box::new(Post { arbitrarias: true }),
        Box::new(Onnx),
        Box::new(OnnxEstructura::nuevo()),
        Box::new(DetObj { dets: RefCell::new(HashMap::new()) }),
        Box::new(RecObj { plan, tr: RefCell::new(None) }),
        Box::new(CachePlan),
        Box::new(EjecutorObj::nuevo()),
        Box::new(crate::pagina_e2e::PaginaE2e::nuevo()),
    ]
}
