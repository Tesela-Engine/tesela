//! Cargador seguro de modelos ONNX.
//!
//! Decodifica con `prost` sobre `onnx.proto` vendorizado y aplica límites explícitos ANTES de entregar nada al resto
//! del motor. Nunca hace `panic` ni `unwrap` sobre la entrada: todo fallo es un `ErrorMotor`.
#![forbid(unsafe_code)]

use nucleo::{DType, ErrorMotor, Resultado, Tensor, elementos};

pub mod estimar;

/// Mensajes de `onnx.proto` generados por prost.
#[allow(clippy::all, missing_docs)]
pub mod proto {
    include!("onnx_generado.rs");
}

pub use prost::Message;
pub use proto::{AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto};

/// Códigos de `AttributeProto.AttributeType`.
pub mod tipo_atributo {
    pub const FLOAT: i32 = 1;
    pub const INT: i32 = 2;
    pub const STRING: i32 = 3;
    pub const TENSOR: i32 = 4;
    pub const GRAPH: i32 = 5;
    pub const FLOATS: i32 = 6;
    pub const INTS: i32 = 7;
    pub const STRINGS: i32 = 8;
}

/// Límites con los que se acepta un modelo. Los valores por defecto cubren los modelos de Legere con holgura.
#[derive(Debug, Clone)]
pub struct Limites {
    /// Bytes del archivo.
    pub max_bytes: u64,
    /// Nodos del grafo (contando subgrafos).
    pub max_nodos: usize,
    /// Rango máximo de cualquier tensor.
    pub max_rango: usize,
    /// Elementos de un tensor inicializador.
    pub max_elementos_tensor: u64,
    /// Elementos sumados de todos los inicializadores.
    pub max_elementos_total: u64,
    /// Atributos por nodo.
    pub max_atributos_por_nodo: usize,
    /// Entradas o salidas por nodo.
    pub max_aridad: usize,
    /// Profundidad de subgrafos.
    pub max_profundidad: usize,
    /// Bytes que puede reservar la decodificación del protobuf (cota calculada antes de decodificar).
    pub max_memoria: u64,
    /// La misma cota, relativa: a lo sumo `max_amplificacion` veces el archivo más 64 MiB.
    pub max_amplificacion: u64,
}

impl Default for Limites {
    fn default() -> Self {
        Limites {
            max_bytes: 512 << 20,
            max_nodos: 100_000,
            max_rango: 8,
            max_elementos_tensor: 1 << 31,
            max_elementos_total: 1 << 32,
            max_atributos_por_nodo: 64,
            max_aridad: 1024,
            max_profundidad: 8,
            max_memoria: 2 << 30,
            max_amplificacion: 4,
        }
    }
}

fn entrada(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Entrada(m.into())
}

/// Lee un archivo respetando `max_bytes`.: por `nucleo::archivo::leer_acotado` (una apertura, solo archivos
/// regulares, como mucho el tamaño que tenía al abrirlo): con `File::open` + `read_to_end`, una tubería con nombre
/// (`\\.\pipe\x`, que Windows da por archivo regular) dejaba al proceso leyendo de su servidor hasta 512 MiB, sin plazo.
pub fn cargar_archivo(ruta: &std::path::Path, lim: &Limites) -> Resultado<ModelProto> {
    let buf = nucleo::archivo::leer_acotado(ruta, lim.max_bytes)?;
    cargar_bytes(&buf, lim)
}

/// Decodifica y valida un modelo en memoria.
pub fn cargar_bytes(bytes: &[u8], lim: &Limites) -> Resultado<ModelProto> {
    if bytes.len() as u64 > lim.max_bytes {
        return Err(entrada(format!("el modelo pesa {} bytes y el límite es {}", bytes.len(), lim.max_bytes)));
    }
    if bytes.is_empty() {
        return Err(entrada("archivo vacío"));
    }
    // los límites de `validar` llegan después de decodificar: la cota del cable los adelanta (nodos y memoria)
    let cuenta = estimar::estimar(bytes)?;
    if cuenta.nodos > lim.max_nodos as u64 {
        return Err(entrada(format!("más de {} nodos", lim.max_nodos)));
    }
    let tope = lim.max_memoria.min(lim.max_amplificacion.saturating_mul(bytes.len() as u64).saturating_add(64 << 20));
    if cuenta.bytes > tope {
        return Err(entrada(format!("decodificarlo reservaría hasta {} bytes y el límite es {tope}", cuenta.bytes)));
    }
    let modelo = ModelProto::decode(bytes).map_err(|e| entrada(format!("protobuf mal formado: {e}")))?;
    validar(&modelo, lim)?;
    Ok(modelo)
}

fn validar(m: &ModelProto, lim: &Limites) -> Resultado<()> {
    let g = m.graph.as_ref().ok_or_else(|| entrada("el modelo no tiene grafo"))?;
    let mut nodos = 0usize;
    let mut total = 0u64;
    validar_grafo(g, lim, 0, &mut nodos, &mut total)?;
    // el motor hoy no consume funciones locales ni training_info, pero sus tensores (con datos externos, tamaños
    // absurdos) se validan igual: quien los use mañana no hereda entradas sin revisar
    for f in &m.functions {
        validar_nodos(&f.node, lim, 0, &mut nodos, &mut total)?;
    }
    for ti in &m.training_info {
        for g in ti.initialization.iter().chain(&ti.algorithm) {
            validar_grafo(g, lim, 0, &mut nodos, &mut total)?;
        }
    }
    Ok(())
}

fn validar_grafo(g: &GraphProto, lim: &Limites, prof: usize, nodos: &mut usize, total: &mut u64) -> Resultado<()> {
    if prof > lim.max_profundidad {
        return Err(entrada("subgrafos demasiado anidados"));
    }
    for t in &g.initializer {
        validar_tensor(t, lim, total)?;
    }
    for t in &g.sparse_initializer {
        validar_disperso(t, lim, total)?;
    }
    for vi in g.input.iter().chain(&g.output).chain(&g.value_info) {
        validar_info(vi, lim)?;
    }
    validar_nodos(&g.node, lim, prof, nodos, total)
}

fn validar_nodos(lista: &[NodeProto], lim: &Limites, prof: usize, nodos: &mut usize, total: &mut u64) -> Resultado<()> {
    *nodos = nodos.saturating_add(lista.len());
    if *nodos > lim.max_nodos {
        return Err(entrada(format!("más de {} nodos", lim.max_nodos)));
    }
    for n in lista {
        if n.input.len() > lim.max_aridad || n.output.len() > lim.max_aridad {
            return Err(entrada(format!("nodo '{}' con demasiadas entradas o salidas", n.name())));
        }
        if n.attribute.len() > lim.max_atributos_por_nodo {
            return Err(entrada(format!("nodo '{}' con demasiados atributos", n.name())));
        }
        for a in &n.attribute {
            for t in a.t.iter().chain(&a.tensors) {
                validar_tensor(t, lim, total)?;
            }
            for t in a.sparse_tensor.iter().chain(&a.sparse_tensors) {
                validar_disperso(t, lim, total)?;
            }
            for sub in a.g.iter().chain(&a.graphs) {
                validar_grafo(sub, lim, prof + 1, nodos, total)?;
            }
            if a.ints.len() as u64 > lim.max_elementos_tensor || a.floats.len() as u64 > lim.max_elementos_tensor {
                return Err(entrada("atributo con demasiados elementos"));
            }
        }
    }
    Ok(())
}

fn validar_info(vi: &ValueInfoProto, lim: &Limites) -> Resultado<()> {
    if let Some(proto::type_proto::Value::TensorType(tt)) = vi.r#type.as_ref().and_then(|t| t.value.as_ref())
        && let Some(sh) = &tt.shape
    {
        if sh.dim.len() > lim.max_rango {
            return Err(entrada(format!("'{}' con rango {} > {}", vi.name(), sh.dim.len(), lim.max_rango)));
        }
        for d in &sh.dim {
            if let Some(proto::tensor_shape_proto::dimension::Value::DimValue(v)) = d.value
                && !(0..=(1i64 << 40)).contains(&v)
            {
                return Err(entrada(format!("'{}' con dimensión fuera de rango: {v}", vi.name())));
            }
        }
    }
    Ok(())
}

fn validar_disperso(t: &proto::SparseTensorProto, lim: &Limites, total: &mut u64) -> Resultado<()> {
    if t.dims.len() > lim.max_rango || t.dims.iter().any(|&d| d < 0) {
        return Err(entrada("tensor disperso con forma inválida"));
    }
    for v in t.values.iter().chain(&t.indices) {
        validar_tensor(v, lim, total)?;
    }
    Ok(())
}

fn validar_tensor(t: &TensorProto, lim: &Limites, total: &mut u64) -> Resultado<()> {
    if t.dims.len() > lim.max_rango {
        return Err(entrada(format!("tensor '{}' con rango {} > {}", t.name(), t.dims.len(), lim.max_rango)));
    }
    let mut n: u64 = 1;
    for &d in &t.dims {
        if d < 0 {
            return Err(entrada(format!("tensor '{}' con dimensión negativa", t.name())));
        }
        n = n
            .checked_mul(d as u64)
            .filter(|&n| n <= lim.max_elementos_tensor)
            .ok_or_else(|| entrada(format!("tensor '{}' con demasiados elementos", t.name())))?;
    }
    *total = total.saturating_add(n);
    if *total > lim.max_elementos_total {
        return Err(entrada("demasiados elementos entre todos los inicializadores"));
    }
    if t.data_location() == proto::tensor_proto::DataLocation::External || !t.external_data.is_empty() {
        return Err(ErrorMotor::NoSoportado(format!(
            "tensor '{}' con datos externos (no soportado: el modelo debe llevar sus pesos dentro del archivo)",
            t.name()
        )));
    }
    if t.segment.is_some() {
        return Err(ErrorMotor::NoSoportado(format!("tensor '{}' segmentado", t.name())));
    }
    Ok(())
}

/// Bytes por elemento en `raw_data` de cada tipo de dato ONNX soportado.
fn ancho_raw(codigo: i32) -> Option<usize> {
    match codigo {
        2 | 3 | 9 => Some(1),
        4 | 5 | 10 | 16 => Some(2),
        1 | 6 | 12 => Some(4),
        7 | 11 | 13 => Some(8),
        _ => None,
    }
}

fn f16_a_f32(b: u16) -> f32 {
    let s = ((b >> 15) & 1) as u32;
    let e = ((b >> 10) & 0x1f) as i32;
    let m = (b & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: se normaliza
            let mut m2 = m;
            let mut e2 = -14i32;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | (((e2 + 127) as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Convierte un `TensorProto` (ya validado) en un tensor del motor. Los reales (f32, f16, bf16, f64) quedan como f32 y
/// los enteros y booleanos como i64 (ver `DType::desde_onnx`).
pub fn tensor_a_nucleo(t: &TensorProto) -> Resultado<Tensor> {
    let mut forma = Vec::with_capacity(t.dims.len());
    for &d in &t.dims {
        forma.push(usize::try_from(d).map_err(|_| entrada(format!("tensor '{}' con dimensión negativa", t.name())))?);
    }
    let n = elementos(&forma).ok_or_else(|| entrada(format!("tensor '{}' desborda", t.name())))?;
    if t.data_location() == proto::tensor_proto::DataLocation::External || !t.external_data.is_empty() {
        return Err(ErrorMotor::NoSoportado(format!("tensor '{}' con datos externos", t.name())));
    }
    let codigo = t.data_type();
    let malo = |m: String| entrada(format!("tensor '{}': {m}", t.name()));
    match DType::desde_onnx(codigo) {
        Some(DType::F32) => {
            let datos: Vec<f32> = if !t.raw_data().is_empty() {
                let w = ancho_raw(codigo).ok_or_else(|| malo(format!("tipo {codigo}")))?;
                let raw = t.raw_data();
                if raw.len() != n * w {
                    return Err(malo(format!("raw_data de {} bytes y se esperaban {}", raw.len(), n * w)));
                }
                match codigo {
                    1 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                    11 => raw.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect(),
                    10 => raw.chunks_exact(2).map(|c| f16_a_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                    _ => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
                }
            } else {
                match codigo {
                    1 => t.float_data.clone(),
                    11 => t.double_data.iter().map(|&x| x as f32).collect(),
                    10 => t.int32_data.iter().map(|&x| f16_a_f32(x as u16)).collect(),
                    _ => t.int32_data.iter().map(|&x| f32::from_bits((x as u16 as u32) << 16)).collect(),
                }
            };
            if datos.len() != n {
                return Err(malo(format!("{} valores y se esperaban {n}", datos.len())));
            }
            Tensor::desde_f32(&forma, &datos)
        }
        Some(DType::I64) => {
            let datos: Vec<i64> = if !t.raw_data().is_empty() {
                let w = ancho_raw(codigo).ok_or_else(|| malo(format!("tipo {codigo}")))?;
                let raw = t.raw_data();
                if raw.len() != n * w {
                    return Err(malo(format!("raw_data de {} bytes y se esperaban {}", raw.len(), n * w)));
                }
                raw.chunks_exact(w)
                    .map(|c| match codigo {
                        2 | 9 => c[0] as i64,
                        3 => c[0] as i8 as i64,
                        4 => u16::from_le_bytes([c[0], c[1]]) as i64,
                        5 => i16::from_le_bytes([c[0], c[1]]) as i64,
                        6 => i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64,
                        12 => u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64,
                        _ => i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                    })
                    .collect()
            } else {
                match codigo {
                    7 => t.int64_data.clone(),
                    12 | 13 => t.uint64_data.iter().map(|&x| x as i64).collect(),
                    3 => t.int32_data.iter().map(|&x| x as i8 as i64).collect(),
                    _ => t.int32_data.iter().map(|&x| x as i64).collect(),
                }
            };
            if datos.len() != n {
                return Err(malo(format!("{} valores y se esperaban {n}", datos.len())));
            }
            Tensor::desde_i64(&forma, &datos)
        }
        _ => Err(ErrorMotor::NoSoportado(format!("tensor '{}' con tipo de dato ONNX {}", t.name(), t.data_type()))),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// el código generado que está versionado corresponde a `onnx.proto` (cambiar el .proto sin
    /// regenerar lo hace fallar).
    #[test]
    fn el_codigo_generado_corresponde_a_onnx_proto() {
        use sha2::{Digest, Sha256};
        let sha: String = Sha256::digest(include_bytes!("../proto/onnx.proto")).iter().map(|b| format!("{b:02x}")).collect();
        let cab = include_str!("onnx_generado.rs").lines().nth(2).unwrap_or_default();
        assert_eq!(cab, format!("// sha256 de proto/onnx.proto: {sha}"), "regenerar con herramientas/generar_onnx");
    }
    use proto::{tensor_proto::DataLocation, *};

    fn modelo_chico() -> ModelProto {
        let w = TensorProto {
            dims: vec![2],
            data_type: Some(1),
            name: Some("w".into()),
            raw_data: Some([1.0f32, 2.0].iter().flat_map(|x| x.to_le_bytes()).collect()),
            ..Default::default()
        };
        let nodo = NodeProto {
            input: vec!["x".into(), "w".into()],
            output: vec!["y".into()],
            op_type: Some("Add".into()),
            ..Default::default()
        };
        ModelProto {
            ir_version: Some(8),
            opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(14) }],
            graph: Some(GraphProto { node: vec![nodo], initializer: vec![w], name: Some("g".into()), ..Default::default() }),
            ..Default::default()
        }
    }

    #[test]
    fn ida_y_vuelta() {
        let bytes = modelo_chico().encode_to_vec();
        let m = cargar_bytes(&bytes, &Limites::default()).unwrap();
        let t = tensor_a_nucleo(&m.graph.as_ref().unwrap().initializer[0]).unwrap();
        assert_eq!(t.f32s(), &[1.0, 2.0]);
    }

    #[test]
    fn vacio_y_sin_grafo() {
        assert!(cargar_bytes(&[], &Limites::default()).is_err());
        let sin = ModelProto { ir_version: Some(8), ..Default::default() }.encode_to_vec();
        assert!(cargar_bytes(&sin, &Limites::default()).is_err());
    }

    #[test]
    fn todos_los_prefijos_truncados_no_hacen_panic() {
        let bytes = modelo_chico().encode_to_vec();
        for corte in 0..bytes.len() {
            let _ = cargar_bytes(&bytes[..corte], &Limites::default());
        }
    }

    #[test]
    fn bytes_aleatorios_no_hacen_panic() {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for ronda in 0..3000 {
            let largo = (ronda % 200) + 1;
            let v: Vec<u8> = (0..largo)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 24) as u8
                })
                .collect();
            let _ = cargar_bytes(&v, &Limites::default());
        }
    }

    #[test]
    fn mutaciones_de_un_byte_no_hacen_panic() {
        let base = modelo_chico().encode_to_vec();
        for i in 0..base.len() {
            for delta in [0x01u8, 0x80, 0xFF] {
                let mut v = base.clone();
                v[i] ^= delta;
                if let Ok(m) = cargar_bytes(&v, &Limites::default())
                    && let Some(g) = m.graph
                {
                    for t in &g.initializer {
                        let _ = tensor_a_nucleo(t);
                    }
                }
            }
        }
    }

    #[test]
    fn limites_de_bytes_nodos_y_elementos() {
        let bytes = modelo_chico().encode_to_vec();
        let l = Limites { max_bytes: 10, ..Limites::default() };
        assert!(cargar_bytes(&bytes, &l).is_err());
        let l = Limites { max_nodos: 0, ..Limites::default() };
        assert!(cargar_bytes(&bytes, &l).is_err());
        let l = Limites { max_elementos_tensor: 1, ..Limites::default() };
        assert!(cargar_bytes(&bytes, &l).is_err());
    }

    #[test]
    fn dims_enormes_o_negativas_se_rechazan() {
        for dims in [vec![i64::MAX, 2], vec![-1], vec![1; 20], vec![1 << 31, 1 << 31]] {
            let mut m = modelo_chico();
            m.graph.as_mut().unwrap().initializer[0].dims = dims;
            assert!(cargar_bytes(&m.encode_to_vec(), &Limites::default()).is_err());
        }
    }

    #[test]
    fn datos_externos_dan_error_claro() {
        let mut m = modelo_chico();
        let t = &mut m.graph.as_mut().unwrap().initializer[0];
        t.data_location = Some(DataLocation::External as i32);
        let e = cargar_bytes(&m.encode_to_vec(), &Limites::default()).unwrap_err();
        assert!(matches!(e, ErrorMotor::NoSoportado(ref s) if s.contains("externos")), "{e}");
    }

    fn ld(num: u64, cuerpo: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        prost::encoding::encode_varint((num << 3) | 2, &mut v);
        prost::encoding::encode_varint(cuerpo.len() as u64, &mut v);
        v.extend_from_slice(cuerpo);
        v
    }

    /// 8 MiB de nodos vacíos reservaban 960 MiB (120x) antes de que se contaran los nodos; 8 MiB de atributos
    /// vacíos pedían 6.9 GB de una vez. La cota del cable los rechaza sin decodificar.
    #[test]
    fn amplificacion_del_protobuf_se_rechaza_antes_de_decodificar() {
        let nodos = ld(7, &[0x0A, 0x00].repeat(150_000));
        let e = cargar_bytes(&nodos, &Limites::default()).unwrap_err();
        assert!(e.to_string().contains("nodos"), "{e}");
        let c = estimar::estimar(&nodos).unwrap();
        assert_eq!(c.nodos, 150_000);
        for (cuerpo, nombre) in [
            (ld(7, &ld(1, &[0x2A, 0x00].repeat(1 << 20))), "atributos vacíos"),
            (ld(7, &[0x2A, 0x00].repeat(1 << 20)), "inicializadores vacíos"),
            (ld(7, &ld(11, &ld(2, &ld(1, &ld(2, &[0x0A, 0x00].repeat(1 << 20)))))), "dims vacías"),
        ] {
            let e = cargar_bytes(&cuerpo, &Limites::default()).unwrap_err();
            assert!(e.to_string().contains("reservaría"), "{nombre}: {e}");
        }
        // lo legítimo sigue entrando: la cota del modelo chico queda muy por debajo del tope
        let b = modelo_chico().encode_to_vec();
        assert!(estimar::estimar(&b).unwrap().bytes < 64 << 10);
        assert!(cargar_bytes(&b, &Limites::default()).is_ok());
    }

    #[test]
    fn cable_mal_formado_da_error_en_la_cota() {
        for b in [vec![0x3A, 0x05, 0x0A], vec![0x00, 0x01], vec![0x3B], vec![0x3A, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]] {
            assert!(estimar::estimar(&b).is_err(), "{b:?}");
            assert!(cargar_bytes(&b, &Limites::default()).is_err());
        }
        // anidado más allá de 100 niveles (TypeProto -> Sequence -> TypeProto ...)
        let mut t: Vec<u8> = Vec::new();
        for _ in 0..80 {
            t = ld(4, &ld(1, &t));
        }
        let b = ld(7, &ld(11, &ld(2, &t)));
        assert!(estimar::estimar(&b).is_err());
    }

    #[test]
    fn atributos_graphs_y_tensors_se_validan() {
        let mut m = modelo_chico();
        let grande = TensorProto { dims: vec![1 << 31, 4], data_type: Some(1), ..Default::default() };
        m.graph.as_mut().unwrap().node[0].attribute.push(AttributeProto { name: Some("x".into()), tensors: vec![grande], ..Default::default() });
        assert!(cargar_bytes(&m.encode_to_vec(), &Limites::default()).is_err());
        let mut m = modelo_chico();
        let mut g = GraphProto::default();
        for _ in 0..10 {
            g = GraphProto { node: vec![NodeProto { attribute: vec![AttributeProto { graphs: vec![g], ..Default::default() }], ..Default::default() }], ..Default::default() };
        }
        m.graph.as_mut().unwrap().node[0].attribute.push(AttributeProto { name: Some("s".into()), graphs: vec![g], ..Default::default() });
        let e = cargar_bytes(&m.encode_to_vec(), &Limites::default()).unwrap_err();
        assert!(e.to_string().contains("anidados"), "{e}");
    }

    #[test]
    fn raw_data_con_largo_incorrecto() {
        let mut m = modelo_chico();
        m.graph.as_mut().unwrap().initializer[0].raw_data = Some(vec![0u8; 7]);
        let m = cargar_bytes(&m.encode_to_vec(), &Limites::default()).unwrap();
        assert!(tensor_a_nucleo(&m.graph.unwrap().initializer[0]).is_err());
    }
}
