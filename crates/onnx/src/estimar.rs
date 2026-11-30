//! Cota de la memoria que reservará `prost` al decodificar un `ModelProto`, calculada ANTES de decodificar recorriendo
//! el formato de cable con el esquema de `onnx.proto`.
//!
//! Sin esto, los límites de `validar` llegan tarde: un archivo de 8 MiB hecho de nodos vacíos (2 bytes cada uno en el
//! cable, `size_of::<NodeProto>()` en memoria) o de cadenas vacías se decodifica entero antes de que nadie cuente los
//! nodos, con una amplificación de dos órdenes de magnitud.
use std::mem::size_of;

use crate::proto;
use nucleo::{ErrorMotor, Resultado};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Msg {
    Model,
    Graph,
    Node,
    Attr,
    ValueInfo,
    Tensor,
    Segment,
    Sparse,
    Type,
    TipoTensor,
    TipoSecuencia,
    TipoMapa,
    TipoOpcional,
    TipoDisperso,
    TipoOpaco,
    Forma,
    Dimension,
    CadCad,
    OpSet,
    Entrenamiento,
    Funcion,
    Anotacion,
    NodoDispositivo,
    Particion,
    EnteroLista,
    DimPartida,
    DimPartidaSimple,
    Dispositivo,
}

enum Campo {
    Mensaje(Msg),
    /// Cadena o bytes: una cabecera de `Vec` más su contenido.
    Bytes,
    /// Escalares repetidos empaquetados como varint: hasta 8 bytes por byte del cable.
    Varints,
    /// Escalares repetidos empaquetados de ancho fijo: lo mismo que en el cable.
    Fijos,
    /// Campo escalar o desconocido (`prost` descarta los desconocidos).
    Otro,
}

fn tam(m: Msg) -> u64 {
    use proto::*;
    (match m {
        Msg::Model => size_of::<ModelProto>(),
        Msg::Graph => size_of::<GraphProto>(),
        Msg::Node => size_of::<NodeProto>(),
        Msg::Attr => size_of::<AttributeProto>(),
        Msg::ValueInfo => size_of::<ValueInfoProto>(),
        Msg::Tensor => size_of::<TensorProto>(),
        Msg::Segment => size_of::<tensor_proto::Segment>(),
        Msg::Sparse => size_of::<SparseTensorProto>(),
        Msg::Type => size_of::<TypeProto>(),
        Msg::TipoTensor => size_of::<type_proto::Tensor>(),
        Msg::TipoSecuencia => size_of::<type_proto::Sequence>(),
        Msg::TipoMapa => size_of::<type_proto::Map>(),
        Msg::TipoOpcional => size_of::<type_proto::Optional>(),
        Msg::TipoDisperso => size_of::<type_proto::SparseTensor>(),
        Msg::TipoOpaco => size_of::<type_proto::Opaque>(),
        Msg::Forma => size_of::<TensorShapeProto>(),
        Msg::Dimension => size_of::<tensor_shape_proto::Dimension>(),
        Msg::CadCad => size_of::<StringStringEntryProto>(),
        Msg::OpSet => size_of::<OperatorSetIdProto>(),
        Msg::Entrenamiento => size_of::<TrainingInfoProto>(),
        Msg::Funcion => size_of::<FunctionProto>(),
        Msg::Anotacion => size_of::<TensorAnnotation>(),
        Msg::NodoDispositivo => size_of::<NodeDeviceConfigurationProto>(),
        Msg::Particion => size_of::<ShardingSpecProto>(),
        Msg::EnteroLista => size_of::<IntIntListEntryProto>(),
        Msg::DimPartida => size_of::<ShardedDimProto>(),
        Msg::DimPartidaSimple => size_of::<SimpleShardedDimProto>(),
        Msg::Dispositivo => size_of::<DeviceConfigurationProto>(),
    }) as u64
}

/// Esquema de los campos de longitud delimitada de `onnx.proto` (el vendorizado en `proto/`).
fn campo(m: Msg, n: u64) -> Campo {
    use Campo::*;
    use Msg::*;
    match (m, n) {
        (Model, 7) => Mensaje(Graph),
        (Model, 8) => Mensaje(OpSet),
        (Model, 14) => Mensaje(CadCad),
        (Model, 20) => Mensaje(Entrenamiento),
        (Model, 25) => Mensaje(Funcion),
        (Model, 26) => Mensaje(Dispositivo),
        (Model, 2 | 3 | 4 | 6) => Bytes,
        (Graph, 1) => Mensaje(Node),
        (Graph, 5) => Mensaje(Tensor),
        (Graph, 15) => Mensaje(Sparse),
        (Graph, 11 | 12 | 13) => Mensaje(ValueInfo),
        (Graph, 14) => Mensaje(Anotacion),
        (Graph, 16) => Mensaje(CadCad),
        (Graph, 2 | 10) => Bytes,
        (Node, 5) => Mensaje(Attr),
        (Node, 9) => Mensaje(CadCad),
        (Node, 10) => Mensaje(NodoDispositivo),
        (Node, 1 | 2 | 3 | 4 | 6 | 7 | 8) => Bytes,
        (Attr, 5 | 10) => Mensaje(Tensor),
        (Attr, 6 | 11) => Mensaje(Graph),
        (Attr, 22 | 23) => Mensaje(Sparse),
        (Attr, 14 | 15) => Mensaje(Type),
        (Attr, 1 | 4 | 9 | 13 | 21) => Bytes,
        (Attr, 7) => Fijos,
        (Attr, 8) => Varints,
        (ValueInfo, 2) => Mensaje(Type),
        (ValueInfo, 4) => Mensaje(CadCad),
        (ValueInfo, 1 | 3) => Bytes,
        (Tensor, 3) => Mensaje(Segment),
        (Tensor, 13 | 16) => Mensaje(CadCad),
        (Tensor, 1 | 5 | 7 | 11) => Varints,
        (Tensor, 4 | 10) => Fijos,
        (Tensor, 6 | 8 | 9 | 12) => Bytes,
        (Sparse, 1 | 2) => Mensaje(Tensor),
        (Sparse, 3) => Varints,
        (Type, 1) => Mensaje(TipoTensor),
        (Type, 4) => Mensaje(TipoSecuencia),
        (Type, 5) => Mensaje(TipoMapa),
        (Type, 7) => Mensaje(TipoOpaco),
        (Type, 8) => Mensaje(TipoDisperso),
        (Type, 9) => Mensaje(TipoOpcional),
        (Type, 6) => Bytes,
        (TipoTensor | TipoDisperso, 2) => Mensaje(Forma),
        (TipoSecuencia | TipoOpcional, 1) => Mensaje(Type),
        (TipoMapa, 2) => Mensaje(Type),
        (TipoOpaco, 1 | 2) => Bytes,
        (Forma, 1) => Mensaje(Dimension),
        (Dimension, 2 | 3) => Bytes,
        (CadCad, 1 | 2) => Bytes,
        (OpSet, 1) => Bytes,
        (Entrenamiento, 1 | 2) => Mensaje(Graph),
        (Entrenamiento, 3 | 4) => Mensaje(CadCad),
        (Funcion, 11) => Mensaje(Attr),
        (Funcion, 7) => Mensaje(Node),
        (Funcion, 9) => Mensaje(OpSet),
        (Funcion, 12) => Mensaje(ValueInfo),
        (Funcion, 14) => Mensaje(CadCad),
        (Funcion, 1 | 4 | 5 | 6 | 8 | 10 | 13) => Bytes,
        (Anotacion, 1) => Bytes,
        (Anotacion, 2) => Mensaje(CadCad),
        (NodoDispositivo, 1) => Bytes,
        (NodoDispositivo, 2) => Mensaje(Particion),
        (Particion, 1) => Bytes,
        (Particion, 2) => Varints,
        (Particion, 3) => Mensaje(EnteroLista),
        (Particion, 4) => Mensaje(DimPartida),
        (EnteroLista, 2) => Varints,
        (DimPartida, 2) => Mensaje(DimPartidaSimple),
        (DimPartidaSimple, 2) => Bytes,
        (Dispositivo, 1 | 3) => Bytes,
        _ => Otro,
    }
}

/// Profundidad máxima de mensajes anidados (la misma que el límite de recursión de `prost`).
const MAX_ANIDADO: usize = 100;
const CABECERA_VEC: u64 = 24;

/// Lo que se cuenta al recorrer el cable.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Cuenta {
    /// Cota de bytes que reservará la decodificación.
    pub bytes: u64,
    /// `NodeProto` en todo el archivo (grafo, subgrafos y funciones).
    pub nodos: u64,
    /// El mayor campo de bytes (se reserva dos veces, una de paso).
    pub mayor_bloque: u64,
}

fn mal(m: &str) -> ErrorMotor {
    ErrorMotor::Entrada(format!("protobuf mal formado: {m}"))
}

fn varint(b: &[u8], i: &mut usize) -> Resultado<u64> {
    let mut v = 0u64;
    for k in 0..10 {
        let byte = *b.get(*i).ok_or_else(|| mal("varint truncado"))?;
        *i += 1;
        v |= ((byte & 0x7F) as u64) << (7 * k);
        if byte < 0x80 {
            return Ok(v);
        }
    }
    Err(mal("varint de más de 10 bytes"))
}

/// Recorre un mensaje de tipo `m` y suma a `c` lo que reservará decodificarlo (sin contar el propio `m`).
fn recorrer(b: &[u8], m: Msg, prof: usize, c: &mut Cuenta) -> Resultado<()> {
    if prof > MAX_ANIDADO {
        return Err(mal("mensajes demasiado anidados"));
    }
    let mut i = 0;
    while i < b.len() {
        let clave = varint(b, &mut i)?;
        let (num, tipo) = (clave >> 3, clave & 7);
        if num == 0 {
            return Err(mal("campo número 0"));
        }
        match tipo {
            0 => {
                varint(b, &mut i)?;
                c.bytes = c.bytes.saturating_add(2 * 8);
            }
            1 | 5 => {
                let n = if tipo == 1 { 8 } else { 4 };
                if b.len() - i < n {
                    return Err(mal("campo fijo truncado"));
                }
                i += n;
                c.bytes = c.bytes.saturating_add(2 * 8);
            }
            2 => {
                let largo = varint(b, &mut i)?;
                if largo > (b.len() - i) as u64 {
                    return Err(mal("longitud más allá del final"));
                }
                let cuerpo = &b[i..i + largo as usize];
                i += largo as usize;
                match campo(m, num) {
                    Campo::Mensaje(hijo) => {
                        if hijo == Msg::Node {
                            c.nodos += 1;
                        }
                        // el `Vec` del padre crece duplicando: hasta 2 veces el tamaño del elemento
                        c.bytes = c.bytes.saturating_add(2 * tam(hijo));
                        recorrer(cuerpo, hijo, prof + 1, c)?;
                    }
                    Campo::Bytes => {
                        c.bytes = c.bytes.saturating_add(2 * CABECERA_VEC + largo);
                        // prost copia el contenido a un `Bytes` intermedio antes de pasarlo al `Vec`
                        c.mayor_bloque = c.mayor_bloque.max(largo);
                    }
                    Campo::Varints => {
                        let n = cuerpo.iter().filter(|&&x| x < 0x80).count() as u64;
                        c.bytes = c.bytes.saturating_add(2 * 8 * n);
                    }
                    Campo::Fijos => c.bytes = c.bytes.saturating_add(largo),
                    Campo::Otro => {}
                }
            }
            _ => return Err(mal(&format!("tipo de cable {tipo} no soportado"))),
        }
    }
    Ok(())
}

/// Cota de la memoria que reservará decodificar `bytes` como `ModelProto`, y cuántos nodos trae.
pub fn estimar(bytes: &[u8]) -> Resultado<Cuenta> {
    let mut c = Cuenta { bytes: tam(Msg::Model), nodos: 0, mayor_bloque: 0 };
    recorrer(bytes, Msg::Model, 0, &mut c)?;
    c.bytes = c.bytes.saturating_add(c.mayor_bloque);
    Ok(c)
}
