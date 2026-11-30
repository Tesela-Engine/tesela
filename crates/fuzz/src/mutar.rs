//! Generador pseudoaleatorio con semilla fija y mutadores (bytes genéricos y estructura de ONNX).
use onnx::proto::{tensor_shape_proto::dimension::Value as ValorDim, type_proto::Value as ValorTipo};
use onnx::{AttributeProto, ModelProto};

pub struct Azar(u64);

impl Azar {
    pub fn nuevo(semilla: u64) -> Azar {
        Azar(semilla.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniforme en `0..n` (`n > 0`).
    pub fn hasta(&mut self, n: usize) -> usize {
        (self.u64() % n.max(1) as u64) as usize
    }
    pub fn moneda(&mut self, p: f64) -> bool {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

pub const ENTEROS: [i64; 22] = [
    0, 1, 2, 3, 4, 7, 16, 31, 32, 33, -1, -2, -32, 255, 65535, 1 << 16, 1 << 31, (1 << 31) - 1, 1 << 32, 1 << 40, i64::MAX, i64::MIN,
];
pub const FLOTANTES: [f32; 10] = [0.0, -0.0, 1.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN_POSITIVE, 1e-45];

/// Mutación genérica de bytes: 1 a 8 operaciones apiladas, sin pasar de `max_largo`.
pub fn bytes(az: &mut Azar, v: &mut Vec<u8>, otras: &[Vec<u8>], max_largo: usize) {
    let n_ops = 1 + az.hasta(8);
    for _ in 0..n_ops {
        let largo = v.len();
        match az.hasta(10) {
            0 if largo > 0 => {
                let i = az.hasta(largo);
                v[i] ^= 1 << az.hasta(8);
            }
            1 if largo > 0 => {
                let i = az.hasta(largo);
                v[i] = [0u8, 0xFF, 0x7F, 0x80, 1, 0x40][az.hasta(6)];
            }
            2 if largo > 0 => {
                let i = az.hasta(largo);
                v[i] = az.u64() as u8;
            }
            3 if largo >= 8 => {
                let i = az.hasta(largo - 7);
                let x = ENTEROS[az.hasta(ENTEROS.len())];
                let ancho = [1usize, 2, 4, 8][az.hasta(4)];
                let b = if az.moneda(0.5) { x.to_le_bytes() } else { x.to_be_bytes() };
                v[i..i + ancho].copy_from_slice(&b[..ancho]);
            }
            4 if largo > 1 => {
                let i = az.hasta(largo);
                let n = 1 + az.hasta((largo - i).min(64));
                v.drain(i..(i + n).min(largo));
            }
            5 if largo < max_largo => {
                let i = az.hasta(largo + 1);
                let n = 1 + az.hasta(32);
                let nuevos: Vec<u8> = (0..n).map(|_| az.u64() as u8).collect();
                v.splice(i..i, nuevos);
            }
            6 if largo > 1 && largo < max_largo => {
                let a = az.hasta(largo);
                let n = 1 + az.hasta((largo - a).min(256));
                let trozo = v[a..(a + n).min(largo)].to_vec();
                let i = az.hasta(largo + 1);
                v.splice(i..i, trozo);
            }
            7 if largo > 1 => {
                v.truncate(az.hasta(largo));
            }
            8 if !otras.is_empty() && largo > 0 => {
                let o = &otras[az.hasta(otras.len())];
                if !o.is_empty() {
                    let a = az.hasta(o.len());
                    let n = 1 + az.hasta((o.len() - a).min(512));
                    let i = az.hasta(largo);
                    let fin = (i + n).min(largo);
                    v.splice(i..fin, o[a..(a + n).min(o.len())].iter().copied());
                }
            }
            _ if largo > 0 => {
                let i = az.hasta(largo);
                v[i] = v[i].wrapping_add(1 + az.hasta(4) as u8);
            }
            _ => v.push(az.u64() as u8),
        }
    }
    v.truncate(max_largo);
}

fn atributo(az: &mut Azar, a: &mut AttributeProto) {
    match az.hasta(6) {
        0 => a.i = Some(ENTEROS[az.hasta(ENTEROS.len())]),
        1 if !a.ints.is_empty() => {
            let k = az.hasta(a.ints.len());
            a.ints[k] = ENTEROS[az.hasta(ENTEROS.len())];
        }
        2 => {
            let n = az.hasta(9);
            a.ints = (0..n).map(|_| ENTEROS[az.hasta(ENTEROS.len())]).collect();
        }
        3 => a.f = Some(FLOTANTES[az.hasta(FLOTANTES.len())]),
        4 if !a.floats.is_empty() => {
            let k = az.hasta(a.floats.len());
            a.floats[k] = FLOTANTES[az.hasta(FLOTANTES.len())];
        }
        _ => a.r#type = Some(az.hasta(16) as i32),
    }
}

/// Mutación estructural de un modelo ONNX: dimensiones de entrada, atributos, formas y datos de inicializadores,
/// conexiones entre nodos y tipos de operación.
pub fn modelo(az: &mut Azar, m: &mut ModelProto) {
    let Some(g) = m.graph.as_mut() else { return };
    let tipos: Vec<String> = g.node.iter().filter_map(|n| n.op_type.clone()).collect();
    let nombres: Vec<String> =
        g.node.iter().flat_map(|n| n.output.iter().cloned()).chain(g.initializer.iter().filter_map(|t| t.name.clone())).collect();
    for _ in 0..1 + az.hasta(3) {
        match az.hasta(9) {
            0 if !g.input.is_empty() => {
                let k = az.hasta(g.input.len());
                if let Some(ValorTipo::TensorType(tt)) = g.input[k].r#type.as_mut().and_then(|t| t.value.as_mut())
                    && let Some(sh) = tt.shape.as_mut()
                    && !sh.dim.is_empty()
                {
                    let d = az.hasta(sh.dim.len());
                    sh.dim[d].value = Some(if az.moneda(0.2) {
                        ValorDim::DimParam(["N", "W", "", "H"][az.hasta(4)].into())
                    } else {
                        ValorDim::DimValue(ENTEROS[az.hasta(ENTEROS.len())])
                    });
                }
            }
            1 | 2 if !g.node.is_empty() => {
                let k = az.hasta(g.node.len());
                let n = &mut g.node[k];
                if !n.attribute.is_empty() {
                    let j = az.hasta(n.attribute.len());
                    atributo(az, &mut n.attribute[j]);
                }
            }
            3 if !g.initializer.is_empty() => {
                let k = az.hasta(g.initializer.len());
                let t = &mut g.initializer[k];
                if !t.dims.is_empty() {
                    let d = az.hasta(t.dims.len());
                    t.dims[d] = [0, 1, 2, 3, 16, 48, 4096, -1][az.hasta(8)];
                    if az.moneda(0.7) {
                        let n: i64 = t.dims.iter().fold(1i64, |a, &d| a.saturating_mul(d)).clamp(0, 1 << 24);
                        let tam = if t.data_type == Some(7) { 8 } else { 4 };
                        t.raw_data = Some(vec![0u8; n as usize * tam]);
                        t.float_data.clear();
                        t.int64_data.clear();
                    }
                } else {
                    t.dims.push(ENTEROS[az.hasta(6)]);
                }
            }
            4 if !g.initializer.is_empty() => {
                let k = az.hasta(g.initializer.len());
                let t = &mut g.initializer[k];
                if let Some(r) = t.raw_data.as_mut()
                    && r.len() >= 8
                {
                    if t.data_type == Some(7) {
                        let i = az.hasta(r.len() / 8) * 8;
                        r[i..i + 8].copy_from_slice(&ENTEROS[az.hasta(ENTEROS.len())].to_le_bytes());
                    } else {
                        let i = az.hasta(r.len() / 4) * 4;
                        r[i..i + 4].copy_from_slice(&FLOTANTES[az.hasta(FLOTANTES.len())].to_le_bytes());
                    }
                }
            }
            5 if !g.node.is_empty() && !nombres.is_empty() => {
                let k = az.hasta(g.node.len());
                let n = &mut g.node[k];
                if !n.input.is_empty() {
                    let j = az.hasta(n.input.len());
                    n.input[j] = nombres[az.hasta(nombres.len())].clone();
                }
            }
            6 if !g.node.is_empty() => {
                let k = az.hasta(g.node.len());
                let n = &mut g.node[k];
                match az.hasta(3) {
                    0 => {
                        n.input.pop();
                    }
                    1 => n.input.push(String::new()),
                    _ => n.output.push(format!("extra{k}")),
                }
            }
            7 if !g.node.is_empty() && !tipos.is_empty() => {
                let k = az.hasta(g.node.len());
                g.node[k].op_type = Some(tipos[az.hasta(tipos.len())].clone());
            }
            _ if g.node.len() > 1 => {
                let k = az.hasta(g.node.len());
                if az.moneda(0.5) {
                    g.node.remove(k);
                } else {
                    let n = g.node[k].clone();
                    g.node.insert(az.hasta(g.node.len()), n);
                }
            }
            _ => {}
        }
    }
}
