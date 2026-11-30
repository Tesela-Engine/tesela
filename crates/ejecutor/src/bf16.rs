//! Ruta bf16 opt-in del ejecutor general: MatMul y Gemm con el segundo operando constante usan pesos bf16
//! empaquetados al compilar (`rutinas::empaquetar_b_bf16`) y activaciones convertidas al vuelo; la acumulación es f32.
//! Las convoluciones densas se pasan a bf16 en `rapida::fusionar`. Sin AVX512_BF16 (o con `TESELA_ISA=avx2`) nada de
//! esto actúa: el empaquetado devuelve `None` y el nodo conserva su operación f32.
use std::sync::Arc;

use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;
use rutinas::BEmpaquetada;

pub use rutinas::Precision;

/// `B` mínima (elementos) para que valga la pena empaquetarla en bf16.
const MIN_B: usize = 1 << 12;

/// Precisión pedida por `TESELA_EJEC_PREC` (`f32` o `bf16`); `F32` si falta o no se reconoce (el ejecutor general no tiene INT8).
pub fn precision_de_env() -> Precision {
    match entorno::var("EJEC_PREC").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("bf16") => Precision::Bf16,
        _ => Precision::F32,
    }
}

/// Capas que se quedan en f32 aunque se pida bf16 (las más sensibles suelen ser las primeras y las últimas): las `prim`
/// primeras y las `ult` últimas Conv densas, y los `ult` últimos MatMul/Gemm de pesos constantes. `TESELA_EJEC_BF16_BORDES=prim,ult`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bordes {
    pub prim: usize,
    pub ult: usize,
}

impl Bordes {
    pub fn de_env() -> Bordes {
        let v = entorno::var("EJEC_BF16_BORDES").unwrap_or_default();
        let mut it = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
        Bordes { prim: it.next().unwrap_or(0), ult: it.next().unwrap_or(0) }
    }

    /// ¿La capa número `i` de `total` va en bf16?
    pub fn permite(&self, i: usize, total: usize) -> bool {
        i >= self.prim && i + self.ult < total
    }
}

/// Lee `Precision` de un texto de la línea de órdenes.
pub fn precision_de_texto(t: &str) -> Option<Precision> {
    match t.trim().to_ascii_lowercase().as_str() {
        "f32" => Some(Precision::F32),
        "bf16" => Some(Precision::Bf16),
        _ => None,
    }
}

fn ejec(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Ejecucion(m.into())
}

/// ¿Es un MatMul/Gemm cuyo segundo operando es una constante f32 matriz con tamaño para valer la pena en bf16?
pub fn es_matmul_constante(nodo: &ir::Nodo, constantes: &std::collections::BTreeMap<ir::ValorId, Tensor>) -> bool {
    let tipo = nodo.op.tipo();
    (tipo == "MatMul" || tipo == "Gemm")
        && nodo.entradas.get(1).copied().flatten().and_then(|id| constantes.get(&id)).is_some_and(|b| b.dtype() == DType::F32 && b.rango() == 2 && b.len() >= MIN_B)
}

/// Si el nodo es un MatMul/Gemm con `B` constante f32 que cabe en bf16, devuelve la operación bf16 (envolviendo la f32 `fb`).
/// `None` = se queda con `fb` (sin hardware, `B` pequeña o forma no soportada).
pub fn operacion_bf16(nodo: &ir::Nodo, constantes: &std::collections::BTreeMap<ir::ValorId, Tensor>, fb: Box<dyn Operacion>) -> Resultado<Result<Box<dyn Operacion>, Box<dyn Operacion>>> {
    operacion_empaquetada(nodo, constantes, fb, true)
}

/// Como `operacion_bf16`; con `bf = false` empaqueta la `B` en f32 (Gemm de pesos constantes en la ruta f32, que antes caía a la
/// referencia escalar). El resultado f32 es el mismo GEMM empaquetado de `MatMul`.
pub fn operacion_empaquetada(nodo: &ir::Nodo, constantes: &std::collections::BTreeMap<ir::ValorId, Tensor>, fb: Box<dyn Operacion>, bf: bool) -> Resultado<Result<Box<dyn Operacion>, Box<dyn Operacion>>> {
    let tipo = nodo.op.tipo();
    if !es_matmul_constante(nodo, constantes) {
        return Ok(Err(fb));
    }
    let Some(b) = nodo.entradas.get(1).copied().flatten().and_then(|id| constantes.get(&id)) else { return Ok(Err(fb)) };
    let (trans_b, alfa, beta) = match &nodo.op {
        ir::Op::General(g) if tipo == "Gemm" => {
            if g.entero("transA").unwrap_or(0) != 0 {
                return Ok(Err(fb));
            }
            (g.entero("transB").unwrap_or(0) != 0, g.real("alpha").unwrap_or(1.0), g.real("beta").unwrap_or(1.0))
        }
        _ => (false, 1.0, 1.0),
    };
    let f = b.forma();
    let (k, n) = if trans_b { (f[1], f[0]) } else { (f[0], f[1]) };
    let bp = if trans_b {
        let mut t = vec![0.0f32; k * n];
        let src = b.f32s();
        for j in 0..n {
            for p in 0..k {
                t[p * n + j] = src[j * k + p];
            }
        }
        if bf { rutinas::empaquetar_b_bf16(k, n, &t) } else { rutinas::empaquetar_b(k, n, &t) }
    } else if bf {
        rutinas::empaquetar_b_bf16(k, n, b.f32s())
    } else {
        rutinas::empaquetar_b(k, n, b.f32s())
    };
    let Some(bp) = bp else { return Ok(Err(fb)) };
    Ok(Ok(Box::new(MatMulBf { fb, bp: Arc::new(bp), k, n, gemm: tipo == "Gemm", alfa, beta })))
}

struct MatMulBf {
    fb: Box<dyn Operacion>,
    bp: Arc<BEmpaquetada>,
    k: usize,
    n: usize,
    gemm: bool,
    alfa: f32,
    beta: f32,
}

impl Operacion for MatMulBf {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(a) = e.first().copied().flatten() else { return Err(ejec("MatMul bf16: falta A")) };
        let (k, n) = (self.k, self.n);
        let f = a.forma();
        let valido = a.dtype() == DType::F32 && f.len() >= 2 && f[f.len() - 1] == k && (!self.gemm || f.len() == 2);
        if !valido {
            return self.fb.ejecutar(e);
        }
        let m: usize = f[..f.len() - 1].iter().product();
        let mut out = Tensor::sin_iniciar_f32(&[m * n])?;
        // con plazo, por tramos de filas con un punto de control entre tramo y tramo
        if crate::plazo::partir(crate::rapidas::mac(1, m, n, k)) {
            for (mm, piezas) in crate::plazo::piezas_gemm(m, n, k, &[(0, 0, 0)]) {
                nucleo::presupuesto::comprobar()?;
                let (oa, _, oc) = piezas[0];
                rutinas::sgemm_lote_emp(mm, &[(oa, oc)], a.f32s(), &self.bp, out.f32s_mut(), crate::rapidas::hilos()).map_err(|x| ejec(x.to_string()))?;
            }
        } else {
            rutinas::sgemm_lote_emp(m, &[(0, 0)], a.f32s(), &self.bp, out.f32s_mut(), crate::rapidas::hilos()).map_err(|x| ejec(x.to_string()))?;
        }
        if self.gemm {
            let c = e.get(2).copied().flatten();
            let o = out.f32s_mut();
            if self.alfa != 1.0 {
                o.iter_mut().for_each(|v| *v *= self.alfa);
            }
            if let Some(c) = c {
                if c.dtype() != DType::F32 {
                    return self.fb.ejecutar(e);
                }
                let cs = c.f32s();
                let b = self.beta;
                if cs.len() == n {
                    for fila in o.chunks_exact_mut(n) {
                        fila.iter_mut().zip(cs).for_each(|(v, x)| *v += b * x);
                    }
                } else if cs.len() == m * n {
                    o.iter_mut().zip(cs).for_each(|(v, x)| *v += b * x);
                } else if cs.len() == m {
                    for (fila, x) in o.chunks_exact_mut(n).zip(cs) {
                        fila.iter_mut().for_each(|v| *v += b * x);
                    }
                } else if cs.len() == 1 {
                    o.iter_mut().for_each(|v| *v += b * cs[0]);
                } else {
                    return self.fb.ejecutar(e);
                }
            }
            return Ok(vec![out.con_forma(&[m, n])?]);
        }
        let mut forma = f[..f.len() - 1].to_vec();
        forma.push(n);
        Ok(vec![out.con_forma(&forma)?])
    }
}

/// `B` constante de un `MatMul` empaquetada en bf16, para fundirlo con su epílogo. `None` = no aplica o sin hardware.
pub fn empaquetar_constante(nodo: &ir::Nodo, constantes: &std::collections::BTreeMap<ir::ValorId, Tensor>) -> Option<Arc<BEmpaquetada>> {
    if !es_matmul_constante(nodo, constantes) || nodo.op.tipo() != "MatMul" {
        return None;
    }
    let b = nodo.entradas.get(1).copied().flatten().and_then(|id| constantes.get(&id))?;
    let (k, n) = (b.forma()[0], b.forma()[1]);
    rutinas::empaquetar_b_bf16(k, n, b.f32s()).map(Arc::new)
}
