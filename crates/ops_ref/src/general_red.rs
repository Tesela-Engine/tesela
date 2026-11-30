//! Reducciones y cálculo denso de las operaciones generales: ReduceMin/Max/Sum/Prod/L1/L2/LogSum/LogSumExp/SumSquare,
//! ArgMax/ArgMin, TopK, LayerNormalization, Gemm, Einsum, LogSoftmax, Hardmax, InstanceNormalization,
//! GroupNormalization, LRN, MeanVarianceNormalization, LpNormalization, GlobalMaxPool y Dropout.

use nucleo::{DType, Resultado, Tensor, strides_contiguos};

use crate::general::{Ctx, Inf, Sd, Val, enteros_de, recorrer, recorrer_vigilado, reg};
use ir::Nodo;
use crate::registro::Registro;
use crate::util::*;

#[derive(Clone, Copy, PartialEq)]
enum Red {
    Min,
    Max,
    Sum,
    Prod,
    L1,
    L2,
    LogSum,
    LogSumExp,
    SumSq,
}

pub(crate) fn registrar(r: &mut Registro) {
    // Los ejes son atributo hasta el opset 17 (13 en ReduceSum) y entrada después.
    reg!(r, "ReduceMin", 1, |c, e| reducir(c, e, "ReduceMin", Red::Min, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceMax", 1, |c, e| reducir(c, e, "ReduceMax", Red::Max, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceSum", 1, |c, e| reducir(c, e, "ReduceSum", Red::Sum, 13), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceProd", 1, |c, e| reducir(c, e, "ReduceProd", Red::Prod, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceL1", 1, |c, e| reducir(c, e, "ReduceL1", Red::L1, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceL2", 1, |c, e| reducir(c, e, "ReduceL2", Red::L2, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceLogSum", 1, |c, e| reducir(c, e, "ReduceLogSum", Red::LogSum, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceLogSumExp", 1, |c, e| reducir(c, e, "ReduceLogSumExp", Red::LogSumExp, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReduceSumSquare", 1, |c, e| reducir(c, e, "ReduceSumSquare", Red::SumSq, 18), Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ArgMax", 1, |c, e| arg(c, e, true), Inf::Desc(&[Sd::Entero]));
    reg!(r, "ArgMin", 1, |c, e| arg(c, e, false), Inf::Desc(&[Sd::Entero]));
    reg!(r, "TopK", 1, top_k, Inf::Desc(&[Sd::Ent0, Sd::Entero]));
    reg!(r, "LayerNormalization", 17, layer_norm, Inf::Desc(&[Sd::Ent0, Sd::Real, Sd::Real]));
    reg!(r, "Gemm", 7, gemm, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "Einsum", 12, einsum, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "LogSoftmax", 1, |c, e| softmax_log(c, e, "LogSoftmax"), Inf::Igual);
    reg!(r, "Hardmax", 1, hardmax, Inf::Igual);
    reg!(r, "InstanceNormalization", 6, instance_norm, Inf::Igual);
    reg!(r, "GroupNormalization", 18, group_norm, Inf::Igual);
    reg!(r, "LRN", 1, lrn, Inf::Igual);
    reg!(r, "MeanVarianceNormalization", 9, mvn, Inf::Igual);
    reg!(r, "LpNormalization", 1, lp_norm, Inf::Igual);
    reg!(r, "GlobalMaxPool", 1, global_max, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "Dropout", 7, dropout, Inf::Desc(&[Sd::Ent0, Sd::Entero]));
    reg!(r, "RMSNormalization", 23, rms_norm, Inf::Igual);
    reg!(r, "LSTM", 1, lstm, Inf::Desc(&[Sd::Ent0, Sd::Ent0, Sd::Ent0]));
}

/// Ejes de reducción con signo → conjunto de ejes normalizados (vacío = todos, salvo `noop`).
fn ejes_reduccion(c: &Ctx, e: &[Option<&Tensor>], r: usize, desde_entrada: i64) -> Resultado<(Vec<bool>, bool)> {
    let crudos: Option<Vec<i64>> = if c.opset >= desde_entrada {
        entrada_opt(e, 1).map(enteros_de).transpose()?
    } else {
        c.g.enteros("axes").map(|v| v.to_vec())
    };
    let noop = c.g.entero("noop_with_empty_axes").unwrap_or(0) != 0;
    let mut marca = vec![false; r];
    match crudos {
        Some(v) if !v.is_empty() => {
            for a in v {
                marca[norm_eje(a, r)?] = true;
            }
            Ok((marca, false))
        }
        _ => {
            if noop {
                Ok((marca, true))
            } else {
                Ok((vec![true; r], false))
            }
        }
    }
}

fn reducir(c: &Ctx, e: &[Option<&Tensor>], nom: &str, modo: Red, desde_entrada: i64) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, nom)?;
    let r = x.rango();
    let (marca, noop) = ejes_reduccion(c, e, r, desde_entrada)?;
    if noop {
        return Ok(vec![x.clone()]);
    }
    let mantener = c.g.entero("keepdims").unwrap_or(1) != 0;
    let forma_k: Vec<usize> = (0..r).map(|d| if marca[d] { 1 } else { x.forma()[d] }).collect();
    let forma_s: Vec<usize> = if mantener { forma_k.clone() } else { (0..r).filter(|&d| !marca[d]).map(|d| x.forma()[d]).collect() };
    let st_k = strides_contiguos(&forma_k);
    let n_out: usize = forma_k.iter().product();
    let mut destino = Vec::with_capacity(x.len());
    recorrer(x.forma(), |i, _| destino.push((0..r).map(|d| if marca[d] { 0 } else { i[d] * st_k[d] }).sum::<usize>()));
    match x.dtype() {
        DType::F32 => {
            let xs = x.f32s();
            let inicio = match modo {
                Red::Min => f64::INFINITY,
                Red::Max => f64::NEG_INFINITY,
                Red::Prod => 1.0,
                _ => 0.0,
            };
            let mut acc = vec![inicio; n_out];
            match modo {
                Red::LogSumExp => {
                    let mut mx = vec![f64::NEG_INFINITY; n_out];
                    for (k, &v) in xs.iter().enumerate() {
                        mx[destino[k]] = mx[destino[k]].max(v as f64);
                    }
                    for (k, &v) in xs.iter().enumerate() {
                        acc[destino[k]] += ((v as f64) - mx[destino[k]]).exp();
                    }
                    for k in 0..n_out {
                        acc[k] = acc[k].ln() + mx[k];
                    }
                }
                _ => {
                    for (k, &v) in xs.iter().enumerate() {
                        let v = v as f64;
                        let a = &mut acc[destino[k]];
                        match modo {
                            Red::Min => *a = if v.is_nan() || *a > v { v } else { *a },
                            Red::Max => *a = if v.is_nan() || *a < v { v } else { *a },
                            Red::Sum | Red::LogSum => *a += v,
                            Red::Prod => *a *= v,
                            Red::L1 => *a += v.abs(),
                            Red::L2 | Red::SumSq => *a += v * v,
                            Red::LogSumExp => {}
                        }
                    }
                    for a in acc.iter_mut() {
                        match modo {
                            Red::L2 => *a = a.sqrt(),
                            Red::LogSum => *a = a.ln(),
                            _ => {}
                        }
                    }
                }
            }
            let d: Vec<f32> = acc.iter().map(|&v| v as f32).collect();
            Ok(vec![Tensor::desde_f32(&forma_s, &d)?])
        }
        DType::I64 => {
            let xs = x.i64s();
            let inicio = match modo {
                Red::Min => i64::MAX,
                Red::Max => i64::MIN,
                Red::Prod => 1,
                _ => 0,
            };
            let mut acc = vec![inicio; n_out];
            for (k, &v) in xs.iter().enumerate() {
                let a = &mut acc[destino[k]];
                match modo {
                    Red::Min => *a = (*a).min(v),
                    Red::Max => *a = (*a).max(v),
                    Red::Sum => *a = a.wrapping_add(v),
                    Red::Prod => *a = a.wrapping_mul(v),
                    Red::L1 => *a = a.wrapping_add(v.abs()),
                    Red::SumSq => *a = a.wrapping_add(v.wrapping_mul(v)),
                    _ => return Err(ejec(format!("{nom} no admite enteros"))),
                }
            }
            Ok(vec![Tensor::desde_i64(&forma_s, &acc)?])
        }
        o => Err(ejec(format!("{nom}: tipo {o:?}"))),
    }
}

fn arg(c: &Ctx, e: &[Option<&Tensor>], maximo: bool) -> Resultado<Vec<Tensor>> {
    let nom = if maximo { "ArgMax" } else { "ArgMin" };
    let x = entrada(e, 0, nom)?;
    let r = x.rango();
    let eje = norm_eje(c.g.entero("axis").unwrap_or(0), r)?;
    let mantener = c.g.entero("keepdims").unwrap_or(1) != 0;
    let ultimo = c.g.entero("select_last_index").unwrap_or(0) != 0;
    let st = strides_contiguos(x.forma());
    let largo = x.forma()[eje];
    let mut forma_k = x.forma().to_vec();
    forma_k[eje] = 1;
    let forma_s: Vec<usize> = if mantener { forma_k.clone() } else { (0..r).filter(|&d| d != eje).map(|d| x.forma()[d]).collect() };
    let v: Vec<f64> = match x.dtype() {
        DType::F32 => x.f32s().iter().map(|&q| q as f64).collect(),
        _ => x.i64s().iter().map(|&q| q as f64).collect(),
    };
    let mut sal = Vec::new();
    recorrer(&forma_k, |i, _| {
        let base: usize = i.iter().enumerate().map(|(d, &p)| p * st[d]).sum();
        let mut mejor = 0usize;
        for k in 1..largo {
            let a = v[base + k * st[eje]];
            let b = v[base + mejor * st[eje]];
            let mejora = if maximo { a > b || (ultimo && a == b) } else { a < b || (ultimo && a == b) };
            if mejora {
                mejor = k;
            }
        }
        sal.push(mejor as i64);
    });
    Ok(vec![Tensor::desde_i64(&forma_s, &sal)?])
}

fn top_k(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "TopK")?;
    let r = x.rango();
    let eje = norm_eje(c.g.entero("axis").unwrap_or(-1), r)?;
    let mayor = c.g.entero("largest").unwrap_or(1) != 0;
    let k = if c.opset >= 10 {
        escalar_de(&enteros_de(entrada(e, 1, "TopK")?)?)?
    } else {
        c.g.entero("k").ok_or_else(|| ejec("TopK sin k"))?
    };
    let k = usize::try_from(k).map_err(|_| ejec("TopK: k negativo"))?;
    let largo = x.forma()[eje];
    if k > largo {
        return Err(ejec("TopK: k mayor que la dimensión"));
    }
    let mut forma_o = x.forma().to_vec();
    forma_o[eje] = k;
    // las salidas se reservan (y se cuentan) antes y se escriben directo; la única memoria de trabajo es el orden de
    // una fila (y su par al fusionar con plazo). Antes: una copia en f64, los valores sueltos y dos salidas intermedias,
    // unos 60 B por elemento fuera del presupuesto.
    let externo: usize = x.forma()[..eje].iter().product();
    let interno: usize = x.forma()[eje + 1..].iter().product();
    let (xf, xe) = match x.dtype() {
        DType::F32 => (x.f32s(), &[][..]),
        DType::I64 => (&[][..], x.i64s()),
        o => return Err(ejec(format!("TopK: tipo {o:?} sin soporte"))),
    };
    let clave = |i: usize| if xe.is_empty() { xf[i] as f64 } else { xe[i] as f64 };
    let mut sal_i = Tensor::ceros_i64(&forma_o)?;
    let mut sal_v = if xe.is_empty() { Tensor::sin_iniciar_f32(&forma_o)? } else { Tensor::ceros_i64(&forma_o)? };
    let mut orden = crate::util::reservar::<usize>(&[largo])?;
    let (si, sv) = (sal_i.i64s_mut(), &mut sal_v);
    let (mut svf, mut sve) = (Vec::new(), Vec::new());
    let (svf, sve): (&mut [f32], &mut [i64]) = if xe.is_empty() {
        (sv.f32s_mut(), &mut sve[..])
    } else {
        (&mut svf[..], sv.i64s_mut())
    };
    for o in 0..externo {
        for q in 0..interno {
            if (o * interno + q) & 0xFFFF == 0 {
                nucleo::presupuesto::comprobar()?;
            }
            let base = o * largo * interno + q;
            let base_o = o * k * interno + q;
            orden.clear();
            orden.extend(0..largo);
            ordenar_vigilado(&mut orden, |&a: &usize, &b: &usize| {
                let o = crate::general::cmp_con_nan(clave(base + a * interno), clave(base + b * interno), true);
                if mayor { o.reverse() } else { o }.then(a.cmp(&b))
            })?;
            for (j, &p) in orden.iter().take(k).enumerate() {
                let (d, s) = (base_o + j * interno, base + p * interno);
                si[d] = p as i64;
                if xe.is_empty() { svf[d] = xf[s] } else { sve[d] = xe[s] }
            }
        }
    }
    Ok(vec![sal_v, sal_i])
}

/// ordena `v` con `cmp`. Sin plazo, o con menos de 2^22 elementos, un solo
/// `sort_by`, como siempre; con plazo, trozos de 2^20 ordenados y fusiones de abajo arriba con un punto de control cada
/// 2^20 elementos movidos (el par de la fusión cuenta en el presupuesto). `cmp` es un orden total (los empates se
/// deciden por índice), así que el resultado es el mismo de un solo `sort_by`.
pub(crate) fn ordenar_vigilado(v: &mut Vec<usize>, cmp: impl Fn(&usize, &usize) -> std::cmp::Ordering) -> Resultado<()> {
    const TROZO: usize = 1 << 20;
    let n = v.len();
    if n <= 4 * TROZO || !nucleo::presupuesto::vigilado() {
        v.sort_by(cmp);
        return Ok(());
    }
    for c in v.chunks_mut(TROZO) {
        nucleo::presupuesto::comprobar()?;
        c.sort_by(&cmp);
    }
    let mut a = std::mem::take(v);
    let mut b = crate::util::reservar::<usize>(&[n])?;
    b.resize(n, 0);
    let mut ancho = TROZO;
    let mut movidos = 0usize;
    while ancho < n {
        for ini in (0..n).step_by(2 * ancho) {
            let (mid, fin) = ((ini + ancho).min(n), (ini + 2 * ancho).min(n));
            let (mut i, mut j) = (ini, mid);
            for d in ini..fin {
                movidos += 1;
                if movidos & (TROZO - 1) == 0 {
                    nucleo::presupuesto::comprobar()?;
                }
                if j >= fin || (i < mid && cmp(&a[i], &a[j]) != std::cmp::Ordering::Greater) {
                    b[d] = a[i];
                    i += 1;
                } else {
                    b[d] = a[j];
                    j += 1;
                }
            }
        }
        std::mem::swap(&mut a, &mut *b);
        ancho *= 2;
    }
    *v = a;
    Ok(())
}

fn layer_norm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "LayerNormalization")?;
    let escala = entrada(e, 1, "LayerNormalization")?.exigir_f32()?;
    let sesgo = entrada_opt(e, 2).map(|t| t.exigir_f32()).transpose()?;
    let r = x.rango();
    let eje = norm_eje(c.g.entero("axis").unwrap_or(-1), r)?;
    let eps = c.g.real("epsilon").unwrap_or(1e-5) as f64;
    let interior: usize = x.forma()[eje..].iter().product();
    let filas: usize = x.forma()[..eje].iter().product();
    if escala.len() != interior || sesgo.is_some_and(|b| b.len() != interior) {
        return Err(ejec("LayerNormalization: escala o sesgo con tamaño distinto al de los ejes normalizados"));
    }
    let xs = x.exigir_f32()?;
    let mut y = vec![0.0f32; xs.len()];
    let (mut medias, mut inv) = (vec![0.0f32; filas], vec![0.0f32; filas]);
    for f in 0..filas {
        let fila = &xs[f * interior..(f + 1) * interior];
        let m = fila.iter().map(|&v| v as f64).sum::<f64>() / interior as f64;
        let var = fila.iter().map(|&v| (v as f64 - m) * (v as f64 - m)).sum::<f64>() / interior as f64;
        let iv = 1.0 / (var + eps).sqrt();
        medias[f] = m as f32;
        inv[f] = iv as f32;
        for j in 0..interior {
            let mut q = (fila[j] as f64 - m) * iv * escala[j] as f64;
            if let Some(b) = sesgo {
                q += b[j] as f64;
            }
            y[f * interior + j] = q as f32;
        }
    }
    let mut forma_m = x.forma().to_vec();
    for d in eje..r {
        forma_m[d] = 1;
    }
    Ok(vec![Tensor::desde_f32(x.forma(), &y)?, Tensor::desde_f32(&forma_m, &medias)?, Tensor::desde_f32(&forma_m, &inv)?])
}

fn gemm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (a, b) = (entrada(e, 0, "Gemm")?, entrada(e, 1, "Gemm")?);
    let alfa = c.g.real("alpha").unwrap_or(1.0) as f64;
    let beta = c.g.real("beta").unwrap_or(1.0) as f64;
    let (ta, tb) = (c.g.entero("transA").unwrap_or(0) != 0, c.g.entero("transB").unwrap_or(0) != 0);
    if a.rango() != 2 || b.rango() != 2 {
        return Err(ejec("Gemm necesita matrices"));
    }
    let (m, k) = if ta { (a.forma()[1], a.forma()[0]) } else { (a.forma()[0], a.forma()[1]) };
    let (k2, n) = if tb { (b.forma()[1], b.forma()[0]) } else { (b.forma()[0], b.forma()[1]) };
    if k != k2 {
        return Err(ejec(format!("Gemm: dimensiones internas {k} y {k2}")));
    }
    // m y n salen de dos entradas distintas: [m, 0] x [0, n] tiene cero elementos y m·n puede no caber
    nucleo::comprobar_forma(&[m, n])?;
    let cs = entrada_opt(e, 2);
    if let Some(t) = cs
        && forma_broadcast(t.forma(), &[m, n])? != [m, n]
    {
        return Err(ejec(format!("Gemm: C de forma {:?} no se transmite a [{m}, {n}]", t.forma())));
    }
    let (xa, xb) = (a.exigir_f32()?, b.exigir_f32()?);
    let mut sal = vec![0.0f64; m * n];
    for i in 0..m {
        nucleo::presupuesto::comprobar()?;
        for p in 0..k {
            let av = if ta { xa[p * m + i] } else { xa[i * k + p] } as f64;
            if av == 0.0 {
                continue;
            }
            for j in 0..n {
                let bv = if tb { xb[j * k + p] } else { xb[p * n + j] } as f64;
                sal[i * n + j] += av * bv;
            }
        }
    }
    let ic = cs.map(|t| crate::general::indices_bcast(t.forma(), &[m, n])).transpose()?;
    let mut d = Vec::with_capacity(m * n);
    for q in 0..m * n {
        let mut v = alfa * sal[q];
        if let (Some(t), Some(ic)) = (cs, &ic) {
            v += beta * t.exigir_f32()?[ic[q]] as f64;
        }
        d.push(v as f32);
    }
    Ok(vec![Tensor::desde_f32(&[m, n], &d)?])
}

fn einsum(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let ecu = c.g.cadena("equation").ok_or_else(|| ejec("Einsum sin ecuación"))?.replace(' ', "");
    let (izq, der) = match ecu.split_once("->") {
        Some((a, b)) => (a.to_string(), Some(b.to_string())),
        None => (ecu.clone(), None),
    };
    let terminos: Vec<&str> = izq.split(',').collect();
    if terminos.len() != e.len() {
        return Err(ejec("Einsum: número de operandos distinto del de la ecuación"));
    }
    let ops: Vec<&Tensor> = (0..e.len()).map(|i| entrada(e, i, "Einsum")).collect::<Resultado<_>>()?;
    // Los puntos suspensivos se reemplazan por etiquetas mayúsculas (alineadas por la derecha).
    let mut max_elip = 0usize;
    let mut tr: Vec<Vec<char>> = Vec::new();
    for (t, op) in terminos.iter().zip(&ops) {
        let n_letras = t.chars().filter(|c| c.is_ascii_alphabetic()).count();
        if t.contains("...") {
            let k = op.rango().checked_sub(n_letras).ok_or_else(|| ejec("Einsum: rango menor que las etiquetas"))?;
            max_elip = max_elip.max(k);
            let etiquetas: Vec<char> = (0..k).map(|j| (b'A' + (max_elip.max(k) - k + j) as u8) as char).collect();
            let _ = etiquetas;
        }
        tr.push(Vec::new());
    }
    let tam_elip = max_elip;
    for (i, t) in terminos.iter().enumerate() {
        let n_letras = t.chars().filter(|c| c.is_ascii_alphabetic()).count();
        let k = ops[i].rango() - n_letras;
        let mut v = Vec::new();
        let mut it = t.chars().peekable();
        while let Some(ch) = it.next() {
            if ch == '.' {
                it.next();
                it.next();
                for j in 0..k {
                    v.push((b'A' + (tam_elip - k + j) as u8) as char);
                }
            } else {
                v.push(ch);
            }
        }
        if v.len() != ops[i].rango() {
            return Err(ejec("Einsum: etiquetas y rango no coinciden"));
        }
        tr[i] = v;
    }
    let salida: Vec<char> = match der {
        Some(d) => {
            let mut v = Vec::new();
            let mut it = d.chars().peekable();
            while let Some(ch) = it.next() {
                if ch == '.' {
                    it.next();
                    it.next();
                    for j in 0..tam_elip {
                        v.push((b'A' + j as u8) as char);
                    }
                } else {
                    v.push(ch);
                }
            }
            v
        }
        None => {
            let mut cuenta = std::collections::BTreeMap::new();
            for t in &tr {
                for &ch in t {
                    *cuenta.entry(ch).or_insert(0) += 1;
                }
            }
            let mut v: Vec<char> = (0..tam_elip).map(|j| (b'A' + j as u8) as char).collect();
            v.extend(cuenta.iter().filter(|(ch, n)| **n == 1 && ch.is_ascii_lowercase()).map(|(ch, _)| *ch));
            v
        }
    };
    let mut etiquetas: Vec<char> = Vec::new();
    for t in &tr {
        for &ch in t {
            if !etiquetas.contains(&ch) {
                etiquetas.push(ch);
            }
        }
    }
    let mut tam = vec![1usize; etiquetas.len()];
    for (t, op) in tr.iter().zip(&ops) {
        for (d, &ch) in t.iter().enumerate() {
            let p = etiquetas.iter().position(|&x| x == ch).unwrap_or(0);
            let n = op.forma()[d];
            if n != 1 || tam[p] == 1 {
                if tam[p] != 1 && tam[p] != n {
                    return Err(ejec("Einsum: dimensiones incompatibles para una etiqueta"));
                }
                tam[p] = n;
            }
        }
    }
    let pos_sal: Vec<usize> = salida.iter().map(|ch| etiquetas.iter().position(|x| x == ch).ok_or_else(|| ejec("Einsum: etiqueta de salida sin entrada"))).collect::<Resultado<_>>()?;
    let forma_s: Vec<usize> = pos_sal.iter().map(|&p| tam[p]).collect();
    let st_s = strides_contiguos(&forma_s);
    // strides por etiqueta de cada operando (0 si no la tiene o la dimensión es 1)
    let mut strides: Vec<Vec<usize>> = Vec::new();
    for (t, op) in tr.iter().zip(&ops) {
        let st = strides_contiguos(op.forma());
        let mut s = vec![0usize; etiquetas.len()];
        for (d, &ch) in t.iter().enumerate() {
            let p = etiquetas.iter().position(|&x| x == ch).unwrap_or(0);
            if op.forma()[d] != 1 {
                s[p] += st[d];
            }
        }
        strides.push(s);
    }
    let mut s_out = vec![0usize; etiquetas.len()];
    for (j, &p) in pos_sal.iter().enumerate() {
        s_out[p] += st_s[j];
    }
    let datos: Vec<&[f32]> = ops.iter().map(|t| t.exigir_f32()).collect::<Resultado<_>>()?;
    // la salida se comprueba ANTES de reservarla: "i,j->ij" de dos [2^20] pedía 8 TiB y abortaba el proceso.
    let mut acc = vec![0.0f64; nucleo::comprobar_forma(&forma_s)?];
    recorrer_vigilado(&tam, |idx| {
        let mut p = 1.0f64;
        for (o, d) in datos.iter().enumerate() {
            let off: usize = idx.iter().zip(&strides[o]).map(|(i, s)| i * s).sum();
            p *= d[off] as f64;
        }
        let so: usize = idx.iter().zip(&s_out).map(|(i, s)| i * s).sum();
        acc[so] += p;
    })?;
    let d: Vec<f32> = acc.iter().map(|&v| v as f32).collect();
    Ok(vec![Tensor::desde_f32(&forma_s, &d)?])
}

fn softmax_log(c: &Ctx, e: &[Option<&Tensor>], nom: &str) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, nom)?;
    let r = x.rango();
    // Antes del opset 13 el eje por omisión era 1 y se aplanaba desde ahí; después, -1.
    let por_omision = if c.opset >= 13 { -1 } else { 1 };
    let eje = norm_eje(c.g.entero("axis").unwrap_or(por_omision), r)?;
    let (filas, cols) = if c.opset >= 13 {
        (x.forma()[..eje].iter().product::<usize>() * x.forma()[eje + 1..].iter().product::<usize>(), x.forma()[eje])
    } else {
        (x.forma()[..eje].iter().product::<usize>(), x.forma()[eje..].iter().product::<usize>())
    };
    let xs = x.exigir_f32()?;
    let mut y = vec![0.0f32; xs.len()];
    let inner: usize = if c.opset >= 13 { x.forma()[eje + 1..].iter().product() } else { 1 };
    let outer = if c.opset >= 13 { x.forma()[..eje].iter().product::<usize>() } else { filas };
    let largo = if c.opset >= 13 { cols } else { cols };
    for o in 0..outer {
        for i in 0..inner {
            let at = |k: usize| o * largo * inner + k * inner + i;
            let m = (0..largo).map(|k| xs[at(k)] as f64).fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = (0..largo).map(|k| (xs[at(k)] as f64 - m).exp()).sum();
            for k in 0..largo {
                y[at(k)] = (xs[at(k)] as f64 - m - s.ln()) as f32;
            }
        }
    }
    Ok(vec![Tensor::desde_f32(x.forma(), &y)?])
}

fn hardmax(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Hardmax")?;
    let r = x.rango();
    let por_omision = if c.opset >= 13 { -1 } else { 1 };
    let eje = norm_eje(c.g.entero("axis").unwrap_or(por_omision), r)?;
    let (outer, largo, inner) = if c.opset >= 13 {
        (x.forma()[..eje].iter().product::<usize>(), x.forma()[eje], x.forma()[eje + 1..].iter().product::<usize>())
    } else {
        (x.forma()[..eje].iter().product::<usize>(), x.forma()[eje..].iter().product::<usize>(), 1)
    };
    let xs = x.exigir_f32()?;
    let mut y = vec![0.0f32; xs.len()];
    for o in 0..outer {
        for i in 0..inner {
            let at = |k: usize| o * largo * inner + k * inner + i;
            let mut mejor = 0;
            for k in 1..largo {
                if xs[at(k)] > xs[at(mejor)] {
                    mejor = k;
                }
            }
            y[at(mejor)] = 1.0;
        }
    }
    Ok(vec![Tensor::desde_f32(x.forma(), &y)?])
}

fn normalizar_grupos(x: &Tensor, grupos: usize, eps: f64, escala: &[f32], sesgo: &[f32], por_canal: bool) -> Resultado<Vec<Tensor>> {
    let f = x.forma();
    let (n, ch) = (f[0], f[1]);
    let resto: usize = f[2..].iter().product();
    let cg = ch / grupos;
    let xs = x.exigir_f32()?;
    let mut y = vec![0.0f32; xs.len()];
    for b in 0..n {
        for g in 0..grupos {
            let base = (b * ch + g * cg) * resto;
            let len = cg * resto;
            let m = xs[base..base + len].iter().map(|&v| v as f64).sum::<f64>() / len as f64;
            let var = xs[base..base + len].iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / len as f64;
            let iv = 1.0 / (var + eps).sqrt();
            for cc in 0..cg {
                let canal = g * cg + cc;
                let (s, o) = if por_canal { (escala[canal] as f64, sesgo[canal] as f64) } else { (escala[canal] as f64, sesgo[canal] as f64) };
                for k in 0..resto {
                    let p = base + cc * resto + k;
                    y[p] = ((xs[p] as f64 - m) * iv * s + o) as f32;
                }
            }
        }
    }
    Ok(vec![Tensor::desde_f32(f, &y)?])
}

fn instance_norm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "InstanceNormalization")?;
    let eps = c.g.real("epsilon").unwrap_or(1e-5) as f64;
    let (s, b) = (entrada(e, 1, "InstanceNormalization")?.exigir_f32()?, entrada(e, 2, "InstanceNormalization")?.exigir_f32()?);
    normalizar_grupos(x, x.forma()[1], eps, s, b, true)
}

fn group_norm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "GroupNormalization")?;
    let eps = c.g.real("epsilon").unwrap_or(1e-5) as f64;
    let g = c.g.entero("num_groups").ok_or_else(|| ejec("GroupNormalization sin num_groups"))? as usize;
    let (s, b) = (entrada(e, 1, "GroupNormalization")?.exigir_f32()?, entrada(e, 2, "GroupNormalization")?.exigir_f32()?);
    normalizar_grupos(x, g, eps, s, b, true)
}

fn lrn(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "LRN")?;
    let size = c.g.entero("size").ok_or_else(|| ejec("LRN sin size"))? as i64;
    let alfa = c.g.real("alpha").unwrap_or(1e-4) as f64;
    let beta = c.g.real("beta").unwrap_or(0.75) as f64;
    let bias = c.g.real("bias").unwrap_or(1.0) as f64;
    let f = x.forma();
    let (n, ch) = (f[0], f[1]);
    let resto: usize = f[2..].iter().product();
    let xs = x.exigir_f32()?;
    let mut y = vec![0.0f32; xs.len()];
    for b in 0..n {
        for cc in 0..ch as i64 {
            // la ventana es un atributo: hasta `ch` sumas por salida
            nucleo::presupuesto::comprobar()?;
            let lo = (cc - (size - 1) / 2).max(0);
            let hi = (cc + size / 2).min(ch as i64 - 1);
            for k in 0..resto {
                let mut s = 0.0f64;
                for j in lo..=hi {
                    let v = xs[(b * ch + j as usize) * resto + k] as f64;
                    s += v * v;
                }
                let p = (b * ch + cc as usize) * resto + k;
                y[p] = (xs[p] as f64 / (bias + alfa / size as f64 * s).powf(beta)) as f32;
            }
        }
    }
    Ok(vec![Tensor::desde_f32(f, &y)?])
}

fn mvn(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "MeanVarianceNormalization")?;
    let ejes: Vec<i64> = c.g.enteros("axes").map(|v| v.to_vec()).unwrap_or_else(|| vec![0, 2, 3]);
    let r = x.rango();
    let mut marca = vec![false; r];
    for a in ejes {
        marca[norm_eje(a, r)?] = true;
    }
    let forma_k: Vec<usize> = (0..r).map(|d| if marca[d] { 1 } else { x.forma()[d] }).collect();
    let st_k = strides_contiguos(&forma_k);
    let n_out: usize = forma_k.iter().product();
    let mut destino = Vec::new();
    recorrer(x.forma(), |i, _| destino.push((0..r).map(|d| if marca[d] { 0 } else { i[d] * st_k[d] }).sum::<usize>()));
    let xs = x.exigir_f32()?;
    let cuenta = (xs.len() / n_out.max(1)) as f64;
    let mut m = vec![0.0f64; n_out];
    let mut m2 = vec![0.0f64; n_out];
    for (k, &v) in xs.iter().enumerate() {
        m[destino[k]] += v as f64;
        m2[destino[k]] += (v as f64) * (v as f64);
    }
    let y: Vec<f32> = xs
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let mu = m[destino[k]] / cuenta;
            let var = (m2[destino[k]] / cuenta - mu * mu).max(0.0);
            ((v as f64 - mu) / (var.sqrt() + 1e-9)) as f32
        })
        .collect();
    Ok(vec![Tensor::desde_f32(x.forma(), &y)?])
}

fn lp_norm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "LpNormalization")?;
    let eje = norm_eje(c.g.entero("axis").unwrap_or(-1), x.rango())?;
    let p = c.g.entero("p").unwrap_or(2);
    let outer: usize = x.forma()[..eje].iter().product();
    let largo = x.forma()[eje];
    let inner: usize = x.forma()[eje + 1..].iter().product();
    let xs = x.exigir_f32()?;
    let mut y = vec![0.0f32; xs.len()];
    for o in 0..outer {
        for i in 0..inner {
            let at = |k: usize| o * largo * inner + k * inner + i;
            let n: f64 = if p == 1 {
                (0..largo).map(|k| (xs[at(k)] as f64).abs()).sum()
            } else {
                (0..largo).map(|k| (xs[at(k)] as f64).powi(2)).sum::<f64>().sqrt()
            };
            for k in 0..largo {
                y[at(k)] = if n == 0.0 { 0.0 } else { (xs[at(k)] as f64 / n) as f32 };
            }
        }
    }
    Ok(vec![Tensor::desde_f32(x.forma(), &y)?])
}

fn dropout(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Dropout")?;
    let mut out = vec![x.clone()];
    if c.n_salidas > 1 {
        out.push(Tensor::desde_i64(x.forma(), &vec![1i64; x.len()])?);
    }
    Ok(out)
}

fn rms_norm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "RMSNormalization")?;
    let escala = entrada(e, 1, "RMSNormalization")?;
    let eje = norm_eje(c.g.entero("axis").unwrap_or(-1), x.rango())?;
    let eps = c.g.real("epsilon").unwrap_or(1e-5) as f64;
    let interior: usize = x.forma()[eje..].iter().product();
    let filas: usize = x.forma()[..eje].iter().product();
    let ib = crate::general::indices_bcast(escala.forma(), &x.forma()[eje..])?;
    let (xs, ss) = (x.exigir_f32()?, escala.exigir_f32()?);
    let mut y = vec![0.0f32; xs.len()];
    for f in 0..filas {
        let fila = &xs[f * interior..(f + 1) * interior];
        let ms = fila.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / interior as f64;
        let inv = 1.0 / (ms + eps).sqrt();
        for j in 0..interior {
            y[f * interior + j] = (fila[j] as f64 * inv * ss[ib[j]] as f64) as f32;
        }
    }
    Ok(vec![Tensor::desde_f32(x.forma(), &y)?])
}

fn global_max(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "GlobalMaxPool")?;
    let f = x.forma();
    let (n, ch) = (f[0], f[1]);
    let resto: usize = f[2..].iter().product();
    let xs = x.exigir_f32()?;
    let d: Vec<f32> = (0..n * ch).map(|k| xs[k * resto..(k + 1) * resto].iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
    let mut forma = vec![n, ch];
    forma.extend(std::iter::repeat_n(1, f.len() - 2));
    Ok(vec![Tensor::desde_f32(&forma, &d)?])
}

#[allow(dead_code)]
fn _usa(_: &Nodo, _: Val) {}

fn sigmoide(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// LSTM de ONNX (activaciones por defecto sigmoide/tanh/tanh; adelante, atrás o bidireccional; `layout` 0 y 1).
/// Orden de las compuertas en los pesos: entrada (i), salida (o), olvido (f), celda (c).
fn lstm(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, w, r) = (entrada(e, 0, "LSTM")?, entrada(e, 1, "LSTM")?, entrada(e, 2, "LSTM")?);
    if c.g.cadenas("activations").is_some_and(|a| !a.is_empty()) || c.g.real("clip").is_some() || c.g.entero("input_forget").unwrap_or(0) != 0 {
        return Err(nucleo::ErrorMotor::NoSoportado("LSTM con activations, clip o input_forget".into()));
    }
    let dir = c.g.cadena("direction").unwrap_or("forward").to_string();
    let dirs = if dir == "bidirectional" { 2 } else { 1 };
    let capa = c.g.entero("layout").unwrap_or(0);
    let hid = usize::try_from(c.g.entero("hidden_size").ok_or_else(|| ejec("LSTM sin hidden_size"))?).map_err(|_| ejec("hidden_size inválido"))?;
    if x.rango() != 3 || w.rango() != 3 || r.rango() != 3 {
        return Err(ejec("LSTM: X, W y R deben ser de rango 3"));
    }
    // Se trabaja siempre en [seq, batch, entrada]; con layout 1 la entrada viene como [batch, seq, entrada].
    let (seq, lote, ent) = if capa == 0 { (x.forma()[0], x.forma()[1], x.forma()[2]) } else { (x.forma()[1], x.forma()[0], x.forma()[2]) };
    let h4 = hid.checked_mul(4).ok_or_else(|| ejec("hidden_size inválido"))?;
    if w.forma() != [dirs, h4, ent] || r.forma() != [dirs, h4, hid] {
        return Err(ejec(format!("LSTM: W {:?} y R {:?} no cuadran con direction={dir}, hidden_size={hid}, entrada={ent}", w.forma(), r.forma())));
    }
    let (xs, ws, rs) = (x.exigir_f32()?, w.exigir_f32()?, r.exigir_f32()?);
    let sesgo = entrada_opt(e, 3).map(|t| t.exigir_f32()).transpose()?;
    if sesgo.is_some_and(|b| b.len() != dirs * 8 * hid) {
        return Err(ejec("LSTM: B con tamaño inesperado"));
    }
    let largos: Vec<usize> = match entrada_opt(e, 4) {
        None => vec![seq; lote],
        Some(t) => {
            let v = t.exigir_i64()?;
            if v.len() != lote || v.iter().any(|&q| q < 0 || q as usize > seq) {
                return Err(ejec("LSTM: sequence_lens inválido"));
            }
            v.iter().map(|&q| q as usize).collect()
        }
    };
    let estado = |i: usize| -> Resultado<Option<&[f32]>> {
        let Some(t) = entrada_opt(e, i) else { return Ok(None) };
        let esperado = dirs * lote * hid;
        if t.len() != esperado {
            return Err(ejec("LSTM: estado inicial con tamaño inesperado"));
        }
        Ok(Some(t.exigir_f32()?))
    };
    let (h0, c0) = (estado(5)?, estado(6)?);
    let pico = entrada_opt(e, 7).map(|t| t.exigir_f32()).transpose()?;
    if pico.is_some_and(|p| p.len() != dirs * 3 * hid) {
        return Err(ejec("LSTM: P con tamaño inesperado"));
    }
    // Estados en [dirs, lote, hid]; la salida Y en [seq, dirs, lote, hid].
    nucleo::comprobar_forma(&[seq, dirs, lote, hid])?;
    let mut y = vec![0.0f32; seq * dirs * lote * hid];
    let mut hf = vec![0.0f32; dirs * lote * hid];
    let mut cf = vec![0.0f32; dirs * lote * hid];
    let mut g4 = vec![0.0f64; 4 * hid];
    for d in 0..dirs {
        let atras = dir == "reverse" || (dir == "bidirectional" && d == 1);
        let wd = &ws[d * 4 * hid * ent..][..4 * hid * ent];
        let rd = &rs[d * 4 * hid * hid..][..4 * hid * hid];
        for b in 0..lote {
            let mut h: Vec<f64> = (0..hid).map(|j| h0.map_or(0.0, |s| s[(d * lote + b) * hid + j] as f64)).collect();
            let mut cel: Vec<f64> = (0..hid).map(|j| c0.map_or(0.0, |s| s[(d * lote + b) * hid + j] as f64)).collect();
            for paso in 0..largos[b] {
                nucleo::presupuesto::comprobar()?;
                let t = if atras { largos[b] - 1 - paso } else { paso };
                let xt = if capa == 0 { &xs[(t * lote + b) * ent..][..ent] } else { &xs[(b * seq + t) * ent..][..ent] };
                for k in 0..4 * hid {
                    let mut a = 0.0f64;
                    for (i, &xv) in xt.iter().enumerate() {
                        a += xv as f64 * wd[k * ent + i] as f64;
                    }
                    for (i, &hv) in h.iter().enumerate() {
                        a += hv * rd[k * hid + i] as f64;
                    }
                    if let Some(bs) = sesgo {
                        a += bs[d * 8 * hid + k] as f64 + bs[d * 8 * hid + 4 * hid + k] as f64;
                    }
                    g4[k] = a;
                }
                for j in 0..hid {
                    let p = |k: usize| pico.map_or(0.0, |p| p[d * 3 * hid + k * hid + j] as f64);
                    let (pi, po, pf) = (p(0), p(1), p(2));
                    let i_ = sigmoide(g4[j] + pi * cel[j]);
                    let f_ = sigmoide(g4[2 * hid + j] + pf * cel[j]);
                    let c_ = g4[3 * hid + j].tanh();
                    cel[j] = f_ * cel[j] + i_ * c_;
                    let o_ = sigmoide(g4[hid + j] + po * cel[j]);
                    h[j] = o_ * cel[j].tanh();
                }
                for j in 0..hid {
                    y[((t * dirs + d) * lote + b) * hid + j] = h[j] as f32;
                }
            }
            for j in 0..hid {
                hf[(d * lote + b) * hid + j] = h[j] as f32;
                cf[(d * lote + b) * hid + j] = cel[j] as f32;
            }
        }
    }
    let mut sal = Vec::new();
    if capa == 0 {
        sal.push(Tensor::desde_f32(&[seq, dirs, lote, hid], &y)?);
        sal.push(Tensor::desde_f32(&[dirs, lote, hid], &hf)?);
        sal.push(Tensor::desde_f32(&[dirs, lote, hid], &cf)?);
    } else {
        // layout 1: Y [lote, seq, dirs, hid]; estados finales [lote, dirs, hid].
        let mut y1 = vec![0.0f32; y.len()];
        for t in 0..seq {
            for d in 0..dirs {
                for b in 0..lote {
                    y1[((b * seq + t) * dirs + d) * hid..][..hid].copy_from_slice(&y[((t * dirs + d) * lote + b) * hid..][..hid]);
                }
            }
        }
        let tr = |v: &[f32]| {
            let mut o = vec![0.0f32; v.len()];
            for d in 0..dirs {
                for b in 0..lote {
                    o[(b * dirs + d) * hid..][..hid].copy_from_slice(&v[(d * lote + b) * hid..][..hid]);
                }
            }
            o
        };
        sal.push(Tensor::desde_f32(&[lote, seq, dirs, hid], &y1)?);
        sal.push(Tensor::desde_f32(&[lote, dirs, hid], &tr(&hf))?);
        sal.push(Tensor::desde_f32(&[lote, dirs, hid], &tr(&cf))?);
    }
    sal.truncate(c.n_salidas.max(1));
    Ok(sal)
}
