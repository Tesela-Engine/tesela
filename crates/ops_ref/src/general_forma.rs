//! Movimiento de datos de las operaciones generales: Expand, Tile, Range, ConstantOfShape, Split, Pad, Flatten,
//! GatherND, GatherElements, ScatterElements, ScatterND, OneHot, CumSum, NonZero, Size, Trilu, DepthToSpace,
//! SpaceToDepth, EyeLike, Compress y ReverseSequence.

use ir::Nodo;
use nucleo::{DType, Resultado, Tensor, strides_contiguos};

use crate::general::{Ctx, Inf, Sd, Val, desde_valores, enteros_de, mover, recorrer, reg, valores};
use crate::registro::Registro;
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    reg!(r, "Expand", 8, expand, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "Tile", 6, tile, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "Range", 11, rango, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ConstantOfShape", 9, constante_de_forma, Inf::DescValor);
    reg!(r, "Split", 2, dividir, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "Pad", 2, rellenar, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "Flatten", 1, aplanar, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "GatherND", 11, gather_nd, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "GatherElements", 11, gather_elements, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ScatterElements", 11, scatter_elements, Inf::Igual);
    reg!(r, "Scatter", 9, scatter_elements, Inf::Igual);
    reg!(r, "ScatterND", 11, scatter_nd, Inf::Igual);
    reg!(r, "OneHot", 9, one_hot, Inf::DescDe(2));
    reg!(r, "CumSum", 11, |c, e| cum(c, e, "add"), Inf::Igual);
    reg!(r, "CumProd", 26, |c, e| cum(c, e, "mul"), Inf::Igual);
    reg!(r, "NonZero", 9, non_zero, Inf::Desc(&[Sd::Entero]));
    reg!(r, "Size", 1, tamano, Inf::Desc(&[Sd::Entero]));
    reg!(r, "Trilu", 14, trilu, Inf::Igual);
    reg!(r, "DepthToSpace", 1, depth_to_space, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "SpaceToDepth", 1, space_to_depth, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "EyeLike", 9, eye_like, Inf::Desc(&[Sd::Real]));
    reg!(r, "Compress", 9, comprimir, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "ReverseSequence", 10, reverse_sequence, Inf::Igual);
}

fn ceros_v(x: &Tensor) -> Val {
    match x.dtype() {
        DType::I64 => Val::E(0),
        _ => Val::R(0.0),
    }
}

fn expand(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Expand")?;
    let f: Vec<usize> = enteros_de(entrada(e, 1, "Expand")?)?
        .into_iter()
        .map(|v| usize::try_from(v).map_err(|_| ejec("Expand: dimensión negativa")))
        .collect::<Resultado<_>>()?;
    let forma = forma_broadcast(x.forma(), &f)?;
    let st = strides_transmitidos(x.forma(), &forma);
    cargar_listas(forma.iter().copied())?;
    // Con salida vacía `reunir` no mira los desplazamientos, y un eje puede declarar 2^30 sin datos detrás.
    let offs: Vec<Vec<usize>> = if forma.contains(&0) {
        vec![Vec::new(); forma.len()]
    } else {
        forma.iter().zip(&st).map(|(&d, &s)| (0..d).map(|i| i * s).collect()).collect()
    };
    match x.dtype() {
        DType::F32 => Ok(vec![Tensor::desde_f32(&forma, &reunir(x.f32s(), &forma, &offs)?)?]),
        DType::I64 => Ok(vec![Tensor::desde_i64(&forma, &reunir(x.i64s(), &forma, &offs)?)?]),
        o => Err(ejec(format!("tipo {o:?} sin soporte"))),
    }
}

fn tile(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Tile")?;
    let rep = enteros_de(entrada(e, 1, "Tile")?)?;
    if rep.len() != x.rango() || rep.iter().any(|&v| v < 0) {
        return Err(ejec("Tile: repeticiones inválidas"));
    }
    let forma: Vec<usize> =
        x.forma().iter().zip(&rep).map(|(&d, &r)| d.checked_mul(r as usize).ok_or_else(|| ejec("Tile: la forma desborda"))).collect::<Resultado<_>>()?;
    let st = strides_contiguos(x.forma());
    let mut idx = reservar(&forma)?;
    recorrer(&forma, |i, _| idx.push(Some(i.iter().enumerate().map(|(d, &v)| (v % x.forma()[d]) * st[d]).sum())));
    Ok(vec![mover(x, &forma, &idx, Val::E(0))?])
}

fn rango(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (a, b, d) = (entrada(e, 0, "Range")?, entrada(e, 1, "Range")?, entrada(e, 2, "Range")?);
    match a.dtype() {
        DType::F32 => {
            let (ini, fin, paso) = (escalar_de(a.f32s())?, escalar_de(b.f32s())?, escalar_de(d.f32s())?);
            let q = ((fin - ini) / paso).ceil();
            if q.is_nan() || q > nucleo::max_elementos() as f32 {
                return Err(ejec(format!("Range: largo inválido o demasiado grande ({ini}, {fin}, {paso})")));
            }
            let n = q.max(0.0) as usize;
            let mut t = Tensor::sin_iniciar_f32(&[n])?;
            for (i, o) in t.f32s_mut().iter_mut().enumerate() {
                *o = ini + paso * i as f32;
            }
            Ok(vec![t])
        }
        _ => {
            let (ini, fin, paso) = (escalar_de(a.i64s())?, escalar_de(b.i64s())?, escalar_de(d.i64s())?);
            if paso == 0 {
                return Err(ejec("Range con paso 0"));
            }
            // techo de (fin - ini) / paso en i128, sin desbordes
            let (dif, p) = (fin as i128 - ini as i128, paso as i128);
            let q = dif / p + i128::from(dif % p != 0 && (dif < 0) == (p < 0));
            if q > nucleo::max_elementos() as i128 {
                return Err(ejec(format!("Range: {q} elementos, demasiados")));
            }
            let n = q.max(0) as usize;
            let mut t = Tensor::ceros_i64(&[n])?;
            for (i, o) in t.i64s_mut().iter_mut().enumerate() {
                *o = ini.wrapping_add(paso.wrapping_mul(i as i64));
            }
            Ok(vec![t])
        }
    }
}

fn constante_de_forma(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let f: Vec<usize> = enteros_de(entrada(e, 0, "ConstantOfShape")?)?
        .into_iter()
        .map(|v| usize::try_from(v).map_err(|_| ejec("ConstantOfShape: dimensión negativa")))
        .collect::<Resultado<_>>()?;
    let n = nucleo::comprobar_forma(&f)?;
    if n > (1 << 28) {
        return Err(ejec("ConstantOfShape: tensor demasiado grande"));
    }
    // se llena el tensor (reserva falible) en vez de armar antes un `vec![v; n]` que aborta si no cabe
    match c.g.tensor("value") {
        Some(t) if t.dtype() == DType::I64 => {
            let v = t.i64s().first().copied().unwrap_or(0);
            let mut s = Tensor::ceros_i64(&f)?;
            s.i64s_mut().fill(v);
            Ok(vec![s])
        }
        v => {
            let v = v.and_then(|t| t.f32s().first().copied()).unwrap_or(0.0);
            let mut s = Tensor::ceros_f32(&f)?;
            s.f32s_mut().fill(v);
            Ok(vec![s])
        }
    }
}

/// Parte `x` a lo largo de `eje` en tramos de los tamaños dados.
fn cortar(x: &Tensor, eje: usize, ini: usize, largo: usize) -> Resultado<Tensor> {
    let mut forma = x.forma().to_vec();
    let st = strides_contiguos(x.forma());
    forma[eje] = largo;
    // falible (el tamaño del tramo sale de la entrada)
    let mut idx = reservar(&forma)?;
    recorrer(&forma, |i, _| {
        idx.push(Some(i.iter().enumerate().map(|(d, &v)| (if d == eje { v + ini } else { v }) * st[d]).sum()))
    });
    mover(x, &forma, &idx, Val::E(0))
}

fn dividir(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Split")?;
    let eje = norm_eje(c.g.entero("axis").unwrap_or(0), x.rango())?;
    let total = x.forma()[eje];
    let tramo = |v: i64| usize::try_from(v).map_err(|_| ejec(format!("Split: tramo negativo {v}")));
    let tamanos: Vec<usize> = if let Some(s) = entrada_opt(e, 1) {
        enteros_de(s)?.into_iter().map(tramo).collect::<Resultado<_>>()?
    } else if let Some(s) = c.g.enteros("split") {
        s.iter().map(|&v| tramo(v)).collect::<Resultado<_>>()?
    } else {
        // `num_outputs` debe coincidir con las salidas del nodo: sin eso, un atributo de 2^40 reservaba 2^40 tramos.
        let n = c.g.entero("num_outputs").map(tramo).transpose()?.unwrap_or(c.n_salidas).max(1);
        if n > c.n_salidas.max(1) {
            return Err(ejec(format!("Split: num_outputs = {n} con {} salidas", c.n_salidas)));
        }
        let trozo = total.div_ceil(n);
        let mut v = vec![trozo; n];
        v[n - 1] = total.saturating_sub(trozo * (n - 1));
        v
    };
    // Suma comprobada: con tramos que dan la vuelta (1 y 2^64 − 1) la suma «cuadraba» con un eje de 0.
    if tamanos.iter().try_fold(0usize, |a, &t| a.checked_add(t)) != Some(total) {
        return Err(ejec(format!("Split: los tramos {tamanos:?} no suman {total}")));
    }
    let mut ini = 0;
    let mut out = Vec::new();
    for t in tamanos {
        out.push(cortar(x, eje, ini, t)?);
        ini += t;
    }
    Ok(out)
}

fn rellenar(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Pad")?;
    let r = x.rango();
    let (pads, valor, ejes): (Vec<i64>, Val, Option<Vec<i64>>) = if c.opset < 11 {
        (
            c.g.enteros("pads").ok_or_else(|| ejec("Pad sin pads"))?.to_vec(),
            Val::R(c.g.real("value").unwrap_or(0.0) as f32),
            None,
        )
    } else {
        let v = match entrada_opt(e, 2) {
            Some(t) => escalar_de(&valores(t)?)?,
            None => ceros_v(x),
        };
        (enteros_de(entrada(e, 1, "Pad")?)?, v, entrada_opt(e, 3).map(enteros_de).transpose()?)
    };
    let (mut ini, mut fin) = (vec![0i64; r], vec![0i64; r]);
    match ejes {
        None => {
            if pads.len() != 2 * r {
                return Err(ejec("Pad: pads de largo inesperado"));
            }
            ini.copy_from_slice(&pads[..r]);
            fin.copy_from_slice(&pads[r..]);
        }
        Some(ej) => {
            let k = ej.len();
            if pads.len() != 2 * k {
                return Err(ejec("Pad: pads de largo distinto al doble de los ejes"));
            }
            for (j, &a) in ej.iter().enumerate() {
                let a = norm_eje(a, r)?;
                ini[a] = pads[j];
                fin[a] = pads[k + j];
            }
        }
    }
    let modo = c.g.cadena("mode").unwrap_or("constant");
    let forma: Vec<usize> = (0..r)
        .map(|d| {
            let v = (x.forma()[d] as i64).checked_add(ini[d]).and_then(|v| v.checked_add(fin[d])).ok_or_else(|| ejec("Pad: la forma desborda"))?;
            usize::try_from(v).map_err(|_| ejec("Pad: dimensión negativa"))
        })
        .collect::<Resultado<_>>()?;
    if modo != "constant" && forma.iter().all(|&d| d > 0) && x.forma().contains(&0) {
        return Err(ejec(format!("Pad: el modo '{modo}' no tiene de dónde copiar en un eje vacío")));
    }
    let st = strides_contiguos(x.forma());
    let mut idx = reservar(&forma)?;
    recorrer(&forma, |i, _| {
        let mut pos = 0usize;
        let mut dentro = true;
        for d in 0..r {
            let n = x.forma()[d] as i64;
            let mut p = i[d] as i64 - ini[d];
            if p < 0 || p >= n {
                match modo {
                    "constant" => {
                        dentro = false;
                        break;
                    }
                    "edge" => p = p.clamp(0, n - 1),
                    "reflect" => {
                        if n == 1 {
                            p = 0;
                        } else {
                            let per = 2 * (n - 1);
                            p = p.rem_euclid(per);
                            if p >= n {
                                p = per - p;
                            }
                        }
                    }
                    _ => p = p.rem_euclid(n.max(1)),
                }
            }
            pos += p as usize * st[d];
        }
        idx.push(if dentro { Some(pos) } else { None });
    });
    Ok(vec![mover(x, &forma, &idx, valor)?])
}

fn aplanar(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Flatten")?;
    let r = x.rango() as i64;
    let mut eje = c.g.entero("axis").unwrap_or(1);
    if eje < 0 {
        eje += r;
    }
    if eje < 0 || eje > r {
        return Err(ejec("Flatten: eje fuera de rango"));
    }
    let a: usize = x.forma()[..eje as usize].iter().product();
    let b: usize = x.forma()[eje as usize..].iter().product();
    let idx: crate::util::Lista<Option<usize>> = crate::general::mapear(a * b, Some)?;
    Ok(vec![mover(x, &[a, b], &idx, Val::E(0))?])
}

fn gather_nd(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, ind) = (entrada(e, 0, "GatherND")?, entrada(e, 1, "GatherND")?);
    let bd = c.g.entero("batch_dims").unwrap_or(0) as usize;
    let ie = enteros_de(ind)?;
    let ri = ind.rango();
    let k = *ind.forma().last().ok_or_else(|| ejec("GatherND: índices sin dimensiones"))?;
    if bd + k > x.rango() {
        return Err(ejec("GatherND: índices más profundos que los datos"));
    }
    let lotes: usize = x.forma()[..bd].iter().product();
    let n_ind: usize = ind.forma()[bd..ri - 1].iter().product();
    let resto = &x.forma()[bd + k..];
    let largo_resto: usize = resto.iter().product();
    let st = strides_contiguos(x.forma());
    let mut forma = ind.forma()[..ri - 1].to_vec();
    forma.extend_from_slice(resto);
    nucleo::comprobar_forma(&[lotes, n_ind, largo_resto])?;
    let mut idx = reservar(&[lotes, n_ind, largo_resto])?;
    for l in 0..lotes {
        // desplazamiento del lote en x (las primeras `bd` dimensiones)
        let mut base = 0usize;
        let mut resto_l = l;
        for d in (0..bd).rev() {
            base += (resto_l % x.forma()[d]) * st[d];
            resto_l /= x.forma()[d];
        }
        for j in 0..n_ind {
            let off = (l * n_ind + j) * k;
            let mut pos = base;
            for t in 0..k {
                let dim = x.forma()[bd + t] as i64;
                let mut v = ie[off + t];
                if v < 0 {
                    v += dim;
                }
                if v < 0 || v >= dim {
                    return Err(ejec("GatherND: índice fuera de rango"));
                }
                pos += v as usize * st[bd + t];
            }
            for q in 0..largo_resto {
                idx.push(Some(pos + q));
            }
        }
    }
    Ok(vec![mover(x, &forma, &idx, Val::E(0))?])
}

fn gather_elements(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, ind) = (entrada(e, 0, "GatherElements")?, entrada(e, 1, "GatherElements")?);
    let eje = norm_eje(c.g.entero("axis").unwrap_or(0), x.rango())?;
    let ie = enteros_de(ind)?;
    let st = strides_contiguos(x.forma());
    let mut idx = reservar(ind.forma())?;
    let mut fallo = false;
    recorrer(ind.forma(), |i, lin| {
        let dim = x.forma()[eje] as i64;
        let mut v = ie[lin];
        if v < 0 {
            v += dim;
        }
        if v < 0 || v >= dim {
            fallo = true;
            idx.push(Some(0));
            return;
        }
        idx.push(Some(i.iter().enumerate().map(|(d, &p)| (if d == eje { v as usize } else { p }) * st[d]).sum()));
    });
    if fallo {
        return Err(ejec("GatherElements: índice fuera de rango"));
    }
    Ok(vec![mover(x, ind.forma(), &idx, Val::E(0))?])
}

fn reducir_val(modo: &str, a: Val, b: Val) -> Val {
    match (a, b) {
        (Val::R(x), Val::R(y)) => Val::R(match modo {
            "add" => x + y,
            "mul" => x * y,
            "max" => x.max(y),
            "min" => x.min(y),
            _ => y,
        }),
        (Val::E(x), Val::E(y)) => Val::E(match modo {
            "add" => x.wrapping_add(y),
            "mul" => x.wrapping_mul(y),
            "max" => x.max(y),
            "min" => x.min(y),
            _ => y,
        }),
        (_, b) => b,
    }
}

fn scatter_elements(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, ind, upd) = (entrada(e, 0, "ScatterElements")?, entrada(e, 1, "ScatterElements")?, entrada(e, 2, "ScatterElements")?);
    let eje = norm_eje(c.g.entero("axis").unwrap_or(0), x.rango())?;
    let modo = c.g.cadena("reduction").unwrap_or("none").to_string();
    let ie = enteros_de(ind)?;
    if modo == "none" && x.dtype() == DType::F32 && upd.dtype() == DType::F32 {
        // Ruta f32 sin pasar por `Val`: una sola copia de `x` y la escritura directa (el cuerpo del decodificador de
        // SLANet lo ejecuta decenas de veces por inferencia sobre un mapa de 501x50).
        let us = upd.f32s();
        let st = strides_contiguos(x.forma());
        let dim = x.forma()[eje] as i64;
        let mut fallo = false;
        let mut sal_t = x.clone();
        let sal = sal_t.f32s_mut();
        recorrer(ind.forma(), |i, lin| {
            let mut v = ie[lin];
            if v < 0 {
                v += dim;
            }
            if v < 0 || v >= dim {
                fallo = true;
                return;
            }
            let pos: usize = i.iter().enumerate().map(|(d, &p)| (if d == eje { v as usize } else { p }) * st[d]).sum();
            sal[pos] = us[lin];
        });
        if fallo {
            return Err(ejec("ScatterElements: índice fuera de rango"));
        }
        return Ok(vec![sal_t]);
    }
    let us = valores(upd)?;
    let mut sal = valores(x)?;
    let st = strides_contiguos(x.forma());
    let mut fallo = false;
    recorrer(ind.forma(), |i, lin| {
        let dim = x.forma()[eje] as i64;
        let mut v = ie[lin];
        if v < 0 {
            v += dim;
        }
        if v < 0 || v >= dim {
            fallo = true;
            return;
        }
        let pos: usize = i.iter().enumerate().map(|(d, &p)| (if d == eje { v as usize } else { p }) * st[d]).sum();
        sal[pos] = reducir_val(&modo, sal[pos], us[lin]);
    });
    if fallo {
        return Err(ejec("ScatterElements: índice fuera de rango"));
    }
    Ok(vec![desde_valores(x.forma(), x.dtype(), &sal)?])
}

fn scatter_nd(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, ind, upd) = (entrada(e, 0, "ScatterND")?, entrada(e, 1, "ScatterND")?, entrada(e, 2, "ScatterND")?);
    let modo = c.g.cadena("reduction").unwrap_or("none").to_string();
    let ie = enteros_de(ind)?;
    let us = valores(upd)?;
    let mut sal = valores(x)?;
    let k = *ind.forma().last().ok_or_else(|| ejec("ScatterND: índices sin dimensiones"))?;
    let n_ind: usize = ind.forma()[..ind.rango() - 1].iter().product();
    let resto = &x.forma()[k..];
    let largo: usize = resto.iter().product();
    let st = strides_contiguos(x.forma());
    for j in 0..n_ind {
        let mut pos = 0usize;
        for t in 0..k {
            let dim = x.forma()[t] as i64;
            let mut v = ie[j * k + t];
            if v < 0 {
                v += dim;
            }
            if v < 0 || v >= dim {
                return Err(ejec("ScatterND: índice fuera de rango"));
            }
            pos += v as usize * st[t];
        }
        for q in 0..largo {
            sal[pos + q] = reducir_val(&modo, sal[pos + q], us[j * largo + q]);
        }
    }
    Ok(vec![desde_valores(x.forma(), x.dtype(), &sal)?])
}

fn one_hot(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let ind = entrada(e, 0, "OneHot")?;
    let prof = escalar_de(&enteros_de(entrada(e, 1, "OneHot")?)?)?;
    let vals = valores(entrada(e, 2, "OneHot")?)?;
    let dt = entrada(e, 2, "OneHot")?.dtype();
    let prof = usize::try_from(prof).map_err(|_| ejec("OneHot: depth negativo"))?;
    let r = ind.rango() as i64;
    let eje = {
        let a = c.g.entero("axis").unwrap_or(-1);
        let a = if a < 0 { a + r + 1 } else { a };
        if a < 0 || a > r {
            return Err(ejec("OneHot: eje fuera de rango"));
        }
        a as usize
    };
    let ie = enteros_de(ind)?;
    let mut forma = ind.forma().to_vec();
    forma.insert(eje, prof);
    let mut sal = reservar(&forma)?;
    recorrer(&forma, |i, _| {
        // índice de entrada: se quita la posición del eje
        let mut lin = 0usize;
        for (d, &v) in i.iter().enumerate() {
            if d != eje {
                let dd = if d > eje { d - 1 } else { d };
                lin = lin * ind.forma()[dd] + v;
            }
        }
        let mut v = ie[lin];
        if v < 0 {
            v += prof as i64;
        }
        sal.push(if v == i[eje] as i64 { vals[1] } else { vals[0] });
    });
    Ok(vec![desde_valores(&forma, dt, &sal)?])
}

fn cum(c: &Ctx, e: &[Option<&Tensor>], modo: &str) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "CumSum")?;
    let eje = norm_eje(escalar_de(&enteros_de(entrada(e, 1, "CumSum")?)?)?, x.rango())?;
    let excl = c.g.entero("exclusive").unwrap_or(0) != 0;
    let rev = c.g.entero("reverse").unwrap_or(0) != 0;
    let st = strides_contiguos(x.forma());
    let largo = x.forma()[eje];
    let v = valores(x)?;
    // la copia de los valores también es memoria de trabajo (16 B por elemento).
    nucleo::presupuesto::cargar_trabajo((v.len() as u64).saturating_mul(16))?;
    let mut sal = v.clone();
    let mut forma_ext = x.forma().to_vec();
    forma_ext[eje] = 1;
    recorrer(&forma_ext, |i, _| {
        let base: usize = i.iter().enumerate().map(|(d, &p)| p * st[d]).sum();
        let neutro = if modo == "mul" { 1 } else { 0 };
        let mut acc = match v[base] { Val::R(_) => Val::R(neutro as f32), Val::E(_) => Val::E(neutro) };
        for k in 0..largo {
            let kk = if rev { largo - 1 - k } else { k };
            let pos = base + kk * st[eje];
            let actual = v[pos];
            if excl {
                sal[pos] = acc;
                acc = reducir_val(modo, acc, actual);
            } else {
                acc = reducir_val(modo, acc, actual);
                sal[pos] = acc;
            }
        }
    });
    Ok(vec![desde_valores(x.forma(), x.dtype(), &sal)?])
}

fn non_zero(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "NonZero")?;
    let r = x.rango();
    // dos pasadas sobre la entrada (contar y escribir) directo a la salida, con punto de control ( §Abierto: unos
    // 30 s sobre el tope por tensor sin mirar el plazo). Antes: valores sueltos y una lista por elemento no nulo, unos
    // 40 B por elemento fuera del presupuesto.
    let (xf, xe) = match x.dtype() {
        DType::F32 => (x.f32s(), &[][..]),
        DType::I64 => (&[][..], x.i64s()),
        o => return Err(ejec(format!("NonZero: tipo {o:?} sin soporte"))),
    };
    let nz = |lin: usize| if xe.is_empty() { xf[lin] != 0.0 } else { xe[lin] != 0 };
    let mut n = 0usize;
    for ini in (0..x.len()).step_by(1 << 22) {
        nucleo::presupuesto::comprobar()?;
        n += (ini..x.len().min(ini + (1 << 22))).filter(|&l| nz(l)).count();
    }
    let mut t = Tensor::ceros_i64(&[r, n])?;
    let d = t.i64s_mut();
    let (mut lin, mut j) = (0usize, 0usize);
    crate::general::recorrer_vigilado(x.forma(), |i| {
        if nz(lin) {
            for (k, &p) in i.iter().enumerate() {
                d[k * n + j] = p as i64;
            }
            j += 1;
        }
        lin += 1;
    })?;
    Ok(vec![t])
}

fn tamano(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    Ok(vec![Tensor::desde_i64(&[], &[entrada(e, 0, "Size")?.len() as i64])?])
}

fn trilu(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Trilu")?;
    let sup = c.g.entero("upper").unwrap_or(1) != 0;
    let k = match entrada_opt(e, 1) { Some(t) => escalar_de(&enteros_de(t)?)?, None => 0 };
    let r = x.rango();
    if r < 2 {
        return Err(ejec("Trilu necesita rango >= 2"));
    }
    let v = valores(x)?;
    let cero = ceros_v(x);
    let mut sal = reservar(x.forma())?;
    recorrer(x.forma(), |i, lin| {
        let (fi, co) = (i[r - 2] as i64, i[r - 1] as i64);
        let mantiene = if sup { co - fi >= k } else { co - fi <= k };
        sal.push(if mantiene { v[lin] } else { cero });
    });
    Ok(vec![desde_valores(x.forma(), x.dtype(), &sal)?])
}

fn depth_to_space(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "DepthToSpace")?;
    let b = c.g.entero("blocksize").ok_or_else(|| ejec("DepthToSpace sin blocksize"))?;
    let crd = c.g.cadena("mode").unwrap_or("DCR") == "CRD";
    let f = x.forma();
    // Modelo ajeno: con `b * b` envuelto pasaba la divisibilidad y `h * b` llegaba a una reserva infalible, que aborta el proceso.
    let Some((b, bb)) = usize::try_from(b).ok().filter(|&b| b > 0).and_then(|b| Some((b, b.checked_mul(b)?))) else {
        return Err(ejec("DepthToSpace: blocksize inválido"));
    };
    if f.len() != 4 || f[1] % bb != 0 {
        return Err(ejec("DepthToSpace: forma inválida"));
    }
    let (n, ch, h, w) = (f[0], f[1], f[2], f[3]);
    let co = ch / bb;
    let (Some(ho), Some(wo)) = (h.checked_mul(b), w.checked_mul(b)) else {
        return Err(ejec("DepthToSpace: forma inválida"));
    };
    let forma = [n, co, ho, wo];
    let st = strides_contiguos(f);
    let canal = |cc: usize, by: usize, bx: usize| if crd { cc * bb + by * b + bx } else { (by * b + bx) * co + cc };
    // copia directa a la salida (antes: lista de índices de 8 MB + `collect` + copia; páginas nuevas en cada llamada).
    // La salida sale de la reserva de tensores. Mismo orden y mismos bytes.
    macro_rules! copiar {
        ($sal:expr, $ent:expr) => {{
            let sal = $sal;
            let ent = $ent;
            let mut k = 0usize;
            // Salida vacía: sus dimensiones no nulas pueden ser enormes y los bucles girarían en vacío, sin plazo.
            if !sal.is_empty() {
                for nn in 0..n {
                    for cc in 0..co {
                        for yy in 0..ho {
                            let by = yy % b;
                            for xx in 0..wo {
                                sal[k] = ent[nn * st[0] + canal(cc, by, xx % b) * st[1] + (yy / b) * st[2] + (xx / b) * st[3]];
                                k += 1;
                            }
                        }
                    }
                }
            }
        }};
    }
    match x.dtype() {
        DType::F32 => {
            let mut t = Tensor::sin_iniciar_f32(&forma)?;
            copiar!(t.f32s_mut(), x.f32s());
            Ok(vec![t])
        }
        DType::I64 => {
            let mut t = Tensor::sin_iniciar_i64(&forma)?;
            copiar!(t.i64s_mut(), x.i64s());
            Ok(vec![t])
        }
        o => Err(ejec(format!("tipo {o:?} sin soporte"))),
    }
}

fn space_to_depth(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "SpaceToDepth")?;
    let b = c.g.entero("blocksize").ok_or_else(|| ejec("SpaceToDepth sin blocksize"))?;
    let Some((b, bb)) = usize::try_from(b).ok().filter(|&b| b > 0).and_then(|b| Some((b, b.checked_mul(b)?))) else {
        return Err(ejec("SpaceToDepth: blocksize inválido"));
    };
    let f = x.forma();
    if f.len() != 4 || f[2] % b != 0 || f[3] % b != 0 {
        return Err(ejec("SpaceToDepth: forma inválida"));
    }
    let (n, ch, h, w) = (f[0], f[1], f[2], f[3]);
    let Some(canales) = ch.checked_mul(bb) else {
        return Err(ejec("SpaceToDepth: forma inválida"));
    };
    let forma = [n, canales, h / b, w / b];
    let st = strides_contiguos(f);
    let mut idx = reservar(&forma)?;
    recorrer(&forma, |i, _| {
        let (nn, cc, y, x_) = (i[0], i[1], i[2], i[3]);
        let (blk, c0) = (cc / ch, cc % ch);
        let (by, bx) = (blk / b, blk % b);
        idx.push(Some(nn * st[0] + c0 * st[1] + (y * b + by) * st[2] + (x_ * b + bx) * st[3]));
    });
    Ok(vec![mover(x, &forma, &idx, Val::E(0))?])
}

fn eye_like(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "EyeLike")?;
    let k = c.g.entero("k").unwrap_or(0);
    if x.rango() != 2 {
        return Err(ejec("EyeLike necesita rango 2"));
    }
    nucleo::presupuesto::cargar_trabajo((x.len() as u64).saturating_mul(8))?;
    let mut d = vec![0i64; x.len()];
    let (f, co) = (x.forma()[0] as i64, x.forma()[1] as i64);
    for i in 0..f {
        let j = i + k;
        if j >= 0 && j < co {
            d[(i * co + j) as usize] = 1;
        }
    }
    let dt = match c.g.entero("dtype") { Some(t) => crate::general::dtype_de_onnx(t)?, None => x.dtype() };
    let v: crate::util::Lista<Val> = crate::general::mapear(d.len(), |i| Val::E(d[i]))?;
    Ok(vec![desde_valores(x.forma(), dt, &v)?])
}

fn comprimir(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, cond) = (entrada(e, 0, "Compress")?, entrada(e, 1, "Compress")?);
    let cs = enteros_de(cond)?;
    match c.g.entero("axis") {
        None => {
            nucleo::presupuesto::cargar_trabajo(16 * x.len().min(cs.len()) as u64)?;
            let idx: Vec<Option<usize>> = (0..x.len().min(cs.len())).filter(|&i| cs[i] != 0).map(Some).collect();
            let n = idx.len();
            Ok(vec![mover(x, &[n], &idx, Val::E(0))?])
        }
        Some(a) => {
            let eje = norm_eje(a, x.rango())?;
            let mantener: Vec<usize> = (0..x.forma()[eje].min(cs.len())).filter(|&i| cs[i] != 0).collect();
            let mut forma = x.forma().to_vec();
            forma[eje] = mantener.len();
            let st = strides_contiguos(x.forma());
            let mut idx = reservar(&forma)?;
            recorrer(&forma, |i, _| {
                idx.push(Some(i.iter().enumerate().map(|(d, &p)| (if d == eje { mantener[p] } else { p }) * st[d]).sum()))
            });
            Ok(vec![mover(x, &forma, &idx, Val::E(0))?])
        }
    }
}

fn reverse_sequence(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, lens) = (entrada(e, 0, "ReverseSequence")?, entrada(e, 1, "ReverseSequence")?);
    let eb = c.g.entero("batch_axis").unwrap_or(1) as usize;
    let et = c.g.entero("time_axis").unwrap_or(0) as usize;
    let ls = enteros_de(lens)?;
    let st = strides_contiguos(x.forma());
    let mut idx = reservar(x.forma())?;
    recorrer(x.forma(), |i, _| {
        let l = ls[i[eb]] as usize;
        let t = if i[et] < l { l - 1 - i[et] } else { i[et] };
        idx.push(Some(i.iter().enumerate().map(|(d, &p)| (if d == et { t } else { p }) * st[d]).sum()));
    });
    Ok(vec![mover(x, x.forma(), &idx, Val::E(0))?])
}

#[allow(dead_code)]
fn _usa(_: &Nodo) {}
