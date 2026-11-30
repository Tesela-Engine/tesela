//! Ruta rápida del ejecutor general: fusiona Conv + (Add constante) + BatchNormalization + (Add residual) + Relu en un
//! solo nodo que corre en las rutinas de `rutinas` (AVX-512, bloques NCHWc16, varios hilos). Los pesos se empaquetan
//! una vez al compilar. Lo que no encaja se queda con la referencia.
use std::collections::HashMap;

use ir::{AutoPad, Grafo, Nodo, Op, ValorId};
use nucleo::{DType, ErrorMotor, Layout, Resultado, Tensor};
use ops_ref::Operacion;
use rutinas::{Activacion, ConvDensa, Depthwise, Formato, Geom, Params};

/// Hilos por defecto: `TESELA_EJEC_HILOS`, o los núcleos disponibles hasta 8.
pub fn hilos_por_defecto() -> usize {
    entorno::var("EJEC_HILOS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8))
}

/// Resultado de la pasada: los nodos nuevos y, alineada con ellos, la operación rápida de cada uno (si la hay).
pub struct Fusion {
    pub nodos: Vec<Nodo>,
    pub ops: Vec<Option<Box<dyn Operacion>>>,
    pub fusionados: usize,
    pub nodos_absorbidos: usize,
    /// Pesos de las Conv fusionadas: la capa ya los lleva empaquetados y no los lee del grafo.
    pub pesos: Vec<ValorId>,
}

/// ¿El tensor constante es por canal (`[1,C,1,1]`, `[C,1,1]`) o escalar? Devuelve los `c` valores.
fn por_canal(t: &Tensor, c: usize) -> Option<Vec<f64>> {
    if t.dtype() != DType::F32 || t.len() == 0 {
        return None;
    }
    let f = t.forma();
    let v = t.f32s();
    if f.iter().all(|&d| d == 1) && f.len() <= 4 {
        return Some(vec![v[0] as f64; c]);
    }
    let ok = (f.len() == 4 && f[0] == 1 && f[1] == c && f[2] == 1 && f[3] == 1) || (f.len() == 3 && f[0] == c && f[1] == 1 && f[2] == 1);
    ok.then(|| v.iter().map(|&x| x as f64).collect())
}

pub fn fusionar(g: &Grafo, hilos: usize, bf16: Option<crate::bf16::Bordes>) -> Resultado<Fusion> {
    let n = g.nodos.len();
    let mut usos = vec![0usize; g.valores.len()];
    let mut usuario: Vec<Option<usize>> = vec![None; g.valores.len()];
    let mut usuarios: Vec<Vec<usize>> = vec![Vec::new(); g.valores.len()];
    for (k, nodo) in g.nodos.iter().enumerate() {
        for e in nodo.entradas.iter().flatten() {
            usos[*e] += 1;
            usuario[*e] = Some(k);
            usuarios[*e].push(k);
        }
    }
    for &s in &g.salidas {
        usos[s] += 1;
    }
    let constante = |id: Option<ValorId>| -> Option<&Tensor> { id.and_then(|i| g.constantes.get(&i)) };
    let mut quitar = vec![false; n];
    let mut reemplazo: HashMap<usize, (Nodo, Pieza)> = HashMap::new();
    let mut pesos_fusionados: Vec<ValorId> = Vec::new();
    let (mut fusionados, mut absorbidos) = (0usize, 0usize);
    // Conv densas candidatas a bf16, en orden del grafo (para dejar en f32 las de los bordes).
    let total_densas = g.nodos.iter().filter(|nd| matches!(&nd.op, Op::Conv(a) if a.grupo == 1)).count();
    let mut vistas = 0usize;
    for k in 0..n {
        let nodo = &g.nodos[k];
        let Op::Conv(a) = &nodo.op else { continue };
        let numero_densa = if a.grupo == 1 { vistas += 1; vistas - 1 } else { usize::MAX };
        if quitar[k] {
            continue;
        }
        let Some(w) = constante(nodo.entradas.get(1).copied().flatten()) else { continue };
        if w.dtype() != DType::F32 || w.rango() != 4 {
            continue;
        }
        let bias = match nodo.entradas.get(2).copied().flatten() {
            None => None,
            Some(b) => match g.constantes.get(&b) {
                Some(t) if t.dtype() == DType::F32 && t.len() == w.forma()[0] => Some(t),
                _ => continue,
            },
        };
        let (m, cin_g, kh, kw) = (w.forma()[0], w.forma()[1], w.forma()[2], w.forma()[3]);
        let es_dw = a.grupo == m && cin_g == 1 && m > 1;
        if a.grupo != 1 && !(es_dw && kh == kw && matches!(kw, 3 | 5 | 7)) {
            continue;
        }
        let par = |v: &Option<Vec<usize>>, d: usize| -> Option<[usize; 2]> {
            match v {
                None => Some([d; 2]),
                Some(v) if v.len() == 2 => Some([v[0], v[1]]),
                _ => None,
            }
        };
        let (Some(s), Some(dil)) = (par(&a.strides, 1), par(&a.dilaciones, 1)) else { continue };
        let pads = if a.auto_pad == AutoPad::NoUsado {
            match &a.pads {
                None => [0; 4],
                Some(p) if p.len() == 4 => [p[0], p[1], p[2], p[3]],
                _ => continue,
            }
        } else {
            // auto_pad: solo si el relleno no depende del tamaño de la entrada (VALID, o SAME con stride 1)
            match a.auto_pad.pads_estaticos([kh, kw], s, dil) {
                Some(p) => p,
                None => continue,
            }
        };
        if es_dw && dil != [1, 1] {
            continue;
        }
        if s.contains(&0) || dil.contains(&0) || m == 0 || cin_g == 0 || kh == 0 || kw == 0 {
            continue;
        }
        if a.grupo == 1 && cin_g == 1 && kh == 1 && kw >= 64 && entorno::var_os("SIN_CONV_GEMM").is_none() {
            // Ventana larga de un canal (STFT de VAD): va como im2col + GEMM de pesos empaquetados (rapidas::ConvGemm).
            continue;
        }
        let mut escala = vec![1.0f64; m];
        let mut despl: Vec<f64> = bias.map(|b| b.f32s().iter().map(|&x| x as f64).collect()).unwrap_or_else(|| vec![0.0; m]);
        let mut act = Activacion::Ninguna;
        let mut residual: Option<ValorId> = None;
        // El residual entra después de la activación (conv -> SiLU -> Add de YOLOX) y no antes.
        let mut res_despues = false;
        let mut cadena = vec![k];
        let mut salida = nodo.salidas[0];
        loop {
            if act != Activacion::Ninguna {
                if residual.is_none()
                    && usos[salida] == 1
                    && let Some(j) = usuario[salida]
                    && !quitar[j]
                    && j > *cadena.last().unwrap()
                    && matches!(g.nodos[j].op, Op::Add)
                    && g.nodos[j].entradas.len() == 2
                    && g.nodos[j].salidas.len() == 1
                {
                    let (e0, e1) = (g.nodos[j].entradas[0], g.nodos[j].entradas[1]);
                    let otro = if e0 == Some(salida) { e1 } else if e1 == Some(salida) { e0 } else { None };
                    if let Some(otro) = otro
                        && otro != salida
                        && !g.constantes.contains_key(&otro)
                    {
                        let (fo, fs) = (&g.valores[otro].forma, &g.valores[salida].forma);
                        if fo.is_some() && fo == fs && g.valores[otro].dtype == Some(DType::F32) {
                            residual = Some(otro);
                            res_despues = true;
                            cadena.push(j);
                            salida = g.nodos[j].salidas[0];
                        }
                    }
                }
                break;
            }
            if usos[salida] == 2 && usuarios[salida].len() == 2 {
                // x * HardSigmoid(x): HardSwish; x * Sigmoid(x): Swish (SiLU de YOLOX)
                let us = &usuarios[salida];
                let (a1, a2) = (us[0], us[1]);
                let es_sig = |k: usize| matches!(g.nodos[k].op, Op::HardSigmoid { .. } | Op::Sigmoid);
                let (hs, mu) = if es_sig(a1) { (a1, a2) } else { (a2, a1) };
                let hso = g.nodos[hs].salidas[0];
                let mul_ok = matches!(g.nodos[mu].op, Op::Mul)
                    && usos[hso] == 1
                    && g.nodos[mu].entradas.len() == 2
                    && g.nodos[mu].entradas.contains(&Some(hso))
                    && g.nodos[mu].entradas.contains(&Some(salida))
                    && g.nodos[hs].entradas.first().copied().flatten() == Some(salida);
                let nueva = match &g.nodos[hs].op {
                    Op::HardSigmoid { alfa, beta } if (alfa - 1.0 / 6.0).abs() <= 1e-4 && (beta - 0.5).abs() <= 1e-6 => Some(Activacion::HardSwish),
                    Op::Sigmoid => Some(Activacion::Swish),
                    _ => None,
                };
                let (true, Some(nueva)) = (mul_ok, nueva) else { break };
                if quitar[hs] || quitar[mu] || hs <= *cadena.last().unwrap() || mu <= hs {
                    break;
                }
                act = nueva;
                cadena.push(hs);
                cadena.push(mu);
                salida = g.nodos[mu].salidas[0];
                continue;
            }
            if usos[salida] != 1 {
                break;
            }
            let Some(j) = usuario[salida] else { break };
            if quitar[j] || j <= *cadena.last().unwrap() {
                break;
            }
            let u = &g.nodos[j];
            let mut es_relu = false;
            match &u.op {
                Op::BatchNormalization { epsilon } if residual.is_none() && u.entradas.first().copied().flatten() == Some(salida) => {
                    let ps: Vec<Option<&Tensor>> = (1..5).map(|i| constante(u.entradas.get(i).copied().flatten())).collect();
                    if ps.iter().any(|p| p.map(|t| t.len() != m || t.dtype() != DType::F32).unwrap_or(true)) || u.salidas.len() != 1 {
                        break;
                    }
                    let (sc, bb, me, va) = (ps[0].unwrap().f32s(), ps[1].unwrap().f32s(), ps[2].unwrap().f32s(), ps[3].unwrap().f32s());
                    for c in 0..m {
                        let ac = sc[c] as f64 / (va[c] as f64 + *epsilon as f64).sqrt();
                        escala[c] *= ac;
                        despl[c] = (despl[c] - me[c] as f64) * ac + bb[c] as f64;
                    }
                }
                Op::Add | Op::Mul => {
                    let (e0, e1) = (u.entradas.first().copied().flatten(), u.entradas.get(1).copied().flatten());
                    let otro = if e0 == Some(salida) {
                        e1
                    } else if e1 == Some(salida) {
                        e0
                    } else {
                        break;
                    };
                    let Some(otro) = otro else { break };
                    if let Some(c) = constante(Some(otro)).and_then(|t| por_canal(t, m)) {
                        if residual.is_some() {
                            break;
                        }
                        if matches!(u.op, Op::Add) {
                            for i in 0..m {
                                despl[i] += c[i];
                            }
                        } else {
                            for i in 0..m {
                                escala[i] *= c[i];
                                despl[i] *= c[i];
                            }
                        }
                    } else if matches!(u.op, Op::Add) && residual.is_none() && !g.constantes.contains_key(&otro) {
                        let (fo, fs) = (&g.valores[otro].forma, &g.valores[salida].forma);
                        if fo.is_none() || fo != fs || g.valores[otro].dtype != Some(DType::F32) {
                            break;
                        }
                        residual = Some(otro);
                    } else {
                        break;
                    }
                }
                Op::Relu if u.entradas.first().copied().flatten() == Some(salida) => {
                    act = Activacion::Relu;
                    es_relu = true;
                }
                Op::HardSwish if u.entradas.first().copied().flatten() == Some(salida) => {
                    act = Activacion::HardSwish;
                    es_relu = true;
                }
                Op::HardSigmoid { alfa, beta } if u.entradas.first().copied().flatten() == Some(salida) => {
                    act = Activacion::HardSigmoid { alfa: *alfa, beta: *beta };
                    es_relu = true;
                }
                // Clip con límites constantes (Relu6): atributos hasta el opset 10, entradas escalares desde el 11.
                Op::General(og) if og.tipo == "Clip" && u.entradas.first().copied().flatten() == Some(salida) => {
                    let escalar = |i: usize| -> Option<Option<f32>> {
                        match u.entradas.get(i).copied().flatten() {
                            None => Some(None),
                            Some(id) => constante(Some(id)).filter(|t| t.len() == 1 && t.dtype() == DType::F32).map(|t| Some(t.f32s()[0])),
                        }
                    };
                    let (lo, hi) = if u.opset < 11 { (Some(og.real("min")), Some(og.real("max"))) } else { (escalar(1), escalar(2)) };
                    let (Some(lo), Some(hi)) = (lo, hi) else { break };
                    act = Activacion::Acotar { min: lo.unwrap_or(f32::NEG_INFINITY), max: hi.unwrap_or(f32::INFINITY) };
                    es_relu = true;
                }
                _ => break,
            }
            cadena.push(j);
            salida = u.salidas[0];
            if es_relu {
                continue;
            }
        }
        let final_idx = *cadena.last().unwrap();
        let geom = Geom { cin: cin_g, cout: m, kh, kw, sh: s[0], sw: s[1], pt: pads[0], pl: pads[1], pb: pads[2], pr: pads[3] };
        let params = Params {
            pesos: Vec::new(),
            sesgo: None,
            escala: Some(escala.iter().map(|&x| x as f32).collect()),
            desplazamiento: Some(despl.iter().map(|&x| x as f32).collect()),
            activacion: act,
            residual_antes: residual.is_some() && !res_despues,
        };
        let capa = if es_dw {
            let gp = Geom { cin: m, cout: m, ..geom };
            let pp = Params {
                pesos: w.f32s()[..m * kh * kw].to_vec(),
                sesgo: None,
                escala: params.escala.clone(),
                desplazamiento: params.desplazamiento.clone(),
                activacion: act,
                residual_antes: residual.is_some() && !res_despues,
            };
            let Ok(d) = Depthwise::nueva(gp, pp) else { continue };
            Capa::Dw(d)
        } else {
            let fmt = if cin_g <= 3 { Formato::Nchw } else { Formato::Nchwc16 };
            let Ok(densa) = ConvDensa::nueva_desde_pesos(geom, fmt, w.f32s(), params).and_then(|d| d.con_dilatacion(dil[0], dil[1])) else { continue };
            // bf16 (opt-in): `con_bf16` deja la capa intacta si no aplica (tallo con Cin < 16, sin AVX512_BF16).
            let Ok(densa) = (if bf16.is_some_and(|b| b.permite(numero_densa, total_densas)) { densa.con_bf16() } else { Ok(densa) }) else { continue };
            Capa::Densa(densa)
        };
        let mut entradas = vec![nodo.entradas[0], nodo.entradas[1], None];
        if let Some(r) = residual {
            entradas.push(Some(r));
        }
        pesos_fusionados.extend(nodo.entradas[1]);
        let nuevo = Nodo {
            nombre: nodo.nombre.clone(),
            dominio: nodo.dominio.clone(),
            opset: nodo.opset,
            op: Op::Conv(a.clone()),
            entradas,
            salidas: vec![salida],
        };
        let op = Pieza::Conv(ConvRapida { capa, cin: if es_dw { m } else { cin_g }, cout: m, hilos, tiene_residual: residual.is_some(), ent_c16: false, res_c16: false, sal_c16: false });
        for &c in &cadena {
            quitar[c] = true;
        }
        absorbidos += cadena.len() - 1;
        fusionados += 1;
        reemplazo.insert(final_idx, (nuevo, op));
    }
    for (k, nodo) in g.nodos.iter().enumerate() {
        if quitar[k] || reemplazo.contains_key(&k) {
            continue;
        }
        if let Op::General(og) = &nodo.op
            && og.tipo == "GridSample"
            && matches!(og.cadena("mode").unwrap_or("bilinear"), "bilinear" | "linear")
            && matches!(og.cadena("padding_mode").unwrap_or("zeros"), "zeros" | "border")
        {
            let op = crate::gridsample::GridSampleRapido {
                alinear: og.entero("align_corners").unwrap_or(0) != 0,
                borde: og.cadena("padding_mode") == Some("border"),
                hilos,
            };
            reemplazo.insert(k, (nodo.clone(), Pieza::Otra(Box::new(op))));
            fusionados += 1;
        }
    }
    let mut nodos = Vec::with_capacity(n);
    let mut piezas: Vec<Option<Pieza>> = Vec::with_capacity(n);
    for (k, nodo) in g.nodos.iter().enumerate() {
        if let Some((nn, op)) = reemplazo.remove(&k) {
            nodos.push(nn);
            piezas.push(Some(op));
        } else if !quitar[k] {
            nodos.push(nodo.clone());
            piezas.push(None);
        }
    }
    // Capa Focus (YOLOX, YOLOv5): Concat de cuatro cortes con paso 2 de la misma entrada -> un solo paso a profundidad.
    {
        let prod: HashMap<ValorId, usize> = nodos.iter().enumerate().flat_map(|(i, nd)| nd.salidas.iter().map(move |&sv| (sv, i))).collect();
        let entero = |id: Option<ValorId>| -> Option<Vec<i64>> { constante(id).and_then(|t| t.exigir_i64().ok().map(|v| v.to_vec())) };
        // (origen, desplazamiento alto, desplazamiento ancho, nodos Slice recorridos)
        let rastrear = |mut v: ValorId| -> Option<(ValorId, usize, usize, Vec<usize>)> {
            let (mut dy, mut dx) = (None, None);
            let mut idx = Vec::new();
            while let Some(&i) = prod.get(&v) {
                let nd = &nodos[i];
                if !matches!(nd.op, Op::Slice { .. }) || piezas[i].is_some() || usos[v] != 1 || nd.entradas.len() != 5 || nd.salidas.len() != 1 {
                    break;
                }
                let (ini, fin, ejes, pasos) = (entero(nd.entradas[1])?, entero(nd.entradas[2])?, entero(nd.entradas[3])?, entero(nd.entradas[4])?);
                if ini.len() != fin.len() || ini.len() != ejes.len() || ini.len() != pasos.len() {
                    return None;
                }
                for k in 0..ini.len() {
                    let ok = pasos[k] == 2 && (ini[k] == 0 || ini[k] == 1) && fin[k] >= 1 << 30;
                    let destino = match ejes[k] {
                        2 | -2 => &mut dy,
                        3 | -1 => &mut dx,
                        _ => return None,
                    };
                    if !ok || destino.replace(ini[k] as usize).is_some() {
                        return None;
                    }
                }
                idx.push(i);
                v = nd.entradas[0]?;
            }
            Some((v, dy?, dx?, idx)).filter(|r| !r.3.is_empty())
        };
        let mut borrar = vec![false; nodos.len()];
        let mut cambios: Vec<(usize, ValorId, Vec<(usize, usize)>)> = Vec::new();
        for i in 0..nodos.len() {
            if !matches!(nodos[i].op, Op::Concat { eje: 1 }) || piezas[i].is_some() || nodos[i].entradas.len() != 4 || nodos[i].salidas.len() != 1 {
                continue;
            }
            let rs: Option<Vec<_>> = nodos[i].entradas.iter().map(|e| e.and_then(|v| rastrear(v))).collect();
            let Some(rs) = rs else { continue };
            let src = rs[0].0;
            let par: Vec<(usize, usize)> = rs.iter().map(|r| (r.1, r.2)).collect();
            let distintos = (0..4).all(|a| (a + 1..4).all(|b| par[a] != par[b]));
            let forma_ok = g.valores[src].dtype == Some(DType::F32)
                && g.valores[src].forma.as_ref().is_some_and(|f| f.len() == 4 && f[2..].iter().all(|d| d.fijo().is_some_and(|x| x > 0 && x % 2 == 0)));
            if !distintos || !forma_ok || rs.iter().any(|r| r.0 != src) {
                continue;
            }
            for r in &rs {
                for &j in &r.3 {
                    borrar[j] = true;
                }
            }
            cambios.push((i, src, par));
        }
        if !cambios.is_empty() {
            for (i, src, par) in cambios {
                nodos[i].entradas = vec![Some(src)];
                piezas[i] = Some(Pieza::Otra(Box::new(crate::focus::FocusRapido { paridades: par })));
                fusionados += 1;
                absorbidos += 8;
            }
            let mut k = 0;
            nodos.retain(|_| {
                k += 1;
                !borrar[k - 1]
            });
            let mut k = 0;
            piezas.retain(|_| {
                k += 1;
                !borrar[k - 1]
            });
        }
    }
    // Propagación de diseño: un valor producido por una Conv rápida viaja en NCHWc16 si TODOS sus consumidores son
    // Conv rápidas que lo leen como entrada o residual (y no es salida del grafo).
    let mut productor: HashMap<ValorId, usize> = HashMap::new();
    for (i, p) in piezas.iter().enumerate() {
        if matches!(p, Some(Pieza::Conv(_))) {
            productor.insert(nodos[i].salidas[0], i);
        }
    }
    let mut consumos: HashMap<ValorId, Vec<(usize, usize)>> = HashMap::new(); // valor -> (nodo, posición de entrada)
    for (i, nd) in nodos.iter().enumerate() {
        for (pos, e) in nd.entradas.iter().enumerate() {
            if let Some(e) = e {
                consumos.entry(*e).or_default().push((i, pos));
            }
        }
    }
    // Candidatos a viajar en NCHWc16: salidas de Conv rápida y de los "transparentes" (Concat por canales con todos los
    // aportes múltiplos de 16, y Resize por escalas/tamaños constantes), con sus canales lógicos. Se parte del conjunto
    // completo y se quita lo que no cumpla (punto fijo): todo consumidor debe leer c16 (Conv que acepta c16, o un
    // transparente cuya salida también sea c16) y un transparente exige que todos sus aportes de datos lo sean.
    let mut canales: HashMap<ValorId, usize> = HashMap::new();
    let mut cand: std::collections::HashSet<ValorId> = std::collections::HashSet::new();
    let es_concat = |i: usize| matches!((&nodos[i].op, &piezas[i]), (Op::Concat { eje: 1 }, None));
    let es_resize = |i: usize| matches!((&nodos[i].op, &piezas[i]), (Op::Resize(_), None));
    let es_maxpool = |i: usize| matches!(&piezas[i], None) && crate::maxpool::parametros(&nodos[i]).is_some();
    for i in 0..nodos.len() {
        let sal = nodos[i].salidas[0];
        if let Some(Pieza::Conv(c)) = &piezas[i] {
            canales.insert(sal, c.cout);
            cand.insert(sal);
        } else if es_concat(i) && nodos[i].salidas.len() == 1 {
            let cs: Option<Vec<usize>> = nodos[i].entradas.iter().map(|e| e.and_then(|v| canales.get(&v).copied())).collect();
            if let Some(cs) = cs.filter(|cs| !cs.is_empty() && cs.iter().all(|c| c % 16 == 0)) {
                canales.insert(sal, cs.iter().sum());
                cand.insert(sal);
            }
        } else if es_maxpool(i) && nodos[i].salidas.len() == 1 && nodos[i].entradas.len() == 1 {
            if let Some(ch) = nodos[i].entradas[0].and_then(|v| canales.get(&v).copied()) {
                canales.insert(sal, ch);
                cand.insert(sal);
            }
        } else if es_resize(i) && nodos[i].salidas.len() == 1 {
            let Op::Resize(a) = &nodos[i].op else { continue };
            let Some(entrada) = nodos[i].entradas.first().copied().flatten() else { continue };
            let Some(&ch) = canales.get(&entrada) else { continue };
            // escalas o tamaños constantes de 4 valores que no cambian lote ni canales
            let v10 = nodos[i].opset < 11;
            let get = |k: usize| nodos[i].entradas.get(k).copied().flatten().and_then(|v| g.constantes.get(&v));
            let (esc, tam) = if v10 { (get(1), None) } else { (get(2), get(3)) };
            let ok = if let Some(t) = tam.filter(|t| t.len() > 0) {
                t.dtype() == DType::I64 && t.len() == 4 && t.i64s()[1] > 0 && t.i64s()[1] as usize + 15 >= ch && t.i64s()[1] as usize <= ch
            } else if let Some(t) = esc.filter(|t| t.len() > 0) {
                t.dtype() == DType::F32 && t.len() == 4 && t.f32s()[0] == 1.0 && t.f32s()[1] == 1.0
            } else {
                false
            };
            let extras_const = nodos[i].entradas.iter().skip(1).all(|e| e.is_none_or(|v| g.constantes.contains_key(&v)));
            let _ = a;
            if ok && extras_const {
                canales.insert(sal, ch);
                cand.insert(sal);
            }
        }
    }
    loop {
        let mut quitar_v: Vec<ValorId> = Vec::new();
        for &v in cand.iter() {
            if g.salidas.contains(&v) {
                quitar_v.push(v);
                continue;
            }
            let Some(cs) = consumos.get(&v) else {
                quitar_v.push(v);
                continue;
            };
            let consumidores_ok = cs.iter().all(|&(i, pos)| match &piezas[i] {
                Some(Pieza::Conv(c)) => (pos == 0 && c.capa.formato() != Formato::Nchw) || (pos == 3 && c.tiene_residual),
                None if es_concat(i) => cand.contains(&nodos[i].salidas[0]),
                None if es_resize(i) || es_maxpool(i) => pos == 0 && cand.contains(&nodos[i].salidas[0]),
                _ => false,
            });
            // si es salida de un transparente, todos sus aportes de datos deben ser c16
            let productor_ok = match productor.get(&v) {
                Some(_) => true,
                None => {
                    let i = nodos.iter().position(|n| n.salidas.first() == Some(&v)).unwrap_or(usize::MAX);
                    if i == usize::MAX {
                        false
                    } else if es_concat(i) {
                        nodos[i].entradas.iter().all(|e| e.is_some_and(|x| cand.contains(&x)))
                    } else {
                        nodos[i].entradas.first().copied().flatten().is_some_and(|x| cand.contains(&x))
                    }
                }
            };
            if !(consumidores_ok && productor_ok) {
                quitar_v.push(v);
            }
        }
        if quitar_v.is_empty() {
            break;
        }
        for v in quitar_v {
            cand.remove(&v);
        }
    }
    for &v in cand.iter() {
        if let Some(&i) = productor.get(&v)
            && let Some(Pieza::Conv(c)) = &mut piezas[i]
        {
            c.sal_c16 = true;
        }
        for &(j, pos) in consumos.get(&v).map(|x| x.as_slice()).unwrap_or(&[]) {
            if let Some(Pieza::Conv(c)) = &mut piezas[j] {
                if pos == 0 {
                    c.ent_c16 = true;
                } else {
                    c.res_c16 = true;
                }
            }
        }
    }
    let ops = piezas
        .into_iter()
        .map(|p| {
            p.map(|p| match p {
                Pieza::Conv(c) => Box::new(c) as Box<dyn Operacion>,
                Pieza::Otra(o) => o,
            })
        })
        .collect();
    Ok(Fusion { nodos, ops, fusionados, nodos_absorbidos: absorbidos, pesos: pesos_fusionados })
}

enum Pieza {
    Conv(ConvRapida),
    Otra(Box<dyn Operacion>),
}

enum Capa {
    Densa(ConvDensa),
    /// Depthwise; se reparte en hilos por bloques de canales y bandas de filas.
    Dw(Depthwise),
}

impl Capa {
    fn formato(&self) -> Formato {
        match self {
            Capa::Densa(d) => d.formato(),
            Capa::Dw(_) => Formato::Nchwc16,
        }
    }
    fn forma_salida(&self, h: usize, w: usize) -> Result<(usize, usize), rutinas::ErrorRutinas> {
        match self {
            Capa::Densa(d) => d.forma_salida(h, w),
            Capa::Dw(d) => d.forma_salida(h, w),
        }
    }
}

struct ConvRapida {
    capa: Capa,
    cin: usize,
    cout: usize,
    hilos: usize,
    tiene_residual: bool,
    /// La entrada, el residual o la salida viajan como tensor 5D `[n, C/16, H, W, 16]` con diseño `Nchwc16`.
    ent_c16: bool,
    res_c16: bool,
    sal_c16: bool,
}

fn ej(e: rutinas::ErrorRutinas) -> ErrorMotor {
    ErrorMotor::Ejecucion(e.to_string())
}

impl ConvRapida {
    fn formato_nchw(&self) -> bool {
        self.capa.formato() == Formato::Nchw
    }

    #[allow(clippy::too_many_arguments)]
    fn correr_c16(&self, h: usize, w: usize, oh: usize, ow: usize, entrada: &[f32], salida: &mut [f32], r: Option<&[f32]>, corte: Option<&rutinas::Corte<'_>>) -> Result<(), ErrorMotor> {
        match &self.capa {
            Capa::Densa(d) => d.ejecutar_par_con(h, w, entrada, salida, r, self.hilos, corte).map_err(ej),
            Capa::Dw(d) => d.ejecutar_par_con(h, w, entrada, salida, r, self.hilos, corte).map_err(ej),
        }
    }
}

impl Operacion for ConvRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        let dt = e.first().and_then(|x| x.map(|x| x.dtype)).unwrap_or(DType::F32);
        Ok(vec![ir::InfoTensor::desconocido(dt)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = e.first().copied().flatten().ok_or_else(|| ErrorMotor::Ejecucion("Conv rápida sin entrada".into()))?;
        let f = x.forma();
        let cbi = self.cin.div_ceil(16);
        let (n, h, w) = if self.ent_c16 {
            if f.len() != 5 || f[1] != cbi || f[4] != 16 || x.dtype() != DType::F32 {
                return Err(ErrorMotor::Ejecucion(format!("Conv rápida: entrada {:?} y se esperaba NCHWc16 de {} canales", f, self.cin)));
            }
            (f[0], f[2], f[3])
        } else {
            if f.len() != 4 || f[1] != self.cin || x.dtype() != DType::F32 {
                return Err(ErrorMotor::Ejecucion(format!("Conv rápida: entrada {:?} y se esperaban {} canales f32", f, self.cin)));
            }
            (f[0], f[2], f[3])
        };
        let (oh, ow) = self.capa.forma_salida(h, w).map_err(ej)?;
        let cbo = self.cout.div_ceil(16);
        let c16_out = rutinas::tam_c16(self.cout, oh, ow);
        let res = if self.tiene_residual { e.get(3).copied().flatten() } else { None };
        if self.tiene_residual && res.is_none() {
            return Err(ErrorMotor::Ejecucion("Conv rápida: falta el residual".into()));
        }
        if let Some(r) = res {
            let esperada: Vec<usize> = if self.res_c16 { vec![n, cbo, oh, ow, 16] } else { vec![n, self.cout, oh, ow] };
            if r.forma() != esperada.as_slice() {
                return Err(ErrorMotor::Ejecucion("Conv rápida: residual de otra forma".into()));
            }
        }
        let xs = x.f32s();
        // el scratch de la llamada (entrada, salida y residual pasados a NCHWc16, y el plano con relleno de la densa)
        // cuenta en el presupuesto antes de reservarse. Con cin = 1 la entrada en NCHWc16 ocupa 16 veces la del tensor.
        {
            let plano = self.formato_nchw();
            let mut b = 0usize;
            if !plano && !self.ent_c16 {
                b = b.saturating_add(rutinas::tam_c16(self.cin, h, w));
            }
            if !self.sal_c16 {
                b = b.saturating_add(c16_out);
            }
            if res.is_some() && !self.res_c16 {
                b = b.saturating_add(c16_out);
            }
            let relleno = match &self.capa {
                Capa::Densa(d) => d.bytes_trabajo(h, w),
                Capa::Dw(_) => 0,
            };
            nucleo::presupuesto::cargar_trabajo(b.saturating_mul(4).saturating_add(relleno) as u64)?;
        }
        let mut out = if self.sal_c16 { Tensor::sin_iniciar_f32(&[n, cbo, oh, ow, 16])?.con_layout(Layout::Nchwc16) } else { Tensor::sin_iniciar_f32(&[n, self.cout, oh, ow])? };
        let os = out.f32s_mut();
        #[cfg(feature = "veneno")]
        let sabotaje = (entorno::veneno::sabotaje() == 3 && !os.is_empty()).then(|| (os.len() / 2, os[os.len() / 2]));
        let plano = self.formato_nchw();
        let c16_in = rutinas::tam_c16(self.cin, h, w);
        let mut bin = if plano || self.ent_c16 { rutinas::Buf64::default() } else { rutinas::Buf64::sin_iniciar(c16_in) };
        let mut bout = if self.sal_c16 { rutinas::Buf64::default() } else { rutinas::Buf64::sin_iniciar(c16_out) };
        let mut bres = if res.is_some() && !self.res_c16 { rutinas::Buf64::sin_iniciar(c16_out) } else { rutinas::Buf64::default() };
        // si hay plazo y el trabajo es grande, un punto de control por lote. Dentro del lote no hay ninguno (el núcleo
        // reparte filas entre los hilos de la reserva): si ni a la velocidad pico el lote cabe en lo que queda del plazo, se
        // corta antes de empezarlo.
        let mac_lote = {
            let (g, cin) = match &self.capa {
                Capa::Densa(d) => (d.geom(), self.cin),
                Capa::Dw(d) => (d.geom(), 1),
            };
            crate::rapidas::mac(1, oh * ow, self.cout, cin).saturating_mul((g.kh * g.kw) as u64)
        };
        let vigilar = crate::plazo::partir(mac_lote.saturating_mul(n as u64));
        // un lote de más de dos bloques también se corta por dentro (cada tarea de la densa mira la bandera y el
        // plazo): antes, con cancelación sola, un lote corría entero.
        let (bandera, plazo) = if crate::plazo::partir(mac_lote) { nucleo::presupuesto::corte() } else { (None, None) };
        let corte = (bandera.is_some() || plazo.is_some()).then(|| rutinas::Corte { bandera: bandera.as_deref(), plazo });
        for b in 0..n {
            if vigilar {
                nucleo::presupuesto::comprobar()?;
                crate::plazo::alcanza(mac_lote)?;
            }
            let entrada: &[f32] = if self.ent_c16 {
                &xs[b * c16_in..][..c16_in]
            } else if plano {
                &xs[b * self.cin * h * w..][..self.cin * h * w]
            } else {
                rutinas::nchw_a_c16_par(&xs[b * self.cin * h * w..][..self.cin * h * w], self.cin, h, w, bin.como_mut(), self.hilos).map_err(ej)?;
                bin.como_ref()
            };
            let r = match res {
                Some(r) if self.res_c16 => Some(&r.f32s()[b * c16_out..][..c16_out]),
                Some(r) => {
                    let rb = &r.f32s()[b * self.cout * oh * ow..][..self.cout * oh * ow];
                    rutinas::nchw_a_c16_par(rb, self.cout, oh, ow, bres.como_mut(), self.hilos).map_err(ej)?;
                    Some(bres.como_ref())
                }
                None => None,
            };
            if self.sal_c16 {
                self.correr_c16(h, w, oh, ow, entrada, &mut os[b * c16_out..][..c16_out], r, corte.as_ref())?;
            } else {
                self.correr_c16(h, w, oh, ow, entrada, bout.como_mut(), r, corte.as_ref())?;
                rutinas::c16_a_nchw_par(bout.como_ref(), self.cout, oh, ow, &mut os[b * self.cout * oh * ow..][..self.cout * oh * ow], self.hilos).map_err(ej)?;
            }
        }
        // Sabotaje 3 del banco: la lectura sin iniciar que el banco tiene que detectar en la ruta de tensores.
        #[cfg(feature = "veneno")]
        if let Some((k, v)) = sabotaje {
            out.f32s_mut()[k] = v;
        }
        Ok(vec![out])
    }
}
