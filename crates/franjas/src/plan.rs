//! Topología del tramo (tensores, nodos, capas) y planificador de filas: qué filas de cada tensor hay que tener
//! calculadas para entregar la siguiente franja y cuáles se retienen (el «halo guardado») para la siguiente.
use crate::pesos::Pesos;
use nucleo::Resultado;
use rutinas::{Activacion, Formato, Geom, Params, bloques};

/// Tensor de activaciones del tramo (NCHWc16 en el búfer de franja).
#[derive(Debug, Clone)]
pub struct DefTen {
    pub nombre: &'static str,
    pub c: usize,
    pub h: usize,
    pub w: usize,
}

impl DefTen {
    pub fn cb(&self) -> usize {
        bloques(self.c)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tipo {
    /// Convolución densa sobre la imagen NCHW plana (entrada externa).
    Tallo,
    Densa,
    Depthwise,
    MaxPool,
    /// Conv.0..Conv.3 vectorizadas en píxeles (`rutinas::Frente`): de la imagen a relu.3.
    Frente,
    /// Producto por canal de un tensor externo completo por la compuerta SE.
    Mul,
}

/// Un nodo escribe las filas `[o0, o1)` de su tensor de salida (bloque `blk` en adelante).
#[derive(Debug, Clone)]
pub struct Nodo {
    pub nombre: &'static str,
    pub tipo: Tipo,
    pub capa: usize,
    pub ent: Option<usize>,
    pub res: Option<usize>,
    pub sal: usize,
    pub blk: usize,
    /// Geometría vertical a nivel de imagen: alto del núcleo, paso y relleno superior.
    pub kh: usize,
    pub sh: usize,
    pub pt: usize,
    /// Filas de la entrada (la imagen, un tensor o el externo).
    pub h_ent: usize,
    /// Ancho de la entrada.
    pub w_ent: usize,
}

/// Capa con pesos; las instancias se construyen por variante de relleno vertical efectivo.
pub struct Capa {
    pub nombre: &'static str,
    pub geom: Geom,
    pub params: Params,
    pub fmt: Formato,
    pub dw: bool,
}

/// Tensor que se entrega al exterior. `mult`: filas por fila del final primario (1 o 2).
#[derive(Debug, Clone)]
pub struct Final {
    pub ten: usize,
    pub mult: usize,
    pub sumas: bool,
}

pub struct Topologia {
    pub tens: Vec<DefTen>,
    pub nodos: Vec<Nodo>,
    pub capas: Vec<Capa>,
    /// El primero es el primario: los límites de banda y de franja se miden en sus filas.
    pub finales: Vec<Final>,
    /// Frente vectorizado en píxeles (si el tamaño lo admite); sustituye a Conv.0..Conv.3.
    pub frente: Option<std::sync::Arc<rutinas::Frente>>,
}

pub fn filas_sal(h: usize, k: usize, s: usize, pt: usize, pb: usize) -> usize {
    (h + pt + pb - k) / s + 1
}

/// Alturas y anchos por nivel de la red: imagen, stride 2, 4 y 8.
#[derive(Debug, Clone, Copy)]
pub struct Niveles {
    pub h: usize,
    pub w: usize,
    pub h2: usize,
    pub w2: usize,
    pub h4: usize,
    pub w4: usize,
    pub h8: usize,
    pub w8: usize,
}

impl Niveles {
    pub fn nuevos(h: usize, w: usize) -> Niveles {
        let (h2, w2) = (filas_sal(h, 3, 2, 1, 1), filas_sal(w, 3, 2, 1, 1));
        let (h4, w4) = (filas_sal(h2, 3, 2, 1, 1), filas_sal(w2, 3, 2, 1, 1));
        let (h8, w8) = (filas_sal(h4, 3, 2, 1, 1), filas_sal(w4, 3, 2, 1, 1));
        Niveles { h, w, h2, w2, h4, w4, h8, w8 }
    }
}

struct Cons {
    t: Topologia,
}

impl Cons {
    fn ten(&mut self, nombre: &'static str, c: usize, h: usize, w: usize) -> usize {
        self.t.tens.push(DefTen { nombre, c, h, w });
        self.t.tens.len() - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn capa(&mut self, p: &Pesos, nombre: &'static str, fmt: Formato, dw: bool, k: usize, s: usize, pl: usize, pr: usize, act: Activacion) -> Resultado<usize> {
        let w = p.conv(nombre)?;
        let (o, i) = (w.forma[0], w.forma[1]);
        let cin = if dw { o } else { i };
        let g = Geom { cin, cout: o, kh: k, kw: k, sh: s, sw: s, pt: 0, pl, pb: 0, pr };
        let esperada = [o, if dw { 1 } else { cin }, k, k];
        p.conv_forma(nombre, esperada)?;
        let params = Params { pesos: w.pesos.clone(), sesgo: Some(w.sesgo.clone()), escala: None, desplazamiento: None, activacion: act, residual_antes: false };
        self.t.capas.push(Capa { nombre, geom: g, params, fmt, dw });
        Ok(self.t.capas.len() - 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn nodo(&mut self, nombre: &'static str, tipo: Tipo, capa: usize, ent: Option<usize>, res: Option<usize>, sal: usize, blk: usize, kh: usize, sh: usize, pt: usize, h_ent: usize, w_ent: usize) {
        self.t.nodos.push(Nodo { nombre, tipo, capa, ent, res, sal, blk, kh, sh, pt, h_ent, w_ent });
    }
}

const SIN_CAPA: usize = usize::MAX;

/// Fase A: del tallo hasta la salida del primer depthwise de stride 4 (`depthwise_conv2d.0.0`, antes del ReduceMean
/// del SE). Final: dw0 con sus sumas por canal.
pub fn fase_a(p: &Pesos, n: &Niveles) -> Resultado<Topologia> {
    let mut c = Cons { t: Topologia { tens: vec![], nodos: vec![], capas: vec![], finales: vec![], frente: None } };
    let r3 = c.ten("relu.3", 16, n.h4, n.w4);
    let r4 = c.ten("relu.4", 32, n.h4, n.w4);
    let dw0 = c.ten("depthwise_conv2d.0.0", 32, n.h4, n.w4);
    let frente = if rutinas::isa() >= rutinas::Isa::Avx2 && n.h % 4 == 0 && n.w % 8 == 0 && entorno::var_os("SIN_FRENTE").is_none() {
        let (w0, w1, w2, w3) = (p.conv_forma("Conv.0", [16, 3, 3, 3])?, p.conv_forma("Conv.1", [8, 16, 2, 2])?, p.conv_forma("Conv.2", [16, 8, 2, 2])?, p.conv_forma("Conv.3", [16, 32, 3, 3])?);
        Some(rutinas::Frente::nuevo(n.h, n.w, &w0.pesos, &w0.sesgo, &w1.pesos, &w1.sesgo, &w2.pesos, &w2.sesgo, &w3.pesos, &w3.sesgo).map_err(|e| nucleo::ErrorMotor::Grafo(e.to_string()))?)
    } else {
        None
    };
    if let Some(f) = frente {
        c.t.frente = Some(std::sync::Arc::new(f));
        c.nodo("Frente", Tipo::Frente, SIN_CAPA, None, None, r3, 0, 11, 4, 3, n.h, n.w);
    } else {
        let r0 = c.ten("relu.0", 16, n.h2, n.w2);
        let r1 = c.ten("relu.1", 8, n.h2, n.w2);
        let cat = c.ten("Concat.1", 32, n.h2, n.w2);
        let c0 = c.capa(p, "Conv.0", Formato::Nchw, false, 3, 2, 1, 1, Activacion::Relu)?;
        let c1 = c.capa(p, "Conv.1", Formato::Nchwc16, false, 2, 1, 0, 1, Activacion::Relu)?;
        let c2 = c.capa(p, "Conv.2", Formato::Nchwc16, false, 2, 1, 0, 1, Activacion::Relu)?;
        let c3 = c.capa(p, "Conv.3", Formato::Nchwc16, false, 3, 2, 1, 1, Activacion::Relu)?;
        c.nodo("Conv.0", Tipo::Tallo, c0, None, None, r0, 0, 3, 2, 1, n.h, n.w);
        c.nodo("Conv.1", Tipo::Densa, c1, Some(r0), None, r1, 0, 2, 1, 0, n.h2, n.w2);
        c.nodo("MaxPool.0", Tipo::MaxPool, SIN_CAPA, Some(r0), None, cat, 0, 2, 1, 0, n.h2, n.w2);
        c.nodo("Conv.2", Tipo::Densa, c2, Some(r1), None, cat, 1, 2, 1, 0, n.h2, n.w2);
        c.nodo("Conv.3", Tipo::Densa, c3, Some(cat), None, r3, 0, 3, 2, 1, n.h2, n.w2);
    }
    let c4 = c.capa(p, "Conv.4", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Relu)?;
    let c5 = c.capa(p, "Conv.5", Formato::Nchwc16, true, 3, 1, 1, 1, Activacion::Ninguna)?;
    c.nodo("Conv.4", Tipo::Densa, c4, Some(r3), None, r4, 0, 1, 1, 0, n.h4, n.w4);
    c.nodo("Conv.5", Tipo::Depthwise, c5, Some(r4), None, dw0, 0, 3, 1, 1, n.h4, n.w4);
    c.t.finales.push(Final { ten: dw0, mult: 1, sumas: true });
    Ok(c.t)
}

/// Fase B: de `Mul.1` (dw0 × compuerta) hasta `depthwise_conv2d.3.0` (antes del ReduceMean del segundo SE).
/// Finales: dw3 (primario, stride 8, con sumas) y Add.33 (stride 4, la toma del FPN).
pub fn fase_b(p: &Pesos, n: &Niveles) -> Resultado<Topologia> {
    let mut c = Cons { t: Topologia { tens: vec![], nodos: vec![], capas: vec![], finales: vec![], frente: None } };
    let (h4, w4, h8, w8) = (n.h4, n.w4, n.h8, n.w8);
    let m1 = c.ten("Mul.1", 32, h4, w4);
    let g1 = c.ten("gelu.0.0", 64, h4, w4);
    let a23 = c.ten("Add.23", 32, h4, w4);
    let dw1 = c.ten("depthwise_conv2d.1.0", 32, h4, w4);
    let g2 = c.ten("gelu.1.0", 64, h4, w4);
    let a33 = c.ten("Add.33", 32, h4, w4);
    let dw2 = c.ten("depthwise_conv2d.2.0", 32, h8, w8);
    let g3 = c.ten("gelu.2.0", 64, h8, w8);
    let c15 = c.ten("conv2d.12.0", 48, h8, w8);
    let dw3 = c.ten("depthwise_conv2d.3.0", 48, h8, w8);
    let k8 = c.capa(p, "Conv.8", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Gelu)?;
    let k9 = c.capa(p, "Conv.9", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Ninguna)?;
    let k10 = c.capa(p, "Conv.10", Formato::Nchwc16, true, 3, 1, 1, 1, Activacion::Ninguna)?;
    let k11 = c.capa(p, "Conv.11", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Gelu)?;
    let k12 = c.capa(p, "Conv.12", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Ninguna)?;
    let k13 = c.capa(p, "Conv.13", Formato::Nchwc16, true, 3, 2, 1, 1, Activacion::Ninguna)?;
    let k14 = c.capa(p, "Conv.14", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Gelu)?;
    let k15 = c.capa(p, "Conv.15", Formato::Nchwc16, false, 1, 1, 0, 0, Activacion::Ninguna)?;
    let k16 = c.capa(p, "Conv.16", Formato::Nchwc16, true, 3, 1, 1, 1, Activacion::Ninguna)?;
    c.nodo("Mul.0", Tipo::Mul, SIN_CAPA, None, None, m1, 0, 1, 1, 0, h4, w4);
    c.nodo("Conv.8", Tipo::Densa, k8, Some(m1), None, g1, 0, 1, 1, 0, h4, w4);
    c.nodo("Conv.9", Tipo::Densa, k9, Some(g1), Some(m1), a23, 0, 1, 1, 0, h4, w4);
    c.nodo("Conv.10", Tipo::Depthwise, k10, Some(a23), None, dw1, 0, 3, 1, 1, h4, w4);
    c.nodo("Conv.11", Tipo::Densa, k11, Some(dw1), None, g2, 0, 1, 1, 0, h4, w4);
    c.nodo("Conv.12", Tipo::Densa, k12, Some(g2), Some(dw1), a33, 0, 1, 1, 0, h4, w4);
    c.nodo("Conv.13", Tipo::Depthwise, k13, Some(a33), None, dw2, 0, 3, 2, 1, h4, w4);
    c.nodo("Conv.14", Tipo::Densa, k14, Some(dw2), None, g3, 0, 1, 1, 0, h8, w8);
    c.nodo("Conv.15", Tipo::Densa, k15, Some(g3), None, c15, 0, 1, 1, 0, h8, w8);
    c.nodo("Conv.16", Tipo::Depthwise, k16, Some(c15), None, dw3, 0, 3, 1, 1, h8, w8);
    c.t.finales.push(Final { ten: dw3, mult: 1, sumas: true });
    c.t.finales.push(Final { ten: a33, mult: 2, sumas: false });
    Ok(c.t)
}

/// Estado de filas por tensor: `base` = fila absoluta del primer slot, `hi` = fin (exclusivo) de lo calculado,
/// `need` = fin que pide la franja en curso.
#[derive(Debug, Clone)]
pub struct Estado {
    pub base: Vec<usize>,
    pub hi: Vec<usize>,
    pub need: Vec<usize>,
}

impl Topologia {
    pub fn es_final(&self, t: usize) -> bool {
        self.finales.iter().any(|f| f.ten == t)
    }

    /// Fila inicial de cada tensor para una banda cuyos finales empiezan en `lo_finales` (las filas de calentamiento
    /// son las que hay que calcular para que el primer entregable sea exacto).
    pub fn inicio(&self, lo_finales: &[usize]) -> Vec<usize> {
        let mut s = vec![usize::MAX; self.tens.len()];
        for (f, &l) in self.finales.iter().zip(lo_finales) {
            s[f.ten] = s[f.ten].min(l);
        }
        for n in self.nodos.iter().rev() {
            let so = s[n.sal].min(self.tens[n.sal].h);
            if let Some(i) = n.ent {
                s[i] = s[i].min((so * n.sh).saturating_sub(n.pt));
            }
            if let Some(r) = n.res {
                s[r] = s[r].min(so);
            }
        }
        for (t, v) in s.iter_mut().enumerate() {
            *v = (*v).min(self.tens[t].h);
        }
        s
    }

    /// Calcula `need` a partir de los objetivos de los finales (`(tensor, fin exclusivo)`).
    pub fn demanda(&self, st: &mut Estado, objetivos: &[(usize, usize)]) {
        st.need.clone_from(&st.hi);
        for &(t, v) in objetivos {
            st.need[t] = st.need[t].max(v.min(self.tens[t].h));
        }
        for n in self.nodos.iter().rev() {
            let o = n.sal;
            if st.need[o] > st.hi[o] {
                if let Some(i) = n.ent {
                    let r = ((st.need[o] - 1) * n.sh + n.kh).saturating_sub(n.pt).min(n.h_ent);
                    st.need[i] = st.need[i].max(r);
                }
                if let Some(r) = n.res {
                    st.need[r] = st.need[r].max(st.need[o]);
                }
            }
        }
    }

    /// Primera fila que cada tensor debe conservar tras terminar la franja (las que la siguiente aún necesita).
    pub fn retencion(&self, st: &Estado) -> Vec<usize> {
        let mut keep: Vec<usize> = st.hi.clone();
        let mut con_consumidor = vec![false; self.tens.len()];
        let mut k2 = vec![usize::MAX; self.tens.len()];
        for n in &self.nodos {
            let sig = st.hi[n.sal];
            if let Some(i) = n.ent {
                con_consumidor[i] = true;
                k2[i] = k2[i].min((sig * n.sh).saturating_sub(n.pt));
            }
            if let Some(r) = n.res {
                con_consumidor[r] = true;
                k2[r] = k2[r].min(sig);
            }
        }
        for t in 0..self.tens.len() {
            if con_consumidor[t] {
                keep[t] = k2[t].min(st.hi[t]).max(st.base[t]);
            }
        }
        keep
    }

    /// Filas máximas vivas por tensor (capacidad del búfer) para las bandas `[(lo, hi)]` del final primario y una
    /// franja de `franja` filas del primario (0 = la banda entera de una vez). Simula el planificador sin datos.
    pub fn capacidades(&self, bandas: &[(usize, usize)], franja: usize) -> Vec<usize> {
        let mut cap = vec![1usize; self.tens.len()];
        for &(plo, phi) in bandas {
            let lo: Vec<usize> = self.finales.iter().map(|f| (plo * f.mult).min(self.tens[f.ten].h)).collect();
            let ini = self.inicio(&lo);
            let mut st = Estado { base: ini.clone(), hi: ini.clone(), need: ini };
            let mut tope = plo;
            while tope < phi {
                tope = if franja == 0 { phi } else { (tope + franja).min(phi) };
                let obj: Vec<(usize, usize)> = self.finales.iter().map(|f| (f.ten, tope * f.mult)).collect();
                self.demanda(&mut st, &obj);
                for t in 0..cap.len() {
                    cap[t] = cap[t].max(st.need[t] - st.base[t]);
                }
                st.hi.clone_from(&st.need);
                st.base = self.retencion(&st);
            }
        }
        cap
    }
}
