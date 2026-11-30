//! Conv y ConvTranspose 2D (NCHW, f32), acumulando en f64.

use ir::{AtribConv, AutoPad, Dim, InfoTensor, Nodo, Op};
use nucleo::{DType, Resultado, Tensor};

use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "Conv", 1, |n: &Nodo| match &n.op {
        Op::Conv(a) => Ok(Box::new(Conv { a: a.clone() })),
        _ => Err(grafo("Conv mal formada")),
    });
    r.registrar("", "ConvTranspose", 1, |n: &Nodo| match &n.op {
        Op::ConvTranspose(a) => {
            if a.auto_pad != AutoPad::NoUsado {
                return Err(nucleo::ErrorMotor::NoSoportado("ConvTranspose con auto_pad".into()));
            }
            Ok(Box::new(ConvTranspose { a: a.clone() }))
        }
        _ => Err(grafo("ConvTranspose mal formada")),
    });
}

/// Geometría de una ventana 2D (conv y pooling).
#[derive(Debug, Clone)]
pub(crate) struct Geom2D {
    pub k: [usize; 2],
    pub s: [usize; 2],
    pub d: [usize; 2],
    /// arriba, izquierda, abajo, derecha
    pub pads: [usize; 4],
    pub auto: AutoPad,
    pub ceil: bool,
}

const TOPE_GEOMETRIA: usize = i32::MAX as usize;

pub(crate) fn par(v: &Option<Vec<usize>>, por_defecto: usize, nombre: &str) -> Resultado<[usize; 2]> {
    match v {
        None => Ok([por_defecto; 2]),
        Some(v) if v.len() == 2 => Ok([v[0], v[1]]),
        Some(v) => Err(nucleo::ErrorMotor::NoSoportado(format!("'{nombre}' con {} elementos (solo 2D)", v.len()))),
    }
}

impl Geom2D {
    pub fn nueva(
        k: [usize; 2],
        s: &Option<Vec<usize>>,
        d: &Option<Vec<usize>>,
        pads: &Option<Vec<usize>>,
        auto: AutoPad,
        ceil: bool,
    ) -> Resultado<Geom2D> {
        let s = par(s, 1, "strides")?;
        let d = par(d, 1, "dilations")?;
        let pads = match pads {
            None => [0; 4],
            Some(p) if p.len() == 4 => [p[0], p[1], p[2], p[3]],
            Some(p) => return Err(nucleo::ErrorMotor::NoSoportado(format!("'pads' con {} elementos (solo 2D)", p.len()))),
        };
        if k.contains(&0) || s.contains(&0) || d.contains(&0) {
            return Err(grafo("kernel, stride y dilation deben ser positivos"));
        }
        // Con todo en 31 bits la geometría (d·(k−1)+1, entrada + relleno) no desborda un usize de 64 bits.
        if k.iter().chain(&s).chain(&d).chain(&pads).any(|&v| v > TOPE_GEOMETRIA) {
            return Err(grafo("kernel, stride, dilation o pads fuera de rango"));
        }
        Ok(Geom2D { k, s, d, pads, auto, ceil })
    }

    fn efectivo(&self, i: usize) -> usize {
        self.d[i] * (self.k[i] - 1) + 1
    }

    /// Relleno (inicio, fin) de un eje con tamaño de entrada concreto.
    pub(crate) fn pads_eje(&self, i: usize, entrada: usize) -> (usize, usize) {
        match self.auto {
            AutoPad::NoUsado => (self.pads[i], self.pads[i + 2]),
            AutoPad::Valido => (0, 0),
            AutoPad::MismoSuperior | AutoPad::MismoInferior => {
                let salida = entrada.div_ceil(self.s[i]);
                let total = ((salida.saturating_sub(1)) * self.s[i] + self.efectivo(i)).saturating_sub(entrada);
                let ini = total / 2;
                if self.auto == AutoPad::MismoSuperior { (ini, total - ini) } else { (total - ini, ini) }
            }
        }
    }

    /// (relleno arriba, izquierda) para entradas concretas.
    pub fn pads_ini(&self, h: usize, w: usize) -> (usize, usize) {
        (self.pads_eje(0, h).0, self.pads_eje(1, w).0)
    }

    fn salida_eje(&self, i: usize, entrada: usize) -> Resultado<usize> {
        let (pi, pf) = self.pads_eje(i, entrada);
        let ef = self.efectivo(i);
        let total = entrada + pi + pf;
        if total < ef {
            return Err(ejec(format!("la ventana ({ef}) no cabe en la entrada rellena ({total})")));
        }
        let num = total - ef;
        let mut o = if self.ceil { num.div_ceil(self.s[i]) } else { num / self.s[i] } + 1;
        if self.ceil && (o - 1) * self.s[i] >= entrada + pi {
            o -= 1;
        }
        Ok(o)
    }

    pub fn salida(&self, h: usize, w: usize) -> Resultado<(usize, usize)> {
        Ok((self.salida_eje(0, h)?, self.salida_eje(1, w)?))
    }

    fn dim_eje(&self, i: usize, e: &Dim) -> Resultado<Dim> {
        if let Dim::Fijo(n) = e {
            return Ok(Dim::Fijo(self.salida_eje(i, *n).map_err(|x| grafo(x.to_string()))?));
        }
        let s = self.s[i] as i64;
        match self.auto {
            AutoPad::MismoSuperior | AutoPad::MismoInferior => Ok(e.clone().suma(s - 1).div_piso(s)),
            _ => {
                let (pi, pf) = if self.auto == AutoPad::Valido { (0, 0) } else { (self.pads[i], self.pads[i + 2]) };
                let mut d = e.clone().suma(pi as i64 + pf as i64 - self.efectivo(i) as i64);
                if self.ceil {
                    d = d.suma(s - 1);
                }
                Ok(d.div_piso(s).suma(1))
            }
        }
    }

    pub fn dims_salida(&self, h: &Dim, w: &Dim) -> Resultado<(Dim, Dim)> {
        Ok((self.dim_eje(0, h)?, self.dim_eje(1, w)?))
    }
}

struct Conv {
    a: AtribConv,
}

impl Conv {
    fn geom(&self, kernel: [usize; 2]) -> Resultado<Geom2D> {
        if let Some(k) = &self.a.kernel
            && k.as_slice() != kernel
        {
            return Err(grafo(format!("kernel_shape {k:?} no coincide con los pesos {kernel:?}")));
        }
        Geom2D::nueva(kernel, &self.a.strides, &self.a.dilaciones, &self.a.pads, self.a.auto_pad, false)
    }
}

fn exigir_nchw(f: &[usize], nombre: &str) -> Resultado<()> {
    if f.len() != 4 {
        return Err(nucleo::ErrorMotor::NoSoportado(format!("{nombre} con rango {} (solo 2D, 4 dimensiones)", f.len())));
    }
    Ok(())
}

impl Operacion for Conv {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Conv", e.len(), 2, 3)?;
        let (x, w) = (info(e, 0, "Conv")?, info(e, 1, "Conv")?);
        let (Some(xf), Some(wf)) = (&x.forma, &w.forma) else {
            return Ok(vec![InfoTensor::desconocido(x.dtype)]);
        };
        if xf.len() != 4 || wf.len() != 4 {
            return Err(nucleo::ErrorMotor::NoSoportado("Conv solo 2D".into()));
        }
        let (Some(kh), Some(kw)) = (wf[2].fijo(), wf[3].fijo()) else {
            return Err(grafo("Conv con kernel de tamaño no fijo"));
        };
        let g = self.geom([kh, kw])?;
        let (oh, ow) = g.dims_salida(&xf[2], &xf[3])?;
        Ok(vec![InfoTensor::nuevo(x.dtype, vec![xf[0].clone(), wf[0].clone(), oh, ow])])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (x, w) = (entrada(e, 0, "Conv")?, entrada(e, 1, "Conv")?);
        let sesgo = entrada_opt(e, 2);
        exigir_nchw(x.forma(), "Conv")?;
        exigir_nchw(w.forma(), "Conv")?;
        let (n, c, h, ancho) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
        let (m, cg, kh, kw) = (w.forma()[0], w.forma()[1], w.forma()[2], w.forma()[3]);
        let grupo = self.a.grupo;
        if c != cg * grupo || m % grupo != 0 {
            return Err(ejec(format!("Conv: canales {c}, pesos {:?}, grupo {grupo}", w.forma())));
        }
        if let Some(b) = sesgo
            && b.len() != m
        {
            return Err(ejec("Conv: sesgo de largo distinto de los canales de salida"));
        }
        let g = self.geom([kh, kw])?;
        let (oh, ow) = g.salida(h, ancho)?;
        let (pt, pl) = g.pads_ini(h, ancho);
        let (xs, ws) = (x.exigir_f32()?, w.exigir_f32()?);
        let mut out = Tensor::ceros_f32(&[n, m, oh, ow])?;
        let o = out.f32s_mut();
        let mg = m / grupo;
        let mut acc = vec![0f64; oh * ow];
        for b in 0..n {
            for gr in 0..grupo {
                for oc_l in 0..mg {
                    let oc = gr * mg + oc_l;
                    acc.iter_mut().for_each(|v| *v = 0.0);
                    for ic_l in 0..cg {
                        let ic = gr * cg + ic_l;
                        let plano = &xs[(b * c + ic) * h * ancho..][..h * ancho];
                        for ikh in 0..kh {
                            nucleo::presupuesto::comprobar()?;
                            for ikw in 0..kw {
                                let wv = ws[((oc * cg + ic_l) * kh + ikh) * kw + ikw] as f64;
                                // columnas de salida cuya entrada cae dentro
                                let desp_w = (ikw * g.d[1]) as isize - pl as isize;
                                let sw = g.s[1] as isize;
                                let ow_min = if desp_w >= 0 { 0 } else { (-desp_w + sw - 1) / sw };
                                let tope = ancho as isize - 1 - desp_w;
                                if tope < 0 {
                                    continue;
                                }
                                let ow_max = (tope / sw).min(ow as isize - 1);
                                if ow_min > ow_max {
                                    continue;
                                }
                                for ohi in 0..oh {
                                    let ih = (ohi * g.s[0] + ikh * g.d[0]) as isize - pt as isize;
                                    if ih < 0 || ih >= h as isize {
                                        continue;
                                    }
                                    let fila = &plano[ih as usize * ancho..][..ancho];
                                    let dest = &mut acc[ohi * ow..][..ow];
                                    for owi in ow_min..=ow_max {
                                        let iw = (owi * sw + desp_w) as usize;
                                        dest[owi as usize] += wv * fila[iw] as f64;
                                    }
                                }
                            }
                        }
                    }
                    let sv = sesgo.map(|b| b.f32s()[oc] as f64).unwrap_or(0.0);
                    let dest = &mut o[(b * m + oc) * oh * ow..][..oh * ow];
                    for (d, a) in dest.iter_mut().zip(&acc) {
                        *d = (a + sv) as f32;
                    }
                }
            }
        }
        Ok(vec![out])
    }
}

struct ConvTranspose {
    a: AtribConv,
}

impl ConvTranspose {
    fn salida_eje(&self, i: usize, entrada: usize, k: usize) -> Result<usize, nucleo::ErrorMotor> {
        let s = par(&self.a.strides, 1, "strides")?[i];
        let d = par(&self.a.dilaciones, 1, "dilations")?[i];
        let op = par(&self.a.output_padding, 0, "output_padding")?[i];
        let (pi, pf) = match &self.a.pads {
            None => (0, 0),
            Some(p) if p.len() == 4 => (p[i], p[i + 2]),
            Some(_) => return Err(nucleo::ErrorMotor::NoSoportado("pads no 2D".into())),
        };
        if [s, d, op, pi, pf, k].iter().any(|&v| v > TOPE_GEOMETRIA) || k == 0 || s == 0 || d == 0 {
            return Err(grafo("ConvTranspose: kernel, stride, dilation o pads fuera de rango"));
        }
        if let Some(ka) = &self.a.kernel
            && ka.get(i) != Some(&k)
        {
            return Err(grafo(format!("ConvTranspose: kernel_shape {ka:?} no coincide con los pesos")));
        }
        let total = s * entrada.saturating_sub(1) + op + d * (k - 1) + 1;
        total.checked_sub(pi + pf).ok_or_else(|| grafo("ConvTranspose: relleno mayor que la salida"))
    }
}

impl Operacion for ConvTranspose {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("ConvTranspose", e.len(), 2, 3)?;
        let (x, w) = (info(e, 0, "ConvTranspose")?, info(e, 1, "ConvTranspose")?);
        let (Some(xf), Some(wf)) = (&x.forma, &w.forma) else {
            return Ok(vec![InfoTensor::desconocido(x.dtype)]);
        };
        if xf.len() != 4 || wf.len() != 4 {
            return Err(nucleo::ErrorMotor::NoSoportado("ConvTranspose solo 2D".into()));
        }
        let (Some(kh), Some(kw), Some(mg)) = (wf[2].fijo(), wf[3].fijo(), wf[1].fijo()) else {
            return Err(grafo("ConvTranspose con pesos no fijos"));
        };
        let dim = |i: usize, d: &Dim, k: usize| -> Resultado<Dim> {
            match d {
                Dim::Fijo(n) => Ok(Dim::Fijo(self.salida_eje(i, *n, k)?)),
                _ => {
                    let s = par(&self.a.strides, 1, "strides")?[i] as i64;
                    let dl = par(&self.a.dilaciones, 1, "dilations")?[i] as i64;
                    let op = par(&self.a.output_padding, 0, "output_padding")?[i] as i64;
                    let (pi, pf) = match &self.a.pads {
                        Some(p) if p.len() == 4 => (p[i] as i64, p[i + 2] as i64),
                        _ => (0, 0),
                    };
                    Ok(d.clone().suma(-1).mul(s).suma(op + dl * (k as i64 - 1) + 1 - pi - pf))
                }
            }
        };
        let oh = dim(0, &xf[2], kh)?;
        let ow = dim(1, &xf[3], kw)?;
        Ok(vec![InfoTensor::nuevo(x.dtype, vec![xf[0].clone(), Dim::Fijo(mg * self.a.grupo), oh, ow])])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (x, w) = (entrada(e, 0, "ConvTranspose")?, entrada(e, 1, "ConvTranspose")?);
        let sesgo = entrada_opt(e, 2);
        exigir_nchw(x.forma(), "ConvTranspose")?;
        exigir_nchw(w.forma(), "ConvTranspose")?;
        let (n, c, h, ancho) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
        let (wc, mg, kh, kw) = (w.forma()[0], w.forma()[1], w.forma()[2], w.forma()[3]);
        let grupo = self.a.grupo;
        if wc != c || c % grupo != 0 {
            return Err(ejec("ConvTranspose: canales y pesos incoherentes"));
        }
        let m = mg * grupo;
        let cg = c / grupo;
        let s = par(&self.a.strides, 1, "strides")?;
        let d = par(&self.a.dilaciones, 1, "dilations")?;
        let (pt, pl) = match &self.a.pads {
            Some(p) if p.len() == 4 => (p[0], p[1]),
            _ => (0, 0),
        };
        let (oh, ow) = (self.salida_eje(0, h, kh)?, self.salida_eje(1, ancho, kw)?);
        let (xs, ws) = (x.exigir_f32()?, w.exigir_f32()?);
        let mut out = Tensor::ceros_f32(&[n, m, oh, ow])?;
        let o = out.f32s_mut();
        let mut acc = vec![0f64; oh * ow];
        for b in 0..n {
            for gr in 0..grupo {
                for oc_l in 0..mg {
                    let oc = gr * mg + oc_l;
                    acc.iter_mut().for_each(|v| *v = 0.0);
                    for ic_l in 0..cg {
                        let ic = gr * cg + ic_l;
                        for ih in 0..h {
                            nucleo::presupuesto::comprobar()?;
                            for iw in 0..ancho {
                                let xv = xs[((b * c + ic) * h + ih) * ancho + iw] as f64;
                                for ikh in 0..kh {
                                    let y = (ih * s[0] + ikh * d[0]) as isize - pt as isize;
                                    if y < 0 || y >= oh as isize {
                                        continue;
                                    }
                                    for ikw in 0..kw {
                                        let xx = (iw * s[1] + ikw * d[1]) as isize - pl as isize;
                                        if xx < 0 || xx >= ow as isize {
                                            continue;
                                        }
                                        let wv = ws[((ic * mg + oc_l) * kh + ikh) * kw + ikw] as f64;
                                        acc[y as usize * ow + xx as usize] += xv * wv;
                                    }
                                }
                            }
                        }
                    }
                    let sv = sesgo.map(|bb| bb.f32s()[oc] as f64).unwrap_or(0.0);
                    let dest = &mut o[(b * m + oc) * oh * ow..][..oh * ow];
                    for (dd, a) in dest.iter_mut().zip(&acc) {
                        *dd = (a + sv) as f32;
                    }
                }
            }
        }
        let _ = DType::F32;
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn nodo(op: Op) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op, entradas: vec![], salidas: vec![] }
    }

    fn atrib() -> AtribConv {
        AtribConv { auto_pad: AutoPad::NoUsado, dilaciones: None, grupo: 1, kernel: None, pads: None, strides: None, output_padding: None }
    }

    #[test]
    fn conv_3x3_con_relleno_a_mano() {
        let x = Tensor::desde_f32(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
        // centro 1 y esquina inferior derecha 2
        let w = Tensor::desde_f32(&[1, 1, 3, 3], &[0., 0., 0., 0., 1., 0., 0., 0., 2.]).unwrap();
        let a = AtribConv { pads: Some(vec![1, 1, 1, 1]), ..atrib() };
        let o = Registro::referencia().crear(&nodo(Op::Conv(a))).unwrap().ejecutar(&[Some(&x), Some(&w)]).unwrap();
        // salida(i,j) = x(i,j) + 2*x(i+1,j+1) (0 fuera)
        assert_eq!(o[0].f32s(), &[1. + 10., 2. + 12., 3., 4. + 16., 5. + 18., 6., 7., 8., 9.]);
    }

    #[test]
    fn conv_en_grupos_y_stride() {
        let x = Tensor::desde_f32(&[1, 2, 2, 2], &[1., 2., 3., 4., 10., 20., 30., 40.]).unwrap();
        let w = Tensor::desde_f32(&[2, 1, 1, 1], &[2., 3.]).unwrap();
        let a = AtribConv { grupo: 2, strides: Some(vec![2, 2]), ..atrib() };
        let o = Registro::referencia().crear(&nodo(Op::Conv(a))).unwrap().ejecutar(&[Some(&x), Some(&w)]).unwrap();
        assert_eq!(o[0].forma(), &[1, 2, 1, 1]);
        assert_eq!(o[0].f32s(), &[2., 30.]);
    }

    #[test]
    fn geometria_same_upper_y_simbolica() {
        let g = Geom2D::nueva([3, 3], &Some(vec![2, 2]), &None, &None, AutoPad::MismoSuperior, false).unwrap();
        assert_eq!(g.salida(7, 8).unwrap(), (4, 4));
        let (a, b) = g.dims_salida(&Dim::Simbolo("H".into()), &Dim::Fijo(8)).unwrap();
        assert_eq!(b, Dim::Fijo(4));
        let mut m = std::collections::HashMap::new();
        m.insert("H".to_string(), 7usize);
        assert_eq!(a.evaluar(&m), Some(4));
    }

    #[test]
    fn conv_transpose_2x2_stride_2() {
        let x = Tensor::desde_f32(&[1, 1, 1, 2], &[1., 2.]).unwrap();
        let w = Tensor::desde_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]).unwrap();
        let a = AtribConv { strides: Some(vec![2, 2]), ..atrib() };
        let o = Registro::referencia().crear(&nodo(Op::ConvTranspose(a))).unwrap().ejecutar(&[Some(&x), Some(&w)]).unwrap();
        assert_eq!(o[0].forma(), &[1, 1, 2, 4]);
        assert_eq!(o[0].f32s(), &[1., 2., 2., 4., 3., 4., 6., 8.]);
    }
}
