//! ConvTranspose 2D f32 rápida para el caso sin solape: paso = núcleo, sin dilatación, relleno ni `output_padding`, un grupo
//! (el 2x2 de paso 2 de la cabeza de los det). Cada píxel de entrada pinta un bloque `k x k` de la salida, de modo que cada
//! tapa `(ky, kx)` es una 1x1 de `cin` a `m` canales sobre filas contiguas y la salida se intercala. Cualquier otra
//! configuración va al operador de referencia.
use nucleo::{DType, Resultado, Tensor};
use ops_ref::Operacion;

pub struct ConvTransposeRapida {
    pub paso: Option<Vec<usize>>,
    pub dilaciones: Option<Vec<usize>>,
    pub pads: Option<Vec<usize>>,
    pub salida_extra: Option<Vec<usize>>,
    pub grupo: usize,
    pub hilos: usize,
    pub fb: Box<dyn Operacion>,
}

fn todos(v: &Option<Vec<usize>>, valor: usize) -> bool {
    v.as_ref().is_none_or(|v| v.iter().all(|&x| x == valor))
}

impl Operacion for ConvTransposeRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(x), Some(w)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else {
            return self.fb.ejecutar(e);
        };
        let sesgo = e.get(2).copied().flatten();
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 || x.rango() != 4 || w.rango() != 4 || self.grupo != 1 {
            return self.fb.ejecutar(e);
        }
        let (n, cin, h, ancho) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
        let (wc, m, kh, kw) = (w.forma()[0], w.forma()[1], w.forma()[2], w.forma()[3]);
        let paso_ok = match &self.paso {
            None => kh == 1 && kw == 1,
            Some(s) => s.len() == 2 && s[0] == kh && s[1] == kw,
        };
        let sesgo_ok = sesgo.is_none_or(|b| b.dtype() == DType::F32 && b.len() == m);
        let pads_ok = self.pads.as_ref().is_none_or(|p| p.len() == 4 && p.iter().all(|&x| x == 0));
        if wc != cin || !paso_ok || !sesgo_ok || !pads_ok || !todos(&self.dilaciones, 1) || !todos(&self.salida_extra, 0) || kh == 0 || kw == 0 || n * cin * h * ancho == 0 {
            return self.fb.ejecutar(e);
        }
        let (oh, ow) = (h * kh, ancho * kw);
        let (xs, ws) = (x.f32s(), w.f32s());
        let bs: Vec<f32> = sesgo.map_or_else(|| vec![0.0; m], |b| b.f32s().to_vec());
        // pesos por tapa: wt[(ky*kw+kx)*m*cin + mo*cin + c]
        let mut wt = vec![0f32; kh * kw * m * cin];
        for c in 0..cin {
            for mo in 0..m {
                for t in 0..kh * kw {
                    wt[(t * m + mo) * cin + c] = ws[(c * m + mo) * kh * kw + t];
                }
            }
        }
        let mut out = Tensor::sin_iniciar_f32(&[n, m, oh, ow])?;
        let ys = out.f32s_mut();
        let porcion = h.div_ceil(self.hilos.max(1) * 4).max(1);
        let ntrozos = h.div_ceil(porcion);
        // una tarea por (lote, trozo de filas de entrada) con las rebanadas de salida de todos los canales
        let mut tareas: Vec<(usize, usize, Vec<&mut [f32]>)> = Vec::with_capacity(n * ntrozos);
        for b in 0..n {
            for t in 0..ntrozos {
                tareas.push((b, t * porcion, Vec::with_capacity(m)));
            }
        }
        for (plano, datos) in ys.chunks_mut(oh * ow).enumerate() {
            let b = plano / m;
            for (t, trozo) in datos.chunks_mut(porcion * kh * ow).enumerate() {
                tareas[b * ntrozos + t].2.push(trozo);
            }
        }
        let trabajo = |(b, i0, mut planos): (usize, usize, Vec<&mut [f32]>)| {
            let filas = planos.first().map_or(0, |p| p.len() / (kh * ow));
            let mut acc = vec![0f32; ancho];
            for r in 0..filas {
                let ih = i0 + r;
                for (mo, plano) in planos.iter_mut().enumerate() {
                    for ky in 0..kh {
                        let fila = &mut plano[(r * kh + ky) * ow..][..ow];
                        for kx in 0..kw {
                            let wv = &wt[((ky * kw + kx) * m + mo) * cin..][..cin];
                            acc.iter_mut().for_each(|a| *a = bs[mo]);
                            for c in 0..cin {
                                let xr = &xs[((b * cin + c) * h + ih) * ancho..][..ancho];
                                let k = wv[c];
                                for (a, &xv) in acc.iter_mut().zip(xr) {
                                    *a += xv * k;
                                }
                            }
                            if kw == 1 {
                                fila.copy_from_slice(&acc);
                            } else {
                                for (iw, &a) in acc.iter().enumerate() {
                                    fila[iw * kw + kx] = a;
                                }
                            }
                        }
                    }
                }
            }
        };
        let correr = |tareas: Vec<(usize, usize, Vec<&mut [f32]>)>| {
            if self.hilos <= 1 || tareas.len() <= 1 {
                for t in tareas {
                    trabajo(t);
                }
            } else {
                let np = self.hilos.min(tareas.len());
                let cola = std::sync::Mutex::new(tareas);
                rutinas::pool::en_paralelo(np, &|| {
                    while let Some(t) = cola.lock().ok().and_then(|mut c| c.pop()) {
                        trabajo(t);
                    }
                });
            }
        };
        // con plazo, las tareas (lote, tramo de filas) van en grupos con un punto de control entre grupo y grupo
        let costo_tarea = crate::rapidas::mac(porcion, ancho, cin, m).saturating_mul((kh * kw) as u64);
        if crate::plazo::partir(costo_tarea.saturating_mul(tareas.len() as u64)) {
            crate::plazo::por_grupos(tareas, costo_tarea, correr)?;
        } else {
            correr(tareas);
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{AtribConv, AutoPad};

    fn atrib(k: usize, s: usize) -> AtribConv {
        AtribConv { auto_pad: AutoPad::NoUsado, dilaciones: None, grupo: 1, kernel: Some(vec![k, k]), pads: None, strides: Some(vec![s, s]), output_padding: None }
    }

    fn referencia(a: &AtribConv, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Tensor {
        let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op: ir::Op::ConvTranspose(a.clone()), entradas: vec![], salidas: vec![] };
        let op = ops_ref::Registro::referencia().crear(&nodo).unwrap();
        op.ejecutar(&[Some(x), Some(w), b]).unwrap().remove(0)
    }

    #[test]
    fn coincide_con_la_referencia_2x2_y_3x3() {
        let mut s: u64 = 0x1234_5678_9ABC_DEF1;
        let mut al = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        };
        for &(k, n, cin, m, h, w) in &[(2usize, 1usize, 16usize, 16usize, 13usize, 29usize), (2, 2, 16, 1, 40, 17), (3, 1, 5, 4, 7, 9), (1, 1, 3, 2, 5, 5)] {
            let xd: Vec<f32> = (0..n * cin * h * w).map(|_| al()).collect();
            let wd: Vec<f32> = (0..cin * m * k * k).map(|_| al()).collect();
            let bd: Vec<f32> = (0..m).map(|_| al()).collect();
            let (x, wt, b) = (Tensor::desde_f32(&[n, cin, h, w], &xd).unwrap(), Tensor::desde_f32(&[cin, m, k, k], &wd).unwrap(), Tensor::desde_f32(&[m], &bd).unwrap());
            let a = atrib(k, k);
            for con_sesgo in [false, true] {
                let bb = con_sesgo.then_some(&b);
                let esperado = referencia(&a, &x, &wt, bb);
                for hilos in [1usize, 4] {
                    let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op: ir::Op::ConvTranspose(a.clone()), entradas: vec![], salidas: vec![] };
                    let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
                    let op = ConvTransposeRapida { paso: a.strides.clone(), dilaciones: None, pads: None, salida_extra: None, grupo: 1, hilos, fb };
                    let y = op.ejecutar(&[Some(&x), Some(&wt), bb]).unwrap().remove(0);
                    assert_eq!(y.forma(), esperado.forma());
                    let err = y.f32s().iter().zip(esperado.f32s()).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                    assert!(err < 1e-5, "k={k} cin={cin} m={m} sesgo={con_sesgo} hilos={hilos}: error {err}");
                }
            }
        }
    }

    #[test]
    fn con_solape_cae_a_la_referencia() {
        let a = atrib(3, 2);
        let (x, w) = (Tensor::desde_f32(&[1, 2, 4, 4], &[0.5; 32]).unwrap(), Tensor::desde_f32(&[2, 3, 3, 3], &[0.25; 54]).unwrap());
        let esperado = referencia(&a, &x, &w, None);
        let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op: ir::Op::ConvTranspose(a.clone()), entradas: vec![], salidas: vec![] };
        let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
        let op = ConvTransposeRapida { paso: a.strides.clone(), dilaciones: None, pads: None, salida_extra: None, grupo: 1, hilos: 2, fb };
        let y = op.ejecutar(&[Some(&x), Some(&w), None]).unwrap().remove(0);
        assert_eq!(y.f32s(), esperado.f32s());
    }
}
