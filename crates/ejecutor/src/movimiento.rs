//! `Gather` y `Split` f32/i64 sin listas de posiciones. La referencia arma, por cada eje, una lista de posiciones y
//! reúne elemento a elemento (unos 3.7 us por llamada en el cuerpo del NMS de ssd, 558 llamadas); aquí cada fila de salida
//! es un bloque contiguo que se copia. Mismos valores que la referencia (solo se copian elementos) y el mismo error ante
//! un índice fuera de rango.
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;

use crate::expand_abs::repartir_vigilado;
use crate::rapidas::trozo_elementos;

fn ejec(m: String) -> ErrorMotor {
    ErrorMotor::Ejecucion(m)
}

// ------------------------------------------------------------------------------------------------------------- Gather

pub(crate) struct GatherRapido {
    pub eje: i64,
    pub fb: Box<dyn Operacion>,
}

/// `out[o][k] = x[o][pos[k]]` con bloques de `inner` elementos; `idx` se valida contra `dim` sobre la marcha.
fn reunir<T: Copy + Send + Sync>(xs: &[T], os: &mut [T], idx: &[i64], dim: usize, inner: usize) -> Resultado<()> {
    let n = idx.len();
    let pos = |i: i64| -> Resultado<usize> {
        let j = if i < 0 { i + dim as i64 } else { i };
        if j < 0 || j >= dim as i64 { Err(ejec(format!("Gather: índice {i} fuera de rango para el eje de tamaño {dim}"))) } else { Ok(j as usize) }
    };
    // Validación previa (un hilo, n enteros): los trabajos repartidos ya no pueden fallar.
    for &i in idx {
        pos(i)?;
    }
    let por_trozo = (trozo_elementos(os.len()) / inner).max(1);
    let trabajos: Vec<(usize, &mut [T])> = os.chunks_mut(por_trozo * inner).enumerate().map(|(j, c)| (j * por_trozo, c)).collect();
    repartir_vigilado(trabajos, (por_trozo * inner) as u64, |(r0, c)| {
        for (r, fila) in c.chunks_mut(inner).enumerate() {
            let (o, k) = ((r0 + r) / n, (r0 + r) % n);
            let j = pos(idx[k]).unwrap_or(0);
            let src = (o * dim + j) * inner;
            fila.copy_from_slice(&xs[src..src + inner]);
        }
    })
}

impl Operacion for GatherRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(x), Some(idx)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else { return self.fb.ejecutar(e) };
        let rango = x.rango();
        if !matches!(x.dtype(), DType::F32 | DType::I64) || idx.dtype() != DType::I64 || rango == 0 || x.len() == 0 {
            return self.fb.ejecutar(e);
        }
        let a = if self.eje < 0 { self.eje + rango as i64 } else { self.eje };
        if a < 0 || a as usize >= rango {
            return self.fb.ejecutar(e);
        }
        let a = a as usize;
        let f = x.forma();
        let (outer, dim, inner): (usize, usize, usize) = (f[..a].iter().product(), f[a], f[a + 1..].iter().product());
        let mut forma: Vec<usize> = Vec::new();
        if forma.try_reserve(rango + idx.rango()).is_err() {
            return self.fb.ejecutar(e);
        }
        forma.extend_from_slice(&f[..a]);
        forma.extend_from_slice(idx.forma());
        forma.extend_from_slice(&f[a + 1..]);
        let ix = idx.i64s();
        let r = match x.dtype() {
            DType::F32 => {
                let mut out = Tensor::sin_iniciar_f32(&forma)?;
                if out.len() > 0 {
                    reunir(x.f32s(), out.f32s_mut(), ix, dim, inner)?;
                }
                out
            }
            _ => {
                let mut out = Tensor::sin_iniciar_i64(&forma)?;
                if out.len() > 0 {
                    reunir(x.i64s(), out.i64s_mut(), ix, dim, inner)?;
                }
                out
            }
        };
        debug_assert_eq!(r.len(), outer * ix.len() * inner);
        Ok(vec![r])
    }
}

// ------------------------------------------------------------------------------------------------------ DepthToSpace

/// `DepthToSpace` f32 por filas de salida en varios hilos (la referencia lo hace en uno: 5.1 ms en swin2sr_x2).
/// Solo se copian elementos: mismos bytes. Formas o tipos fuera de lo común, a la referencia (que da el error).
pub(crate) struct DepthToSpaceRapido {
    pub b: usize,
    pub crd: bool,
    pub fb: Box<dyn Operacion>,
}

impl Operacion for DepthToSpaceRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = e.first().copied().flatten().filter(|x| x.dtype() == DType::F32 && x.rango() == 4 && x.len() > 0) else { return self.fb.ejecutar(e) };
        let b = self.b;
        let f = x.forma();
        let Some(bb) = b.checked_mul(b).filter(|&bb| bb > 0 && f[1] % bb == 0) else { return self.fb.ejecutar(e) };
        let (n, co, h, w) = (f[0], f[1] / bb, f[2], f[3]);
        let (Some(ho), Some(wo)) = (h.checked_mul(b), w.checked_mul(b)) else { return self.fb.ejecutar(e) };
        let st = [f[1] * h * w, h * w, w, 1];
        let mut out = Tensor::sin_iniciar_f32(&[n, co, ho, wo])?;
        let xs = x.f32s();
        let crd = self.crd;
        let canal = move |cc: usize, by: usize, bx: usize| if crd { cc * bb + by * b + bx } else { (by * b + bx) * co + cc };
        let filas_por_trozo = (trozo_elementos(out.len()) / wo).max(1);
        let trabajos: Vec<(usize, &mut [f32])> = out.f32s_mut().chunks_mut(filas_por_trozo * wo).enumerate().map(|(j, c)| (j * filas_por_trozo, c)).collect();
        repartir_vigilado(trabajos, (filas_por_trozo * wo) as u64, |(r0, c)| {
            for (i, fila) in c.chunks_mut(wo).enumerate() {
                let r = r0 + i;
                let (nn, cc, yy) = (r / (co * ho), (r / ho) % co, r % ho);
                let by = yy % b;
                let base = nn * st[0] + (yy / b) * st[2];
                for (xx, o) in fila.iter_mut().enumerate() {
                    *o = xs[base + canal(cc, by, xx % b) * st[1] + (xx / b) * st[3]];
                }
            }
        })?;
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{Nodo, Op};
    use ops_ref::Registro;

    fn par(op: Op) -> (Box<dyn Operacion>, Box<dyn Operacion>) {
        let n = Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op, entradas: vec![], salidas: vec![] };
        let mut amp = Registro::referencia();
        crate::rapidas::ampliar(&mut amp);
        (amp.crear(&n).unwrap(), Registro::referencia().crear(&n).unwrap())
    }

    fn igual(a: &Tensor, b: &Tensor, que: &str) {
        assert_eq!(a.forma(), b.forma(), "{que}");
        assert_eq!(a.dtype(), b.dtype(), "{que}");
        match a.dtype() {
            DType::F32 => assert_eq!(a.f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{que}"),
            _ => assert_eq!(a.i64s(), b.i64s(), "{que}"),
        }
    }

    #[test]
    fn depth_to_space_blocksize_hostil_da_error_sin_abortar() {
        // `b*b` envuelve en 64 bits a un divisor de los canales, o los canales son 0: la referencia seguía y pedía `h*b` usize con
        // un `Vec` infalible (`handle_alloc_error` aborta el proceso: la frontera de pánicos no lo ataja).
        let casos: [(&[usize], i64); 6] = [(&[1, 256, 1, 1], (1 << 59) + 16), (&[1, 0, 1, 1], (1 << 40) + 1), (&[1, 4, 2, 2], i64::MAX), (&[1, 4, 2, 2], 1 << 32), (&[1, 4, 2, 2], -1), (&[1, 4, 2, 2], 0)];
        for (forma, b) in casos {
            let x = Tensor::desde_f32(forma, &vec![1.0; forma.iter().product()]).unwrap();
            let (r, f) = d2s(b as usize, "DCR");
            assert!(r.ejecutar(&[Some(&x)]).is_err(), "rápida {forma:?} b={b}");
            assert!(f.ejecutar(&[Some(&x)]).is_err(), "referencia {forma:?} b={b}");
        }
        // Vacío con un bloque válido: forma de salida correcta, sin armar nada por sus dimensiones no nulas.
        let x = Tensor::desde_f32(&[2, 4, 1 << 20, 0], &[]).unwrap();
        for op in { let (r, f) = d2s(2, "CRD"); [r, f] } {
            assert_eq!(op.ejecutar(&[Some(&x)]).unwrap()[0].forma(), &[2, 1, 1 << 21, 0]);
        }
    }

    #[test]
    fn space_to_depth_blocksize_hostil_da_error_sin_abortar() {
        let s2d = |b: i64| par(Op::General(ir::OpGeneral { tipo: "SpaceToDepth", atribs: vec![("blocksize".into(), ir::Atrib::Int(b))] })).1;
        // 0 dividía por cero; negativo o enorme envolvía `ch * b * b`.
        let casos: [(&[usize], i64); 5] = [(&[1, 1, 2, 2], 0), (&[1, 1, 2, 2], -2), (&[1, 1, 2, 2], i64::MIN), (&[1, 1, 2, 2], (1 << 59) + 16), (&[1, 4, 0, 0], (1 << 40) + 1)];
        for (forma, b) in casos {
            let x = Tensor::desde_f32(forma, &vec![1.0; forma.iter().product()]).unwrap();
            assert!(s2d(b).ejecutar(&[Some(&x)]).is_err(), "{forma:?} b={b}");
        }
        // El caso válido sigue dando la forma y el orden de la especificación.
        let x = Tensor::desde_f32(&[1, 1, 2, 2], &[0., 1., 2., 3.]).unwrap();
        let r = s2d(2).ejecutar(&[Some(&x)]).unwrap();
        assert_eq!(r[0].forma(), &[1, 4, 1, 1]);
        assert_eq!(r[0].f32s(), &[0., 1., 2., 3.]);
    }

    #[test]
    fn depth_to_space_vectores_de_la_especificacion_onnx() {
        // Casos `depthtospace_example` y `crd_mode_example` de ONNX: entrada [1, 8, 2, 3] con x = 9*canal + 3*fila + columna.
        let x: Vec<f32> = (0..8).flat_map(|c| (0..6).map(move |i| (9 * c + i) as f32)).collect();
        let x = Tensor::desde_f32(&[1, 8, 2, 3], &x).unwrap();
        let dcr = [
            0., 18., 1., 19., 2., 20., 36., 54., 37., 55., 38., 56., 3., 21., 4., 22., 5., 23., 39., 57., 40., 58., 41., 59., 9., 27., 10., 28., 11., 29., 45., 63., 46., 64., 47., 65., 12., 30., 13.,
            31., 14., 32., 48., 66., 49., 67., 50., 68.,
        ];
        let crd = [
            0., 9., 1., 10., 2., 11., 18., 27., 19., 28., 20., 29., 3., 12., 4., 13., 5., 14., 21., 30., 22., 31., 23., 32., 36., 45., 37., 46., 38., 47., 54., 63., 55., 64., 56., 65., 39., 48., 40.,
            49., 41., 50., 57., 66., 58., 67., 59., 68.,
        ];
        for (modo, esperado) in [("DCR", &dcr), ("CRD", &crd)] {
            let (r, f) = d2s(2, modo);
            for op in [r, f] {
                let s = op.ejecutar(&[Some(&x)]).unwrap();
                assert_eq!(s[0].forma(), &[1, 2, 4, 6], "{modo}");
                assert_eq!(s[0].f32s(), esperado.as_slice(), "{modo}");
            }
        }
    }

    #[test]
    fn depth_to_space_coincide_con_la_referencia() {
        // bloques 1, 2, 3; DCR y CRD; N>1; anchos que no son múltiplo del vector; uno grande (reparto en hilos)
        for &(forma, b) in &[([1usize, 4, 1, 1], 2usize), ([2, 8, 3, 5], 2), ([1, 9, 2, 7], 3), ([1, 3, 4, 4], 1), ([1, 12, 100, 101], 2), ([2, 48, 33, 65], 4)] {
            for modo in ["DCR", "CRD"] {
                let n: usize = forma.iter().product();
                let op = Op::General(ir::OpGeneral { tipo: "DepthToSpace", atribs: vec![("blocksize".into(), ir::Atrib::Int(b as i64)), ("mode".into(), ir::Atrib::Cadena(modo.into()))] });
                let (r, f) = par(op);
                let x = Tensor::desde_f32(&forma, &(0..n).map(|i| i as f32 * 0.37 - 5.0).collect::<Vec<_>>()).unwrap();
                igual(&r.ejecutar(&[Some(&x)]).unwrap()[0], &f.ejecutar(&[Some(&x)]).unwrap()[0], &format!("{forma:?} b={b} {modo}"));
            }
        }
    }

    fn d2s(b: usize, modo: &str) -> (Box<dyn Operacion>, Box<dyn Operacion>) {
        par(Op::General(ir::OpGeneral { tipo: "DepthToSpace", atribs: vec![("blocksize".into(), ir::Atrib::Int(b as i64)), ("mode".into(), ir::Atrib::Cadena(modo.into()))] }))
    }

    #[test]
    fn depth_to_space_bloques_1_a_4_bit_a_bit_dcr_y_crd() {
        // todos los bloques, ambos modos, anchos 1 y no múltiplos del vector; con TESELA_EJEC_HILOS=1 y =8 (se corre con ambos)
        for b in 1usize..=4 {
            for modo in ["DCR", "CRD"] {
                for &(n, co, h, w) in &[(1usize, 1usize, 1usize, 1usize), (1, 2, 3, 5), (2, 3, 7, 9), (1, 4, 40, 33), (1, 2, 130, 129)] {
                    let forma = [n, co * b * b, h, w];
                    let tot: usize = forma.iter().product();
                    let x = Tensor::desde_f32(&forma, &(0..tot).map(|i| (i as f32).sin() * 3.0 + i as f32 * 1e-3).collect::<Vec<_>>()).unwrap();
                    let (r, f) = d2s(b, modo);
                    igual(&r.ejecutar(&[Some(&x)]).unwrap()[0], &f.ejecutar(&[Some(&x)]).unwrap()[0], &format!("{forma:?} b={b} {modo}"));
                }
            }
        }
    }

    #[test]
    fn depth_to_space_otros_tipos_y_formas_invalidas_dan_lo_mismo_que_la_referencia() {
        let (r, f) = d2s(2, "DCR");
        // i64: cae al respaldo y coincide
        let xi = Tensor::desde_i64(&[1, 4, 2, 3], &(0..24).collect::<Vec<i64>>()).unwrap();
        igual(&r.ejecutar(&[Some(&xi)]).unwrap()[0], &f.ejecutar(&[Some(&xi)]).unwrap()[0], "i64");
        // f64: la referencia no lo soporta; el mismo error
        let xd = Tensor::desde_f64(&[1, 4, 2, 3], &[0.5; 24]).unwrap();
        let (er, ef) = (r.ejecutar(&[Some(&xd)]), f.ejecutar(&[Some(&xd)]));
        assert_eq!(er.is_err(), ef.is_err());
        if let (Err(a), Err(b)) = (&er, &ef) {
            assert_eq!(a.to_string(), b.to_string(), "f64");
        }
        // canales no divisibles por b*b, rango 3 y entrada ausente
        let malas = [Tensor::desde_f32(&[1, 5, 2, 2], &[1.0; 20]).unwrap(), Tensor::desde_f32(&[4, 2, 2], &[1.0; 16]).unwrap(), Tensor::desde_f32(&[1, 4, 0, 2], &[]).unwrap()];
        for x in &malas {
            let (er, ef) = (r.ejecutar(&[Some(x)]), f.ejecutar(&[Some(x)]));
            match (er, ef) {
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "{:?}", x.forma()),
                (Ok(a), Ok(b)) => igual(&a[0], &b[0], &format!("{:?}", x.forma())),
                (a, b) => panic!("{:?}: {:?} contra {:?}", x.forma(), a.is_ok(), b.is_ok()),
            }
        }
        let (er, ef) = (r.ejecutar(&[None]), f.ejecutar(&[None]));
        assert_eq!(er.is_err(), ef.is_err());
    }

    #[test]
    fn gather_coincide_con_la_referencia() {
        // bordes: 0 y 1 índices, eje negativo, escalar de índices, índices negativos, tamaños no múltiplos, y uno grande (reparto)
        let casos: &[(&[usize], i64, &[usize], &[i64])] = &[
            (&[5], 0, &[3], &[4, 0, -1]),
            (&[5], 0, &[], &[2]),
            (&[3, 4], 0, &[2], &[2, -3]),
            (&[3, 4], 1, &[2, 2], &[3, 0, -4, 1]),
            (&[2, 3, 5], -1, &[1], &[4]),
            (&[2, 3, 5], 1, &[0], &[]),
            (&[7, 13, 3], 1, &[5], &[12, 0, 6, 6, -2]),
            (&[300, 301], 0, &[9], &[299, 0, 5, 5, 7, 100, 1, 2, 3]),
            (&[300, 301], 1, &[4], &[300, 0, 150, 1]),
        ];
        for &(forma, eje, fi, idx) in casos {
            let n: usize = forma.iter().product();
            let xf = Tensor::desde_f32(forma, &(0..n).map(|i| i as f32 * 0.37 - 5.0).collect::<Vec<_>>()).unwrap();
            let xi = Tensor::desde_i64(forma, &(0..n as i64).map(|i| i * 3 - 7).collect::<Vec<_>>()).unwrap();
            let ix = Tensor::desde_i64(fi, idx).unwrap();
            let (rap, refe) = par(Op::Gather { eje });
            for x in [&xf, &xi] {
                let (a, b) = (rap.ejecutar(&[Some(x), Some(&ix)]).unwrap(), refe.ejecutar(&[Some(x), Some(&ix)]).unwrap());
                igual(&a[0], &b[0], &format!("{forma:?} eje {eje} {idx:?}"));
            }
        }
    }

    #[test]
    fn gather_fuera_de_rango_da_el_mismo_error() {
        let x = Tensor::desde_f32(&[3, 2], &[0.0; 6]).unwrap();
        let (rap, refe) = par(Op::Gather { eje: 0 });
        for malo in [3i64, -4, i64::MAX, i64::MIN] {
            let ix = Tensor::desde_i64(&[2], &[0, malo]).unwrap();
            let (a, b) = (rap.ejecutar(&[Some(&x), Some(&ix)]), refe.ejecutar(&[Some(&x), Some(&ix)]));
            assert_eq!(a.unwrap_err().to_string(), b.unwrap_err().to_string(), "{malo}");
        }
    }

    #[test]
    fn gather_es_la_ruta_rapida() {
        let (rap, refe) = par(Op::Gather { eje: 0 });
        assert_ne!(rap.clase(), refe.clase());
    }
}

#[cfg(test)]
mod pruebas_slice {
    use super::*;
    use ir::{Nodo, Op};
    use ops_ref::Registro;

    #[test]
    fn slice_i64_coincide_con_la_referencia_y_es_rapida() {
        let n = Nodo { nombre: "n".into(), dominio: String::new(), opset: 13, op: Op::Slice { inicios: None, fines: None, ejes: None }, entradas: vec![], salidas: vec![] };
        let mut amp = Registro::referencia();
        crate::rapidas::ampliar(&mut amp);
        let (rap, refe) = (amp.crear(&n).unwrap(), Registro::referencia().crear(&n).unwrap());
        assert_ne!(rap.clase(), refe.clase());
        let casos: &[(&[usize], &[i64], &[i64], &[i64], Option<&[i64]>)] = &[
            (&[10], &[2], &[7], &[0], None),
            (&[10], &[-3], &[100], &[0], Some(&[2])),
            (&[4, 5], &[1, 0], &[3, 5], &[0, 1], None),
            (&[4, 5], &[0], &[4], &[1], Some(&[2])),
            (&[3, 4, 6], &[1], &[-1], &[2], None),
            (&[1, 600, 70], &[10], &[500], &[1], None),
            (&[3], &[3], &[3], &[0], None),
        ];
        for &(forma, ini, fin, ejes, pasos) in casos {
            let len: usize = forma.iter().product();
            let x = Tensor::desde_i64(forma, &(0..len as i64).map(|i| i * 5 - 9).collect::<Vec<_>>()).unwrap();
            let (ti, tf, te) = (Tensor::desde_i64(&[ini.len()], ini).unwrap(), Tensor::desde_i64(&[fin.len()], fin).unwrap(), Tensor::desde_i64(&[ejes.len()], ejes).unwrap());
            let tp = pasos.map(|p| Tensor::desde_i64(&[p.len()], p).unwrap());
            let ins = [Some(&x), Some(&ti), Some(&tf), Some(&te), tp.as_ref()];
            let (a, b) = (rap.ejecutar(&ins).unwrap(), refe.ejecutar(&ins).unwrap());
            assert_eq!(a[0].forma(), b[0].forma(), "{forma:?} {ini:?}");
            assert_eq!(a[0].i64s(), b[0].i64s(), "{forma:?} {ini:?}");
        }
    }
}
