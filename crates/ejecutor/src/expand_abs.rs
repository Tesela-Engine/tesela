//! `Expand` y `Abs` f32 en paralelo y sin listas de posiciones. La referencia de `Expand` arma, por cada eje, una
//! lista de desplazamientos y reúne elemento a elemento en un solo hilo (unos 700 us por tensor de un millón de elementos
//! en swin2sr); `Abs` caía en el bucle escalar de la referencia. Aquí la salida se reparte en filas disjuntas: cada fila es
//! un bloque contiguo que se copia (la cola de ejes que no se transmiten) o un único valor que se repite (la cola de ejes
//! transmitidos). Mismos bits que la referencia (solo se copia o se toma el valor absoluto).
use nucleo::{DType, Resultado, Tensor};
use ops_ref::{Operacion, forma_broadcast};

use crate::rapidas::{repartir, trozo_elementos};

/// Reparte `trabajos` (cada uno de unos `costo` pasos) como `repartir`; con plazo o cancelación y un trabajo de más de dos
/// bloques, en grupos con un punto de control entre uno y otro.
pub(crate) fn repartir_vigilado<T: Send>(trabajos: Vec<T>, costo: u64, f: impl Fn(T) + Sync) -> Resultado<()> {
    if crate::plazo::partir((trabajos.len() as u64).saturating_mul(costo)) {
        crate::plazo::por_grupos(trabajos, costo, |g| repartir(g, &f))
    } else {
        repartir(trabajos, f);
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------------------- Abs

pub(crate) struct AbsRapido {
    pub fb: Box<dyn Operacion>,
}

impl Operacion for AbsRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = e.first().copied().flatten().filter(|x| x.dtype() == DType::F32 && x.len() > 0) else { return self.fb.ejecutar(e) };
        let mut out = Tensor::sin_iniciar_f32(x.forma())?;
        let t = trozo_elementos(x.len());
        let trabajos: Vec<(&[f32], &mut [f32])> = x.f32s().chunks(t).zip(out.f32s_mut().chunks_mut(t)).collect();
        repartir_vigilado(trabajos, t as u64, |(xs, os)| os.iter_mut().zip(xs).for_each(|(o, &v)| *o = v.abs()))?;
        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------------------------------------- Expand

pub(crate) struct ExpandRapido {
    pub fb: Box<dyn Operacion>,
}

/// Cómo se recorre la salida: `ext` son los ejes de afuera (con su paso en la fuente), `bloque` los elementos seguidos
/// de cada fila de salida, `rellena` si cada fila repite un solo valor en vez de copiar un bloque.
struct Recorrido {
    ext: Vec<usize>,
    pasos: Vec<usize>,
    bloque: usize,
    rellena: bool,
}

fn recorrido(xf: &[usize], sal: &[usize]) -> Option<Recorrido> {
    let r = sal.len();
    if r == 0 || xf.len() > r {
        return None;
    }
    let mut xp = vec![1usize; r - xf.len()];
    xp.extend_from_slice(xf);
    let mut cs = vec![1usize; r];
    for d in (0..r - 1).rev() {
        cs[d] = cs[d + 1].checked_mul(xp[d + 1])?;
    }
    let rellena = xp[r - 1] != sal[r - 1];
    let mut ini = r;
    let mut bloque = 1usize;
    while ini > 0 {
        let d = ini - 1;
        let ok = if rellena { xp[d] == 1 } else { xp[d] == sal[d] };
        if !ok {
            break;
        }
        bloque = bloque.checked_mul(sal[d])?;
        ini -= 1;
    }
    let pasos = (0..ini).map(|d| if xp[d] == 1 { 0 } else { cs[d] }).collect();
    Some(Recorrido { ext: sal[..ini].to_vec(), pasos, bloque, rellena })
}

/// Escribe las filas `fila0..` que caben en `dst` (múltiplo de `bloque`).
fn escribir(x: &[f32], rc: &Recorrido, fila0: usize, dst: &mut [f32]) {
    let k = rc.ext.len();
    let mut idx = vec![0usize; k];
    let mut resto = fila0;
    let mut off = 0usize;
    for d in (0..k).rev() {
        idx[d] = resto % rc.ext[d];
        resto /= rc.ext[d];
        off += idx[d] * rc.pasos[d];
    }
    for fila in dst.chunks_exact_mut(rc.bloque) {
        if rc.rellena {
            fila.fill(x[off]);
        } else {
            fila.copy_from_slice(&x[off..off + rc.bloque]);
        }
        for d in (0..k).rev() {
            idx[d] += 1;
            off += rc.pasos[d];
            if idx[d] < rc.ext[d] {
                break;
            }
            off -= rc.pasos[d] * rc.ext[d];
            idx[d] = 0;
        }
    }
}

impl Operacion for ExpandRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        // Todo lo que no sea el caso común (otro tipo, forma inválida, vacío) lo resuelve la referencia, errores incluidos.
        let (Some(x), Some(f)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else { return self.fb.ejecutar(e) };
        if x.dtype() != DType::F32 || f.dtype() != DType::I64 || f.rango() != 1 || f.i64s().iter().any(|&d| d < 0) {
            return self.fb.ejecutar(e);
        }
        let dims: Vec<usize> = f.i64s().iter().map(|&d| d as usize).collect();
        let Ok(sal) = forma_broadcast(x.forma(), &dims) else { return self.fb.ejecutar(e) };
        let Some(rc) = recorrido(x.forma(), &sal).filter(|rc| rc.bloque > 0 && sal.iter().all(|&d| d > 0)) else { return self.fb.ejecutar(e) };
        let mut out = Tensor::sin_iniciar_f32(&sal)?;
        let n = out.len();
        let filas = (trozo_elementos(n) / rc.bloque).max(1);
        let xs = x.f32s();
        let trabajos: Vec<(usize, &mut [f32])> = out.f32s_mut().chunks_mut(filas * rc.bloque).enumerate().map(|(i, c)| (i * filas, c)).collect();
        repartir_vigilado(trabajos, (filas * rc.bloque) as u64, |(fila0, c)| escribir(xs, &rc, fila0, c))?;
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{Nodo, Op, OpGeneral};
    use ops_ref::Registro;

    fn nodo(tipo: &'static str) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op: Op::General(OpGeneral { tipo, atribs: Vec::new() }), entradas: vec![], salidas: vec![] }
    }

    fn datos(n: usize) -> Vec<f32> {
        let mut s = 12345u32;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                match i % 11 {
                    0 => -0.0,
                    1 => f32::NAN,
                    2 => f32::NEG_INFINITY,
                    _ => ((s >> 8) as f32 / 16777216.0) - 0.5,
                }
            })
            .collect()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.f32s().iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn expand_da_los_mismos_bits_que_la_referencia() {
        let n = nodo("Expand");
        let rap = ExpandRapido { fb: Registro::referencia().crear(&n).unwrap() };
        let refe = Registro::referencia().crear(&n).unwrap();
        let casos: &[(&[usize], &[i64])] = &[
            (&[1], &[1]),
            (&[1], &[7]),
            (&[3], &[3]),
            (&[3], &[5, 3]),
            (&[1, 3], &[4, 3]),
            (&[4, 1], &[4, 9]),
            (&[2, 1, 5], &[2, 3, 5]),
            (&[1, 4, 1, 1], &[2, 4, 17, 33]),
            (&[1, 4, 7, 1], &[3, 4, 7, 13]),
            (&[5, 1, 1], &[5, 3, 129]),
            (&[2, 3], &[1, 2, 3]),
            (&[1, 1, 1], &[2, 1, 1]),
            (&[8, 8, 1], &[4, 8, 8, 31]),
            (&[1, 2, 40, 1], &[7, 2, 40, 1025]),
            (&[1, 3, 1, 1], &[1, 3, 300, 300]),
            (&[17, 1], &[17, 1]),
            (&[2, 2], &[2, 2, 2, 2]),
        ];
        for &(xf, f) in casos {
            let nx: usize = xf.iter().product();
            let x = Tensor::desde_f32(xf, &datos(nx)).unwrap();
            let sh = Tensor::desde_i64(&[f.len()], f).unwrap();
            let ins = [Some(&x), Some(&sh)];
            let (a, b) = (rap.ejecutar(&ins).unwrap(), refe.ejecutar(&ins).unwrap());
            assert_eq!(a[0].forma(), b[0].forma(), "{xf:?} -> {f:?}");
            assert_eq!(bits(&a[0]), bits(&b[0]), "{xf:?} -> {f:?}");
        }
    }

    #[test]
    fn expand_con_entradas_raras_cae_a_la_referencia() {
        let n = nodo("Expand");
        let rap = ExpandRapido { fb: Registro::referencia().crear(&n).unwrap() };
        let refe = Registro::referencia().crear(&n).unwrap();
        let x = Tensor::desde_f32(&[2, 3], &datos(6)).unwrap();
        for f in [vec![0i64, 3], vec![4, 3], vec![5], vec![-1, 3], vec![2, 0, 3]] {
            let sh = Tensor::desde_i64(&[f.len()], &f).unwrap();
            let ins = [Some(&x), Some(&sh)];
            match (rap.ejecutar(&ins), refe.ejecutar(&ins)) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a[0].forma(), b[0].forma());
                    assert_eq!(bits(&a[0]), bits(&b[0]));
                }
                (Err(_), Err(_)) => {}
                _ => panic!("distinto resultado para {f:?}"),
            }
        }
        let xi = Tensor::desde_i64(&[2], &[4, 5]).unwrap();
        let sh = Tensor::desde_i64(&[2], &[3, 2]).unwrap();
        let ins = [Some(&xi), Some(&sh)];
        assert_eq!(rap.ejecutar(&ins).unwrap()[0].i64s(), refe.ejecutar(&ins).unwrap()[0].i64s());
    }

    #[test]
    fn abs_da_los_mismos_bits_que_la_referencia() {
        let n = nodo("Abs");
        let rap = AbsRapido { fb: Registro::referencia().crear(&n).unwrap() };
        let refe = Registro::referencia().crear(&n).unwrap();
        for len in [0usize, 1, 2, 7, 15, 16, 17, 31, 33, 1000, 16383, 16384, 16385, 70001] {
            let x = Tensor::desde_f32(&[len], &datos(len)).unwrap();
            let ins = [Some(&x)];
            let (a, b) = (rap.ejecutar(&ins).unwrap(), refe.ejecutar(&ins).unwrap());
            assert_eq!(bits(&a[0]), bits(&b[0]), "len {len}");
        }
        let xi = Tensor::desde_i64(&[3], &[-4, 0, 5]).unwrap();
        assert_eq!(rap.ejecutar(&[Some(&xi)]).unwrap()[0].i64s(), &[4, 0, 5]);
    }
}
