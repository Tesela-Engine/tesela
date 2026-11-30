//! Operaciones de la ruta rápida que la referencia resolvía con tablas de índices por elemento (Swin2SR):
//! ReduceSum del último eje, Equal y Where con transmisión. Cada una conserva la referencia como respaldo para lo que no cubre.
use nucleo::{DType, Layout, Resultado, Tensor};
use ops_ref::{Operacion, Registro, forma_broadcast};

fn ref_op(n: &ir::Nodo) -> Resultado<Box<dyn Operacion>> {
    Registro::referencia().crear(n)
}

/// Instala ReduceSum, Equal y Where rápidos.
pub fn ampliar(r: &mut Registro) {
    r.reemplazar("", "LSTM", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "LSTM" => {
            let simple = og.cadenas("activations").is_none_or(|a| a.is_empty()) && og.real("clip").is_none() && og.entero("input_forget").unwrap_or(0) == 0;
            let hid = og.entero("hidden_size").and_then(|h| usize::try_from(h).ok());
            match (simple, hid) {
                (true, Some(hid)) => Ok(Box::new(LstmRapida {
                    hid,
                    dir: og.cadena("direction").unwrap_or("forward").to_string(),
                    layout1: og.entero("layout").unwrap_or(0) != 0,
                    n_salidas: n.salidas.len().max(1),
                    fb: ref_op(n)?,
                })),
                _ => ref_op(n),
            }
        }
        _ => ref_op(n),
    });
    r.reemplazar("", "ReduceSum", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "ReduceSum" => Ok(Box::new(ReduceSumRapida {
            mantener: og.entero("keepdims").unwrap_or(1) != 0,
            ejes_atrib: og.enteros("axes").map(|v| v.to_vec()),
            desde_entrada: n.opset >= 13,
            fb: ref_op(n)?,
        })),
        _ => ref_op(n),
    });
    // estas dos pisaban a `mascaras::{EqualRapido, WhereRapido}`, que nunca corrían; ahora van primero (mismas
    // formas o un escalar, repartidas en hilos) y estas quedan de respaldo para la difusión general.
    r.reemplazar("", "Equal", |n| Ok(Box::new(crate::mascaras::EqualRapido { fb: Box::new(Equal { fb: ref_op(n)? }) })));
    r.reemplazar("", "Where", |n| Ok(Box::new(crate::mascaras::WhereRapido { fb: Box::new(Donde { fb: ref_op(n)? }) })));
}

/// Suma de una fila: bloques de 256 con 16 acumuladores f32 y los bloques se juntan en f64 (como la media de `media`).
pub(crate) fn suma_fila(p: &[f32]) -> f32 {
    let mut total = 0f64;
    for bloque in p.chunks(256) {
        let mut acc = [0f32; 16];
        let mut trozos = bloque.chunks_exact(16);
        for t in &mut trozos {
            for (a, &v) in acc.iter_mut().zip(t) {
                *a += v;
            }
        }
        let mut s: f32 = acc.iter().sum();
        for &v in trozos.remainder() {
            s += v;
        }
        total += s as f64;
    }
    total as f32
}

struct ReduceSumRapida {
    mantener: bool,
    ejes_atrib: Option<Vec<i64>>,
    desde_entrada: bool,
    fb: Box<dyn Operacion>,
}

impl Operacion for ReduceSumRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = e.first().copied().flatten() else { return self.fb.ejecutar(e) };
        let rango = x.rango();
        if x.dtype() != DType::F32 || rango == 0 || x.len() == 0 || x.layout() != Layout::Nchw {
            return self.fb.ejecutar(e);
        }
        let ejes: Option<Vec<i64>> = if self.desde_entrada {
            match e.get(1).copied().flatten() {
                Some(t) => match t.exigir_i64() {
                    Ok(v) => Some(v.to_vec()),
                    Err(_) => return self.fb.ejecutar(e),
                },
                None => None,
            }
        } else {
            self.ejes_atrib.clone()
        };
        // Solo el último eje; sin ejes (reducción total o noop) y cualquier otro caso van a la referencia.
        let Some(mut v) = ejes else { return self.fb.ejecutar(e) };
        v.iter_mut().for_each(|a| {
            if *a < 0 {
                *a += rango as i64
            }
        });
        v.sort_unstable();
        v.dedup();
        if v != [rango as i64 - 1] {
            return self.fb.ejecutar(e);
        }
        let f = x.forma();
        let largo = f[rango - 1];
        let mut forma = f.to_vec();
        if self.mantener {
            forma[rango - 1] = 1;
        } else {
            forma.pop();
        }
        let filas = x.len() / largo;
        let mut out = Tensor::sin_iniciar_f32(&[filas])?;
        // filas independientes; mismo valor por fila que en serie. En hilos desde ~32 K elementos.
        let por = crate::rapidas::trozo_elementos(x.len()) / largo.max(1);
        let por = por.max(1);
        let trabajos: Vec<(&mut [f32], &[f32])> = out.f32s_mut().chunks_mut(por).zip(x.f32s().chunks(por * largo)).collect();
        crate::rapidas::repartir(trabajos, |(os, xs)| {
            for (o, fila) in os.iter_mut().zip(xs.chunks_exact(largo)) {
                *o = suma_fila(fila);
            }
        });
        Ok(vec![out.con_forma(&forma)?])
    }
}

/// Recorre la forma de salida por filas (el último eje en el bucle interno) con los desplazamientos de cada entrada
/// (paso 0 en los ejes transmitidos). `f(desplazamientos, largo, pasos del eje interno)`.
pub(crate) fn por_filas<const N: usize>(forma: &[usize], formas: [&[usize]; N], mut f: impl FnMut([usize; N], usize, [usize; N])) {
    let r = forma.len();
    if r == 0 {
        f([0; N], 1, [0; N]);
        return;
    }
    if forma.contains(&0) {
        return;
    }
    let mut pasos: Vec<[usize; N]> = vec![[0; N]; r];
    for (i, fs) in formas.iter().enumerate() {
        let mut acum = 1usize;
        for d in (0..fs.len()).rev() {
            let eje = d + r - fs.len();
            pasos[eje][i] = if fs[d] == 1 { 0 } else { acum };
            acum *= fs[d];
        }
    }
    let largo = forma[r - 1];
    let interno = pasos[r - 1];
    let mut idx = vec![0usize; r - 1];
    let mut off = [0usize; N];
    loop {
        f(off, largo, interno);
        let mut d = r - 1;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            for i in 0..N {
                off[i] += pasos[d][i];
            }
            if idx[d] < forma[d] {
                break;
            }
            for i in 0..N {
                off[i] -= pasos[d][i] * forma[d];
            }
            idx[d] = 0;
        }
    }
}

struct Equal {
    fb: Box<dyn Operacion>,
}

fn comparar<T: Copy + PartialEq>(a: &[T], b: &[T], forma: &[usize], fa: &[usize], fbb: &[usize], o: &mut [i64]) {
    let mut pos = 0usize;
    por_filas(forma, [fa, fbb], |off, largo, st| {
        let dst = &mut o[pos..pos + largo];
        match (st[0], st[1]) {
            (1, 1) => {
                for ((d, x), y) in dst.iter_mut().zip(&a[off[0]..off[0] + largo]).zip(&b[off[1]..off[1] + largo]) {
                    *d = (x == y) as i64;
                }
            }
            (1, 0) => {
                let y = b[off[1]];
                for (d, x) in dst.iter_mut().zip(&a[off[0]..off[0] + largo]) {
                    *d = (*x == y) as i64;
                }
            }
            (0, 1) => {
                let x = a[off[0]];
                for (d, y) in dst.iter_mut().zip(&b[off[1]..off[1] + largo]) {
                    *d = (x == *y) as i64;
                }
            }
            (sa, sb) => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = (a[off[0] + i * sa] == b[off[1] + i * sb]) as i64;
                }
            }
        }
        pos += largo;
    });
}

impl Operacion for Equal {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(a), Some(b)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else { return self.fb.ejecutar(e) };
        if a.dtype() != b.dtype() || !matches!(a.dtype(), DType::F32 | DType::I64) || a.len() == 0 || b.len() == 0 || a.layout() != Layout::Nchw || b.layout() != Layout::Nchw {
            return self.fb.ejecutar(e);
        }
        let Ok(forma) = forma_broadcast(a.forma(), b.forma()) else { return self.fb.ejecutar(e) };
        let mut out = Tensor::ceros_i64(&forma)?;
        match a.dtype() {
            DType::F32 => comparar(a.f32s(), b.f32s(), &forma, a.forma(), b.forma(), out.i64s_mut()),
            _ => comparar(a.i64s(), b.i64s(), &forma, a.forma(), b.forma(), out.i64s_mut()),
        }
        Ok(vec![out])
    }
}

struct Donde {
    fb: Box<dyn Operacion>,
}

fn elegir<T: Copy>(c: &[i64], x: &[T], y: &[T], forma: &[usize], fs: [&[usize]; 3], o: &mut [T]) {
    let mut pos = 0usize;
    por_filas(forma, fs, |off, largo, st| {
        let dst = &mut o[pos..pos + largo];
        if st == [1, 1, 1] {
            let (cs, xs, ys) = (&c[off[0]..off[0] + largo], &x[off[1]..off[1] + largo], &y[off[2]..off[2] + largo]);
            for (((d, &k), &p), &q) in dst.iter_mut().zip(cs).zip(xs).zip(ys) {
                *d = if k != 0 { p } else { q };
            }
        } else {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = if c[off[0] + i * st[0]] != 0 { x[off[1] + i * st[1]] } else { y[off[2] + i * st[2]] };
            }
        }
        pos += largo;
    });
}

impl Operacion for Donde {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(c), Some(x), Some(y)) = (e.first().copied().flatten(), e.get(1).copied().flatten(), e.get(2).copied().flatten()) else {
            return self.fb.ejecutar(e);
        };
        if c.dtype() != DType::I64 || x.dtype() != y.dtype() || !matches!(x.dtype(), DType::F32 | DType::I64) || x.len() == 0 || y.len() == 0 || c.len() == 0 {
            return self.fb.ejecutar(e);
        }
        if [c, x, y].iter().any(|t| t.layout() != Layout::Nchw) {
            return self.fb.ejecutar(e);
        }
        let Ok(forma) = forma_broadcast(c.forma(), x.forma()).and_then(|f| forma_broadcast(&f, y.forma())) else { return self.fb.ejecutar(e) };
        let fs = [c.forma(), x.forma(), y.forma()];
        match x.dtype() {
            DType::F32 => {
                let mut out = Tensor::sin_iniciar_f32(&forma)?;
                elegir(c.i64s(), x.f32s(), y.f32s(), &forma, fs, out.f32s_mut());
                Ok(vec![out])
            }
            _ => {
                let mut out = Tensor::ceros_i64(&forma)?;
                elegir(c.i64s(), x.i64s(), y.i64s(), &forma, fs, out.i64s_mut());
                Ok(vec![out])
            }
        }
    }
}

/// LSTM de ONNX (activaciones por defecto) con el producto de las compuertas en f64 de ocho cadenas independientes por
/// fila (vectorizable) en lugar de una suma secuencial: difiere de la referencia solo en el orden de la suma f64 (~1e-16
/// relativo antes de redondear a f32). Sin `sequence_lens`, sin mirillas, solo f32; lo demás va a la referencia.
struct LstmRapida {
    hid: usize,
    dir: String,
    layout1: bool,
    n_salidas: usize,
    fb: Box<dyn Operacion>,
}

/// Producto punto de `w` (f32) con `x` (f64) acumulando en f64 con ocho cadenas independientes.
fn punto_f64(w: &[f32], x: &[f64], acc: &mut [f64; 8]) {
    let (cw, cx) = (w.chunks_exact(8), x.chunks_exact(8));
    let (rw, rx) = (cw.remainder(), cx.remainder());
    for (a, b) in cw.zip(cx) {
        for j in 0..8 {
            acc[j] += a[j] as f64 * b[j];
        }
    }
    for (a, b) in rw.iter().zip(rx) {
        acc[0] += *a as f64 * *b;
    }
}

fn sigmoide(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Operacion for LstmRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let get = |i: usize| e.get(i).copied().flatten();
        let (Some(x), Some(w), Some(r)) = (get(0), get(1), get(2)) else { return self.fb.ejecutar(e) };
        let hid = self.hid;
        let dirs = if self.dir == "bidirectional" { 2 } else { 1 };
        let todo_f32 = [Some(x), Some(w), Some(r), get(3), get(5), get(6)].iter().flatten().all(|t| t.dtype() == DType::F32);
        if !todo_f32 || get(4).is_some() || get(7).is_some() || x.rango() != 3 || w.rango() != 3 || r.rango() != 3 {
            return self.fb.ejecutar(e);
        }
        let (seq, lote, ent) = if !self.layout1 { (x.forma()[0], x.forma()[1], x.forma()[2]) } else { (x.forma()[1], x.forma()[0], x.forma()[2]) };
        if hid == 0 || w.forma() != [dirs, 4 * hid, ent] || r.forma() != [dirs, 4 * hid, hid] {
            return self.fb.ejecutar(e);
        }
        let (xs, ws, rs) = (x.f32s(), w.f32s(), r.f32s());
        let sesgo = get(3).map(|t| t.f32s());
        if sesgo.is_some_and(|b| b.len() != dirs * 8 * hid) {
            return self.fb.ejecutar(e);
        }
        let estado = |i: usize| -> Option<Option<&[f32]>> {
            match get(i) {
                None => Some(None),
                Some(t) if t.len() == dirs * lote * hid => Some(Some(t.f32s())),
                _ => None,
            }
        };
        let (Some(h0), Some(c0)) = (estado(5), estado(6)) else { return self.fb.ejecutar(e) };
        // como la referencia, la salida se comprueba antes de reservarla (`seq` sale de la entrada y `hid` de R); y lo
        // desmesurado, si hay plazo, va a la referencia, que lo mira en cada paso (aquí no hay puntos de control)
        nucleo::comprobar_forma(&[seq, dirs, lote, hid])?;
        if (seq * dirs * lote).saturating_mul(4 * hid).saturating_mul(ent + hid) > 1 << 34 && nucleo::presupuesto::vigilado() {
            return self.fb.ejecutar(e);
        }
        let mut y = vec![0.0f32; seq * dirs * lote * hid];
        let mut hf = vec![0.0f32; dirs * lote * hid];
        let mut cf = vec![0.0f32; dirs * lote * hid];
        let mut g4 = vec![0.0f64; 4 * hid];
        let mut xt64 = vec![0.0f64; ent];
        for d in 0..dirs {
            let atras = self.dir == "reverse" || (self.dir == "bidirectional" && d == 1);
            let wd = &ws[d * 4 * hid * ent..][..4 * hid * ent];
            let rd = &rs[d * 4 * hid * hid..][..4 * hid * hid];
            for b in 0..lote {
                let mut h: Vec<f64> = (0..hid).map(|j| h0.map_or(0.0, |s| s[(d * lote + b) * hid + j] as f64)).collect();
                let mut cel: Vec<f64> = (0..hid).map(|j| c0.map_or(0.0, |s| s[(d * lote + b) * hid + j] as f64)).collect();
                for paso in 0..seq {
                    let t = if atras { seq - 1 - paso } else { paso };
                    let xt = if !self.layout1 { &xs[(t * lote + b) * ent..][..ent] } else { &xs[(b * seq + t) * ent..][..ent] };
                    for (o, &v) in xt64.iter_mut().zip(xt) {
                        *o = v as f64;
                    }
                    for k in 0..4 * hid {
                        let mut acc = [0.0f64; 8];
                        punto_f64(&wd[k * ent..][..ent], &xt64, &mut acc);
                        punto_f64(&rd[k * hid..][..hid], &h, &mut acc);
                        let mut a = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
                        if let Some(bs) = sesgo {
                            a += bs[d * 8 * hid + k] as f64 + bs[d * 8 * hid + 4 * hid + k] as f64;
                        }
                        g4[k] = a;
                    }
                    for j in 0..hid {
                        let i_ = sigmoide(g4[j]);
                        let f_ = sigmoide(g4[2 * hid + j]);
                        let c_ = g4[3 * hid + j].tanh();
                        cel[j] = f_ * cel[j] + i_ * c_;
                        let o_ = sigmoide(g4[hid + j]);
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
        if !self.layout1 {
            sal.push(Tensor::desde_f32(&[seq, dirs, lote, hid], &y)?);
            sal.push(Tensor::desde_f32(&[dirs, lote, hid], &hf)?);
            sal.push(Tensor::desde_f32(&[dirs, lote, hid], &cf)?);
        } else {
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
        sal.truncate(self.n_salidas);
        Ok(sal)
    }
}
