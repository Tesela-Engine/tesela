//! `AtencionTeselas`: `MatMul(Q, Kᵀ) → escala → Softmax(-1) → MatMul(·, V)` en un solo nodo que calcula la
//! salida por tramos de filas, sin materializar la matriz de atención (los kernels y el Softmax son los de la ruta de tres
//! etapas, así que la salida es idéntica bit a bit). Si las formas, el tamaño o la ISA no encajan, corre la secuencia
//! original de nodos.
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::{Operacion, forma_broadcast};

use crate::elemental::Secuencia;
use crate::rapidas::{PasoEpi, Vistas, aplicar_pasos, es_permutacion, hilos};

/// Bytes mínimos de la matriz de atención entera desde los que conviene la tesela (con menos, `S` cabe en la caché y la
/// ruta de tres etapas rinde igual o mejor).
const MIN_BYTES_S: usize = 16 << 20;

/// Hilos mínimos de la ruta por teselas. En f32 con menos de 4 pierde. En bf16 gana también con 1 (perfil
/// por nodo, 5 vueltas, S >= 16 MB: depth_anything_small 1 h 409 -> 308 ms, whisper_tiny_enc 1 h 120 -> 83 ms). Con filas
/// pequeñas (S < 16 MB) bajar MIN_BYTES_S no gana ni a 1 h ni a 8 h (/E3: deit, minilm, t5, detr, 64 KB a 16 MB).
const MIN_HILOS_F32: usize = 4;
const MIN_HILOS_BF16: usize = 1;

pub(crate) struct AtencionTeselas {
    /// Escalas (y demás pasos por escalar) entre `Q·Kᵀ` y el Softmax.
    pub pasos: Vec<PasoEpi>,
    /// Permutaciones de Q (`a`), de Kᵀ (`b`) y de la salida (`c`).
    pub vistas: Vistas,
    /// Permutación de V.
    pub perm_v: Option<Vec<usize>>,
    /// Eje del Softmax: -1, o el índice absoluto (cuando el rango no se conocía al fundir).
    pub eje: i64,
    /// Reshape entre el Softmax y el MatMul de V (forma destino = entradas 3..): transparentes si el último da `S`.
    pub n_reshapes: usize,
    pub resp: Secuencia,
    /// los dos GEMM en bf16 (solo con `Precision::Bf16` y AVX-512 BF16; si no cabe el empaque, cae a f32).
    pub bf16: bool,
}

/// `TESELA_ATENCION_BF16`: `1` activa y `0` apaga la atención por teselas en bf16 dentro del modo bf16.
pub(crate) fn atencion_bf16_activa() -> bool {
    match entorno::var("ATENCION_BF16").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => POR_OMISION_BF16,
    }
}

/// Valor sin variable (se fija con la medición de exactitud y velocidad).
const POR_OMISION_BF16: bool = true;

/// Forma y pasos lógicos de `t` leído como `trasponer(t, perm)`.
fn vista(t: &Tensor, p: &Option<Vec<usize>>) -> Option<(Vec<usize>, Vec<usize>)> {
    let st = nucleo::strides_contiguos(t.forma());
    match p {
        Some(p) if es_permutacion(p, t.rango()) => Some((p.iter().map(|&i| t.forma()[i]).collect(), p.iter().map(|&i| st[i]).collect())),
        Some(_) => None,
        None => Some((t.forma().to_vec(), st)),
    }
}

/// Desplazamientos `(q, k, v, salida)` de cada elemento del lote (orden C de la forma de lote).
fn lote_offsets4(lote: &[usize], sq: &[usize], sk: &[usize], sv: &[usize], so: &[usize]) -> Option<Vec<(usize, usize, usize, usize)>> {
    let n = lote.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if n > 1024 {
        return None;
    }
    let r = lote.len();
    let mut out = Vec::new();
    out.try_reserve_exact(n).ok()?;
    let mut idx = vec![0usize; r];
    let mut o = [0usize; 4];
    for _ in 0..n {
        out.push((o[0], o[1], o[2], o[3]));
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            for (x, s) in o.iter_mut().zip([sq, sk, sv, so]) {
                *x += s[d];
            }
            if idx[d] < lote[d] {
                break;
            }
            for (x, s) in o.iter_mut().zip([sq, sk, sv, so]) {
                *x -= s[d] * lote[d];
            }
            idx[d] = 0;
        }
    }
    Some(out)
}

impl AtencionTeselas {
    /// `None` = no encaja (formas, tipos, tamaño o ISA): el llamador corre la secuencia original.
    fn por_teselas(&self, e: &[Option<&Tensor>]) -> Option<Resultado<Vec<Tensor>>> {
        let (q, k, v) = (e.first().copied().flatten()?, e.get(1).copied().flatten()?, e.get(2).copied().flatten()?);
        if e.len() != 3 + self.n_reshapes || [q, k, v].iter().any(|t| t.dtype() != DType::F32) || rutinas::isa() == rutinas::Isa::Escalar || hilos() < if self.bf16 { MIN_HILOS_BF16 } else { MIN_HILOS_F32 } {
            return None;
        }
        let ((fq, sq), (fk, sk), (fv, sv)) = (vista(q, &self.vistas.a)?, vista(k, &self.vistas.b)?, vista(v, &self.perm_v)?);
        let (rq, rk, rv) = (fq.len(), fk.len(), fv.len());
        if rq < 2 || rk < 2 || rv < 2 {
            return None;
        }
        let (m, dh) = (fq[rq - 2], fq[rq - 1]);
        let (dh2, n) = (fk[rk - 2], fk[rk - 1]);
        let (n2, dv) = (fv[rv - 2], fv[rv - 1]);
        if dh != dh2 || n != n2 || m == 0 || dh < 2 || n < crate::rapidas::UMBRAL_SOFTMAX_LIBRE || dv < 2 {
            return None;
        }
        // Q: k contiguo. Kᵀ: la cabeza contigua (K sin trasponer). V: columnas contiguas.
        if sq[rq - 1] != 1 || sk[rk - 2] != 1 || sv[rv - 1] != 1 {
            return None;
        }
        let (ldq, ldk, ldv) = (if m == 1 { dh } else { sq[rq - 2] }, sk[rk - 1], sv[rv - 2]);
        let filas = rutinas::atencion::filas_tesela(n)?;
        let lote = forma_broadcast(&fq[..rq - 2], &fk[..rk - 2]).ok()?;
        // V no puede ensanchar el lote (S tiene el lote de Q·Kᵀ).
        if forma_broadcast(&lote, &fv[..rv - 2]).ok()? != lote {
            return None;
        }
        let rl = lote.len();
        if self.n_reshapes > 0 {
            // La forma destino del último Reshape debe ser la de S: lote + [m, n] (sin 0 ni -1).
            let f = e.get(2 + self.n_reshapes).copied().flatten()?;
            let esperada: Vec<i64> = lote.iter().copied().chain([m, n]).map(|d| i64::try_from(d).ok()).collect::<Option<_>>()?;
            if f.dtype() != DType::I64 || f.i64s() != esperada.as_slice() {
                return None;
            }
        }
        if self.eje != -1 && self.eje != rl as i64 + 1 {
            return None;
        }
        let est = |l: &[usize], s: &[usize]| -> Vec<usize> {
            (0..rl).map(|i| if i + l.len() < rl { 0 } else { let j = i + l.len() - rl; if l[j] == 1 { 0 } else { s[j] } }).collect()
        };
        let (slq, slk, slv) = (est(&fq[..rq - 2], &sq[..rq - 2]), est(&fk[..rk - 2], &sk[..rk - 2]), est(&fv[..rv - 2], &sv[..rv - 2]));
        let n_lote = lote.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
        if n_lote.checked_mul(m)?.checked_mul(n)?.checked_mul(4)? < MIN_BYTES_S {
            return None;
        }
        // Salida lógica = lote + [m, dv]; su disposición real viene de la permutación de salida.
        let mut c_log = lote.clone();
        c_log.push(m);
        c_log.push(dv);
        let (forma_sal, sc) = match &self.vistas.c {
            Some(p) if es_permutacion(p, c_log.len()) => {
                let fs: Vec<usize> = p.iter().map(|&i| c_log[i]).collect();
                let st = nucleo::strides_contiguos(&fs);
                let mut sc = vec![0usize; c_log.len()];
                for (i, &pi) in p.iter().enumerate() {
                    sc[pi] = st[i];
                }
                (fs, sc)
            }
            Some(_) => return None,
            None => (c_log.clone(), nucleo::strides_contiguos(&c_log)),
        };
        let rc = c_log.len();
        if sc[rc - 1] != 1 {
            return None;
        }
        let ldo = if m == 1 { dv } else { sc[rc - 2] };
        let total = match nucleo::comprobar_forma(&forma_sal) {
            Ok(t) => t,
            Err(e) => return Some(Err(e)),
        };
        let offs = lote_offsets4(&lote, &slq, &slk, &slv, &sc[..rl])?;
        // Plazo y cancelación: el corte lo miran las tareas; antes de empezar, si ni a pico de todos los núcleos cabe, se corta.
        let mac = crate::rapidas::mac(n_lote, m, n, dh).saturating_add(crate::rapidas::mac(n_lote, m, dv, n));
        if let Err(e) = nucleo::presupuesto::comprobar().and_then(|_| crate::plazo::alcanza(mac)) {
            return Some(Err(e));
        }
        let (bandera, plazo) = if crate::plazo::partir(mac) { nucleo::presupuesto::corte() } else { (None, None) };
        let corte = (bandera.is_some() || plazo.is_some()).then(|| rutinas::Corte { bandera: bandera.as_deref(), plazo });
        let mut out = match Tensor::sin_iniciar_f32(&[total]) {
            Ok(o) => o,
            Err(e) => return Some(Err(e)),
        };
        let epi = |_f: usize, col0: usize, d: &mut [f32]| aplicar_pasos(&self.pasos, &[], col0, d);
        let g = rutinas::atencion::GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo };
        // el temporal del empaque compartido cuenta en el presupuesto antes de reservarse; si no cabe, cada
        // tesela empaqueta lo suyo (ruta anterior) en vez de fallar.
        let bf16_listo = if self.bf16 && rutinas::atencion_bf16_disponible() {
            rutinas::atencion::bytes_empaque_bf16(g, &offs, filas)
                .filter(|&b| b <= rutinas::atencion::MAX_EMPAQUE)
                .and_then(|b| nucleo::presupuesto::cargar_bufer(b as u64).ok().map(|f| (b, f)))
        } else {
            None
        };
        let usa16 = bf16_listo.is_some();
        if !usa16 && hilos() < MIN_HILOS_F32 {
            return None;
        }
        let (tope_emp, _ficha) = match bf16_listo {
            Some((b, f)) => (b, Some((b as u64, f))),
            None => match rutinas::atencion::bytes_empaque(g, &offs, filas).filter(|&b| b <= rutinas::atencion::MAX_EMPAQUE) {
                Some(b) => match nucleo::presupuesto::cargar_bufer(b as u64) {
                    Ok(f) => (b, Some((b as u64, f))),
                    Err(_) => (0, None),
                },
                None => (0, None),
            },
        };
        // Sin empaque compartido cada tesela empaqueta lo suyo: un panel del GEMM por hilo (el mayor de K y V), que cuenta
        // antes de reservarse; si no cabe, esta ruta no sirve y cae a la secuencia original, que da su propio error.
        let _panel = if tope_emp == 0 {
            let (t, h) = (filas.min(m), hilos());
            let por_hilo = rutinas::bytes_panel_gemm(t, n, dh, 1, 1).max(rutinas::bytes_panel_gemm(t, dv, n, 1, 1));
            match crate::rapidas::contar_bufer(por_hilo.saturating_mul(h.min(n_lote.saturating_mul(m.div_ceil(filas)).max(1)))) {
                Ok(p) => Some(p),
                Err(_) => return None,
            }
        } else {
            None
        };
        // Ruta bf16: Q y P en bf16 son por hilo y crecen con dh y n (t·ancho(dh)·2 y t·ancho(n)·2); cuentan igual que el panel.
        let _bf16_hilo = if usa16 {
            let (t, h) = (filas.min(m), hilos());
            let por_hilo = t.saturating_mul(rutinas::ancho_a_bf16(dh).saturating_add(rutinas::ancho_a_bf16(n))).saturating_mul(2);
            match crate::rapidas::contar_bufer(por_hilo.saturating_mul(h.min(n_lote.saturating_mul(m.div_ceil(filas)).max(1)))) {
                Ok(p) => Some(p),
                Err(_) => return None,
            }
        } else {
            None
        };
        let epi_o: Option<rutinas::Epilogo> = if self.pasos.is_empty() { None } else { Some(&epi) };
        let r = if usa16 {
            rutinas::atencion::atencion_teselas_tope_bf16(g, &offs, q.f32s(), k.f32s(), v.f32s(), out.f32s_mut(), filas, hilos(), epi_o, corte.as_ref(), tope_emp)
        } else {
            rutinas::atencion::atencion_teselas_tope(g, &offs, q.f32s(), k.f32s(), v.f32s(), out.f32s_mut(), filas, hilos(), epi_o, corte.as_ref(), tope_emp)
        };
        if let Some((b, f)) = _ficha {
            nucleo::presupuesto::devolver_bufer(b, f);
        }
        match r {
            Ok(()) => {}
            Err(rutinas::ErrorRutinas::Cortado) => {
                return Some(match nucleo::presupuesto::comprobar() {
                    Err(e) => Err(e),
                    Ok(()) => Err(ErrorMotor::Ejecucion("AtencionTeselas: cortada".into())),
                });
            }
            Err(rutinas::ErrorRutinas::SinMemoria(s)) => return Some(Err(ErrorMotor::Ejecucion(s.to_string()))),
            // Rechazo previo a escribir: la secuencia original.
            Err(_) => return None,
        }
        Some(out.con_forma(&forma_sal).map(|t| vec![t]))
    }
}

impl AtencionTeselas {
    /// FLOPs útiles de la atención: `2·m·n·dh` del producto `Q·Kᵀ` y `2·m·n·dv` del de `V`, por elemento del lote (el Softmax y
    /// la escala no cuentan).
    fn flops(&self, e: &[Option<&Tensor>]) -> Option<f64> {
        let (q, k, v) = (e.first().copied().flatten()?, e.get(1).copied().flatten()?, e.get(2).copied().flatten()?);
        let ((fq, _), (fk, _), (fv, _)) = (vista(q, &self.vistas.a)?, vista(k, &self.vistas.b)?, vista(v, &self.perm_v)?);
        let (rq, rk, rv) = (fq.len(), fk.len(), fv.len());
        if rq < 2 || rk < 2 || rv < 2 {
            return None;
        }
        let (m, dh, n, dv) = (fq[rq - 2], fq[rq - 1], fk[rk - 1], fv[rv - 1]);
        let lote = forma_broadcast(&fq[..rq - 2], &fk[..rk - 2]).ok()?.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
        Some(2.0 * lote as f64 * m as f64 * n as f64 * (dh + dv) as f64)
    }
}

impl Operacion for AtencionTeselas {
    fn flops_utiles(&self, e: &[Option<&Tensor>], _salidas: &[Tensor]) -> Option<f64> {
        self.flops(e)
    }

    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ErrorMotor::Ejecucion("AtencionTeselas: las formas se infirieron antes de fundir".into()))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        match self.por_teselas(e) {
            Some(r) => r,
            None => self.resp.ejecutar(e),
        }
    }
}
