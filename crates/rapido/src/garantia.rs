//! Modo `Bf16Garantizada` del rec (opt-in): corre la línea en bf16 y la REPITE en f32 solo si la salida en bf16
//! cae en una zona de riesgo. Las líneas aceptadas conservan el texto y las decisiones por confianza que daría f32 (medido,
//! precisión con garantía); no son bit a bit iguales a f32 (el argmax de algún paso puede cambiar sin que cambie
//! el texto). La garantía es empírica: τ y δ salen del ajuste en las 3200 líneas y se validaron congelados.
use crate::plan::{Plan, Trabajador};
use crate::compilador::compilar_con;
use nucleo::Resultado;
use rutinas::Precision;

/// Umbrales de la regla. `tau`: margen mínimo p1 − p2 de bf16 en TODOS los pasos. `delta`: distancia mínima de la confianza
/// de línea a los umbrales de decisión de Legere (0.5 «dudosa», 0.85 «baja»).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Umbrales {
    pub tau: f32,
    pub delta: f32,
    pub umbrales_conf: [f32; 2],
}

impl Default for Umbrales {
    /// Congelados en el ajuste.
    fn default() -> Umbrales {
        Umbrales { tau: 0.10, delta: 0.10, umbrales_conf: [0.5, 0.85] }
    }
}

/// De dónde salió el resultado de una línea.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origen {
    Bf16,
    RepetidaF32,
}

/// ¿Hay que repetir en f32? `y` = probabilidades bf16 `[t][v]`.
pub fn en_riesgo(y: &[f32], v: usize, u: &Umbrales) -> bool {
    if v == 0 {
        return true;
    }
    let (mut previo, mut suma, mut n) = (0usize, 0.0f64, 0usize);
    for paso in y.chunks_exact(v) {
        let (mut im, mut p1, mut p2) = (0usize, f32::MIN, f32::MIN);
        for (i, &p) in paso.iter().enumerate() {
            if p > p1 {
                p2 = p1;
                p1 = p;
                im = i;
            } else if p > p2 {
                p2 = p;
            }
        }
        if !(p1 - p2 >= u.tau) {
            return true; // incluye NaN
        }
        if im != previo && im != 0 {
            suma += p1 as f64;
            n += 1;
        }
        previo = im;
    }
    if n == 0 {
        return false; // sin texto: la confianza es 0 y la línea es dudosa en f32 y en bf16
    }
    let conf = (suma / n as f64) as f32;
    u.umbrales_conf.iter().any(|t| !((conf - t).abs() >= u.delta))
}

/// Dos planes (f32 y bf16) de un mismo modelo.
pub struct PlanGarantizado {
    pub f32: Plan,
    pub bf16: Plan,
    pub umbrales: Umbrales,
}

pub struct TrabajadorG {
    t32: Trabajador,
    tbf: Trabajador,
}

impl PlanGarantizado {
    pub fn compilar(bytes: &[u8], umbrales: Umbrales) -> Resultado<PlanGarantizado> {
        Ok(PlanGarantizado { f32: compilar_con(bytes, Precision::F32)?, bf16: compilar_con(bytes, Precision::Bf16)?, umbrales })
    }

    pub fn trabajador(&self) -> TrabajadorG {
        TrabajadorG { t32: Trabajador::nuevo(&self.f32), tbf: Trabajador::nuevo(&self.bf16) }
    }

    pub fn clases(&self) -> usize {
        self.f32.clases()
    }

    /// Corre la línea; devuelve las probabilidades y si salieron de bf16 o de la repetición en f32.
    pub fn correr<'a>(&self, tr: &'a mut TrabajadorG, x: &[f32], w: usize) -> Resultado<(&'a [f32], Origen)> {
        let TrabajadorG { t32, tbf } = tr;
        let y = self.bf16.correr(tbf, x, w)?;
        if !en_riesgo(y, self.f32.clases(), &self.umbrales) {
            return Ok((y, Origen::Bf16));
        }
        Ok((self.f32.correr(t32, x, w)?, Origen::RepetidaF32))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn paso(v: usize, i: usize, p: f32) -> Vec<f32> {
        let mut s = vec![(1.0 - p) / (v - 1) as f32; v];
        s[i] = p;
        s
    }

    #[test]
    fn margen_pequeno_repite() {
        let v = 5;
        let mut y = paso(v, 0, 0.99);
        y.extend(paso(v, 2, 0.55)); // margen 0.55 - 0.1125 = 0.44: seguro
        assert!(!en_riesgo(&y, v, &Umbrales { tau: 0.1, delta: 0.0, umbrales_conf: [0.5, 0.85] }));
        let mut z = paso(v, 0, 0.99);
        z.extend(vec![0.30, 0.25, 0.25, 0.1, 0.1]); // margen 0.05 < 0.1
        assert!(en_riesgo(&z, v, &Umbrales::default()));
    }

    #[test]
    fn confianza_cerca_del_umbral_repite() {
        let v = 4;
        let u = Umbrales { tau: 0.01, delta: 0.1, umbrales_conf: [0.5, 0.85] };
        let mut y = paso(v, 0, 0.99);
        y.extend(paso(v, 1, 0.80)); // conf = 0.80, a 0.05 de 0.85
        assert!(en_riesgo(&y, v, &u));
        let mut y = paso(v, 0, 0.99);
        y.extend(paso(v, 1, 0.97)); // conf 0.97: lejos
        assert!(!en_riesgo(&y, v, &u));
    }

    #[test]
    fn nan_y_sin_texto() {
        let v = 3;
        assert!(en_riesgo(&[f32::NAN, 0.0, 0.0], v, &Umbrales::default()));
        let y = paso(v, 0, 0.99); // solo blanco
        assert!(!en_riesgo(&y, v, &Umbrales::default()));
    }
}
