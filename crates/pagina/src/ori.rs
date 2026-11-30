//! Clasificador de orientación de línea (`ch_PP-LCNet_x0_25_textline_ori`, 0/180), compilado con `rapido` (hardswish
//! fundido, bloques SE, entrada 80x160 fija). Antes corría en el `ejecutor` genérico (~23 ms por recorte).
use ocr::Imagen;
use ocr::cv::resize::redimensionar_lineal;

const ALTO: usize = 80;
const ANCHO: usize = 160;

pub struct Orientacion {
    plan: rapido::Plan,
}

impl Orientacion {
    pub fn cargar(ruta: &std::path::Path) -> Result<Orientacion, String> {
        let bytes = nucleo::archivo::leer_acotado(ruta, nucleo::archivo::MAX_BYTES_MODELO).map_err(|e| format!("{}: {e}", ruta.display()))?;
        let plan = rapido::compilar(&bytes).map_err(|e| format!("orientación: {e:?}"))?;
        if plan.clases() != 2 {
            return Err(format!("el clasificador de orientación debe tener 2 clases y tiene {}", plan.clases()));
        }
        Ok(Orientacion { plan })
    }

    /// Scratch de un trabajador.
    pub fn trabajador(&self) -> rapido::Trabajador {
        rapido::Trabajador::nuevo(&self.plan)
    }

    /// `(es_180, probabilidad)`: tensor `[3,80,160]` (alto 80 con ratio, tope 160, `(x/255-0.5)/0.5`, relleno 0).
    pub fn clasificar(&self, tr: &mut rapido::Trabajador, recorte: &Imagen) -> Result<(bool, f32), String> {
        let ancho_r = ((ALTO as f64 * recorte.ancho as f64 / recorte.alto.max(1) as f64).ceil() as usize).clamp(1, ANCHO);
        let redim = redimensionar_lineal(recorte, ancho_r, ALTO).map_err(|e| format!("{e:?}"))?;
        let mut x = rutinas::memoria::ceros::<f32>(3 * ALTO * ANCHO).map_err(|e| format!("orientación: {e}"))?;
        for c in 0..3 {
            for y in 0..ALTO {
                for xx in 0..ancho_r {
                    let v = redim.datos[(y * ancho_r + xx) * 3 + c];
                    x[(c * ALTO + y) * ANCHO + xx] = ((v as f32 / 255.0f32) - 0.5f32) / 0.5f32;
                }
            }
        }
        let p = self.plan.correr(tr, &x, ANCHO).map_err(|e| format!("orientación: {e:?}"))?;
        if p.len() != 2 {
            return Err(format!("salida de orientación con {} valores", p.len()));
        }
        Ok(if p[1] > p[0] { (true, p[1]) } else { (false, p[0]) })
    }
}
