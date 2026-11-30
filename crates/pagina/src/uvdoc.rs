//! UVDoc (enderezado de fotos de página) sobre el `ejecutor` genérico. Entrada `image` NCHW f32 RGB en [0, 1]; salida
//! `[1, 3, H, W]` con el mismo tamaño, que se cuantiza como Legere: `clip(y * 255 + 0.5, 0, 255)` truncado, RGB a BGR.
use ejecutor::Plan;
use nucleo::Tensor;
use ocr::Imagen;
use ops_ref::Registro;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Espera tras un fallo de carga antes de volver a intentarla.
pub const REINTENTO: Duration = Duration::from_secs(30);

/// Modelo opcional que se carga a demanda una vez por motor (UVDoc) y se comparte entre las llamadas.
///
/// un fallo al cargarlo no se recuerda para siempre. Antes era un `OnceLock<Option<_>>` que guardaba el `None`: en
/// un proceso que vive días, un `uvdoc.onnx` que faltó o estaba a medio escribir en el momento de la primera foto apagaba
/// el enderezado hasta reiniciar, y la misma página daba otra salida. Tras un fallo se reintenta pasado `reintento`.
///
/// la carga va fuera del cerrojo. Antes quien llegaba mientras otro cargaba esperaba el cerrojo sin poder cortarse:
/// una llamada cancelada seguía hasta que terminara la carga ajena. Ahora espera en una `Condvar` y mira su corte cada
/// `MIRAR`. Quien carga termina la carga aunque su llamada se corte (es de todos); si entra en pánico, la marca de
/// «cargando» se baja igual y cuenta como un fallo.
pub struct Perezoso<T> {
    estado: Mutex<Estado<T>>,
    aviso: Condvar,
}

struct Estado<T> {
    listo: Option<Arc<T>>,
    fallo: Option<Instant>,
    cargando: bool,
}

/// Cada cuánto mira su corte quien espera una carga ajena.
const MIRAR: Duration = Duration::from_millis(5);

impl<T> Default for Perezoso<T> {
    fn default() -> Self {
        Perezoso { estado: Mutex::new(Estado { listo: None, fallo: None, cargando: false }), aviso: Condvar::new() }
    }
}

impl<T> Perezoso<T> {
    fn cerrojo(&self) -> MutexGuard<'_, Estado<T>> {
        self.estado.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// El modelo cargado, o lo carga con `cargar`. Quien llama mientras otro carga, espera.
    pub fn obtener(&self, reintento: Duration, cargar: impl FnOnce() -> Result<T, String>) -> Result<Arc<T>, String> {
        self.obtener_cortable(reintento, &|| None, cargar)
    }

    /// Como `obtener`; mientras espera la carga de otro, si `cortado` da un motivo, vuelve con él como error.
    pub fn obtener_cortable(&self, reintento: Duration, cortado: &dyn Fn() -> Option<&'static str>, cargar: impl FnOnce() -> Result<T, String>) -> Result<Arc<T>, String> {
        let mut g = self.cerrojo();
        loop {
            if let Some(m) = &g.listo {
                return Ok(m.clone());
            }
            if !g.cargando {
                break;
            }
            if let Some(m) = cortado() {
                return Err(m.to_string());
            }
            g = self.aviso.wait_timeout(g, MIRAR).unwrap_or_else(PoisonError::into_inner).0;
        }
        if let Some(t) = g.fallo
            && t.elapsed() < reintento
        {
            return Err(format!("falló hace {} s; se reintenta a los {} s", t.elapsed().as_secs(), reintento.as_secs()));
        }
        g.cargando = true;
        drop(g);
        // baja la marca también si `cargar` entra en pánico: si no, los que esperan no volverían nunca
        struct Marca<'a, T>(&'a Perezoso<T>, Option<Result<T, String>>);
        impl<T> Drop for Marca<'_, T> {
            fn drop(&mut self) {
                let mut g = self.0.cerrojo();
                g.cargando = false;
                match self.1.take() {
                    Some(Ok(m)) => {
                        g.listo = Some(Arc::new(m));
                        g.fallo = None;
                    }
                    _ => g.fallo = Some(Instant::now()),
                }
                self.0.aviso.notify_all();
            }
        }
        let mut marca = Marca(self, None);
        let r = cargar();
        let error = r.as_ref().err().cloned();
        marca.1 = Some(r);
        drop(marca);
        match error {
            Some(e) => Err(e),
            None => self.cerrojo().listo.clone().ok_or_else(|| "uvdoc: la carga no quedó guardada".to_string()),
        }
    }
}

pub struct Uvdoc {
    plan: Plan,
}

impl Uvdoc {
    pub fn cargar(ruta: &Path) -> Result<Uvdoc, String> {
        let modelo = onnx::cargar_archivo(ruta, &onnx::Limites::default()).map_err(|e| format!("uvdoc: {e:?}"))?;
        let plan = Plan::desde_modelo_rapido_propio(modelo, &Registro::referencia(), ejecutor::rapida::hilos_por_defecto()).map_err(|e| format!("uvdoc: {e:?}"))?;
        Ok(Uvdoc { plan })
    }

    /// Endereza una página BGR de 3 canales.
    pub fn enderezar(&self, img: &Imagen) -> Result<Imagen, String> {
        self.enderezar_con(img, &nucleo::presupuesto::Limites::del_entorno())
    }

    /// Como `enderezar`, con los límites de la ejecución (el plazo y la cancelación de la llamada de página).
    pub fn enderezar_con(&self, img: &Imagen, lim: &nucleo::presupuesto::Limites) -> Result<Imagen, String> {
        let (h, w) = (img.alto, img.ancho);
        let mut x = rutinas::memoria::ceros::<f32>(3 * h * w).map_err(|e| format!("uvdoc: {e}"))?;
        for (i, p) in img.datos.chunks_exact(3).enumerate() {
            for c in 0..3 {
                x[c * h * w + i] = p[2 - c] as f32 / 255.0f32;
            }
        }
        let t = Tensor::desde_f32(&[1, 3, h, w], &x).map_err(|e| format!("{e:?}"))?;
        drop(x);
        let (sal, _) = self.plan.correr_con(&[("image", t)], None, lim).map_err(|e| format!("uvdoc: {e:?}"))?;
        let y = sal.first().ok_or("uvdoc sin salida")?.1.f32s();
        if y.len() != 3 * h * w {
            return Err(format!("uvdoc devolvió {} valores y se esperaban {}", y.len(), 3 * h * w));
        }
        let mut datos = rutinas::memoria::ceros::<u8>(3 * h * w).map_err(|e| format!("uvdoc: {e}"))?;
        for i in 0..h * w {
            for c in 0..3 {
                datos[i * 3 + 2 - c] = (y[c * h * w + i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        Ok(Imagen { alto: h, ancho: w, canales: 3, datos })
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::cell::Cell;

    /// un fallo pasajero al cargar (el archivo faltó o estaba a medio escribir) no apaga el modelo para siempre.
    #[test]
    fn un_fallo_de_carga_no_se_recuerda_para_siempre() {
        let p: Perezoso<u32> = Perezoso::default();
        let cargas = Cell::new(0);
        let carga = |r: Result<u32, String>| {
            cargas.set(cargas.get() + 1);
            r
        };
        assert!(p.obtener(Duration::from_secs(3600), || carga(Err("falta".into()))).is_err());
        // dentro de la espera no se reintenta (un archivo roto no se relee en cada página)
        assert!(p.obtener(Duration::from_secs(3600), || carga(Ok(7))).is_err());
        assert_eq!(cargas.get(), 1);
        // pasada la espera, sí: y lo cargado queda para las llamadas siguientes
        assert_eq!(*p.obtener(Duration::ZERO, || carga(Ok(7))).unwrap(), 7);
        assert_eq!(*p.obtener(Duration::ZERO, || carga(Err("no se llama".into()))).unwrap(), 7);
        assert_eq!(cargas.get(), 2);
    }

    /// quien espera la carga de otro hilo se corta en cuanto su llamada se corta (antes esperaba el cerrojo hasta
    /// que la carga ajena terminara). La carga ajena sigue, queda guardada y sirve a las llamadas siguientes.
    #[test]
    fn quien_espera_una_carga_ajena_se_corta() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let p: Perezoso<u32> = Perezoso::default();
        let empezo = AtomicBool::new(false);
        let bandera = AtomicBool::new(false);
        std::thread::scope(|sc| {
            let cargador = sc.spawn(|| {
                p.obtener(Duration::ZERO, || {
                    empezo.store(true, Relaxed);
                    std::thread::sleep(Duration::from_millis(600));
                    Ok(5)
                })
            });
            while !empezo.load(Relaxed) {
                std::thread::yield_now();
            }
            sc.spawn(|| {
                std::thread::sleep(Duration::from_millis(50));
                bandera.store(true, Relaxed);
            });
            let t = Instant::now();
            let r = p.obtener_cortable(Duration::ZERO, &|| bandera.load(Relaxed).then_some("llamada cancelada"), || Ok(9));
            let dt = t.elapsed();
            assert_eq!(r.err().as_deref(), Some("llamada cancelada"));
            assert!(dt < Duration::from_millis(250), "esperó la carga ajena {dt:?}");
            assert_eq!(*cargador.join().unwrap().unwrap(), 5);
        });
        // lo cargado por el otro queda: no se vuelve a cargar
        assert_eq!(*p.obtener(Duration::ZERO, || Ok(9)).unwrap(), 5);
    }

    /// si la carga entra en pánico, la marca de «cargando» se baja y quien esperaba vuelve (con el fallo).
    #[test]
    fn un_panico_al_cargar_no_deja_colgado_a_quien_espera() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let p: Perezoso<u32> = Perezoso::default();
        let empezo = AtomicBool::new(false);
        std::thread::scope(|sc| {
            let cargador = sc.spawn(|| {
                p.obtener(Duration::from_secs(3600), || {
                    empezo.store(true, Relaxed);
                    std::thread::sleep(Duration::from_millis(100));
                    panic!("carga rota");
                })
            });
            while !empezo.load(Relaxed) {
                std::thread::yield_now();
            }
            let t = Instant::now();
            let r = p.obtener_cortable(Duration::from_secs(3600), &|| None, || Ok(9));
            assert!(r.is_err() && t.elapsed() < Duration::from_secs(2), "{r:?} {:?}", t.elapsed());
            assert!(cargador.join().is_err());
        });
        assert!(p.obtener(Duration::ZERO, || Ok(3)).is_ok_and(|v| *v == 3));
    }
}
