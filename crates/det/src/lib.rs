//! Detector PP-OCRv6 tiny completo: el tramo de alta resolución por franjas (`franjas`), la cola por bandas de
//! filas con SE global por sumas y la cabeza (concat, 3x3, dos ConvTranspose y sigmoide) fundida por tiras.
#![allow(clippy::too_many_arguments)]
#![forbid(unsafe_code)]

mod cola;
mod pesos_cabeza;
mod util;

pub use cola::TIRA;
pub use franjas::ejec::CORTADO;
use cola::{Entradas, Fijos, Nivel, Ob};
use franjas::{Config, Pesos, Tramo};
use nucleo::{ErrorMotor, Resultado};
use pesos_cabeza::PesosCabeza;
use std::path::{Path, PathBuf};
use rapido::lateral::Lateral;
use util::{Com, Se};

/// Archivo lateral INT8 del det (`<modelo>.int8`, GPTQ, ligado por sha256 al .onnx). Si falta, no es válido o no coincide,
/// `None`: el det corre en f32 sin error (el motivo no se pierde: `Det::int8_activo()` dice qué pasó).
fn leer_lateral(ruta: &Path, onnx: &[u8]) -> Option<Lateral> {
    let lateral = entorno::var_os("DET_LATERAL").map(PathBuf::from).unwrap_or_else(|| rapido::lateral::ruta_lateral(ruta));
    let bytes = nucleo::archivo::leer_acotado(&lateral, nucleo::archivo::MAX_BYTES_MODELO).ok()?;
    Lateral::leer(&bytes, &rapido::lateral::sha256_de(onnx)).ok()
}

#[derive(Debug, Clone, Copy)]
pub struct ConfigDet {
    pub hilos: usize,
    pub franja_a: usize,
    pub franja_b: usize,
    /// Precisión de las convoluciones densas con cin >= 16 (el tallo, los depthwise y la cabeza siguen en f32).
    pub precision: rutinas::Precision,
}

impl ConfigDet {
    /// Como `con_hilos`, y con `TESELA_DET_PRECISION=int8` pide el det en INT8 (opt-in; necesita el archivo lateral, ver `int8_activo`).
    pub fn desde_entorno(hilos: usize) -> ConfigDet {
        let mut c = ConfigDet::con_hilos(hilos);
        if entorno::var("DET_PRECISION").is_ok_and(|v| v.eq_ignore_ascii_case("int8")) {
            c.precision = rutinas::Precision::Int8;
        }
        c
    }

    pub fn con_hilos(hilos: usize) -> ConfigDet {
        ConfigDet { hilos, franja_a: 3, franja_b: 2, precision: rutinas::Precision::F32 }
    }
}

/// Normalización ImageNet del det (BGR): igual que `crates/ocr/src/det.rs`.
pub const MEDIA: [f32; 3] = [0.485, 0.456, 0.406];
pub const DESV: [f32; 3] = [0.229, 0.224, 0.225];

enum Entrada<'a> {
    F32(&'a [f32]),
    U8(&'a [u8]),
    Gris(&'a [u8]),
}

pub struct Det {
    int8: bool,
    pesos: Pesos,
    cfg: ConfigDet,
    pub alto: usize,
    pub ancho: usize,
    tramo: Tramo,
    fijos: Fijos,
    se3: Se,
    obs: Vec<Ob>,
    com: Com,
    /// Segundos de la última corrida: tramo, cola.
    pub tiempos: [f64; 2],
    /// Flotantes que puede empaquetar una compilación de este det (4× los pesos del archivo + 16 M).:
    /// `redimensionar` vuelve a armar el tramo y la cola y empaqueta de nuevo; antes lo hacía sin ningún tope.
    pub tope_empaquetado: usize,
}

fn bandas(filas: usize, n: usize) -> Vec<(usize, usize)> {
    let n = n.clamp(1, filas.max(1));
    (0..n).map(|i| (filas * i / n, filas * (i + 1) / n)).collect()
}

impl Det {
    pub fn cargar(ruta: &Path, alto: usize, ancho: usize, cfg: ConfigDet) -> Resultado<Det> {
        // el archivo se lee UNA vez; el tope de empaquetado y el sha256 del lateral salen de esos bytes (antes se
        // releía la ruta: un archivo cambiado entre medias daba otro tope y otro sha256 que los del modelo cargado).
        let lim = onnx::Limites::default();
        let bytes = nucleo::archivo::leer_acotado(ruta, lim.max_bytes)?;
        let m = onnx::cargar_bytes(&bytes, &lim)?;
        let pesos = Pesos::de_modelo(&m)?;
        let cab = PesosCabeza::de_modelo(&m)?;
        drop(m);
        let lat = if cfg.precision == rutinas::Precision::Int8 { leer_lateral(ruta, &bytes) } else { None };
        let tam = bytes.len();
        drop(bytes);
        // armar el det indexa formas del modelo; si uno manipulado hace saltar un índice, es un error y no un
        // pánico que tumbe al llamador (todo lo armado se descarta, así que no queda estado a medias).
        // los pesos empaquetados no pasan de 4× los del modelo (acotados por el tamaño del archivo)
        let tope = rutinas::empaquetado::tope_para(tam / 4);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _tope = rutinas::empaquetado::con_tope(tope);
            Self::nuevo(pesos, cab, alto, ancho, cfg, lat).map(|d| Det { tope_empaquetado: tope, ..d })
        }))
        .unwrap_or_else(|p| {
            let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
            // un búfer del det que no cupo es un pánico de `Buf64` (no un aborto); no es culpa del modelo
            if rutinas::memoria::es_sin_memoria(&m) {
                return Err(ErrorMotor::Ejecucion(format!("det {alto}x{ancho}: {m}")));
            }
            Err(ErrorMotor::Grafo(format!("modelo del det no utilizable (pánico al armarlo: {m})")))
        })
    }

    /// Cambia el tamaño de entrada SIN releer ni recompilar el modelo: los pesos, las instancias ya compiladas y la
    /// memoria de los búferes (reserva de `Buf64`) se reutilizan. Si falla, el `Det` queda inutilizable (alto 0).
    pub fn redimensionar(&mut self, alto: usize, ancho: usize) -> Resultado<()> {
        if alto == self.alto && ancho == self.ancho {
            return Ok(());
        }
        if alto % 32 != 0 || ancho % 32 != 0 || alto < 32 || ancho < 32 {
            return Err(ErrorMotor::Entrada(format!("la entrada del det debe ser múltiplo de 32 y llegó {alto}x{ancho}")));
        }
        let caches: Vec<_> = self.obs.iter_mut().map(|o| o.tomar_cache()).collect();
        self.obs.clear();
        self.alto = 0;
        self.ancho = 0;
        let _tope = rutinas::empaquetado::con_tope(self.tope_empaquetado);
        self.tramo.redimensionar(&self.pesos, alto, ancho)?;
        let (h32, w32) = (alto / 32, ancho / 32);
        let nb = self.cfg.hilos.clamp(1, (h32 / 2).max(1));
        for (t, (a, b)) in bandas(h32, nb).into_iter().enumerate() {
            let niv = |m: usize| Nivel { a: a * m, b: b * m, h: h32 * m, w: w32 * m };
            self.obs.push(Ob::nuevo(&self.fijos, t, [niv(1), niv(2), niv(4), niv(8)])?.con_precision(self.cfg.precision));
        }
        let mut caches = caches.into_iter();
        for ob in self.obs.iter_mut() {
            if let Some(c) = caches.next() {
                ob.poner_cache(c);
            }
        }
        self.com = Com::nuevo(nb);
        self.alto = alto;
        self.ancho = ancho;
        Ok(())
    }

    fn nuevo(pesos: Pesos, cab: PesosCabeza, alto: usize, ancho: usize, cfg: ConfigDet, lat: Option<Lateral>) -> Resultado<Det> {
        if alto % 32 != 0 || ancho % 32 != 0 || alto < 32 || ancho < 32 {
            return Err(ErrorMotor::Entrada(format!("la entrada del det debe ser múltiplo de 32 y llegó {alto}x{ancho}")));
        }
        let tramo = Tramo::nuevo_con(&pesos, alto, ancho, Config { hilos: cfg.hilos, franja_a: cfg.franja_a, franja_b: cfg.franja_b }, if cfg.precision == rutinas::Precision::Int8 { rutinas::Precision::F32 } else { cfg.precision })?;
        let fijos = Fijos::nuevos(&pesos, cab, lat.as_ref())?;
        let se3 = Se::nuevo(&pesos, "Conv.17", "Conv.18", "HardSigmoid.1", 48, 12)?;
        let (h32, w32) = (alto / 32, ancho / 32);
        // cada banda de la cola necesita al menos 2 filas de s32 (fantasmas de hasta 2 filas)
        let nb = cfg.hilos.clamp(1, (h32 / 2).max(1));
        let mut obs = Vec::new();
        for (t, (a, b)) in bandas(h32, nb).into_iter().enumerate() {
            let niv = |m: usize| Nivel { a: a * m, b: b * m, h: h32 * m, w: w32 * m };
            obs.push(Ob::nuevo(&fijos, t, [niv(1), niv(2), niv(4), niv(8)])?.con_precision(cfg.precision));
        }
        let int8 = lat.is_some();
        Ok(Det { int8, pesos, cfg, alto, ancho, tramo, fijos, se3, obs, com: Com::nuevo(nb), tiempos: [0.0; 2], tope_empaquetado: usize::MAX })
    }

    /// Activaciones vivas por tensor (bytes), sumando bandas: tramo (dw0, Add.33, dw3) y cola.
    pub fn inventario(&self) -> Vec<(String, usize)> {
        let mut v = vec![("tramo.dw0".to_string(), self.tramo.bytes_dw0()), ("tramo.add33".into(), self.tramo.bytes_add33()), ("tramo.dw3".into(), self.tramo.bytes_dw3())];
        let mut acc: Vec<(String, usize)> = Vec::new();
        for ob in &self.obs {
            for (n, b) in ob.inventario() {
                match acc.iter_mut().find(|e| e.0 == n) {
                    Some(e) => e.1 += b,
                    None => acc.push((n, b)),
                }
            }
        }
        v.extend(acc);
        v
    }

    /// ¿Corre la cola con las 1x1 anchas en INT8? Solo con `Precision::Int8` y un archivo lateral válido.
    pub fn int8_activo(&self) -> bool {
        self.int8
    }

    pub fn hilos_cola(&self) -> usize {
        self.obs.len()
    }

    /// `x`: NCHW f32 `[3][alto][ancho]` ya normalizado; `mapa`: `[alto][ancho]` probabilidades.
    pub fn ejecutar(&mut self, x: &[f32], mapa: &mut [f32]) -> Resultado<()> {
        self.ejecutar_entrada(Entrada::F32(x), mapa, None)
    }

    /// Igual, desde la imagen BGR u8 HWC (`alto·ancho·3` bytes, ya redimensionada) con la normalización ImageNet
    /// plegada en la lectura del frente: sin la pasada previa a f32 NCHW. Mismos bits que normalizar primero y llamar
    /// a `ejecutar`. Si este tamaño no tiene frente vectorizado, normaliza aparte y cae a `ejecutar`.
    pub fn ejecutar_u8(&mut self, img: &[u8], mapa: &mut [f32]) -> Resultado<()> {
        self.ejecutar_entrada(Entrada::U8(img), mapa, None)
    }

    /// `ejecutar_u8` con el plazo y la bandera de la llamada: se miran antes de cada franja del tramo y antes de
    /// la cola. Cortado, el error es `Ejecucion(det::CORTADO)`, el mapa queda incompleto y el det sigue utilizable (cada
    /// corrida empieza de cero; lo comprueba `det/tests/corte_por_plazo.rs`).
    pub fn ejecutar_u8_con(&mut self, img: &[u8], mapa: &mut [f32], corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        self.ejecutar_entrada(Entrada::U8(img), mapa, corte)
    }

    /// Igual, desde una imagen en GRIS u8 (`alto·ancho` bytes) que vale por los tres canales BGR (R=G=B): 1 byte por
    /// píxel de entrada en vez de 3 (u8) o 12 (f32). Mismos bits que `ejecutar_u8` con los tres canales iguales.
    pub fn ejecutar_gris(&mut self, img: &[u8], mapa: &mut [f32]) -> Resultado<()> {
        self.ejecutar_entrada(Entrada::Gris(img), mapa, None)
    }

    /// la cola y el tramo suponen formas de pesos que un modelo manipulado puede no cumplir (índices fuera de
    /// rango al correr, no al cargar). Ese pánico vuelve como error y el detector queda inutilizable (su estado interno
    /// pudo quedar a medias), igual que tras un redimensionado fallido.
    fn ejecutar_entrada(&mut self, ent: Entrada<'_>, mapa: &mut [f32], corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.ejecutar_entrada_sin_red(ent, mapa, corte))).unwrap_or_else(|p| {
            self.alto = 0;
            self.ancho = 0;
            let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
            if rutinas::memoria::es_sin_memoria(&m) {
                // no es culpa del modelo; el det queda a medias y se rehace con el siguiente `redimensionar`
                return Err(ErrorMotor::Ejecucion(format!("det: {m}; queda inutilizable hasta redimensionarlo")));
            }
            Err(ErrorMotor::Ejecucion(format!("el det entró en pánico (modelo no utilizable: {m}); queda inutilizable")))
        })
    }

    fn ejecutar_entrada_sin_red(&mut self, ent: Entrada<'_>, mapa: &mut [f32], corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        if self.alto == 0 {
            return Err(ErrorMotor::Ejecucion("el detector quedó inutilizable tras un redimensionado fallido".into()));
        }
        if mapa.len() != self.alto * self.ancho {
            return Err(ErrorMotor::Entrada(format!("el mapa tiene {} valores y se esperaban {}", mapa.len(), self.alto * self.ancho)));
        }
        let t0 = std::time::Instant::now();
        match ent {
            Entrada::F32(x) => self.tramo.ejecutar_con(x, corte)?,
            Entrada::U8(img) if self.tramo.admite_u8() => self.tramo.ejecutar_u8_con(img, [MEDIA, DESV], corte)?,
            Entrada::Gris(img) if self.tramo.admite_u8() => self.tramo.ejecutar_gris_con(img, [MEDIA, DESV], corte)?,
            Entrada::Gris(img) => {
                if img.len() != self.alto * self.ancho {
                    return Err(ErrorMotor::Entrada(format!("la imagen gris tiene {} bytes y se esperaban {}", img.len(), self.alto * self.ancho)));
                }
                let plano = self.alto * self.ancho;
                let mut x = rutinas::memoria::ceros::<f32>(3 * plano).map_err(|e| ErrorMotor::Ejecucion(format!("det: entrada: {e}")))?;
                for c in 0..3 {
                    for i in 0..plano {
                        x[c * plano + i] = ((img[i] as f32 / 255.0f32) - MEDIA[c]) / DESV[c];
                    }
                }
                self.tramo.ejecutar_con(&x, corte)?
            }
            Entrada::U8(img) => {
                if img.len() != 3 * self.alto * self.ancho {
                    return Err(ErrorMotor::Entrada(format!("la imagen tiene {} bytes y se esperaban {}", img.len(), 3 * self.alto * self.ancho)));
                }
                let plano = self.alto * self.ancho;
                let mut x = rutinas::memoria::ceros::<f32>(3 * plano).map_err(|e| ErrorMotor::Ejecucion(format!("det: entrada: {e}")))?;
                for c in 0..3 {
                    for i in 0..plano {
                        x[c * plano + i] = ((img[i * 3 + c] as f32 / 255.0f32) - MEDIA[c]) / DESV[c];
                    }
                }
                self.tramo.ejecutar_con(&x, corte)?
            }
        }
        let t1 = std::time::Instant::now();
        if corte.is_some_and(|c| c.vencido()) {
            return Err(ErrorMotor::Ejecucion(CORTADO.into()));
        }
        let m3: Vec<f64> = self.tramo.medias3().iter().map(|v| *v as f64).collect();
        let g3 = self.se3.compuerta(&m3);
        let ent = Entradas { dw3: self.tramo.dw3(), add33: self.tramo.add33(), gate3: &g3, corte };
        self.com.bar.rearmar();
        let (fijos, com) = (&self.fijos, &self.com);
        let ancho = self.ancho;
        let r = if self.obs.len() == 1 {
            self.obs[0].correr(fijos, com, &ent, mapa)
        } else {
            let mut trozos: Vec<&mut [f32]> = Vec::new();
            let mut resto = mapa;
            for ob in &self.obs {
                let n = (ob.lv[3].b - ob.lv[3].a) * 4 * ancho;
                let (a, r) = resto.split_at_mut(n);
                trozos.push(a);
                resto = r;
            }
            let ent = &ent;
            let res: Resultado<()> = std::thread::scope(|sc| {
                let hs: Vec<_> = self.obs.iter_mut().zip(trozos).enumerate().map(|(i, (ob, tr))| sc.spawn(move || {
                    rutinas::fijar_hilo(i);
                    ob.correr(fijos, com, ent, tr)
                })).collect();
                let mut res = Ok(());
                for h in hs {
                    let r = h.join().unwrap_or_else(|_| Err(ErrorMotor::Ejecucion("un hilo de la cola entró en pánico".into())));
                    res = util::error_que_manda(res, r);
                }
                res
            });
            res
        };
        // con varios hilos, el que se cortó aborta la barrera y otro puede volver antes con «abortada por otro hilo»
        if r.is_err() && corte.is_some_and(|c| c.vencido()) {
            return Err(ErrorMotor::Ejecucion(CORTADO.into()));
        }
        r?;
        self.tiempos = [(t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64()];
        Ok(())
    }

    /// Perfil de la cola del hilo 0 (segundos acumulados por etapa); se pone a cero al leerlo.
    pub fn perfil_cola(&mut self) -> Vec<(&'static str, f64)> {
        std::mem::take(&mut self.obs[0].perfil)
    }

    /// Perfil por capa de la cola del hilo 0 (nombre, segundos, FLOP); se pone a cero al leerlo.
    pub fn perfil_capas(&mut self) -> Vec<(&'static str, f64, f64)> {
        self.obs[0].perfil_capas(&self.fijos)
    }

    /// Perfil del tramo de alta resolución por nodo (nombre, segundos, GFLOP); se pone a cero al leerlo.
    pub fn perfil_tramo(&mut self) -> Vec<(String, f64, f64)> {
        let fl = self.tramo.flops_nodos();
        let pf = self.tramo.perfil();
        let mut fl = fl;
        fl.resize(pf.len(), 0.0);
        pf.into_iter().zip(fl).map(|((n, t), f)| (n, t, f)).collect()
    }

    pub fn tramo(&self) -> &Tramo {
        &self.tramo
    }
}
