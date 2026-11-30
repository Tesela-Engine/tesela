//! Caché EXACTA de la lectura del rec por línea (no repetir trabajo sobre lo que no cambia).
//!
//! La salida del rec es función pura de (modelo, tensor de entrada); el tensor lo es de (píxeles del recorte ya
//! remuestreado a alto 48, ancho del lienzo, ancho del contenido y tabla de normalización). La clave es el SHA-256 de
//! todo eso (criptográfico: ni un descuido ni una entrada hostil fabrican un falso acierto). Lo que se guarda es lo que
//! el resto del pipeline consume de la salida —el argmax CTC por paso (índice, confianza, paso)—, unas decenas de bytes
//! por línea en vez de los cientos de KB de la matriz `T x clases`; un acierto da los mismos valores que el rec, así
//! que la salida del programa es idéntica con y sin caché.
//!
//! Descarte por generaciones (O(1)): dos mapas, el joven y el viejo; cuando el joven llena la mitad del tope, el viejo
//! se tira y el joven pasa a viejo. Un acierto en el viejo promueve la entrada al joven. Tope de memoria en bytes.
//! Alcance: el proceso.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

/// Tope sugerido (MB) para `--cache-rec` (la caché está apagada por defecto).
pub const MB_DEFECTO: usize = 64;

pub type Clave = [u8; 32];

/// Argmax CTC de una línea tal como lo deja el rec (antes de insertar espacios).
#[derive(Debug, PartialEq)]
pub struct Lectura {
    /// Pasos de tiempo de la salida (`T`).
    pub pasos: usize,
    pub idxs: Vec<usize>,
    pub confs: Vec<f32>,
    pub ts: Vec<usize>,
}

impl Lectura {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Lectura>() + self.idxs.len() * 8 + self.confs.len() * 4 + self.ts.len() * 8 + 96 // 96 = clave de 32 B + sobrecarga del mapa
    }
}

#[derive(Default)]
struct Interior {
    joven: HashMap<Clave, Arc<Lectura>>,
    viejo: HashMap<Clave, Arc<Lectura>>,
    bytes_joven: usize,
    bytes_viejo: usize,
}

pub struct CacheRec {
    tope: usize,
    interior: Mutex<Interior>,
    pub aciertos: AtomicU64,
    pub fallos: AtomicU64,
    pub descartes: AtomicU64,
    /// Suma de los anchos de lienzo de las líneas con acierto y de todas las consultadas (el costo del rec crece con el ancho).
    pub ancho_acierto: AtomicU64,
    pub ancho_total: AtomicU64,
}

/// Resumen para informes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Resumen {
    pub entradas: usize,
    pub bytes: usize,
    pub aciertos: u64,
    pub fallos: u64,
    pub descartes: u64,
    /// Suma de los anchos de lienzo de las líneas con acierto y de todas las consultadas (el costo del rec crece con el ancho).
    pub ancho_acierto: u64,
    pub ancho_total: u64,
}

/// Clave de una línea: SHA-256 de (identidad del modelo, lienzo, ancho del contenido, píxeles remuestreados).
pub fn clave(modelo: &Clave, ancho: usize, ancho_r: usize, datos: &[u8]) -> Clave {
    let mut h = Sha256::new();
    h.update(b"motor-rec-v1");
    h.update(modelo);
    h.update((ancho as u64).to_le_bytes());
    h.update((ancho_r as u64).to_le_bytes());
    h.update((datos.len() as u64).to_le_bytes());
    h.update(datos);
    h.finalize().into()
}

/// Identidad del rec para la caché: la lectura depende de los pesos, de la precisión con que corren y, en int8, del
/// archivo lateral. La caché es de todo el proceso: dos motores que difieran en algo de eso no pueden compartir
/// entradas, o el resultado de uno dependería de lo que corrió antes el otro.
pub fn id_rec(bytes: &[u8], precision: u8, lateral: &Clave) -> Clave {
    let mut h = Sha256::new();
    h.update(b"motor-rec-id-v1");
    h.update(id_modelo(bytes));
    h.update([precision]);
    h.update(lateral);
    h.finalize().into()
}

/// SHA-256 de los bytes de un modelo.
pub fn id_modelo(bytes: &[u8]) -> Clave {
    Sha256::digest(bytes).into()
}

static GLOBAL: Mutex<Option<Arc<CacheRec>>> = Mutex::new(None);

/// La caché del proceso con el tope pedido (MB). Si el tope cambia entre corridas se crea otra; la anterior se suelta
/// cuando termina la última corrida que la usa.: antes quedaba reservada (`Box::leak`) hasta el fin del proceso,
/// con sus entradas: alternar el tope entre corridas de un mismo proceso acumulaba una caché llena por cada cambio.
pub fn global(tope_mb: usize) -> Arc<CacheRec> {
    let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    match &*g {
        Some(c) if c.tope == tope_mb.saturating_mul(1 << 20) => c.clone(),
        _ => {
            let c = Arc::new(CacheRec::nueva(tope_mb));
            *g = Some(c.clone());
            c
        }
    }
}

impl CacheRec {
    pub fn nueva(tope_mb: usize) -> CacheRec {
        CacheRec {
            tope: tope_mb.saturating_mul(1 << 20),
            interior: Mutex::new(Interior::default()),
            aciertos: AtomicU64::new(0),
            fallos: AtomicU64::new(0),
            descartes: AtomicU64::new(0),
            ancho_acierto: AtomicU64::new(0),
            ancho_total: AtomicU64::new(0),
        }
    }

    pub fn activa(&self) -> bool {
        self.tope > 0
    }

    pub fn resumen(&self) -> Resumen {
        let g = self.interior.lock().unwrap_or_else(|e| e.into_inner());
        Resumen {
            entradas: g.joven.len() + g.viejo.len(),
            bytes: g.bytes_joven + g.bytes_viejo,
            aciertos: self.aciertos.load(Ordering::Relaxed),
            fallos: self.fallos.load(Ordering::Relaxed),
            descartes: self.descartes.load(Ordering::Relaxed),
            ancho_acierto: self.ancho_acierto.load(Ordering::Relaxed),
            ancho_total: self.ancho_total.load(Ordering::Relaxed),
        }
    }

    pub fn obtener(&self, k: &Clave, ancho: usize) -> Option<Arc<Lectura>> {
        if self.tope == 0 {
            return None;
        }
        let mut g = self.interior.lock().unwrap_or_else(|e| e.into_inner());
        let hallada = match g.joven.get(k) {
            Some(l) => Some(l.clone()),
            None => g.viejo.remove(k).map(|l| {
                let b = l.bytes();
                g.bytes_viejo -= b;
                g.bytes_joven += b;
                g.joven.insert(*k, l.clone());
                l
            }),
        };
        drop(g);
        self.ancho_total.fetch_add(ancho as u64, Ordering::Relaxed);
        match hallada {
            Some(_) => {
                self.ancho_acierto.fetch_add(ancho as u64, Ordering::Relaxed);
                self.aciertos.fetch_add(1, Ordering::Relaxed)
            }
            None => self.fallos.fetch_add(1, Ordering::Relaxed),
        };
        hallada
    }

    pub fn poner(&self, k: Clave, lectura: Arc<Lectura>) {
        let n = lectura.bytes();
        if self.tope == 0 || n > self.tope / 2 {
            return;
        }
        let mut g = self.interior.lock().unwrap_or_else(|e| e.into_inner());
        if g.joven.contains_key(&k) {
            return; // otro hilo la guardó mientras tanto
        }
        if let Some(v) = g.viejo.remove(&k) {
            g.bytes_viejo -= v.bytes();
        }
        if g.bytes_joven + n > self.tope / 2 {
            self.descartes.fetch_add(g.viejo.len() as u64, Ordering::Relaxed);
            g.viejo = std::mem::take(&mut g.joven);
            g.bytes_viejo = std::mem::take(&mut g.bytes_joven);
        }
        g.joven.insert(k, lectura);
        g.bytes_joven += n;
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn lectura(n: usize) -> Arc<Lectura> {
        Arc::new(Lectura { pasos: 10, idxs: vec![3; n], confs: vec![0.9; n], ts: vec![1; n] })
    }

    #[test]
    fn la_clave_distingue_modelo_lienzo_contenido_y_cada_bit() {
        let m = id_modelo(b"modelo-a");
        let d = vec![7u8; 300];
        let base = clave(&m, 100, 90, &d);
        assert_eq!(base, clave(&m, 100, 90, &d.clone()));
        assert_ne!(base, clave(&id_modelo(b"modelo-b"), 100, 90, &d));
        assert_ne!(base, clave(&m, 104, 90, &d));
        assert_ne!(base, clave(&m, 100, 91, &d));
        let mut e = d.clone();
        e[299] ^= 1;
        assert_ne!(base, clave(&m, 100, 90, &e));
        assert_ne!(base, clave(&m, 100, 90, &d[..299]));
    }

    #[test]
    fn acierto_devuelve_lo_guardado() {
        let c = CacheRec::nueva(1);
        let k = clave(&id_modelo(b"m"), 8, 8, &[1; 16]);
        assert!(c.obtener(&k, 8).is_none());
        let l = lectura(5);
        c.poner(k, l.clone());
        assert_eq!(*c.obtener(&k, 8).unwrap(), *l);
        let r = c.resumen();
        assert_eq!((r.entradas, r.aciertos, r.fallos), (1, 1, 1));
        assert!(r.bytes > 0);
    }

    #[test]
    fn respeta_el_tope_y_el_acierto_promueve() {
        let c = CacheRec::nueva(1); // 1 MiB: cada generación 512 KiB
        let id = id_modelo(b"m");
        let ks: Vec<Clave> = (0..4000u32).map(|i| clave(&id, 8, 8, &i.to_le_bytes())).collect();
        let l = lectura(100); // ~1.4 kB
        for k in &ks {
            c.poner(*k, l.clone());
            assert!(c.resumen().bytes <= 1 << 20, "la caché no puede pasar de su tope");
        }
        let r = c.resumen();
        assert!(r.entradas < ks.len() && r.descartes > 0);
        assert!(c.obtener(&ks[ks.len() - 1], 8).is_some(), "lo último guardado sigue");
        assert!(c.obtener(&ks[0], 8).is_none(), "lo más viejo se descartó");
    }

    /// cambiar el tope entre corridas soltaba la caché anterior con `Box::leak` (quedaba con sus entradas hasta el fin
    /// del proceso: una caché llena por cada cambio). Ahora se suelta cuando nadie la usa.
    #[test]
    fn cambiar_el_tope_no_deja_la_cache_anterior_reservada() {
        let a = global(3);
        let k = clave(&id_modelo(b"m"), 8, 8, &[7; 16]);
        a.poner(k, lectura(3));
        let debil = Arc::downgrade(&a);
        drop(a);
        let _b = global(5);
        assert!(debil.upgrade().is_none(), "la caché del tope anterior sigue viva tras cambiar el tope");
    }

    #[test]
    fn la_precision_y_el_lateral_separan_las_entradas() {
        let (sin, otro) = ([0; 32], id_modelo(b"lateral"));
        assert_eq!(id_rec(b"m", 1, &sin), id_rec(b"m", 1, &sin));
        assert_ne!(id_rec(b"m", 0, &sin), id_rec(b"m", 1, &sin));
        assert_ne!(id_rec(b"m", 2, &sin), id_rec(b"m", 2, &otro));
        assert_ne!(id_rec(b"m", 0, &sin), id_rec(b"n", 0, &sin));
    }

    #[test]
    fn apagada_no_guarda() {
        let c = CacheRec::nueva(0);
        let k = clave(&id_modelo(b"m"), 8, 8, &[1; 16]);
        c.poner(k, lectura(3));
        assert!(c.obtener(&k, 8).is_none());
        assert!(!c.activa());
    }
}
