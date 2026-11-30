//! la cadena de avisos llena TODAS las plazas de un trabajo cuando los ayudantes duermen o van camino de
//! dormirse. `pool_despertar` comprueba que entra UNO; aquí el dueño y cada ayudante que entra esperan dentro (con plazo)
//! hasta que entren tantos ayudantes DISTINTOS como plazas publicó, así que cada eslabón de la cadena (el aviso de quien
//! publica y el de cada reclamo que deja plazas) tiene que llegar. Va en su propio binario: nadie más publica, y un
//! trabajo con plazas libres y ayudantes dormidos durante 5 s es un aviso perdido, no carga de otras pruebas.
//!
//! `TESELA_POOL_RONDAS=k` multiplica las rondas; con `TESELA_POOL_GIRO_US=0` los ayudantes se duermen enseguida.
use rutinas::pool::{en_paralelo, foto};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

fn es_ayudante() -> bool {
    std::thread::current().name() == Some("motor-reserva")
}

fn factor() -> usize {
    entorno::var("POOL_RONDAS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1)
}

struct Azar(u64);
impl Azar {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn hasta(&mut self, k: u64) -> u64 {
        self.sig() % k
    }
}

#[test]
fn la_cadena_de_avisos_llena_todas_las_plazas() {
    let ayudantes = foto().ayudantes;
    if ayudantes == 0 {
        return;
    }
    let rondas = if cfg!(miri) { 3 } else { 2000 * factor() };
    let mut az = Azar(0x9E37_79B9_7F4A_7C15);
    let mut dormidas = 0usize;
    let t_total = Instant::now();
    for r in 0..rondas {
        // pausa al azar entre llamadas: ninguna (los ayudantes aún giran o están entre marcar su bit y mirar las ranuras),
        // unos microsegundos o lo justo para que se duerman
        match az.hasta(4) {
            0 => {}
            1 => {
                let t = Instant::now();
                let us = az.hasta(80);
                while t.elapsed() < Duration::from_micros(us) {
                    std::hint::spin_loop();
                }
            }
            2 => std::thread::yield_now(),
            _ => {
                dormidas += 1;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let ayudas = 1 + az.hasta(ayudantes as u64) as usize;
        let entraron = AtomicUsize::new(0);
        let al_vencer = std::sync::Mutex::new(None);
        en_paralelo(ayudas + 1, &|| {
            if es_ayudante() {
                entraron.fetch_add(1, AcqRel);
            }
            // nadie sale hasta que entren todos: un ayudante dentro no puede volver a reclamar, así que son distintos
            let t = Instant::now();
            while entraron.load(Acquire) < ayudas && t.elapsed() < Duration::from_secs(5) {
                std::thread::yield_now();
            }
            if !es_ayudante() && entraron.load(Acquire) < ayudas {
                *al_vencer.lock().unwrap() = Some(foto());
            }
        });
        let n = entraron.load(Acquire);
        assert_eq!(
            n,
            ayudas,
            "ronda {r}: entraron {n} de {ayudas} ayudantes en 5 s (aviso perdido en la cadena); foto al vencer: {:?}",
            al_vencer.lock().unwrap()
        );
    }
    eprintln!("cadena de avisos: {rondas} rondas ({dormidas} tras dormir 1 ms), {ayudantes} ayudantes, {:?}", t_total.elapsed());
}
