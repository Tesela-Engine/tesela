//! Presupuesto de píxeles en vuelo.
//!
//! Cada página que entra al pipeline reserva sus píxeles (los de la imagen decodificada) hasta que termina. Una página se
//! admite solo si cabe en lo que queda del presupuesto, o si no hay ninguna otra admitida en el proceso (la página
//! gigante sola avanza). La admisión nunca espera: quien no cabe recibe un `Turno` y su página vuelve a la cola de su
//! llamada; el trabajador sigue con las líneas de las páginas en vuelo. Los turnos se atienden en orden de llegada
//! (FIFO) en todo el proceso: mientras haya alguien esperando, nadie que llegue después se le adelanta, y así la página
//! grande no pasa hambre detrás de un flujo de páginas chicas.
//!
//! El presupuesto es del proceso (`Presupuesto::global`, `TESELA_MAX_PIXELES_VUELO`) y lo comparten todas las llamadas a
//! la vez: la CLI, `Motor::procesar` desde varios hilos y `Pagina.ocr` de Python. `Reserva` y `Turno` se sueltan solos al
//! soltarse (también al desenrollar un pánico): un presupuesto no puede quedar tomado por una llamada que ya terminó.
//!
//! el libro es del proceso que lo llenó. Tras `fork()` (Linux; `multiprocessing` lo usa por defecto hasta
//! Python 3.13) el hijo heredaba las reservas y los turnos de hilos que en él no existen y que nunca los iban a soltar:
//! sus páginas no se admitían nunca, ni con plazo. El libro anota el pid; en otro proceso empieza vacío, y lo que se
//! reservó en el padre no se descuenta del libro nuevo.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// Píxeles en vuelo por defecto: dos imágenes del tope de `LEGERE_MAX_PIXELS` (150 M). Las páginas normales (A4 a 300
/// DPI, 8.7 Mpx; a 600 DPI, 35 Mpx) caben de a 6 sin esperar nunca.
pub const MAX_PIXELES_VUELO: u64 = 300_000_000;

/// Presupuesto de píxeles en vuelo compartido por las llamadas que lo usen.
pub struct Presupuesto {
    /// Píxeles como mucho (`u64::MAX` = sin tope).
    tope: u64,
    libro: Mutex<Libro>,
}

#[derive(Default)]
struct Libro {
    /// Proceso dueño de lo anotado (0 = aún nadie): en otro proceso el libro se vacía.
    pid: u32,
    /// Píxeles reservados por las páginas admitidas que no han terminado.
    usado: u64,
    /// Páginas admitidas que no han terminado.
    admitidas: usize,
    /// Turnos de las páginas que esperan, en orden de llegada.
    fila: VecDeque<u64>,
    siguiente: u64,
    /// Máximo de `usado` visto, y el mismo máximo contando solo los momentos con dos o más páginas admitidas (este
    /// segundo nunca pasa del tope: es el invariante que comprueban las pruebas).
    pico: u64,
    pico_acompanado: u64,
}

/// Estado del presupuesto para diagnóstico y pruebas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Estado {
    pub tope: u64,
    pub usado: u64,
    pub admitidas: usize,
    pub esperando: usize,
    pub pico: u64,
    pub pico_acompanado: u64,
}

impl std::fmt::Debug for Presupuesto {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Presupuesto({:?})", self.estado())
    }
}

/// Píxeles reservados por una página admitida. Al soltarse, vuelven al presupuesto.
pub struct Reserva {
    p: Arc<Presupuesto>,
    px: u64,
    /// Proceso en el que se reservó: en otro (tras `fork`) no se descuenta.
    pid: u32,
}

/// Lugar en la fila de una página que no cupo. Al soltarse sin haber sido atendido, sale de la fila: un turno que nadie
/// va a usar no puede bloquear a los que vienen detrás.
pub struct Turno {
    p: Option<Arc<Presupuesto>>,
    n: u64,
    pid: u32,
}

impl Turno {
    /// Número de llegada (menor = antes).
    pub fn numero(&self) -> u64 {
        self.n
    }
}

impl Drop for Turno {
    fn drop(&mut self) {
        if let Some(p) = self.p.take() {
            let mut l = p.libro();
            if l.pid != self.pid {
                return;
            }
            if let Some(i) = l.fila.iter().position(|&t| t == self.n) {
                l.fila.remove(i);
            }
        }
    }
}

impl Reserva {
    pub fn px(&self) -> u64 {
        self.px
    }

    /// Baja la reserva a `px` (la imagen quedó más chica, p. ej. tras la ingesta del pre). Nunca la sube.
    pub fn reducir(&mut self, px: u64) {
        if px < self.px {
            let mut l = self.p.libro();
            if l.pid == self.pid {
                l.usado -= self.px - px;
            }
            self.px = px;
        }
    }

    /// Sube la reserva a `px` si cabe en el presupuesto o si la página está sola; si no, la deja como estaba y devuelve
    /// `false` (la página falla: no se vuelve a rebotar, que podría no terminar nunca). Solo para el archivo que cambió
    /// en disco entre dos lecturas de su cabecera.: antes subía sin mirar, y cada página rebotada que se reescribía
    /// más grande pasaba del tope: hasta `en_vuelo` imágenes de `LEGERE_MAX_PIXELS` a la vez, no una.
    #[must_use]
    pub fn subir(&mut self, px: u64) -> bool {
        if px <= self.px {
            return true;
        }
        let mut l = self.p.libro();
        if l.pid != self.pid {
            return false;
        }
        let usado = l.usado.saturating_add(px - self.px);
        if l.admitidas > 1 && usado > self.p.tope {
            return false;
        }
        l.usado = usado;
        l.pico = l.pico.max(usado);
        if l.admitidas >= 2 {
            l.pico_acompanado = l.pico_acompanado.max(usado);
        }
        self.px = px;
        true
    }
}

impl Drop for Reserva {
    fn drop(&mut self) {
        let mut l = self.p.libro();
        if l.pid == self.pid {
            l.usado -= self.px;
            l.admitidas -= 1;
        }
    }
}

/// Lee `TESELA_MAX_PIXELES_VUELO`: píxeles (entero, con sufijo `M` opcional para millones); 0 = sin tope.
pub fn tope_de_valor(v: Option<&str>) -> u64 {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else { return MAX_PIXELES_VUELO };
    let (num, mult) = match s.strip_suffix(['M', 'm']) {
        Some(n) => (n.trim(), 1_000_000u64),
        None => (s, 1),
    };
    match num.parse::<u64>().ok().and_then(|n| n.checked_mul(mult)) {
        Some(0) => u64::MAX,
        Some(n) => n,
        None => MAX_PIXELES_VUELO,
    }
}

impl Presupuesto {
    /// Un presupuesto propio de `tope` píxeles (0 = sin tope).
    pub fn nuevo(tope: u64) -> Arc<Presupuesto> {
        Arc::new(Presupuesto { tope: if tope == 0 { u64::MAX } else { tope }, libro: Mutex::new(Libro::default()) })
    }

    /// El presupuesto del proceso, con el tope de `TESELA_MAX_PIXELES_VUELO` leído la primera vez.
    pub fn global() -> Arc<Presupuesto> {
        static GLOBAL: OnceLock<Arc<Presupuesto>> = OnceLock::new();
        GLOBAL.get_or_init(|| Presupuesto::nuevo(tope_de_valor(entorno::var("MAX_PIXELES_VUELO").ok().as_deref()))).clone()
    }

    pub fn tope(&self) -> u64 {
        self.tope
    }

    // Nada entra en pánico con el cerrojo tomado; si alguna vez pasara, el libro sigue siendo coherente (cada cambio es
    // una suma o una resta completa), así que se sigue usando.
    fn libro(&self) -> MutexGuard<'_, Libro> {
        let mut l = self.libro.lock().unwrap_or_else(PoisonError::into_inner);
        // se mira por página admitida o soltada, no por línea (getpid es una llamada al sistema de < 1 us)
        let pid = std::process::id();
        if l.pid != pid {
            *l = Libro { pid, ..Libro::default() };
        }
        l
    }

    pub fn estado(&self) -> Estado {
        let l = self.libro();
        Estado { tope: self.tope, usado: l.usado, admitidas: l.admitidas, esperando: l.fila.len(), pico: l.pico, pico_acompanado: l.pico_acompanado }
    }

    /// ¿Le toca a quien tiene `turno`? Sí si nadie espera y no tiene turno, o si su turno es el primero de la fila.
    fn le_toca(l: &Libro, turno: &Option<Turno>) -> bool {
        match (l.fila.front(), turno) {
            (None, _) => true,
            (Some(&f), Some(t)) => f == t.n && t.pid == l.pid,
            (Some(_), None) => false,
        }
    }

    fn sacar_turno(self: &Arc<Self>, l: &mut Libro, turno: &mut Option<Turno>) {
        match turno {
            // un turno que ya no está en la fila (no debería pasar) se vuelve a poner al final: si no, nadie lo atiende
            // un turno sacado en el proceso padre no existe en este libro: se saca uno nuevo
            Some(t) if t.pid != l.pid => {
                t.p = None;
                let n = l.siguiente;
                l.siguiente += 1;
                l.fila.push_back(n);
                *turno = Some(Turno { p: Some(self.clone()), n, pid: l.pid });
            }
            Some(t) if !l.fila.contains(&t.n) => l.fila.push_back(t.n),
            Some(_) => {}
            None => {
                let n = l.siguiente;
                l.siguiente += 1;
                l.fila.push_back(n);
                *turno = Some(Turno { p: Some(self.clone()), n, pid: l.pid });
            }
        }
    }

    /// Intenta admitir una página de `px` píxeles, sin esperar nunca. Si cabe (o si no hay ninguna admitida) y le toca,
    /// devuelve su reserva y consume el turno. Si no, la deja en la fila (`turno` queda con su lugar) y devuelve `None`.
    pub fn pedir(self: &Arc<Self>, px: u64, turno: &mut Option<Turno>) -> Option<Reserva> {
        let mut l = self.libro();
        if Self::le_toca(&l, turno) && (l.admitidas == 0 || l.usado.saturating_add(px) <= self.tope) {
            l.usado = l.usado.saturating_add(px);
            l.admitidas += 1;
            l.pico = l.pico.max(l.usado);
            if l.admitidas >= 2 {
                l.pico_acompanado = l.pico_acompanado.max(l.usado);
            }
            if let Some(mut t) = turno.take() {
                l.fila.pop_front();
                t.p = None; // ya atendido: su Drop no toca el libro
            }
            return Some(Reserva { p: self.clone(), px, pid: l.pid });
        }
        self.sacar_turno(&mut l, turno);
        None
    }

    /// Para una página de tamaño aún desconocido (un archivo sin leer): ¿vale la pena abrirla ya? Sí si le toca y queda
    /// presupuesto (o no hay ninguna admitida). Si no, la deja en la fila. Abrirla no reserva nada: la reserva se pide con
    /// `pedir` en cuanto la cabecera da las dimensiones, y si entonces no cabe la página vuelve a la cola.
    pub fn puede_abrir(self: &Arc<Self>, turno: &mut Option<Turno>) -> bool {
        let mut l = self.libro();
        if Self::le_toca(&l, turno) && (l.admitidas == 0 || l.usado < self.tope) {
            return true;
        }
        self.sacar_turno(&mut l, turno);
        false
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// lo que el libro anotó en otro proceso (el padre, antes de `fork`) no existe en este: una reserva de un hilo
    /// que aquí no corre y un turno en la fila que nadie va a atender. Antes, ninguna página se admitía nunca más.
    #[test]
    fn un_libro_de_otro_proceso_empieza_vacio() {
        let p = Presupuesto::nuevo(100);
        let mut t = None;
        std::mem::forget(p.pedir(100, &mut t).expect("cabe"));
        let mut fantasma = None;
        assert!(p.pedir(50, &mut fantasma).is_none());
        std::mem::forget(fantasma);
        let otro = std::process::id().wrapping_add(1);
        let viejo = {
            let mut l = p.libro.lock().unwrap();
            l.pid = otro; // lo anotado es «del padre»
            Turno { p: Some(p.clone()), n: *l.fila.front().unwrap(), pid: otro }
        };
        let mut t = None;
        let r = p.pedir(100, &mut t).expect("el libro del hijo empieza vacío");
        assert_eq!(p.estado(), Estado { tope: 100, usado: 100, admitidas: 1, esperando: 0, pico: 100, pico_acompanado: 0 });
        drop(viejo); // el turno del padre no toca el libro nuevo
        let mut tv = Some(Turno { p: Some(p.clone()), n: 0, pid: otro });
        assert!(p.pedir(1, &mut tv).is_none(), "ya no cabe: queda en la fila con un turno de este proceso");
        assert_eq!(tv.as_ref().map(|t| t.pid), Some(std::process::id()));
        drop(tv);
        drop(r);
        assert_eq!(p.estado().usado, 0);
        assert_eq!(p.estado().esperando, 0);
    }

    #[test]
    fn el_tope_se_lee_del_valor() {
        assert_eq!(tope_de_valor(None), MAX_PIXELES_VUELO);
        assert_eq!(tope_de_valor(Some("")), MAX_PIXELES_VUELO);
        assert_eq!(tope_de_valor(Some("12345")), 12345);
        assert_eq!(tope_de_valor(Some(" 40M ")), 40_000_000);
        assert_eq!(tope_de_valor(Some("40 m")), 40_000_000);
        assert_eq!(tope_de_valor(Some("0")), u64::MAX);
        assert_eq!(tope_de_valor(Some("-3")), MAX_PIXELES_VUELO);
        assert_eq!(tope_de_valor(Some("99999999999999999999M")), MAX_PIXELES_VUELO);
        assert_eq!(Presupuesto::nuevo(0).tope(), u64::MAX);
    }

    #[test]
    fn admite_lo_que_cabe_y_la_pagina_sola_aunque_no_quepa() {
        let p = Presupuesto::nuevo(100);
        let mut t = None;
        let a = p.pedir(60, &mut t).expect("cabe");
        assert!(t.is_none());
        let b = p.pedir(40, &mut t).expect("justo cabe");
        let mut tc = None;
        assert!(p.pedir(1, &mut tc).is_none(), "ya no cabe");
        assert!(tc.is_some(), "el que no cabe queda en la fila");
        drop((a, b));
        assert_eq!(p.estado().usado, 0);
        // la gigante sola pasa
        let g = p.pedir(1000, &mut tc).expect("sola avanza aunque pase del tope");
        assert!(tc.is_none());
        let mut td = None;
        assert!(p.pedir(1, &mut td).is_none(), "con la gigante dentro no entra nadie");
        drop(g);
        assert!(p.pedir(1, &mut td).is_some());
        let e = p.estado();
        assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0));
        assert_eq!(e.pico, 1000);
        assert!(e.pico_acompanado <= 100);
    }

    #[test]
    fn los_turnos_se_atienden_en_orden_y_nadie_se_adelanta() {
        let p = Presupuesto::nuevo(100);
        let mut libre = None;
        let a = p.pedir(90, &mut libre).unwrap();
        let (mut t1, mut t2) = (None, None);
        assert!(p.pedir(50, &mut t1).is_none());
        // una chica que sí cabría no se adelanta al que espera
        assert!(p.pedir(5, &mut t2).is_none());
        assert!(t1.as_ref().unwrap().numero() < t2.as_ref().unwrap().numero());
        let mut nueva = None;
        assert!(!p.puede_abrir(&mut nueva), "una página sin leer tampoco se adelanta");
        let t3 = nueva.unwrap().numero();
        // el segundo no pasa aunque quepa: no es su turno
        assert!(p.pedir(5, &mut t2).is_none());
        drop(a);
        let r1 = p.pedir(50, &mut t1).expect("primero de la fila");
        let r2 = p.pedir(5, &mut t2).expect("segundo");
        assert_eq!(p.estado().esperando, 0, "el turno {t3} se soltó con la página: ya no está en la fila");
        drop((r1, r2));
    }

    #[test]
    fn un_turno_soltado_sale_de_la_fila() {
        let p = Presupuesto::nuevo(10);
        let a = p.pedir(10, &mut None).unwrap();
        let (mut t1, mut t2) = (None, None);
        assert!(p.pedir(5, &mut t1).is_none());
        assert!(p.pedir(5, &mut t2).is_none());
        drop(t1); // su página terminó con error antes de admitirse
        drop(a);
        assert!(p.pedir(5, &mut t2).is_some(), "el que seguía no queda bloqueado por un turno abandonado");
        assert_eq!(p.estado().esperando, 0);
    }

    #[test]
    fn reducir_y_subir_mueven_lo_usado() {
        let p = Presupuesto::nuevo(100);
        let mut r = p.pedir(80, &mut None).unwrap();
        assert!(p.pedir(30, &mut None).is_none());
        r.reducir(20);
        r.reducir(50); // nunca sube
        assert_eq!(r.px(), 20);
        // el turno de la petición fallida se soltó con su `Option` temporal: la fila quedó vacía
        assert_eq!(p.estado().esperando, 0);
        let s = p.pedir(30, &mut None).expect("tras reducir cabe");
        assert!(!r.subir(90), "acompañada, subir no pasa del tope");
        assert_eq!((r.px(), p.estado().usado), (20, 50));
        assert!(r.subir(70), "justo cabe");
        assert_eq!(p.estado().usado, 100);
        drop(s);
        assert!(r.subir(500), "sola puede pasar del tope, como al admitirla");
        drop(r);
        assert_eq!(p.estado(), Estado { tope: 100, usado: 0, admitidas: 0, esperando: 0, pico: 500, pico_acompanado: 100 });
    }

    /// varias páginas rebotadas con su tamaño ya sabido (chico) entran juntas; si sus archivos se reescriben más
    /// grandes antes de releerlos, cada una subía su reserva sin mirar el presupuesto. Con 3 de 1 px y un tope de 300,
    /// subir las tres a 150 dejaba 450 en vuelo con tres páginas (antes; el invariante I1 roto). Ahora la que no cabe falla.
    #[test]
    fn subir_no_pasa_del_tope_con_varias_paginas() {
        let p = Presupuesto::nuevo(300);
        let mut rs: Vec<Reserva> = (0..3).map(|_| p.pedir(1, &mut None).expect("1 px cabe")).collect();
        let subidas = rs.iter_mut().map(|r| r.subir(150)).collect::<Vec<bool>>();
        let e = p.estado();
        assert!(e.usado <= e.tope && e.pico_acompanado <= e.tope, "{e:?} {subidas:?}");
        assert_eq!(subidas, [true, false, false], "la primera cabe (152), las otras no");
        drop(rs);
        assert_eq!(p.estado().usado, 0);
    }

    /// Muchos hilos piden, sueltan y abandonan turnos al azar: el invariante (con dos o más admitidas no se pasa del
    /// tope) se cumple siempre, al final no queda nada tomado, y quien insiste termina entrando siempre (sin hambre).
    #[test]
    fn estres_de_hilos_sobre_el_presupuesto() {
        let p = Presupuesto::nuevo(1000);
        let hilos: Vec<_> = (0..8u64)
            .map(|h| {
                let p = p.clone();
                std::thread::spawn(move || {
                    let mut x = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    let mut azar = move || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    let insiste = h % 2 == 0;
                    let mut admitidas = 0;
                    for _ in 0..3000 {
                        let px = match azar() % 10 {
                            0 => 1500, // más que el tope: solo entra sola
                            1..=3 => 400,
                            _ => 1 + azar() % 100,
                        };
                        let mut turno = None;
                        let mut intentos = 0u64;
                        let r = loop {
                            if let Some(r) = p.pedir(px, &mut turno) {
                                break Some(r);
                            }
                            intentos += 1;
                            if !insiste && azar() % 50 == 0 && intentos > 2 {
                                break None; // la página falló esperando: su turno se suelta
                            }
                            std::thread::yield_now();
                        };
                        if let Some(mut r) = r {
                            admitidas += 1;
                            if azar() % 4 == 0 {
                                r.reducir(px / 2);
                            }
                            std::thread::yield_now();
                        }
                        drop(turno);
                    }
                    (insiste, admitidas)
                })
            })
            .collect();
        // Con plazo: si una regla del presupuesto se rompe, los que insisten giran para siempre; la prueba debe fallar,
        // no colgarse (los mutantes M4 y M7 la colgaban sin fallar).
        let limite = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !hilos.iter().all(|h| h.is_finished()) {
            assert!(std::time::Instant::now() < limite, "algún hilo nunca entró en 60 s: {:?}", p.estado());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let r: Vec<(bool, usize)> = hilos.into_iter().map(|h| h.join().unwrap()).collect();
        let e = p.estado();
        assert_eq!((e.usado, e.admitidas, e.esperando), (0, 0, 0), "{e:?}");
        assert!(e.pico_acompanado <= 1000, "{e:?}");
        assert!(e.pico >= 1500, "alguna gigante entró sola: {e:?}");
        // los que insisten siempre terminan entrando (sin hambre), también con las gigantes; los otros abandonan a veces
        assert!(r.iter().all(|&(insiste, n)| !insiste || n == 3000), "{r:?}");
        assert!(r.iter().any(|&(insiste, n)| !insiste && n < 3000), "{r:?}");
    }
}
