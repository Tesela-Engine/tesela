//! Robustez: `atencion_teselas` con el empaque compartido contra las tres etapas y contra la
//! ruta por tesela (`tope_emp = 0`), el empaque deduplicado, el corte y lo que queda retenido.
use rutinas::atencion::{GeomAtencion, MAX_EMPAQUE, atencion_teselas, atencion_teselas_tope, bytes_empaque};
use rutinas::{Corte, Epilogo, ErrorRutinas, ancho_panel_actual, estado_reserva, sgemm_lote_vista, softmax_filas_f32_h, vaciar_reserva};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

static SERIE: Mutex<()> = Mutex::new(());
const CENTINELA: u32 = 0x7fc1_2345;

struct Az(u64);
impl Az {
    fn s(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn u(&mut self, n: usize) -> usize {
        (self.s() >> 33) as usize % n
    }
    fn de(&mut self, l: &[usize]) -> usize {
        l[self.u(l.len())]
    }
    fn f(&mut self, raros: bool) -> f32 {
        let x = ((self.s() >> 40) as u32 as f32 / 16777216.0 - 0.5) * 8.0;
        if raros {
            match self.u(40) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 0.0,
                4 => -0.0,
                5 => 1e-42,
                6 => f32::MAX,
                7 => f32::from_bits(0xff80_0001),
                _ => x,
            }
        } else {
            x
        }
    }
    fn v(&mut self, n: usize, raros: bool) -> Vec<f32> {
        (0..n).map(|_| self.f(raros)).collect()
    }
}

type Lote = Vec<(usize, usize, usize, usize)>;

/// Tres etapas por elemento: S entera con el mismo kernel, Softmax y ·V. Es la ruta que dan los nodos sin fundir.
fn tres(g: GeomAtencion, lote: &Lote, q: &[f32], k: &[f32], v: &[f32], sal: &mut [f32], epi: Option<Epilogo>) {
    let GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo } = g;
    for &(oq, ok, ov, oo) in lote {
        let (mut s, mut p, mut o) = (vec![0f32; m * n], vec![0f32; m * n], vec![0f32; m * dv]);
        sgemm_lote_vista(m, n, dh, &[(oq, ok, 0)], q, ldq, k, ldk, true, &mut s, n, 1, epi).unwrap();
        softmax_filas_f32_h(&s, &mut p, n, 1, 1 << 14);
        sgemm_lote_vista(m, dv, n, &[(0, ov, 0)], &p, n, v, ldv, false, &mut o, dv, 1, None).unwrap();
        for i in 0..m {
            sal[oo + i * ldo..][..dv].copy_from_slice(&o[i * dv..][..dv]);
        }
    }
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}

/// Geometría, lote y tamaños exactos: `q`, `k`, `v` y `out` terminan justo en el último elemento leído o escrito.
fn sorteo(r: &mut Az) -> (GeomAtencion, Lote, usize, usize, usize, usize, usize) {
    let m = r.de(&[1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 129, 200]);
    let n = r.de(&[2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 96, 97, 128, 129, 160]);
    let dh = r.de(&[1, 2, 3, 5, 8, 15, 16, 17, 31, 32, 33, 64, 65, 129, 130, 300]);
    let dv = r.de(&[2, 3, 5, 8, 15, 16, 17, 31, 32, 33, 47, 64, 65, 97]);
    let l = r.de(&[1, 1, 2, 2, 3, 6, 8]);
    let vistas = |r: &mut Az, largo: usize, d: usize| -> (usize, Vec<usize>) {
        // (paso de fila, desplazamiento por elemento): contiguo, entrelazado, con holgura, compartido y pasos raros
        match r.u(7) {
            0 => (d, (0..l).map(|e| e * largo * d).collect()),
            1 => (l * d, (0..l).map(|e| e * d).collect()),
            2 => (d + 3, (0..l).map(|e| 5 + e * largo * (d + 3)).collect()),
            3 => (d, vec![0; l]),
            4 => (1, (0..l).map(|e| e * 7).collect()),
            5 => (0, (0..l).map(|e| e).collect()),
            _ => (2 * d + 1, vec![1; l]),
        }
    };
    let (ldq, oq) = vistas(r, m, dh);
    let (ldk, ok) = vistas(r, n, dh);
    let (ldv, ov) = vistas(r, n, dv);
    let (ldo, oo): (usize, Vec<usize>) = match r.u(3) {
        0 => (dv, (0..l).map(|e| e * m * dv).collect()),
        1 => (l * dv, (0..l).map(|e| e * dv).collect()),
        _ => (dv + 2, (0..l).map(|e| 3 + e * m * (dv + 2)).collect()),
    };
    let lote: Lote = (0..l).map(|e| (oq[e], ok[e], ov[e], oo[e])).collect();
    let fin = |o: &[usize], filas: usize, ld: usize, a: usize| o.iter().map(|&x| x + (filas - 1) * ld + a).max().unwrap();
    let (lq, lk, lv, ls) = (fin(&oq, m, ldq, dh), fin(&ok, n, ldk, dh), fin(&ov, n, ldv, dv), fin(&oo, m, ldo, dv));
    (GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo }, lote, lq, lk, lv, ls, r.de(&[1, 2, 3, 8, 16, 32, 40, 64, 128]))
}

/// Tres rutas, mismos bits en TODO `out` (también lo que no se debe tocar): empaque, ruta vieja y tres etapas.
#[test]
fn azar_tres_rutas_mismos_bits() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let iters: usize = std::env::var("TESELA_EMPAQUE_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(3000);
    let semilla: u64 = std::env::var("TESELA_EMPAQUE_SEMILLA").ok().and_then(|s| s.parse().ok()).unwrap_or(0x9E37_79B9);
    let mut r = Az(semilla);
    let (mut por_emp, mut con_raros, mut distintos, mut distintos_num, mut emp_vs_vieja) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for it in 0..iters {
        let (g, lote, lq, lk, lv, ls, filas) = sorteo(&mut r);
        let raros = r.u(3) == 0;
        con_raros += raros as usize;
        let (q, k, v) = (r.v(lq, raros), r.v(lk, raros), r.v(lv, raros));
        let hilos = r.de(&[1, 2, 4, 8, 16]);
        let esc = match r.u(6) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => 0.0,
            _ => 0.125,
        };
        let epi_f = move |_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x *= esc);
        let epi: Option<Epilogo> = if r.u(4) == 0 { None } else { Some(&epi_f) };
        let cent = f32::from_bits(CENTINELA);
        let mut s0 = vec![cent; ls];
        tres(g, &lote, &q, &k, &v, &mut s0, epi);
        let (mut s1, mut s2) = (vec![cent; ls], vec![cent; ls]);
                atencion_teselas(g, &lote, &q, &k, &v, &mut s1, filas, hilos, epi, None).unwrap();
        por_emp += bytes_empaque(g, &lote, filas).is_some() as usize;
        atencion_teselas_tope(g, &lote, &q, &k, &v, &mut s2, filas, hilos, epi, None, 0).unwrap();
        if bits(&s0) != bits(&s1) || bits(&s2) != bits(&s1) {
            distintos += 1;
            let dif: Vec<usize> = (0..ls).filter(|&i| s0[i].to_bits() != s1[i].to_bits() || s2[i].to_bits() != s1[i].to_bits()).collect();
            let num = dif.iter().filter(|&&i| !(s0[i].is_nan() && s1[i].is_nan() && s2[i].is_nan())).count();
            let vs: usize = (0..ls).filter(|&i| s2[i].to_bits() != s1[i].to_bits()).count();
            distintos_num += (num > 0) as usize;
            emp_vs_vieja += vs;
            eprintln!("it {it}: {g:?} lote {lote:?} filas {filas} hilos {hilos} raros {raros} esc {esc}: {} difieren, {num} no son NaN en las tres, empaque vs vieja {vs}", dif.len());
            for &i in dif.iter().take(4) {
                eprintln!("   [{i}] tres {:08x} empaque {:08x} vieja {:08x}", s0[i].to_bits(), s1[i].to_bits(), s2[i].to_bits());
            }
        }
    }
    eprintln!("azar: {iters} casos, {por_emp} por empaque, {con_raros} con NaN/Inf, {distintos} con bits distintos, {distintos_num} con valores distintos, empaque vs vieja {emp_vs_vieja} elementos, isa {:?}", rutinas::isa());
    assert_eq!(distintos_num, 0);
    assert_eq!(emp_vs_vieja, 0);
    assert!(por_emp > iters / 4);
}


fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// K y V compartidas por todo el lote (una K 2D contra una Q en lote): un solo panel, no uno por elemento, y el tope se
/// mide con ese tamaño; sin compartir, uno por elemento.
#[test]
fn kv_compartidas_se_empaquetan_una_vez() {
    let (m, n, dh, dv, l) = (200usize, 480usize, 2usize, 2usize, 1024usize);
    let g = GeomAtencion { m, n, dh, dv, ldq: dh, ldk: dh, ldv: dv, ldo: dv };
    let lote: Lote = (0..l).map(|e| (e * m * dh, 0, 0, e * m * dv)).collect();
    let a = ancho_panel_actual();
    let un_k = n.div_ceil(a) * a * dh * 4;
    let un_v = dv.div_ceil(a) * a * n * 4;
    let b = bytes_empaque(g, &lote, 64).expect("hay varias teselas por cabeza");
    eprintln!("K+V compartidas, lote {l}: {b} B (un par = {} B)", un_k + un_v);
    assert!(b < 2 * (un_k + un_v) + 256, "el panel compartido se empaquetó más de una vez: {b} B");
    let lote2: Lote = (0..l).map(|e| (e * m * dh, e * n * dh, e * n * dv, e * m * dv)).collect();
    let b2 = bytes_empaque(g, &lote2, 64).unwrap();
    assert!(b2 >= l * (un_k + un_v), "{b2}");
}

/// Con una sola tesela por cabeza nadie comparte el panel: no se empaqueta (3.2x más lento con L 1024 en el A/B de la
/// revisión).
#[test]
fn una_tesela_por_cabeza_no_empaqueta() {
    let g = GeomAtencion { m: 9, n: 480, dh: 2, dv: 2, ldq: 2, ldk: 2, ldv: 2, ldo: 2 };
    let lote: Lote = (0..1024).map(|e| (e * 18, 0, 0, e * 18)).collect();
    assert_eq!(bytes_empaque(g, &lote, 64), None);
    let g = GeomAtencion { m: 64, ..g };
    assert_eq!(bytes_empaque(g, &lote, 64), None);
    let g = GeomAtencion { m: 65, ..g };
    assert!(bytes_empaque(g, &lote, 64).is_some());
}

/// El tope que pasa el llamador manda: por debajo del plan, cada tesela empaqueta lo suyo y los bits son los mismos.
#[test]
fn tope_del_llamador_cambia_de_ruta_con_los_mismos_bits() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (m, n, dh, dv, l) = (200usize, 256usize, 32usize, 32usize, 6usize);
    let g = GeomAtencion { m, n, dh, dv, ldq: l * dh, ldk: l * dh, ldv: l * dv, ldo: l * dv };
    let lote: Lote = (0..l).map(|e| (e * dh, e * dh, e * dv, e * dv)).collect();
    let mut r = Az(5);
    let (q, k, v) = (r.v(m * l * dh, false), r.v(n * l * dh, false), r.v(n * l * dv, false));
    let plan = bytes_empaque(g, &lote, 64).unwrap();
    let mut s0 = vec![0f32; m * l * dv];
    tres(g, &lote, &q, &k, &v, &mut s0, None);
    for tope in [0, plan - 1, plan, MAX_EMPAQUE] {
        let mut s = vec![0f32; m * l * dv];
        atencion_teselas_tope(g, &lote, &q, &k, &v, &mut s, 64, 8, None, None, tope).unwrap();
        assert_eq!(bits(&s0), bits(&s), "tope {tope}");
    }
}

/// El corte vencido se mira también en la fase de empaque (no solo en las teselas).
#[test]
fn corte_vencido_en_el_empaque() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (m, n, dh, dv) = (130usize, 2048usize, 4096usize, 4096usize);
    let g = GeomAtencion { m, n, dh, dv, ldq: dh, ldk: dh, ldv: dv, ldo: dv };
    let (q, k, v) = (vec![0.5f32; m * dh], vec![0.25f32; n * dh], vec![0.125f32; n * dv]);
    let mut s = vec![0f32; m * dv];
    let band = AtomicBool::new(true);
    let corte = Corte { bandera: Some(&band), plazo: None };
    for _ in 0..3 {
        let r = atencion_teselas(g, &[(0, 0, 0, 0)], &q, &k, &v, &mut s, 64, 8, None, Some(&corte));
        assert_eq!(r, Err(ErrorRutinas::Cortado));
    }
}

/// Retener lo mínimo: un temporal de empaque de más de 16 MiB no se queda en la reserva al volver, y la cuenta de
/// bloques en uso vuelve a lo de antes.
#[test]
fn temporal_grande_no_queda_en_la_reserva() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (m, n, dh, dv) = (130usize, 2048usize, 4096usize, 4000usize);
    let g = GeomAtencion { m, n, dh, dv, ldq: dh, ldk: dh, ldv: dv, ldo: dv };
    let (q, k, v) = (vec![0.5f32; m * dh], vec![0.25f32; n * dh], vec![0.125f32; n * dv]);
    let mut s = vec![0f32; m * dv];
    let b = bytes_empaque(g, &[(0, 0, 0, 0)], 64).expect("plan");
    assert!(b > (16 << 20) && b <= MAX_EMPAQUE, "{b}");
    vaciar_reserva();
    let antes = estado_reserva();
    atencion_teselas(g, &[(0, 0, 0, 0)], &q, &k, &v, &mut s, 64, 8, None, None).unwrap();
    let despues = estado_reserva();
    eprintln!("retenido: libres {} -> {} B, en uso {} -> {}", antes.1, despues.1, antes.0, despues.0);
    assert_eq!(despues.0, antes.0, "la cuenta de bloques en uso cambió");
    assert!(despues.1 < (4 << 20), "quedaron {} B libres en la reserva", despues.1);
}

/// Un temporal chico sí se recicla (pedir páginas nuevas en cada llamada solo se evita donde cuesta).
#[test]
fn temporal_chico_se_recicla() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (m, n, dh, dv, l) = (200usize, 1500usize, 64usize, 64usize, 6usize);
    let g = GeomAtencion { m, n, dh, dv, ldq: l * dh, ldk: l * dh, ldv: l * dv, ldo: l * dv };
    let lote: Lote = (0..l).map(|e| (e * dh, e * dh, e * dv, e * dv)).collect();
    let mut r = Az(9);
    let (q, k, v) = (r.v(m * l * dh, false), r.v(n * l * dh, false), r.v(n * l * dv, false));
    let mut s = vec![0f32; m * l * dv];
    assert!(bytes_empaque(g, &lote, 64).unwrap() <= (16 << 20));
    vaciar_reserva();
    atencion_teselas(g, &lote, &q, &k, &v, &mut s, 64, 8, None, None).unwrap();
    assert!(estado_reserva().1 > 0, "no quedó nada reciclable");
    let _ = med(vec![1.0]);
}
