//! convolución densa (`ConvDensa`: f32 NCHWc16 y NCHW, dilatación, relleno, afín posterior, residual, bf16 e
//! INT8 con afín previo) con entrada, salida, residual y vectores de la capa en búferes con página de guarda, en
//! geometrías de borde y aleatorias, en cada ISA SIMD, con uno y varios hilos y con ventana (paso entre bloques), contra
//! el respaldo escalar de la misma capa (`ejecutar_escalar`). Además, las geometrías que desbordaban los cálculos sin
//! comprobar de los núcleos y los hilos absurdos en `ejecutar_par`.
mod guarda;
use guarda::*;
use rutinas::*;

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn rango(&mut self, a: usize, b: usize) -> usize {
        a + (self.sig() % (b - a + 1) as u64) as usize
    }
    fn f(&mut self) -> f32 {
        ((self.sig() >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
    fn si(&mut self) -> bool {
        self.rango(0, 1) == 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Modo {
    F32,
    Bf16,
    Int8,
}

#[derive(Clone, Debug)]
struct Caso {
    g: Geom,
    fmt: Formato,
    dil: (usize, usize),
    h: usize,
    w: usize,
    modo: Modo,
    act: Activacion,
    antes: bool,
    res: bool,
    post: bool,
    pre: bool,
    afin: bool,
    semilla: u64,
}

fn act(r: &mut Rng) -> Activacion {
    match r.rango(0, 6) {
        0 => Activacion::Ninguna,
        1 => Activacion::Relu,
        2 => Activacion::HardSwish,
        3 => Activacion::HardSigmoid { alfa: 0.2, beta: 0.5 },
        4 => Activacion::Gelu,
        5 => Activacion::Swish,
        _ => Activacion::Acotar { min: -0.3, max: 0.4 },
    }
}

fn geom(cin: usize, cout: usize, k: (usize, usize), s: (usize, usize), p: [usize; 4]) -> Geom {
    Geom { cin, cout, kh: k.0, kw: k.1, sh: s.0, sw: s.1, pt: p[0], pl: p[1], pb: p[2], pr: p[3] }
}

fn caso_de(r: &mut Rng, g: Geom, fmt: Formato, dil: (usize, usize), h: usize, w: usize, modo: Modo) -> Caso {
    Caso { g, fmt, dil, h, w, modo, act: act(r), antes: r.si(), res: r.si(), post: r.si(), pre: r.si(), afin: r.si(), semilla: r.sig() }
}

/// Geometrías de borde fijas (1, carril±1, w < 16, h = 1, relleno > núcleo, paso > entrada, dilatación, K grande,
/// grupos de bloques de salida 1..5 y 8, canales no múltiplos de 16) más aleatorias.
fn casos_f32(r: &mut Rng) -> Vec<Caso> {
    use Formato::*;
    let mut v = Vec::new();
    let fijos: Vec<(Geom, Formato, (usize, usize), usize, usize)> = vec![
        (geom(17, 17, (1, 1), (1, 1), [0; 4]), Nchwc16, (1, 1), 1, 1),
        (geom(1, 1, (1, 1), (1, 1), [0; 4]), Nchwc16, (1, 1), 1, 13),
        (geom(15, 33, (1, 1), (1, 1), [0; 4]), Nchwc16, (1, 1), 3, 17),
        (geom(16, 16, (3, 3), (1, 1), [1; 4]), Nchwc16, (1, 1), 1, 1),
        (geom(16, 47, (3, 3), (1, 1), [0; 4]), Nchwc16, (1, 1), 3, 3),
        (geom(20, 18, (7, 7), (2, 2), [3; 4]), Nchwc16, (1, 1), 5, 5),
        (geom(5, 16, (1, 3), (1, 1), [0, 4, 0, 4]), Nchwc16, (1, 1), 1, 2),
        (geom(3, 17, (1, 1), (1, 1), [2; 4]), Nchwc16, (1, 1), 1, 4),
        (geom(3, 17, (1, 1), (1, 1), [0, 5, 0, 1]), Nchwc16, (1, 1), 1, 3),
        (geom(9, 31, (2, 2), (3, 3), [0, 6, 1, 0]), Nchwc16, (1, 1), 2, 2),
        (geom(16, 16, (1, 1), (5, 5), [0; 4]), Nchwc16, (1, 1), 3, 3),
        (geom(18, 20, (2, 3), (3, 2), [1, 0, 2, 3]), Nchwc16, (1, 1), 7, 11),
        (geom(32, 16, (3, 3), (1, 1), [2; 4]), Nchwc16, (2, 2), 9, 9),
        (geom(20, 40, (3, 3), (1, 1), [2, 3, 2, 3]), Nchwc16, (2, 3), 9, 13),
        (geom(17, 16, (3, 3), (1, 1), [5; 4]), Nchwc16, (5, 5), 11, 11),
        (geom(16, 33, (3, 3), (1, 2), [0, 7, 0, 7]), Nchwc16, (1, 7), 3, 6),
        (geom(16, 16, (3, 3), (2, 1), [4, 9, 4, 9]), Nchwc16, (4, 9), 4, 4),
        (geom(100, 20, (3, 3), (1, 1), [1; 4]), Nchwc16, (1, 1), 4, 7),
        (geom(40, 70, (3, 3), (1, 1), [1; 4]), Nchwc16, (1, 1), 3, 9),
        (geom(16, 80, (1, 1), (1, 1), [0; 4]), Nchwc16, (1, 1), 5, 5),
        (geom(16, 113, (1, 3), (1, 1), [0, 1, 0, 1]), Nchwc16, (1, 1), 2, 15),
        (geom(24, 97, (3, 1), (1, 1), [1, 0, 1, 0]), Nchwc16, (1, 1), 6, 7),
        (geom(3, 16, (3, 3), (2, 2), [1; 4]), Nchw, (1, 1), 17, 17),
        (geom(1, 17, (5, 2), (1, 1), [2, 1, 2, 1]), Nchw, (2, 2), 9, 8),
        (geom(3, 33, (1, 1), (1, 1), [0; 4]), Nchw, (1, 1), 1, 37),
        (geom(4, 5, (3, 3), (1, 1), [4; 4]), Nchw, (1, 1), 1, 1),
        (geom(2, 40, (1, 7), (1, 3), [0, 3, 0, 3]), Nchw, (1, 2), 2, 23),
    ];
    for (g, fmt, dil, h, w) in fijos {
        v.push(caso_de(r, g, fmt, dil, h, w, Modo::F32));
    }
    while v.len() < 1500 {
        let fmt = if r.rango(0, 4) == 0 { Nchw } else { Nchwc16 };
        let cin = if fmt == Nchw { r.rango(1, 5) } else { r.rango(1, 40) };
        let cout = r.rango(1, 72);
        let k = (r.rango(1, 7), r.rango(1, 7));
        let s = (r.rango(1, 4), r.rango(1, 4));
        let dil = if r.rango(0, 3) == 0 { (r.rango(1, 4), r.rango(1, 4)) } else { (1, 1) };
        let p = [r.rango(0, k.0 + 1), r.rango(0, k.1 + 1), r.rango(0, k.0 + 1), r.rango(0, k.1 + 1)];
        let (h, w) = (r.rango(1, 20), r.rango(1, 20));
        let g = geom(cin, cout, k, s, p);
        let Ok((oh, ow)) = g.salida_dil(h, w, dil) else { continue };
        if cin * cout * k.0 * k.1 * oh * ow > 400_000 {
            continue;
        }
        v.push(caso_de(r, g, fmt, dil, h, w, Modo::F32));
    }
    v
}

fn casos_bf16(r: &mut Rng) -> Vec<Caso> {
    let mut v = Vec::new();
    // nci·plano >= 2^16 floats: `ejecutar_par` convierte la entrada en paralelo dentro de su llamada (`plan_conversion`, fase 1 y barrera), con planos
    // múltiplos y no múltiplos del tramo de conversión.
    for (g, h, w) in [
        (geom(32, 16, (1, 1), (1, 1), [0; 4]), 32, 64),
        (geom(32, 17, (1, 1), (1, 1), [0; 4]), 45, 47),
        (geom(17, 16, (3, 3), (1, 1), [1; 4]), 41, 50),
        (geom(48, 40, (3, 3), (2, 2), [1; 4]), 23, 19),
        (geom(16, 16, (3, 3), (1, 1), [1; 4]), 1, 1),
        (geom(31, 70, (1, 1), (1, 1), [0; 4]), 1, 13),
    ] {
        v.push(caso_de(r, g, Formato::Nchwc16, (1, 1), h, w, Modo::Bf16));
    }
    // dilatada: bordes con relleno y dilación 2 y 4
    for (g, dil, h, w) in [(geom(32, 16, (3, 3), (1, 1), [2; 4]), (2, 2), 9, 11), (geom(16, 24, (3, 3), (1, 1), [4; 4]), (4, 4), 6, 7), (geom(17, 16, (1, 3), (1, 1), [0, 3, 0, 3]), (1, 3), 3, 5)] {
        v.push(caso_de(r, g, Formato::Nchwc16, dil, h, w, Modo::Bf16));
    }
    while v.len() < 200 {
        let cin = r.rango(16, 48);
        let cout = r.rango(1, 72);
        let k = (r.rango(1, 5), r.rango(1, 5));
        let s = (r.rango(1, 3), r.rango(1, 3));
        let p = [r.rango(0, k.0), r.rango(0, k.1), r.rango(0, k.0), r.rango(0, k.1)];
        let (h, w) = (r.rango(1, 18), r.rango(1, 18));
        let dil = if r.rango(0, 2) == 0 { (r.rango(1, 4), r.rango(1, 4)) } else { (1, 1) };
        let g = geom(cin, cout, k, s, p);
        let Ok((oh, ow)) = g.salida_dil(h, w, dil) else { continue };
        if cin * cout * k.0 * k.1 * oh * ow > 400_000 {
            continue;
        }
        v.push(caso_de(r, g, Formato::Nchwc16, dil, h, w, Modo::Bf16));
    }
    v
}

fn casos_int8(r: &mut Rng) -> Vec<Caso> {
    let mut v = Vec::new();
    // trozos de K (AVX-512: > 33 bloques; AVX2: > 132), segmentos de 192 píxeles y colas de mosaico
    for (cin, cout, h, w) in [(16, 1, 1, 1), (16, 16, 1, 25), (17, 17, 1, 7), (600, 20, 2, 5), (2200, 16, 1, 7), (48, 70, 1, 200), (33, 113, 3, 67), (100, 50, 1, 23)] {
        v.push(caso_de(r, geom(cin, cout, (1, 1), (1, 1), [0; 4]), Formato::Nchwc16, (1, 1), h, w, Modo::Int8));
    }
    while v.len() < 300 {
        let (cin, cout, h, w) = (r.rango(16, 80), r.rango(1, 72), r.rango(1, 4), r.rango(1, 40));
        v.push(caso_de(r, geom(cin, cout, (1, 1), (1, 1), [0; 4]), Formato::Nchwc16, (1, 1), h, w, Modo::Int8));
    }
    v
}

/// Mantiene vivos los búferes con guarda de los vectores de la capa durante la construcción.
fn construir(c: &Caso, lado: Lado) -> ConvDensa {
    let g = c.g;
    let mut r = Rng(c.semilla | 1);
    let pesos = aleatorio(g.cout * g.cin * g.kh * g.kw, c.semilla, lado);
    let afin = |r: &mut Rng| if c.afin { Some(r.vec(g.cout)) } else { None };
    let resto = Params { pesos: Vec::new(), sesgo: afin(&mut r), escala: afin(&mut r), desplazamiento: afin(&mut r), activacion: c.act, residual_antes: c.antes };
    let mut capa = ConvDensa::nueva_desde_pesos(g, c.fmt, &pesos, resto).expect("nueva_desde_pesos");
    if c.dil != (1, 1) {
        capa = capa.con_dilatacion(c.dil.0, c.dil.1).expect("con_dilatacion");
    }
    let posafin = |capa: ConvDensa, r: &mut Rng| {
        let (a2, b2) = (Guardado::desde(&r.vec(g.cout), lado), Guardado::desde(&r.vec(g.cout), lado));
        capa.con_posafin(&a2, &b2).expect("con_posafin")
    };
    let post_antes = c.post && r.si();
    if post_antes {
        capa = posafin(capa, &mut r);
    }
    match c.modo {
        Modo::F32 => {}
        Modo::Bf16 => {
            capa = capa.con_bf16().expect("con_bf16");
            assert!(capa.es_bf16() || !hay_bf16(), "con_bf16 no actuó con AVX512_BF16");
        }
        Modo::Int8 => {
            let q: Vec<i8> = (0..g.cout * g.cin).map(|_| (r.rango(0, 254) as i32 - 127) as i8).collect();
            let esc: Vec<f32> = (0..g.cout).map(|_| 0.002 + r.f().abs() * 0.01).collect();
            let (q, esc) = (Guardado::desde(&q, lado), Guardado::desde(&esc, lado));
            capa = capa.con_int8(&q, &esc).expect("con_int8");
            assert!(capa.es_int8() || !hay_vnni(), "con_int8 no actuó con VNNI");
            if c.pre && capa.es_int8() {
                let (a, b) = (Guardado::desde(&r.vec(g.cin), lado), Guardado::desde(&r.vec(g.cin), lado));
                capa = capa.con_preafin(&a, &b).expect("con_preafin");
            }
        }
    }
    if c.post && !post_antes {
        capa = posafin(capa, &mut r);
    }
    capa
}

/// Entrada NCHWc16 (o NCHW) con los carriles de relleno en cero, como la escriben las capas.
fn entrada(c: &Caso, semilla: u64) -> Vec<f32> {
    let x = datos(c.g.cin * c.h * c.w, semilla);
    match c.fmt {
        Formato::Nchw => x,
        Formato::Nchwc16 => {
            let mut e = vec![0.0; tam_c16(c.g.cin, c.h, c.w)];
            nchw_a_c16(&x, c.g.cin, c.h, c.w, &mut e).unwrap();
            e
        }
    }
}

/// Canales reales de una salida NCHWc16 (los carriles de relleno no son parte del contrato).
fn reales(y: &[f32], c: usize, oh: usize, ow: usize) -> Vec<f32> {
    let mut v = vec![0.0; c * oh * ow];
    c16_a_nchw(y, c, oh, ow, &mut v).unwrap();
    v
}

/// Copia `nb` planos compactos a un búfer con guarda de paso `cbs` (relleno con `relleno`), ajustado al último plano.
fn espaciado(src: &[f32], nb: usize, plano: usize, cbs: usize, lado: Lado, relleno: f32) -> Guardado<f32> {
    let mut g = Guardado::lleno((nb - 1) * cbs + plano, lado, relleno);
    for b in 0..nb {
        g[b * cbs..b * cbs + plano].copy_from_slice(&src[b * plano..(b + 1) * plano]);
    }
    g
}

fn compacto(src: &[f32], nb: usize, plano: usize, cbs: usize) -> Vec<f32> {
    (0..nb).flat_map(|b| src[b * cbs..b * cbs + plano].iter().copied()).collect()
}

/// Corre un caso en una ISA: `ejecutar`, `ejecutar_par` (3 hilos) y `ejecutar_ventana` (paso entre bloques mayor que el
/// plano), cada uno con búferes con guarda a ambos lados. Devuelve cuántas llamadas hizo.
fn correr(c: &Caso, isa: Isa, i: usize) -> (usize, &'static str) {
    let lado_capa = LADOS[i % 2];
    let capa = con_isa(isa, || construir(c, lado_capa));
    let (h, w) = (c.h, c.w);
    let (oh, ow) = capa.forma_salida(h, w).unwrap();
    let ent = entrada(c, c.semilla ^ 0x55);
    let nsal = capa.tam_salida(h, w).unwrap();
    let res = if c.res {
        let mut e = vec![0.0; nsal];
        nchw_a_c16(&datos(c.g.cout * oh * ow, c.semilla ^ 0xAA), c.g.cout, oh, ow, &mut e).unwrap();
        Some(e)
    } else {
        None
    };
    let mut yr = vec![f32::NAN; nsal];
    capa.ejecutar_escalar(h, w, &ent, &mut yr, res.as_deref()).expect("referencia");
    let rf = reales(&yr, c.g.cout, oh, ow);
    let tol = match c.modo {
        Modo::F32 => 2e-4,
        Modo::Bf16 | Modo::Int8 => 2e-3,
    };
    let modo_real = if capa.es_int8() { "int8" } else if capa.es_bf16() { "bf16" } else { "f32" };
    let desc = format!("{isa:?} {modo_real} {:?} {:?} dil{:?} {h}x{w} -> {oh}x{ow} {:?} res{} post{}", c.fmt, c.g, c.dil, c.act, c.res, c.post);
    let mut n = 0;
    for lado in LADOS {
        let e = Guardado::desde(&ent, lado);
        let rg = res.as_ref().map(|v| Guardado::desde(v, lado));
        // ejecutar
        caso(format!("ejecutar {desc} {lado:?}"));
        let mut s = Guardado::lleno(nsal, lado, f32::NAN);
        con_isa(isa, || capa.ejecutar(h, w, &e, &mut s, rg.as_deref())).unwrap();
        cerca(&reales(&s, c.g.cout, oh, ow), &rf, tol, &format!("ejecutar {desc} {lado:?}"));
        // ejecutar_par
        caso(format!("ejecutar_par {desc} {lado:?}"));
        let mut s = Guardado::lleno(nsal, lado, f32::NAN);
        con_isa(isa, || capa.ejecutar_par(h, w, &e, &mut s, rg.as_deref(), 3)).unwrap();
        cerca(&reales(&s, c.g.cout, oh, ow), &rf, tol, &format!("ejecutar_par {desc} {lado:?}"));
        // ejecutar_ventana con paso entre bloques > plano (búferes ajustados al último plano)
        let (nci, pu) = match c.fmt {
            Formato::Nchwc16 => (c.g.cin.div_ceil(16), 16),
            Formato::Nchw => (c.g.cin, 1),
        };
        let nco = c.g.cout.div_ceil(16);
        let (pe, ps) = (h * w * pu, oh * ow * 16);
        let extra = 16 * (1 + i % 3);
        let ev = espaciado(&ent, nci, pe, pe + extra, lado, f32::NAN);
        let rv = res.as_ref().map(|v| espaciado(v, nco, ps, ps + 2 * extra, lado, f32::NAN));
        let mut sv = Guardado::lleno((nco - 1) * (ps + extra) + ps, lado, f32::NAN);
        caso(format!("ejecutar_ventana {desc} {lado:?}"));
        con_isa(isa, || capa.ejecutar_ventana(h, w, &ev, pe + extra, &mut sv, ps + extra, rv.as_ref().map(|r| (&r[..], ps + 2 * extra)))).unwrap();
        let sc = compacto(&sv, nco, ps, ps + extra);
        cerca(&reales(&sc, c.g.cout, oh, ow), &rf, tol, &format!("ejecutar_ventana {desc} {lado:?}"));
        // el hueco entre bloques de la salida no se toca
        for b in 0..nco - 1 {
            assert!(sv[b * (ps + extra) + ps..(b + 1) * (ps + extra)].iter().all(|x| x.is_nan()), "ventana escribió entre bloques: {desc}");
        }
        n += 3;
    }
    (n, modo_real)
}

fn recorrer(nombre: &str, casos: &[Caso]) {
    for isa in isas_simd() {
        let (mut n, mut modos) = (0, std::collections::BTreeMap::new());
        for (i, c) in casos.iter().enumerate() {
            let (k, m) = correr(c, isa, i);
            n += k;
            *modos.entry(m).or_insert(0usize) += 1;
        }
        eprintln!("guarda_densa {nombre} {isa:?}: {} casos {modos:?}, {n} llamadas con guarda", casos.len());
    }
}

/// Copia de la heurística privada `ConvDensa::ancho_relleno` (solo para contar cuántos casos van por el plano con
/// columnas de relleno en AVX-512).
fn usa_relleno(c: &Caso) -> bool {
    let g = &c.g;
    let Ok((_, ow)) = g.salida_dil(c.h, c.w, c.dil) else { return false };
    if c.fmt != Formato::Nchwc16 || g.pl == 0 || ow < 4 {
        return false;
    }
    let ekw = c.dil.1 * (g.kw - 1) + 1;
    let lo = g.pl.div_ceil(g.sw).min(ow);
    let hi = if c.w + g.pl >= ekw { ((c.w + g.pl - ekw) / g.sw + 1).min(ow) } else { 0 };
    if ow - hi.saturating_sub(lo) < 2 {
        return false;
    }
    let utiles = (0..g.kw).flat_map(|kx| (0..ow).map(move |x| (x * g.sw + kx * c.dil.1) as isize - g.pl as isize)).filter(|&ix| ix >= 0 && (ix as usize) < c.w).count();
    utiles * 100 >= 45 * ow * g.kw
}

#[test]
fn densa_f32_con_guardas() {
    let mut r = Rng(0x0DE5_A000_1234_5678);
    let casos = casos_f32(&mut r);
    let relleno = casos.iter().filter(|c| usa_relleno(c)).count();
    let pad_mayor = casos.iter().filter(|c| c.g.pl >= c.dil.1 * (c.g.kw - 1) + 1 || c.g.pt >= c.dil.0 * (c.g.kh - 1) + 1).count();
    let dil = casos.iter().filter(|c| c.dil != (1, 1)).count();
    let nchw = casos.iter().filter(|c| c.fmt == Formato::Nchw).count();
    eprintln!("guarda_densa f32: {relleno} casos con plano de relleno (AVX-512), {pad_mayor} con relleno >= núcleo, {dil} dilatados, {nchw} NCHW");
    assert!(relleno >= 20 && pad_mayor >= 50 && dil >= 50 && nchw >= 50);
    recorrer("f32", &casos);
}

#[test]
fn densa_bf16_con_guardas() {
    if !hay_bf16() {
        eprintln!("sin AVX512_BF16: prueba omitida");
        return;
    }
    let mut r = Rng(0x0BF1_6000_8765_4321);
    recorrer("bf16", &casos_bf16(&mut r));
}

#[test]
fn densa_int8_con_guardas() {
    let mut r = Rng(0x0128_0000_1357_9BDF);
    recorrer("int8", &casos_int8(&mut r));
}

/// Reparto de canales de salida entre tareas (`ejecutar_par` con pocas filas y pesos grandes) y relleno en paralelo.
#[test]
fn densa_par_reparto_de_canales_y_relleno_con_guardas() {
    let mut r = Rng(0x0C5A_0000_2468_ACE0);
    let casos = vec![
        caso_de(&mut r, geom(64, 128, (3, 3), (1, 1), [1; 4]), Formato::Nchwc16, (1, 1), 4, 4, Modo::F32),
        caso_de(&mut r, geom(256, 256, (1, 1), (1, 1), [0; 4]), Formato::Nchwc16, (1, 1), 4, 4, Modo::F32),
        caso_de(&mut r, geom(80, 100, (3, 3), (2, 2), [1; 4]), Formato::Nchwc16, (1, 1), 7, 7, Modo::F32),
        caso_de(&mut r, geom(32, 16, (3, 3), (1, 1), [2; 4]), Formato::Nchwc16, (2, 2), 48, 48, Modo::F32),
        caso_de(&mut r, geom(64, 128, (3, 3), (1, 1), [1; 4]), Formato::Nchwc16, (1, 1), 4, 4, Modo::Bf16),
    ];
    recorrer("par", &casos);
}

fn params(cin: usize, cout: usize, kh: usize, kw: usize) -> Params {
    Params { pesos: vec![0.5; cout * cin * kh * kw], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false }
}

/// `dw·(kw-1)+1` se calculaba sin comprobar en los núcleos (y `kw·dw` en `con_dilatacion`). Con `kw = 2`,
/// `dw = usize::MAX` y `pr = usize::MAX`, `Geom::salida_dil` (que satura) daba una salida de 1x1, pero en el núcleo el
/// ancho efectivo del núcleo daba la vuelta a 0, el píxel 0 contaba como interior y la toma `kx = 1` leía el píxel -1:
/// 64 bytes antes de la entrada, desde una función segura. Ahora la geometría se rechaza.
#[test]
fn dilatacion_que_desborda_el_nucleo_efectivo_se_rechaza() {
    let g = geom(16, 16, (1, 2), (1, 1), [0, 0, 0, usize::MAX]);
    for isa in isas_simd() {
        // primero `Inicio`: la lectura del píxel -1 cae en la página de guarda
        for lado in [Lado::Inicio, Lado::Final] {
            caso(format!("dilatación desbordada {isa:?} {lado:?}"));
            let Ok(capa) = con_isa(isa, || ConvDensa::nueva(g, Formato::Nchwc16, params(16, 16, 1, 2)).and_then(|c| c.con_dilatacion(1, usize::MAX))) else {
                continue;
            };
            let e = aleatorio(48, 7, lado);
            let mut s = Guardado::lleno(16, lado, f32::NAN);
            assert!(con_isa(isa, || capa.ejecutar(1, 3, &e, &mut s, None)).is_err(), "ejecutar {isa:?} {lado:?}");
            assert!(con_isa(isa, || capa.ejecutar_par(1, 3, &e, &mut s, None, 3)).is_err(), "ejecutar_par {isa:?} {lado:?}");
            assert!(con_isa(isa, || capa.ejecutar_ventana(1, 3, &e, 48, &mut s, 16, None)).is_err(), "ejecutar_ventana {isa:?} {lado:?}");
        }
    }
}

/// Variantes: relleno o núcleo dilatado cuyo ancho/alto efectivo pasa del tope (`isize::MAX / 64`). Antes
/// `Geom::salida_dil` saturaba y los núcleos hacían las mismas cuentas en `usize`/`isize` dando la vuelta; ahora se
/// rechazan antes del `unsafe`.
#[test]
fn relleno_o_dilatacion_absurdos_se_rechazan() {
    let base = geom(16, 16, (3, 3), (1, 1), [1; 4]);
    let gs = [
        Geom { pr: usize::MAX, sw: usize::MAX / 2, ..base },
        Geom { pb: usize::MAX, sh: usize::MAX / 2, ..base },
        Geom { pl: usize::MAX - 2, sw: usize::MAX / 2, ..base },
        Geom { pt: 1 << 62, pb: 1 << 62, sh: 1 << 62, ..base },
    ];
    let mut probados = 0;
    for g in gs {
        // rechazada ya al construir (desde que `Geom::salida_dil` acota relleno y paso): también vale
        let Ok(capa) = ConvDensa::nueva(g, Formato::Nchwc16, params(16, 16, 3, 3)) else {
            probados += 1;
            continue;
        };
        // la salida que daba la geometría (saturando) antes de la corrección; desde que `Geom::salida_dil` acota
        // relleno y paso ya es un error, y la capa debe rechazarla igual en todas sus entradas
        let (oh, ow) = g.salida(3, 3).unwrap_or((1, 1));
        assert!(oh * ow <= 64, "{g:?}: {oh}x{ow}");
        for isa in isas_simd() {
            caso(format!("relleno absurdo {isa:?} {g:?}"));
            let e = aleatorio(16 * 3 * 3, 8, Lado::Inicio);
            let mut s = Guardado::lleno(16 * oh * ow, Lado::Final, f32::NAN);
            assert!(capa.forma_salida(3, 3).is_err(), "{g:?}");
            assert!(con_isa(isa, || capa.ejecutar(3, 3, &e, &mut s, None)).is_err(), "{g:?}");
            assert!(con_isa(isa, || capa.ejecutar_par(3, 3, &e, &mut s, None, 3)).is_err(), "{g:?}");
            assert!(con_isa(isa, || capa.ejecutar_ventana(3, 3, &e, 144, &mut s, 16 * oh * ow, None)).is_err(), "{g:?}");
            probados += 1;
        }
    }
    assert!(probados > 0);
    // dilatación cuyo producto `k·d` desborda: error limpio, sin pánico en debug
    let c = ConvDensa::nueva(base, Formato::Nchwc16, params(16, 16, 3, 3)).unwrap();
    assert!(c.con_dilatacion(usize::MAX, 1).is_err());
    let c = ConvDensa::nueva(base, Formato::Nchwc16, params(16, 16, 3, 3)).unwrap();
    assert!(c.con_dilatacion(1, (usize::MAX >> 1) + 1).is_err());
}

/// `hilos·4` daba la vuelta a 0 en `ejecutar_par` (1x1 lisa) y `n.div_ceil(0)` entraba en pánico.
#[test]
fn ejecutar_par_con_hilos_absurdos() {
    let mut r = Rng(0x4111_0000_0000_0001);
    for (g, h, w) in [(geom(16, 16, (1, 1), (1, 1), [0; 4]), 2, 5), (geom(16, 32, (3, 3), (1, 1), [1; 4]), 3, 4), (geom(256, 256, (1, 1), (1, 1), [0; 4]), 2, 2)] {
        let c = caso_de(&mut r, g, Formato::Nchwc16, (1, 1), h, w, Modo::F32);
        for isa in isas_simd() {
            let capa = con_isa(isa, || construir(&c, Lado::Final));
            let ent = entrada(&c, 3);
            let n = capa.tam_salida(h, w).unwrap();
            let mut y1 = vec![f32::NAN; n];
            con_isa(isa, || capa.ejecutar(h, w, &ent, &mut y1, None)).unwrap();
            for hilos in [1usize << 62, 1 << 63, usize::MAX] {
                caso(format!("hilos {hilos} {isa:?} {g:?}"));
                let mut y = vec![f32::NAN; n];
                con_isa(isa, || capa.ejecutar_par(h, w, &ent, &mut y, None, hilos)).unwrap();
                assert_eq!(y, y1, "hilos {hilos} {isa:?}");
            }
        }
    }
}
