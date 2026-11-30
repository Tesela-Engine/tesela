//! El tramo completo: fase A (tallo hasta el primer depthwise de stride 4), compuerta SE, fase B (hasta el
//! depthwise de stride 8 que precede al segundo SE), con bandas repartidas entre hilos.
use crate::ejec::{Ctx, Hilo, SalidaBanda};
use crate::pesos::Pesos;
use crate::plan::{Niveles, Topologia, fase_a, fase_b};
use nucleo::{ErrorMotor, Resultado};
use rutinas::{BLOQUE, Buf64, bloques};

#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Hilos = bandas de filas (cada hilo recorre su banda de arriba abajo).
    pub hilos: usize,
    /// Filas del final primario por franja en la fase A (stride 4) y en la B (stride 8); 0 = la banda entera
    /// de una vez (equivale a ejecutar capa por capa con las mismas rutinas).
    pub franja_a: usize,
    pub franja_b: usize,
}

impl Config {
    pub fn capa_por_capa(hilos: usize) -> Config {
        Config { hilos, franja_a: 0, franja_b: 0 }
    }
}

struct Se {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    alfa: f32,
    beta: f32,
}

impl Se {
    fn nuevo(p: &Pesos, fc1: &str, fc2: &str, hs: &str, c: usize, r: usize) -> Resultado<Se> {
        let (a, b) = (p.conv_forma(fc1, [r, c, 1, 1])?, p.conv_forma(fc2, [c, r, 1, 1])?);
        let (alfa, beta) = p.hard_sigmoid(hs)?;
        Ok(Se { w1: a.pesos.clone(), b1: a.sesgo.clone(), w2: b.pesos.clone(), b2: b.sesgo.clone(), alfa, beta })
    }

    /// Media por canal → FC+ReLU → FC → HardSigmoid. Devuelve (medias, compuerta rellenada a bloques·16 con ceros).
    fn compuerta(&self, sumas: &[f64], filas: usize, pix: usize, c: usize) -> (Vec<f32>, Vec<f32>) {
        let r = self.b1.len();
        let cp = bloques(c) * BLOQUE;
        let mut media = vec![0.0f64; c];
        for f in 0..filas {
            for (k, m) in media.iter_mut().enumerate() {
                *m += sumas[f * cp + k];
            }
        }
        let media: Vec<f32> = media.iter().map(|m| (m / pix as f64) as f32).collect();
        let z: Vec<f64> = (0..r)
            .map(|j| ((0..c).map(|k| self.w1[j * c + k] as f64 * media[k] as f64).sum::<f64>() + self.b1[j] as f64).max(0.0))
            .collect();
        let mut g = vec![0.0f32; cp];
        for (k, gk) in g.iter_mut().enumerate().take(c) {
            let y = (0..r).map(|j| self.w2[k * r + j] as f64 * z[j]).sum::<f64>() + self.b2[k] as f64;
            *gk = (self.alfa as f64 * y + self.beta as f64).clamp(0.0, 1.0) as f32;
        }
        (media, g)
    }
}

pub struct Tramo {
    pub niv: Niveles,
    cfg: Config,
    prec: rutinas::Precision,
    a: Topologia,
    b: Topologia,
    se: Se,
    bandas_a: Vec<(usize, usize)>,
    bandas_b: Vec<(usize, usize)>,
    hilos_a: Vec<Hilo>,
    hilos_b: Vec<Hilo>,
    dw0: Buf64,
    add33: Buf64,
    dw3: Buf64,
    sumas1: Vec<f64>,
    sumas3: Vec<f64>,
    medias1: Vec<f32>,
    medias3: Vec<f32>,
    compuerta: Vec<f32>,
    /// Duración de la última ejecución: fase A, compuerta SE y fase B (segundos).
    pub tiempos: [f64; 3],
}

fn bandas(filas: usize, n: usize) -> Vec<(usize, usize)> {
    let n = n.clamp(1, filas.max(1));
    (0..n).map(|i| (filas * i / n, filas * (i + 1) / n)).collect()
}

fn partir<'a, T>(buf: &'a mut [T], nplanos: usize, filas: usize, fila_len: usize, lim: &[usize]) -> Vec<Vec<&'a mut [T]>> {
    let mut out: Vec<Vec<&mut [T]>> = (0..lim.len() - 1).map(|_| Vec::new()).collect();
    for plano in buf.chunks_mut(filas * fila_len).take(nplanos) {
        let mut resto = plano;
        for b in 0..lim.len() - 1 {
            let (a, r) = resto.split_at_mut((lim[b + 1] - lim[b]) * fila_len);
            out[b].push(a);
            resto = r;
        }
    }
    out
}

/// Destino completo de un final: tensor NCHWc16 `[cb][h][w][16]` y, si aplica, tabla de sumas `[h][cb·16]`.
struct Destino<'a> {
    buf: &'a mut [f32],
    sumas: Option<&'a mut [f64]>,
}

fn correr_fase(topo: &Topologia, hilos: &mut [Hilo], bandas: &[(usize, usize)], ctx: &Ctx, franja: usize, destinos: Vec<Destino>) -> Resultado<()> {
    let nb = bandas.len();
    let mut por_banda: Vec<Vec<SalidaBanda>> = (0..nb).map(|_| Vec::new()).collect();
    for (f, d) in topo.finales.iter().zip(destinos) {
        let t = &topo.tens[f.ten];
        let mut lim: Vec<usize> = bandas.iter().map(|b| (b.0 * f.mult).min(t.h)).collect();
        lim.push(t.h);
        let planos = partir(d.buf, t.cb(), t.h, t.w * BLOQUE, &lim);
        let mut sumas = d.sumas.map(|s| partir(s, 1, t.h, t.cb() * BLOQUE, &lim));
        for (b, dst) in planos.into_iter().enumerate() {
            let s = sumas.as_mut().map(|v| std::mem::take(&mut v[b]).into_iter().next().unwrap_or_default());
            por_banda[b].push(SalidaBanda { lo: lim[b], hi: lim[b + 1], dst, sumas: s });
        }
    }
    if nb == 1 {
        return hilos[0].banda(topo, ctx, &mut por_banda[0], franja);
    }
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for (i, (h, mut sal)) in hilos.iter_mut().zip(por_banda).enumerate() {
            hs.push(sc.spawn(move || {
                rutinas::fijar_hilo(i);
                h.banda(topo, ctx, &mut sal, franja)
            }));
        }
        let mut res = Ok(());
        for j in hs {
            let r = j.join().unwrap_or_else(|_| Err(ErrorMotor::Ejecucion("un hilo de banda entró en pánico".into())));
            if res.is_ok() {
                res = r;
            }
        }
        res
    })
}

impl Tramo {
    pub fn nuevo(p: &Pesos, h: usize, w: usize, cfg: Config) -> Resultado<Tramo> {
        Self::nuevo_con(p, h, w, cfg, rutinas::Precision::F32)
    }

    /// Como `nuevo`, con la precisión de las convoluciones densas (tallo y depthwise siguen en f32).
    pub fn nuevo_con(p: &Pesos, h: usize, w: usize, cfg: Config, prec: rutinas::Precision) -> Resultado<Tramo> {
        if h < 8 || w < 8 {
            return Err(ErrorMotor::Entrada(format!("imagen de {h}x{w} demasiado chica")));
        }
        let niv = Niveles::nuevos(h, w);
        let (a, b) = (fase_a(p, &niv)?, fase_b(p, &niv)?);
        let bandas_a = bandas(niv.h4, cfg.hilos);
        let bandas_b = bandas(niv.h8, cfg.hilos);
        let caps_a = a.capacidades(&bandas_a, cfg.franja_a);
        let caps_b = b.capacidades(&bandas_b, cfg.franja_b);
        let hilos_a = bandas_a.iter().map(|_| Ok(Hilo::nuevo(&a, &caps_a)?.con_precision(prec))).collect::<Resultado<_>>()?;
        let hilos_b = bandas_b.iter().map(|_| Ok(Hilo::nuevo(&b, &caps_b)?.con_precision(prec))).collect::<Resultado<_>>()?;
        let se = Se::nuevo(p, "Conv.6", "Conv.7", "HardSigmoid.0", 32, 8)?;
        let (c4, c8) = (niv.h4 * niv.w4, niv.h8 * niv.w8);
        Ok(Tramo {
            niv,
            cfg,
            prec,
            a,
            b,
            se,
            bandas_a,
            bandas_b,
            hilos_a,
            hilos_b,
            dw0: Buf64::probar_sin_iniciar(2 * c4 * BLOQUE).map_err(crate::ejec::sin_memoria)?,
            add33: Buf64::probar_sin_iniciar(2 * c4 * BLOQUE).map_err(crate::ejec::sin_memoria)?,
            dw3: Buf64::probar_sin_iniciar(3 * c8 * BLOQUE).map_err(crate::ejec::sin_memoria)?,
            sumas1: rutinas::memoria::ceros(niv.h4 * 32).map_err(crate::ejec::sin_memoria)?,
            sumas3: rutinas::memoria::ceros(niv.h8 * 48).map_err(crate::ejec::sin_memoria)?,
            medias1: vec![],
            medias3: vec![],
            compuerta: vec![],
            tiempos: [0.0; 3],
        })
    }

    /// Cambia el tamaño de entrada reutilizando lo que no depende de él: las instancias compiladas de cada hilo y,
    /// por la reserva de `Buf64`, la memoria de los búferes. No relee el modelo.
    pub fn redimensionar(&mut self, p: &Pesos, h: usize, w: usize) -> Resultado<()> {
        let ca: Vec<_> = self.hilos_a.iter_mut().map(|x| x.tomar_cache()).collect();
        let cb: Vec<_> = self.hilos_b.iter_mut().map(|x| x.tomar_cache()).collect();
        self.hilos_a.clear();
        self.hilos_b.clear();
        self.dw0 = Buf64::default();
        self.add33 = Buf64::default();
        self.dw3 = Buf64::default();
        let mut nuevo = Tramo::nuevo_con(p, h, w, self.cfg, self.prec)?;
        for (x, c) in nuevo.hilos_a.iter_mut().zip(ca) {
            x.poner_cache(c);
        }
        for (x, c) in nuevo.hilos_b.iter_mut().zip(cb) {
            x.poner_cache(c);
        }
        *self = nuevo;
        Ok(())
    }

    /// Bytes de búferes de franja por hilo (fase A, fase B) del hilo con más.
    pub fn bytes_por_hilo(&self) -> (usize, usize) {
        (self.hilos_a.iter().map(|h| h.bytes()).max().unwrap_or(0), self.hilos_b.iter().map(|h| h.bytes()).max().unwrap_or(0))
    }

    /// FLOP del tramo (convoluciones, 2 por MAC) y bytes mínimos que cruzan la RAM: imagen leída, dw0 escrito y leído,
    /// Add.33 y dw3 escritos.
    pub fn costo(&self) -> (f64, f64) {
        let mut fl = 0.0f64;
        for t in [&self.a, &self.b] {
            for n in &t.nodos {
                if n.capa == usize::MAX {
                    continue;
                }
                let c = &t.capas[n.capa];
                let o = &t.tens[n.sal];
                let por_px = c.geom.kh * c.geom.kw * if c.dw { 1 } else { c.geom.cin };
                fl += 2.0 * (o.h * o.w * c.geom.cout * por_px) as f64;
            }
        }
        let n = self.niv;
        let bytes = 4.0 * (3 * n.h * n.w + 2 * (32 * n.h4 * n.w4) + 32 * n.h4 * n.w4 + 48 * n.h8 * n.w8) as f64;
        (fl, bytes)
    }

    /// Perfil por nodo (suma de todos los hilos) acumulado desde la última llamada: (nombre, segundos). Se pone a cero
    /// al leerlo. Con varios hilos la suma supera el tiempo de pared.
    pub fn perfil(&mut self) -> Vec<(String, f64)> {
        let mut v = Vec::new();
        let mut extra = Vec::new();
        for (topo, hilos) in [(&self.a, &mut self.hilos_a), (&self.b, &mut self.hilos_b)] {
            for (k, n) in topo.nodos.iter().enumerate() {
                let t: f64 = hilos.iter().map(|h| h.t_nodos[k]).sum();
                v.push((n.nombre.to_string(), t));
            }
            for h in hilos.iter_mut() {
                h.t_nodos.iter_mut().for_each(|x| *x = 0.0);
            }
            let tf = hilos.iter_mut().filter_map(|h| h.t_frente()).fold([0.0f64; 4], |mut acc, t| {
                acc.iter_mut().zip(t).for_each(|(a, b)| *a += b);
                acc
            });
            if tf.iter().sum::<f64>() > 0.0 {
                for (n, t) in ["Frente.imagen", "Frente.Conv0", "Frente.Conv1+2", "Frente.Conv3"].into_iter().zip(tf) {
                    extra.push((n.to_string(), t));
                }
            }
        }
        v.extend(extra);
        v
    }

    /// GFLOP por nodo (mismo orden que ), de la imagen completa.
    pub fn flops_nodos(&self) -> Vec<f64> {
        let mut v = Vec::new();
        for t in [&self.a, &self.b] {
            for n in &t.nodos {
                if n.capa == usize::MAX {
                    v.push(0.0);
                    continue;
                }
                let c = &t.capas[n.capa];
                let o = &t.tens[n.sal];
                v.push(2.0 * (o.h * o.w * c.geom.cout * c.geom.kh * c.geom.kw * if c.dw { 1 } else { c.geom.cin }) as f64 / 1e9);
            }
        }
        v
    }

    pub fn config(&self) -> Config {
        self.cfg
    }

    /// Ejecuta el tramo sobre la imagen NCHW plana (3·H·W).
    pub fn ejecutar(&mut self, x: &[f32]) -> Resultado<()> {
        self.ejecutar_con(x, None)
    }

    /// Como `ejecutar`, con un punto de control por franja y entre fases; cortado, el error es `ejec::CORTADO` y
    /// el tramo sigue utilizable (cada corrida empieza de cero).
    pub fn ejecutar_con(&mut self, x: &[f32], corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        self.ejecutar_fuente(x, &[], [[0.0; 3]; 2], false, corte)
    }

    /// Hay frente vectorizado y puede leer la imagen u8 cruda con la normalización plegada.
    pub fn admite_u8(&self) -> bool {
        self.a.frente.is_some()
    }

    /// Ejecuta sobre la imagen BGR u8 HWC (3·H·W bytes) normalizando al leerla; `norm = [media, desv]`. Exige `admite_u8`.
    pub fn ejecutar_u8(&mut self, img: &[u8], norm: [[f32; 3]; 2]) -> Resultado<()> {
        self.ejecutar_u8_con(img, norm, None)
    }

    /// `ejecutar_u8` con corte (ver `ejecutar_con`).
    pub fn ejecutar_u8_con(&mut self, img: &[u8], norm: [[f32; 3]; 2], corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        if !self.a.frente.is_some() {
            return Err(ErrorMotor::Entrada("este tamaño no tiene frente vectorizado: normalizar primero".into()));
        }
        self.ejecutar_fuente(&[], img, norm, false, corte)
    }

    /// Como `ejecutar_u8` con la imagen en gris (H·W bytes, R=G=B): mismos bits que la BGR con los tres canales iguales.
    pub fn ejecutar_gris(&mut self, img: &[u8], norm: [[f32; 3]; 2]) -> Resultado<()> {
        self.ejecutar_gris_con(img, norm, None)
    }

    /// `ejecutar_gris` con corte (ver `ejecutar_con`).
    pub fn ejecutar_gris_con(&mut self, img: &[u8], norm: [[f32; 3]; 2], corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        if !self.a.frente.is_some() {
            return Err(ErrorMotor::Entrada("este tamaño no tiene frente vectorizado: normalizar primero".into()));
        }
        self.ejecutar_fuente(&[], img, norm, true, corte)
    }

    fn ejecutar_fuente(&mut self, x: &[f32], img8: &[u8], norm: [[f32; 3]; 2], gris: bool, corte: Option<&rutinas::Corte<'_>>) -> Resultado<()> {
        let n = self.niv;
        let largo = if img8.is_empty() { x.len() } else { img8.len() };
        let esperado = if gris { n.h * n.w } else { 3 * n.h * n.w };
        if largo != esperado {
            return Err(ErrorMotor::Entrada(format!("la imagen tiene {largo} valores y se esperaban {esperado}")));
        }
        let t0 = std::time::Instant::now();
        self.sumas1.fill(0.0);
        self.sumas3.fill(0.0);
        let ctx = Ctx { x, img8, norm, ext: &[], compuerta: &[], corte };
        let d = vec![Destino { buf: self.dw0.como_mut(), sumas: Some(&mut self.sumas1) }];
        correr_fase(&self.a, &mut self.hilos_a, &self.bandas_a, &ctx, self.cfg.franja_a, d)?;
        let t1 = std::time::Instant::now();
        let (m, g) = self.se.compuerta(&self.sumas1, n.h4, n.h4 * n.w4, 32);
        self.medias1 = m;
        self.compuerta = g;
        let t2 = std::time::Instant::now();
        let ctx = Ctx { x, img8, norm, ext: self.dw0.como_ref(), compuerta: &self.compuerta, corte };
        let d = vec![Destino { buf: self.dw3.como_mut(), sumas: Some(&mut self.sumas3) }, Destino { buf: self.add33.como_mut(), sumas: None }];
        correr_fase(&self.b, &mut self.hilos_b, &self.bandas_b, &ctx, self.cfg.franja_b, d)?;
        let (m, _) = self.sumas3_a_medias(n.h8 * n.w8);
        self.medias3 = m;
        let t3 = std::time::Instant::now();
        self.tiempos = [(t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), (t3 - t2).as_secs_f64()];
        Ok(())
    }

    fn sumas3_a_medias(&self, pix: usize) -> (Vec<f32>, ()) {
        let mut m = vec![0.0f64; 48];
        for f in 0..self.niv.h8 {
            for (k, v) in m.iter_mut().enumerate() {
                *v += self.sumas3[f * 48 + k];
            }
        }
        (m.iter().map(|v| (v / pix as f64) as f32).collect(), ())
    }

    /// depthwise_conv2d.0.0, NCHWc16 `[2][h4][w4][16]`.
    pub fn dw0(&self) -> &[f32] {
        self.dw0.como_ref()
    }
    /// ReduceMean.1 (32 valores).
    pub fn medias1(&self) -> &[f32] {
        &self.medias1
    }
    /// Add.33, NCHWc16 `[2][h4][w4][16]` (la toma del FPN).
    pub fn add33(&self) -> &[f32] {
        self.add33.como_ref()
    }
    /// depthwise_conv2d.3.0, NCHWc16 `[3][h8][w8][16]`.
    pub fn dw3(&self) -> &[f32] {
        self.dw3.como_ref()
    }
    /// Bytes de los tres tensores que el tramo entrega (informe de memoria).
    pub fn bytes_dw0(&self) -> usize {
        self.dw0.como_ref().len() * 4
    }
    pub fn bytes_add33(&self) -> usize {
        self.add33.como_ref().len() * 4
    }
    pub fn bytes_dw3(&self) -> usize {
        self.dw3.como_ref().len() * 4
    }
    /// ReduceMean.3 (48 valores).
    pub fn medias3(&self) -> &[f32] {
        &self.medias3
    }
}
