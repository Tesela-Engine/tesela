//! Ejecutor: compila un modelo ONNX a un plan (pases + inferencia + operaciones resueltas) y lo corre en orden
//! topológico liberando cada tensor tras su último uso.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub mod bf16;
pub mod focus;
pub mod convtrans;
mod elemental;
mod atencion;
mod expand_abs;
mod mascaras;
mod movimiento;
mod ordenes;
pub mod fusion_elem;
mod layernorm;
pub mod fusion_roll;
mod norma_l2;
pub mod gridsample;
pub mod maxpool;
mod plazo;
mod memo_forma;
pub mod media;
pub mod rapida;
pub mod rapidas;
pub mod varias;

use ir::{Dim, Grafo, ValorId, conv1d_a_2d, plegar_constantes, quitar_constantes_sin_uso, quitar_identity};
use nucleo::{DType, ErrorMotor, Resultado, Tensor, presupuesto};
use ops_ref::{Operacion, Registro, evaluador, inferir_grafo};

/// Tope de elementos por entrada al plegar constantes.
const MAX_PLEGADO: usize = 1 << 17;

/// Plan listo para ejecutarse muchas veces.
pub struct Plan {
    pub grafo: Grafo,
    ops: Vec<Box<dyn Operacion>>,
    constantes: HashMap<ValorId, Arc<Tensor>>,
    /// Formas de los pesos que la compilación soltó por estar ya empaquetados en la capa (solo para el perfil).
    pesos_sueltos: HashMap<ValorId, Vec<usize>>,
    /// Índice del último nodo que lee cada valor (`usize::MAX` para las salidas del grafo).
    ultimo_uso: Vec<usize>,
    /// Valores que ningún nodo lee y no son salida del grafo: se sueltan al producirse.
    sin_lector: Vec<bool>,
    /// Tipos distintos del grafo y, por nodo, su índice: la cuenta por tipo no busca en un mapa en cada nodo.
    tipos: Vec<&'static str>,
    tipo_de: Vec<u16>,
    /// Qué hizo la compilación.
    pub informe: InformeCompilacion,
    doble: bool,
    /// Si está activo, `Estadisticas::por_nodo` se llena.
    pub perfilar: bool,
    /// Hilos del equipo que acompaña a cada inferencia; con 1 (o sin ruta rápida) no hay región.
    hilos_region: usize,
    /// Subgrafos que solo dependen de las formas de las entradas, memorizados entre llamadas.
    memo: Option<memo_forma::MemoForma>,
}

#[derive(Debug, Default, Clone)]
pub struct InformeCompilacion {
    pub nodos_originales: usize,
    pub identity_quitados: usize,
    pub nodos_plegados: usize,
    pub nodos_finales: usize,
    /// Cadenas Conv+afín+residual+Relu fusionadas por la ruta rápida y nodos que absorbieron.
    pub fusionados: usize,
    pub absorbidos: usize,
}

/// Estadísticas de una corrida.
#[derive(Debug, Default, Clone)]
pub struct Estadisticas {
    pub total: Duration,
    pub por_tipo: HashMap<&'static str, Duration>,
    /// Cuántos nodos de cada tipo se ejecutaron (para dividir el tiempo por tipo en costo por nodo).
    pub cuenta_por_tipo: HashMap<&'static str, usize>,
    /// Pico de bytes en tensores intermedios vivos (sin contar constantes).
    pub pico_bytes: usize,
    /// Cota inferior del pico para cualquier orden: el máximo, por nodo, de (entradas no constantes distintas + salidas).
    pub cota_bytes: usize,
    /// Un registro por nodo ejecutado, en orden (para perfilar).
    pub por_nodo: Vec<NodoStat>,
}

/// Costo medido y teórico de un nodo en una corrida.
#[derive(Debug, Clone)]
pub struct NodoStat {
    pub indice: usize,
    pub tipo: &'static str,
    pub nombre: String,
    pub dur: Duration,
    /// Llamadas al pool de hilos y tiempo dentro de ellas durante este nodo (solo con `perfilar`).
    pub llamadas_pool: u64,
    pub pool_ns: u64,
    /// FLOPs útiles.
    pub flops: f64,
    /// Bytes fundamentales: entradas, pesos y salidas, cada uno una vez.
    pub bytes: f64,
    pub forma_entrada: Vec<usize>,
    pub forma_salida: Vec<usize>,
}

/// FLOPs útiles de un nodo según el método del techo de cómputo.
fn flops_nodo(op: &ir::Op, ins: &[Option<&Tensor>], outs: &[Tensor]) -> f64 {
    let out_n = outs.first().map(|t| t.len()).unwrap_or(0) as f64;
    let dims = |i: usize| ins.get(i).and_then(|t| t.map(|t| t.forma().to_vec())).unwrap_or_default();
    match op {
        ir::Op::Conv(_) => {
            let w = dims(1);
            if w.len() == 4 { 2.0 * out_n * (w[1] * w[2] * w[3]) as f64 } else { 0.0 }
        }
        ir::Op::ConvTranspose(_) => {
            let (x, w) = (dims(0), dims(1));
            if w.len() == 4 && x.len() == 4 { 2.0 * x.iter().product::<usize>() as f64 * (w[1] * w[2] * w[3]) as f64 } else { 0.0 }
        }
        ir::Op::MatMul => {
            let a = dims(0);
            a.last().map(|&k| 2.0 * out_n * k as f64).unwrap_or(0.0)
        }
        ir::Op::BatchNormalization { .. } => 2.0 * out_n,
        ir::Op::Softmax { .. } => 5.0 * out_n,
        ir::Op::Reshape { .. } | ir::Op::Transpose { .. } | ir::Op::Squeeze { .. } | ir::Op::Unsqueeze { .. } | ir::Op::Shape { .. } | ir::Op::Slice { .. } | ir::Op::Gather { .. } | ir::Op::Concat { .. } | ir::Op::Constant(_) | ir::Op::Identity => 0.0,
        ir::Op::General(g) => match g.tipo {
            "Gemm" => {
                let a = dims(0);
                a.last().map(|&k| 2.0 * out_n * k as f64).unwrap_or(0.0)
            }
            "GridSample" => 7.0 * out_n,
            "Pad" | "Expand" | "Tile" | "Split" | "Cast" | "Range" | "ScatterElements" | "ConstantOfShape" | "Where" | "Equal" | "Not" => 0.0,
            _ => out_n,
        },
        _ => out_n,
    }
}

/// Quien recibe los intermedios si se pide el volcado: (nombre del valor, tensor).
pub type Volcado<'a> = &'a mut dyn FnMut(&str, &Tensor) -> Resultado<()>;

impl Plan {
    pub fn desde_modelo(m: &onnx::ModelProto, reg: &Registro) -> Resultado<Plan> {
        Self::compilar(Grafo::desde_onnx(m)?, reg)
    }

    /// Plan en doble precisión: constantes y dtypes f32 pasan a f64 y se usa el registro `ops_f64`. Las entradas f32
    /// que lleguen a `correr` se ensanchan solas.
    pub fn desde_modelo_f64(m: &onnx::ModelProto, reg_f64: &Registro) -> Resultado<Plan> {
        let mut g = Grafo::desde_onnx(m)?;
        for t in g.constantes.values_mut() {
            *t = t.a_f64()?;
        }
        for n in &mut g.nodos {
            if let ir::Op::Constant(t) = &mut n.op {
                *t = t.a_f64()?;
            }
        }
        for v in &mut g.valores {
            if v.dtype == Some(DType::F32) {
                v.dtype = Some(DType::F64);
            }
        }
        let mut p = Self::compilar(g, reg_f64)?;
        p.doble = true;
        Ok(p)
    }

    /// Como `desde_modelo` pero con la ruta rápida (convoluciones fusionadas en `rutinas`, con `hilos` hilos).
    pub fn desde_modelo_rapido(m: &onnx::ModelProto, reg: &Registro, hilos: usize) -> Resultado<Plan> {
        Self::compilar_con(Grafo::desde_onnx(m)?, reg, Some(hilos))
    }

    /// Como `desde_modelo_rapido` con la precisión de las convoluciones densas y los MatMul/Gemm de pesos constantes:
    /// `Bf16` = productos bf16 con acumulación f32 (opt-in; sin AVX512_BF16 queda en f32). `F32` e `Int8` dan f32.
    pub fn desde_modelo_rapido_prec(m: &onnx::ModelProto, reg: &Registro, hilos: usize, prec: bf16::Precision) -> Resultado<Plan> {
        Self::compilar_prec(Grafo::desde_onnx(m)?, reg, Some(hilos), prec)
    }

    /// Como `desde_modelo_rapido_prec`, consumiendo el modelo (ver `desde_modelo_rapido_propio`).
    pub fn desde_modelo_rapido_propio_prec(m: onnx::ModelProto, reg: &Registro, hilos: usize, prec: bf16::Precision) -> Resultado<Plan> {
        let g = Grafo::desde_onnx(&m)?;
        drop(m);
        Self::compilar_prec(g, reg, Some(hilos), prec)
    }

    /// Como `desde_modelo_rapido`, pero consume el modelo y lo suelta en cuanto existe el grafo: el pico de memoria al
    /// compilar no suma el protobuf decodificado (tanto como los pesos) a las demás copias.
    pub fn desde_modelo_rapido_propio(m: onnx::ModelProto, reg: &Registro, hilos: usize) -> Resultado<Plan> {
        let g = Grafo::desde_onnx(&m)?;
        drop(m);
        Self::compilar_con(g, reg, Some(hilos))
    }

    pub fn compilar(g: Grafo, reg: &Registro) -> Resultado<Plan> {
        Self::compilar_con(g, reg, None)
    }

    pub fn compilar_con(g: Grafo, reg: &Registro, rapido: Option<usize>) -> Resultado<Plan> {
        Self::compilar_prec(g, reg, rapido, bf16::Precision::F32)
    }

    pub fn compilar_prec(mut g: Grafo, reg: &Registro, rapido: Option<usize>, prec: bf16::Precision) -> Resultado<Plan> {
        let usa_bf16 = prec == bf16::Precision::Bf16 && rapido.is_some();
        // lo que se empaqueta al compilar (capas de la ruta rápida, B de Gemm/MatMul, cuerpos de If/Loop, que se
        // arman ya al inferir) no pasa de 4× los pesos del modelo; lo que no cabe sigue por la operación de referencia.
        let _tope = rutinas::empaquetado::con_tope(rutinas::empaquetado::tope_para(g.constantes.values().map(|t| t.len()).sum()));
        let mut inf = InformeCompilacion { nodos_originales: g.nodos.len(), ..Default::default() };
        inf.identity_quitados = quitar_identity(&mut g);
        inf.nodos_plegados += plegar_constantes(&mut g, None, 0)?;
        conv1d_a_2d(&mut g)?;
        inferir_grafo(&mut g, reg)?;
        {
            let ev = evaluador(reg);
            inf.nodos_plegados += plegar_constantes(&mut g, Some(&ev), MAX_PLEGADO)?;
        }
        inferir_grafo(&mut g, reg)?;
        quitar_constantes_sin_uso(&mut g);
        g.validar()?;
        inf.nodos_finales = g.nodos.len();
        let mut ops_rapidas: Vec<Option<Box<dyn Operacion>>> = Vec::new();
        let mut pesos_sueltos: HashMap<ValorId, Vec<usize>> = HashMap::new();
        if let Some(hilos) = rapido {
            let f = rapida::fusionar(&g, hilos, usa_bf16.then(bf16::Bordes::de_env))?;
            inf.nodos_plegados += 0;
            g.nodos = f.nodos;
            ops_rapidas = f.ops;
            inf.nodos_finales = g.nodos.len();
            inf.fusionados = f.fusionados;
            inf.absorbidos = f.nodos_absorbidos;
            // Los pesos de las Conv fusionadas viven empaquetados dentro de la capa: la copia del grafo sobra (la capa no
            // la lee), salvo que otro nodo la use.
            let usados: std::collections::HashSet<ValorId> =
                g.nodos.iter().enumerate().filter(|(k, _)| ops_rapidas[*k].is_none()).flat_map(|(_, n)| n.entradas.iter().flatten().copied()).collect();
            for id in f.pesos {
                if usados.contains(&id) || pesos_sueltos.contains_key(&id) {
                    continue;
                }
                if let Some(t) = g.constantes.get_mut(&id)
                    && t.dtype() == DType::F32
                    && t.len() > 16
                {
                    pesos_sueltos.insert(id, t.forma().to_vec());
                    *t = Tensor::desde_f32(&[0], &[])?;
                }
            }
        }
        let mut reg_amp = reg.clone();
        if rapido.is_some() {
            // Un Softmax cuya salida puede decidir un TopK/NMS (o que vive en un bucle) conserva el umbral conservador.
            let sensible = g.nodos.iter().any(|n| matches!(&n.op, ir::Op::General(og) if matches!(og.tipo, "TopK" | "NonMaxSuppression" | "Loop" | "If" | "Scan")));
            rapidas::ampliar_con(&mut reg_amp, if sensible { rapidas::UMBRAL_SOFTMAX } else { rapidas::UMBRAL_SOFTMAX_LIBRE });
        }
        if rapido.is_some() && entorno::var_os("SIN_FUSION_ELEM").is_none() {
            let f = fusion_elem::pasar(&mut g, &mut ops_rapidas, &reg_amp, usa_bf16)?;
            inf.nodos_finales = g.nodos.len();
            inf.fusionados += f.cadenas + f.layernorm + f.norma_l2 + f.matmul_sesgo;
            inf.absorbidos += f.nodos_quitados;
            if entorno::var_os("SIN_FUSION_ROLL").is_none() {
                let r = fusion_roll::pasar(&mut g, &mut ops_rapidas)?;
                inf.nodos_finales = g.nodos.len();
                inf.fusionados += r.rolls;
                inf.absorbidos += r.nodos_quitados;
            }
        }
        let bordes = bf16::Bordes::de_env();
        let total_mm = g.nodos.iter().filter(|n| bf16::es_matmul_constante(n, &g.constantes)).count();
        let mut vistos_mm = 0usize;
        let mut crear = || {
            g.nodos
                .iter()
                .enumerate()
                .map(|(k, n)| match ops_rapidas.get_mut(k).and_then(|o| o.take()) {
                    Some(o) => Ok(o),
                    None if usa_bf16 && bf16::es_matmul_constante(n, &g.constantes) => {
                        vistos_mm += 1;
                        let fb = reg_amp.crear(n)?;
                        let fb = if bordes.permite(vistos_mm - 1, total_mm) {
                            match bf16::operacion_bf16(n, &g.constantes, fb)? {
                                Ok(o) => return Ok(o),
                                Err(fb) => fb,
                            }
                        } else {
                            fb
                        };
                        // Sin bf16 (hardware, borde o forma): el Gemm sigue por el GEMM empaquetado f32.
                        if n.op.tipo() == "Gemm" {
                            return match bf16::operacion_empaquetada(n, &g.constantes, fb, false)? {
                                Ok(o) | Err(o) => Ok(o),
                            };
                        }
                        Ok(fb)
                    }
                    None if rapido.is_some() && n.op.tipo() == "Gemm" && bf16::es_matmul_constante(n, &g.constantes) => {
                        let fb = reg_amp.crear(n)?;
                        match bf16::operacion_empaquetada(n, &g.constantes, fb, false)? {
                            Ok(o) | Err(o) => Ok(o),
                        }
                    }
                    None => reg_amp.crear(n),
                })
                .collect::<Resultado<Vec<_>>>()
        };
        let mut ops = if rapido.is_some() {
            let amp = if usa_bf16 && entorno::var_os("EJEC_BF16_SIN_CUERPO").is_none() { rapidas::ampliar_cuerpo_bf16 } else { rapidas::ampliar_cuerpo };
            if entorno::var_os("SIN_FUSION_CUERPO").is_some() {
                ops_ref::con_ampliacion(amp, &mut crear)?
            } else {
                ops_ref::con_fusion_cuerpo(fusion_cuerpo, || ops_ref::con_ampliacion(amp, &mut crear))?
            }
        } else {
            crear()?
        };
        for (n, op) in g.nodos.iter().zip(ops.iter_mut()) {
            let cte: Vec<bool> = n.entradas.iter().map(|e| e.is_some_and(|id| g.constantes.contains_key(&id))).collect();
            op.marcar_constantes(&cte);
        }
        let mut ultimo = vec![0usize; g.valores.len()];
        for (k, n) in g.nodos.iter().enumerate() {
            for e in n.entradas.iter().flatten() {
                ultimo[*e] = k;
            }
        }
        for &s in &g.salidas {
            ultimo[s] = usize::MAX;
        }
        // Los pesos que se soltaron durante la compilación pasaron por la reserva de búferes: no se quedan retenidos.
        nucleo::vaciar_reserva_tensores();
        let constantes = g.constantes.iter().map(|(&k, t)| (k, Arc::new(t.clone()))).collect();
        let memo = if entorno::var_os("SIN_MEMO_FORMA").is_some() { None } else { memo_forma::MemoForma::construir(&g, &constantes) };
        let mut sin_lector = vec![true; g.valores.len()];
        for e in g.nodos.iter().flat_map(|n| n.entradas.iter().flatten()) {
            sin_lector[*e] = false;
        }
        for &s in &g.salidas {
            sin_lector[s] = false;
        }
        let mut tipos: Vec<&'static str> = Vec::new();
        let mut indice: HashMap<&'static str, u16> = HashMap::new();
        let tipo_de: Vec<u16> = g
            .nodos
            .iter()
            .map(|n| {
                *indice.entry(n.op.tipo()).or_insert_with(|| {
                    tipos.push(n.op.tipo());
                    (tipos.len() - 1) as u16
                })
            })
            .collect();
        Ok(Plan { grafo: g, ops, constantes, pesos_sueltos, ultimo_uso: ultimo, sin_lector, tipos, tipo_de, informe: inf, hilos_region: rapido.unwrap_or(1), doble: false, perfilar: false, memo })
    }

    pub fn nombres_entradas(&self) -> Vec<&str> {
        self.grafo.entradas.iter().map(|&i| self.grafo.valores[i].nombre.as_str()).collect()
    }

    pub fn nombres_salidas(&self) -> Vec<&str> {
        self.grafo.salidas.iter().map(|&i| self.grafo.valores[i].nombre.as_str()).collect()
    }

    fn validar_entrada(&self, id: ValorId, t: &Tensor) -> Resultado<()> {
        let v = &self.grafo.valores[id];
        if let Some(dt) = v.dtype
            && dt != t.dtype()
        {
            return Err(ErrorMotor::Entrada(format!("entrada '{}': se esperaba {dt:?} y llegó {:?}", v.nombre, t.dtype())));
        }
        if let Some(f) = &v.forma {
            if f.len() != t.rango() {
                return Err(ErrorMotor::Entrada(format!("entrada '{}': rango {} y el modelo espera {}", v.nombre, t.rango(), f.len())));
            }
            for (d, &n) in f.iter().zip(t.forma()) {
                if let Dim::Fijo(esperado) = d
                    && *esperado != n
                {
                    return Err(ErrorMotor::Entrada(format!("entrada '{}': forma {:?} no cumple {}", v.nombre, t.forma(), ir::formato_forma(f))));
                }
            }
        }
        Ok(())
    }

    /// Corre el plan. Las entradas van por nombre. Devuelve las salidas en el orden del grafo. Límites de
    /// `TESELA_MAX_MEMORIA` y `TESELA_PLAZO_MS` (ver `correr_con`).
    pub fn correr(&self, entradas: &[(&str, Tensor)], volcar: Option<Volcado<'_>>) -> Resultado<(Vec<(String, Tensor)>, Estadisticas)> {
        self.correr_con(entradas, volcar, &presupuesto::Limites::del_entorno())
    }

    /// `correr` con límites explícitos: bytes vivos, plazo y bandera de cancelación (`nucleo::presupuesto`). Pasarse de
    /// cualquiera es un error, igual que un pánico de una operación: ninguno sale de aquí (frontera de la API).
    pub fn correr_con(
        &self,
        entradas: &[(&str, Tensor)],
        volcar: Option<Volcado<'_>>,
        limites: &presupuesto::Limites,
    ) -> Resultado<(Vec<(String, Tensor)>, Estadisticas)> {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ejecucion = presupuesto::Ejecucion::iniciar(limites);
            // lo que retiene la reserva de búferes de las rutinas no cuenta en el presupuesto: con tope, a lo sumo
            // 1/16 de él (la de tensores se limita sola, en `nucleo`).
            let _reserva = presupuesto::tope_activo().map(|m| rutinas::con_tope_hilo((m / nucleo::FRACCION_RESERVA) as usize));
            // lo que dejaron retenido las llamadas anteriores (sus salidas se soltaron fuera de la ejecución, sin el
            // tope del hilo) se recorta a M/16 al abrir esta: la base vale también para la segunda llamada.
            if let Some(m) = presupuesto::tope_activo() {
                let r = (m / nucleo::FRACCION_RESERVA) as usize;
                nucleo::recortar_reserva_tensores(r);
                rutinas::recortar_reserva(r);
            }
            self.correr_interno(entradas, volcar)
        }));
        r.unwrap_or_else(|p| Err(ErrorMotor::Ejecucion(format!("pánico interno del motor: {}", texto_panico(p.as_ref())))))
    }

    fn correr_interno(
        &self,
        entradas: &[(&str, Tensor)],
        volcar: Option<Volcado<'_>>,
    ) -> Resultado<(Vec<(String, Tensor)>, Estadisticas)> {
        rutinas::pool::en_region(self.hilos_region, || self.correr_cuerpo(entradas, volcar))
    }

    fn correr_cuerpo(
        &self,
        entradas: &[(&str, Tensor)],
        mut volcar: Option<Volcado<'_>>,
    ) -> Resultado<(Vec<(String, Tensor)>, Estadisticas)> {
        let g = &self.grafo;
        let mut slots: Vec<Option<Tensor>> = vec![None; g.valores.len()];
        for &id in &g.entradas {
            let nombre = &g.valores[id].nombre;
            let (_, t) = entradas
                .iter()
                .find(|(n, _)| n == nombre)
                .ok_or_else(|| ErrorMotor::Entrada(format!("falta la entrada '{nombre}'")))?;
            let t = if self.doble { t.a_f64()? } else { t.clone() };
            self.validar_entrada(id, &t)?;
            slots[id] = Some(t);
        }
        if entradas.len() != g.entradas.len() {
            return Err(ErrorMotor::Entrada(format!("se dieron {} entradas y el modelo tiene {}", entradas.len(), g.entradas.len())));
        }
        let mut est = Estadisticas::default();
        let mut vivos: usize = slots.iter().flatten().map(bytes).sum();
        // Las copias de las entradas (`a_f64`) ya se contaron al reservarse: se cuentan una vez, como entradas vivas.
        presupuesto::soltar_trabajo();
        presupuesto::cargar(vivos as u64)?;
        est.pico_bytes = vivos;
        let memo = self.memo.as_ref();
        let memo_activo = memo.is_some() && volcar.is_none() && !self.doble;
        let mut estados: Vec<Option<memo_forma::Estado>> = Vec::new();
        estados.resize_with(memo.map_or(0, |m| m.n_comps()), || None);
        let mut formas = memo.map(|m| m.nuevas_formas());
        if let (Some(m), Some(f)) = (memo, formas.as_mut()) {
            for &id in &g.entradas {
                if let Some(t) = slots[id].as_ref() {
                    m.registrar(id, t, f);
                }
            }
        }
        let mut por_tipo = vec![(Duration::ZERO, 0usize); self.tipos.len()];
        let t0 = Instant::now();
        for (k, (nodo, op)) in g.nodos.iter().zip(&self.ops).enumerate() {
            presupuesto::comprobar()?;
            let c0 = if self.perfilar { rutinas::pool::contadores() } else { (0, 0) };
            let t1 = Instant::now();
            let comp = if memo_activo { memo.and_then(|m| m.de_nodo[k]) } else { None };
            if let (Some(c), Some(m)) = (comp, memo)
                && m.primero(c) == k
            {
                estados[c] = Some(match formas.as_mut() {
                    Some(f) => m.abrir(c, f),
                    None => memo_forma::Estado::Sin,
                });
            }
            let acierto = match (comp, memo) {
                (Some(c), Some(m)) => match estados[c].as_ref() {
                    Some(memo_forma::Estado::Acierto(sg)) => Some((c, m, sg)),
                    _ => None,
                },
                _ => None,
            };
            let salidas = if let Some((c, m, sg)) = acierto {
                let mut v = Vec::with_capacity(nodo.salidas.len());
                for j in 0..nodo.salidas.len() {
                    v.push(match m.externa(c, k, j) {
                        Some(i) => sg.salida(i).ok_or_else(|| ErrorMotor::Ejecucion(format!("memo de forma incompleta en '{}'", nodo.nombre)))?,
                        None => Tensor::desde_f32(&[0], &[])?,
                    });
                }
                v
            } else {
                let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(nodo.entradas.len());
                for e in &nodo.entradas {
                    ins.push(match e {
                        None => None,
                        Some(id) => Some(match self.constantes.get(id) {
                            Some(c) => c.as_ref(),
                            None => slots[*id].as_ref().ok_or_else(|| {
                                ErrorMotor::Ejecucion(format!("'{}' no está disponible para '{}'", g.valores[*id].nombre, nodo.nombre))
                            })?,
                        }),
                    });
                }
                op.ejecutar(&ins).map_err(|e| ErrorMotor::Ejecucion(format!("nodo '{}' ({}): {e}", nodo.nombre, nodo.op.tipo())))?
            };
            let dur = t1.elapsed();
            if let (Some(c), Some(m)) = (comp, memo)
                && let Some(e) = estados[c].as_mut()
                && let Some(f) = formas.as_mut()
            {
                m.anotar(c, e, k, &salidas, dur, f);
            }
            presupuesto::soltar_trabajo();
            let c1 = if self.perfilar { rutinas::pool::contadores() } else { (0, 0) };
            let acum = &mut por_tipo[self.tipo_de[k] as usize];
            acum.0 += dur;
            acum.1 += 1;
            if self.perfilar {
                let mut ins: Vec<Option<&Tensor>> = Vec::new();
                for e in &nodo.entradas {
                    ins.push(e.and_then(|id| self.constantes.get(&id).map(|c| c.as_ref()).or(slots[id].as_ref())));
                }
                let sueltos: Vec<&Vec<usize>> = nodo.entradas.iter().flatten().filter_map(|id| self.pesos_sueltos.get(id)).collect();
                let bytes_ent: f64 = ins.iter().flatten().map(|t| bytes(t) as f64).sum::<f64>() + sueltos.iter().map(|f| 4.0 * f.iter().product::<usize>() as f64).sum::<f64>();
                let bytes_sal: f64 = salidas.iter().map(|t| bytes(t) as f64).sum();
                est.por_nodo.push(NodoStat {
                    indice: k,
                    tipo: nodo.op.tipo(),
                    nombre: nodo.nombre.clone(),
                    dur,
                    llamadas_pool: c1.0 - c0.0,
                    pool_ns: c1.1 - c0.1,
                    flops: match (&nodo.op, sueltos.first()) {
                        (ir::Op::Conv(_), Some(w)) if w.len() == 4 => 2.0 * salidas.first().map_or(0, |t| t.len()) as f64 * (w[1] * w[2] * w[3]) as f64,
                        _ => op.flops_utiles(&ins, &salidas).unwrap_or_else(|| flops_nodo(&nodo.op, &ins, &salidas)),
                    },
                    bytes: bytes_ent + bytes_sal,
                    forma_entrada: ins.first().and_then(|t| t.map(|t| t.forma().to_vec())).unwrap_or_default(),
                    forma_salida: salidas.first().map(|t| t.forma().to_vec()).unwrap_or_default(),
                });
            }
            if salidas.len() < nodo.salidas.len() {
                return Err(ErrorMotor::Ejecucion(format!("nodo '{}' devolvió menos salidas de las declaradas", nodo.nombre)));
            }
            presupuesto::cargar(salidas.iter().map(|t| bytes(t) as u64).sum())
                .map_err(|e| ErrorMotor::Ejecucion(format!("nodo '{}' ({}): {e}", nodo.nombre, nodo.op.tipo())))?;
            for (&id, t) in nodo.salidas.iter().zip(salidas) {
                if let Some(v) = volcar.as_mut() {
                    v(&g.valores[id].nombre, &t)?;
                }
                vivos += bytes(&t);
                if let (Some(m), Some(f)) = (memo, formas.as_mut()) {
                    m.registrar(id, &t, f);
                }
                slots[id] = Some(t);
            }
            est.pico_bytes = est.pico_bytes.max(vivos);
            if self.perfilar {
                let mut vistos: Vec<usize> = Vec::new();
                let mut b: usize = nodo.salidas.iter().filter_map(|&s| slots[s].as_ref()).map(bytes).sum();
                for e in nodo.entradas.iter().flatten() {
                    if !self.constantes.contains_key(e) && !vistos.contains(e) {
                        vistos.push(*e);
                        b += slots[*e].as_ref().map_or(0, bytes);
                    }
                }
                est.cota_bytes = est.cota_bytes.max(b);
            }
            for e in nodo.entradas.iter().flatten() {
                if self.ultimo_uso[*e] == k && !self.constantes.contains_key(e) {
                    if let Some(t) = slots[*e].take() {
                        vivos -= bytes(&t);
                        presupuesto::descargar(bytes(&t) as u64);
                    }
                }
            }
            // Una salida del nodo que nadie lee se libera enseguida (si no es salida del grafo).
            for &s in &nodo.salidas {
                if self.sin_lector[s] {
                    if let Some(t) = slots[s].take() {
                        vivos -= bytes(&t);
                        presupuesto::descargar(bytes(&t) as u64);
                    }
                }
            }
        }
        if let Some(m) = memo {
            for (c, e) in estados.into_iter().enumerate() {
                if let Some(e) = e {
                    m.cerrar(c, e);
                }
            }
        }
        est.total = t0.elapsed();
        for (&t, (dur, n)) in self.tipos.iter().zip(por_tipo).filter(|(_, (_, n))| *n > 0) {
            est.por_tipo.insert(t, dur);
            est.cuenta_por_tipo.insert(t, n);
        }
        let mut out = Vec::with_capacity(g.salidas.len());
        for &s in &g.salidas {
            let t = match self.constantes.get(&s) {
                Some(c) => (**c).clone(),
                None => slots[s].take().ok_or_else(|| ErrorMotor::Ejecucion(format!("salida '{}' sin calcular", g.valores[s].nombre)))?,
            };
            out.push((g.valores[s].nombre.clone(), t));
        }
        Ok((out, est))
    }
}

/// Mensaje de un pánico atrapado (`&str` o `String`; otro tipo, genérico).
pub fn texto_panico(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "sin mensaje".into())
}

fn bytes(t: &Tensor) -> usize {
    t.len() * match t.dtype() {
        DType::F32 => 4,
        DType::I64 | DType::F64 => 8,
        d => d.bytes(),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use onnx::proto::*;
    use prost_encode::codificar;

    mod prost_encode {
        pub fn codificar(m: &super::ModelProto) -> Vec<u8> {
            use onnx::Message as _;
            m.encode_to_vec()
        }
    }

    fn nodo(op: &str, ins: &[&str], outs: &[&str]) -> NodeProto {
        NodeProto {
            input: ins.iter().map(|s| s.to_string()).collect(),
            output: outs.iter().map(|s| s.to_string()).collect(),
            op_type: Some(op.into()),
            name: Some(format!("{op}_{}", outs[0])),
            ..Default::default()
        }
    }

    fn tensor_i64(nombre: &str, v: &[i64]) -> TensorProto {
        TensorProto {
            dims: vec![v.len() as i64],
            data_type: Some(7),
            name: Some(nombre.into()),
            raw_data: Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            ..Default::default()
        }
    }

    fn info(nombre: &str, dims: &[i64]) -> ValueInfoProto {
        use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
        let dim = dims
            .iter()
            .map(|&d| Dimension { value: Some(if d < 0 { Value::DimParam("N".into()) } else { Value::DimValue(d) }), ..Default::default() })
            .collect();
        ValueInfoProto {
            name: Some(nombre.into()),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(1),
                    shape: Some(TensorShapeProto { dim }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn tensor_f32(nombre: &str, v: &[f32]) -> TensorProto {
        TensorProto {
            dims: vec![v.len() as i64],
            data_type: Some(1),
            name: Some(nombre.into()),
            raw_data: Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            ..Default::default()
        }
    }

    /// el subgrafo que solo depende de la forma de `x` se memoriza y el resultado sigue siendo exacto al
    /// cambiar la forma, volver a la anterior y con la memoria apagada.
    #[test]
    fn memo_forma_exacta_al_cambiar_la_forma() {
        let g = GraphProto {
            name: Some("g".into()),
            node: vec![
                nodo("Shape", &["x"], &["s"]),
                nodo("ConstantOfShape", &["s"], &["c"]),
                nodo("Add", &["c", "uno"], &["c2"]),
                nodo("Mul", &["c2", "dos"], &["c3"]),
                nodo("Add", &["x", "c3"], &["y"]),
            ],
            initializer: vec![tensor_f32("uno", &[1.0]), tensor_f32("dos", &[2.0])],
            input: vec![info("x", &[-1, 256])],
            output: vec![info("y", &[-1, 256])],
            ..Default::default()
        };
        let m = ModelProto {
            ir_version: Some(8),
            opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(14) }],
            graph: Some(g),
            ..Default::default()
        };
        let m2 = onnx::cargar_bytes(&codificar(&m), &onnx::Limites::default()).unwrap();
        let plan = Plan::desde_modelo_rapido(&m2, &Registro::referencia(), 1).unwrap();
        let memo = plan.memo.as_ref().expect("hay un componente de forma");
        for n in [512usize, 512, 512, 600, 600, 512, 3, 512] {
            let datos: Vec<f32> = (0..n * 256).map(|i| (i % 97) as f32 - 40.0).collect();
            let x = Tensor::desde_f32(&[n, 256], &datos).unwrap();
            let (sal, _) = plan.correr(&[("x", x)], None).unwrap();
            assert_eq!(sal[0].1.forma(), &[n, 256]);
            assert!(sal[0].1.f32s().iter().zip(&datos).all(|(y, x)| *y == x + 2.0), "n={n}");
        }
        assert!(memo.n_guardados() >= 1, "debió guardar el componente");
    }

    /// dos entradas cuyas anclas se producen en momentos distintos (la segunda tras un Relu): cada grupo se guarda
    /// por separado y el resultado es exacto al cambiar cualquiera de las dos formas y al volver a una anterior.
    #[test]
    fn memo_forma_grupos_con_anclas_tardias_exactos() {
        let g = GraphProto {
            name: Some("g".into()),
            node: vec![
                nodo("Shape", &["x"], &["s1"]),
                nodo("ConstantOfShape", &["s1"], &["a"]),
                nodo("Add", &["a", "dos"], &["a1"]),
                nodo("Add", &["x", "a1"], &["y1"]),
                nodo("Relu", &["w"], &["w2"]),
                nodo("Shape", &["w2"], &["s2"]),
                nodo("ConstantOfShape", &["s2"], &["b"]),
                nodo("Add", &["b", "tres"], &["b1"]),
                nodo("Add", &["w2", "b1"], &["y2"]),
            ],
            initializer: vec![tensor_f32("dos", &[2.0]), tensor_f32("tres", &[3.0])],
            input: vec![info("x", &[-1, 256]), info("w", &[-1, 256])],
            output: vec![info("y1", &[-1, 256]), info("y2", &[-1, 256])],
            ..Default::default()
        };
        let m = ModelProto {
            ir_version: Some(8),
            opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(14) }],
            graph: Some(g),
            ..Default::default()
        };
        let m2 = onnx::cargar_bytes(&codificar(&m), &onnx::Limites::default()).unwrap();
        let plan = Plan::desde_modelo_rapido(&m2, &Registro::referencia(), 1).unwrap();
        let memo = plan.memo.as_ref().expect("hay grupos de forma");
        for (n, k) in [(512usize, 700usize), (512, 700), (512, 700), (600, 700), (512, 3), (512, 700), (3, 700), (512, 700)] {
            let dx: Vec<f32> = (0..n * 256).map(|i| (i % 97) as f32 - 40.0).collect();
            let dw: Vec<f32> = (0..k * 256).map(|i| (i % 89) as f32 - 40.0).collect();
            let x = Tensor::desde_f32(&[n, 256], &dx).unwrap();
            let w = Tensor::desde_f32(&[k, 256], &dw).unwrap();
            let (sal, _) = plan.correr(&[("x", x), ("w", w)], None).unwrap();
            assert_eq!(sal[0].1.forma(), &[n, 256]);
            assert_eq!(sal[1].1.forma(), &[k, 256]);
            assert!(sal[0].1.f32s().iter().zip(&dx).all(|(y, x)| *y == x + 2.0), "y1 n={n} k={k}");
            assert!(sal[1].1.f32s().iter().zip(&dw).all(|(y, w)| *y == w.max(0.0) + 3.0), "y2 n={n} k={k}");
        }
        assert!(memo.n_guardados() >= 2, "debió guardar los dos grupos: {}", memo.n_guardados());
    }

    /// x -> Identity -> Shape -> Gather(0) ... y Reshape(x, [-1]) -> Relu
    #[test]
    fn plan_pliega_identity_y_shape_y_corre() {
        let g = GraphProto {
            name: Some("g".into()),
            node: vec![
                nodo("Identity", &["x"], &["x1"]),
                nodo("Shape", &["x1"], &["s"]),
                nodo("Reshape", &["x1", "menos1"], &["plano"]),
                nodo("Relu", &["plano"], &["y"]),
            ],
            initializer: vec![tensor_i64("menos1", &[-1])],
            input: vec![info("x", &[2, 3])],
            output: vec![info("y", &[6])],
            ..Default::default()
        };
        let m = ModelProto {
            ir_version: Some(8),
            opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(14) }],
            graph: Some(g),
            ..Default::default()
        };
        let bytes = codificar(&m);
        let m2 = onnx::cargar_bytes(&bytes, &onnx::Limites::default()).unwrap();
        let plan = Plan::desde_modelo(&m2, &Registro::referencia()).unwrap();
        assert_eq!(plan.informe.identity_quitados, 1);
        assert_eq!(plan.informe.nodos_finales, 2); // Reshape y Relu (Shape sin consumidor sigue ahí pero se pliega)
        let x = Tensor::desde_f32(&[2, 3], &[-1., 2., -3., 4., -5., 6.]).unwrap();
        let (sal, est) = plan.correr(&[("x", x)], None).unwrap();
        assert_eq!(sal[0].0, "y");
        assert_eq!(sal[0].1.f32s(), &[0., 2., 0., 4., 0., 6.]);
        assert!(est.pico_bytes > 0);
        let mala = Tensor::desde_f32(&[3, 2], &[0.; 6]).unwrap();
        assert!(plan.correr(&[("x", mala)], None).is_err());
        assert!(plan.correr(&[], None).is_err());
    }
}

/// Fusión de la ruta rápida (Conv densas y depthwise empaquetadas una vez) para los cuerpos de If/Loop, en f32.
fn fusion_cuerpo(g: &Grafo) -> Resultado<(Vec<ir::Nodo>, Vec<Option<Box<dyn Operacion>>>)> {
    let f = rapida::fusionar(g, rapida::hilos_por_defecto(), None)?;
    Ok((f.nodos, f.ops))
}
