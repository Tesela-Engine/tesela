//! `tesela perfil`: tiempo por tipo de operación contra el techo físico.
use std::collections::BTreeMap;
use std::path::Path;

use ejecutor::Plan;
use nucleo::{ErrorMotor, Resultado, Tensor};
use ops_ref::Registro;

use crate::npy;

/// Pico f32 de 8 núcleos (GFLOP/s) y ancho de banda teórico (GB/s).
const PICO_GFLOPS: f64 = 2623.0;
const ANCHO_GBS: f64 = 83.2;

pub fn ejecutar(args: &[String]) -> Resultado<()> {
    let mut reps = 3usize;
    let mut top = 12usize;
    let mut rapido = true;
    let mut en_orden = false;
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--repeticiones" => reps = it.next().and_then(|v| v.parse().ok()).filter(|&n| n >= 1).ok_or_else(|| ErrorMotor::Entrada("--repeticiones N".into()))?,
            "--top" => top = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| ErrorMotor::Entrada("--top N".into()))?,
            "--rapido" => rapido = true,
            "--orden" => en_orden = true,
            "--referencia" => rapido = false,
            s => pos.push(s.to_string()),
        }
    }
    if pos.len() < 2 {
        return Err(ErrorMotor::Entrada("uso: tesela perfil MODELO ENTRADA.npy... [--repeticiones N] [--top N]".into()));
    }
    let mut lim = onnx::Limites::default();
    lim.max_bytes = 1 << 32;
    lim.max_elementos_total = lim.max_elementos_total.max(1 << 30);
    let m = onnx::cargar_archivo(Path::new(&pos[0]), &lim)?;
    let mut plan = if rapido { Plan::desde_modelo_rapido_propio_prec(m, &Registro::referencia(), ejecutor::rapida::hilos_por_defecto(), ejecutor::bf16::precision_de_env())? } else { Plan::desde_modelo(&m, &Registro::referencia())? };
    eprintln!("compilado: {:?}", plan.informe);
    plan.perfilar = true;
    let nombres: Vec<String> = plan.nombres_entradas().iter().map(|s| s.to_string()).collect();
    let mut entradas: Vec<(&str, Tensor)> = Vec::new();
    for (n, r) in nombres.iter().zip(&pos[1..]) {
        entradas.push((n.as_str(), npy::leer(Path::new(r))?));
    }
    let _ = ops_ref::censo::volcar();
    let _ = ops_ref::censo::volcar_detalle();
    ops_ref::perfilar_subgrafos(true);
    rutinas::pool::estadisticas_activar(true);
    let mut corridas = Vec::new();
    let mut totales = Vec::new();
    let mut pico = 0usize;
    let mut cota = 0usize;
    for _ in 0..reps {
        let (_, est) = plan.correr(&entradas, None)?;
        totales.push(est.total.as_secs_f64() * 1e3);
        pico = pico.max(est.pico_bytes);
        cota = cota.max(est.cota_bytes);
        corridas.push(est.por_nodo);
    }
    let (llam, tot, propio, cola, arranque_us, ayudas, _) = rutinas::pool::estadisticas();
    #[cfg(feature = "sonda_tareas")]
    if let Ok(ruta) = std::env::var("TESELA_SONDA_TAREAS") {
        let _ = std::fs::write(ruta, rutinas::sonda_tareas::volcar());
    }
    let r = reps as f64;
    println!(
        "pool por inferencia: llamadas={:.0} dentro_ms={:.3} propio_ms={:.3} cola_ms={:.3} arranque_medio_us={:.2} ayudas_por_llamada={:.2}",
        llam as f64 / r,
        tot / r,
        propio / r,
        cola / r,
        arranque_us,
        ayudas
    );
    totales.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let base = &corridas[0];
    // mediana por nodo
    let mut nodos = Vec::new();
    let mut serial_ns: Vec<(&str, String, u64, u64, f64)> = Vec::new();
    for (i, n) in base.iter().enumerate() {
        let mut v: Vec<f64> = corridas.iter().map(|c| c[i].dur.as_secs_f64() * 1e3).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v[v.len() / 2];
        nodos.push((n.clone(), med));
        serial_ns.push((n.tipo, n.nombre.clone(), n.llamadas_pool, n.pool_ns, med));
    }
    let techo_ms = |flops: f64, bytes: f64| (flops / (PICO_GFLOPS * 1e9)).max(bytes / (ANCHO_GBS * 1e9)) * 1e3;
    let mut por_tipo: BTreeMap<&str, (usize, f64, f64, f64, f64)> = BTreeMap::new();
    for (n, ms) in &nodos {
        let e = por_tipo.entry(n.tipo).or_default();
        e.0 += 1;
        e.1 += ms;
        e.2 += n.flops;
        e.3 += n.bytes;
        e.4 += techo_ms(n.flops, n.bytes);
    }
    let suma_ms: f64 = nodos.iter().map(|(_, m)| m).sum();
    let suma_techo: f64 = por_tipo.values().map(|v| v.4).sum();
    println!("modelo={} total_ms(mediana)={:.1} total_ms(min)={:.1} suma_nodos_mediana_ms={:.1} techo_suma_ms={:.2} ({:.2}% del techo) pico_intermedios_mb={:.1} cota_mb={:.1}", pos[0], totales[totales.len() / 2], totales[0], suma_ms, suma_techo, 100.0 * suma_techo / suma_ms, pico as f64 / 1048576.0, cota as f64 / 1048576.0);
    println!("tipo\tnodos\tms\tGFLOP\tMB\ttecho_ms\t%techo");
    let mut filas: Vec<_> = por_tipo.into_iter().collect();
    filas.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
    for (t, (n, ms, fl, by, te)) in filas {
        println!("{t}\t{n}\t{ms:.2}\t{:.3}\t{:.1}\t{te:.3}\t{:.2}", fl / 1e9, by / 1048576.0, 100.0 * te / ms.max(1e-9));
    }
    for (k, n, ns) in ops_ref::censo::volcar_detalle() {
        println!("CENSO_D	{k}	{:.1}	{:.1}", n as f64 / r, ns as f64 / 1e3 / r);
    }
    let censo = ops_ref::censo::volcar();
    if !censo.is_empty() {
        println!("-- censo de rutas (por corrida): CENSO	tipo	ruta	llamadas	us_total	us_por_llamada");
        for (t, ruta, n, ns) in censo {
            let nombre = match ruta { ops_ref::censo::Ruta::Ref => "ref", ops_ref::censo::Ruta::Rapida => "rapida", ops_ref::censo::Ruta::Fb => "fb" };
            println!("CENSO	{t}	{nombre}	{:.1}	{:.1}	{:.2}", n as f64 / r, ns as f64 / 1e3 / r, ns as f64 / 1e3 / n as f64);
        }
    }
    let sub = ops_ref::volcar_perfil_subgrafos();
    if !sub.is_empty() {
        println!("-- dentro de If/Loop (suma de {reps} corridas, ms; ejecuciones)");
        let mut sub = sub;
        sub.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (t, ms, n) in sub.into_iter().take(40) {
            println!("{t}	{:.4}	{n}", ms / reps as f64);
        }
    }
    {
        // nodos de la primera corrida: ¿cuánto de la duración corre fuera del pool? (por tipo)
        let mut por: BTreeMap<&str, (usize, usize, f64, f64)> = BTreeMap::new();
        for (t, _, llam, pns, ms) in &serial_ns {
            let e = por.entry(t).or_default();
            e.0 += 1;
            if *llam == 0 {
                e.1 += 1;
            }
            e.2 += ms;
            e.3 += *pns as f64 / 1e6;
        }
        println!("-- fuera del pool: tipo	nodos	sin_pool	ms_nodo	ms_en_pool(1a corrida)");
        let mut v: Vec<_> = por.into_iter().collect();
        v.sort_by(|a, b| b.1.2.partial_cmp(&a.1.2).unwrap());
        for (t, (n, sp, ms, pm)) in v.into_iter().take(14) {
            println!("{t}	{n}	{sp}	{ms:.2}	{pm:.2}");
        }
    }
    if en_orden {
        println!("-- nodos en orden de ejecución: indice	tipo	ms	GFLOP");
        for (i, (n, ms)) in nodos.iter().enumerate() {
            println!("{i}	{}	{ms:.4}	{:.5}", n.tipo, n.flops / 1e9);
        }
    }
    let mut orden: Vec<_> = nodos.iter().collect();
    orden.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("-- nodos más lentos");
    for (n, ms) in orden.into_iter().take(top) {
        println!("{}\t{}\t{:?}->{:?}\tpool={}	{ms:.3}ms\t{:.3}GFLOP\t{:.1}MB\ttecho {:.3}ms", n.tipo, n.nombre, n.forma_entrada, n.forma_salida, n.llamadas_pool, n.flops / 1e9, n.bytes / 1048576.0, techo_ms(n.flops, n.bytes));
    }
    Ok(())
}
