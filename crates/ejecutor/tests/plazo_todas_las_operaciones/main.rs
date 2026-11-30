//! enumeración exhaustiva del plazo. En vez de buscar la siguiente operación que no mira
//! `TESELA_PLAZO_MS`, se recorren TODAS las del registro (y los núcleos rápidos que fusionan varios nodos) con su peor
//! caso, por las dos rutas, con y sin plazo corto, y se mide el tiempo y el pico del montón.
use std::collections::BTreeSet;

mod casos;
mod comun;

use comun::*;

#[global_allocator]
static ASIGNADOR: Contador = Contador;

/// Toda operación registrada tiene su peor caso en el banco: una nueva sin caso rompe esta prueba.
#[test]
fn el_banco_cubre_todo_el_registro() {
    SECO.with(|s| s.set(true));
    let cubiertos: BTreeSet<&str> = casos::casos().iter().map(|h| h().tipo).collect();
    SECO.with(|s| s.set(false));
    let mut amp = ops_ref::Registro::referencia();
    ejecutor::rapidas::ampliar(&mut amp);
    let faltan: Vec<String> = amp.tipos().into_iter().map(|(_, t)| t).filter(|t| !cubiertos.contains(t.as_str())).collect();
    assert!(faltan.is_empty(), "operaciones del registro sin peor caso en el banco: {faltan:?}");
}

/// El banco: `cargo test --release -p ejecutor --test plazo_todas_las_operaciones banco -- --ignored --nocapture` (bajo el candado y
/// con_tope; `TESELA_PLAZO_FILTRO=<texto>` corre solo los casos cuyo nombre lo contiene).
#[test]
#[ignore]
fn banco() {
    let filtro = std::env::var("TESELA_PLAZO_FILTRO").ok();
    let plazo_corto = 150u64;
    println!("| caso | ruta | sin plazo (s) | pico (MiB) | salida (MiB) | con 150 ms (s) | cortó | peor estimado (s) | cota |");
    println!("|---|---|---:|---:|---:|---:|---|---:|---|");
    for hacer in casos::casos() {
        let c = hacer();
        if filtro.as_deref().is_some_and(|q| !c.nombre.contains(q)) {
            continue;
        }
        for rapida in [false, true] {
            let ruta = if rapida { "rápida" } else { "ref" };
            let plan = match compilar(&c.bytes, rapida, 8) {
                Ok(p) => p,
                Err(e) => {
                    println!("| {} | {ruta} | error al compilar: {} |", c.nombre, e.to_string().chars().take(90).collect::<String>());
                    continue;
                }
            };
            let largo = correr(&plan, &c.ents, &con_plazo(20_000));
            let corto = correr(&plan, &c.ents, &con_plazo(plazo_corto));
            let err = |r: &Corrida| r.error.as_deref().map(|m| format!(" ({})", m.chars().take(60).collect::<String>())).unwrap_or_default();
            let peor = if largo.error.is_none() { format!("{:.1}", largo.seg * c.factor) } else { "—".into() };
            println!(
                "| {} | {ruta} | {:.3}{} | {:.0} | {:.0} | {:.3}{} | {} | {peor} | {} |",
                c.nombre,
                largo.seg,
                if es_plazo(&largo.error) { " (cortó a 20 s)".to_string() } else { err(&largo) },
                largo.pico as f64 / 1048576.0,
                largo.salida as f64 / 1048576.0,
                corto.seg,
                if es_plazo(&corto.error) { String::new() } else { err(&corto) },
                if es_plazo(&corto.error) { "sí" } else if corto.seg < 0.3 { "terminó" } else { "NO" },
                c.cota
            );
        }
    }
}

/// Grafo de varios nodos con sus entradas de ejecución y sus constantes.
fn grafo_de(nodos: Vec<onnx::proto::NodeProto>, ents: Vec<(&str, Ent)>, sal: &str) -> (Vec<u8>, Vec<(String, nucleo::Tensor)>) {
    let mut g = onnx::proto::GraphProto { name: Some("g".into()), node: nodos, ..Default::default() };
    let mut run = Vec::new();
    for (n, x) in ents {
        match x {
            Ent::Run(t) => {
                g.input.push(info(n, Some(&t)));
                run.push((n.to_string(), t));
            }
            Ent::Cte(t) => g.initializer.push(proto_de(n, &t)),
            Ent::No => {}
        }
    }
    g.output = vec![info(sal, None)];
    (codificar(g, 21), run)
}

fn cadena(eslabones: usize) -> (Vec<onnx::proto::NodeProto>, String) {
    let mut nodos = Vec::new();
    let mut prev = "x".to_string();
    for i in 0..eslabones {
        let s = format!("c{i}");
        nodos.push(if i % 2 == 0 { nodo("Mul", &[&prev, "k"], &[&s], vec![]) } else { nodo("Add", &[&prev, "k"], &[&s], vec![]) });
        prev = s;
    }
    (nodos, prev)
}

/// Un caso de corte: nombre, modelo, entradas y ruta (rápida o referencia).
type CasoCorte = (&'static str, Vec<u8>, Vec<(String, nucleo::Tensor)>, bool);

/// Compila (fuera del reloj), corre con `lim` en otro hilo y espera hasta 30 s: devuelve el error y los segundos de la
/// corrida, o `None` si no terminó (sin el arreglo, varios casos tardan minutos).
fn cortar(caso: CasoCorte, lim: nucleo::presupuesto::Limites) -> String {
    let (que, bytes, ents, rapida) = caso;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let r = compilar(&bytes, rapida, 1).map(|plan| correr(&plan, &ents, &lim));
        let _ = tx.send(r);
    });
    match rx.recv_timeout(std::time::Duration::from_secs(30) * entorno::saneado::HOLGURA_RELOJ) {
        Err(_) => format!("{que}: no terminó en 30 s"),
        Ok(Err(e)) => format!("{que}: no compiló: {e}"),
        Ok(Ok(c)) => format!("{que}: «{}» en {:.2} s", c.error.unwrap_or_else(|| "sin error".into()), c.seg),
    }
}

/// Lo que no miraba el plazo al recorrer el registro, en un hilo y con trabajo de unos segundos: el GEMM
/// (MatMul, Gemm con B constante y de ejecución), la Conv 1D de ventana larga (ConvGemm), la cadena elemental fundida
/// (la fusión quitaba el punto de control de cada eslabón), el MaxPool sobre NCHWc16, la ConvTranspose rápida, la Conv
/// fundida por lotes y, dentro de un lote enorme, con el corte anticipado; en la referencia, el Sum de 1024 entradas, las
/// unarias (Acosh) y la GridSample bicúbica. Con 150 ms de plazo, cada uno corta en menos de 1 s.
#[test]
fn el_plazo_corta_los_nucleos_rapidos() {
    use Ent::{Cte, Run};
    let mut casos: Vec<CasoCorte> = Vec::new();
    let (b, r) = grafo_de(vec![nodo("MatMul", &["a", "b"], &["y"], vec![])], vec![("a", Run(f(&[1 << 14, 1 << 12]))), ("b", Run(f(&[1 << 12, 1 << 12])))], "y");
    casos.push(("MatMul 2^38 MAC", b, r, true));
    let (b, r) = grafo_de(vec![nodo("Gemm", &["a", "b"], &["y"], vec![])], vec![("a", Run(f(&[1 << 14, 1 << 12]))), ("b", Cte(fv(&[1 << 12, 1 << 12], 0.001)))], "y");
    casos.push(("Gemm 2^38 MAC, B constante", b, r, true));
    let (b, r) = grafo_de(vec![nodo("Gemm", &["a", "b"], &["y"], vec![ai("transB", 1)])], vec![("a", Run(f(&[1 << 14, 1 << 12]))), ("b", Run(f(&[1 << 12, 1 << 12])))], "y");
    casos.push(("Gemm 2^38 MAC, transB de ejecución", b, r, true));
    let kw = 4096i64;
    let (b, r) = grafo_de(
        vec![nodo("Conv", &["x", "w"], &["y"], vec![ais("pads", &[0, kw - 1, 0, kw - 1])])],
        vec![("x", Run(f(&[16, 1, 1, 1]))), ("w", Cte(fv(&[1024, 1, 1, kw as usize], 0.001)))],
        "y",
    );
    casos.push(("Conv 1D de ventana 4096 (ConvGemm)", b, r, true));
    let (nodos, sal) = cadena(2000);
    let (b, r) = grafo_de(nodos, vec![("x", Run(f(&[1 << 24]))), ("k", Cte(fv(&[1], 0.999)))], &sal);
    casos.push(("cadena fundida de 2000 eslabones", b, r, true));
    let (b, r) = grafo_de(
        vec![
            nodo("Conv", &["x", "w"], &["c"], vec![ais("pads", &[1; 4])]),
            nodo("MaxPool", &["c"], &["p"], vec![ais("kernel_shape", &[1500, 1500]), ais("pads", &[1499; 4])]),
            nodo("Conv", &["p", "w"], &["y"], vec![ais("pads", &[1; 4])]),
        ],
        vec![("x", Run(f(&[1, 16, 64, 64]))), ("w", Cte(fv(&[16, 16, 3, 3], 0.01)))],
        "y",
    );
    casos.push(("MaxPool núcleo 1500 entre dos Conv fundidas (NCHWc16)", b, r, true));
    let (b, r) = grafo_de(
        vec![nodo("ConvTranspose", &["x", "w"], &["y"], vec![ais("kernel_shape", &[8, 8]), ais("strides", &[8, 8])])],
        vec![("x", Run(f(&[1, 4096, 64, 64]))), ("w", Cte(fv(&[4096, 64, 8, 8], 0.001)))],
        "y",
    );
    casos.push(("ConvTranspose rápida 2^36 MAC", b, r, true));
    let (b, r) = grafo_de(vec![nodo("Conv", &["x", "w"], &["y"], vec![ais("pads", &[3; 4])])], vec![("x", Run(f(&[16, 128, 128, 128]))), ("w", Cte(fv(&[128, 128, 7, 7], 0.001)))], "y");
    casos.push(("Conv fundida 7x7, 16 lotes", b, r, true));
    let (b, r) = grafo_de(vec![nodo("Conv", &["x", "w"], &["y"], vec![ais("pads", &[127; 4])])], vec![("x", Run(f(&[1, 16, 512, 512]))), ("w", Cte(fv(&[16, 16, 255, 255], 0.0001)))], "y");
    casos.push(("Conv fundida 255x255, un lote de 2^40 MAC", b, r, true));
    let (b, r) = grafo_de(vec![nodo("Sum", &["x"; 1024], &["y"], vec![])], vec![("x", Run(f(&[1 << 18])))], "y");
    casos.push(("Sum de 1024 entradas (referencia)", b, r, false));
    let (b, r) = grafo_de(vec![nodo("Acosh", &["x"], &["y"], vec![])], vec![("x", Run(fv(&[1 << 26], 1.5)))], "y");
    casos.push(("Acosh sobre 2^26 (referencia)", b, r, false));
    let (b, r) = grafo_de(
        vec![nodo("GridSample", &["x", "g"], &["y"], vec![a_s("mode", "cubic")])],
        vec![("x", Run(f(&[1, 1, 64, 64]))), ("g", Run(fv(&[1, 4096, 4096, 2], 0.3)))],
        "y",
    );
    casos.push(("GridSample bicúbica 2^24 salidas (referencia)", b, r, false));
    let mut fallos = Vec::new();
    for caso in casos {
        let linea = cortar(caso, con_plazo(150));
        println!("{linea}");
        let seg: f64 = linea.rsplit("» en ").next().and_then(|s| s.trim_end_matches(" s").parse().ok()).unwrap_or(f64::MAX);
        if !(linea.contains("plazo vencido") && seg < f64::from(entorno::saneado::HOLGURA_RELOJ)) {
            fallos.push(linea);
        }
    }
    assert!(fallos.is_empty(), "no cortaron por plazo en menos de 1 s:\n{}", fallos.join("\n"));
}

/// La referencia pedía memoria de trabajo fuera del presupuesto (índices de broadcast y `Val` de 16 B: hasta 56 B por
/// elemento en Pow, contra los 4 + 4 que contaba): una Pow sobre 2^24 elementos con TESELA_MAX_MEMORIA de 512 MiB
/// pedía unos 900 MiB y terminaba. Ahora corta con el error de presupuesto.
#[test]
fn la_memoria_de_trabajo_de_la_referencia_cuenta() {
    use Ent::{Cte, Run};
    let casos = [
        ("Pow", Run(f(&[1 << 24])), Cte(fv(&[1], 3.0))),
        ("Mod", Run(e(&[1 << 24], |i| i as i64)), Cte(e(&[1], |_| 3))),
        ("Max", Run(f(&[1 << 24])), Run(f(&[1 << 24]))),
    ];
    for (op, x, k) in casos {
        let rapida = false;
        let (b, r) = grafo_de(vec![nodo(op, &["x", "k"], &["y"], vec![])], vec![("x", x), ("k", k)], "y");
        let lim = nucleo::presupuesto::Limites { memoria: Some(512 << 20), ..Default::default() };
        let linea = cortar((op, b, r, rapida), lim);
        println!("{linea} (ruta rápida: {rapida})");
        assert!(linea.contains("presupuesto de memoria agotado"), "{linea}");
    }
}

/// Partir un núcleo en piezas no cambia lo que calcula: el mismo GEMM (por lotes y por filas, B constante, transB), la
/// misma ConvGemm, la misma cadena, el mismo MaxPool y la misma
/// unaria de la referencia con un plazo holgado (que parte) y sin plazo (que no parte) dan lo mismo, bit a bit.
#[test]
fn partir_no_cambia_el_resultado() {
    use Ent::{Cte, Run};
    let mut casos = Vec::new();
    casos.push((grafo_de(vec![nodo("MatMul", &["a", "b"], &["y"], vec![])], vec![("a", Run(f(&[4, 1500, 1100]))), ("b", Run(f(&[1100, 1700])))], "y"), true));
    casos.push((grafo_de(vec![nodo("MatMul", &["a", "b"], &["y"], vec![])], vec![("a", Run(f(&[5000, 1100]))), ("b", Run(f(&[1100, 1700])))], "y"), true));
    casos.push((grafo_de(vec![nodo("Gemm", &["a", "b", "c"], &["y"], vec![])], vec![("a", Run(f(&[3000, 1500]))), ("b", Cte(f(&[1500, 2000]))), ("c", Cte(f(&[2000])))], "y"), true));
    casos.push((grafo_de(vec![nodo("Gemm", &["a", "b"], &["y"], vec![ai("transB", 1)])], vec![("a", Run(f(&[3000, 1500]))), ("b", Run(f(&[2000, 1500])))], "y"), true));
    casos.push((
        grafo_de(vec![nodo("Conv", &["x", "w"], &["y"], vec![ais("pads", &[0, 4095, 0, 4095])])], vec![("x", Run(f(&[3, 1, 1, 1]))), ("w", Cte(f(&[384, 1, 1, 4096])))], "y"),
        true,
    ));
    let (nodos, sal) = cadena(1100);
    casos.push((grafo_de(nodos, vec![("x", Run(f(&[(1 << 23) + 77]))), ("k", Cte(fv(&[1], 0.999)))], &sal), true));
    casos.push((
        grafo_de(
            vec![
                nodo("Conv", &["x", "w"], &["c"], vec![ais("pads", &[1; 4])]),
                nodo("MaxPool", &["c"], &["p"], vec![ais("kernel_shape", &[300, 300]), ais("pads", &[299; 4]), ais("strides", &[2, 2])]),
                nodo("Conv", &["p", "w"], &["y"], vec![ais("pads", &[1; 4])]),
            ],
            vec![("x", Run(f(&[1, 16, 128, 128]))), ("w", Cte(f(&[16, 16, 3, 3])))],
            "y",
        ),
        true,
    ));
    casos.push((grafo_de(vec![nodo("Acosh", &["x"], &["y"], vec![])], vec![("x", Run(fv(&[(1 << 24) + 5], 1.5)))], "y"), false));
    for (k, ((bytes, ents), rapida)) in casos.into_iter().enumerate() {
        let plan = compilar(&bytes, rapida, 4).unwrap();
        let ents2: Vec<(&str, nucleo::Tensor)> = ents.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
        let (sin, _) = plan.correr_con(&ents2, None, &nucleo::presupuesto::Limites::default()).unwrap();
        let (con, _) = plan.correr_con(&ents2, None, &con_plazo(600_000)).unwrap();
        assert_eq!(sin[0].1.forma(), con[0].1.forma());
        let iguales = sin[0].1.f32s().iter().zip(con[0].1.f32s()).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(iguales, "caso {k}: partir cambió el resultado");
    }
}
