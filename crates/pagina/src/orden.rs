//! Orden de lectura por XY-cut recursivo (`legereocr/post/orden.py`, sin el lomo de doble página, que es opt-in).
//!
//! Se proyectan las cajas sobre un eje y se corta por los valles: primero bandas horizontales (valle en Y > 0.6 alturas
//! de línea), dentro de cada banda columnas (valle en X > 1.5 alturas, con el criterio de frontera consistente), y así
//! hasta que ningún eje corta; el bloque final va por filas (y, x). Ver el docstring del original para los umbrales.

/// Línea para ordenar: caja `[x0, y0, x1, y1]` y su texto (para la señal de rótulos con «:»).
#[derive(Clone, Debug)]
pub struct Item {
    pub caja: [f64; 4],
    pub texto: String,
}

const EJE_Y: usize = 0;
const EJE_X: usize = 1;
const FACTOR_VALLE_Y: f64 = 0.6;
const FACTOR_VALLE_X: f64 = 1.5;
const FACTOR_VALLE_X_ESTRECHO: f64 = 0.35;
const FACTOR_ANCHO_CALLE: f64 = 10.0;
const FRACCION_BORDE: f64 = 0.5;
const MIN_FILAS_CALLE: usize = 10;
const FACTOR_TOLERANCIA_FILA: f64 = 0.5;
const MIN_FILAS_COLUMNA: usize = 3;
const FACTOR_ANCHO_COLUMNA: f64 = 5.0;
const SOLAPE_MIN_COLUMNAS: f64 = 0.7;
const FACTOR_ANCHO_RENGLON: f64 = 3.0;
const MIN_FILAS_COLUMNA_CLARA: usize = 2 * MIN_FILAS_COLUMNA;
const SOLAPE_CONTENIDO: f64 = 0.95;
const FRACCION_PAGINA_COLUMNAS: f64 = 0.5;
const FRACCION_ROTULOS: f64 = 0.5;
const FACTOR_HUECO_FORMULARIO: f64 = 0.6;
/// Sin el partido en huecos (opt-in en Legere) el hueco máximo dentro de un renglón es el valle X.
const FACTOR_HUECO_RENGLON: f64 = FACTOR_VALLE_X;

/// `statistics.median` de una lista no vacía.
fn mediana(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn alto_mediano(its: &[Item], g: &[usize]) -> f64 {
    let mut v: Vec<f64> = g.iter().map(|&i| its[i].caja[3] - its[i].caja[1]).collect();
    mediana(&mut v)
}

fn centro_y(its: &[Item], i: usize) -> f64 {
    (its[i].caja[1] + its[i].caja[3]) / 2.0
}

/// Índices de `lineas` en orden de lectura. Las cajas degeneradas (ancho o alto <= 0, o NaN) van al final.
pub fn ordenar(lineas: &[Item], _ancho: f64, alto: f64) -> Vec<usize> {
    let mut validas = Vec::new();
    let mut degeneradas = Vec::new();
    for (i, l) in lineas.iter().enumerate() {
        let [x0, y0, x1, y1] = l.caja;
        if x1 - x0 > 0.0 && y1 - y0 > 0.0 {
            validas.push(i);
        } else {
            degeneradas.push(i);
        }
    }
    let mut r = if validas.is_empty() { Vec::new() } else { xy_cut(lineas, &validas, alto) };
    r.extend(degeneradas);
    r
}

fn perpendicular(eje: usize) -> usize {
    if eje == EJE_Y { EJE_X } else { EJE_Y }
}

fn xy_cut(its: &[Item], lineas: &[usize], alto_pagina: f64) -> Vec<usize> {
    if lineas.len() <= 1 {
        return lineas.to_vec();
    }
    let am = alto_mediano(its, lineas);
    let valle = [FACTOR_VALLE_Y * am, FACTOR_VALLE_X * am];
    let mut resultado = Vec::with_capacity(lineas.len());
    let mut pila: Vec<(Vec<usize>, usize)> = vec![(lineas.to_vec(), EJE_Y)];
    while let Some((grupo, mut eje)) = pila.pop() {
        if grupo.len() <= 1 {
            resultado.extend(grupo);
            continue;
        }
        let mut partes = partir(its, &grupo, eje, &valle, alto_pagina);
        if partes.len() == 1 {
            eje = perpendicular(eje);
            partes = partir(its, &grupo, eje, &valle, alto_pagina);
            if partes.len() == 1 {
                resultado.extend(ordenar_bloque(its, &grupo));
                continue;
            }
        }
        for parte in partes.into_iter().rev() {
            pila.push((parte, perpendicular(eje)));
        }
    }
    resultado
}

fn partir(its: &[Item], grupo: &[usize], eje: usize, valle: &[f64; 2], alto_pagina: f64) -> Vec<Vec<usize>> {
    if eje == EJE_X {
        let angosto = FACTOR_VALLE_X_ESTRECHO / FACTOR_VALLE_X * valle[eje];
        let partes = partir_por_valles(its, grupo, eje, angosto.min(valle[eje]));
        return fusionar_fronteras(its, partes, alto_pagina, valle[eje]);
    }
    partir_por_valles(its, grupo, eje, valle[eje])
}

fn partir_por_valles(its: &[Item], grupo: &[usize], eje: usize, valle_minimo: f64) -> Vec<Vec<usize>> {
    let (inicio, fin) = if eje == EJE_Y { (1, 3) } else { (0, 2) };
    let mut por_inicio = grupo.to_vec();
    por_inicio.sort_by(|&a, &b| its[a].caja[inicio].total_cmp(&its[b].caja[inicio]));
    let mut grupos = vec![vec![por_inicio[0]]];
    let mut fin_acum = its[por_inicio[0]].caja[fin];
    for &i in &por_inicio[1..] {
        if its[i].caja[inicio] - fin_acum > valle_minimo {
            grupos.push(vec![i]);
        } else if let Some(u) = grupos.last_mut() {
            u.push(i);
        }
        fin_acum = fin_acum.max(its[i].caja[fin]);
    }
    grupos
}

fn min_x0(its: &[Item], g: &[usize]) -> f64 {
    g.iter().map(|&i| its[i].caja[0]).fold(f64::INFINITY, f64::min)
}
fn max_x1(its: &[Item], g: &[usize]) -> f64 {
    g.iter().map(|&i| its[i].caja[2]).fold(f64::NEG_INFINITY, f64::max)
}
fn min_y0(its: &[Item], g: &[usize]) -> f64 {
    g.iter().map(|&i| its[i].caja[1]).fold(f64::INFINITY, f64::min)
}
fn max_y1(its: &[Item], g: &[usize]) -> f64 {
    g.iter().map(|&i| its[i].caja[3]).fold(f64::NEG_INFINITY, f64::max)
}

fn fusionar_fronteras(its: &[Item], partes: Vec<Vec<usize>>, alto_pagina: f64, valle_ancho: f64) -> Vec<Vec<usize>> {
    if partes.len() <= 1 {
        return partes;
    }
    let mut it = partes.into_iter();
    let mut fusionadas = vec![it.next().unwrap_or_default()];
    for parte in it {
        let ultima = fusionadas.last().cloned().unwrap_or_default();
        let hueco = min_x0(its, &parte) - max_x1(its, &ultima);
        if frontera_de_columnas(its, &ultima, &parte, alto_pagina, hueco <= valle_ancho) {
            fusionadas.push(parte);
        } else if let Some(u) = fusionadas.last_mut() {
            u.extend(parte);
        }
    }
    fusionadas
}

fn frontera_de_columnas(its: &[Item], izq: &[usize], der: &[usize], alto_pagina: f64, estrecha: bool) -> bool {
    let (filas_izq, ancha_izq) = filas_y_ancho(its, izq);
    let (filas_der, ancha_der) = filas_y_ancho(its, der);
    let altas_irregulares = columnas_altas_irregulares(its, izq, der, filas_izq.len(), filas_der.len());
    if estrecha || altas_irregulares {
        return altas_irregulares;
    }
    let col_izq = ancha_izq && filas_izq.len() >= MIN_FILAS_COLUMNA;
    let col_der = ancha_der && filas_der.len() >= MIN_FILAS_COLUMNA;
    let altas = filas_izq.len() >= MIN_FILAS_COLUMNA_CLARA && filas_der.len() >= MIN_FILAS_COLUMNA_CLARA;
    if !(col_izq || col_der || altas) {
        return false;
    }
    let (iy0, iy1) = (min_y0(its, izq), max_y1(its, izq));
    let (dy0, dy1) = (min_y0(its, der), max_y1(its, der));
    let solape = iy1.min(dy1) - iy0.max(dy0);
    if (col_izq && col_der) || altas {
        let extension_corta = (iy1 - iy0).min(dy1 - dy0);
        if extension_corta <= 0.0 {
            return false;
        }
        if col_izq && col_der {
            if solape < SOLAPE_MIN_COLUMNAS * extension_corta {
                return false;
            }
            return !es_formulario(its, izq, der);
        }
        return solape >= SOLAPE_MIN_COLUMNAS * extension_corta
            && !lado_de_rotulos(its, izq)
            && alto_pagina > 0.0
            && solape >= FRACCION_PAGINA_COLUMNAS * alto_pagina;
    }
    let filas_col = if col_izq { filas_izq.len() } else { filas_der.len() };
    if filas_col < MIN_FILAS_COLUMNA_CLARA {
        return false;
    }
    let (n_resto, ancha_resto, extension_resto) = if col_izq { (filas_der.len(), ancha_der, dy1 - dy0) } else { (filas_izq.len(), ancha_izq, iy1 - iy0) };
    if n_resto >= MIN_FILAS_COLUMNA || !ancha_resto {
        return false;
    }
    if extension_resto <= 0.0 {
        return false;
    }
    solape >= SOLAPE_CONTENIDO * extension_resto
}

fn columnas_altas_irregulares(its: &[Item], izq: &[usize], der: &[usize], n_izq: usize, n_der: usize) -> bool {
    if n_izq.min(n_der) < MIN_FILAS_CALLE {
        return false;
    }
    let (iy0, iy1) = (min_y0(its, izq), max_y1(its, izq));
    let (dy0, dy1) = (min_y0(its, der), max_y1(its, der));
    let corta = (iy1 - iy0).min(dy1 - dy0);
    if corta <= 0.0 || iy1.min(dy1) - iy0.max(dy0) < SOLAPE_MIN_COLUMNAS * corta {
        return false;
    }
    if !(mediana_ancha(its, izq) && mediana_ancha(its, der)) {
        return false;
    }
    !es_formulario(its, izq, der)
}

fn mediana_ancha(its: &[Item], lado: &[usize]) -> bool {
    let alto = alto_mediano(its, lado);
    if alto <= 0.0 {
        return false;
    }
    let filas = filas_por_centro(its, lado, FACTOR_TOLERANCIA_FILA * alto);
    let mut renglones: Vec<f64> = filas.iter().map(|f| renglon_de_fila(its, f, FACTOR_HUECO_RENGLON * alto)).collect();
    if mediana(&mut renglones) < FACTOR_ANCHO_CALLE * alto {
        return false;
    }
    let bordes: Vec<f64> = filas.iter().map(|f| min_x0(its, f)).collect();
    let med = mediana(&mut bordes.clone());
    let alineadas = bordes.iter().filter(|&&x| (x - med).abs() <= 0.5 * alto).count();
    alineadas as f64 >= FRACCION_BORDE * filas.len() as f64
}

fn es_formulario(its: &[Item], izq: &[usize], der: &[usize]) -> bool {
    if lado_de_rotulos(its, izq) {
        return true;
    }
    let hueco = min_x0(its, der) - max_x1(its, izq);
    let renglon = renglon_mediano(its, izq).min(renglon_mediano(its, der));
    hueco > FACTOR_HUECO_FORMULARIO * renglon
}

fn lado_de_rotulos(its: &[Item], lado: &[usize]) -> bool {
    let alto = alto_mediano(its, lado);
    let filas = filas_por_centro(its, lado, FACTOR_TOLERANCIA_FILA * alto);
    let con_dos_puntos = filas
        .iter()
        .filter(|f| {
            let ultima = f.iter().copied().fold(None, |m: Option<usize>, i| match m {
                Some(j) if its[j].caja[2] >= its[i].caja[2] => Some(j),
                _ => Some(i),
            });
            ultima.is_some_and(|i| its[i].texto.trim_end().ends_with(':'))
        })
        .count();
    con_dos_puntos as f64 >= FRACCION_ROTULOS * filas.len() as f64
}

fn renglon_mediano(its: &[Item], lado: &[usize]) -> f64 {
    let alto = alto_mediano(its, lado);
    let filas = filas_por_centro(its, lado, FACTOR_TOLERANCIA_FILA * alto);
    let mut v: Vec<f64> = filas.iter().map(|f| renglon_de_fila(its, f, FACTOR_VALLE_X * alto)).collect();
    mediana(&mut v)
}

fn filas_y_ancho(its: &[Item], lado: &[usize]) -> (Vec<Vec<usize>>, bool) {
    let alto = alto_mediano(its, lado);
    if alto <= 0.0 {
        return (Vec::new(), false);
    }
    let filas = filas_por_centro(its, lado, FACTOR_TOLERANCIA_FILA * alto);
    let mut renglones: Vec<f64> = filas.iter().map(|f| renglon_de_fila(its, f, FACTOR_HUECO_RENGLON * alto)).collect();
    let minimo = renglones.iter().cloned().fold(f64::INFINITY, f64::min);
    let ancha = mediana(&mut renglones) >= FACTOR_ANCHO_COLUMNA * alto && minimo >= FACTOR_ANCHO_RENGLON * alto;
    (filas, ancha)
}

fn renglon_de_fila(its: &[Item], fila: &[usize], hueco_maximo: f64) -> f64 {
    let mut cajas: Vec<(f64, f64)> = fila.iter().map(|&i| (its[i].caja[0], its[i].caja[2])).collect();
    cajas.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (mut x_ini, mut x_fin) = cajas[0];
    let mut mejor = x_fin - x_ini;
    for &(x0, x1) in &cajas[1..] {
        if x0 - x_fin > hueco_maximo {
            x_ini = x0;
        }
        x_fin = x_fin.max(x1);
        mejor = mejor.max(x_fin - x_ini);
    }
    mejor
}

fn filas_por_centro(its: &[Item], grupo: &[usize], tolerancia: f64) -> Vec<Vec<usize>> {
    let mut por_centro = grupo.to_vec();
    por_centro.sort_by(|&a, &b| centro_y(its, a).total_cmp(&centro_y(its, b)));
    let mut filas: Vec<Vec<usize>> = vec![vec![por_centro[0]]];
    let mut suma = centro_y(its, por_centro[0]);
    for &i in &por_centro[1..] {
        let c = centro_y(its, i);
        let n = filas.last().map_or(1, |f| f.len());
        if c - suma / n as f64 <= tolerancia {
            if let Some(f) = filas.last_mut() {
                f.push(i);
            }
            suma += c;
        } else {
            filas.push(vec![i]);
            suma = c;
        }
    }
    filas
}

fn ordenar_bloque(its: &[Item], grupo: &[usize]) -> Vec<usize> {
    if grupo.len() <= 1 {
        return grupo.to_vec();
    }
    let tol = FACTOR_TOLERANCIA_FILA * alto_mediano(its, grupo);
    let mut r = Vec::with_capacity(grupo.len());
    for mut fila in filas_por_centro(its, grupo, tol) {
        fila.sort_by(|&a, &b| its[a].caja[0].total_cmp(&its[b].caja[0]));
        r.extend(fila);
    }
    r
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn it(x0: f64, y0: f64, x1: f64, y1: f64) -> Item {
        Item { caja: [x0, y0, x1, y1], texto: "texto".into() }
    }

    #[test]
    fn filas_por_posicion() {
        // dos renglones desordenados: sale arriba-abajo, izquierda-derecha
        let l = vec![it(300.0, 100.0, 400.0, 120.0), it(10.0, 100.0, 100.0, 120.0), it(10.0, 10.0, 200.0, 30.0)];
        assert_eq!(ordenar(&l, 500.0, 200.0), vec![2, 1, 0]);
    }

    #[test]
    fn dos_columnas_se_leen_enteras() {
        let mut l = Vec::new();
        for k in 0..6 {
            l.push(it(10.0, 10.0 + 25.0 * k as f64, 400.0, 30.0 + 25.0 * k as f64));
            l.push(it(600.0, 10.0 + 25.0 * k as f64, 990.0, 30.0 + 25.0 * k as f64));
        }
        let o = ordenar(&l, 1000.0, 200.0);
        let izq: Vec<usize> = o.iter().copied().filter(|i| i % 2 == 0).collect();
        // las seis de la izquierda van primero, juntas
        assert_eq!(&o[..6], &izq[..]);
    }

    #[test]
    fn formulario_va_por_filas() {
        let l = vec![it(10.0, 10.0, 90.0, 30.0), it(300.0, 10.0, 380.0, 30.0), it(10.0, 40.0, 90.0, 60.0), it(300.0, 40.0, 380.0, 60.0)];
        assert_eq!(ordenar(&l, 500.0, 200.0), vec![0, 1, 2, 3]);
    }

    #[test]
    fn degeneradas_al_final() {
        let l = vec![it(10.0, 10.0, 10.0, 30.0), it(10.0, 40.0, 90.0, 60.0)];
        assert_eq!(ordenar(&l, 500.0, 200.0), vec![1, 0]);
    }
}
