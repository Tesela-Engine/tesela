//! Plazo y cancelación en los núcleos rápidos. Los núcleos SIMD reparten su trabajo entre los hilos de la reserva,
//! que no ven el contexto de presupuesto del hilo que llama (es por hilo): el punto de control va en el hilo que llama,
//! entre bloques de trabajo. Solo con plazo o cancelación y un trabajo de más de dos bloques se parte la llamada; sin
//! plazo, o para lo de tamaño normal, la llamada es la de siempre (una multiplicación y una comparación).
use nucleo::{Resultado, presupuesto};

/// Operaciones (MAC, comparaciones o pasos por elemento) de un bloque entre dos puntos de control: unos 10 ms en 8
/// hilos y menos de 0.1 s en uno.
pub(crate) const BLOQUE: u64 = 1 << 32;

/// ¿Partir un núcleo de `trabajo` operaciones? Solo si pasa de dos bloques y hay plazo o cancelación en el hilo.
#[inline]
pub(crate) fn partir(trabajo: u64) -> bool {
    trabajo > 2 * BLOQUE && presupuesto::vigilado()
}

/// MAC por segundo y por hilo que ningún núcleo de esta máquina alcanza (AVX-512: 2 FMA de 16 carriles a 6 GHz son
/// 1.9·10^11 < 2^38).
const PICO_MAC_HILO: f64 = (1u64 << 38) as f64;

/// Antes de un trabajo de `mac` MAC sin puntos de control adentro: si ni a la velocidad pico de todos los núcleos cabe en
/// lo que queda del plazo, no puede terminar a tiempo y se corta ya.
pub(crate) fn alcanza(mac: u64) -> Resultado<()> {
    let Some(resta) = presupuesto::restante() else { return Ok(()) };
    let nucleos = std::thread::available_parallelism().map_or(256, |n| n.get()) as f64;
    let minimo = mac as f64 / (PICO_MAC_HILO * nucleos);
    if minimo > resta.as_secs_f64() {
        return Err(nucleo::ErrorMotor::Ejecucion(format!(
            "plazo vencido (TESELA_PLAZO_MS): la convolución necesita al menos {minimo:.1} s y quedan {:.1} s",
            resta.as_secs_f64()
        )));
    }
    Ok(())
}

/// Piezas de un GEMM por lotes de `m` filas: grupos de lotes enteros o tramos de filas de un lote, de a lo sumo `BLOQUE`
/// MAC cada una (salvo una fila sola, que ya es lo mínimo: n·k <= el tope por tensor). Los desplazamientos de A y C se
/// corren con la fila, así que el epílogo ve la misma fila global (`oc / n + r`).
pub(crate) fn piezas_gemm(m: usize, n: usize, k: usize, offs: &[(usize, usize, usize)]) -> Vec<(usize, Vec<(usize, usize, usize)>)> {
    let por_fila = (n as u64).saturating_mul(k as u64).max(1);
    let por_lote = por_fila.saturating_mul(m as u64).max(1);
    if por_lote <= BLOQUE {
        let g = (BLOQUE / por_lote).max(1) as usize;
        return offs.chunks(g).map(|c| (m, c.to_vec())).collect();
    }
    let filas = (BLOQUE / por_fila).max(1) as usize;
    let mut v = Vec::new();
    for &(oa, ob, oc) in offs {
        let mut r = 0;
        while r < m {
            let mm = filas.min(m - r);
            v.push((mm, vec![(oa + r * k, ob, oc + r * n)]));
            r += mm;
        }
    }
    v
}

/// Corre `tareas` (de unas `costo` operaciones cada una) en grupos de a lo sumo `BLOQUE` operaciones, con un punto de
/// control antes de cada grupo; `correr` reparte un grupo entre los hilos.
pub(crate) fn por_grupos<T>(tareas: Vec<T>, costo: u64, mut correr: impl FnMut(Vec<T>)) -> Resultado<()> {
    let por = (BLOQUE / costo.max(1)).max(1) as usize;
    let mut it = tareas.into_iter().peekable();
    while it.peek().is_some() {
        presupuesto::comprobar()?;
        correr(it.by_ref().take(por).collect());
    }
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn las_piezas_cubren_el_gemm_una_vez() {
        for &(m, n, k, lotes) in &[(3usize, 5usize, 7usize, 4usize), (1 << 12, 1 << 12, 1 << 12, 2), (1 << 20, 1 << 6, 1 << 8, 1), (2, 1 << 15, 1 << 15, 3)] {
            let offs: Vec<_> = (0..lotes).map(|i| (i * m * k, 0, i * m * n)).collect();
            let piezas = piezas_gemm(m, n, k, &offs);
            let mut filas_c: Vec<usize> = Vec::new();
            for (mm, l) in &piezas {
                for &(oa, _, oc) in l {
                    assert_eq!(oa / k, oc / n, "A y C se corren juntas");
                    assert!((*mm as u64) * (n as u64) * (k as u64) <= BLOQUE.max((n * k) as u64) || l.len() > 1);
                    filas_c.extend((0..*mm).map(|r| oc / n + r));
                }
            }
            filas_c.sort();
            assert_eq!(filas_c, (0..lotes * m).collect::<Vec<_>>(), "cada fila de C una vez ({m}x{n}x{k}, {lotes} lotes)");
        }
    }
}
