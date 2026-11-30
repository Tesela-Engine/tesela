use ir::{Dim, InfoTensor};
use nucleo::{ErrorMotor, Resultado, Tensor};

pub fn grafo(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Grafo(m.into())
}

pub fn ejec(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Ejecucion(m.into())
}

/// Eje con signo a eje en `0..rango`.
pub fn norm_eje(eje: i64, rango: usize) -> Resultado<usize> {
    let r = rango as i64;
    if eje < -r || eje >= r {
        return Err(grafo(format!("eje {eje} fuera de rango para rango {rango}")));
    }
    Ok(eje.rem_euclid(r) as usize)
}

pub fn entrada<'a>(e: &[Option<&'a Tensor>], i: usize, op: &str) -> Resultado<&'a Tensor> {
    e.get(i).copied().flatten().ok_or_else(|| grafo(format!("{op}: falta la entrada {i}")))
}

pub fn entrada_opt<'a>(e: &[Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    e.get(i).copied().flatten()
}

pub fn info<'a>(e: &[Option<&'a InfoTensor>], i: usize, op: &str) -> Resultado<&'a InfoTensor> {
    e.get(i).copied().flatten().ok_or_else(|| grafo(format!("{op}: falta la entrada {i}")))
}

pub fn info_opt<'a>(e: &[Option<&'a InfoTensor>], i: usize) -> Option<&'a InfoTensor> {
    e.get(i).copied().flatten()
}

pub fn aridad(op: &str, n: usize, min: usize, max: usize) -> Resultado<()> {
    if n < min || n > max {
        return Err(grafo(format!("{op}: {n} entradas, se esperaban de {min} a {max}")));
    }
    Ok(())
}

/// Forma resultante de transmitir (numpy) dos formas.
pub fn forma_broadcast(a: &[usize], b: &[usize]) -> Resultado<Vec<usize>> {
    let r = a.len().max(b.len());
    let mut out = vec![1; r];
    for i in 0..r {
        let da = if i + a.len() >= r { a[i + a.len() - r] } else { 1 };
        let db = if i + b.len() >= r { b[i + b.len() - r] } else { 1 };
        out[i] = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return Err(ejec(format!("formas no transmisibles: {a:?} y {b:?}")));
        };
    }
    // La transmisión amplifica ([n,1] + [1,n] = n²): la forma se comprueba antes de que nadie reserve la salida.
    nucleo::comprobar_forma(&out)?;
    Ok(out)
}

/// `Vec` vacío con capacidad para los elementos de `forma`: comprueba la forma con el tope de elementos por tensor y
/// reserva sin abortar (una reserva que no se puede satisfacer es un error, no la caída del proceso).
/// cuenta como trabajo del nodo, antes de armarlas, listas de posiciones (`usize`) de estos largos: las listas por
/// eje de Slice, Gather, Expand y `tomar` llegan a 8 B por elemento de la salida cuando un eje es enorme.
pub fn cargar_listas(largos: impl IntoIterator<Item = usize>) -> Resultado<()> {
    let n = largos.into_iter().fold(0u64, |a, l| a.saturating_add(l as u64));
    nucleo::presupuesto::cargar_trabajo(n.saturating_mul(std::mem::size_of::<usize>() as u64))
}

pub fn reservar<T>(forma: &[usize]) -> Resultado<Lista<T>> {
    Lista::nueva(nucleo::comprobar_forma(forma)?)
}

/// lista de trabajo de una operación (índices, valores sueltos, copias intermedias) que cuenta en el presupuesto
/// del nodo ANTES de reservarse y se descuenta al soltarse (como un tensor: con la ficha del nodo). Así, una operación
/// que arma listas una y otra vez dentro del mismo nodo (Sum de muchas entradas, TopK fila por fila) no acumula lo ya
/// soltado.
pub struct Lista<T> {
    v: Vec<T>,
    bytes: u64,
    ficha: u64,
}

impl<T> Lista<T> {
    /// Lista vacía con capacidad para `n` elementos, contada antes de reservarse.
    pub fn nueva(n: usize) -> Resultado<Lista<T>> {
        let bytes = (n as u64).saturating_mul(std::mem::size_of::<T>() as u64);
        let ficha = nucleo::presupuesto::cargar_bufer(bytes)?;
        let mut v = Vec::new();
        if v.try_reserve_exact(n).is_err() {
            nucleo::presupuesto::devolver_bufer(bytes, ficha);
            return Err(ejec(format!("sin memoria para {n} elementos")));
        }
        Ok(Lista { v, bytes, ficha })
    }
}

impl<T> std::ops::Deref for Lista<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.v
    }
}

impl<T> std::ops::DerefMut for Lista<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.v
    }
}

impl<T> Drop for Lista<T> {
    fn drop(&mut self) {
        nucleo::presupuesto::devolver_bufer(self.bytes, self.ficha);
    }
}

/// Primer elemento de un tensor que debería ser escalar (error si está vacío, en vez de un pánico por índice).
pub fn escalar_de<T: Copy>(v: &[T]) -> Resultado<T> {
    v.first().copied().ok_or_else(|| ejec("se esperaba un escalar y el tensor está vacío"))
}

/// Transmisión con dimensiones simbólicas.
pub fn dims_broadcast(a: &[Dim], b: &[Dim]) -> Vec<Dim> {
    let r = a.len().max(b.len());
    (0..r)
        .map(|i| {
            let da = if i + a.len() >= r { a[i + a.len() - r].clone() } else { Dim::Fijo(1) };
            let db = if i + b.len() >= r { b[i + b.len() - r].clone() } else { Dim::Fijo(1) };
            if da == db {
                da
            } else if db == Dim::Fijo(1) {
                da
            } else if da == Dim::Fijo(1) {
                db
            } else if let (Dim::Fijo(_), _) = (&da, &db) {
                da
            } else if let (_, Dim::Fijo(_)) = (&da, &db) {
                db
            } else {
                Dim::Desconocida
            }
        })
        .collect()
}

/// Strides de `origen` vistos desde la forma `destino` (0 donde se transmite).
pub fn strides_transmitidos(origen: &[usize], destino: &[usize]) -> Vec<usize> {
    let st = nucleo::strides_contiguos(origen);
    let r = destino.len();
    (0..r)
        .map(|i| {
            if i + origen.len() < r {
                0
            } else {
                let j = i + origen.len() - r;
                if origen[j] == 1 { 0 } else { st[j] }
            }
        })
        .collect()
}

/// Recorre todos los índices de `forma` en orden C llamando a `f(lineal_salida, desplazamiento_a, desplazamiento_b)`.
pub fn recorrer2(forma: &[usize], sa: &[usize], sb: &[usize], mut f: impl FnMut(usize, usize, usize)) {
    let n: usize = forma.iter().product();
    if n == 0 {
        return;
    }
    let r = forma.len();
    let mut idx = vec![0usize; r];
    let (mut oa, mut ob) = (0usize, 0usize);
    for lin in 0..n {
        f(lin, oa, ob);
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            oa += sa[d];
            ob += sb[d];
            if idx[d] < forma[d] {
                break;
            }
            oa -= sa[d] * forma[d];
            ob -= sb[d] * forma[d];
            idx[d] = 0;
        }
    }
}

/// Resuelve el destino de un Reshape (0 copia la dimensión, -1 se infiere).
pub fn resolver_reshape(origen: &[usize], destino: &[i64], permitir_cero: bool) -> Resultado<Vec<usize>> {
    let total: usize = origen.iter().product();
    let mut out = Vec::with_capacity(destino.len());
    let mut menos1: Option<usize> = None;
    let mut producto = 1usize;
    for (i, &d) in destino.iter().enumerate() {
        let v = match d {
            -1 => {
                if menos1.replace(i).is_some() {
                    return Err(grafo("Reshape con más de un -1"));
                }
                1
            }
            0 if !permitir_cero => *origen.get(i).ok_or_else(|| grafo("Reshape: 0 sin dimensión de origen"))?,
            d if d >= 0 => d as usize,
            d => return Err(grafo(format!("Reshape con dimensión negativa {d}"))),
        };
        producto = producto.checked_mul(v).ok_or_else(|| grafo("Reshape desborda"))?;
        out.push(v);
    }
    if let Some(i) = menos1 {
        if producto == 0 || total % producto != 0 {
            return Err(grafo(format!("Reshape: {origen:?} no encaja en {destino:?}")));
        }
        out[i] = total / producto;
    } else if producto != total {
        return Err(grafo(format!("Reshape: {origen:?} no encaja en {destino:?}")));
    }
    Ok(out)
}

/// `salida[i0..ik] = s[Σ offs[d][id]]`: recoge elementos con una lista de posiciones por eje (Slice, Expand), con el último eje
/// en un bucle interno. Mismo resultado que recorrer índice a índice, sin el vector de posiciones intermedio.
pub fn reunir<T: Copy>(s: &[T], forma: &[usize], offs: &[Vec<usize>]) -> Resultado<Lista<T>> {
    // la copia intermedia (del tamaño de la salida) cuenta como trabajo del nodo antes de reservarse.
    let mut sal = reservar::<T>(forma)?;
    let n: usize = forma.iter().product();
    if n == 0 {
        return Ok(sal);
    }
    let r = forma.len();
    if r == 0 {
        sal.push(s[0]);
        return Ok(sal);
    }
    let mut idx = vec![0usize; r - 1];
    loop {
        let base: usize = (0..r - 1).map(|d| offs[d][idx[d]]).sum();
        sal.extend(offs[r - 1].iter().map(|&o| s[base + o]));
        let mut d = r - 1;
        loop {
            if d == 0 {
                return Ok(sal);
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < forma[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}
