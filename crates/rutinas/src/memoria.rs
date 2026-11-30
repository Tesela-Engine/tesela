//! Reservas falibles. `vec![0; n]`, `Vec::with_capacity` y `resize` llaman a `handle_alloc_error`
//! cuando el sistema no da la memoria, y eso ABORTA el proceso. Las reservas cuyo tamaño sale de la entrada (imágenes,
//! recortes, búferes de activación, scratch) pasan por aquí y devuelven `SinMemoria`, que quien llama convierte en el
//! error de esa llamada o de esa página.
//!
//! Costo: una comprobación por búfer. `ceros` pide la memoria ya puesta a cero al sistema (`alloc_zeroed`, igual que
//! `vec![0; n]`), sin la pasada de escritura que costaría `try_reserve` + `resize` (medido: +11 % sobre reservar y
//! tocar 32 MB).

use std::alloc::Layout;

/// La reserva de `bytes` no cupo (o su tamaño desborda `usize`: entonces `bytes == usize::MAX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinMemoria {
    pub bytes: usize,
}

impl std::fmt::Display for SinMemoria {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.bytes == usize::MAX {
            write!(f, "sin memoria: el tamaño de la reserva desborda")
        } else {
            write!(f, "sin memoria para reservar {} bytes", self.bytes)
        }
    }
}

impl std::error::Error for SinMemoria {}

/// Texto con que empieza todo `SinMemoria` mostrado: quien recibe el error como texto (el motor de páginas) distingue
/// así la falta de memoria de los demás fallos.
pub const MARCA: &str = "sin memoria";

/// El mensaje (de error o de pánico) viene de una reserva que no cupo.
pub fn es_sin_memoria(mensaje: &str) -> bool {
    mensaje.contains(MARCA)
}

/// El mensaje de un pánico atrapado por `catch_unwind`, si es texto.
pub fn mensaje_de_panico(p: &(dyn std::any::Any + Send)) -> Option<&str> {
    p.downcast_ref::<&str>().copied().or_else(|| p.downcast_ref::<String>().map(String::as_str))
}

fn falta<T>(n: usize) -> SinMemoria {
    SinMemoria { bytes: n.checked_mul(std::mem::size_of::<T>()).unwrap_or(usize::MAX) }
}

/// Tipos cuyo patrón de bits todo en cero es un valor válido.
///
/// # Safety
/// Quien implementa garantiza que `size_of::<T>()` bytes en cero son un `T` válido.
pub unsafe trait Cero: Copy {}

// SAFETY: los enteros y los flotantes IEEE aceptan cualquier patrón de bits; el todo-cero es 0 (o +0.0).
unsafe impl Cero for u8 {}
unsafe impl Cero for u16 {}
unsafe impl Cero for u32 {}
unsafe impl Cero for u64 {}
unsafe impl Cero for usize {}
unsafe impl Cero for i8 {}
unsafe impl Cero for i16 {}
unsafe impl Cero for i32 {}
unsafe impl Cero for i64 {}
unsafe impl Cero for f32 {}
unsafe impl Cero for f64 {}
// SAFETY: el byte 0 es `false`.
unsafe impl Cero for bool {}

/// `vec![0; n]` falible.
pub fn ceros<T: Cero>(n: usize) -> Result<Vec<T>, SinMemoria> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if std::mem::size_of::<T>() == 0 {
        // SAFETY: `T: Cero` garantiza que el todo-cero es un `T` válido (aquí, el único valor de un tipo sin bytes).
        return Ok(vec![unsafe { std::mem::zeroed::<T>() }; n]);
    }
    let l = Layout::array::<T>(n).map_err(|_| falta::<T>(n))?;
    // SAFETY: `l.size() > 0` (n > 0 y `T` no es de tamaño cero).
    let p = unsafe { std::alloc::alloc_zeroed(l) }.cast::<T>();
    // Sabotaje 1 del banco: una lectura sin iniciar de verdad.
    #[cfg(feature = "veneno")]
    let p = if entorno::veneno::sabotaje() == 1 && !p.is_null() {
        // SAFETY: como arriba; el bloque en cero se suelta y el nuevo queda sin iniciar a propósito (en el banco, solo
        // f32: cualquier patrón de bits es válido).
        unsafe {
            std::alloc::dealloc(p.cast(), l);
            std::alloc::alloc(l).cast::<T>()
        }
    } else {
        p
    };
    if p.is_null() {
        return Err(SinMemoria { bytes: l.size() });
    }
    // SAFETY: `p` sale del asignador global con `Layout::array::<T>(n)`, que es exactamente el `Layout` con que
    // `Vec<T>` libera una capacidad `n` (mismo tamaño y misma alineación); los `n` elementos están iniciados porque la
    // memoria viene en cero y el cero es un `T` válido (`T: Cero`).
    Ok(unsafe { Vec::from_raw_parts(p, n, n) })
}

/// `vec![x; n]` falible.
pub fn llenos<T: Clone>(n: usize, x: T) -> Result<Vec<T>, SinMemoria> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| falta::<T>(n))?;
    v.resize(n, x);
    Ok(v)
}

/// `Vec::with_capacity(n)` falible.
pub fn con_capacidad<T>(n: usize) -> Result<Vec<T>, SinMemoria> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| falta::<T>(n))?;
    Ok(v)
}

/// `v.resize(n, x)` falible, con el mismo crecimiento amortizado que `resize` (no achica la capacidad).
pub fn redimensionar<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> Result<(), SinMemoria> {
    if n > v.len() {
        v.try_reserve(n - v.len()).map_err(|_| falta::<T>(n))?;
    }
    v.resize(n, x);
    Ok(())
}

/// `s.to_vec()` falible.
pub fn copia<T: Clone>(s: &[T]) -> Result<Vec<T>, SinMemoria> {
    let mut v = con_capacidad(s.len())?;
    v.extend_from_slice(s);
    Ok(v)
}

/// Como `ceros`, para funciones de imagen sin `Result` que siempre corren dentro de un `catch_unwind` (el pre de la
/// página): una reserva que no cabe es un PÁNICO con mensaje (que la página convierte en su error) y no un aborto.
pub fn ceros_o_panico<T: Cero>(n: usize) -> Vec<T> {
    ceros(n).unwrap_or_else(|e| panic!("{e}"))
}

/// Como `llenos`, con pánico en vez de error (ver `ceros_o_panico`).
pub fn llenos_o_panico<T: Clone>(n: usize, x: T) -> Vec<T> {
    llenos(n, x).unwrap_or_else(|e| panic!("{e}"))
}

/// Como `con_capacidad`, con pánico en vez de error (ver `ceros_o_panico`).
pub fn con_capacidad_o_panico<T>(n: usize) -> Vec<T> {
    con_capacidad(n).unwrap_or_else(|e| panic!("{e}"))
}

/// Como `copia`, con pánico en vez de error (ver `ceros_o_panico`).
pub fn copia_o_panico<T: Clone>(s: &[T]) -> Vec<T> {
    copia(s).unwrap_or_else(|e| panic!("{e}"))
}

/// `iter.collect::<Vec<_>>()` de un iterador que da `n` elementos, con la reserva hecha antes y con pánico en vez de
/// aborto si no cabe (ver `ceros_o_panico`). Si diera más de `n`, el resto crece como `collect`.
pub fn recoger_o_panico<T>(n: usize, iter: impl Iterator<Item = T>) -> Vec<T> {
    let mut v = con_capacidad_o_panico(n);
    v.extend(iter);
    v
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// `probar_clonar` copia lo mismo que `clone`, con los campos opcionales puestos o no.
    #[test]
    fn probar_clonar_da_lo_mismo_que_clone() {
        let p = crate::Params { pesos: vec![1.0, 2.0], sesgo: Some(vec![3.0]), escala: None, desplazamiento: Some(vec![]), activacion: crate::Activacion::Relu, residual_antes: true };
        let q = p.probar_clonar().unwrap();
        assert_eq!(format!("{p:?}"), format!("{q:?}"));
    }

    #[test]
    fn ceros_da_lo_mismo_que_vec() {
        for n in [0usize, 1, 7, 4096, 1 << 20] {
            assert_eq!(ceros::<f32>(n).unwrap(), vec![0f32; n]);
            assert_eq!(ceros::<u8>(n).unwrap(), vec![0u8; n]);
            assert_eq!(ceros::<i64>(n).unwrap(), vec![0i64; n]);
            assert_eq!(ceros::<bool>(n).unwrap(), vec![false; n]);
            assert_eq!(ceros::<f32>(n).unwrap().capacity(), n);
        }
    }

    #[test]
    fn un_tamano_imposible_es_un_error_y_no_un_aborto() {
        use std::hint::black_box;
        assert_eq!(ceros::<f32>(usize::MAX / 2).unwrap_err().bytes, usize::MAX);
        // sin `black_box`, LLVM quita en Linux la pareja reserva/liberación de un `Vec` que no se usa y da la
        // reserva por buena (la prueba fallaba allí; en código real el búfer se usa y la reserva no se puede quitar)
        assert!(black_box(ceros::<u8>(black_box(isize::MAX as usize))).is_err());
        assert!(llenos(usize::MAX / 8, 1.0f64).is_err());
        assert!(con_capacidad::<u32>(usize::MAX / 2).is_err());
        let mut v = vec![1u8; 3];
        assert!(redimensionar(&mut v, isize::MAX as usize, 0).is_err());
        assert_eq!(v, [1, 1, 1]);
        assert!(std::panic::catch_unwind(|| ceros_o_panico::<f32>(usize::MAX / 2)).is_err());
    }

    #[test]
    fn redimensionar_y_copia_como_las_infalibles() {
        let mut a = vec![1i32, 2];
        let mut b = a.clone();
        redimensionar(&mut a, 5, 9).unwrap();
        b.resize(5, 9);
        assert_eq!(a, b);
        redimensionar(&mut a, 1, 0).unwrap();
        assert_eq!(a, [1]);
        assert_eq!(copia(&[3u16, 4]).unwrap(), vec![3, 4]);
        assert_eq!(llenos(3, 2.5f32).unwrap(), vec![2.5; 3]);
    }
}
