//! Hilos anclados a procesadores lógicos. Solo Windows; en otros sistemas no hace nada.
//!
//! `TESELA_FIJAR="paso[,base]"`: el hilo `i` va al procesador lógico `base + i·paso` (con SMT adyacente, paso 2 = un hilo por
//! núcleo físico). `TESELA_FIJAR="lista:a,b,c"`: el hilo `i` va al procesador lógico `lista[i]` (roles por CCD).
//! Sin la variable no se ancla nada.
#![allow(unsafe_code)]

#[derive(Debug, PartialEq)]
enum Fijado {
    Paso(usize, usize),
    Lista(Vec<usize>),
}

fn parsear(v: &str) -> Option<Fijado> {
    if let Some(l) = v.trim().strip_prefix("lista:") {
        let lista: Vec<usize> = l.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        return if lista.is_empty() { None } else { Some(Fijado::Lista(lista)) };
    }
    let mut p = v.split(',');
    let paso: usize = p.next()?.trim().parse().ok()?;
    let base: usize = p.next().and_then(|b| b.trim().parse().ok()).unwrap_or(0);
    Some(Fijado::Paso(paso, base))
}

/// Procesador lógico del hilo `i`; `None` si `base + i·paso` no cabe en `usize` (envolvía y anclaba a otro).
fn lp_de(f: &Fijado, i: usize) -> Option<usize> {
    match f {
        Fijado::Paso(paso, base) => i.checked_mul(*paso)?.checked_add(*base),
        Fijado::Lista(l) => Some(l[i % l.len()]),
    }
}

fn config() -> Option<&'static Fijado> {
    static C: std::sync::OnceLock<Option<Fijado>> = std::sync::OnceLock::new();
    C.get_or_init(|| parsear(&entorno::var("FIJAR").ok()?)).as_ref()
}

// HANDLE es un puntero: declararlo como entero no tiene ABI garantizada y Miri lo rechaza.
#[cfg(windows)]
type Manejador = *mut std::ffi::c_void;

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> Manejador;
    fn SetThreadAffinityMask(hilo: Manejador, mascara: usize) -> usize;
    fn GetCurrentProcess() -> Manejador;
    fn GetProcessAffinityMask(proceso: Manejador, mascara_proceso: *mut usize, mascara_sistema: *mut usize) -> i32;
}

/// Procesadores lógicos que permite la máscara de afinidad del proceso (Windows; `None` en otros sistemas, donde
/// `available_parallelism` ya la respeta, o si la llamada falla).
pub fn procesadores_permitidos() -> Option<usize> {
    // Miri no implementa GetProcessAffinityMask; sin máscara se usa `available_parallelism`.
    #[cfg(all(windows, not(miri)))]
    {
        let (mut proceso, mut sistema) = (0usize, 0usize);
        // SEGURIDAD: pseudo-manejador del proceso actual y dos punteros a variables locales vivas y escribibles.
        let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut proceso, &mut sistema) };
        if ok != 0 && proceso != 0 {
            return Some(proceso.count_ones() as usize);
        }
        None
    }
    #[cfg(any(not(windows), miri))]
    None
}

/// Ancla el hilo actual al procesador que toca al hilo de trabajo `i` (si `TESELA_FIJAR` está puesta).
pub fn fijar_hilo(i: usize) {
    let Some(lp) = config().and_then(|f| lp_de(f, i)) else { return };
    #[cfg(windows)]
    if lp < usize::BITS as usize {
        // SAFETY: llamada a la API de Windows con el pseudo-manejador del hilo actual y una máscara de un solo bit.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), 1usize << lp);
        }
    }
    #[cfg(not(windows))]
    let _ = lp;
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn paso_y_base() {
        assert_eq!(parsear("2"), Some(Fijado::Paso(2, 0)));
        assert_eq!(parsear("2,4"), Some(Fijado::Paso(2, 4)));
        assert_eq!(lp_de(&Fijado::Paso(2, 4), 3), Some(10));
    }

    #[test]
    fn paso_o_base_enormes_no_envuelven() {
        // `TESELA_FIJAR=9223372036854775808` daba 2·2^63 = 0 al hilo 2 (anclado al procesador 0) y en debug, pánico
        let f = parsear("9223372036854775808").unwrap();
        assert_eq!(lp_de(&f, 0), Some(0));
        assert_eq!(lp_de(&f, 2), None);
        assert_eq!(lp_de(&parsear("1,18446744073709551615").unwrap(), 1), None);
        assert_eq!(lp_de(&parsear("18446744073709551615").unwrap(), 1), Some(usize::MAX));
    }

    #[test]
    fn lista_por_rol() {
        let f = parsear("lista:12, 14,0").unwrap();
        assert_eq!(f, Fijado::Lista(vec![12, 14, 0]));
        assert_eq!((lp_de(&f, 0), lp_de(&f, 2), lp_de(&f, 3)), (Some(12), Some(0), Some(12)));
    }

    #[test]
    fn entradas_invalidas() {
        assert_eq!(parsear("lista:"), None);
        assert_eq!(parsear("lista:x,y"), None);
        assert_eq!(parsear("x"), None);
    }
}
