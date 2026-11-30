//! Tope de flotantes empaquetados por compilación.
//!
//! Empaquetar copia los pesos y los rellena: la densa NCHWc16 lleva `cin` y `cout` a múltiplos de 16 (hasta 256× los
//! pesos del modelo con `cin = cout = 1`), y cada nodo empaqueta su copia aunque varios compartan el mismo inicializador
//! (N nodos sobre un peso = N copias). Un modelo pequeño podía así pedir gigabytes al compilar. Quien compila un modelo
//! ajeno abre un tope proporcional al modelo con `con_tope`; cada empaquetado lo descuenta y, si no cabe, la capa da
//! error (o el empaquetado `None`) y el llamador sigue sin ella. Sin tope abierto (pruebas, bancos), no se cuenta nada.
//! El contexto es del hilo: las compilaciones corren en un solo hilo.
use std::cell::Cell;

use crate::ErrorRutinas;

thread_local! {
    /// (tope, usados) en flotantes de la compilación en curso de este hilo.
    static TOPE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Guarda del tope: al soltarse se cierra (si la abrió ella; una compilación anidada comparte el de afuera).
pub struct Guarda {
    abrio: bool,
}

impl Drop for Guarda {
    fn drop(&mut self) {
        if self.abrio {
            TOPE.with(|t| t.set(None));
        }
    }
}

/// Abre un tope de `flotantes` empaquetados para la compilación en curso de este hilo.
pub fn con_tope(flotantes: usize) -> Guarda {
    TOPE.with(|t| {
        if t.get().is_some() {
            return Guarda { abrio: false };
        }
        t.set(Some((flotantes, 0)));
        Guarda { abrio: true }
    })
}

/// Tope razonable para un modelo con `pesos` flotantes: 4× los pesos (el relleno de un modelo real no pasa de ~1.3×;
/// bf16 suma media copia) más 64 MiB para capas pequeñas.
pub fn tope_para(pesos: usize) -> usize {
    pesos.saturating_mul(4).saturating_add(1 << 24)
}

/// Flotantes empaquetados en la compilación en curso (0 sin tope abierto).
pub fn usados() -> usize {
    TOPE.with(|t| t.get().map_or(0, |(_, u)| u))
}

/// Descuenta `n` flotantes del tope abierto; error si no caben (y entonces no se descuentan).
pub(crate) fn tomar(n: usize) -> Result<(), ErrorRutinas> {
    TOPE.with(|t| {
        let Some((tope, usados)) = t.get() else { return Ok(()) };
        match usados.checked_add(n).filter(|&u| u <= tope) {
            Some(u) => {
                t.set(Some((tope, u)));
                Ok(())
            }
            None => Err(ErrorRutinas::Forma(format!(
                "los pesos empaquetados pasan del tope de la compilación ({} M flotantes ya, {} M más, tope {} M)",
                usados >> 20,
                n >> 20,
                tope >> 20
            ))),
        }
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn tope_por_compilacion() {
        assert!(tomar(usize::MAX).is_ok(), "sin tope no se cuenta");
        {
            let _g = con_tope(100);
            assert!(tomar(60).is_ok());
            assert!(tomar(50).is_err());
            {
                let _h = con_tope(1 << 40);
                assert!(tomar(41).is_err(), "la anidada comparte el tope de afuera");
            }
            assert!(tomar(40).is_ok());
            assert_eq!(usados(), 100);
        }
        assert_eq!(usados(), 0);
    }
}
