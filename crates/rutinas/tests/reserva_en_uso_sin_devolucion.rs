//! `tomar` de la reserva de rutinas carga «en uso» antes de que quien llama reserve; si esa reserva
//! no cabía (`Buf64::probar_*` devuelve `SinMemoria`), lo cargado no se devolvía nunca y `estado_reserva` (que la
//! extensión de Python expone) crecía 4 TiB por cada intento. Binario propio: el contador es del proceso, y las pruebas de
//! este binario van en serie (`SERIE`).

static SERIE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn una_reserva_que_no_cabe_no_queda_en_uso() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let antes = rutinas::estado_reserva().0;
    let n = 1usize << 40; // 4 TiB de f32: ningún sistema de prueba los compromete
    for _ in 0..2 {
        assert!(rutinas::Buf64::probar_ceros(n).is_err());
        assert!(rutinas::Buf64::probar_sin_iniciar(n).is_err());
    }
    assert_eq!(rutinas::estado_reserva().0, antes, "quedó contado en uso lo que no se reservó");
}

/// limita lo que retiene la reserva de rutinas, mientras corre una ejecución con tope M, a M/16
/// (`con_tope_hilo`). Sin mirar ese tope del hilo, un búfer de 4 MiB soltado bajo un tope de 1 MiB quedaba retenido.
#[test]
fn el_tope_del_hilo_limita_lo_retenido() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    rutinas::vaciar_reserva();
    let tope = 1usize << 20;
    {
        let _g = rutinas::con_tope_hilo(tope);
        drop(rutinas::Buf64::probar_ceros(1 << 20).unwrap()); // 4 MiB
        let retenido = rutinas::estado_reserva().1;
        assert!(retenido <= tope, "con un tope del hilo de {tope} B la reserva retiene {retenido} B");
    }
    // sin el tope del hilo vuelve el global (1 GiB por defecto): el mismo búfer sí se retiene
    drop(rutinas::Buf64::probar_ceros(1 << 20).unwrap());
    assert!(rutinas::estado_reserva().1 >= 4 << 20, "sin tope del hilo la reserva debía retener el búfer");
    rutinas::vaciar_reserva();
}
