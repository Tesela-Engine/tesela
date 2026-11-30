//! `reserva::tomar` sin acierto cuenta el bloque como en uso antes de que quien llama lo reserve. Si esa
//! reserva falla («sin memoria»), no hay devolución: la cuenta en uso quedaba inflada para siempre. En el estrés de
//! cortes, tras `liberar()`, quedaban 179 MB «en uso» contra 11 MB de base. Binario aparte: la cuenta es global.

#[test]
fn un_sin_memoria_no_deja_la_reserva_en_uso_inflada() {
    let antes = rutinas::estado_reserva().0;
    // 4 TiB de f32: ninguna máquina de pruebas lo reserva
    for n in [1usize << 40, (1 << 40) + 12_345] {
        assert!(rutinas::Buf64::probar_ceros(n).is_err());
        assert!(rutinas::Buf64::probar_sin_iniciar(n).is_err());
    }
    assert_eq!(rutinas::estado_reserva().0, antes, "la cuenta en uso creció con reservas que fallaron");
    // y una que sí se reserva vuelve a la cuenta de antes al soltarse
    drop(rutinas::Buf64::probar_ceros(1 << 20).expect("4 MiB"));
    assert_eq!(rutinas::estado_reserva().0, antes);
}
