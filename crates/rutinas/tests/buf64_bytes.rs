//! la vista en bytes de `Buf64` (la usa la copia u8 de la entrada del det en la extensión de Python).
use rutinas::Buf64;

#[test]
fn la_vista_en_bytes_es_la_del_f32_y_cubre_todo_el_bufer() {
    for n in [1usize, 3, 16 * 1024 + 5, 300_000] {
        let mut b = Buf64::sin_iniciar(n);
        assert_eq!(b.como_bytes().len(), 4 * n);
        assert_eq!(b.como_mut_bytes().len(), 4 * n);
        for (i, x) in b.como_mut_bytes().iter_mut().enumerate() {
            *x = (i * 7 + 3) as u8;
        }
        for (i, v) in b.como_ref().iter().enumerate() {
            let e: [u8; 4] = std::array::from_fn(|k| ((4 * i + k) * 7 + 3) as u8);
            assert_eq!(v.to_ne_bytes(), e, "f32 {i} de {n}");
        }
        assert!(b.como_bytes().iter().enumerate().all(|(i, &x)| x == (i * 7 + 3) as u8));
        assert_eq!(b.como_bytes().as_ptr() as usize % 64, 0, "alineado a 64 como el f32");
    }
}
