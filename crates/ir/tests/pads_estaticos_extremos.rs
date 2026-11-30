//! `pads_estaticos` con `SAME_*` multiplica la dilación
//! por `k − 1`, ambos del modelo. Con valores enormes o un núcleo vacío devuelve `None` (el llamador da error), nunca
//! desborda ni entra en pánico.
use ir::AutoPad;

#[test]
fn pads_estaticos_no_desborda_con_dilacion_y_nucleo_enormes() {
    for ap in [AutoPad::MismoSuperior, AutoPad::MismoInferior] {
        assert_eq!(ap.pads_estaticos([usize::MAX / 2 + 2, 3], [1, 1], [3, 1]), None);
        assert_eq!(ap.pads_estaticos([3, usize::MAX], [1, 1], [1, usize::MAX]), None);
        assert_eq!(ap.pads_estaticos([0, 3], [1, 1], [1, 1]), None, "núcleo vacío");
        assert_eq!(ap.pads_estaticos([3, 3], [1, 1], [0, 1]), None, "dilación cero");
    }
    assert_eq!(AutoPad::MismoSuperior.pads_estaticos([4, 3], [1, 1], [1, 2]), Some([1, 2, 2, 2]));
    assert_eq!(AutoPad::MismoInferior.pads_estaticos([4, 3], [1, 1], [1, 2]), Some([2, 2, 1, 2]));
}
