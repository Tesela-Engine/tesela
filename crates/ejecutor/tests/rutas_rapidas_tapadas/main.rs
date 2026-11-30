//! ninguna ruta rápida queda tapada por otra del mismo (dominio, tipo). `Registro::reemplazar` descarta lo instalado
//! antes: `Equal` y `Where` estuvieron meses registrados dos veces y la primera nunca corría. Las sustituciones repetidas
//! que son a propósito van en `PERMITIDAS` con su razón; cualquier otra hace fallar la prueba.
use ops_ref::Registro;

/// (dominio, tipo, razón).
const PERMITIDAS: &[(&str, &str, &str)] = &[
    ("", "Softmax", "los cuerpos de Loop/If sustituyen el Softmax por el vectorial de filas cortas"),
    ("", "MatMul", "el registro bf16 de los cuerpos sustituye el MatMul por el de B repetida en bf16"),
];

fn repetidas(r: &Registro) -> Vec<(String, String)> {
    r.sustituidos_varias_veces().into_iter().filter(|(d, t)| !PERMITIDAS.iter().any(|(pd, pt, _)| pd == d && pt == t)).collect()
}

#[test]
fn ninguna_ruta_rapida_queda_tapada() {
    let ampliaciones: [(&str, fn(&mut Registro)); 4] = [
        ("ampliar", ejecutor::rapidas::ampliar),
        ("ampliar_con(libre)", |r| ejecutor::rapidas::ampliar_con(r, 64)),
        ("ampliar_cuerpo", ejecutor::rapidas::ampliar_cuerpo),
        ("ampliar_cuerpo_bf16", ejecutor::rapidas::ampliar_cuerpo_bf16),
    ];
    for (nombre, f) in ampliaciones {
        let mut r = Registro::referencia();
        f(&mut r);
        assert_eq!(repetidas(&r), Vec::<(String, String)>::new(), "{nombre}: rutas tapadas por una segunda sustitución");
    }
}

#[test]
fn lo_permitido_sigue_siendo_necesario() {
    // Si una excepción ya no se repite, hay que quitarla de la lista: así la lista no se llena de restos.
    let mut r = Registro::referencia();
    ejecutor::rapidas::ampliar_cuerpo_bf16(&mut r);
    let rep = r.sustituidos_varias_veces();
    for (d, t, _) in PERMITIDAS {
        assert!(rep.iter().any(|(rd, rt)| rd == d && rt == t), "{t} ya no se sustituye dos veces: quítelo de PERMITIDAS");
    }
}
