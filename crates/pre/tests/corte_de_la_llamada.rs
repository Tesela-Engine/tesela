//! el pre mira el corte de la llamada antes de la ingesta y de cada receta.
use std::sync::atomic::{AtomicUsize, Ordering};

use ocr::Imagen;
use pre::{Opciones, procesar_imagen, procesar_imagen_con};

/// Página BGR de grises con texto falso (barras) y ruido de sal: el diagnóstico la ve ruidosa.
fn pagina() -> Imagen {
    let (alto, ancho) = (600usize, 450usize);
    let mut datos = vec![235u8; alto * ancho * 3];
    let mut s = 12345u32;
    for y in 0..alto {
        for x in 0..ancho {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let tinta = (y / 12) % 3 == 0 && (x / 7) % 4 != 0;
            let v = if tinta { 30 } else if s >> 28 == 0 { 0 } else { 235 };
            datos[(y * ancho + x) * 3..(y * ancho + x + 1) * 3].fill(v);
        }
    }
    Imagen { alto, ancho, canales: 3, datos }
}

#[test]
fn sin_corte_sale_igual_que_sin_la_opcion() {
    let img = pagina();
    let (a, ia) = procesar_imagen(&img, 300);
    let nunca = || false;
    let (b, ib) = procesar_imagen_con(&img, 300, &Opciones { cortar: Some(&nunca), ..Default::default() });
    assert!(!ib.cortada);
    assert_eq!((a.alto, a.ancho, a.canales), (b.alto, b.ancho, b.canales));
    assert!(a.datos == b.datos, "la opción de corte no debe cambiar la salida");
    assert_eq!(ia.tiempos_ms.iter().map(|t| t.0).collect::<Vec<_>>(), ib.tiempos_ms.iter().map(|t| t.0).collect::<Vec<_>>());
}

#[test]
fn cortado_de_entrada_no_ingiere_ni_corrige() {
    let siempre = || true;
    let (s, inf) = procesar_imagen_con(&pagina(), 300, &Opciones { cortar: Some(&siempre), ..Default::default() });
    assert!(inf.cortada);
    assert_eq!((s.alto, s.ancho), (0, 0));
    assert!(s.datos.is_empty());
    assert_eq!(inf.tiempos_ms.iter().map(|t| t.0).collect::<Vec<_>>(), vec!["a_plano"]);
}

#[test]
fn se_corta_entre_recetas_y_no_dentro() {
    let img = pagina();
    let (_, completo) = procesar_imagen(&img, 300);
    let recetas: Vec<&str> = completo.tiempos_ms.iter().map(|t| t.0).filter(|n| !matches!(*n, "a_plano" | "ingesta" | "replicar")).collect();
    assert!(recetas.len() >= 2, "la página de prueba debe pasar por el diagnóstico y al menos una receta: {recetas:?}");
    // la k-ésima consulta dice que sí: corren exactamente las k-1 primeras etapas mirables (ingesta, diagnóstico, recetas)
    for k in 2..=recetas.len() + 1 {
        let n = AtomicUsize::new(0);
        let a_la_k = || n.fetch_add(1, Ordering::Relaxed) + 1 >= k;
        let (s, inf) = procesar_imagen_con(&img, 300, &Opciones { cortar: Some(&a_la_k), ..Default::default() });
        assert!(inf.cortada, "k={k}");
        assert!(s.datos.is_empty(), "k={k}");
        assert_eq!(n.load(Ordering::Relaxed), k, "se dejó de mirar tras el primer sí");
        let corridas: Vec<&str> = inf.tiempos_ms.iter().map(|t| t.0).filter(|n| !matches!(*n, "a_plano" | "ingesta" | "replicar")).collect();
        assert_eq!(corridas, recetas[..k - 2], "k={k}");
    }
}
