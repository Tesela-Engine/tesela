//! forma de cada paso del rec para un ancho dado.  formas_pasos_rec <modelo> <ancho>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let w: usize = a[2].parse().unwrap();
    let plan = rapido::compilar_con(&bytes, rapido::Precision::F32).expect("compila");
    let mut tr = rapido::Trabajador::nuevo(&plan);
    let x = vec![0.1f32; 3 * 48 * w];
    for (i, (n, e, s)) in plan.trazar_formas(&mut tr, &x, w).unwrap().iter().enumerate() {
        println!("{i}	{n}	{e:?}	{s:?}");
    }
}
