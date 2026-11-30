//! Búferes con página de guarda para cazar accesos fuera del slice en los núcleos `unsafe`.
//!
//! Cada búfer vive en su propia reserva de `VirtualAlloc` con una página `PAGE_NOACCESS` pegada a uno de sus extremos:
//! con `Lado::Final` el último elemento termina justo antes de la guarda (caza lecturas y escrituras más allá del final:
//! colas de tile, máscaras, epílogos); con `Lado::Inicio` el primero empieza justo después (caza accesos antes del
//! inicio: relleno, desplazamientos negativos). Una violación de acceso tumba el proceso de pruebas; un manejador
//! vectorizado imprime antes el último caso registrado con `caso(...)`, la dirección y si fue lectura o escritura.
//!
//! Para ver el caso exacto conviene `-- --test-threads=1`. Solo Windows (en otros sistemas los búferes son `Vec` sin
//! guarda y las pruebas siguen valiendo como comparación contra la referencia).
#![allow(dead_code, unsafe_code)]

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lado {
    Final,
    Inicio,
}

pub const LADOS: [Lado; 2] = [Lado::Final, Lado::Inicio];

#[cfg(windows)]
mod so {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_NOACCESS: u32 = 0x01;

    #[repr(C)]
    pub struct RegistroExcepcion {
        pub codigo: u32,
        pub banderas: u32,
        pub anidado: *mut RegistroExcepcion,
        pub direccion: *mut c_void,
        pub n_param: u32,
        pub info: [usize; 15],
    }
    #[repr(C)]
    pub struct PunterosExcepcion {
        pub registro: *mut RegistroExcepcion,
        pub contexto: *mut c_void,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(dir: *mut c_void, tam: usize, tipo: u32, prot: u32) -> *mut c_void;
        pub fn VirtualProtect(dir: *mut c_void, tam: usize, prot: u32, viejo: *mut u32) -> i32;
        pub fn VirtualFree(dir: *mut c_void, tam: usize, tipo: u32) -> i32;
        pub fn AddVectoredExceptionHandler(primero: u32, f: unsafe extern "system" fn(*mut PunterosExcepcion) -> i32) -> *mut c_void;
    }
}

const PAGINA: usize = 4096;

static CASO: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Registra el caso en curso (lo imprime el manejador si hay una violación de acceso).
pub fn caso(desc: impl Into<String>) {
    instalar();
    if let Ok(mut c) = CASO.lock() {
        *c = desc.into();
    }
}

#[cfg(windows)]
unsafe extern "system" fn manejador(p: *mut so::PunterosExcepcion) -> i32 {
    // SAFETY: el sistema pasa punteros válidos durante la llamada.
    let r = unsafe { &*(*p).registro };
    if r.codigo == 0xC000_0005 {
        let tipo = match r.info[0] {
            0 => "lectura",
            1 => "escritura",
            _ => "ejecución",
        };
        let caso = CASO.try_lock().map(|c| c.clone()).unwrap_or_else(|_| "(caso no disponible)".into());
        // `std::io::stderr()` directo: los macros `eprintln!` los captura el arnés de pruebas y se pierden al morir.
        let msj = format!("\n*** VIOLACIÓN DE ACCESO ({tipo} en {:#x}, instrucción {:p}) durante: {caso}\n", r.info[1], r.direccion);
        let _ = std::io::Write::write_all(&mut std::io::stderr(), msj.as_bytes());
    }
    0
}

fn instalar() {
    static UNA: std::sync::Once = std::sync::Once::new();
    UNA.call_once(|| {
        #[cfg(windows)]
        // SAFETY: registro de un manejador `extern "system"` que vive todo el proceso.
        unsafe {
            so::AddVectoredExceptionHandler(1, manejador);
        }
    });
}

/// Búfer de `T` con una página sin acceso pegada a un extremo.
pub struct Guardado<T: Copy> {
    #[cfg(windows)]
    base: *mut u8,
    #[cfg(not(windows))]
    v: Vec<T>,
    ptr: *mut T,
    len: usize,
}

impl<T: Copy> Guardado<T> {
    pub fn lleno(len: usize, lado: Lado, valor: T) -> Self {
        instalar();
        #[cfg(windows)]
        // SAFETY: reserva propia; `ptr..ptr+len` queda dentro de las páginas de datos (alineado a `T`: la guarda está
        // alineada a página y `bytes` es múltiplo de `size_of::<T>()`).
        unsafe {
            let bytes = len.checked_mul(size_of::<T>()).expect("tamaño");
            let datos = bytes.div_ceil(PAGINA).max(1) * PAGINA;
            let base = so::VirtualAlloc(std::ptr::null_mut(), datos + PAGINA, so::MEM_COMMIT | so::MEM_RESERVE, so::PAGE_READWRITE) as *mut u8;
            assert!(!base.is_null(), "VirtualAlloc falló ({} bytes)", datos + PAGINA);
            let (guarda, ini) = match lado {
                Lado::Final => (base.add(datos), base.add(datos - bytes)),
                Lado::Inicio => (base, base.add(PAGINA)),
            };
            let mut viejo = 0u32;
            assert!(so::VirtualProtect(guarda as *mut _, PAGINA, so::PAGE_NOACCESS, &mut viejo) != 0, "VirtualProtect falló");
            let ptr = ini as *mut T;
            for i in 0..len {
                ptr.add(i).write(valor);
            }
            Guardado { base, ptr, len }
        }
        #[cfg(not(windows))]
        {
            let _ = lado;
            let mut v = vec![valor; len];
            let ptr = v.as_mut_ptr();
            Guardado { v, ptr, len }
        }
    }

    pub fn desde(datos: &[T], lado: Lado) -> Self {
        let mut g = Self::lleno(datos.len(), lado, datos.first().copied().unwrap_or_else(|| unsafe { std::mem::zeroed() }));
        g.copy_from_slice(datos);
        g
    }
}

impl<T: Copy> std::ops::Deref for Guardado<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr..ptr+len` está inicializado y es exclusivo de este búfer.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Copy> std::ops::DerefMut for Guardado<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: como en `deref`, con el préstamo exclusivo de `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy> Drop for Guardado<T> {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: `base` salió de `VirtualAlloc` y se libera una vez.
        unsafe {
            so::VirtualFree(self.base as *mut _, 0, so::MEM_RELEASE);
        }
    }
}

/// Datos pseudoaleatorios reproducibles en [-0.5, 0.5).
pub fn datos(n: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0) - 0.5
        })
        .collect()
}

/// Guardado con datos pseudoaleatorios.
pub fn aleatorio(n: usize, semilla: u64, lado: Lado) -> Guardado<f32> {
    Guardado::desde(&datos(n, semilla), lado)
}

/// Compara con tolerancia relativa; el mensaje lleva el caso.
pub fn cerca(x: &[f32], r: &[f32], tol: f32, que: &str) {
    assert_eq!(x.len(), r.len(), "{que}: largo");
    for (i, (a, b)) in x.iter().zip(r).enumerate() {
        assert!((a - b).abs() <= tol * (1.0 + b.abs()) || (a.is_nan() && b.is_nan()), "{que}: i={i}: {a} vs {b}");
    }
}

/// Las ISA del hardware que tienen núcleos SIMD (la escalar no usa `unsafe`).
pub fn isas_simd() -> Vec<rutinas::Isa> {
    rutinas::isas_disponibles().into_iter().filter(|i| *i != rutinas::Isa::Escalar).collect()
}
