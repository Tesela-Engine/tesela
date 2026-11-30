# terceros: crates publicados con un parche mínimo

Copias exactas de dos crates de crates.io, con un parche que vuelve falibles las reservas que crecen con la entrada.
El `Cargo.toml` del workspace las usa en lugar de las de crates.io con `[patch.crates-io]`; no son miembros del
workspace (`exclude`), así que sus pruebas no corren con `cargo test --workspace`.

| Crate | Versión | sha256 del `.crate` (el de `Cargo.lock` antes del parche) | Parche |
|---|---|---|---|
| `png` | 0.18.1 | `60769b8b31b2a9f263dae2776c37b1b28ae246943cf719eb6946a1db05128a61` | `png.diff` |
| `zune-jpeg` | 0.5.15 | `27bc9d5b815bc103f142aa054f561d9187d191692ec7c2d1e2b4737f8dbd7296` | `zune-jpeg.diff` |

## Por qué un parche (y no otra opción)

Una reserva infalible (`vec!`, `Vec::with_capacity`, `resize`) que el sistema no da llama a `handle_alloc_error`, que
ABORTA el proceso: ni `catch_unwind` ni la frontera de Python lo atrapan. Estas son las que dimensiona la
entrada dentro de los decodificadores:

- `zune-jpeg`: los coeficientes del JPEG progresivo (`mcu_prog.rs`), unos 2 B por muestra y componente de la imagen que
  declara el SOF (hasta 8 B/px con 4 componentes), pedidos con `vec!` al empezar a decodificar.
- `png`: el búfer de inflado (`UnfilteringBuffer`: 128 KiB al leer la cabecera y luego crece con la fila), la fila
  auxiliar del desfiltrado, la fila de salida de `next_interlaced_row` y el búfer de los trozos auxiliares.

Lo que se descartó:

1. **Validar la cabecera y probar la reserva antes** (una reserva falible del mismo tamaño, que se suelta): deja una
   ventana entre la prueba y la reserva de verdad. Con otros hilos reservando (las páginas en vuelo) el proceso sigue
   abortando, y el banco de inyección lo reproduce: fallar la reserva dentro del crate aborta igual. Además el
   crecimiento del búfer de `png` no sale de la cabecera sino de los datos inflados.
2. **Límites del crate:** `zune-jpeg` solo ofrece ancho y alto máximos (y 100 barridos); `Limits` de `png` excluye
   expresamente los búferes de la imagen («required intermediate buffers ... are NOT considered part of the limits»
   cubre solo los trozos de texto e ICC).
3. **Otro decodificador:** `jpeg-decoder` reserva igual (`vec!`) y lo sustituyó `zune-jpeg` en `image`; los de C
   (libjpeg-turbo, libpng) traen mucho más `unsafe` y un compilador de C. `zune-jpeg` 0.5.16-rc3 (19-oct-2026) sigue
   reservando con `resize` infalible.

El parche es chico (`png.diff`, `zune-jpeg.diff`), no cambia ningún resultado (las reservas son las mismas; solo
devuelven un error en vez de abortar) y conserva la misma llamada al asignador (`alloc_zeroed` en `zune-jpeg`, el
crecimiento amortizado de `Vec` en `png`).

## Cómo se mantiene

- `bash terceros/regenerar.sh --verificar`: reconstruye cada copia desde el `.crate` publicado (sha256 fijado en el
  script; usa la caché de cargo si lo tiene, si no lo baja de static.crates.io), le aplica su `.diff` y compara byte a
  byte con lo versionado.
- Para subir de versión: cambiar versión y sha256 en `regenerar.sh` (el sha256 es el `checksum` que pone cargo en
  `Cargo.lock` sin el parche), correr `bash terceros/regenerar.sh` (sin `--verificar`), revisar que el parche siga
  aplicando y que las reservas nuevas del crate que dependan de la entrada también sean falibles (el banco
  `inyeccion` con `INY_ESCENARIOS=png,jpeg,jpeg_prog` las encuentra), y rehacer el `.diff`.
- Avisos: con `[patch]` el paquete deja de venir de crates.io y `cargo audit` sobre `Cargo.lock` lo salta (comprobado
  con `regex` 1.5.4, que tiene el aviso RUSTSEC-2022-0013: sin `source` no sale, con `source` sí).
  `bash terceros/regenerar.sh --auditar` los cruza con la base de RustSec armando un `Cargo.lock` con estas versiones
  como de crates.io: correrlo junto con `cargo audit`.
- Como son dependencias de ruta, cargo no les silencia los avisos de compilación (con crates.io usa `--cap-lints`): el
  de `#![macro_use]` en `zune-jpeg/src/lib.rs` es del crate publicado, no del parche.
- `.gitattributes` desactiva la conversión de fin de línea en esta carpeta, para que la verificación sea byte a byte.

Nota: el árbol público omite `zune-jpeg/Benches.md` (enlaza a una imagen que el `.crate` no trae); `regenerar.sh --verificar` lo ignora.
