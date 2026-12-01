#!/bin/bash
# Regenera terceros/<crate> desde el .crate publicado en crates.io (sha256 fijado abajo) y le aplica su parche
# (terceros/<crate>.diff). Uso: bash terceros/regenerar.sh [--verificar | --auditar]
#   --verificar: no toca nada; reconstruye en un temporal y compara con lo versionado (sale con 1 si difiere).
#   --auditar: cruza estas versiones con la base de RustSec. Con [patch] el paquete deja de venir de crates.io y
#              `cargo audit` sobre Cargo.lock lo salta; aquí se arma un Cargo.lock con ellas como de crates.io.
set -euo pipefail
cd "$(dirname "$0")"
CRATES=(
  "png 0.18.1 60769b8b31b2a9f263dae2776c37b1b28ae246943cf719eb6946a1db05128a61"
  "zune-jpeg 0.5.15 27bc9d5b815bc103f142aa054f561d9187d191692ec7c2d1e2b4737f8dbd7296"
)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [ "${1:-}" = "--auditar" ]; then
  { echo 'version = 4'; for linea in "${CRATES[@]}"; do read -r nombre version sha <<<"$linea"
      printf '
[[package]]
name = "%s"
version = "%s"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "%s"
' "$nombre" "$version" "$sha"; done
  } > "$tmp/Cargo.lock"
  (cd "$tmp" && cargo audit -f Cargo.lock)
  exit $?
fi
estado=0
for linea in "${CRATES[@]}"; do
  read -r nombre version sha <<<"$linea"
  archivo="$tmp/$nombre-$version.crate"
  cache=$(ls "$HOME"/.cargo/registry/cache/*/"$nombre-$version.crate" 2>/dev/null | head -1 || true)
  if [ -n "$cache" ]; then cp "$cache" "$archivo"; else curl -sSfL "https://static.crates.io/crates/$nombre/$nombre-$version.crate" -o "$archivo"; fi
  echo "$sha  $archivo" | sha256sum -c --quiet -
  mkdir -p "$tmp/$nombre"
  tar -xzf "$archivo" --strip-components=1 -C "$tmp/$nombre"
  # Nombres que `cargo package` reserva: con ellos no se arma el sdist de la extensión de Python (maturin).
  rm -f "$tmp/$nombre/.cargo_vcs_info.json" "$tmp/$nombre/Cargo.toml.orig"
  (cd "$tmp/$nombre" && patch -s -p1 < "$OLDPWD/$nombre.diff")
  if [ "${1:-}" = "--verificar" ]; then
    if diff -r -x Benches.md "$tmp/$nombre" "$nombre" >/dev/null; then echo "$nombre $version: igual al .crate + parche"; else echo "$nombre $version: DIFIERE"; estado=1; fi
  else
    rm -rf "$nombre" && mv "$tmp/$nombre" "$nombre" && echo "$nombre $version: regenerado"
  fi
done
exit $estado
