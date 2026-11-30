#!/usr/bin/env bash
# Sanitizadores de LLVM sobre la suite real de Tesela, en un contenedor de Docker (Linux, o WSL con Docker).
#
#   bash herramientas/sanitizadores.sh imagen            # una vez
#   ...  sincroniza                                                                # copia las fuentes a ext4
#   ...  compila <asan|msan|tsan> <crate>...                                       # compila las pruebas (pesado)
#   ...  suite   <asan|msan|tsan> <avx512|avx2|escalar> <crate>...                 # corre, por tramos reanudables
#   ...  resumen <asan|msan|tsan> <avx512|avx2|escalar>                            # conteos por binario
#   ...  fuzz    <asan|msan> <isa> <iter> [objetivo]                               # fuzz-motor bajo sanitizador
#   ...  morde   <asan|asan_cru|tsan|msan>                                         # prueba que el sanitizador muerde
#   ...  real    <asan|tsan>                                                       # falta inyectada en un kernel real
#   ...  suite cov <isa> <crate>... ; cobertura                                    # líneas que la suite ejecuta de verdad
#   ...  espacio                                                                   # que --workspace enlace en Linux y corran las pruebas de tesela_py
#
# Variables: SAN_FUENTES (repo), SAN_CASA (carpeta de trabajo en ext4), SAN_MODELOS, SAN_MAX_SEG (segundos del tramo),
# SAN_SEG_BIN (tope por binario de pruebas), SAN_FILTRO (solo los binarios cuyo nombre lo contenga), SAN_NUEVO (repite
# lo que ya pasó), SAN_HILOS (hilos del arnés), SAN_EXTRA (banderas de rustc de más), SAN_TSAN_VALLA=cruda (TSan sin el
# sustituto de `fence`), SAN_TSAN_OPC (opciones de TSan de más).
set -u
RAIZ=$(cd "$(dirname "$0")/.." && pwd)
FUENTES=${SAN_FUENTES:-$RAIZ}
CASA=${SAN_CASA:-$HOME/tesela-san}
MODELOS=${TESELA_MODELOS:-$RAIZ/modelos}
IMAGEN=tesela-san:v4
IMAGEN_PY=tesela-san-py:v1
OBJETIVO=x86_64-unknown-linux-gnu

# seccomp abierto, solo en este contenedor: TSan y MSan piden `personality` para quitar ASLR (mmap_rnd_bits=32 en WSL)
docker_corre() {
    docker run --rm --name "tesela-san-$$" --memory 8g --memory-swap 8g --cpus 6 --security-opt seccomp=unconfined \
        -v tesela-san-cargo:/usr/local/cargo/registry -v tesela-san-cargogit:/usr/local/cargo/git -v tesela-san-target:/target \
        -v "$CASA/src:/src" -v "$MODELOS:/modelos:ro" -w /src ${SAN_MONTA:-} \
        -e TESELA_MODELOS=/modelos -e CARGO_BUILD_JOBS=2 -e SAN_MAX_SEG -e SAN_SEG_BIN -e SAN_FILTRO -e SAN_HILOS \
        -e SAN_NUEVO -e SAN_EXTRA -e SAN_TSAN_VALLA -e SAN_TSAN_OPC "$IMAGEN" "$@"
}

banderas() { # <san>: exporta RUSTFLAGS, las opciones del sanitizador y el directorio de objetos
    local san=$1
    case "$san" in
    asan) RUSTFLAGS="-Zsanitizer=address --cfg tesela_asan -Zub-checks=yes" ;;
    asan_cru) RUSTFLAGS="-Zsanitizer=address" ;; # sin las anotaciones de entorno::saneado: mide qué tapan
    msan) RUSTFLAGS="-Zsanitizer=memory -Zsanitizer-memory-track-origins --cfg tesela_msan" ;;
    tsan) RUSTFLAGS="-Zsanitizer=thread --cfg tesela_tsan" ;;
    cov) RUSTFLAGS="-Cinstrument-coverage" ;; # cobertura de la misma suite: lo que un sanitizador alcanza a ver
    *)
        echo "sanitizador desconocido: $san" >&2
        exit 2
        ;;
    esac
    export RUSTFLAGS="$RUSTFLAGS -Cforce-frame-pointers=yes ${SAN_EXTRA:-}"
    export CARGO_TARGET_DIR=/target/$san
    # perfil release con debug, sin LTO: el enlace con LTO y build-std pide varios GB y no cambia lo que se instrumenta
    export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=1
    export ASAN_OPTIONS=detect_leaks=1:allocator_may_return_null=1:detect_stack_use_after_return=1:symbolize=1:quarantine_size_mb=128
    export LSAN_OPTIONS=print_suppressions=0:suppressions=/src/herramientas/sanitizadores_lsan.supp
    export MSAN_OPTIONS=allocator_may_return_null=1:symbolize=1
    export TSAN_OPTIONS=allocator_may_return_null=1:die_after_fork=0:symbolize=1:second_deadlock_stack=1:history_size=4:suppressions=/src/herramientas/sanitizadores_tsan.supp:${SAN_TSAN_OPC:-}
    export RUST_BACKTRACE=1
    export LLVM_PROFILE_FILE=/target/cov/perfil-%p-%m.profraw
}

fuentes_tsan() { # copia /src con los accesos de 32 y 64 bytes anotados (sanitizadores_simd_tsan.rs); deja el cwd en la copia
    local d=/target/src_tsan nombres
    mkdir -p "$d"
    # sin --delete de lo que no cambió: cargo solo recompila lo tocado (-c compara contenido)
    rsync -ac --delete --exclude target /src/ "$d/.nuevo/" 2>/dev/null || cp -r /src/. "$d/.nuevo/"
    cp "$d/.nuevo/herramientas/sanitizadores_simd_tsan.rs" "$d/.nuevo/crates/rutinas/src/simd_tsan.rs"
    sed -i '0,/^pub mod reserva;/s//pub mod reserva;\npub mod simd_tsan;/' "$d/.nuevo/crates/rutinas/src/lib.rs"
    grep -q 'pub mod simd_tsan' "$d/.nuevo/crates/rutinas/src/lib.rs" || sed -i '0,/^mod reserva;/s//mod reserva;\npub mod simd_tsan;/' "$d/.nuevo/crates/rutinas/src/lib.rs"
    nombres=$(grep -o 'pub unsafe fn _mm[0-9a-z_]*' "$d/.nuevo/herramientas/sanitizadores_simd_tsan.rs" | sed 's/pub unsafe fn //' | paste -sd, -)
    grep -rl 'use core::arch::x86_64::\*;\|use std::arch::x86_64::\*;' "$d/.nuevo/crates/rutinas/src" "$d/.nuevo/crates/rutinas/examples" |
        grep -v simd_tsan.rs | while read -r f; do
        case "$f" in
        */examples/*) pre=rutinas ;;
        *) pre=crate ;;
        esac
        sed -i -E "s/^( *)use (core|std)::arch::x86_64::\*;/&\n\1#[allow(unused_imports)]\n\1use $pre::simd_tsan::{$nombres};/" "$f"
    done
    grep -rl 'use core::arch::x86_64::\*;\|use std::arch::x86_64::\*;' "$d/.nuevo/crates/rapido/src" 2>/dev/null | while read -r f; do
        sed -i -E "s/^( *)use (core|std)::arch::x86_64::\*;/&\n\1#[allow(unused_imports)]\n\1use rutinas::simd_tsan::{$nombres};/" "$f"
    done
    # TSan no modela `atomic::fence` (compiler-rt: «not implemented»): la arista de I2 cuando `activos` ya era 0 al cerrar
    # queda invisible. Mismo arreglo que `Arc` en `std`, solo en esta copia: `protocolo.rs` no cambia
    if [ "${SAN_TSAN_VALLA:-}" != cruda ]; then
        sed -i 's/^\( *\)fence(Acquire);$/\1let _ = r.estado.load(Acquire);/' "$d/.nuevo/crates/rutinas/src/pool/protocolo.rs"
        grep -q 'let _ = r.estado.load(Acquire);' "$d/.nuevo/crates/rutinas/src/pool/protocolo.rs" || exit 1
    fi
    rsync -ac --delete --exclude .nuevo --exclude target "$d/.nuevo/" "$d/"
    cd "$d" || exit 1
}

compilar() { # <san> <crate>... (dentro del contenedor): deja la lista de ejecutables en /target/<san>/pruebas.tsv
    local san=$1
    shift
    banderas "$san"
    local pk=()
    for c in "$@"; do pk+=(-p "$c"); done
    [ "$san" = tsan ] && fuentes_tsan
    mkdir -p "$CARGO_TARGET_DIR"
    cargo test -Zbuild-std --target "$OBJETIVO" --release --tests --no-run --message-format=json "${pk[@]}" \
        2>"$CARGO_TARGET_DIR/compila.err" >"$CARGO_TARGET_DIR/compila.json"
    local rc=$?
    grep -a '^error\|^warning: unused' "$CARGO_TARGET_DIR/compila.err" | head -8 | cut -c1-200
    tail -2 "$CARGO_TARGET_DIR/compila.err" | cut -c1-200
    grep -a '"executable":"/' "$CARGO_TARGET_DIR/compila.json" | grep -a '"test":true' |
        sed -n 's/.*"manifest_path":"\([^"]*\)\/Cargo.toml".*"executable":"\([^"]*\)".*/\1\t\2/p' \
            >"$CARGO_TARGET_DIR/pruebas.tsv"
    echo "binarios de pruebas: $(wc -l <"$CARGO_TARGET_DIR/pruebas.tsv"), rc=$rc"
    return $rc
}

suite() { # <san> <isa> <crate>...: corre cada binario con tope; lo que ya pasó no se repite (tramos reanudables)
    local san=$1 isa=$2
    shift 2
    banderas "$san"
    compilar "$san" "$@" >/dev/null || {
        echo "no compila"
        return 1
    }
    export TESELA_ISA=$isa
    local salida=/target/log/$san-$isa${SAN_TSAN_VALLA:+-$SAN_TSAN_VALLA} inicio=$SECONDS corridos=0
    mkdir -p "$salida"
    while IFS=$'\t' read -r dir exe; do
        local nombre
        nombre=$(basename "$exe")
        [[ "$nombre" =~ -[0-9a-f]{16}$ ]] || continue # los bancos sin arnés (`harness = false`) no son pruebas
        [ -n "${SAN_FILTRO:-}" ] && [[ "$nombre" != *$SAN_FILTRO* ]] && continue
        [ -e "$salida/$nombre.ok" ] && [ -z "${SAN_NUEVO:-}" ] && continue
        if ((SECONDS - inicio > ${SAN_MAX_SEG:-780})); then
            echo "tramo agotado; queda trabajo"
            return 3
        fi
        rm -f "$salida/$nombre.ok" # con SAN_NUEVO, un .ok viejo no debe sobrevivir a una falla nueva
        (cd "$dir" && CARGO_MANIFEST_DIR=$dir timeout -k 10 "${SAN_SEG_BIN:-800}" "$exe" --test-threads="${SAN_HILOS:-4}" -q) \
            >"$salida/$nombre.log" 2>&1
        local rc=$?
        echo "$rc" >"$salida/$nombre.rc"
        [ "$rc" = 0 ] && touch "$salida/$nombre.ok"
        echo "$nombre rc=$rc $(grep -a '^test result' "$salida/$nombre.log" | cut -c1-70)"
        corridos=$((corridos + 1))
    done <"$CARGO_TARGET_DIR/pruebas.tsv"
    echo "tramo completo: $corridos binarios en $((SECONDS - inicio)) s"
}

morde() { # <san>: cada caso de sanitizador_mordida en su proceso; una línea por caso
    local san=$1 exe out rc
    banderas "$san"
    [ "$san" = tsan ] && fuentes_tsan
    cargo build -Zbuild-std --target "$OBJETIVO" --release -p rutinas --example sanitizador_mordida 2>&1 | tail -1 | cut -c1-150
    exe=$CARGO_TARGET_DIR/$OBJETIVO/release/examples/sanitizador_mordida
    for caso in $("$exe" 2>/dev/null); do
        out=$(timeout 60 "$exe" "$caso" 2>&1)
        rc=$?
        local tipo
        tipo=$(grep -a -m1 -E "ERROR: (Address|Leak)Sanitizer|WARNING: (Thread|Memory)Sanitizer" <<<"$out" |
            sed -E 's/.*(ERROR|WARNING): //; s/ on address.*//; s/ \(pid.*//' | cut -c1-70)
        printf '%-22s rc=%-3s %s\n' "$caso" "$rc" "${tipo:-NO DETECTA}"
    done
}

real() { # <asan|tsan>: inyecta la falta en softmax512, un kernel real, sobre una copia. Sin inyección no hay informe
    local san=$1 d=/target/src_real exe out
    banderas "$san"
    mkdir -p "$d"
    if [ "$san" = tsan ]; then
        fuentes_tsan
        rsync -a --delete --exclude target /target/src_tsan/ "$d/"
    else
        rsync -a --delete --exclude target /src/ "$d/"
    fi
    cd "$d" || exit 1
    export CARGO_TARGET_DIR=/target/real-$san
    if [ "$san" = asan ]; then
        sed -i '/^unsafe fn softmax512(/a\    std::hint::black_box(_mm512_loadu_ps(src.as_ptr().add(src.len())));' crates/rutinas/src/vect.rs
    else
        sed -i '/^unsafe fn softmax512(/a\    { static mut RESIDUO: [f32; 16] = [0.0; 16]; _mm512_storeu_ps(std::ptr::addr_of_mut!(RESIDUO).cast(), _mm512_set1_ps(n as f32)); }' crates/rutinas/src/vect.rs
    fi
    cargo build -Zbuild-std --target "$OBJETIVO" --release -p rutinas --example sanitizador_mordida 2>&1 | tail -1 | cut -c1-150
    exe=$CARGO_TARGET_DIR/$OBJETIVO/release/examples/sanitizador_mordida
    for caso in softmax_real softmax_par; do
        out=$(TESELA_ISA=avx512 timeout 120 "$exe" "$caso" 2>&1)
        echo "$san inyectado $caso rc=$? $(grep -a -m1 -E 'ERROR: AddressSanitizer|WARNING: ThreadSanitizer' <<<"$out" | sed -E 's/ on address.*//; s/ \(pid.*//' | cut -c1-70)"
        grep -a -m2 -E '^ *#[0-3] .*(softmax|vect)' <<<"$out" | cut -c1-120
    done
}

cobertura() { # tras `suite cov <isa> ...`: líneas por crate y los archivos con unsafe que menos se ejecutaron
    banderas cov
    local bin
    bin=$(ls "$(rustc --print sysroot)"/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-cov)
    "${bin%llvm-cov}llvm-profdata" merge -sparse /target/cov/*.profraw -o /target/cov/todo.profdata
    local obj=()
    while IFS=$'\t' read -r _ exe; do obj+=(--object "$exe"); done </target/cov/pruebas.tsv
    "$bin" report --instr-profile /target/cov/todo.profdata "${obj[@]}" \
        --ignore-filename-regex='(/library/|registry|/tests/|/examples/|terceros|/rustc/)' >/target/cov/informe.txt 2>/target/cov/informe.err
    awk 'NF>=10 && /\.rs /{split($1,p,"/"); c=(p[1]=="crates")?p[2]:p[3]; l[c]+=$8; m[c]+=$9}
         END{for(c in l) printf "%-10s lineas %7d sin ejecutar %6d cubierto %.1f%%\n", c, l[c], m[c], 100*(l[c]-m[c])/l[c]}' /target/cov/informe.txt | sort
    grep -a 'rutinas/src' /target/cov/informe.txt | awk '{print $10, $1}' | sort -n | head -"${SAN_PEORES:-14}"
}

fuzz() { # <san> <isa> <iter> [objetivo]: compila fuzz-motor, repite los hallazgos guardados y fuzzea
    local san=$1 isa=$2 iter=$3 obj=${4:-todos}
    banderas "$san"
    export TESELA_ISA=$isa
    cargo build -Zbuild-std --target "$OBJETIVO" --release -p fuzz --bin fuzz-motor 2>&1 | tail -1 | cut -c1-150
    local exe=$CARGO_TARGET_DIR/$OBJETIVO/release/fuzz-motor salida=/target/log/fuzz-$san-$isa
    mkdir -p "$salida"
    timeout -k 10 "${SAN_SEG_BIN:-800}" "$exe" "$obj" --iter "$iter" --seg-entrada 240 --tope-mb 4096 --salida "$salida/hallazgos" \
        >"$salida/$obj.log" 2>&1
    echo "fuzz $san $isa $obj iter=$iter rc=$?"
    grep -a -c "hallazgo" "$salida/$obj.log"
    grep -a -E "ERROR: |WARNING: .*Sanitizer" "$salida/$obj.log" | sort | uniq -c | head
    tail -3 "$salida/$obj.log" | cut -c1-180
}

resumen() { # <san> <isa>
    local d=/target/log/$1-$2 pasan=0 fallan=0 ign=0 r
    for l in "$d"/*.log; do
        r=$(grep -a '^test result' "$l" | tail -1)
        pasan=$((pasan + $(sed -n 's/.* \([0-9]*\) passed.*/\1/p' <<<"$r" | grep . || echo 0)))
        fallan=$((fallan + $(sed -n 's/.* \([0-9]*\) failed.*/\1/p' <<<"$r" | grep . || echo 0)))
        ign=$((ign + $(sed -n 's/.* \([0-9]*\) ignored.*/\1/p' <<<"$r" | grep . || echo 0)))
    done
    echo "$1 $2: binarios $(ls "$d"/*.log | wc -l), ok $(ls "$d"/*.ok 2>/dev/null | wc -l); pruebas: $pasan pasan, $fallan fallan, $ign ignoradas"
    grep -al "ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|WARNING: MemorySanitizer\|WARNING: ThreadSanitizer" "$d"/*.log 2>/dev/null | head -40
    for f in "$d"/*.rc; do [ "$(cat "$f")" != 0 ] && echo "rc=$(cat "$f") $(basename "$f" .rc)"; done | head -40
}

case "${1:-}" in
imagen)
    mkdir -p "$CASA"
    cat >"$CASA/Dockerfile" <<'EOF'
FROM rust:1.99-slim-bookworm
RUN rustup toolchain install nightly-2026-11-03 --profile minimal --component rust-src --component llvm-tools && rustup default nightly-2026-11-03
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends llvm binutils rsync >/dev/null
EOF
    docker build -q -t "$IMAGEN" "$CASA" 2>&1 | tail -3
    docker run --rm "$IMAGEN" bash -c 'rustc -V; ls $(rustc --print sysroot)/lib/rustlib/src/rust/library | wc -l; which llvm-symbolizer'
    # las pruebas de tesela_py enlazan libpython; abi3-py312 pide >= 3.12 (Debian bookworm trae 3.11)
    cat >"$CASA/Dockerfile.py" <<'EOF'
FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev >/dev/null
COPY --from=rust:1.99-slim-bookworm /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.99-slim-bookworm /usr/local/cargo /usr/local/cargo
ENV PATH=/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo
EOF
    docker build -q -t "$IMAGEN_PY" -f "$CASA/Dockerfile.py" "$CASA" 2>&1 | tail -1
    ;;
sincroniza)
    mkdir -p "$CASA/src"
    rsync -a --delete --exclude target --exclude evidencia --exclude .git --exclude docs "$FUENTES/" "$CASA/src/"
    echo "fuentes: $(du -sh "$CASA/src" | cut -f1)"
    ;;
espacio)
    # que todo el espacio de trabajo enlace en Linux y que corran las pruebas de tesela_py
    IMAGEN=$IMAGEN_PY docker_corre bash -c "export CARGO_TARGET_DIR=/target/py CARGO_PROFILE_RELEASE_LTO=off \
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16; cargo test -q --release --workspace --no-run 2>&1 | tail -3 | cut -c1-200; \
        echo rc_enlace=\${PIPESTATUS[0]}; cargo test -q --release -p tesela_py 2>&1 | tail -3 | cut -c1-200"
    ;;
compila | suite | fuzz | morde | real | resumen | cobertura)
    docker_corre bash /src/herramientas/sanitizadores.sh "dentro_$1" "${@:2}"
    ;;
dentro_compila)
    shift
    compilar "$@"
    ;;
dentro_suite)
    shift
    suite "$@"
    ;;
dentro_resumen)
    shift
    resumen "$@"
    ;;
dentro_cobertura)
    cobertura
    ;;
dentro_real)
    shift
    real "$@"
    ;;
dentro_morde)
    shift
    morde "$@"
    ;;
dentro_fuzz)
    shift
    fuzz "$@"
    ;;
*)
    sed -n 2,18p "$0"
    ;;
esac
