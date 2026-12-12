# syntax=docker/dockerfile:1
# ^ Must be the FIRST line — a parser directive is only recognised before any
# other comment or instruction. Pins the Dockerfile frontend so `RUN --mount=
# type=cache` below means the same thing on every runner instead of depending
# on whichever BuildKit the host's pw-builder happens to ship. Same directive,
# same reason.
#
# TODO(release): replace the digest in VW_BASE_DIGEST below by running
# `docker pull vllm/vllm-openai:v0.32.0` and copying the sha256 from
# `docker images --digests vllm/vllm-openai`.
#
# v0.32.0 (was v0.26.0, sha256:ffb2d59b...). Upgraded 2026-10-18: six minor
# releases behind (v0.27 through v0.32), so the Blackwell work (NVFP4 KV cache
# and XQA decode on SM12x, GLM-5.2 SM100 sparse MLA, GLM-5.3-NVFP4 on B200) and
# the GLM-5.x improvements land here. The base moves to Ubuntu 24.04 and CUDA
# 13.0.3. The operator-visible defaults that changed (Model Runner V2, the
# --api-server-count default for data parallel, the FP8 KV default for GLM-5.x
# on Blackwell datacenter GPUs) are in the changelog entry for this bump. The
# v0.26.0 history (worker exit-code logging, #38641) is in git.
#
# Declared as an ARG, not inlined into FROM, so this line is the SINGLE place
# the base digest lives. CI's post-build cleanup greps it out of this file to
# decide which vllm/vllm-openai layer sets are superseded and safe to evict
# (vllm-warden#208). Inlining it would let the Dockerfile and the cleanup drift,
# and a cleanup that reads a stale digest deletes the base you are still using.
ARG VW_BASE_DIGEST=sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34

# llama.cpp build, pinned. Sub-project C, decision D2: llama-server is baked
# into this image and launched by the existing in-container subprocess driver,
# so its version is a WARDEN release, not a per-model choice. Bumping it means
# bumping this ARG and cutting a release -- and re-capturing
# tests/fixtures/llamacpp/, whose README records the tag this must match.
# tests/unit/system/test_llamacpp_version.py fails if the two drift.
#
# Declared as a greppable ARG for the same reason VW_BASE_DIGEST above is: it is
# the SINGLE place the pin lives, so CI and the docs cannot read a stale value.
#
# WHY WE BUILD RATHER THAN COPY. ghcr.io/ggml-org/llama.cpp:server-cuda is
# mainline and prebuilt, and it does not work here, for CUDA rather than glibc.
# The base has been Ubuntu 24.04 (glibc 2.39) since vLLM v0.28 (v0.26.0 was
# Ubuntu 22.04, glibc 2.35), which meets the GLIBC_2.38 floor the prebuilt
# needs. Its CUDA is the blocker: the `server-cuda` tag is CUDA 12.8 (upstream's
# CUDA 13 artifact is 13.4, and no 13.0 build exists) against this image's CUDA
# 13.0.3, so its libggml-cuda.so wants libcudart.so.12 sonames we do not ship;
# carrying the CUDA 12.8 runtime to satisfy it would add ~2.4 GiB.
# Building in the base image itself makes glibc, libstdc++ and CUDA match by
# construction. Nothing about the source is modified -- spec §2 -- this is
# upstream's own CMake on an upstream tag.
ARG LLAMACPP_BUILD=b12644

# CUDA architectures llama.cpp is compiled for. The default is EVERY
# architecture this image's toolchain can target. Not asserted -- measured:
# `nvcc --list-gpu-arch` inside the v0.26.0 base (vllm/vllm-openai@sha256:ffb2d59b...,
# CUDA 13.0.2, V13.0.88) answers exactly. NOT RE-MEASURED on the v0.32.0 base
# (CUDA 13.0.3): re-run it there before trusting the list.
#   compute_75 80 86 87 88 89 90 100 103 110 120 121
# and that list is the hard ceiling. CUDA 13 dropped Maxwell, Pascal and
# Volta, so 75 (Turing) is the floor and there is nothing below it to add.
#
# This was "75-real;86-real" until 2026-09-06 -- exactly the two cards on the
# machine it was developed on (Quadro RTX 5000, RTX A4000). That is a fine
# choice for a LOCAL build and the wrong one for a PUBLISHED image: -real emits
# native SASS and nothing else, so on an Ada (RTX 40xx, L4, L40S), Hopper
# (H100) or Blackwell (RTX 50xx, B200) card the llama.cpp backend did not run
# slowly, it was ABSENT -- the product's second engine simply missing on
# hardware it should be good at. The published image has to work wherever the
# toolchain allows; narrowing is the local builder's call, so it is an ARG:
#
#   docker compose build --build-arg LLAMACPP_CUDA_ARCHS="86-real" api
#
# That is not a rounding error. Measured on 32 threads, this one step: 158 s
# for "86-real", 240 s for the old "75-real;86-real", 1069 s for the default
# below. The cost is linear -- about 77 s of fixed C++/link work plus ~81 s per
# architecture -- so anyone compiling for one known card should pass the arg and
# come out FASTER than the old two-card default. README.md and
# documents/INSTALL.md carry the full table and the 4-core figures.
#
# THE -virtual ENTRY IS NOT DECORATION. -real is native SASS for one
# architecture; -virtual embeds PTX, which the driver JIT-compiles for any
# newer one. It is the difference between "a card nobody here has heard of is
# slow for a few seconds on first load" and "a card nobody here has heard of
# does not work at all". Without it, the day NVIDIA ships compute capability
# 13, this backend is gone on it and the fix is a rebuild.
#
# It is 90-virtual and NOT 121-virtual -- the numerically highest -- and that
# was settled by running cmake, not by reading the number:
#   * ggml/src/ggml-cuda/CMakeLists.txt rewrites any plain 12X to 12Xa
#     (observed: "Replacing 121-virtual in CMAKE_CUDA_ARCHITECTURES with
#     121a-virtual") because Blackwell's FP4 tensor-core instructions are not
#     forwards compatible. An -a PTX blob JITs for that one architecture and
#     nothing else, so 121-virtual would buy zero future coverage while looking
#     like it bought all of it.
#   * compute capability stopped being a linear feature ladder at Blackwell --
#     sm_120 is consumer Blackwell and does not have sm_100's tcgen05 -- so PTX
#     emitted above 9.0 is not a safe universal JIT source either.
# 90 is the highest architecture-generic PTX the toolchain still offers, and is
# the same fallback upstream llama.cpp ships in its own default list. Nothing
# at or below 121 needs it -- all of that is covered by -real above -- so the
# PTX only ever has to serve hardware that does not exist yet, which is
# precisely the case where "generic" beats "newest".
#
# 87, 88 and 110 are Jetson/Thor SoC parts that cannot appear under this
# x86_64-only image, and they are kept anyway with the cost stated so the next
# person can drop them knowingly: about 4 minutes of the compile on 32 threads
# and ~50 MB. The rule "everything nvcc accepts" is one a base-image bump
# maintains for free; a hand-curated list of what we think exists is one that
# silently rots, which is how this ARG came to say "75;86" in the first place.
#
# 120 and 121 are written plain and become 120a/121a through the rewrite above
# -- deliberately; that is upstream's FP4 policy, and writing them plain keeps
# us on that policy if upstream changes it.
ARG LLAMACPP_CUDA_ARCHS="75-real;80-real;86-real;87-real;88-real;89-real;90-real;100-real;103-real;110-real;120-real;121-real;90-virtual"

# HOW WIDE the compile runs is a different question from how many architectures
# it emits, and widening the list above is what stopped `nproc` being a safe
# answer to it. Every .cu is now 13 device compilations instead of 2, so each
# -j lane holds a cicc/cudafe++/ptxas child roughly 6.5x longer: where the
# two-architecture build's lanes were briefly heavy and then idle, all of them
# are heavy essentially all of the time. Core count alone stopped describing
# the peak, so -j has to answer to memory as well.
#
# Not a hypothesis -- this is the kernel's own OOM report from the first CI run
# that ever attempted the full list (job 244537, 14% in). On a 12-core, 3.7 GiB
# shared runner `-j$(nproc)` put 12 nvcc lanes in flight whose children held
# 1921 MB resident plus 797 MB swapped, and the kernel killed buildkitd rather
# than any compiler, taking the whole build down with it. Largest single lane:
# one cicc at 514 MB.
#
# Hence one lane per 512 MiB of build memory, capped by nproc. 512 MiB is that
# measured worst lane rounded down, not a guess at a number small enough to be
# safe -- and being a per-lane BUDGET rather than a ceiling it is inert on any
# machine actually built for this work: the memory term does not bind until a
# host has less than 512 MiB per core, so the 16C/32T box the architecture list
# was measured on still gets all 32 lanes as long as it has 16 GiB. Only a host
# that genuinely cannot hold the build is slowed down, and slowed is the point
# -- it used to be killed.
#
# The budget follows a cgroup memory limit when there is one, so capping the
# builder (`docker buildx create --driver-opt memory=...`) narrows -j to match
# instead of fighting it. Override both terms if you know better:
#
#   docker compose build --build-arg LLAMACPP_BUILD_JOBS=8 api
ARG LLAMACPP_BUILD_JOBS=""

# ---------------------------------------------------------------------------
# The web UI, served by lmw at /ui from a static export baked into this image.
#
# The export is the frontend built with LMW_UI_EXPORT=1 (frontend/next.config.ts:
# `output: 'export'`, every page as <route>/index.html), the same build the
# macOS bundle ships (scripts/macos/bundle-webui.sh). The stages below build
# chat-ui from source and run `npm ci`; this is the only chat-ui build, and
# its CHATUI_* pins are checked against frontend/package.json
# (tests/unit/system/test_chatui_pin.py).
#
# LM_EDITION picks the UI's edition. community (default) builds with the
# all-empty src/ee-stub: frontend/src/ee/ is never in this build context (the
# root .dockerignore drops it, with everything else the public tree leaves out
# of frontend/), so no layer or build cache of this image can carry it.
# enterprise is built only to hand its export to the Enterprise image, which is
# built on this one; its src/ee/ comes from the named build context
# `webui-ee-src`, never from this context:
#
#   docker buildx build --target webui-export --build-arg LM_EDITION=enterprise \
#     --build-context webui-ee-src=frontend/src/ee \
#     --output type=local,dest=<dir> .
#
# npm needs no credentials: frontend/.npmrc (internal registry wiring) is not in
# the context either, and the lockfile resolves every package, @podwarden/chat-ui
# included, on the public registry.
ARG CHATUI_REPO=https://github.com/Podwarden/chat-ui.git
ARG CHATUI_REF=9b41e8436061a930c1d3b5ef1d0e007feb1d506b
ARG CHATUI_VERSION=0.1.28

FROM node:20-alpine AS webui-chatui
ARG CHATUI_REPO
ARG CHATUI_REF
RUN apk add --no-cache git
RUN git clone "$CHATUI_REPO" /src \
 && git -C /src checkout --detach "$CHATUI_REF" \
 && git -C /src rev-parse HEAD
WORKDIR /src
RUN --mount=type=cache,target=/root/.npm,sharing=locked \
    npm ci
RUN npm run build
RUN mkdir -p /out \
 && npm pack --ignore-scripts --pack-destination /out \
 && ls -l /out

FROM node:20-alpine AS webui-deps
ARG CHATUI_VERSION
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm,sharing=locked \
    npm ci
COPY --from=webui-chatui /out/ /tmp/chatui/
RUN set -eu; \
    tgz="$(ls /tmp/chatui/*.tgz)"; \
    pkg=/app/node_modules/@podwarden/chat-ui; \
    locked="$(node -p "require('$pkg/package.json').version")"; \
    if [ "$locked" != "${CHATUI_VERSION}" ]; then \
      echo "FATAL: package-lock.json installed @podwarden/chat-ui@${locked}," >&2; \
      echo "but this Dockerfile pins CHATUI_VERSION=${CHATUI_VERSION}." >&2; \
      exit 1; \
    fi; \
    rm -rf /tmp/cu; mkdir -p /tmp/cu; \
    tar -xzf "$tgz" -C /tmp/cu --strip-components=1; \
    find "$pkg" -mindepth 1 -maxdepth 1 ! -name node_modules -exec rm -rf {} +; \
    cp -a /tmp/cu/. "$pkg"/; \
    rm -rf /tmp/cu /tmp/chatui; \
    built="$(node -p "require('$pkg/package.json').version")"; \
    if [ "$built" != "${CHATUI_VERSION}" ]; then \
      echo "FATAL: the source at CHATUI_REF builds @podwarden/chat-ui@${built}," >&2; \
      echo "not the pinned ${CHATUI_VERSION}. Fix CHATUI_REF or CHATUI_VERSION." >&2; \
      exit 1; \
    fi; \
    test -f "$pkg/dist/index.js"; \
    test -f "$pkg/dist/theme.css"; \
    echo "@podwarden/chat-ui ${CHATUI_VERSION} compiled from source and installed"

# The Enterprise UI source: empty unless `--build-context webui-ee-src=<dir>`
# replaces this stage (a named context overrides the stage of the same name).
FROM scratch AS webui-ee-src

# The export itself, with the checks scripts/macos/bundle-webui.sh runs on the
# Mac's: the layout (verify-export-layout.sh), a CSP meta tag on every page
# (`npm run build` adds it, scripts/patch-csp-meta.mjs), no symlinks, and the
# edition canary (no Enterprise code in a Community export, and the
# Enterprise one must carry it).
FROM node:20-alpine AS webui-build
RUN apk add --no-cache bash
WORKDIR /app
COPY --from=webui-deps /app/node_modules ./node_modules
COPY frontend/ ./
COPY scripts/macos/verify-export-layout.sh /usr/local/bin/verify-export-layout.sh
# No build identity here: the UI reads the version from GET /api/version (no
# source file uses NEXT_PUBLIC_VW_BUILD_*), so the export stays cached across
# commits that do not touch frontend/.
ENV NEXT_TELEMETRY_DISABLED=1
ARG LM_EDITION=community
ENV LM_EDITION=${LM_EDITION}
RUN --mount=type=bind,from=webui-ee-src,target=/ee-src \
    set -eu; \
    case "$LM_EDITION" in \
      community) mode=; rm -rf src/ee ;; \
      enterprise) mode=--present; \
        test -f /ee-src/index.ts || { echo "FATAL: LM_EDITION=enterprise needs the Enterprise UI source: --build-context webui-ee-src=frontend/src/ee" >&2; exit 1; }; \
        rm -rf src/ee; mkdir -p src/ee; cp -a /ee-src/. src/ee/ ;; \
      *) echo "FATAL: LM_EDITION must be community or enterprise, not '$LM_EDITION'" >&2; exit 1 ;; \
    esac; \
    mkdir -p public; \
    LMW_UI_EXPORT=1 npm run build; \
    bash /usr/local/bin/verify-export-layout.sh out; \
    nocsp=$(find out -type f -name '*.html' -exec grep -L 'http-equiv="Content-Security-Policy"' {} + | head -n 20); \
    if [ -n "$nocsp" ]; then echo "FATAL: export pages without the CSP meta tag: $nocsp" >&2; exit 1; fi; \
    links=$(find out -type l | head -n 20); \
    if [ -n "$links" ]; then echo "FATAL: symlinks in the export: $links" >&2; exit 1; fi; \
    node scripts/check-ee-canary.mjs $mode out; \
    mv out /webui; \
    rm -rf src/ee .next

# Only the export's files, so `--target webui-export --output type=local`
# writes exactly the export and the final stage copies one clean tree.
FROM scratch AS webui-export
COPY --from=webui-build /webui/ /

# lmw, the front door: it serves the public port, the web UI at /ui and the
# bookmark redirects, and supervises the Python app (uvicorn) on a loopback
# port behind it. Built on Debian bookworm (glibc 2.36), so it runs on the
# Ubuntu 24.04 base (glibc 2.39). It links the system libsqlite3 (lmw/Cargo.toml),
# which at run time is the base image's, the same library Python's sqlite3
# module uses. No embed-ui: the export is a directory in the image
# (VW_WEBUI_DIR), so an image built on this one can swap it. lmw-migrate (the
# migration runner's CLI) ships too, for checking the image's SQLite against
# Python's (tests/contract/test_image.py). VW_BUILD_VERSION goes into
# `lmw --version`. lmw owns the GPU probe and depends on ../native/lmw_gpu (its
# model types and NVML session), so both trees are copied
# at the same relative place. NVML is dlopened at the first probe, never linked
# (tests/contract/test_image.py::test_lmw_does_not_link_nvml).
FROM rust:1.100.1-slim-bookworm AS lmw-build
RUN apt-get update \
 && apt-get install -y --no-install-recommends libsqlite3-dev pkg-config \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src/lmw
COPY lmw/ /src/lmw/
COPY native/lmw_gpu /src/native/lmw_gpu
ARG VW_BUILD_VERSION=dev
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/src/lmw/target,sharing=locked \
    VW_BUILD_VERSION="${VW_BUILD_VERSION}" cargo build --release --locked --bins \
 && install -m 0755 target/release/lmw target/release/lmw-migrate /usr/local/bin/

FROM vllm/vllm-openai@${VW_BASE_DIGEST} AS llamacpp-build
ARG LLAMACPP_BUILD
ARG LLAMACPP_CUDA_ARCHS
ARG LLAMACPP_BUILD_JOBS
# nvcc, the CUDA headers, libcublas-dev, build-essential and g++ are ALREADY in
# this image: vLLM's own Dockerfile re-adds the CUDA development toolchain to
# its vllm-base stage for runtime JIT (FlashInfer, DeepGEMM) and it survives
# into the published image. Only these are missing.
#
# cuda-nvml-dev: since b12xxx (upstream #30672, SKU-aware FP16/BF16
# accumulation gating) ggml-cuda.cu does `#include <nvml.h>` unconditionally on
# CUDA builds and dlopens libnvidia-ml at RUNTIME (the driver ships it), so only
# the header is a build input. The vLLM base carries nvcc and cudart-dev but not
# the NVML header: without this the b12644 build stops at
# "ggml-cuda.cu:102: fatal error: nvml.h: No such file or directory". The
# package suffix is read from the base's own cuda-nvcc-X-Y package, so a base
# bump to another CUDA minor installs the matching header rather than a stale
# pinned one. Build stage only -- nothing from it reaches the final image except
# /opt/llamacpp.
RUN apt-get update && \
    cuda_pkg="$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 'cuda-nvcc-*' \
        | awk '$1 == "ii" {print $2}' | sed -n 's/^cuda-nvcc-\([0-9][0-9]*-[0-9][0-9]*\)$/\1/p' | head -1)" && \
    echo "llama.cpp build stage: cuda-nvml-dev-${cuda_pkg}" && \
    test -n "$cuda_pkg" && \
    apt-get install -y --no-install-recommends \
        cmake git libssl-dev ca-certificates "cuda-nvml-dev-${cuda_pkg}" && \
    test -f /usr/local/cuda/include/nvml.h && \
    rm -rf /var/lib/apt/lists/*
# A full clone, not --depth 1: llama.cpp derives its build NUMBER from
# `git rev-list --count HEAD` (cmake/build-info.cmake), so a shallow clone bakes
# a wrong version into --version and into every log line.
RUN git clone https://github.com/ggml-org/llama.cpp /src && \
    git -C /src checkout ${LLAMACPP_BUILD}
# -DCMAKE_CUDA_ARCHITECTURES="${LLAMACPP_CUDA_ARCHS}": every architecture this
#   image's nvcc can target, plus one PTX entry for the ones it cannot yet.
#   The full reasoning, the measured cost and how to narrow it for a local
#   build are on the ARG declaration near the top of this file -- read that
#   before changing this line.
# -DCMAKE_INSTALL_RPATH='$ORIGIN:/opt/llamacpp' + BUILD_WITH_INSTALL_RPATH: the
#   binary finds its own .so files with no env var and from any working
#   directory. Upstream's published images instead rely on a build-tree RUNPATH
#   whose empty trailing element resolves against the CWD, which works only under
#   their WORKDIR /app; our engine is launched by a supervisor from elsewhere.
#
#   BOTH entries, and the second is not redundant. argv[0] is the bare name
#   `llama-server`, which PATH resolves to the SYMLINK /usr/local/bin/llama-server.
#   An exec of that symlink works on $ORIGIN alone -- the kernel sets
#   /proc/self/exe to the real path, so $ORIGIN is /opt/llamacpp -- but `ldd` and
#   `ld.so --list` expand $ORIGIN from the path they are GIVEN, so they report
#   libllama-server-impl.so as "not found" through the symlink while the binary
#   runs perfectly. Depending on that asymmetry is how a subtle loader bug hides;
#   the absolute entry costs nothing, is a path we own, and makes every tool
#   agree with reality.
# GGML_STATIC is deliberately NOT set: it adds a global `-static` link on UNIX,
#   which is incompatible with the dlopen'd backends, and libcublas_static.a
#   alone is 119 MB. Dynamic costs zero extra bytes here because this image
#   already ships libcudart.so.13, libcublas.so.13 and libcublasLt.so.13.
# -j is computed, not $(nproc) -- see the LLAMACPP_BUILD_JOBS block above for
#   why, and for where the 512 MiB per lane comes from. The echo is deliberate:
#   when this step is slow the first question is always "how parallel was it",
#   and the answer should be in the build log rather than inferred afterwards.
RUN set -e; \
    mem_mb="$(awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo)"; \
    if [ -r /sys/fs/cgroup/memory.max ]; then \
      lim="$(cat /sys/fs/cgroup/memory.max)"; \
      if [ "$lim" != max ]; then \
        lim_mb=$((lim / 1048576)); \
        if [ "$lim_mb" -lt "$mem_mb" ]; then mem_mb="$lim_mb"; fi; \
      fi; \
    fi; \
    jobs="${LLAMACPP_BUILD_JOBS}"; \
    if [ -z "$jobs" ]; then \
      jobs=$((mem_mb / 512)); \
      if [ "$jobs" -gt "$(nproc)" ]; then jobs="$(nproc)"; fi; \
      if [ "$jobs" -lt 1 ]; then jobs=1; fi; \
    fi; \
    echo "llama.cpp: -j${jobs} (${mem_mb} MiB build memory, $(nproc) cores) for ${LLAMACPP_CUDA_ARCHS}"; \
    cmake -S /src -B /build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${LLAMACPP_CUDA_ARCHS}" \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
      -DCMAKE_INSTALL_RPATH='$ORIGIN:/opt/llamacpp' \
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON; \
    cmake --build /build -j"${jobs}" --target llama-server
# Collect exactly what llama-server needs into one flat directory. The other
# *-impl.so files are for llama-cli, llama-bench and friends, which this product
# never launches. The ldd runs from / on purpose -- that is the condition a
# CWD-relative RUNPATH would fail under, and the supervisor's cwd is not here.
RUN mkdir -p /opt/llamacpp && \
    cp /build/bin/llama-server /opt/llamacpp/ && \
    cp -a /build/bin/*.so* /opt/llamacpp/ && \
    rm -f /opt/llamacpp/libllama-cli-impl.so* \
          /opt/llamacpp/libllama-bench-impl.so* && \
    cd / && ldd /opt/llamacpp/llama-server > /opt/llamacpp/.ldd.txt && \
    ! grep -q 'not found' /opt/llamacpp/.ldd.txt

# Bundled vLLM engine: a second vLLM build next to the base image's, for models
# the stock vLLM cannot run (a model opts in with `engine_vllm_version`; see
# app/runtime/backends/vllm/engines.py). It lives in its own venv under
# /opt/lmw-engines/<version id> and shares nothing with the base install.
#
# Its own stage, FROM the bare base: the install reads only deploy/engines/ and
# lmw_kv/, so an app-only commit never re-runs the ~9 GB download. On by
# default; `--build-arg LMW_BUNDLED_VLLM=0` builds without it (an empty
# /opt/lmw-engines, and the model pin is then refused at load).
FROM vllm/vllm-openai@${VW_BASE_DIGEST} AS bundled-vllm
ARG LMW_BUNDLED_VLLM=1
RUN --mount=type=bind,source=deploy/engines,target=/engines \
    --mount=type=bind,source=lmw_kv,target=/src/lmw_kv,rw \
    mkdir -p /opt/lmw-engines && \
    LMW_BUNDLED_VLLM=${LMW_BUNDLED_VLLM} LMW_KV_SRC=/src/lmw_kv \
    bash /engines/vllm-0.34.1rc1.dev248-g8c102bebd/install.sh

FROM vllm/vllm-openai@${VW_BASE_DIGEST}
ARG LLAMACPP_BUILD

WORKDIR /app

# GGUF support moved out of vLLM core into the OOT vllm-gguf-plugin as of the
# 0.25.x line (core vllm/model_executor/model_loader/gguf_loader.py no longer
# exists). Warden supports GGUF model rows, so the plugin is required. Pinned
# for reproducibility; bump together with the base image.
# NOTE: the plugin's adapter-based loader has no _get_gguf_weights_map rename
# table, so the qwen3_5/qwen3_5_moe/vision_num_layers patches we carried on the
# 0.20.0 base (#107/#108/#115, upstream vllm PR #38140 — still OPEN) are gone
# with it. Qwen3.5/3.6 GGUF loadability under the plugin is UNVERIFIED — if a
# Qwen3.x GGUF row regresses, that is the first place to look.
# --mount=type=cache instead of --no-cache-dir: the wheel cache lives in a
# BuildKit cache mount, so it is NOT written into the layer (same size result
# --no-cache-dir gave) but IS reused when this step has to re-run — a base
# digest bump, or a plugin version bump. sharing=locked because pip's cache
# is not concurrency-safe and the two buildx builds in publish:images can
# overlap on the same runner.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install vllm-gguf-plugin==0.0.4

# vLLM's ModelConfig init calls override_quantization_method(quant_cfg,
# user_quant, hf_config=self.hf_config) for EVERY registered quantization method
# (vllm/config/model.py:1064 in v0.25.1; vllm/config/model.py:1419 in v0.32.0).
# Core's base signature grew a third param `hf_config` (base_config.py) but the plugin's GGUFConfig classmethod
# is stuck on the old 2-arg signature, so the hf_config kwarg is a TypeError —
# raised during init for ALL models (even non-GGUF FP8 rows), breaking 100% of
# loads with rc=1. Plugin 0.0.4 is the latest on PyPI (no fixed release), so we
# patch the signature at build time to accept and ignore the extra kwarg. The
# body already discards hf_quant_cfg, so ignoring hf_config too is safe. The
# `s2 != s` guard fails the build loudly if the upstream line ever changes.
# NOT re-verified on the v0.32.0 base (Ubuntu 24.04, Python 3.12 path): the
# find_spec/assert pair below is the check; if either the path or the plugin's
# signature moved, the build fails here rather than at a model load.
#
# The write and the verification run in SEPARATE python processes on purpose:
# resolving the module path with find_spec imports the plugin package, which
# imports this config module as a side effect at the OLD source, caching its
# compiled code object in sys.modules. An in-process re-import would then return
# the stale pre-patch object and the signature assert would spuriously fail even
# though the file on disk is patched correctly. A fresh interpreter compiles the
# patched source and sees the new signature — exactly what the runtime
# vllm-serve subprocess does. (Deleting *.pyc handles the on-disk bytecode cache;
# the separate process handles the in-memory one.)
RUN python3 - <<'PY'
import importlib.util as u
p = u.find_spec("vllm_gguf_plugin.quantization.config").origin
s = open(p).read()
s2 = s.replace(
    "cls, hf_quant_cfg: dict[str, Any], user_quant: str | None",
    "cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config: Any = None",
)
assert s2 != s, "override_quantization_method signature not found to patch"
open(p, "w").write(s2)
print("gguf-plugin override_quantization_method source patched at", p)
PY
RUN find /usr/local/lib/python3.12/dist-packages/vllm_gguf_plugin -name '*.pyc' -delete
RUN python3 -c "import inspect; from vllm_gguf_plugin.quantization.config import GGUFConfig; sig = inspect.signature(GGUFConfig.override_quantization_method); assert 'hf_config' in sig.parameters, f'patch did not take: {sig}'; print('gguf-plugin override_quantization_method patched:', sig)"

# Strip the nixl_ep packages (NVIDIA cross-node expert-parallel all2all) that
# the v0.25.1 base image bundles. Their compiled CUDA extension dlopens an
# AVX-built UCX library (libucs/libucp) at *import* time; on a CPU without AVX
# the UCX load-time feature check aborts the process:
#   "FATAL: UCX library was compiled with avx but CPU does not support it."
# That is a C-level SIGSEGV, not a catchable Python exception. A production GPU
# node runs a QEMU vCPU with no AVX, so *every* model load segfaulted (rc=-11)
# on 0.25.1 until this. vLLM only guards the crashing import with
# has_nixl_ep() (a bare importlib.find_spec presence check in
# fused_moe/all2all_utils.py), so deleting the packages flips that guard to
# False and the AVX-UCX path is never touched. nixl_ep is cross-node
# expert-parallel — irrelevant to our single-node TP setups. Base `nixl`
# (no import-time UCX dlopen) is intentionally left in place.
RUN rm -rf /usr/local/lib/python3.12/dist-packages/nixl_ep* && \
    python3 -c "import importlib.util as u; assert u.find_spec('nixl_ep') is None, 'nixl_ep still importable after removal'"

# Bump NCCL to 2.30.4. The v0.26.0 base shipped 2.28.9; the v0.32.0 base ships
# 2.30.7, so this step now moves it back to 2.30.4. Re-decide before release
# (2.30.4 is the version verified against the deadlock below; 2.30.7 is not).
#
# NCCL 2.28.9 deadlocks on CUDA-graph replay containing NCCL collectives:
# the collective never returns, the TP worker stops answering, and vLLM's
# watchdog eventually fires `TimeoutError: RPC call to sample_tokens timed
# out` -> EngineDeadError. Workers stay ALIVE with no traceback, no CUDA
# error and oom_kill=0, so every memory theory reads clean. Upstream
# vllm#52504 verified deadlock on 2.28.9 and clean on 2.30.4 with nothing
# else changed; `--enforce-eager` also avoids it, which is what isolated the
# hang to captured-graph collectives rather than the collectives themselves.
#
# A production deployment ran exactly 2.28.9 with cudagraph_mode=FULL_AND_PIECEWISE and TP=4,
# and died with that signature three times (2026-08-02, and twice on
# 2026-08-18). Note the `sample_tokens` in the message is a red herring — the
# sampler is innocent; the hang is upstream of it in the collective.
#
# torch 2.11.0+cu130 hard-pins nvidia-nccl-cu13==2.28.9, so pip prints an
# incompatibility warning. It is metadata-only: NCCL keeps ABI compatibility
# within major 2, and torch dlopens libnccl.so.2 from THIS package directory
# (confirmed via /proc/self/maps) rather than the apt-installed
# /usr/lib/x86_64-linux-gnu copy, which is left untouched.
#
# The assertion checks the wheel version AND that torch still loads the lib
# from this package -- do NOT "verify" with torch.cuda.nccl.version(), which
# reports the version torch was COMPILED against (still 2.28.9) and happily
# reports success on a machine where nothing was upgraded.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install "nvidia-nccl-cu13==2.30.4" && \
    python3 -c "import importlib.metadata as m, torch; v = m.version('nvidia-nccl-cu13'); assert v == '2.30.4', 'nccl wheel is ' + v; libs = [l.split()[-1] for l in open('/proc/self/maps') if 'libnccl.so' in l]; assert libs, 'torch mapped no libnccl'; assert 'dist-packages/nvidia/nccl' in libs[0], 'torch loads libnccl from ' + libs[0] + ' -- the upgraded wheel is NOT the runtime library'; print('nccl runtime lib:', libs[0], v)"

COPY requirements.txt /app/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install -r requirements.txt

# Packages the vLLM base ships with fixable Critical advisories that our own
# pins do not cover. After requirements.txt, so nothing there moves them back.
# - certifi and uv: pip-installed by the base into the system Python
#   (/usr/local/lib/python3.12/dist-packages). vLLM declares neither, so an
#   exact pin is safe; uv stays on the base's 0.13 line (the engines tool
#   runs `uv pip install`). Re-check both when the base digest moves.
# - Ubuntu's python3-jwt deb (PyJWT 2.7.0 in /usr/lib/python3/dist-packages).
#   The app imports PyJWT from requirements.txt in /usr/local, which comes
#   first on sys.path. Only python3-oauthlib depends on the deb; purging it
#   also removes python3-oauthlib, python3-lazr.restfulclient,
#   python3-launchpadlib, python3-software-properties and
#   software-properties-common (add-apt-repository), none of which the image
#   uses at run time. No autoremove: it would take python3 itself.
# The check after it fails the build if anything pip-installed still needs a
# Python package that went with the debs, or if the versions did not land.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install "certifi==2026.11.20" "uv==0.13.13" && \
    apt-get purge -y python3-jwt && \
    ! dpkg -s python3-jwt >/dev/null 2>&1 && \
    python3 - <<'PY'
import importlib.metadata as m, re, shutil, subprocess
import certifi, jwt
assert m.version("certifi") == "2026.11.20", "certifi is " + m.version("certifi")
uv = subprocess.run([shutil.which("uv"), "--version"], capture_output=True, text=True, check=True).stdout.split()[1]
assert uv == "0.13.13", "uv is " + uv
assert jwt.__file__.startswith("/usr/local/"), "jwt imports from " + jwt.__file__
assert m.version("pyjwt") == jwt.__version__, "pyjwt metadata and module disagree"
gone = {"pyjwt", "oauthlib", "launchpadlib", "lazr-restfulclient"}
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()
present = {norm(d.metadata["Name"]) for d in m.distributions()}
broken = []
for d in m.distributions():
    for r in d.requires or []:
        name, _, marker = r.partition(";")
        name = norm(re.split(r"[ \[<>=!~(]", name.strip(), maxsplit=1)[0])
        if name in gone and "extra" not in marker and name not in present:
            broken.append(f"{d.metadata['Name']} needs {name}")
assert not broken, "removed packages are still required: " + ", ".join(broken)
print("certifi", m.version("certifi"), "from", certifi.where(), "uv", uv, "pyjwt", jwt.__version__, "from", jwt.__file__)
PY

# kvsig[native]: the identity layer runs on kvsig's Rust core. kvsig falls back to its
# pure-Python backend when the native module cannot load, which still works but is
# about 4x slower on every proxied request -- fail the build instead.
RUN python3 -c "import kvsig; assert kvsig.IMPL == 'native', 'kvsig backend is ' + str(kvsig.IMPL); print('kvsig', kvsig.__version__, 'backend', kvsig.IMPL)"

# requirements.txt is installed over vLLM's own dependencies, so a pin there
# can silently downgrade a package the engine needs. Pillow==11.0.0 did exactly
# that on the v0.32.0 base: vLLM opens every image with
# Image.open(fp, formats=ALLOWED_IMAGE_FORMATS), the list names AVIF, and
# Pillow 11.0 has no AVIF plugin, so PIL raised KeyError: 'AVIF' and every
# image chat completion returned HTTP 500 while text chat worked. Two checks,
# in the image's own Python so they see exactly what the engine imports:
# the installed Pillow satisfies vLLM's declared pillow requirement, and after
# plugin init every format vLLM allows has an opener registered.
RUN python3 - <<'PY'
import importlib.metadata as m
from packaging.requirements import Requirement
from PIL import Image
from vllm.multimodal.image import ALLOWED_IMAGE_FORMATS
pillow = m.version("pillow")
spec = [r.specifier for r in map(Requirement, m.requires("vllm") or []) if r.name.lower() == "pillow"]
assert spec, "vllm declares no pillow requirement any more; re-check this guard"
assert all(s.contains(pillow, prereleases=True) for s in spec), f"Pillow {pillow} does not satisfy vllm's pillow{spec[0]}: fix the pin in requirements.txt"
Image.init()
missing = [f for f in ALLOWED_IMAGE_FORMATS if f not in Image.OPEN]
assert not missing, f"Pillow {pillow} has no opener for vllm ALLOWED_IMAGE_FORMATS {missing}: every image request would fail"
print("pillow", pillow, "satisfies vllm pillow" + str(spec[0]) + "; all", len(ALLOWED_IMAGE_FORMATS), "vllm image formats registered")
PY

# llama.cpp, from the build stage above. On PATH because the backend's argv[0]
# is the bare name `llama-server` (app/runtime/backends/llamacpp/__init__.py),
# and the subprocess env's PATH is /usr/local/bin:/usr/bin:/bin.
COPY --from=llamacpp-build /opt/llamacpp /opt/llamacpp
# The `cd /` is not decoration: it runs the binary from a directory that is NOT
# its own, which is exactly the condition that exposes a broken rpath. A wrong
# rpath fails the build here instead of failing one operator's load six weeks
# later, from some working directories and not others.
RUN ln -s /opt/llamacpp/llama-server /usr/local/bin/llama-server && \
    cd / && llama-server --version && \
    ldd /usr/local/bin/llama-server | tee /tmp/ldd.txt && \
    ! grep -q 'not found' /tmp/ldd.txt && rm -f /tmp/ldd.txt
ENV VW_LLAMACPP_BUILD=${LLAMACPP_BUILD}

# The bundled vLLM engine(s), from the stage above (empty when built with
# LMW_BUNDLED_VLLM=0). The code reads this root; VW_ENGINES_ROOT overrides it.
COPY --from=bundled-vllm /opt/lmw-engines /opt/lmw-engines

# Application source LAST, because it is the ONLY input that changes on a
# typical commit. Everything above -- the base, the gguf-plugin patch, the
# nixl_ep strip, the NCCL bump, requirements.txt and the whole llama.cpp
# compile -- is keyed on pinned versions, so with a warm BuildKit cache a
# source-only change re-runs nothing and re-pushes exactly this one layer.
#
# It used to sit BEFORE the `COPY --from=llamacpp-build` and the rpath/ldd
# verification that now precede it, which made every app edit invalidate and
# re-run both. Moving it down is filesystem-identical -- nothing above reads
# /app/app, and nothing below writes into it -- it only changes which layers a
# source edit has to rebuild.
# lmw_kv: the KV-cache tier (NVMe/RAM store, daemon, client and the vLLM
# connector the engine loads via kv_connector_module_path="lmw_kv.connector").
# --no-deps: its only third-party dependency, cryptography, comes from
# requirements.txt above. connector.py subclasses vLLM's KVConnectorBase_V1 at
# import time, so the check imports vLLM and proves the connector loads against
# this image's vLLM. Placed before `COPY app` and after requirements.txt so an
# app-only edit does not re-run it.
COPY lmw_kv /opt/lmw_kv
RUN pip install --no-deps /opt/lmw_kv && \
    python3 -c "import os, lmw_kv.connector, lmw_kv.daemon; from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory; from vllm.config import KVTransferConfig; c = KVConnectorFactory.get_connector_class(KVTransferConfig(kv_connector='LmwKVConnector', kv_role='kv_both', kv_connector_module_path='lmw_kv.connector')); assert c.__name__ == 'LmwKVConnector', c; d = os.path.dirname(lmw_kv.__file__); assert 'site-packages' in d or 'dist-packages' in d, 'lmw_kv is not installed into site-packages: ' + d; print('lmw_kv imports OK, vLLM factory loads', c, 'from', d)" && \
    rm -rf /opt/lmw_kv

# tini as PID 1 (ENTRYPOINT below). lmw supervises the Python app, which
# starts the inference engines in sessions of their own; when one of them
# outlives its parent it is reparented to PID 1, and something there has to
# reap it. The base image has no init of its own. -s registers tini as a child
# subreaper too, so the same holds under `pid: host` (docker-compose.yml),
# where tini is not PID 1.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tini \
 && rm -rf /var/lib/apt/lists/* \
 && tini --version

# The front door and the web UI export it serves at /ui (stages above). The
# check proves lmw's glibc and libsqlite3 resolve on this base.
COPY --from=lmw-build /usr/local/bin/lmw /usr/local/bin/lmw-migrate /usr/local/bin/
COPY --from=webui-export / /app/webui/
ENV VW_WEBUI_DIR=/app/webui
RUN cd / && lmw --version && lmw-migrate --sqlite-info >/dev/null \
 && test -f /app/webui/index.html

COPY app /app/app
# The engine manifests lmw reads at start-up (VW_MODULES_BUNDLED_DIR's default).
# vLLM and llama.cpp only: MLX is Apple silicon only, so the image would list it as invalid.
COPY modules/bundled/vllm/ /usr/share/lm-warden/modules/vllm/
COPY modules/bundled/llamacpp/ /usr/share/lm-warden/modules/llamacpp/
# The revocation list: module versions lmw refuses (lmw/src/modules/revocation.rs).
COPY modules/bundled/revoked.toml /usr/share/lm-warden/modules/revoked.toml
# The changelog (changelog.md here, CHANGELOG.md in the public tree): an
# image built from source without VW_BUILD_VERSION takes its release from the
# changelog's newest heading (app/updates/version.py).
COPY [cC][hH][aA][nN][gG][eE][lL][oO][gG].md /app/meta/

# Build-time identity (spec 2026-05-13 §Version surfacing, P1-9). The CI
# build job passes these via --build-arg from $CI_COMMIT_TAG /
# $CI_COMMIT_SHORT_SHA; local builds may pass them too. When unset, GET
# /api/version falls back to "dev" / "unknown" (see app/system/routes_version.py).
ARG VW_BUILD_VERSION=dev
ARG VW_BUILD_SHA=unknown
ENV VW_BUILD_VERSION=${VW_BUILD_VERSION} \
    VW_BUILD_SHA=${VW_BUILD_SHA}

VOLUME ["/data"]

EXPOSE 8080

# Override vllm/vllm-openai's ENTRYPOINT (`vllm serve`) with tini, which runs
# lmw: lmw migrates the database, starts the FastAPI app (LMW_PYTHON_CMD,
# default `uvicorn app.main:app`, from /app) on a loopback port and serves
# :8080 in front of it, web UI included.
ENTRYPOINT ["/usr/bin/tini", "-s", "--"]
CMD ["lmw"]
