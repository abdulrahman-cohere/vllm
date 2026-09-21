# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=vllm/vllm-openai@sha256:b88541ab10490f6ee43d2e352edcfcb4b4e0e6b1fdd26ed427c89d73e3fa6a7b
FROM ${BASE_IMAGE}

ARG PATCHSET_COMMIT

LABEL org.opencontainers.image.title="vLLM Kimi K3 p2"
LABEL org.opencontainers.image.description="Pinned CUDA 13 vLLM nightly with Cohere Kimi K3 Python fixes"
LABEL org.opencontainers.image.base.name="vllm/vllm-openai@sha256:b88541ab10490f6ee43d2e352edcfcb4b4e0e6b1fdd26ed427c89d73e3fa6a7b"
LABEL org.opencontainers.image.base.digest="sha256:b88541ab10490f6ee43d2e352edcfcb4b4e0e6b1fdd26ed427c89d73e3fa6a7b"
LABEL org.opencontainers.image.base.revision="dee37d89115db4c94a820a79a78a7828e141c910"
LABEL org.opencontainers.image.revision="${PATCHSET_COMMIT}"
LABEL ai.cohere.vllm.source-base.revision="56cac80b145ed1e9814bba519735ad4c71c530f5"
LABEL ai.cohere.vllm.patch-prs="50627,51400,50291,51547"
LABEL ai.cohere.vllm.frontend="python"

# Overlay Python sources only. CUDA libraries and native extensions remain
# those from the pinned amd64 base image.
COPY --link vllm/ /usr/local/lib/python3.12/dist-packages/vllm/
COPY --link .image-kimi-k3-p2/PATCHSET.md /usr/local/share/vllm-kimi-k3/PATCHSET.md
COPY --link .image-kimi-k3-p2/validate_patchset.py /usr/local/share/vllm-kimi-k3/validate_patchset.py

RUN python3 /usr/local/share/vllm-kimi-k3/validate_patchset.py
