# Kimi K3 p2 patchset

## Revisions

- Selected vLLM main source: `56cac80b145ed1e9814bba519735ad4c71c530f5`
- Kimi performance ancestor: `82a85dc1` (confirmed reachable from the selected source)
- Native image base: `vllm/vllm-openai@sha256:b88541ab10490f6ee43d2e352edcfcb4b4e0e6b1fdd26ed427c89d73e3fa6a7b`
- Native image revision: `dee37d89115db4c94a820a79a78a7828e141c910`
- Native image CUDA version: `13.0.2`

The native image revision intentionally differs from the selected source revision.
This is an explicit override of the original matching-revision requirement. The
override avoids another full native build and preserves the pinned CUDA libraries
and extensions from the immutable nightly image. The known native-source drift
includes
`csrc/libtorch_stable/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8_dispatch.cuh`.

## Pull requests

- `#50627`, open, head `f43f3669149aaa07448ffbe61b0c64b1d39a613e`
  - Applied in `ef1421bbc01e34eebc926bebb4536de5eb5ca4c0`.
  - Streams Kimi K3 tool arguments incrementally.
- `#51400`, open, head `cd0e85d7b89b63f79fee348d0d0dc486b5decdad`
  - Applied in `5b9a36820869f2f3a36f0daecd0ceeeef5bcb260`.
  - Strips the streamed end-of-turn marker.
- `#50291`, open, head `0ad0a4635e6fe4ec751cd0bdd8f9ece7898a88ec`
  - Source patch skipped because the same truncated-reasoning behavior is already
    present through merged upstream change `f3aa88d2309523f8438a239a55f59a28179ce5ef`.
  - Its focused regression coverage is retained in
    `adfa395b46db2d0469f4fb5c88946f7f0947f980`.
- `#51547`, open, head `6d8c7c1f61c98e6464cd0fcbe37968e02bad2f42`
  - Applied in `38023ceb7d5c139b45d533321f39259ef6dfbbde`.
  - Corrects Kimi K3 prompt usage accounting.

## Overlay

The image copies the selected revision's Python `vllm/` tree over the immutable
amd64 CUDA 13 base. It does not replace base CUDA libraries or native extensions.
No Rust source changes are included. The runtime uses the Python frontend.

The image build runs `validate_patchset.py`, which parses and bytecode-checks the
affected modules and asserts all four required behaviors.

## Validation

The local candidate image build passed its in-image validation:

```text
Kimi K3 p2 patchset validation passed
```

The focused source suites were mounted into the candidate image and run with:

```text
python3 -m pytest -q \
  tests/tool_use/test_kimi_k3_tool_parser.py \
  tests/tool_parsers/test_kimi_k3_tool_parser.py \
  tests/reasoning/test_kimi_k3_reasoning_parser.py \
  tests/renderers/test_kimi_k3.py
```

Result: `101 passed, 15 warnings`. The candidate needed the test-only packages
`tblib==3.1.0` and `pytest-asyncio==1.4.0`; neither package is added to the
published runtime image.
