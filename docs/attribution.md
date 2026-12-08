# Attribution

The patch variants consolidate and forward-port work discussed upstream:

- `llama.cpp` PR [#26812](https://github.com/ggml-org/llama.cpp/pull/26812):
  split CUDA ARGMAX over multiple blocks for large rows.
- `llama.cpp` PR [#26827](https://github.com/ggml-org/llama.cpp/pull/26827):
  serialize multi-ubatch MTP decode execution.
- `llama.cpp` PR [#22587](https://github.com/ggml-org/llama.cpp/pull/22587):
  row-per-warp CUDA kernel for `GATED_DELTA_NET`.
- `llama.cpp` PR [#27173](https://github.com/ggml-org/llama.cpp/pull/27173):
  experimental chained MTP graphs and a reduced MTP proposal head. This lab
  reuses only the proposal-head idea in the faster stock single-step MTP path.

`operator.patch` forward-ports the GDN work to the recurrent-state rollback
and fused-cache interface at the pinned revision. The original upstream
project and patch authors retain their respective copyright. The upstream
`llama.cpp` project is distributed under the MIT License.

The separate `inkling-v100` stack preserves the original authors and commit
headers of two upstream proposals: Flo5k5's indexed-bias FA MMA support
(`871a099f86d2d028f7f008d8b08177747416c7fd`) and realugbun's narrow-row CUDA
pad (`0f6ac0c9c448f4f3cf21e2b34ced133fc406593e`). The last overlay adds the
lab's SM70 MoE and DSpark work on top of that pinned stack.

The `qwen4-a3b-fused` stack adds three patches on top of `qwen4-a3b`.
`02-argmax-multiblock.patch` forward-ports the multi-block CUDA ARGMAX of PR
#26812 (the first component of `safe.patch`) to the Qwen4 pin; the ported
version breaks ties in favour of the smaller index. The greedy backend
sampling and the hyper-connection kernel fusion patches were written for this
lab on the backend-sampling interface of PR #33695; they are not taken from an
upstream proposal.
