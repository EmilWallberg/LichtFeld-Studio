# TideGS external-memory architecture and reuse audit

**Audit snapshot:** official repository `https://github.com/sponge-lab/TideGS`, branch `main`, commit `61802685fb949f86768f81d2ad08c07c7894ccd9` (2026-12-11 checkout). Paper: Zhong et al., arXiv:2605.20150v2, https://arxiv.org/abs/2605.20150v2. Source links below are pinned to this commit where applicable. This is a technical license inventory, not legal advice.

## Findings

### Release, stack, and platform

The official README describes a released SSD-based out-of-core trainer (README.md:18-21; pinned [README](https://github.com/sponge-lab/TideGS/blob/61802685fb949f86768f81d2ad08c07c7894ccd9/README.md#L18-L21)); GitHub currently exposes a public source tree. It is Python/PyTorch, with CUDA extensions / kernels (README.md:49-66; `requirements.txt`:1-22; `submodules/clm_kernels`, `submodules/gsplat`, `submodules/simple-knn`). Declared tested environment: Python 3.10, CUDA 12.4, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, torchaudio 2.4.0+cu124 (`requirements.txt`:1-6). This is not a native C++/CUDA storage library or a Windows/Linux portable C++ component. The inspected storage implementation uses Python file I/O, threads, PyTorch CUDA streams, and filesystem operations; it does not depend on `io_uring`, `libaio`, or an explicit `mmap` API. README's setup instructions are Linux-shell flavored (README.md:56-72), not proof of Windows support.

### Parameter layout and spatial indexing

The paper's unified logical record is 59 fp32 values/Gaussian; default block size is 4096 records (236 4-KiB pages, about 944 KiB payload). It stores contiguous row ranges and Morton-sorts positions before block formation, then keeps each Gaussian's owner block fixed (paper §3.3; [`storage/config.py`:19-22](https://github.com/sponge-lab/TideGS/blob/61802685fb949f86768f81d2ad08c07c7894ccd9/storage/config.py#L19-L22), [`storage/streaming_ply_init.py`:24,166,447,651-799](https://github.com/sponge-lab/TideGS/blob/61802685fb949f86768f81d2ad08c07c7894ccd9/storage/streaming_ply_init.py#L24)). Manifest specifies `base_file.bin` as immutable initial `[N,59]` float32 array and `block_bounds.npy` (README.md:145-154). Spatial index is Morton ordering + fixed contiguous blocks + per-block bounding spheres/6-plane frustum culling, not a mutable octree or dynamic spatial tree; bounds are refreshed as centers move (paper §3.3; `storage/streaming_ply_init.py`:385-457). The code's streaming initializer buckets/sorts Morton keys and computes block bounds (`storage/streaming_ply_init.py`:166,385-457,713-799).

### SSD, RAM, and GPU caches; transfer and dirty behavior

SSD is a log-structured immutable base plus append-only patch files. Per-block index points to latest `(file_id, offset, size, version)`; patch writes append sequentially, avoiding in-place random overwrite (paper §3.4; [`storage/log_storage_manager.py`:36-126,331-430,474-606](https://github.com/sponge-lab/TideGS/blob/61802685fb949f86768f81d2ad08c07c7894ccd9/storage/log_storage_manager.py#L36-L126)). CPU uses a block LRU and a dirty set/bit; async flush queue and worker perform RAM-to-SSD patch flushes. In-flight dirty blocks are held in `flushing_buffer`, so readers avoid stale storage versions (`storage/tiered_cache_manager.py`:65-100,150-205, and `storage/block_reader.py`:104-159). GPU is a capacity-limited resident working set, not whole-model store. Resident selection ranks next-step usefulness plus recency, with active/next-camera coverage and set difference keep/stream-in/evict (`strategies/tide_engine/resident_policy.py`: see algorithm around 400-495; paper §3.5). No one-size LRU at the GPU tier: policy is next-view/recency score with camera-balanced Top-C options.

SSD->RAM work runs in I/O/prefetch threads; RAM->GPU and GPU->RAM use dedicated CUDA streams and double buffers, overlapped with compute (`storage/async_pipeline.py`:35-100; `strategies/tide_engine/double_buffer_gpu.py`:912-930,1025-1098). Configuration exposes pinned-memory and prefetch knobs (`storage/config.py`:23-34). Data path uses batched block reads and nonblocking copies when host buffer is pinned; these are code-level Python/PyTorch details, not a drop-in C++ async API. Dirty means GPU-updated block; evicted GPU dirty blocks stage in RAM and only flush to SSD when RAM pressure evicts them or at a consistency barrier (paper §3.4-3.5; `storage/tiered_cache_manager.py`:74-95; `storage/log_storage_manager.py`:331-430). Storage appends/fsyncs patch writes and updates block index (`storage/log_storage_manager.py`:331-430).

### Checkpoints, recovery, and population changes

The normal checkpoint is incremental: drain pending writebacks, flush resident dirty data, persist an index/manifest and training state, and preserve base + patches (README.md:34-35; [`storage/pure_ssd_checkpoint.py`:175-215,374-521](https://github.com/sponge-lab/TideGS/blob/61802685fb949f86768f81d2ad08c07c7894ccd9/storage/pure_ssd_checkpoint.py#L175-L215)). A snapshot variant writes a materialized SSD snapshot (`pure_ssd_checkpoint.py`:228-368). Manifest fields include block/count/layout and next iteration (`pure_ssd_checkpoint.py`:121-167); JSON/state writes use temp files and fsync (`pure_ssd_checkpoint.py`:87-103). Log storage has patch index manifest export, patch hardlinks/copies, and compaction support (`log_storage_manager.py`:474-606). These provide checkpoint/resume consistency; source does not establish a general transactional crash-recovery journal for arbitrary power loss across every multi-file update. Treat crash atomicity and filesystem durability as an open validation requirement, not an asserted guarantee.

TideGS paper explicitly initializes dense, fixed-size scenes and states training-time densification is not used (paper Appendix A.3, “Dense Initialization Without Training-Time Densification”). Repository has general densification/pruning routines (`densification.py`:5-60), but Tide/pure-SSD model paths disable automatic densification to avoid full-sized GPU buffers (`strategies/tide_engine/gaussian_model.py`:210-225, `storage/pure_ssd_checkpoint.py`:228-260). Thus this architecture's billion-scale SSD path is not a general dynamically growing/pruning parameter table; fixed ownership/block indices are an important constraint. Supporting growth/prune requires designing ID allocation, block relocation/tombstones, bound updates, optimizer-state initialization, and checkpoint compatibility.

## License and obligations

LichtFeld-Studio's checked-out root `LICENSE` is GNU GPL version 3 (lines 1-3). TideGS root `LICENSE` is Apache License 2.0 (lines 1-3). Apache-2.0 source can generally be incorporated into a GPLv3 project subject to Apache notice, license, change-notice, and patent terms; preserve applicable copyrights/license, provide Apache license, mark modified files, and carry NOTICE attributions if supplied. No root TideGS NOTICE file was present in the checkout.

Important exception: TideGS bundles `submodules/simple-knn/LICENSE.md`, a custom “Gaussian-Splatting License” whose section 3 grants use “non-commercially” only (lines 27-56) and section 4 limits redistribution. It is not a standard permissive license and is not compatible with LichtFeld-Studio's general GPLv3 distribution/commercial-use model absent separate permission. Do not copy or ship this code before rights-holder clearance. TideGS `submodules/gsplat/LICENSE` is Apache-2.0; `submodules/fast-tsp/LICENSE` is MIT. `submodules/clm_kernels` has no separate LICENSE in the audited tree; its licensing/provenance needs resolution before reuse. Repository-level Apache declaration does not override third-party license files. The Python requirements also bring independent licenses; inventory/approve the exact locked distribution set before redistributing binaries.

LichtFeld Studio license: [`LICENSE`](https://github.com/EmilWallberg/LichtFeld-Studio/blob/fork/master/LICENSE) is GPL-3.0-or-later? **Correction:** file text identifies GNU GPL Version 3, 29 June 2007; consult full text for exact applicable version (no “or later” conclusion implied).

## Reuse recommendation for Windows + Linux C++/CUDA

| Component | Recommendation | Reason / caveat |
|---|---|---|
| High-level concepts: block virtualization, coarse visibility, active-set delta, dirty writeback | **Adapt** | Algorithmic design can inform native interfaces; independently implement against LichtFeld's model/renderer and lifecycle. |
| TideGS source implementations / Python storage/cache/pipeline | **Do not directly reuse in native core** | Python/PyTorch architecture and runtime do not match C++/CUDA and Windows/Linux requirements; Apache licensing is not the blocker for Apache files, but transplant adds runtime/dependency cost. |
| SSD base+patch file format / index / cache / checkpoint code | **Clean-room reimplement or carefully adapt design** | Native portable file API, bounded queues, durability ordering, recovery semantics, cancellation and ownership need to be designed/tested. Interchange formats are possible only with explicit schema/version and robust validation. |
| Morton sort, block bounds, frustum tests, residency scoring | **Adapt/reimplement** | Small independent algorithms, but verify coordinate precision, dynamic bounds, camera batch coverage, deterministic ID mapping, and unchanged render semantics. Avoid copying code unless licensing/provenance is cleared. |
| CUDA double-buffer transfers / dirty detection | **Adapt** | Use native pinned allocations, explicit CUDA stream/event lifetime and synchronization; CPU cache and GPU residency must share clear ownership/version states. |
| gsplat | **Potential direct reuse only after dependency/architecture audit** | Bundled license Apache-2.0; it is a Python package and not necessarily API- or renderer-compatible. Preserve notices and review its own third-party tree. |
| simple-knn | **No reuse/redistribution without written permission** | Bundled custom license is non-commercial; conflicts with general-purpose GPL distribution intent. |
| fast-tsp | **Potential direct reuse** | MIT license, but Python package shape and whether LichtFeld needs TSP are separate questions; preserve license notice. |
| clm_kernels | **Hold pending license provenance** | No separate license found in repository inventory. |

### Highest-risk engineering questions

1. Is training-time densification/pruning in-scope, or is an initial fixed dense population acceptable? TideGS's block ownership and checkpoint model assume stable global indices.
2. Define portable on-disk schema (endianness, alignment, versioning, crash-safe index publication, compaction, free-space behavior) and tested recovery guarantees before implementation.
3. Choose Windows/Linux async I/O abstraction and filesystem assumptions; TideGS evidence does not establish `io_uring` or Windows operation.
4. Specify GPU/CPU/SSD single-writer/versioning semantics, cancellation/shutdown barriers, and checkpoint atomicity under failures.
5. Resolve third-party license provenance (especially `simple-knn`, `clm_kernels`, and transitive Python/CUDA dependencies) before code reuse or packaging.
6. Validate out-of-core support against LichtFeld's current renderer/optimizer contracts: exact sparse updates, Adam state placement, camera batching, and quality under different camera ordering.

## Sources

- TideGS repository at pinned SHA `61802685fb949f86768f81d2ad08c07c7894ccd9`: https://github.com/sponge-lab/TideGS/tree/61802685fb949f86768f81d2ad08c07c7894ccd9
- Paper: https://arxiv.org/abs/2605.20150v2 (method §§3.3–3.5, Appendix A.3).
- LichtFeld-Studio license in this checkout: `/mnt/c/Users/emiwa22/repos/LichtFeld-Studio/LICENSE`, GPL Version 3.
