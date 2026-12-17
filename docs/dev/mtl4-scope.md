# Scope: Metal 4 compute and MTLTensor bindings

Status: proposal, not started. Based on `thirdparty/metal-cpp` at
`release/metal-cpp_macOS27.0.1_iOS27.0.1`.

## Premise to test first

Metal 4 mainly lowers CPU encoding cost: reusable allocators, argument
tables, fewer implicit retains. pymetal pays one Python call per Metal
call, which likely exceeds that saving (inference, not measured).

If tensors are the goal, check whether they work from the classic API
first. `MTL::ComputeCommandEncoder` has no tensor setter. Metal 4 binds
tensors with `MTL4::ArgumentTable::setResource(tensor->gpuResourceID(), i)`.
Classic-API use would need argument buffers (unverified). If that works,
skip Phase 1.

## Phase 0: prerequisites

1. **Object lifetime.** Every `new_*` binding returns with
   `nb::rv_policy::reference` and never calls `release()`
   (e.g. `src/_pymetal.cpp:179`, `:192`). Buffers, queues, libraries
   and pipelines all leak. Metal 4 allocates allocators, argument tables
   and command buffers in its main loop, so the leak would grow with use.
   nanobind has no holder for Objective-C reference counting. Options:
   - `std::shared_ptr<T>` with a deleter that calls `release()`.
   - A thin wrapper class per type.

   Either changes how every existing class is returned.
2. **`Device.supports_family` and the `GPUFamily` enum**, to gate on
   `GPUFamilyMetal4` (5002).
3. **Compile options.** `new_library_with_source` passes `nullptr`
   options (`src/_pymetal.cpp:220`). Tensor kernels need
   `LanguageVersion4_0` or later; expose the language version.

## Phase 1: minimum Metal 4 compute path (buffers only)

About 10 classes, 40 methods.

| Classes | Notes |
|-|-|
| `MTL4::CommandQueue`, `CommandAllocator`, `CommandBuffer` | `newMTL4CommandQueue`, `newCommandAllocator`, `newCommandBuffer`; begin, end, commit |
| `MTL4::ComputeCommandEncoder` (subset) | `setComputePipelineState`, `setArgumentTable`, `dispatchThreads`, `dispatchThreadgroups`, `barrierAfter*`, `endEncoding` |
| `MTL4::ArgumentTable` and descriptor | `setAddress(buffer.gpuAddress(), i)`; needs `Buffer.gpu_address` |
| `MTL4::Compiler`, `ComputePipelineDescriptor`, `LibraryFunctionDescriptor` | Metal 4 pipeline creation |
| `MTL::ResidencySet` and descriptor | Required; see below |
| `MTL::SharedEvent` | Completion wait |

Behaviour the Python API must handle:

- **No automatic residency.** Every buffer must be in a `ResidencySet`
  attached to the queue or command buffer. A missing one gives invalid
  GPU reads.
- **No `waitUntilCompleted`.** Wait with a `SharedEvent` signalled by the
  queue. `CommitFeedbackHandlerFunction` runs on a dispatch queue and
  would need the GIL in the callback, with deadlock and shutdown risks.
  Prefer `SharedEvent`.
- **No automatic hazard tracking.** Dependent dispatches need explicit
  barriers, or results are silently wrong.

## Phase 2: tensors

About 5 classes, 20 methods, 2 enums.

- `TensorExtents` as Python tuples; `TensorDescriptor`; `Tensor` via
  `device.new_tensor` or `buffer.new_tensor`.
- Enums `TensorDataType`, `TensorUsage`.
- `replaceSliceOrigin` and `getBytes` with numpy arrays.
- Encoder `copyFromTensor`.
- numpy has dtypes for float32, float16 and int/uint types. bfloat16,
  FP8, int4 and int2 have none: raw bytes only.
- Unverified: the shader side (`<metal_tensor>`, Metal Performance
  Primitives for matmul). Confirm before promising a matmul example.

## Out of scope

- Machine-learning encoder: needs Core ML packages, a separate project.
- Metal 4 render path, async compiler tasks, archives, counter heaps,
  sparse mappings.

## Testing

- Skip unless `supports_family(GPUFamilyMetal4)`. Hardware requirement
  is believed to be Apple M1 or later (unverified).
- CI runs on `macos-14`, older than macOS 26, so Metal 4 tests only run
  locally.

## Open decisions

1. Goal: tensors and matmul, or API coverage.
2. Fix object lifetime before adding bindings (recommended).
3. Residency: raw `ResidencySet` plus a `compute.py` helper that adds
   buffers automatically (recommended), or one of the two alone.
