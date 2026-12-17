#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <memory>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;
using namespace nb::literals;

// ============================================================================
// Custom Exception Types (registered at module load)
// ============================================================================

static PyObject* MetalError = nullptr;
static PyObject* CompileError = nullptr;
static PyObject* PipelineError = nullptr;
static PyObject* ResourceError = nullptr;
static PyObject* ValidationError = nullptr;

void throw_compile_error(const std::string& msg) {
    PyErr_SetString(CompileError, msg.c_str());
    throw nb::python_error();
}

void throw_pipeline_error(const std::string& msg) {
    PyErr_SetString(PipelineError, msg.c_str());
    throw nb::python_error();
}

void throw_resource_error(const std::string& msg) {
    PyErr_SetString(ResourceError, msg.c_str());
    throw nb::python_error();
}

void throw_validation_error(const std::string& msg) {
    PyErr_SetString(ValidationError, msg.c_str());
    throw nb::python_error();
}

// ============================================================================
// Input Validation Helpers
// ============================================================================

constexpr uint32_t MAX_BUFFER_INDEX = 31;
constexpr uint32_t MAX_TEXTURE_INDEX = 31;
constexpr uint32_t MAX_SAMPLER_INDEX = 16;

void validate_buffer_index(uint32_t index, const char* context) {
    if (index > MAX_BUFFER_INDEX) {
        throw_validation_error(
            std::string(context) + ": buffer index " + std::to_string(index) +
            " exceeds maximum (" + std::to_string(MAX_BUFFER_INDEX) + ")"
        );
    }
}

void validate_texture_index(uint32_t index, const char* context) {
    if (index > MAX_TEXTURE_INDEX) {
        throw_validation_error(
            std::string(context) + ": texture index " + std::to_string(index) +
            " exceeds maximum (" + std::to_string(MAX_TEXTURE_INDEX) + ")"
        );
    }
}

void validate_sampler_index(uint32_t index, const char* context) {
    if (index > MAX_SAMPLER_INDEX) {
        throw_validation_error(
            std::string(context) + ": sampler index " + std::to_string(index) +
            " exceeds maximum (" + std::to_string(MAX_SAMPLER_INDEX) + ")"
        );
    }
}

void validate_not_null(const void* ptr, const char* name) {
    if (ptr == nullptr) {
        throw_validation_error(std::string(name) + " cannot be null");
    }
}

void validate_threadgroup_size(uint32_t w, uint32_t h, uint32_t d, uint32_t max_threads) {
    uint64_t total = static_cast<uint64_t>(w) * h * d;
    if (total > max_threads) {
        throw_validation_error(
            "Threadgroup size (" + std::to_string(w) + " x " + std::to_string(h) +
            " x " + std::to_string(d) + " = " + std::to_string(total) +
            ") exceeds device maximum (" + std::to_string(max_threads) + ")"
        );
    }
    if (w == 0 || h == 0 || d == 0) {
        throw_validation_error("Threadgroup dimensions must be greater than 0");
    }
}

// ============================================================================
// Helper: NS::String <-> Python str conversions
// ============================================================================

std::string ns_string_to_std(NS::String* nsstr) {
    if (!nsstr) return "";
    return std::string(nsstr->utf8String());
}

NS::String* std_string_to_ns(const std::string& str) {
    return NS::String::string(str.c_str(), NS::UTF8StringEncoding);
}

// ============================================================================
// Helper: Objective-C object lifetime
// ============================================================================
// A Python wrapper owns one reference to its object and releases it when
// collected. If a wrapper for the pointer already exists, nanobind reuses it
// and drops the new shared_ptr, which balances the extra reference.

// Takes ownership of a +1 reference (new*, alloc/init, copy*, Create*).
template <typename T>
std::shared_ptr<T> owned(T* ptr) {
    if (!ptr) return nullptr;
    return std::shared_ptr<T>(ptr, [](T* p) { p->release(); });
}

// Retains a borrowed or autoreleased object, then takes ownership.
template <typename T>
std::shared_ptr<T> retained(T* ptr) {
    if (ptr) ptr->retain();
    return owned(ptr);
}

// CPython threads have no autorelease pool, so objects autoreleased by a
// binding would never be freed. Each binding that may autorelease opens one.
struct AutoreleasePool {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    ~AutoreleasePool() { pool->release(); }
    AutoreleasePool() = default;
    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;
};

// ============================================================================
// Phase 1: Core Enumerations
// ============================================================================

void wrap_enums(nb::module_& m) {
    // StorageMode
    nb::enum_<MTL::StorageMode>(m, "StorageMode")
        .value("Shared", MTL::StorageModeShared)
        .value("Managed", MTL::StorageModeManaged)
        .value("Private", MTL::StorageModePrivate)
        .value("Memoryless", MTL::StorageModeMemoryless)
        .export_values();

    // CPUCacheMode
    nb::enum_<MTL::CPUCacheMode>(m, "CPUCacheMode")
        .value("DefaultCache", MTL::CPUCacheModeDefaultCache)
        .value("WriteCombined", MTL::CPUCacheModeWriteCombined)
        .export_values();

    // ResourceOptions (bitmask - not an enum, just constants)
    // These are NS::UInteger constants that can be OR'd together
    m.attr("ResourceCPUCacheModeDefaultCache") = static_cast<uint64_t>(MTL::ResourceCPUCacheModeDefaultCache);
    m.attr("ResourceCPUCacheModeWriteCombined") = static_cast<uint64_t>(MTL::ResourceCPUCacheModeWriteCombined);
    m.attr("ResourceStorageModeShared") = static_cast<uint64_t>(MTL::ResourceStorageModeShared);
    m.attr("ResourceStorageModeManaged") = static_cast<uint64_t>(MTL::ResourceStorageModeManaged);
    m.attr("ResourceStorageModePrivate") = static_cast<uint64_t>(MTL::ResourceStorageModePrivate);
    m.attr("ResourceStorageModeMemoryless") = static_cast<uint64_t>(MTL::ResourceStorageModeMemoryless);
    m.attr("ResourceHazardTrackingModeUntracked") = static_cast<uint64_t>(MTL::ResourceHazardTrackingModeUntracked);

    // LoadAction
    nb::enum_<MTL::LoadAction>(m, "LoadAction")
        .value("DontCare", MTL::LoadActionDontCare)
        .value("Load", MTL::LoadActionLoad)
        .value("Clear", MTL::LoadActionClear)
        .export_values();

    // StoreAction
    nb::enum_<MTL::StoreAction>(m, "StoreAction")
        .value("DontCare", MTL::StoreActionDontCare)
        .value("Store", MTL::StoreActionStore)
        .value("MultisampleResolve", MTL::StoreActionMultisampleResolve)
        .value("StoreAndMultisampleResolve", MTL::StoreActionStoreAndMultisampleResolve)
        .value("Unknown", MTL::StoreActionUnknown)
        .value("CustomSampleDepthStore", MTL::StoreActionCustomSampleDepthStore)
        .export_values();
}

// ============================================================================
// Phase 1: MTL::Device
// ============================================================================

void wrap_device(nb::module_& m) {
    nb::class_<MTL::Device>(m, "Device",
        "Represents a GPU device capable of executing Metal commands.\n\n"
        "The Device is the central object for creating all Metal resources including\n"
        "buffers, textures, pipelines, and command queues. Use create_system_default_device()\n"
        "to obtain the default GPU.\n\n"
        "Thread Safety:\n"
        "    Device methods are thread-safe. Multiple threads can create resources\n"
        "    from the same device concurrently.")
        .def("new_command_queue",
            [](MTL::Device* self) {
                AutoreleasePool pool;
                return owned(self->newCommandQueue());
            },
            "Create a new command queue for submitting GPU work.\n\n"
            "Returns:\n"
            "    CommandQueue: A new command queue bound to this device.\n\n"
            "Note:\n"
            "    Create one queue per logical stream of work. Most applications\n"
            "    need only one queue.")

        .def("new_buffer",
            [](MTL::Device* self, size_t length, NS::UInteger options) {
                AutoreleasePool pool;
                return owned(self->newBuffer(length, options));
            },
            "length"_a, "options"_a,
            "Allocate a GPU buffer with specified size and storage mode.\n\n"
            "Args:\n"
            "    length: Size in bytes. Must be > 0.\n"
            "    options: Resource options (e.g., ResourceStorageModeShared).\n\n"
            "Returns:\n"
            "    Buffer: A new GPU buffer.\n\n"
            "Example:\n"
            "    buf = device.new_buffer(1024, pm.ResourceStorageModeShared)")

        .def("new_buffer_with_data",
            [](MTL::Device* self, const void* pointer, size_t length, NS::UInteger options) {
                AutoreleasePool pool;
                return owned(self->newBuffer(pointer, length, options));
            },
            "data"_a, "length"_a, "options"_a,
            "Create a buffer initialized with data.\n\n"
            "Args:\n"
            "    data: Initial data to copy into the buffer.\n"
            "    length: Size in bytes.\n"
            "    options: Resource options.\n\n"
            "Returns:\n"
            "    Buffer: A new GPU buffer containing the data.")

        .def("new_library_with_source",
            [](MTL::Device* self, const std::string& source) {
                AutoreleasePool pool;
                NS::Error* error = nullptr;
                NS::String* src = std_string_to_ns(source);
                MTL::CompileOptions* options = nullptr;

                MTL::Library* lib;
                {
                    nb::gil_scoped_release release;
                    lib = self->newLibrary(src, options, &error);
                }
                auto result = owned(lib);

                if (!result) {  // nil means failure; error alone may hold warnings
                    std::string error_msg = error ? ns_string_to_std(error->localizedDescription()) : "unknown error";
                    throw_compile_error("Metal shader compilation failed: " + error_msg);
                }

                return result;
            },
            "source"_a,
            "Compile Metal Shading Language source code into a library.\n\n"
            "Args:\n"
            "    source: Metal shader source code as a string.\n\n"
            "Returns:\n"
            "    Library: Compiled shader library.\n\n"
            "Raises:\n"
            "    CompileError: If the shader source contains syntax errors.\n\n"
            "Note:\n"
            "    This method releases the GIL during compilation, allowing\n"
            "    other Python threads to run.")

        .def("new_compute_pipeline_state",
            [](MTL::Device* self, MTL::Function* function) {
                AutoreleasePool pool;
                NS::Error* error = nullptr;
                MTL::ComputePipelineState* state;
                {
                    nb::gil_scoped_release release;
                    state = self->newComputePipelineState(function, &error);
                }
                auto result = owned(state);

                if (!result) {  // nil means failure; error alone may hold warnings
                    std::string error_msg = error ? ns_string_to_std(error->localizedDescription()) : "unknown error";
                    throw_pipeline_error("Failed to create compute pipeline: " + error_msg);
                }

                return result;
            },
            "function"_a,
            "Create a compute pipeline state from a kernel function.\n\n"
            "Args:\n"
            "    function: A kernel function from a compiled library.\n\n"
            "Returns:\n"
            "    ComputePipelineState: Ready-to-use pipeline state.\n\n"
            "Raises:\n"
            "    PipelineError: If pipeline creation fails.")

        .def_prop_ro("name",
            [](MTL::Device* self) {
                AutoreleasePool pool;
                return ns_string_to_std(self->name());
            },
            "Human-readable name of the GPU (e.g., 'Apple M1 Pro').")

        .def_prop_ro("max_threads_per_threadgroup",
            [](MTL::Device* self) {
                return self->maxThreadsPerThreadgroup();
            },
            "Maximum threads per threadgroup as (width, height, depth) tuple.\n\n"
            "The product of dimensions must not exceed this limit.")

        // Device properties for multi-device selection
        .def_prop_ro("is_low_power",
            [](MTL::Device* self) {
                return self->isLowPower();
            },
            "True if this is a low-power (integrated) GPU.\n\n"
            "Low-power GPUs are typically more energy efficient but less performant.\n"
            "Use this to select discrete GPUs for heavy workloads.")

        .def_prop_ro("is_headless",
            [](MTL::Device* self) {
                return self->isHeadless();
            },
            "True if this device has no display attached.\n\n"
            "Headless GPUs can be used for compute but not display output.")

        .def_prop_ro("is_removable",
            [](MTL::Device* self) {
                return self->isRemovable();
            },
            "True if this is an external/removable GPU (eGPU).\n\n"
            "External GPUs may be disconnected during operation.")

        .def_prop_ro("has_unified_memory",
            [](MTL::Device* self) {
                return self->hasUnifiedMemory();
            },
            "True if CPU and GPU share the same memory.\n\n"
            "Apple Silicon Macs have unified memory, enabling zero-copy buffer access.")

        .def_prop_ro("registry_id",
            [](MTL::Device* self) {
                return self->registryID();
            },
            "Unique identifier for this GPU in the IORegistry.\n\n"
            "Useful for persisting device selection across sessions.")

        .def_prop_ro("recommended_max_working_set_size",
            [](MTL::Device* self) {
                return self->recommendedMaxWorkingSetSize();
            },
            "Recommended maximum memory working set size in bytes.\n\n"
            "Exceeding this may cause performance degradation due to paging.")

        .def_prop_ro("current_allocated_size",
            [](MTL::Device* self) {
                return self->currentAllocatedSize();
            },
            "Total bytes of GPU memory currently allocated by this device.")

        .def_prop_ro("max_buffer_length",
            [](MTL::Device* self) {
                return self->maxBufferLength();
            },
            "Maximum buffer size in bytes that can be allocated.")

        // Phase 2: Texture methods
        .def("new_texture",
            [](MTL::Device* self, MTL::TextureDescriptor* descriptor) {
                AutoreleasePool pool;
                return owned(self->newTexture(descriptor));
            },
            "descriptor"_a,
            "Create a new texture")

        .def("new_sampler_state",
            [](MTL::Device* self, MTL::SamplerDescriptor* descriptor) {
                AutoreleasePool pool;
                return owned(self->newSamplerState(descriptor));
            },
            "descriptor"_a,
            "Create a new sampler state")

        .def("new_render_pipeline_state",
            [](MTL::Device* self, MTL::RenderPipelineDescriptor* descriptor) {
                AutoreleasePool pool;
                NS::Error* error = nullptr;
                MTL::RenderPipelineState* state;
                {
                    nb::gil_scoped_release release;
                    state = self->newRenderPipelineState(descriptor, &error);
                }
                auto result = owned(state);

                if (!result) {  // nil means failure; error alone may hold warnings
                    std::string error_msg = error ? ns_string_to_std(error->localizedDescription()) : "unknown error";
                    throw_pipeline_error("Failed to create render pipeline: " + error_msg);
                }

                return result;
            },
            "descriptor"_a,
            "Create a render pipeline state from a descriptor")

        // Phase 2 Advanced: Depth/stencil, heap, and fence methods
        .def("new_depth_stencil_state",
            [](MTL::Device* self, MTL::DepthStencilDescriptor* descriptor) {
                MTL::DepthStencilState* state;
                {
                    nb::gil_scoped_release release;
                    state = self->newDepthStencilState(descriptor);
                }
                return owned(state);
            },
            "descriptor"_a,
            "Create a depth/stencil state")

        .def("new_heap",
            [](MTL::Device* self, MTL::HeapDescriptor* descriptor) {
                AutoreleasePool pool;
                return owned(self->newHeap(descriptor));
            },
            "descriptor"_a,
            "Create a heap for resource suballocation")

        .def("new_fence",
            [](MTL::Device* self) {
                AutoreleasePool pool;
                return owned(self->newFence());
            },
            "Create a new fence for synchronization")

        // Phase 3: Event system
        .def("new_event",
            [](MTL::Device* self) {
                AutoreleasePool pool;
                return owned(self->newEvent());
            },
            "Create a new event")

        .def("new_shared_event",
            [](MTL::Device* self) {
                AutoreleasePool pool;
                return owned(self->newSharedEvent());
            },
            "Create a new shared event")

        // Phase 3: Argument encoder
        .def("new_argument_encoder",
            [](MTL::Device* self, NS::Array* arguments) {
                AutoreleasePool pool;
                return owned(self->newArgumentEncoder(arguments));
            },
            "arguments"_a,
            "Create an argument encoder from an array of argument descriptors")

        // Phase 3: Indirect command buffer
        .def("new_indirect_command_buffer",
            [](MTL::Device* self, MTL::IndirectCommandBufferDescriptor* descriptor, uint32_t max_count, uint64_t options) {
                AutoreleasePool pool;
                return owned(self->newIndirectCommandBuffer(descriptor, max_count, (MTL::ResourceOptions)options));
            },
            "descriptor"_a, "max_count"_a, "options"_a,
            "Create an indirect command buffer")

        // Phase 3: Binary archive
        .def("new_binary_archive",
            [](MTL::Device* self, MTL::BinaryArchiveDescriptor* descriptor) {
                AutoreleasePool pool;
                NS::Error* error = nullptr;
                MTL::BinaryArchive* archive;
                {
                    nb::gil_scoped_release release;
                    archive = self->newBinaryArchive(descriptor, &error);
                }
                auto result = owned(archive);
                if (!result) {  // nil means failure; error alone may hold warnings
                    std::string error_msg = error ? ns_string_to_std(error->localizedDescription()) : "unknown error";
                    throw_resource_error("Failed to create binary archive: " + error_msg);
                }
                return result;
            },
            "descriptor"_a,
            "Create a binary archive for pipeline caching");

    // Global function to create default device
    m.def("create_system_default_device",
        []() {
            AutoreleasePool pool;
            return owned(MTL::CreateSystemDefaultDevice());
        },
        "Create the default Metal device.\n\n"
        "Returns:\n"
        "    Device: The system's default Metal device.\n\n"
        "Note:\n"
        "    On most systems, this returns the primary GPU. Use copy_all_devices()\n"
        "    to enumerate all available GPUs.");

    // Global function to enumerate all devices (macOS only)
    m.def("copy_all_devices",
        []() {
            AutoreleasePool pool;
            nb::list devices;
            NS::Array* deviceArray = MTL::CopyAllDevices();
            if (deviceArray) {
                for (NS::UInteger i = 0; i < deviceArray->count(); i++) {
                    MTL::Device* device = static_cast<MTL::Device*>(deviceArray->object(i));
                    devices.append(nb::cast(retained(device)));
                }
                deviceArray->release();
            }
            return devices;
        },
        "Get a list of all available Metal devices.\n\n"
        "Returns:\n"
        "    list[Device]: List of all Metal-capable GPUs on the system.\n\n"
        "Note:\n"
        "    On macOS, this returns all discrete and integrated GPUs.\n"
        "    On iOS/iPadOS, this is equivalent to create_system_default_device().\n\n"
        "Example:\n"
        "    devices = pm.copy_all_devices()\n"
        "    for device in devices:\n"
        "        print(f'{device.name}: {device.is_low_power}')\n"
        "    \n"
        "    # Select a specific device\n"
        "    discrete_gpus = [d for d in devices if not d.is_low_power]\n"
        "    if discrete_gpus:\n"
        "        device = discrete_gpus[0]");
}

// ============================================================================
// Phase 1: MTL::CommandQueue
// ============================================================================

void wrap_command_queue(nb::module_& m) {
    nb::class_<MTL::CommandQueue>(m, "CommandQueue",
        "A queue for submitting command buffers to the GPU.\n\n"
        "Command queues serialize the execution of command buffers. Commands within\n"
        "a single buffer execute in order; commands in different buffers may execute\n"
        "concurrently or out of order.\n\n"
        "Thread Safety:\n"
        "    Command queues are thread-safe. Multiple threads can create command\n"
        "    buffers from the same queue concurrently. However, each command buffer\n"
        "    should only be used by one thread at a time.")
        .def("command_buffer",
            [](MTL::CommandQueue* self) {
                AutoreleasePool pool;
                return retained(self->commandBuffer());
            },
            "Create a new command buffer for encoding GPU commands.\n\n"
            "Returns:\n"
            "    CommandBuffer: An empty command buffer ready for encoding.\n\n"
            "Note:\n"
            "    Command buffers are single-use. Create a new one for each\n"
            "    submission to the GPU.")

        .def_prop_ro("device",
            [](MTL::CommandQueue* self) {
                AutoreleasePool pool;
                return retained(self->device());
            },
            "The device this queue was created from.")

        .def_prop_rw("label",
            [](MTL::CommandQueue* self) {
                AutoreleasePool pool;
                return ns_string_to_std(self->label());
            },
            [](MTL::CommandQueue* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(std_string_to_ns(label));
            },
            "Debug label for identification in Xcode GPU debugger.");
}

// ============================================================================
// Phase 1: MTL::CommandBuffer
// ============================================================================

void wrap_command_buffer(nb::module_& m) {
    nb::class_<MTL::CommandBuffer>(m, "CommandBuffer",
        "A container for GPU commands to be executed.\n\n"
        "Command buffers are single-use: create one, encode commands, commit it,\n"
        "and optionally wait for completion. Do not reuse command buffers.\n\n"
        "Typical workflow:\n"
        "    1. Create command buffer from queue\n"
        "    2. Create encoder (compute, render, or blit)\n"
        "    3. Encode commands\n"
        "    4. End encoding\n"
        "    5. Commit\n"
        "    6. Optionally wait_until_completed()\n\n"
        "Thread Safety:\n"
        "    Command buffers are NOT thread-safe. Only one thread should\n"
        "    encode commands into a buffer at a time.")
        .def("compute_command_encoder",
            [](MTL::CommandBuffer* self) {
                AutoreleasePool pool;
                return retained(self->computeCommandEncoder());
            },
            "Create an encoder for compute (GPGPU) commands.\n\n"
            "Returns:\n"
            "    ComputeCommandEncoder: Encoder for dispatching compute kernels.\n\n"
            "Note:\n"
            "    Call end_encoding() when done before creating another encoder\n"
            "    or committing the command buffer.")

        // Phase 2: Render command encoder
        .def("render_command_encoder",
            [](MTL::CommandBuffer* self, MTL::RenderPassDescriptor* descriptor) {
                AutoreleasePool pool;
                return retained(self->renderCommandEncoder(descriptor));
            },
            "descriptor"_a,
            "Create an encoder for rendering (graphics) commands.\n\n"
            "Args:\n"
            "    descriptor: Render pass configuration with attachments.\n\n"
            "Returns:\n"
            "    RenderCommandEncoder: Encoder for draw commands.")

        // Phase 2 Advanced: Blit command encoder
        .def("blit_command_encoder",
            [](MTL::CommandBuffer* self) {
                AutoreleasePool pool;
                return retained(self->blitCommandEncoder());
            },
            "Create an encoder for memory transfer (blit) commands.\n\n"
            "Returns:\n"
            "    BlitCommandEncoder: Encoder for copy and fill operations.")

        .def("commit",
            [](MTL::CommandBuffer* self) {
                self->commit();
            },
            "Submit the command buffer to the GPU for execution.\n\n"
            "After commit(), no more commands can be encoded. The buffer\n"
            "will be scheduled and executed by the GPU.")

        .def("wait_until_completed",
            [](MTL::CommandBuffer* self) {
                nb::gil_scoped_release release;
                self->waitUntilCompleted();
            },
            "Block until the GPU has finished executing all commands.\n\n"
            "Note:\n"
            "    Releases the GIL while waiting, allowing other Python\n"
            "    threads to run.")

        .def("wait_until_scheduled",
            [](MTL::CommandBuffer* self) {
                nb::gil_scoped_release release;
                self->waitUntilScheduled();
            },
            "Block until the command buffer has been scheduled.\n\n"
            "This returns earlier than wait_until_completed(). Use when\n"
            "you need to know the buffer is queued but don't need results yet.")

        .def_prop_ro("status",
            [](MTL::CommandBuffer* self) {
                return self->status();
            },
            "Current execution status (NotEnqueued, Committed, Completed, etc.).")

        .def_prop_rw("label",
            [](MTL::CommandBuffer* self) {
                AutoreleasePool pool;
                return ns_string_to_std(self->label());
            },
            [](MTL::CommandBuffer* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(std_string_to_ns(label));
            },
            "Debug label for identification in Xcode GPU debugger.");

    // CommandBufferStatus enum
    nb::enum_<MTL::CommandBufferStatus>(m, "CommandBufferStatus")
        .value("NotEnqueued", MTL::CommandBufferStatusNotEnqueued)
        .value("Enqueued", MTL::CommandBufferStatusEnqueued)
        .value("Committed", MTL::CommandBufferStatusCommitted)
        .value("Scheduled", MTL::CommandBufferStatusScheduled)
        .value("Completed", MTL::CommandBufferStatusCompleted)
        .value("Error", MTL::CommandBufferStatusError)
        .export_values();
}

// ============================================================================
// Phase 1: MTL::Buffer
// ============================================================================

void wrap_buffer(nb::module_& m) {
    nb::class_<MTL::Buffer>(m, "Buffer", nb::is_weak_referenceable(),
        "GPU memory buffer for storing data.\n\n"
        "Buffers hold data accessible by the GPU. Use ResourceStorageModeShared\n"
        "for CPU/GPU shared access (zero-copy with Apple Silicon).\n\n"
        "Zero-Copy Access:\n"
        "    data = np.frombuffer(buffer.contents(), dtype=np.float32)\n"
        "    data[:] = my_array  # Direct write to GPU memory\n\n"
        "Thread Safety:\n"
        "    Buffer contents can be accessed from any thread, but you must\n"
        "    ensure proper synchronization when both CPU and GPU access the\n"
        "    same buffer. Wait for GPU completion before reading results.")
        .def("contents",
            [](MTL::Buffer* self) {
                void* ptr = self->contents();
                size_t size = self->length();

                // Return as numpy-compatible buffer
                return nb::ndarray<nb::numpy, uint8_t>(
                    static_cast<uint8_t*>(ptr),
                    {size},
                    nb::handle()
                );
            },
            nb::rv_policy::reference_internal,
            "Get CPU-accessible view of buffer contents as numpy array.\n\n"
            "Returns:\n"
            "    numpy.ndarray: A uint8 view of the buffer memory.\n\n"
            "Example:\n"
            "    # Interpret as float32\n"
            "    floats = np.frombuffer(buffer.contents(), dtype=np.float32)\n\n"
            "Note:\n"
            "    Only available for Shared or Managed storage modes.\n"
            "    Returns a view - changes affect GPU memory directly.")

        .def("did_modify_range",
            [](MTL::Buffer* self, size_t offset, size_t length) {
                NS::Range range(offset, length);
                self->didModifyRange(range);
            },
            "offset"_a, "length"_a,
            "Notify Metal that the CPU modified a range (Managed mode only).\n\n"
            "Args:\n"
            "    offset: Start offset in bytes.\n"
            "    length: Number of bytes modified.\n\n"
            "Note:\n"
            "    Only needed for ResourceStorageModeManaged buffers.\n"
            "    Shared mode synchronizes automatically on Apple Silicon.")

        .def_prop_ro("length",
            [](MTL::Buffer* self) {
                return self->length();
            },
            "Buffer size in bytes.")

        .def_prop_ro("gpu_address",
            [](MTL::Buffer* self) {
                return self->gpuAddress();
            },
            "GPU virtual address for argument buffer encoding.")

        .def_prop_rw("label",
            [](MTL::Buffer* self) {
                AutoreleasePool pool;
                return ns_string_to_std(self->label());
            },
            [](MTL::Buffer* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(std_string_to_ns(label));
            },
            "Debug label for identification in Xcode GPU debugger.");
}

// ============================================================================
// Phase 1: MTL::Library and MTL::Function
// ============================================================================

void wrap_library(nb::module_& m) {
    nb::class_<MTL::Library>(m, "Library")
        .def("new_function",
            [](MTL::Library* self, const std::string& name) {
                AutoreleasePool pool;
                NS::String* func_name = std_string_to_ns(name);
                return owned(self->newFunction(func_name));
            },
            "name"_a,
            "Get a function by name from the library")

        .def_prop_rw("label",
            [](MTL::Library* self) {
                AutoreleasePool pool;
                return ns_string_to_std(self->label());
            },
            [](MTL::Library* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(std_string_to_ns(label));
            },
            "Debug label for this library");

    nb::class_<MTL::Function>(m, "Function")
        .def_prop_ro("name",
            [](MTL::Function* self) {
                AutoreleasePool pool;
                return ns_string_to_std(self->name());
            },
            "Function name")

        .def_prop_ro("function_type",
            [](MTL::Function* self) {
                return self->functionType();
            },
            "Function type (vertex, fragment, kernel)");

    nb::enum_<MTL::FunctionType>(m, "FunctionType")
        .value("Vertex", MTL::FunctionTypeVertex)
        .value("Fragment", MTL::FunctionTypeFragment)
        .value("Kernel", MTL::FunctionTypeKernel)
        .export_values();
}

// ============================================================================
// Phase 1: MTL::ComputePipelineState
// ============================================================================

void wrap_compute_pipeline(nb::module_& m) {
    nb::class_<MTL::ComputePipelineState>(m, "ComputePipelineState")
        .def_prop_ro("max_total_threads_per_threadgroup",
            [](MTL::ComputePipelineState* self) {
                return self->maxTotalThreadsPerThreadgroup();
            },
            "Maximum number of threads per threadgroup")

        .def_prop_ro("thread_execution_width",
            [](MTL::ComputePipelineState* self) {
                return self->threadExecutionWidth();
            },
            "Thread execution width (SIMD width)");
}

// ============================================================================
// Phase 1: MTL::ComputeCommandEncoder
// ============================================================================

void wrap_compute_encoder(nb::module_& m) {
    nb::class_<MTL::ComputeCommandEncoder>(m, "ComputeCommandEncoder",
        "Encoder for compute (GPGPU) commands.\n\n"
        "Use this encoder to dispatch compute kernels. Typical workflow:\n"
        "    1. set_compute_pipeline_state()\n"
        "    2. set_buffer() for each buffer argument\n"
        "    3. dispatch_threadgroups() or dispatch_threads()\n"
        "    4. end_encoding()\n\n"
        "Thread Safety:\n"
        "    Encoders are NOT thread-safe. Only one thread should encode\n"
        "    commands at a time. Create separate command buffers for\n"
        "    concurrent encoding from multiple threads.")
        .def("set_compute_pipeline_state",
            [](MTL::ComputeCommandEncoder* self, MTL::ComputePipelineState* state) {
                self->setComputePipelineState(state);
            },
            "state"_a,
            "Set the compute pipeline (kernel) to execute.\n\n"
            "Args:\n"
            "    state: A ComputePipelineState from device.new_compute_pipeline_state().")

        .def("set_buffer",
            [](MTL::ComputeCommandEncoder* self, MTL::Buffer* buffer, size_t offset, uint32_t index) {
                validate_buffer_index(index, "ComputeCommandEncoder.set_buffer");
                self->setBuffer(buffer, offset, index);
            },
            "buffer"_a, "offset"_a, "index"_a,
            "Bind a buffer to a kernel argument slot.\n\n"
            "Args:\n"
            "    buffer: The buffer to bind.\n"
            "    offset: Byte offset into the buffer.\n"
            "    index: Argument index (0-31), matching [[buffer(N)]] in shader.\n\n"
            "Raises:\n"
            "    ValidationError: If index > 31.")

        .def("set_bytes",
            [](MTL::ComputeCommandEncoder* self, nb::bytes data, uint32_t index) {
                validate_buffer_index(index, "ComputeCommandEncoder.set_bytes");
                self->setBytes(data.c_str(), data.size(), index);
            },
            "data"_a, "index"_a,
            "Set small inline constant data (up to 4KB).\n\n"
            "Args:\n"
            "    data: Bytes to copy inline.\n"
            "    index: Argument index (0-31).\n\n"
            "Note:\n"
            "    Use for small constants. For larger data, use set_buffer().")

        .def("set_texture",
            [](MTL::ComputeCommandEncoder* self, MTL::Texture* texture, uint32_t index) {
                validate_texture_index(index, "ComputeCommandEncoder.set_texture");
                self->setTexture(texture, index);
            },
            "texture"_a, "index"_a,
            "Bind a texture to a kernel argument slot.\n\n"
            "Args:\n"
            "    texture: The texture to bind.\n"
            "    index: Argument index (0-31), matching [[texture(N)]] in shader.")

        .def("set_sampler_state",
            [](MTL::ComputeCommandEncoder* self, MTL::SamplerState* sampler, uint32_t index) {
                validate_sampler_index(index, "ComputeCommandEncoder.set_sampler_state");
                self->setSamplerState(sampler, index);
            },
            "sampler"_a, "index"_a,
            "Bind a sampler state for texture filtering.\n\n"
            "Args:\n"
            "    sampler: The sampler state.\n"
            "    index: Argument index (0-16), matching [[sampler(N)]] in shader.")

        .def("dispatch_threadgroups",
            [](MTL::ComputeCommandEncoder* self,
               uint32_t threadgroups_x, uint32_t threadgroups_y, uint32_t threadgroups_z,
               uint32_t threads_x, uint32_t threads_y, uint32_t threads_z) {
                if (threadgroups_x == 0 || threadgroups_y == 0 || threadgroups_z == 0) {
                    throw_validation_error("Threadgroup grid dimensions must be greater than 0");
                }
                if (threads_x == 0 || threads_y == 0 || threads_z == 0) {
                    throw_validation_error("Threads per threadgroup dimensions must be greater than 0");
                }
                MTL::Size threadgroups(threadgroups_x, threadgroups_y, threadgroups_z);
                MTL::Size threads_per_group(threads_x, threads_y, threads_z);
                self->dispatchThreadgroups(threadgroups, threads_per_group);
            },
            "threadgroups_x"_a, "threadgroups_y"_a, "threadgroups_z"_a,
            "threads_x"_a, "threads_y"_a, "threads_z"_a,
            "Dispatch compute kernel with explicit threadgroup grid.\n\n"
            "Args:\n"
            "    threadgroups_x/y/z: Number of threadgroups in each dimension.\n"
            "    threads_x/y/z: Threads per threadgroup in each dimension.\n\n"
            "Example:\n"
            "    # Process 1024 elements with 256 threads per group\n"
            "    encoder.dispatch_threadgroups(4, 1, 1, 256, 1, 1)\n\n"
            "Raises:\n"
            "    ValidationError: If any dimension is 0.")

        .def("dispatch_threads",
            [](MTL::ComputeCommandEncoder* self,
               uint32_t threads_x, uint32_t threads_y, uint32_t threads_z,
               uint32_t threads_per_group_x, uint32_t threads_per_group_y, uint32_t threads_per_group_z) {
                if (threads_x == 0 || threads_y == 0 || threads_z == 0) {
                    throw_validation_error("Thread grid dimensions must be greater than 0");
                }
                if (threads_per_group_x == 0 || threads_per_group_y == 0 || threads_per_group_z == 0) {
                    throw_validation_error("Threads per threadgroup dimensions must be greater than 0");
                }
                MTL::Size threads(threads_x, threads_y, threads_z);
                MTL::Size threads_per_group(threads_per_group_x, threads_per_group_y, threads_per_group_z);
                self->dispatchThreads(threads, threads_per_group);
            },
            "threads_x"_a, "threads_y"_a, "threads_z"_a,
            "threads_per_group_x"_a, "threads_per_group_y"_a, "threads_per_group_z"_a,
            "Dispatch compute kernel with total thread count (non-uniform).\n\n"
            "Metal automatically calculates threadgroup count. Use for arrays\n"
            "that don't divide evenly by threadgroup size.\n\n"
            "Args:\n"
            "    threads_x/y/z: Total threads to execute.\n"
            "    threads_per_group_x/y/z: Threads per threadgroup.\n\n"
            "Raises:\n"
            "    ValidationError: If any dimension is 0.")

        .def("end_encoding",
            [](MTL::ComputeCommandEncoder* self) {
                self->endEncoding();
            },
            "Finish encoding and release the encoder.\n\n"
            "Must be called before creating another encoder or committing\n"
            "the command buffer.");
}

// ============================================================================
// Phase 2: Graphics Enumerations
// ============================================================================

void wrap_graphics_enums(nb::module_& m) {
    // PixelFormat (subset of common formats)
    nb::enum_<MTL::PixelFormat>(m, "PixelFormat")
        .value("Invalid", MTL::PixelFormatInvalid)
        .value("RGBA8Unorm", MTL::PixelFormatRGBA8Unorm)
        .value("RGBA8Unorm_sRGB", MTL::PixelFormatRGBA8Unorm_sRGB)
        .value("BGRA8Unorm", MTL::PixelFormatBGRA8Unorm)
        .value("BGRA8Unorm_sRGB", MTL::PixelFormatBGRA8Unorm_sRGB)
        .value("Depth32Float", MTL::PixelFormatDepth32Float)
        .value("Stencil8", MTL::PixelFormatStencil8)
        .value("Depth24Unorm_Stencil8", MTL::PixelFormatDepth24Unorm_Stencil8)
        .value("Depth32Float_Stencil8", MTL::PixelFormatDepth32Float_Stencil8)
        .value("R32Float", MTL::PixelFormatR32Float)
        .value("RG32Float", MTL::PixelFormatRG32Float)
        .value("RGBA32Float", MTL::PixelFormatRGBA32Float)
        .value("R16Float", MTL::PixelFormatR16Float)
        .value("RG16Float", MTL::PixelFormatRG16Float)
        .value("RGBA16Float", MTL::PixelFormatRGBA16Float)
        .export_values();

    // PrimitiveType
    nb::enum_<MTL::PrimitiveType>(m, "PrimitiveType")
        .value("Point", MTL::PrimitiveTypePoint)
        .value("Line", MTL::PrimitiveTypeLine)
        .value("LineStrip", MTL::PrimitiveTypeLineStrip)
        .value("Triangle", MTL::PrimitiveTypeTriangle)
        .value("TriangleStrip", MTL::PrimitiveTypeTriangleStrip)
        .export_values();

    // IndexType
    nb::enum_<MTL::IndexType>(m, "IndexType")
        .value("UInt16", MTL::IndexTypeUInt16)
        .value("UInt32", MTL::IndexTypeUInt32)
        .export_values();

    // VertexFormat
    nb::enum_<MTL::VertexFormat>(m, "VertexFormat")
        .value("Float", MTL::VertexFormatFloat)
        .value("Float2", MTL::VertexFormatFloat2)
        .value("Float3", MTL::VertexFormatFloat3)
        .value("Float4", MTL::VertexFormatFloat4)
        .value("Int", MTL::VertexFormatInt)
        .value("Int2", MTL::VertexFormatInt2)
        .value("Int3", MTL::VertexFormatInt3)
        .value("Int4", MTL::VertexFormatInt4)
        .value("UInt", MTL::VertexFormatUInt)
        .value("UInt2", MTL::VertexFormatUInt2)
        .value("UInt3", MTL::VertexFormatUInt3)
        .value("UInt4", MTL::VertexFormatUInt4)
        .export_values();

    // VertexStepFunction
    nb::enum_<MTL::VertexStepFunction>(m, "VertexStepFunction")
        .value("PerVertex", MTL::VertexStepFunctionPerVertex)
        .value("PerInstance", MTL::VertexStepFunctionPerInstance)
        .export_values();

    // CullMode
    nb::enum_<MTL::CullMode>(m, "CullMode")
        .value("None", MTL::CullModeNone)
        .value("Front", MTL::CullModeFront)
        .value("Back", MTL::CullModeBack)
        .export_values();

    // Winding
    nb::enum_<MTL::Winding>(m, "Winding")
        .value("Clockwise", MTL::WindingClockwise)
        .value("CounterClockwise", MTL::WindingCounterClockwise)
        .export_values();

    // TextureType
    nb::enum_<MTL::TextureType>(m, "TextureType")
        .value("Type1D", MTL::TextureType1D)
        .value("Type2D", MTL::TextureType2D)
        .value("Type3D", MTL::TextureType3D)
        .value("TypeCube", MTL::TextureTypeCube)
        .value("Type2DArray", MTL::TextureType2DArray)
        .export_values();

    // SamplerMinMagFilter
    nb::enum_<MTL::SamplerMinMagFilter>(m, "SamplerMinMagFilter")
        .value("Nearest", MTL::SamplerMinMagFilterNearest)
        .value("Linear", MTL::SamplerMinMagFilterLinear)
        .export_values();

    // SamplerMipFilter
    nb::enum_<MTL::SamplerMipFilter>(m, "SamplerMipFilter")
        .value("NotMipmapped", MTL::SamplerMipFilterNotMipmapped)
        .value("Nearest", MTL::SamplerMipFilterNearest)
        .value("Linear", MTL::SamplerMipFilterLinear)
        .export_values();

    // SamplerAddressMode
    nb::enum_<MTL::SamplerAddressMode>(m, "SamplerAddressMode")
        .value("ClampToEdge", MTL::SamplerAddressModeClampToEdge)
        .value("MirrorClampToEdge", MTL::SamplerAddressModeMirrorClampToEdge)
        .value("Repeat", MTL::SamplerAddressModeRepeat)
        .value("MirrorRepeat", MTL::SamplerAddressModeMirrorRepeat)
        .value("ClampToZero", MTL::SamplerAddressModeClampToZero)
        .export_values();

    // CompareFunction
    nb::enum_<MTL::CompareFunction>(m, "CompareFunction")
        .value("Never", MTL::CompareFunctionNever)
        .value("Less", MTL::CompareFunctionLess)
        .value("Equal", MTL::CompareFunctionEqual)
        .value("LessEqual", MTL::CompareFunctionLessEqual)
        .value("Greater", MTL::CompareFunctionGreater)
        .value("NotEqual", MTL::CompareFunctionNotEqual)
        .value("GreaterEqual", MTL::CompareFunctionGreaterEqual)
        .value("Always", MTL::CompareFunctionAlways)
        .export_values();

    // BlendFactor
    nb::enum_<MTL::BlendFactor>(m, "BlendFactor")
        .value("Zero", MTL::BlendFactorZero)
        .value("One", MTL::BlendFactorOne)
        .value("SourceColor", MTL::BlendFactorSourceColor)
        .value("OneMinusSourceColor", MTL::BlendFactorOneMinusSourceColor)
        .value("SourceAlpha", MTL::BlendFactorSourceAlpha)
        .value("OneMinusSourceAlpha", MTL::BlendFactorOneMinusSourceAlpha)
        .value("DestinationColor", MTL::BlendFactorDestinationColor)
        .value("OneMinusDestinationColor", MTL::BlendFactorOneMinusDestinationColor)
        .value("DestinationAlpha", MTL::BlendFactorDestinationAlpha)
        .value("OneMinusDestinationAlpha", MTL::BlendFactorOneMinusDestinationAlpha)
        .export_values();

    // BlendOperation
    nb::enum_<MTL::BlendOperation>(m, "BlendOperation")
        .value("Add", MTL::BlendOperationAdd)
        .value("Subtract", MTL::BlendOperationSubtract)
        .value("ReverseSubtract", MTL::BlendOperationReverseSubtract)
        .value("Min", MTL::BlendOperationMin)
        .value("Max", MTL::BlendOperationMax)
        .export_values();

    // ColorWriteMask
    m.attr("ColorWriteMaskNone") = static_cast<uint64_t>(MTL::ColorWriteMaskNone);
    m.attr("ColorWriteMaskRed") = static_cast<uint64_t>(MTL::ColorWriteMaskRed);
    m.attr("ColorWriteMaskGreen") = static_cast<uint64_t>(MTL::ColorWriteMaskGreen);
    m.attr("ColorWriteMaskBlue") = static_cast<uint64_t>(MTL::ColorWriteMaskBlue);
    m.attr("ColorWriteMaskAlpha") = static_cast<uint64_t>(MTL::ColorWriteMaskAlpha);
    m.attr("ColorWriteMaskAll") = static_cast<uint64_t>(MTL::ColorWriteMaskAll);

    // StencilOperation
    nb::enum_<MTL::StencilOperation>(m, "StencilOperation")
        .value("Keep", MTL::StencilOperationKeep)
        .value("Zero", MTL::StencilOperationZero)
        .value("Replace", MTL::StencilOperationReplace)
        .value("IncrementClamp", MTL::StencilOperationIncrementClamp)
        .value("DecrementClamp", MTL::StencilOperationDecrementClamp)
        .value("Invert", MTL::StencilOperationInvert)
        .value("IncrementWrap", MTL::StencilOperationIncrementWrap)
        .value("DecrementWrap", MTL::StencilOperationDecrementWrap)
        .export_values();

    // Utility structures for blit operations
    nb::class_<MTL::Origin>(m, "Origin", "3D origin for texture regions")
        .def(nb::init<uint32_t, uint32_t, uint32_t>(), "x"_a = 0, "y"_a = 0, "z"_a = 0)
        .def_rw("x", &MTL::Origin::x)
        .def_rw("y", &MTL::Origin::y)
        .def_rw("z", &MTL::Origin::z);

    nb::class_<MTL::Size>(m, "Size", "3D size for texture regions")
        .def(nb::init<uint32_t, uint32_t, uint32_t>(), "width"_a, "height"_a = 1, "depth"_a = 1)
        .def_rw("width", &MTL::Size::width)
        .def_rw("height", &MTL::Size::height)
        .def_rw("depth", &MTL::Size::depth);

    nb::class_<NS::Range>(m, "Range", "Range for buffer operations")
        .def(nb::init<uint64_t, uint64_t>(), "location"_a, "length"_a)
        .def_rw("location", &NS::Range::location)
        .def_rw("length", &NS::Range::length);

    // Phase 3: DataType enum
    nb::enum_<MTL::DataType>(m, "DataType")
        .value("None", MTL::DataTypeNone)
        .value("Struct", MTL::DataTypeStruct)
        .value("Array", MTL::DataTypeArray)
        .value("Float", MTL::DataTypeFloat)
        .value("Float2", MTL::DataTypeFloat2)
        .value("Float3", MTL::DataTypeFloat3)
        .value("Float4", MTL::DataTypeFloat4)
        .value("Int", MTL::DataTypeInt)
        .value("Int2", MTL::DataTypeInt2)
        .value("Int3", MTL::DataTypeInt3)
        .value("Int4", MTL::DataTypeInt4)
        .value("UInt", MTL::DataTypeUInt)
        .value("UInt2", MTL::DataTypeUInt2)
        .value("UInt3", MTL::DataTypeUInt3)
        .value("UInt4", MTL::DataTypeUInt4)
        .value("Texture", MTL::DataTypeTexture)
        .value("Sampler", MTL::DataTypeSampler)
        .export_values();

    // Phase 3: BindingAccess enum
    nb::enum_<MTL::BindingAccess>(m, "BindingAccess")
        .value("ReadOnly", MTL::BindingAccessReadOnly)
        .value("ReadWrite", MTL::BindingAccessReadWrite)
        .value("WriteOnly", MTL::BindingAccessWriteOnly)
        .export_values();

    // Phase 3: IndirectCommandType enum (bitmask)
    m.attr("IndirectCommandTypeDraw") = static_cast<uint64_t>(MTL::IndirectCommandTypeDraw);
    m.attr("IndirectCommandTypeDrawIndexed") = static_cast<uint64_t>(MTL::IndirectCommandTypeDrawIndexed);
    m.attr("IndirectCommandTypeDrawPatches") = static_cast<uint64_t>(MTL::IndirectCommandTypeDrawPatches);
    m.attr("IndirectCommandTypeDrawIndexedPatches") = static_cast<uint64_t>(MTL::IndirectCommandTypeDrawIndexedPatches);
}

// ============================================================================
// Phase 2: MTL::Texture and MTL::TextureDescriptor
// ============================================================================

void wrap_texture(nb::module_& m) {
    nb::class_<MTL::TextureDescriptor>(m, "TextureDescriptor")
        .def_static("texture2d_descriptor",
            [](MTL::PixelFormat format, uint32_t width, uint32_t height, bool mipmapped) {
                AutoreleasePool pool;
                return retained(MTL::TextureDescriptor::texture2DDescriptor(format, width, height, mipmapped));
            },
            "format"_a, "width"_a, "height"_a, "mipmapped"_a,
            "Create a 2D texture descriptor")

        .def_prop_rw("texture_type",
            [](MTL::TextureDescriptor* self) { return self->textureType(); },
            [](MTL::TextureDescriptor* self, MTL::TextureType type) { self->setTextureType(type); })

        .def_prop_rw("pixel_format",
            [](MTL::TextureDescriptor* self) { return self->pixelFormat(); },
            [](MTL::TextureDescriptor* self, MTL::PixelFormat format) { self->setPixelFormat(format); })

        .def_prop_rw("width",
            [](MTL::TextureDescriptor* self) { return self->width(); },
            [](MTL::TextureDescriptor* self, uint32_t w) { self->setWidth(w); })

        .def_prop_rw("height",
            [](MTL::TextureDescriptor* self) { return self->height(); },
            [](MTL::TextureDescriptor* self, uint32_t h) { self->setHeight(h); })

        .def_prop_rw("depth",
            [](MTL::TextureDescriptor* self) { return self->depth(); },
            [](MTL::TextureDescriptor* self, uint32_t d) { self->setDepth(d); })

        .def_prop_rw("mipmap_level_count",
            [](MTL::TextureDescriptor* self) { return self->mipmapLevelCount(); },
            [](MTL::TextureDescriptor* self, uint32_t count) { self->setMipmapLevelCount(count); })

        .def_prop_rw("sample_count",
            [](MTL::TextureDescriptor* self) { return self->sampleCount(); },
            [](MTL::TextureDescriptor* self, uint32_t count) { self->setSampleCount(count); })

        .def_prop_rw("storage_mode",
            [](MTL::TextureDescriptor* self) { return self->storageMode(); },
            [](MTL::TextureDescriptor* self, MTL::StorageMode mode) { self->setStorageMode(mode); });

    nb::class_<MTL::Texture>(m, "Texture")
        .def_prop_ro("texture_type",
            [](MTL::Texture* self) { return self->textureType(); })

        .def_prop_ro("pixel_format",
            [](MTL::Texture* self) { return self->pixelFormat(); })

        .def_prop_ro("width",
            [](MTL::Texture* self) { return self->width(); })

        .def_prop_ro("height",
            [](MTL::Texture* self) { return self->height(); })

        .def_prop_ro("depth",
            [](MTL::Texture* self) { return self->depth(); })

        .def_prop_ro("mipmap_level_count",
            [](MTL::Texture* self) { return self->mipmapLevelCount(); })

        .def_prop_ro("sample_count",
            [](MTL::Texture* self) { return self->sampleCount(); })

        .def_prop_ro("array_length",
            [](MTL::Texture* self) { return self->arrayLength(); })

        .def("replace_region",
            [](MTL::Texture* self, nb::bytes data, uint32_t bytes_per_row,
               uint32_t x, uint32_t y, uint32_t width, uint32_t height, uint32_t level) {
                MTL::Region region(x, y, width, height);
                self->replaceRegion(region, level, data.c_str(), bytes_per_row);
            },
            "data"_a, "bytes_per_row"_a, "x"_a, "y"_a, "width"_a, "height"_a, "level"_a = 0,
            "Upload data to a region of the texture")

        .def_prop_rw("label",
            [](MTL::Texture* self) { AutoreleasePool pool; return ns_string_to_std(self->label()); },
            [](MTL::Texture* self, const std::string& label) { AutoreleasePool pool; self->setLabel(std_string_to_ns(label)); });
}

// ============================================================================
// Phase 2: MTL::SamplerState and MTL::SamplerDescriptor
// ============================================================================

void wrap_sampler(nb::module_& m) {
    nb::class_<MTL::SamplerDescriptor>(m, "SamplerDescriptor")
        .def_static("sampler_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::SamplerDescriptor::alloc()->init()); },
            "Create a new sampler descriptor")

        .def_prop_rw("min_filter",
            [](MTL::SamplerDescriptor* self) { return self->minFilter(); },
            [](MTL::SamplerDescriptor* self, MTL::SamplerMinMagFilter filter) { self->setMinFilter(filter); })

        .def_prop_rw("mag_filter",
            [](MTL::SamplerDescriptor* self) { return self->magFilter(); },
            [](MTL::SamplerDescriptor* self, MTL::SamplerMinMagFilter filter) { self->setMagFilter(filter); })

        .def_prop_rw("mip_filter",
            [](MTL::SamplerDescriptor* self) { return self->mipFilter(); },
            [](MTL::SamplerDescriptor* self, MTL::SamplerMipFilter filter) { self->setMipFilter(filter); })

        .def_prop_rw("s_address_mode",
            [](MTL::SamplerDescriptor* self) { return self->sAddressMode(); },
            [](MTL::SamplerDescriptor* self, MTL::SamplerAddressMode mode) { self->setSAddressMode(mode); })

        .def_prop_rw("t_address_mode",
            [](MTL::SamplerDescriptor* self) { return self->tAddressMode(); },
            [](MTL::SamplerDescriptor* self, MTL::SamplerAddressMode mode) { self->setTAddressMode(mode); })

        .def_prop_rw("r_address_mode",
            [](MTL::SamplerDescriptor* self) { return self->rAddressMode(); },
            [](MTL::SamplerDescriptor* self, MTL::SamplerAddressMode mode) { self->setRAddressMode(mode); })

        .def_prop_rw("max_anisotropy",
            [](MTL::SamplerDescriptor* self) { return self->maxAnisotropy(); },
            [](MTL::SamplerDescriptor* self, uint32_t max) { self->setMaxAnisotropy(max); });

    nb::class_<MTL::SamplerState>(m, "SamplerState")
        .def_prop_ro("label",
            [](MTL::SamplerState* self) { AutoreleasePool pool; return ns_string_to_std(self->label()); });
}

// ============================================================================
// Phase 2: MTL::RenderPipelineDescriptor and MTL::RenderPipelineState
// ============================================================================

void wrap_render_pipeline(nb::module_& m) {
    // RenderPipelineColorAttachmentDescriptor
    nb::class_<MTL::RenderPipelineColorAttachmentDescriptor>(m, "RenderPipelineColorAttachmentDescriptor")
        .def_prop_rw("pixel_format",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->pixelFormat(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::PixelFormat format) {
                self->setPixelFormat(format);
            })

        .def_prop_rw("blending_enabled",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->isBlendingEnabled(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, bool enabled) {
                self->setBlendingEnabled(enabled);
            })

        .def_prop_rw("source_rgb_blend_factor",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->sourceRGBBlendFactor(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::BlendFactor factor) {
                self->setSourceRGBBlendFactor(factor);
            })

        .def_prop_rw("destination_rgb_blend_factor",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->destinationRGBBlendFactor(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::BlendFactor factor) {
                self->setDestinationRGBBlendFactor(factor);
            })

        .def_prop_rw("rgb_blend_operation",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->rgbBlendOperation(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::BlendOperation op) {
                self->setRgbBlendOperation(op);
            })

        .def_prop_rw("source_alpha_blend_factor",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->sourceAlphaBlendFactor(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::BlendFactor factor) {
                self->setSourceAlphaBlendFactor(factor);
            })

        .def_prop_rw("destination_alpha_blend_factor",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->destinationAlphaBlendFactor(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::BlendFactor factor) {
                self->setDestinationAlphaBlendFactor(factor);
            })

        .def_prop_rw("alpha_blend_operation",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->alphaBlendOperation(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::BlendOperation op) {
                self->setAlphaBlendOperation(op);
            })

        .def_prop_rw("write_mask",
            [](MTL::RenderPipelineColorAttachmentDescriptor* self) { return self->writeMask(); },
            [](MTL::RenderPipelineColorAttachmentDescriptor* self, MTL::ColorWriteMask mask) {
                self->setWriteMask(mask);
            });

    // RenderPipelineDescriptor
    nb::class_<MTL::RenderPipelineDescriptor>(m, "RenderPipelineDescriptor")
        .def_static("render_pipeline_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::RenderPipelineDescriptor::alloc()->init()); },
            "Create a new render pipeline descriptor")

        .def_prop_rw("vertex_function",
            [](MTL::RenderPipelineDescriptor* self) { AutoreleasePool pool; return retained(self->vertexFunction()); },
            [](MTL::RenderPipelineDescriptor* self, MTL::Function* func) {
                self->setVertexFunction(func);
            })

        .def_prop_rw("fragment_function",
            [](MTL::RenderPipelineDescriptor* self) { AutoreleasePool pool; return retained(self->fragmentFunction()); },
            [](MTL::RenderPipelineDescriptor* self, MTL::Function* func) {
                self->setFragmentFunction(func);
            })

        .def("color_attachment",
            [](MTL::RenderPipelineDescriptor* self, uint32_t index) {
                AutoreleasePool pool;
                return retained(self->colorAttachments()->object(index));
            },
            "index"_a,
            "Get color attachment descriptor at index")

        .def_prop_rw("depth_attachment_pixel_format",
            [](MTL::RenderPipelineDescriptor* self) { return self->depthAttachmentPixelFormat(); },
            [](MTL::RenderPipelineDescriptor* self, MTL::PixelFormat format) {
                self->setDepthAttachmentPixelFormat(format);
            })

        .def_prop_rw("stencil_attachment_pixel_format",
            [](MTL::RenderPipelineDescriptor* self) { return self->stencilAttachmentPixelFormat(); },
            [](MTL::RenderPipelineDescriptor* self, MTL::PixelFormat format) {
                self->setStencilAttachmentPixelFormat(format);
            })

        .def_prop_rw("label",
            [](MTL::RenderPipelineDescriptor* self) { AutoreleasePool pool; return ns_string_to_std(self->label()); },
            [](MTL::RenderPipelineDescriptor* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(std_string_to_ns(label));
            })

        .def_prop_rw("vertex_descriptor",
            [](MTL::RenderPipelineDescriptor* self) { AutoreleasePool pool; return retained(self->vertexDescriptor()); },
            [](MTL::RenderPipelineDescriptor* self, MTL::VertexDescriptor* desc) {
                self->setVertexDescriptor(desc);
            },
            "The vertex descriptor");

    // RenderPipelineState
    nb::class_<MTL::RenderPipelineState>(m, "RenderPipelineState")
        .def_prop_ro("label",
            [](MTL::RenderPipelineState* self) { AutoreleasePool pool; return ns_string_to_std(self->label()); });
}

// ============================================================================
// Phase 2: MTL::RenderPassDescriptor and Attachments
// ============================================================================

void wrap_render_pass(nb::module_& m) {
    // ClearColor structure
    nb::class_<MTL::ClearColor>(m, "ClearColor")
        .def(nb::init<double, double, double, double>(),
            "red"_a, "green"_a, "blue"_a, "alpha"_a,
            "Create a clear color")
        .def_rw("red", &MTL::ClearColor::red)
        .def_rw("green", &MTL::ClearColor::green)
        .def_rw("blue", &MTL::ClearColor::blue)
        .def_rw("alpha", &MTL::ClearColor::alpha);

    // RenderPassAttachmentDescriptor
    nb::class_<MTL::RenderPassAttachmentDescriptor>(m, "RenderPassAttachmentDescriptor")
        .def_prop_rw("texture",
            [](MTL::RenderPassAttachmentDescriptor* self) { AutoreleasePool pool; return retained(self->texture()); },
            [](MTL::RenderPassAttachmentDescriptor* self, MTL::Texture* tex) {
                self->setTexture(tex);
            })

        .def_prop_rw("load_action",
            [](MTL::RenderPassAttachmentDescriptor* self) { return self->loadAction(); },
            [](MTL::RenderPassAttachmentDescriptor* self, MTL::LoadAction action) {
                self->setLoadAction(action);
            })

        .def_prop_rw("store_action",
            [](MTL::RenderPassAttachmentDescriptor* self) { return self->storeAction(); },
            [](MTL::RenderPassAttachmentDescriptor* self, MTL::StoreAction action) {
                self->setStoreAction(action);
            });

    // RenderPassColorAttachmentDescriptor
    nb::class_<MTL::RenderPassColorAttachmentDescriptor, MTL::RenderPassAttachmentDescriptor>(
        m, "RenderPassColorAttachmentDescriptor")
        .def_prop_rw("clear_color",
            [](MTL::RenderPassColorAttachmentDescriptor* self) { return self->clearColor(); },
            [](MTL::RenderPassColorAttachmentDescriptor* self, const MTL::ClearColor& color) {
                self->setClearColor(color);
            });

    // RenderPassDepthAttachmentDescriptor
    nb::class_<MTL::RenderPassDepthAttachmentDescriptor, MTL::RenderPassAttachmentDescriptor>(
        m, "RenderPassDepthAttachmentDescriptor")
        .def_prop_rw("clear_depth",
            [](MTL::RenderPassDepthAttachmentDescriptor* self) { return self->clearDepth(); },
            [](MTL::RenderPassDepthAttachmentDescriptor* self, double depth) {
                self->setClearDepth(depth);
            });

    // RenderPassDescriptor
    nb::class_<MTL::RenderPassDescriptor>(m, "RenderPassDescriptor")
        .def_static("render_pass_descriptor",
            []() { AutoreleasePool pool; return retained(MTL::RenderPassDescriptor::renderPassDescriptor()); },
            "Create a new render pass descriptor")

        .def("color_attachment",
            [](MTL::RenderPassDescriptor* self, uint32_t index) {
                AutoreleasePool pool;
                return retained(self->colorAttachments()->object(index));
            },
            "index"_a,
            "Get color attachment at index")

        .def_prop_ro("depth_attachment",
            [](MTL::RenderPassDescriptor* self) { AutoreleasePool pool; return retained(self->depthAttachment()); })

        .def_prop_ro("stencil_attachment",
            [](MTL::RenderPassDescriptor* self) { AutoreleasePool pool; return retained(self->stencilAttachment()); });
}

// ============================================================================
// Phase 2: MTL::VertexDescriptor and related classes
// ============================================================================

void wrap_vertex_descriptor(nb::module_& m) {
    // VertexAttributeDescriptor
    nb::class_<MTL::VertexAttributeDescriptor>(m, "VertexAttributeDescriptor")
        .def_prop_rw("format",
            [](MTL::VertexAttributeDescriptor* self) { return self->format(); },
            [](MTL::VertexAttributeDescriptor* self, MTL::VertexFormat format) {
                self->setFormat(format);
            })

        .def_prop_rw("offset",
            [](MTL::VertexAttributeDescriptor* self) { return self->offset(); },
            [](MTL::VertexAttributeDescriptor* self, uint32_t offset) {
                self->setOffset(offset);
            })

        .def_prop_rw("buffer_index",
            [](MTL::VertexAttributeDescriptor* self) { return self->bufferIndex(); },
            [](MTL::VertexAttributeDescriptor* self, uint32_t index) {
                self->setBufferIndex(index);
            });

    // VertexBufferLayoutDescriptor
    nb::class_<MTL::VertexBufferLayoutDescriptor>(m, "VertexBufferLayoutDescriptor")
        .def_prop_rw("stride",
            [](MTL::VertexBufferLayoutDescriptor* self) { return self->stride(); },
            [](MTL::VertexBufferLayoutDescriptor* self, uint32_t stride) {
                self->setStride(stride);
            })

        .def_prop_rw("step_function",
            [](MTL::VertexBufferLayoutDescriptor* self) { return self->stepFunction(); },
            [](MTL::VertexBufferLayoutDescriptor* self, MTL::VertexStepFunction func) {
                self->setStepFunction(func);
            })

        .def_prop_rw("step_rate",
            [](MTL::VertexBufferLayoutDescriptor* self) { return self->stepRate(); },
            [](MTL::VertexBufferLayoutDescriptor* self, uint32_t rate) {
                self->setStepRate(rate);
            });

    // VertexDescriptor
    nb::class_<MTL::VertexDescriptor>(m, "VertexDescriptor")
        .def_static("vertex_descriptor",
            []() { AutoreleasePool pool; return retained(MTL::VertexDescriptor::vertexDescriptor()); },
            "Create a new vertex descriptor")

        .def("attribute",
            [](MTL::VertexDescriptor* self, uint32_t index) {
                AutoreleasePool pool;
                return retained(self->attributes()->object(index));
            },
            "index"_a,
            "Get vertex attribute descriptor at index")

        .def("layout",
            [](MTL::VertexDescriptor* self, uint32_t index) {
                AutoreleasePool pool;
                return retained(self->layouts()->object(index));
            },
            "index"_a,
            "Get vertex buffer layout descriptor at index")

        .def("reset",
            [](MTL::VertexDescriptor* self) {
                self->reset();
            },
            "Reset the vertex descriptor to default state");
}

// ============================================================================
// Phase 2: CA::MetalLayer and CA::MetalDrawable
// ============================================================================

void wrap_metal_layer(nb::module_& m) {
    // MetalDrawable
    nb::class_<CA::MetalDrawable>(m, "MetalDrawable")
        .def_prop_ro("texture",
            [](CA::MetalDrawable* self) { AutoreleasePool pool; return retained(self->texture()); },
            "The texture to render into")

        .def_prop_ro("layer",
            [](CA::MetalDrawable* self) { AutoreleasePool pool; return retained(self->layer()); },
            "The layer that owns this drawable")

        .def("present",
            [](CA::MetalDrawable* self) {
                self->present();
            },
            "Present the drawable to the screen");

    // MetalLayer
    nb::class_<CA::MetalLayer>(m, "MetalLayer")
        .def_static("layer",
            []() { AutoreleasePool pool; return retained(CA::MetalLayer::layer()); },
            "Create a new Metal layer")

        .def_prop_rw("device",
            [](CA::MetalLayer* self) { AutoreleasePool pool; return retained(self->device()); },
            [](CA::MetalLayer* self, MTL::Device* device) {
                self->setDevice(device);
            },
            "The Metal device to use")

        .def_prop_rw("pixel_format",
            [](CA::MetalLayer* self) { return self->pixelFormat(); },
            [](CA::MetalLayer* self, MTL::PixelFormat format) {
                self->setPixelFormat(format);
            },
            "The pixel format of the layer")

        .def_prop_rw("framebuffer_only",
            [](CA::MetalLayer* self) { return self->framebufferOnly(); },
            [](CA::MetalLayer* self, bool framebuffer_only) {
                self->setFramebufferOnly(framebuffer_only);
            },
            "Whether the drawable can only be used as a framebuffer")

        .def_prop_rw("drawable_size",
            [](CA::MetalLayer* self) {
                auto size = self->drawableSize();
                return std::make_pair(size.width, size.height);
            },
            [](CA::MetalLayer* self, std::pair<double, double> size) {
                CGSize cg_size;
                cg_size.width = size.first;
                cg_size.height = size.second;
                self->setDrawableSize(cg_size);
            },
            "The size of the drawable in pixels")

        .def("next_drawable",
            [](CA::MetalLayer* self) {
                AutoreleasePool pool;
                return retained(self->nextDrawable());
            },
            "Get the next drawable for rendering");
}

// ============================================================================
// Phase 2: Update RenderPipelineDescriptor for vertex descriptor
// ============================================================================

void add_vertex_descriptor_to_pipeline(nb::module_& m) {
    auto pipeline_class = nb::type<MTL::RenderPipelineDescriptor>();
    // Note: We can't add methods to already-defined classes in nanobind,
    // so we need to add this in the original wrap_render_pipeline function
}

// ============================================================================
// Phase 2: MTL::RenderCommandEncoder
// ============================================================================

void wrap_render_encoder(nb::module_& m) {
    nb::class_<MTL::RenderCommandEncoder>(m, "RenderCommandEncoder")
        .def("set_render_pipeline_state",
            [](MTL::RenderCommandEncoder* self, MTL::RenderPipelineState* state) {
                self->setRenderPipelineState(state);
            },
            "state"_a,
            "Set the active render pipeline state")

        .def("set_vertex_buffer",
            [](MTL::RenderCommandEncoder* self, MTL::Buffer* buffer, uint32_t offset, uint32_t index) {
                validate_buffer_index(index, "RenderCommandEncoder.set_vertex_buffer");
                self->setVertexBuffer(buffer, offset, index);
            },
            "buffer"_a, "offset"_a, "index"_a,
            "Bind a vertex buffer at the specified index")

        .def("set_fragment_buffer",
            [](MTL::RenderCommandEncoder* self, MTL::Buffer* buffer, uint32_t offset, uint32_t index) {
                validate_buffer_index(index, "RenderCommandEncoder.set_fragment_buffer");
                self->setFragmentBuffer(buffer, offset, index);
            },
            "buffer"_a, "offset"_a, "index"_a,
            "Bind a fragment buffer at the specified index")

        .def("set_vertex_texture",
            [](MTL::RenderCommandEncoder* self, MTL::Texture* texture, uint32_t index) {
                validate_texture_index(index, "RenderCommandEncoder.set_vertex_texture");
                self->setVertexTexture(texture, index);
            },
            "texture"_a, "index"_a,
            "Bind a vertex texture at the specified index")

        .def("set_fragment_texture",
            [](MTL::RenderCommandEncoder* self, MTL::Texture* texture, uint32_t index) {
                validate_texture_index(index, "RenderCommandEncoder.set_fragment_texture");
                self->setFragmentTexture(texture, index);
            },
            "texture"_a, "index"_a,
            "Bind a fragment texture at the specified index")

        .def("set_vertex_sampler_state",
            [](MTL::RenderCommandEncoder* self, MTL::SamplerState* sampler, uint32_t index) {
                validate_sampler_index(index, "RenderCommandEncoder.set_vertex_sampler_state");
                self->setVertexSamplerState(sampler, index);
            },
            "sampler"_a, "index"_a,
            "Bind a vertex sampler at the specified index")

        .def("set_fragment_sampler_state",
            [](MTL::RenderCommandEncoder* self, MTL::SamplerState* sampler, uint32_t index) {
                validate_sampler_index(index, "RenderCommandEncoder.set_fragment_sampler_state");
                self->setFragmentSamplerState(sampler, index);
            },
            "sampler"_a, "index"_a,
            "Bind a fragment sampler at the specified index")

        .def("set_cull_mode",
            [](MTL::RenderCommandEncoder* self, MTL::CullMode mode) {
                self->setCullMode(mode);
            },
            "mode"_a,
            "Set the cull mode")

        .def("set_front_facing_winding",
            [](MTL::RenderCommandEncoder* self, MTL::Winding winding) {
                self->setFrontFacingWinding(winding);
            },
            "winding"_a,
            "Set the front-facing winding order")

        .def("draw_primitives",
            [](MTL::RenderCommandEncoder* self, MTL::PrimitiveType type, uint32_t start, uint32_t count) {
                self->drawPrimitives(type, start, count);
            },
            "type"_a, "start"_a, "count"_a,
            "Draw primitives")

        .def("draw_indexed_primitives",
            [](MTL::RenderCommandEncoder* self, MTL::PrimitiveType type, uint32_t index_count,
               MTL::IndexType index_type, MTL::Buffer* index_buffer, uint32_t index_buffer_offset) {
                self->drawIndexedPrimitives(type, index_count, index_type, index_buffer, index_buffer_offset);
            },
            "type"_a, "index_count"_a, "index_type"_a, "index_buffer"_a, "index_buffer_offset"_a,
            "Draw indexed primitives")

        // Phase 2 Advanced: Depth/stencil and synchronization
        .def("set_depth_stencil_state",
            [](MTL::RenderCommandEncoder* self, MTL::DepthStencilState* state) {
                self->setDepthStencilState(state);
            },
            "state"_a,
            "Set the depth and stencil test state")

        .def("set_stencil_reference_value",
            [](MTL::RenderCommandEncoder* self, uint32_t value) {
                self->setStencilReferenceValue(value);
            },
            "value"_a,
            "Set the stencil reference value")

        .def("update_fence",
            [](MTL::RenderCommandEncoder* self, MTL::Fence* fence) {
                self->updateFence(fence, MTL::RenderStageFragment);
            },
            "fence"_a,
            "Update a fence after rendering")

        .def("wait_for_fence",
            [](MTL::RenderCommandEncoder* self, MTL::Fence* fence) {
                self->waitForFence(fence, MTL::RenderStageVertex);
            },
            "fence"_a,
            "Wait for a fence before rendering")

        .def("end_encoding",
            [](MTL::RenderCommandEncoder* self) {
                self->endEncoding();
            },
            "Finish encoding commands");
}

// ============================================================================
// Phase 2 Advanced: BlitCommandEncoder
// ============================================================================

void wrap_blit_encoder(nb::module_& m) {
    nb::class_<MTL::BlitCommandEncoder>(m, "BlitCommandEncoder",
        "Encoder for memory transfer and synchronization operations")

        .def("copy_from_buffer",
            [](MTL::BlitCommandEncoder* self, MTL::Buffer* src, uint64_t src_offset,
               MTL::Buffer* dst, uint64_t dst_offset, uint64_t size) {
                self->copyFromBuffer(src, src_offset, dst, dst_offset, size);
            },
            "source_buffer"_a, "source_offset"_a, "destination_buffer"_a,
            "destination_offset"_a, "size"_a,
            "Copy data from one buffer to another")

        .def("copy_from_texture_to_buffer",
            [](MTL::BlitCommandEncoder* self, MTL::Texture* src, uint32_t src_slice,
               uint32_t src_level, MTL::Origin src_origin, MTL::Size src_size,
               MTL::Buffer* dst, uint64_t dst_offset, uint32_t dst_bytes_per_row,
               uint32_t dst_bytes_per_image) {
                self->copyFromTexture(src, src_slice, src_level, src_origin, src_size,
                                     dst, dst_offset, dst_bytes_per_row, dst_bytes_per_image);
            },
            "source_texture"_a, "source_slice"_a, "source_level"_a, "source_origin"_a,
            "source_size"_a, "destination_buffer"_a, "destination_offset"_a,
            "destination_bytes_per_row"_a, "destination_bytes_per_image"_a,
            "Copy texture data to a buffer")

        .def("copy_from_buffer_to_texture",
            [](MTL::BlitCommandEncoder* self, MTL::Buffer* src, uint64_t src_offset,
               uint32_t src_bytes_per_row, uint32_t src_bytes_per_image,
               MTL::Size src_size, MTL::Texture* dst, uint32_t dst_slice,
               uint32_t dst_level, MTL::Origin dst_origin) {
                self->copyFromBuffer(src, src_offset, src_bytes_per_row, src_bytes_per_image,
                                    src_size, dst, dst_slice, dst_level, dst_origin);
            },
            "source_buffer"_a, "source_offset"_a, "source_bytes_per_row"_a,
            "source_bytes_per_image"_a, "source_size"_a, "destination_texture"_a,
            "destination_slice"_a, "destination_level"_a, "destination_origin"_a,
            "Copy buffer data to a texture")

        .def("generate_mipmaps",
            [](MTL::BlitCommandEncoder* self, MTL::Texture* texture) {
                self->generateMipmaps(texture);
            },
            "texture"_a,
            "Generate mipmaps for a texture")

        .def("fill_buffer",
            [](MTL::BlitCommandEncoder* self, MTL::Buffer* buffer, NS::Range range, uint8_t value) {
                self->fillBuffer(buffer, range, value);
            },
            "buffer"_a, "range"_a, "value"_a,
            "Fill a buffer range with a constant value")

        .def("synchronize_resource",
            [](MTL::BlitCommandEncoder* self, MTL::Buffer* buffer) {
                self->synchronizeResource(buffer);
            },
            "buffer"_a,
            "Synchronize a managed resource")

        .def("synchronize_texture",
            [](MTL::BlitCommandEncoder* self, MTL::Texture* texture, uint32_t slice, uint32_t level) {
                self->synchronizeTexture(texture, slice, level);
            },
            "texture"_a, "slice"_a, "level"_a,
            "Synchronize a specific texture slice and mip level")

        .def("end_encoding",
            [](MTL::BlitCommandEncoder* self) {
                self->endEncoding();
            },
            "Finish encoding blit commands");
}

// ============================================================================
// Phase 2 Advanced: Depth/Stencil Testing
// ============================================================================

void wrap_depth_stencil(nb::module_& m) {
    // StencilDescriptor
    nb::class_<MTL::StencilDescriptor>(m, "StencilDescriptor",
        "Describes stencil test operations")
        .def_static("stencil_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::StencilDescriptor::alloc()->init()); },
            "Create a new stencil descriptor")

        .def_prop_rw("stencil_compare_function",
            [](MTL::StencilDescriptor* self) { return self->stencilCompareFunction(); },
            [](MTL::StencilDescriptor* self, MTL::CompareFunction func) {
                self->setStencilCompareFunction(func);
            },
            "The stencil comparison function")

        .def_prop_rw("stencil_failure_operation",
            [](MTL::StencilDescriptor* self) { return self->stencilFailureOperation(); },
            [](MTL::StencilDescriptor* self, MTL::StencilOperation op) {
                self->setStencilFailureOperation(op);
            },
            "Operation when stencil test fails")

        .def_prop_rw("depth_failure_operation",
            [](MTL::StencilDescriptor* self) { return self->depthFailureOperation(); },
            [](MTL::StencilDescriptor* self, MTL::StencilOperation op) {
                self->setDepthFailureOperation(op);
            },
            "Operation when depth test fails")

        .def_prop_rw("depth_stencil_pass_operation",
            [](MTL::StencilDescriptor* self) { return self->depthStencilPassOperation(); },
            [](MTL::StencilDescriptor* self, MTL::StencilOperation op) {
                self->setDepthStencilPassOperation(op);
            },
            "Operation when both tests pass")

        .def_prop_rw("read_mask",
            [](MTL::StencilDescriptor* self) { return self->readMask(); },
            [](MTL::StencilDescriptor* self, uint32_t mask) {
                self->setReadMask(mask);
            },
            "Mask for reading stencil values")

        .def_prop_rw("write_mask",
            [](MTL::StencilDescriptor* self) { return self->writeMask(); },
            [](MTL::StencilDescriptor* self, uint32_t mask) {
                self->setWriteMask(mask);
            },
            "Mask for writing stencil values");

    // DepthStencilDescriptor
    nb::class_<MTL::DepthStencilDescriptor>(m, "DepthStencilDescriptor",
        "Describes depth and stencil test configuration")
        .def_static("depth_stencil_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::DepthStencilDescriptor::alloc()->init()); },
            "Create a new depth/stencil descriptor")

        .def_prop_rw("depth_compare_function",
            [](MTL::DepthStencilDescriptor* self) { return self->depthCompareFunction(); },
            [](MTL::DepthStencilDescriptor* self, MTL::CompareFunction func) {
                self->setDepthCompareFunction(func);
            },
            "The depth comparison function")

        .def_prop_rw("depth_write_enabled",
            [](MTL::DepthStencilDescriptor* self) { return self->isDepthWriteEnabled(); },
            [](MTL::DepthStencilDescriptor* self, bool enabled) {
                self->setDepthWriteEnabled(enabled);
            },
            "Whether depth writes are enabled")

        .def_prop_rw("front_face_stencil",
            [](MTL::DepthStencilDescriptor* self) { AutoreleasePool pool; return retained(self->frontFaceStencil()); },
            [](MTL::DepthStencilDescriptor* self, MTL::StencilDescriptor* desc) {
                self->setFrontFaceStencil(desc);
            },
            "Stencil operations for front-facing primitives")

        .def_prop_rw("back_face_stencil",
            [](MTL::DepthStencilDescriptor* self) { AutoreleasePool pool; return retained(self->backFaceStencil()); },
            [](MTL::DepthStencilDescriptor* self, MTL::StencilDescriptor* desc) {
                self->setBackFaceStencil(desc);
            },
            "Stencil operations for back-facing primitives")

        .def_prop_rw("label",
            [](MTL::DepthStencilDescriptor* self) {
                AutoreleasePool pool;
                auto label = self->label();
                return label ? std::string(label->utf8String()) : std::string("");
            },
            [](MTL::DepthStencilDescriptor* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(NS::String::string(label.c_str(), NS::UTF8StringEncoding));
            },
            "A string to help identify this object");

    // DepthStencilState
    nb::class_<MTL::DepthStencilState>(m, "DepthStencilState",
        "Immutable depth and stencil test state")
        .def_prop_ro("label",
            [](MTL::DepthStencilState* self) {
                AutoreleasePool pool;
                auto label = self->label();
                return label ? std::string(label->utf8String()) : std::string("");
            },
            "The state's label");
}

// ============================================================================
// Phase 2 Advanced: Heap Memory Management
// ============================================================================

void wrap_heap(nb::module_& m) {
    // HeapDescriptor
    nb::class_<MTL::HeapDescriptor>(m, "HeapDescriptor",
        "Describes a heap for resource suballocation")
        .def_static("heap_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::HeapDescriptor::alloc()->init()); },
            "Create a new heap descriptor")

        .def_prop_rw("size",
            [](MTL::HeapDescriptor* self) { return self->size(); },
            [](MTL::HeapDescriptor* self, uint64_t size) {
                self->setSize(size);
            },
            "The size of the heap in bytes")

        .def_prop_rw("storage_mode",
            [](MTL::HeapDescriptor* self) { return self->storageMode(); },
            [](MTL::HeapDescriptor* self, MTL::StorageMode mode) {
                self->setStorageMode(mode);
            },
            "The storage mode for resources in the heap")

        .def_prop_rw("cpu_cache_mode",
            [](MTL::HeapDescriptor* self) { return self->cpuCacheMode(); },
            [](MTL::HeapDescriptor* self, MTL::CPUCacheMode mode) {
                self->setCpuCacheMode(mode);
            },
            "The CPU cache mode for the heap");

    // Heap
    nb::class_<MTL::Heap>(m, "Heap",
        "A heap for efficient suballocation of GPU resources")
        .def_prop_ro("device",
            [](MTL::Heap* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device that created this heap")

        .def_prop_ro("label",
            [](MTL::Heap* self) {
                AutoreleasePool pool;
                auto label = self->label();
                return label ? std::string(label->utf8String()) : std::string("");
            },
            "The heap's label")

        .def_prop_ro("size",
            [](MTL::Heap* self) { return self->size(); },
            "The heap's size in bytes")

        .def_prop_ro("used_size",
            [](MTL::Heap* self) { return self->usedSize(); },
            "The amount of heap space currently used")

        .def_prop_ro("current_allocated_size",
            [](MTL::Heap* self) { return self->currentAllocatedSize(); },
            "The current allocated size")

        .def("max_available_size",
            [](MTL::Heap* self, uint64_t alignment) { return self->maxAvailableSize(alignment); },
            "alignment"_a,
            "Get maximum available size with alignment")

        .def("new_buffer",
            [](MTL::Heap* self, uint64_t length, uint64_t options) {
                AutoreleasePool pool;
                return owned(self->newBuffer(length, (MTL::ResourceOptions)options));
            },
            "length"_a, "options"_a,
            "Allocate a buffer from the heap")

        .def("new_texture",
            [](MTL::Heap* self, MTL::TextureDescriptor* desc) {
                AutoreleasePool pool;
                return owned(self->newTexture(desc));
            },
            "descriptor"_a,
            "Allocate a texture from the heap");
}

// ============================================================================
// Phase 2 Advanced: Fence Synchronization
// ============================================================================

void wrap_fence(nb::module_& m) {
    nb::class_<MTL::Fence>(m, "Fence",
        "Synchronization primitive for coordinating work between encoders")
        .def_prop_ro("device",
            [](MTL::Fence* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device that created this fence")

        .def_prop_ro("label",
            [](MTL::Fence* self) {
                AutoreleasePool pool;
                auto label = self->label();
                return label ? std::string(label->utf8String()) : std::string("");
            },
            "The fence's label");
}

// ============================================================================
// Phase 3: Event System (Fine-grained Synchronization)
// ============================================================================

void wrap_event(nb::module_& m) {
    // Event
    nb::class_<MTL::Event>(m, "Event",
        "Fine-grained GPU synchronization primitive")
        .def_prop_ro("device",
            [](MTL::Event* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device that created this event");

    // SharedEvent
    nb::class_<MTL::SharedEvent>(m, "SharedEvent",
        "Cross-process GPU synchronization event")
        .def_prop_ro("device",
            [](MTL::SharedEvent* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device that created this event")

        .def_prop_rw("signaled_value",
            [](MTL::SharedEvent* self) { return self->signaledValue(); },
            [](MTL::SharedEvent* self, uint64_t value) {
                self->setSignaledValue(value);
            },
            "The current signaled value");
}

// ============================================================================
// Phase 3: Argument Buffers (Indirect Resource Binding)
// ============================================================================

void wrap_argument_encoder(nb::module_& m) {
    // ArgumentDescriptor
    nb::class_<MTL::ArgumentDescriptor>(m, "ArgumentDescriptor",
        "Describes an argument in an argument buffer")
        .def_static("argument_descriptor",
            []() { AutoreleasePool pool; return retained(MTL::ArgumentDescriptor::argumentDescriptor()); },
            "Create a new argument descriptor")

        .def_prop_rw("data_type",
            [](MTL::ArgumentDescriptor* self) { return self->dataType(); },
            [](MTL::ArgumentDescriptor* self, MTL::DataType type) {
                self->setDataType(type);
            },
            "The data type of the argument")

        .def_prop_rw("index",
            [](MTL::ArgumentDescriptor* self) { return self->index(); },
            [](MTL::ArgumentDescriptor* self, uint32_t index) {
                self->setIndex(index);
            },
            "The binding index")

        .def_prop_rw("array_length",
            [](MTL::ArgumentDescriptor* self) { return self->arrayLength(); },
            [](MTL::ArgumentDescriptor* self, uint32_t length) {
                self->setArrayLength(length);
            },
            "Array length for array arguments")

        .def_prop_rw("access",
            [](MTL::ArgumentDescriptor* self) { return self->access(); },
            [](MTL::ArgumentDescriptor* self, MTL::BindingAccess access) {
                self->setAccess(access);
            },
            "Read/write access mode");

    // ArgumentEncoder
    nb::class_<MTL::ArgumentEncoder>(m, "ArgumentEncoder",
        "Encodes resource bindings into an argument buffer")
        .def_prop_ro("device",
            [](MTL::ArgumentEncoder* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device that created this encoder")

        .def_prop_ro("encoded_length",
            [](MTL::ArgumentEncoder* self) { return self->encodedLength(); },
            "The size in bytes of the encoded argument buffer")

        .def("set_argument_buffer",
            [](MTL::ArgumentEncoder* self, MTL::Buffer* buffer, uint64_t offset) {
                self->setArgumentBuffer(buffer, offset);
            },
            "buffer"_a, "offset"_a,
            "Set the destination buffer for encoding")

        .def("set_buffer",
            [](MTL::ArgumentEncoder* self, MTL::Buffer* buffer, uint64_t offset, uint32_t index) {
                self->setBuffer(buffer, offset, index);
            },
            "buffer"_a, "offset"_a, "index"_a,
            "Encode a buffer argument")

        .def("set_texture",
            [](MTL::ArgumentEncoder* self, MTL::Texture* texture, uint32_t index) {
                self->setTexture(texture, index);
            },
            "texture"_a, "index"_a,
            "Encode a texture argument")

        .def("set_sampler_state",
            [](MTL::ArgumentEncoder* self, MTL::SamplerState* sampler, uint32_t index) {
                self->setSamplerState(sampler, index);
            },
            "sampler"_a, "index"_a,
            "Encode a sampler argument");
}

// ============================================================================
// Phase 3: Indirect Command Buffers (GPU-Driven Rendering)
// ============================================================================

void wrap_indirect_command_buffer(nb::module_& m) {
    // IndirectCommandBufferDescriptor
    nb::class_<MTL::IndirectCommandBufferDescriptor>(m, "IndirectCommandBufferDescriptor",
        "Descriptor for creating indirect command buffers")
        .def_static("indirect_command_buffer_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::IndirectCommandBufferDescriptor::alloc()->init()); },
            "Create a new indirect command buffer descriptor")

        .def_prop_rw("command_types",
            [](MTL::IndirectCommandBufferDescriptor* self) { return self->commandTypes(); },
            [](MTL::IndirectCommandBufferDescriptor* self, MTL::IndirectCommandType types) {
                self->setCommandTypes(types);
            },
            "Types of commands this buffer can encode")

        .def_prop_rw("inherit_buffers",
            [](MTL::IndirectCommandBufferDescriptor* self) { return self->inheritBuffers(); },
            [](MTL::IndirectCommandBufferDescriptor* self, bool inherit) {
                self->setInheritBuffers(inherit);
            },
            "Whether to inherit buffer bindings")

        .def_prop_rw("inherit_pipeline_state",
            [](MTL::IndirectCommandBufferDescriptor* self) { return self->inheritPipelineState(); },
            [](MTL::IndirectCommandBufferDescriptor* self, bool inherit) {
                self->setInheritPipelineState(inherit);
            },
            "Whether to inherit pipeline state")

        .def_prop_rw("max_vertex_buffer_bind_count",
            [](MTL::IndirectCommandBufferDescriptor* self) { return self->maxVertexBufferBindCount(); },
            [](MTL::IndirectCommandBufferDescriptor* self, uint32_t count) {
                self->setMaxVertexBufferBindCount(count);
            },
            "Maximum number of vertex buffers");

    // IndirectCommandBuffer
    nb::class_<MTL::IndirectCommandBuffer>(m, "IndirectCommandBuffer",
        "Buffer containing GPU-generated draw commands")
        .def_prop_ro("size",
            [](MTL::IndirectCommandBuffer* self) { return self->size(); },
            "Number of commands in the buffer");
}

// ============================================================================
// Phase 3: Binary Archive (Pipeline Caching)
// ============================================================================

void wrap_binary_archive(nb::module_& m) {
    // BinaryArchiveDescriptor
    nb::class_<MTL::BinaryArchiveDescriptor>(m, "BinaryArchiveDescriptor",
        "Descriptor for creating binary archives")
        .def_static("binary_archive_descriptor",
            []() { AutoreleasePool pool; return owned(MTL::BinaryArchiveDescriptor::alloc()->init()); },
            "Create a new binary archive descriptor")

        .def("set_url",
            [](MTL::BinaryArchiveDescriptor* self, const std::string& path) {
                AutoreleasePool pool;
                NS::String* ns_path = NS::String::string(path.c_str(), NS::UTF8StringEncoding);
                NS::URL* url = NS::URL::alloc()->initFileURLWithPath(ns_path);
                self->setUrl(url);
                url->release();
            },
            "path"_a,
            "Set the file path for the binary archive");

    // BinaryArchive
    nb::class_<MTL::BinaryArchive>(m, "BinaryArchive",
        "Archive of compiled pipeline state objects")
        .def_prop_ro("device",
            [](MTL::BinaryArchive* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device that created this archive")

        .def_prop_ro("label",
            [](MTL::BinaryArchive* self) {
                AutoreleasePool pool;
                auto label = self->label();
                return label ? std::string(label->utf8String()) : std::string("");
            },
            "The archive's label");
}

// ============================================================================
// Phase 3: Capture Scope (GPU Debugging)
// ============================================================================

void wrap_capture_scope(nb::module_& m) {
    // CaptureScope
    nb::class_<MTL::CaptureScope>(m, "CaptureScope",
        "Boundary for GPU frame capture")
        .def("begin_scope",
            [](MTL::CaptureScope* self) {
                self->beginScope();
            },
            "Begin a capture scope")

        .def("end_scope",
            [](MTL::CaptureScope* self) {
                self->endScope();
            },
            "End a capture scope")

        .def_prop_ro("device",
            [](MTL::CaptureScope* self) { AutoreleasePool pool; return retained(self->device()); },
            "The device for this scope")

        .def_prop_rw("label",
            [](MTL::CaptureScope* self) {
                AutoreleasePool pool;
                auto label = self->label();
                return label ? std::string(label->utf8String()) : std::string("");
            },
            [](MTL::CaptureScope* self, const std::string& label) {
                AutoreleasePool pool;
                self->setLabel(NS::String::string(label.c_str(), NS::UTF8StringEncoding));
            },
            "The scope's label");

    // CaptureManager - singleton for controlling GPU captures
    nb::class_<MTL::CaptureManager>(m, "CaptureManager",
        "Manager for GPU frame capture")
        .def("new_capture_scope_with_device",
            [](MTL::CaptureManager* self, MTL::Device* device) {
                AutoreleasePool pool;
                return owned(self->newCaptureScope(device));
            },
            "device"_a,
            "Create a new capture scope for a device")

        .def("new_capture_scope_with_command_queue",
            [](MTL::CaptureManager* self, MTL::CommandQueue* queue) {
                AutoreleasePool pool;
                return owned(self->newCaptureScope(queue));
            },
            "queue"_a,
            "Create a new capture scope for a command queue")

        .def("start_capture_with_scope",
            [](MTL::CaptureManager* self, MTL::CaptureScope* scope) {
                self->startCapture(scope);
            },
            "scope"_a,
            "Start capturing with a specific scope")

        .def("stop_capture",
            [](MTL::CaptureManager* self) {
                self->stopCapture();
            },
            "Stop the current capture")

        .def_prop_ro("is_capturing",
            [](MTL::CaptureManager* self) { return self->isCapturing(); },
            "Whether a capture is in progress")

        .def_prop_rw("default_capture_scope",
            [](MTL::CaptureManager* self) { AutoreleasePool pool; return retained(self->defaultCaptureScope()); },
            [](MTL::CaptureManager* self, MTL::CaptureScope* scope) {
                self->setDefaultCaptureScope(scope);
            },
            "The default capture scope");

    // Global function to get shared capture manager
    m.def("shared_capture_manager",
        []() { AutoreleasePool pool; return retained(MTL::CaptureManager::sharedCaptureManager()); },
        "Get the shared capture manager instance");
}

// ============================================================================
// Module Definition
// ============================================================================

NB_MODULE(_pymetal, m) {
    m.doc() = "Python bindings for Metal GPU API via metal-cpp";

    // Import custom exception types from pymetal.exceptions
    nb::module_ exceptions = nb::module_::import_("pymetal.exceptions");
    MetalError = exceptions.attr("MetalError").ptr();
    CompileError = exceptions.attr("CompileError").ptr();
    PipelineError = exceptions.attr("PipelineError").ptr();
    ResourceError = exceptions.attr("ResourceError").ptr();
    ValidationError = exceptions.attr("ValidationError").ptr();

    // Wrap all Phase 1 components
    wrap_enums(m);
    wrap_device(m);
    wrap_command_queue(m);
    wrap_command_buffer(m);
    wrap_buffer(m);
    wrap_library(m);
    wrap_compute_pipeline(m);
    wrap_compute_encoder(m);

    // Wrap all Phase 2 components
    wrap_graphics_enums(m);
    wrap_texture(m);
    wrap_sampler(m);
    wrap_render_pipeline(m);
    wrap_render_pass(m);
    wrap_render_encoder(m);

    // Wrap optional features
    wrap_vertex_descriptor(m);
    wrap_metal_layer(m);

    // Wrap Phase 2 Advanced features
    wrap_blit_encoder(m);
    wrap_depth_stencil(m);
    wrap_heap(m);
    wrap_fence(m);

    // Wrap Phase 3 features
    wrap_event(m);
    wrap_argument_encoder(m);
    wrap_indirect_command_buffer(m);
    wrap_binary_archive(m);
    wrap_capture_scope(m);
}