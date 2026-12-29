..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

tvm_tirx.backend.cuda
=====================

.. automodule:: tvm_tirx.backend.cuda
   :no-members:

.. currentmodule:: tvm_tirx.backend.cuda

Namespaces
----------

* :doc:`tvm_tirx.backend.cuda.op <backend.cuda.op>`
* :doc:`tvm_tirx.backend.cuda.lang <backend.cuda.lang>`
* :doc:`tvm_tirx.backend.cuda.layout <backend.cuda.layout>`
* :doc:`tvm_tirx.backend.cuda.script <backend.cuda.script>`
* :doc:`tvm_tirx.backend.cuda.transform <backend.cuda.transform>`
* :doc:`tvm_tirx.backend.cuda.axis <backend.cuda.axis>`
* :doc:`tvm_tirx.backend.cuda.backend_config <backend.cuda.backend_config>`
* :doc:`tvm_tirx.backend.cuda.codegen <backend.cuda.codegen>`
* :doc:`tvm_tirx.backend.cuda.compiler <backend.cuda.compiler>`
* :doc:`tvm_tirx.backend.cuda.iket <backend.cuda.iket>`
* :doc:`tvm_tirx.backend.cuda.launch <backend.cuda.launch>`
* :doc:`tvm_tirx.backend.cuda.ptx <backend.cuda.ptx>`
* :doc:`tvm_tirx.backend.cuda.runtime.locality_domain <backend.cuda.runtime.locality_domain>`
* :doc:`tvm_tirx.backend.cuda.thread_scope <backend.cuda.thread_scope>`
* :doc:`tvm_tirx.backend.cuda.tile <backend.cuda.tile>`

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   backend.cuda.axis
   backend.cuda.backend_config
   backend.cuda.codegen
   backend.cuda.compiler
   backend.cuda.iket
   backend.cuda.launch
   backend.cuda.ptx
   backend.cuda.runtime.locality_domain
   backend.cuda.thread_scope
   backend.cuda.tile

Classes
-------

.. autosummary::
   :toctree: generated/

   BackendConfig

Functions
---------

.. autosummary::
   :toctree: generated/

   build_cuda_host
   export_cuda_host
   jit_cuda_host
   register_backend
   script_namespaces
   script_namespace

Launch a kernel from a precompiled cubin
----------------------------------------

A host function can launch a named entry from an existing cubin. For example,
suppose ``add_one.cubin`` exports ``add_one(const float* x, float* y, int n)``
with C linkage. Attach its raw bytes to the IRModule and compile it with
the usual ``tvm_tirx.compile`` entry point.

.. code-block:: python

   from pathlib import Path

   import tvm_tirx
   from tvm_tirx.script import ir as I
   from tvm_tirx.script import tirx as T

   n = T.dynamic("n", dtype="int32")

   @T.function
   def wrapper(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32), threads: T.int32):
       if n > 0:
           T.cuda.launch("add_one", T.ceildiv(n, threads), threads, (x, y, n))

   image = Path("add_one.cubin").read_bytes()
   program = tvm_tirx.IRModule.from_expr(wrapper).with_attr("cuda.cubin", image)
   target = tvm_tirx.target.Target("cuda", host="llvm")
   ex = tvm_tirx.compile(program, target=target)
   ex["wrapper"](x, y, 256)  # Given CUDA tensors x and y.

``T.cuda.launch(kernel, grid, block, args)`` accepts a scalar or a tuple
of one to three integer expressions for each of ``grid`` and ``block``.
The axes are x, y, z and missing axes default to 1. Here the tensor length
and the thread count are known only at execution time. They are ordinary
IR operands. Supply a tuple or list in kernel ABI order. For a kernel
without parameters, omit ``args`` or pass ``()``.

For a compact global tensor variable with a zero-origin layout, passing
``x`` is equivalent to passing ``x.data``. Bind a tensor-valued expression
to a variable before passing it. A region or a noncompact layout needs
an explicit pointer and any strides expected by the kernel. Scalar arguments
keep their types. Here ``n`` is declared as ``int32`` to match the kernel's
``int`` parameter. The compiler does not infer a signature from the cubin.

Use an optional reference to check the expected signature when constructing
the launch. Specify device pointers as ``"handle"`` and scalar types by their
exact ABI names. A compact tensor is converted to its pointer before the
check. The compiler reports the full name and the one-based argument index
for a type mismatch. The declaration is the caller's contract with the
binary. It cannot prove that the binary matches the declaration.

.. code-block:: python

   add = T.cuda.kernel("add_one", args=("handle", "handle", "int32"))

   @T.function
   def checked_add(x: T.Tensor((32,), T.float32), y: T.Tensor((32,), T.float32)):
       T.cuda.launch(add, 1, 32, (x, y, 32))

Both this reference and the string form lower to the same named kernel IR.

For a 2D kernel, pass tuples and supply optional fields by keyword.
For example, if ``tile`` takes a pointer, width and height, a host function
with a stream handle can launch it as follows.

.. code-block:: python

   T.cuda.launch(
       "tile", (T.ceildiv(width, 16), T.ceildiv(height, 8)), (16, 8),
       (x, width, height), stream=stream, dynamic_smem_bytes=512,
   )

For a module written in TVMScript, declare the same attribute once for
all entry points. Both forms leave the input module reusable. The compiler
consumes the attribute before lowering host builtins. The CUDA driver
loads the image lazily on the first launch.

.. code-block:: python

   @I.ir_module
   class Program:
       I.module_attrs({"cuda.cubin": image})

       @T.function
       def main(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
           if n > 0:
               T.cuda.launch("add_one", T.ceildiv(n, 256), 256, (x, y, n))

   ex = tvm_tirx.compile(Program, target="cuda")
   ex(x, y)

Use ``Program.script(show_meta=True)`` to include the bytes in a round trip.
The default printer omits the binary payload.

Mix precompiled and generated kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single host function can launch a precompiled entry and then run a
TIRx device region. The example computes ``y = (x + 1) * 2`` for a positive
length ``n``, using the same ``add_one`` image as above.

.. code-block:: python

   @T.function
   def pipeline(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
       T.cuda.launch("add_one", T.ceildiv(n, 64), 64, (x, y, n))
       with T.device_entry(launch=T.cuda.LaunchConfig(grid=T.ceildiv(n, 32), block=32)):
           i = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
           if i < n:
               y[i] = y[i] * T.float32(2)

   program = tvm_tirx.IRModule.from_expr(pipeline).with_attr("cuda.cubin", image)
   ex = tvm_tirx.compile(program, target="cuda")
   ex["pipeline"](x, y)

The compiler groups generated kernels by target and backend configuration.
Each group is compiled once and embedded alongside the referenced user
images. Both ``T.device_entry`` and ``T.launch_thread`` use the same launch
lowering as the precompiled entry. The compiler resolves user image names
before it splits out device functions. A device function and a precompiled
entry can share a name. For example, ``T.cuda.launch("run", ...)`` selects
the sole user image even if the module also calls its own ``run`` function.

Device compilation honors ``min_blocks_per_sm``, ``max_blocks_per_cluster``
and ``max_registers_per_thread`` on generated kernels. Standalone launch
lowering still rejects ``required_block_size`` and advanced launch attributes.

The two launches above use the same current stream. For an explicit stream,
pass the same handle to ``T.cuda.launch`` and ``T.cuda.LaunchConfig`` to
preserve ordering. Export with ``ex.export_library("pipeline.so")``.
The library contains the generated and precompiled code. No device compiler
is needed when loading it.

Streams and events
~~~~~~~~~~~~~~~~~~

A stream scope supplies a missing stream operand when a launch is built.
This works for both ``T.cuda.launch`` and ``T.device_entry`` with a CUDA
launch configuration. An explicit stream, including
``T.cuda.default_stream()``, wins. Nested scopes restore the outer stream.
These scopes do not change the process or thread's active stream.

.. code-block:: python

   @T.function
   def staged(x: T.Tensor((32,), T.float32), a: T.handle, b: T.handle, ready: T.handle):
       with T.cuda.stream(a):
           T.cuda.launch("add_one", 1, 32, (x, x, 32))
           T.cuda.record_event(ready)
       with T.cuda.stream(b):
           T.cuda.wait_event(ready)
           with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32)):
               i = T.cuda.thread_idx("x")
               x[i] = x[i] * T.float32(2)

The caller owns both stream handles and the event. The wait enqueues a
dependency on stream ``b``. Pass ``stream=`` to either event operation when
outside a stream scope. Event operations use checked CUDA Driver calls.

Select multiple precompiled images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To use multiple cubins, give each image a local symbol in ``cuda.cubin``.
For example, suppose two independently compiled images both export
``run(int* x)``. One adds one to each element and the other doubles it.
The following host function computes ``(x + 1) * 2`` in place.

.. code-block:: python

   images = {"inc": Path("inc.cubin").read_bytes(), "scale": Path("scale.cubin").read_bytes()}

   @I.ir_module
   class Pipeline:
       I.module_attrs({"cuda.cubin": images})

       @T.function
       def main(x: T.Tensor((32,), T.int32)):
           T.cuda.launch("inc.run", 1, 32, (x,))
           T.cuda.launch("scale.run", 1, 32, (x,))

   ex = tvm_tirx.compile(Pipeline, target="cuda")

Both components of ``"inc.run"`` are ASCII C identifiers. Lowering resolves
``inc`` at compile time and looks up ``run`` in that library at execution time.
With one image you can omit the prefix. With multiple images every launch
must specify one, even when the kernel names differ. A qualified launch
requires a matching entry in ``cuda.cubin`` at compile time. CUDA checks
the actual kernel name on first use.

Standalone generated kernels and temporary storage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``cuda.standalone`` to ``True`` on an IRModule to embed the generated
kernels in a native host object. No precompiled image is needed. The same
option is available through ``I.module_attrs``. With no opt-in, cubin or
checked CUDA calls, generated kernels use the usual runtime imports.
A false flag does not disable the standalone path selected by
``cuda.cubin`` or checked calls. A launch configuration alone cannot
select a precompiled entry.

.. code-block:: python

   @T.function
   def pipeline(x: T.Tensor((32,), T.float32)):
       tmp = T.alloc_tensor(ty_args=[T.Tensor((32,), T.float32)])
       with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32)):
           i = T.cuda.thread_idx("x")
           tmp[i] = x[i] + T.float32(1)
       with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32)):
           j = T.cuda.thread_idx("x")
           x[j] = tmp[j] * T.float32(2)

   mod = tvm_tirx.IRModule.from_expr(pipeline).with_attr("cuda.standalone", True)
   ex = tvm_tirx.compile(mod, target="cuda")
   ex.export_library("pipeline.so")

The local GPU tensor in this example lives across two launches. Each
host allocation uses ``cudaMallocAsync`` and queues ``cudaFreeAsync``
on its stream when the entry exits, including early returns and errors.
The device must support stream-ordered allocation. Keep the device,
context and current stream stable for the duration of the call.

Use compact global tensors with positive extents and byte-sized or wider
scalar elements. Allocate outside loops and pass the tensor or its data
pointer directly to kernels. All uses of each temporary must select the
same stream. Either omit the stream consistently or use a single handle
bound before allocation. For other lifetimes, layouts or stream patterns,
pass preallocated storage as an argument. Device shared memory remains
independent of these host allocations.

Standalone wrappers target native 64-bit Linux and cannot import external
runtime modules. A launch without tensor arguments uses the current CUDA context. If the
calling thread has no context, the wrapper initializes one on the current
device. The GPU must support each image that executes.

The wrapper supports device pointers, signed and unsigned 8-, 16-, 32- and
64-bit integers, FP16, BF16, FP32 and FP64. Grid and block dimensions in
``T.cuda.launch`` and ``T.cuda.LaunchConfig`` must be positive. Legacy
``T.launch_thread`` extents of zero default to one, as in the CUDA runtime.
A block extent used as a divisor must be positive before evaluating the
dependent expression. A block can contain at most 1024 threads.

* Omit ``stream`` to use the current TVM-FFI stream for the device.
* Pass ``stream=T.cuda.default_stream()`` to select CUDA's null stream.
* Pass a stream handle to enqueue work on that stream.

When static and dynamic shared memory together exceed the default limit,
the wrapper checks the device's opt-in limit and configures the function
before launching it.

Both ``host="llvm"`` and ``host="c"`` use the same lowering. At each
``T.cuda.launch`` site, the C++ pass checks the block dimensions before
evaluating grid and argument expressions such as ``T.ceildiv(n, threads)``.
It packs arguments into a CUDA ``void**`` array and instantiates a
TVMScript function with fresh local variables. The template resolves the
kernel in the current context, selects the stream, configures shared memory,
fills in ``CUlaunchConfig`` and calls ``cuLaunchKernelEx``. The pass expands
the template's checked CUDA calls just like those in user code.

The compiler caches the TVMScript launch, load and unload templates.
The C++ pass binds the selected library's handle key and kernel name
at each launch site. It binds the bytes once per referenced image in
that image's loader, so the templates never retain the supplied cubins.

Both backends emit each referenced image once as read-only bytes in the
host object. All entry points share one lazily initialized CUDA library
per image symbol. Unused images are omitted. Each failed initialization
can be retried independently.
Module destructors release the initialized libraries on unload.
Keep the module alive until all work launched from it has finished.

Both paths use a native compiler driver for the final relocatable link.
The C path also needs the CUDA headers to compile the wrapper. The LLVM
path emits the host object directly.

The returned ``Executable`` holds a relocatable object. Accessing a function
links and loads a shared library on demand. ``export_library`` uses the same
linker defaults for TVM-FFI, the CUDA driver and cudart. Set ``CUDA_PATH``
to the toolkit root if nvcc is unavailable. Deployment requires no TIRx
runtime. To save either artifact, use the usual export methods.

.. code-block:: python

   ex.export_library("wrapper.so")
   ex.mod.write_to_file("wrapper.o")

Use the exported object for native linking or load its bytes with TVM-FFI
ORC when the CUDA libraries are already visible to the process.

Checked CUDA calls
------------------

In a standalone host function, use ``T.cuda.driver`` for CUDA Driver APIs
returning ``CUresult`` and ``T.cuda.runtime`` for CUDA Runtime APIs returning
``cudaError_t``. Both builders emit a checked statement. If the first
argument is an output pointer to a 32-bit integer or an opaque handle,
use ``out="int32"`` or ``out="handle"`` and supply the remaining arguments.
The builder allocates a host stack slot and returns a read of that slot.
For a query without a kernel launch, omit ``cuda.cubin``. The resulting
object needs no library loader or destructor. Checked calls still require
a CUDA target with a C or LLVM host. Compiling for a CPU-only target
raises an error so that a CUDA status cannot be silently discarded.

.. code-block:: python

   @T.function
   def device_count() -> T.int32:
       return T.cuda.runtime("cudaGetDeviceCount", out="int32")

   query = tvm_tirx.compile(device_count, target="cuda")
   count = query["device_count"]()

Dot syntax uses the same checked calls. Known APIs describe the number of
inputs and the optional leading output pointer, so you can omit ``out=``
or supply it explicitly. For other status-returning APIs, specify
``out=`` or supply all C arguments. The string form continues to take
explicit arguments and never infers an output.

.. code-block:: python

   @T.function
   def current_device() -> T.int32:
       T.cuda.driver.cuInit(0)
       return T.cuda.runtime.cudaGetDevice()

Checked calls also compose with launches. For example, a host function
can select a device by ordinal before launching a kernel without arguments.

.. code-block:: python

   @T.function
   def run_on(ordinal: T.int32):
       T.cuda.driver("cuInit", 0)
       device = T.cuda.driver("cuDeviceGet", ordinal, out="int32")
       T.cuda.runtime("cudaSetDevice", device)
       T.cuda.launch("ping", 1, 1)

For other signatures, pass every argument explicitly, including any output
pointers. The lower-level forms ``T.evaluate(T.cuda.driver_call(...))``
and ``T.evaluate(T.cuda.runtime_call(...))`` remain available.

``LowerCUDAHostLaunch`` expands each checked statement into one
external C call and a branch on its status. Failure raises a TVM-FFI error
with the API name and CUDA error string. For functions returning data or
calls whose status the wrapper handles itself, use ``T.call_extern``.

Standalone CUDA C++ export
--------------------------

The CUDA-specific C++ exporter can also build a shared library on Linux.

.. code-block:: python

   from tvm_tirx.backend.cuda import build_cuda_host

   target = tvm_tirx.target.Target("cuda", host="cuda_host")
   host = tvm_tirx.compile(wrapper, target=target).mod
   library_path = build_cuda_host(host, cubin=image)

Copy the shared library to the deployment machine as ``wrapper.so`` and load it
with TVM-FFI:

.. code-block:: python

   import tvm_ffi

   module = tvm_ffi.load_module("./wrapper.so")
   module["wrapper"](x, y, 256)

The generated wrapper embeds the cubin, packs arguments and calls
``cuLaunchKernelEx`` directly. Deployment requires TVM-FFI, the CUDA driver,
cudart and the system C++ runtime. TIRx and the CUDA development headers
are build-time dependencies. The wrapper resolves its kernels and computes
launch parameters without a TIRx CUDA module or a separate metadata file.

For in-process use, ``jit_cuda_host(host, cubin=image)`` also loads the
compiled library. For programs that already carry device imports, omit
``cubin`` to embed the imported images instead.
