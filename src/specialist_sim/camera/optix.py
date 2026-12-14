"""Rays traced on the RT cores. The OptiX that ships in the NVIDIA driver runs
``tracer.ptx``, called through ctypes, so neither the OptiX SDK nor a CUDA
compiler is needed to run it. Each part is one instance of its own triangles,
and each scene is one level of instances in the parts' poses.

``tracer.ptx`` is built from ``tracer.cu`` against the OptiX 8.0 headers
(github.com/NVIDIA/optix-dev, tag v8.0.0) with CUDA 12.0:

  nvcc -ptx -rdc=true -arch=compute_75 -I <optix-dev>/include tracer.cu -o tracer.ptx
"""

import ctypes as c
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import warp as wp

from specialist_sim.arrays import Float32Array, Int32Array

_ABI = 87  # OptiX 8.0
_P = c.c_void_p
# Each function's slot in OptiX 8.0's function table, and its arguments.
_FUNCTIONS = {
  "optixDeviceContextCreate": (2, [_P, _P, _P]),
  "optixModuleCreate": (12, [_P, _P, _P, c.c_char_p, c.c_size_t, _P, _P, _P]),
  "optixProgramGroupCreate": (18, [_P, _P, c.c_uint, _P, _P, _P, _P]),
  "optixPipelineCreate": (21, [_P, _P, _P, _P, c.c_uint, _P, _P, _P]),
  "optixAccelComputeMemoryUsage": (24, [_P, _P, _P, c.c_uint, _P]),
  "optixAccelBuild": (
    25,
    [
      _P,
      _P,
      _P,
      _P,
      c.c_uint,
      c.c_uint64,
      c.c_size_t,
      c.c_uint64,
      c.c_size_t,
      _P,
      _P,
      c.c_uint,
    ],
  ),
  "optixSbtRecordPackHeader": (38, [_P, _P]),
  "optixLaunch": (
    39,
    [_P, _P, c.c_uint64, c.c_size_t, _P, c.c_uint, c.c_uint, c.c_uint],
  ),
}
_TABLE_SIZE = 384
_TRIANGLES = 0x2141
_INSTANCES = 0x2143
_FLOAT3 = 0x2121
_UNSIGNED_INT3 = 0x2103
_DISABLE_ANYHIT = 1
_INSTANCE_DISABLE_ANYHIT = 4
_PREFER_FAST_TRACE = 4
_BUILD = 0x2161
_RAYGEN = 0x2421
_MISS = 0x2422
_HITGROUP = 0x2424
_SINGLE_LEVEL_INSTANCING = 2
_TRIANGLE_PRIMITIVES = 1 << 31
_HEADER = 32
_ACCEL_ALIGNMENT = 128
_SHADOW_MASK = 0x80

# tracer.cu's Params.
PARAMS = np.dtype(
  [
    ("scene", "u8"),
    ("bearings", "u8"),
    ("pixel", "u8"),
    ("rotation", "u8"),
    ("points", "u8"),
    ("faces", "u8"),
    ("albedo", "u8"),
    ("part_body", "u8"),
    ("image", "u8"),
    ("body", "u8"),
    ("rays", "u4"),
    ("view_mask", "u4"),
    ("origin", "f4", 3),
    ("camera", "f4", 9),
    ("key_dir", "f4", 3),
    ("key_diffuse", "f4", 3),
    ("fill_dir", "f4", 3),
    ("fill_diffuse", "f4", 3),
    ("ambient", "f4", 3),
  ],
  align=True,
)
# Each launch's params start on their own 256 bytes.
_PARAMS_STRIDE = 256
_INSTANCE = np.dtype(
  [
    ("transform", "f4", 12),
    ("id", "u4"),
    ("sbt_offset", "u4"),
    ("mask", "u4"),
    ("flags", "u4"),
    ("handle", "u8"),
    ("pad", "u4", 2),
  ]
)


class _Triangles(c.Structure):
  _fields_ = [
    ("vertex_buffers", c.c_void_p),
    ("num_vertices", c.c_uint),
    ("vertex_format", c.c_int),
    ("vertex_stride", c.c_uint),
    ("index_buffer", c.c_uint64),
    ("num_triplets", c.c_uint),
    ("index_format", c.c_int),
    ("index_stride", c.c_uint),
    ("pre_transform", c.c_uint64),
    ("flags", c.c_void_p),
    ("num_sbt_records", c.c_uint),
  ]


class _Instances(c.Structure):
  _fields_ = [("instances", c.c_uint64), ("count", c.c_uint), ("stride", c.c_uint)]


class _Input(c.Structure):
  class _Array(c.Union):
    _fields_ = [
      ("triangles", _Triangles),
      ("instances", _Instances),
      ("pad", c.c_char * 1024),
    ]

  _fields_ = [("type", c.c_int), ("array", _Array)]


class _BuildOptions(c.Structure):
  _fields_ = [
    ("flags", c.c_uint),
    ("operation", c.c_int),
    ("motion_keys", c.c_ushort),
    ("motion_flags", c.c_ushort),
    ("motion_begin", c.c_float),
    ("motion_end", c.c_float),
  ]


class _Sizes(c.Structure):
  _fields_ = [("output", c.c_size_t), ("temp", c.c_size_t), ("temp_update", c.c_size_t)]


class _PipelineOptions(c.Structure):
  _fields_ = [
    ("motion_blur", c.c_int),
    ("graph_flags", c.c_uint),
    ("payloads", c.c_int),
    ("attributes", c.c_int),
    ("exceptions", c.c_uint),
    ("params_name", c.c_char_p),
    ("primitives", c.c_uint),
    ("opacity_micromaps", c.c_int),
  ]


class _ProgramGroup(c.Structure):
  # A program group's kind, flags, and modules and entry names: one pair for a
  # ray generation or miss group, closest hit then any hit then intersection
  # for a hit group.
  _fields_ = [("kind", c.c_int), ("flags", c.c_uint), ("entries", c.c_void_p * 6)]


class _BindingTable(c.Structure):
  _fields_ = [
    ("raygen", c.c_uint64),
    ("exception", c.c_uint64),
    ("miss", c.c_uint64),
    ("miss_stride", c.c_uint),
    ("miss_count", c.c_uint),
    ("hitgroup", c.c_uint64),
    ("hitgroup_stride", c.c_uint),
    ("hitgroup_count", c.c_uint),
    ("callables", c.c_uint64),
    ("callables_stride", c.c_uint),
    ("callables_count", c.c_uint),
  ]


class _Api:
  """OptiX 8.0's functions, each raising on failure."""

  def __init__(self) -> None:
    library = c.CDLL("libnvoptix.so.1")
    table = (c.c_void_p * (_TABLE_SIZE // c.sizeof(c.c_void_p)))()
    query = library.optixQueryFunctionTable
    query.argtypes = [c.c_int, c.c_uint, _P, _P, _P, c.c_size_t]
    query.restype = c.c_int
    status = query(_ABI, 0, None, None, table, c.sizeof(table))
    if status:
      raise RuntimeError(f"this driver has no OptiX 8.0 (error {status})")
    self._name = c.CFUNCTYPE(c.c_char_p, c.c_int)(table[0])
    for name, (slot, arguments) in _FUNCTIONS.items():
      setattr(
        self, name, self._checked(name, c.CFUNCTYPE(c.c_int, *arguments)(table[slot]))
      )

  def _checked(self, name: str, function: Callable[..., int]) -> Callable[..., None]:
    def call(*arguments: object) -> None:
      status = function(*arguments)
      if status:
        logs = [
          a.value.decode() for a in arguments if isinstance(a, c.Array) and a.value
        ]
        raise RuntimeError(f"{name} failed: {self._name(status).decode()}", *logs)

    return call


def _address(x: c.Structure | c.Array | c.c_uint) -> int:
  return c.addressof(x)


def _aligned(size: int) -> int:
  return -(-size // _ACCEL_ALIGNMENT) * _ACCEL_ALIGNMENT


class Tracer:
  """Every part's triangles in an acceleration structure of their own, and the
  pipeline that traces ``tracer.cu``'s rays through scenes of them. Part ``k``
  is instance ``k``; view ``v`` sees the parts whose ``seen[v]`` is set, and a
  shadow every part."""

  def __init__(
    self,
    vertices: Sequence[Float32Array],
    faces: Sequence[Int32Array],
    seen: Sequence[Int32Array],
  ):
    if len(seen) > 7:
      raise ValueError("at most 7 views share a scene's visibility mask")
    self._device = wp.get_device()
    self._api = api = _Api()
    context = c.c_void_p()
    with wp.ScopedDevice(self._device):
      api.optixDeviceContextCreate(self._device.context, None, c.byref(context))
    self._context = context
    self._compile()
    # The parts' triangles stay put: tracer.cu reads them for its normals.
    self._points = [
      wp.array(np.asarray(v, np.float32), dtype=wp.vec3) for v in vertices
    ]
    self._faces = [wp.array(np.asarray(f, np.int32), dtype=wp.vec3i) for f in faces]
    self.points = wp.array([array.ptr for array in self._points], dtype=wp.uint64)
    self.faces = wp.array([array.ptr for array in self._faces], dtype=wp.uint64)
    self._parts = [
      self._part(p, f) for p, f in zip(self._points, self._faces, strict=True)
    ]
    masks = sum(np.asarray(s, np.uint32) << np.uint32(v) for v, s in enumerate(seen))
    self._template = np.zeros(len(vertices), _INSTANCE)
    self._template["id"] = np.arange(len(vertices))
    self._template["mask"] = masks + _SHADOW_MASK
    self._template["flags"] = _INSTANCE_DISABLE_ANYHIT
    self._template["handle"] = [handle for handle, _ in self._parts]
    self._instances = wp.zeros(0, dtype=wp.uint8)
    self._scenes = wp.zeros(0, dtype=wp.uint8)
    self._scene_temp = wp.zeros(0, dtype=wp.uint8)
    self._params = wp.zeros(0, dtype=wp.uint8)

  def _compile(self) -> None:
    api = self._api
    ptx = (Path(__file__).parent / "tracer.ptx").read_bytes()
    self._options = _PipelineOptions(
      graph_flags=_SINGLE_LEVEL_INSTANCING,
      payloads=3,
      attributes=2,
      params_name=b"params",
      primitives=_TRIANGLE_PRIMITIVES,
    )
    # OptiX reads these after _address returns, so each is held until then.
    module_options = (c.c_char * 40)()  # OptixModuleCompileOptions, all defaults
    group_options = (c.c_void_p * 1)()
    link_options = c.c_uint(1)  # the deepest trace: rays from ray generation only
    log = c.create_string_buffer(4096)
    size = c.c_size_t(len(log))
    module = c.c_void_p()
    with wp.ScopedDevice(self._device):
      api.optixModuleCreate(
        self._context,
        _address(module_options),
        _address(self._options),
        ptx,
        len(ptx),
        log,
        c.byref(size),
        c.byref(module),
      )
    self._module = module
    names = [
      b"__raygen__trace",
      b"__miss__nothing",
      b"__miss__lit",
      b"__closesthit__nearest",
    ]
    self._names = [c.create_string_buffer(name) for name in names]
    kinds = [_RAYGEN, _MISS, _MISS, _HITGROUP]
    groups = (_ProgramGroup * len(kinds))()
    for group, kind, name in zip(groups, kinds, self._names, strict=True):
      group.kind = kind
      group.entries[0] = module.value
      group.entries[1] = _address(name)
    self._groups = (c.c_void_p * len(kinds))()
    size.value = len(log)
    api.optixProgramGroupCreate(
      self._context,
      _address(groups),
      len(kinds),
      _address(group_options),
      log,
      c.byref(size),
      _address(self._groups),
    )
    pipeline = c.c_void_p()
    size.value = len(log)
    api.optixPipelineCreate(
      self._context,
      _address(self._options),
      _address(link_options),
      _address(self._groups),
      len(kinds),
      log,
      c.byref(size),
      c.byref(pipeline),
    )
    self._pipeline = pipeline
    records = np.zeros((len(kinds), _HEADER), np.uint8)
    for at, group in enumerate(self._groups):
      api.optixSbtRecordPackHeader(group, records[at].ctypes.data)
    self._records = wp.array(records.ravel(), dtype=wp.uint8)
    base = self._records.ptr
    self._table = _BindingTable(
      raygen=base,
      miss=base + _HEADER,
      miss_stride=_HEADER,
      miss_count=2,
      hitgroup=base + 3 * _HEADER,
      hitgroup_stride=_HEADER,
      hitgroup_count=1,
    )

  def _build(self, built: _Input, temp: wp.array, output: wp.array, at: int = 0) -> int:
    options = _BuildOptions(flags=_PREFER_FAST_TRACE, operation=_BUILD)
    handle = c.c_uint64()
    self._api.optixAccelBuild(
      self._context,
      wp.get_stream(self._device).cuda_stream,
      _address(options),
      _address(built),
      1,
      temp.ptr,
      temp.size,
      output.ptr + at,
      output.size - at,
      c.byref(handle),
      None,
      0,
    )
    return handle.value

  def _sizes(self, built: _Input) -> _Sizes:
    options = _BuildOptions(flags=_PREFER_FAST_TRACE, operation=_BUILD)
    sizes = _Sizes()
    self._api.optixAccelComputeMemoryUsage(
      self._context, _address(options), _address(built), 1, _address(sizes)
    )
    return sizes

  def _part(self, points: wp.array, faces: wp.array) -> tuple[int, wp.array]:
    vertex_buffers = (c.c_uint64 * 1)(points.ptr)
    flags = (c.c_uint * 1)(_DISABLE_ANYHIT)
    built = _Input(type=_TRIANGLES)
    built.array.triangles = _Triangles(
      vertex_buffers=_address(vertex_buffers),
      num_vertices=points.shape[0],
      vertex_format=_FLOAT3,
      vertex_stride=12,
      index_buffer=faces.ptr,
      num_triplets=faces.shape[0],
      index_format=_UNSIGNED_INT3,
      index_stride=12,
      flags=_address(flags),
      num_sbt_records=1,
    )
    sizes = self._sizes(built)
    temp = wp.empty(sizes.temp, dtype=wp.uint8)
    output = wp.empty(sizes.output, dtype=wp.uint8)
    with wp.ScopedDevice(self._device):
      handle = self._build(built, temp, output)
    return handle, output

  def scenes(self, position: Float32Array, rotation: Float32Array) -> list[int]:
    """Each scene's parts in their poses, ``(m, parts, 3)`` and ``(m, parts, 3,
    3)``: the handle of each scene's instances."""
    count, parts = position.shape[:2]
    instances = np.repeat(self._template[None], count, axis=0)
    instances["transform"] = np.concatenate(
      [rotation, position[..., None]], axis=-1
    ).reshape(count, parts, 12)
    built = _Input(type=_INSTANCES)
    built.array.instances = _Instances(count=parts)
    sizes = self._sizes(built)
    stride = _aligned(sizes.output)
    if instances.nbytes > self._instances.size:
      self._instances = wp.empty(instances.nbytes, dtype=wp.uint8)
      self._scenes = wp.empty(count * stride, dtype=wp.uint8)
      self._scene_temp = wp.empty(sizes.temp, dtype=wp.uint8)
    out = []
    with wp.ScopedDevice(self._device):
      self._instances[: instances.nbytes].assign(instances.view(np.uint8).ravel())
      for scene in range(count):
        built.array.instances.instances = (
          self._instances.ptr + scene * instances[0].nbytes
        )
        out.append(self._build(built, self._scene_temp, self._scenes, scene * stride))
    return out

  def launch(self, params: np.ndarray, rays: Sequence[int]) -> None:
    """Traces each of ``params``, a ``PARAMS`` array, over its count of
    ``rays``."""
    padded = np.zeros((len(params), _PARAMS_STRIDE), np.uint8)
    padded[:, : PARAMS.itemsize] = params.view(np.uint8).reshape(len(params), -1)
    if padded.size > self._params.size:
      self._params = wp.empty(padded.size, dtype=wp.uint8)
    with wp.ScopedDevice(self._device):
      self._params[: padded.size].assign(padded.ravel())
      stream = wp.get_stream(self._device).cuda_stream
      for at, count in enumerate(rays):
        self._api.optixLaunch(
          self._pipeline,
          stream,
          self._params.ptr + at * _PARAMS_STRIDE,
          PARAMS.itemsize,
          _address(self._table),
          count,
          1,
          1,
        )
