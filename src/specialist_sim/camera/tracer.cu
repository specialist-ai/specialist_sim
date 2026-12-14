// kernels.trace on the RT cores: OptiX's traversal in place of the loop over
// parts, one launch per view of a scene. Part k is instance k. A primary ray
// sees the instances whose visibility mask holds its view's bit; a shadow ray
// sees every part. The shading, the shadow's offset and the integer sums are
// kernels.trace's. optix.py builds tracer.ptx from this file.

#include <optix.h>

// The bit of an instance's visibility mask that shadow rays test; bit v is view v's.
#define SHADOW_MASK 0x80u

// optix.PARAMS mirrors this layout.
struct Params {
  OptixTraversableHandle scene;
  const float3* bearings;
  const int* pixel;
  const float* rotation;  // the scene's parts, row-major 3 x 3 each
  const float3* const* points;
  const int3* const* faces;
  const float3* albedo;
  const int* part_body;
  int* image;
  int* body;
  unsigned int rays;
  unsigned int view_mask;
  float3 origin;
  float camera[9];
  float3 key_dir;
  float3 key_diffuse;
  float3 fill_dir;
  float3 fill_diffuse;
  float3 ambient;
};

extern "C" __constant__ Params params;

static __forceinline__ __device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __forceinline__ __device__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __forceinline__ __device__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
static __forceinline__ __device__ float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static __forceinline__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __forceinline__ __device__ float3 cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static __forceinline__ __device__ float3 normalize(float3 a) {
  const float length = sqrtf(dot(a, a));
  return length > 0.0f ? a * (1.0f / length) : a;
}
// Row-major 3 x 3 times a column.
static __forceinline__ __device__ float3 apply(const float* m, float3 v) {
  return make_float3(m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z,
                     m[6] * v.x + m[7] * v.y + m[8] * v.z);
}
static __forceinline__ __device__ float clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

extern "C" __global__ void __raygen__trace() {
  const unsigned int i = optixGetLaunchIndex().x;
  if (i >= params.rays) return;
  const float3 origin = params.origin;
  const float3 ray = apply(params.camera, params.bearings[i]);
  unsigned int along = __float_as_uint(0.0f), part = 0xffffffffu, face = 0;
  optixTrace(params.scene, origin, ray, 0.0f, 1e30f, 0.0f, params.view_mask, OPTIX_RAY_FLAG_DISABLE_ANYHIT,
             0, 1, 0, along, part, face);
  if (part == 0xffffffffu) return;
  const int p = params.pixel[i];
  const float t = __uint_as_float(along);
  const int3 corners = params.faces[part][face];
  const float3* points = params.points[part];
  const float3 a = points[corners.x];
  float3 normal = apply(params.rotation + 9 * part, normalize(cross(points[corners.y] - a, points[corners.z] - a)));
  if (dot(normal, ray) > 0.0f) normal = -normal;
  const float3 point = origin + ray * t;
  float3 light = params.ambient;
  float lambert = dot(normal, -params.key_dir);
  if (lambert > 0.0f) {
    // 1 mm off the surface, so a face cannot shade itself.
    unsigned int occluded = 1;
    optixTrace(params.scene, point + normal * 1.0e-3f, -params.key_dir, 0.0f, 1e30f, 0.0f, SHADOW_MASK,
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 1, occluded);
    if (!occluded) light = light + params.key_diffuse * lambert;
  }
  lambert = dot(normal, -params.fill_dir);
  if (lambert > 0.0f) light = light + params.fill_diffuse * lambert;
  const float3 albedo = params.albedo[part];
  const float3 shade = make_float3(albedo.x * light.x, albedo.y * light.y, albedo.z * light.z);
  atomicMax(params.body + p, params.part_body[part]);
  atomicAdd(params.image + 3 * p + 0, int(clamp01(shade.x) * 255.0f + 0.5f));
  atomicAdd(params.image + 3 * p + 1, int(clamp01(shade.y) * 255.0f + 0.5f));
  atomicAdd(params.image + 3 * p + 2, int(clamp01(shade.z) * 255.0f + 0.5f));
}

extern "C" __global__ void __closesthit__nearest() {
  optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_1(optixGetInstanceId());
  optixSetPayload_2(optixGetPrimitiveIndex());
}

extern "C" __global__ void __miss__nothing() {}

extern "C" __global__ void __miss__lit() { optixSetPayload_0(0); }
