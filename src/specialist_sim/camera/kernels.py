"""Rays shaded by a key light with a shadow and a flat fill, summed per pixel. A
ray that strikes nothing takes the sky's color."""

import warp as wp


@wp.func
def misses(
  center: wp.vec3, radius: float, origin: wp.vec3, ray: wp.vec3, best: float
) -> bool:
  """Whether the ray ``origin + t * ray`` meets the ball at ``center`` of
  ``radius`` at no ``t`` in ``[0, best)``, the only hits a mesh query counts."""
  to_center = center - origin
  length = wp.dot(ray, ray)
  along = wp.dot(to_center, ray) / length
  gap = to_center - ray * along
  inside = radius * radius - wp.dot(gap, gap)
  if inside < 0.0:
    return True
  half = wp.sqrt(inside / length)
  return along + half < 0.0 or along - half >= best


@wp.func
def nearest(
  meshes: wp.array(dtype=wp.uint64),
  position: wp.array(dtype=wp.vec3),
  rotation: wp.array(dtype=wp.mat33),
  radius: wp.array(dtype=float),
  seen: wp.array(dtype=wp.int32),
  origin: wp.vec3,
  ray: wp.vec3,
):
  """The closest part a ray strikes: which, how far, and the world normal."""
  best = float(wp.inf)
  struck = int(-1)
  normal = wp.vec3(0.0, 0.0, 0.0)
  for part in range(meshes.shape[0]):
    if seen[part] == 0:
      continue
    # Skip a part the ray cannot strike nearer than the best before querying it.
    if misses(position[part], radius[part], origin, ray, best):
      continue
    to_part = wp.transpose(rotation[part])
    hit = wp.mesh_query_ray(
      meshes[part], to_part * (origin - position[part]), to_part * ray, best
    )
    if hit.result and hit.t < best:
      best = hit.t
      struck = part
      normal = rotation[part] * hit.normal
  return struck, best, normal


@wp.func
def shadowed(
  meshes: wp.array(dtype=wp.uint64),
  position: wp.array(dtype=wp.vec3),
  rotation: wp.array(dtype=wp.mat33),
  radius: wp.array(dtype=float),
  origin: wp.vec3,
  ray: wp.vec3,
) -> bool:
  for part in range(meshes.shape[0]):
    if misses(position[part], radius[part], origin, ray, float(wp.inf)):
      continue
    to_part = wp.transpose(rotation[part])
    if wp.mesh_query_ray_anyhit(
      meshes[part], to_part * (origin - position[part]), to_part * ray, wp.inf
    ):
      return True
  return False


@wp.func
def backdrop(sky: wp.array2d(dtype=wp.vec3), ray: wp.vec3) -> wp.vec3:
  """The sky's color toward ``ray``, in the world frame. The sky is unlit and
  equirectangular: its rows run from straight up (+z) to straight down, its
  columns once around z from -x."""
  rows = sky.shape[0]
  columns = sky.shape[1]
  ahead = wp.normalize(ray)
  polar = wp.acos(wp.clamp(ahead[2], -1.0, 1.0))
  azimuth = wp.atan2(ahead[1], ahead[0])
  row = wp.min(int(polar / wp.pi * float(rows)), rows - 1)
  column = wp.min(int((azimuth / (2.0 * wp.pi) + 0.5) * float(columns)), columns - 1)
  return sky[row, column]


@wp.kernel
def trace(
  meshes: wp.array(dtype=wp.uint64),
  position: wp.array(dtype=wp.vec3),
  rotation: wp.array(dtype=wp.mat33),
  radius: wp.array(dtype=float),
  seen: wp.array(dtype=wp.int32),
  origin: wp.vec3,
  camera: wp.mat33,
  bearings: wp.array(dtype=wp.vec3),
  pixel: wp.array(dtype=wp.int32),
  albedo: wp.array(dtype=wp.vec3),
  part_body: wp.array(dtype=wp.int32),
  key_dir: wp.vec3,
  key_diffuse: wp.vec3,
  fill_dir: wp.vec3,
  fill_diffuse: wp.vec3,
  ambient: wp.vec3,
  sky: wp.array2d(dtype=wp.vec3),
  image: wp.array(dtype=wp.int32),
  body: wp.array(dtype=wp.int32),
):
  i = wp.tid()
  ray = camera * bearings[i]
  struck, along, normal = nearest(meshes, position, rotation, radius, seen, origin, ray)
  p = pixel[i]
  shade = backdrop(sky, ray)
  if struck >= 0:
    if wp.dot(normal, ray) > 0.0:
      normal = -normal
    point = origin + ray * along
    light = ambient
    lambert = wp.dot(normal, -key_dir)
    if lambert > 0.0:
      # 1 mm off the surface, so a face cannot shade itself.
      if not shadowed(
        meshes, position, rotation, radius, point + normal * 1.0e-3, -key_dir
      ):
        light += key_diffuse * lambert
    lambert = wp.dot(normal, -fill_dir)
    if lambert > 0.0:
      light += fill_diffuse * lambert
    shade = wp.cw_mul(albedo[struck], light)
    wp.atomic_max(body, p, part_body[struck])
  for channel in range(3):
    wp.atomic_add(
      image, p * 3 + channel, wp.int32(wp.clamp(shade[channel], 0.0, 1.0) * 255.0 + 0.5)
    )


@wp.kernel
def mean(
  total: wp.array2d(dtype=wp.int32), rays: int, image: wp.array2d(dtype=wp.uint8)
):
  """Each channel's sum over its pixel's ``rays`` rays, rounded to their mean."""
  frame, i = wp.tid()
  image[frame, i] = wp.uint8((total[frame, i] + rays // 2) // rays)
