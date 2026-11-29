/** Orbit projection for the 3D scene: turn the floor by `yaw`, squash depth, lift height. */
export const TILT = 0.56

export function projector(yaw: number, unit: number, ox: number, oy: number) {
  const a = (yaw * Math.PI) / 180
  const cos = Math.cos(a)
  const sin = Math.sin(a)
  return {
    /** Floor coordinates (grid units) plus a height in pixels -> screen pixels. */
    at: (x: number, y: number, z = 0): [number, number] => [
      ox + (x * cos - y * sin) * unit,
      oy + (x * sin + y * cos) * unit * TILT - z,
    ],
    /** Larger is nearer the viewer. */
    depth: (x: number, y: number) => x * sin + y * cos,
    /** Is a vertical face with floor normal (nx, ny) turned toward the viewer? */
    facing: (nx: number, ny: number) => nx * sin + ny * cos > 1e-6,
    sin,
    cos,
  }
}

export type Projector = ReturnType<typeof projector>

export const poly = (points: [number, number][]) => points.map((p) => p.map((v) => v.toFixed(1)).join(',')).join(' ')

/** An axis-aligned box on the floor: its visible side faces and its top. */
export function box(p: Projector, cx: number, cy: number, half: number, z0: number, z1: number) {
  const c: [number, number][] = [
    [cx - half, cy - half],
    [cx + half, cy - half],
    [cx + half, cy + half],
    [cx - half, cy + half],
  ]
  const normals: [number, number][] = [
    [0, -1],
    [1, 0],
    [0, 1],
    [-1, 0],
  ]
  const sides = normals.flatMap(([nx, ny], i) => {
    if (!p.facing(nx, ny)) return []
    const [a, b] = [c[i], c[(i + 1) % 4]]
    // Faces turned further sideways are drawn darker, which reads as light from the front.
    const shade = Math.abs(nx * p.cos - ny * p.sin)
    return [{ points: poly([p.at(...a, z0), p.at(...b, z0), p.at(...b, z1), p.at(...a, z1)]), shade }]
  })
  return { sides, top: poly(c.map((v) => p.at(...v, z1))) }
}
