export interface Vec3 {
  x: number;
  y: number;
  z: number;
}
export interface Camera {
  yaw: number;
  pitch: number;
}
export interface View {
  cx: number;
  cy: number;
  scale: number;
}
export const clampPitch = (p: number) =>
  Math.max(-Math.PI / 2, Math.min(Math.PI / 2, p));
export function projectPoint(
  { x, y, z }: Vec3,
  { yaw: a, pitch: b }: Camera,
  { cx, cy, scale }: View,
) {
  const u = x * Math.cos(a) - y * Math.sin(a),
    v = x * Math.sin(a) + y * Math.cos(a);
  return {
    x: cx + scale * u,
    y: cy - scale * (v * Math.sin(b) + z * Math.cos(b)),
    depth: v * Math.cos(b) - z * Math.sin(b),
  };
}
export function orbitCameraByKey(
  { yaw, pitch }: Camera,
  key: string,
  step = Math.PI / 36,
) {
  return {
    yaw: yaw + (key === "ArrowRight" ? step : key === "ArrowLeft" ? -step : 0),
    pitch: clampPitch(
      pitch + (key === "ArrowUp" ? step : key === "ArrowDown" ? -step : 0),
    ),
  };
}
