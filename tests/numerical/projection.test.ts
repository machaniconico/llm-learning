import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  clampPitch,
  orbitCameraByKey,
  projectPoint,
} from "../../src/numerics/projection";

const VIEW = { cx: 100, cy: 80, scale: 50 };
const HALF_PI = Math.PI / 2;

describe("3D projection: documented rotation order", () => {
  it("looks along +y at yaw 0 and pitch 0: x goes right, z goes up", () => {
    const out = projectPoint({ x: 1, y: 2, z: 3 }, { yaw: 0, pitch: 0 }, VIEW);
    expect(out.x).toBeCloseTo(100 + 50 * 1, 12);
    expect(out.y).toBeCloseTo(80 - 50 * 3, 12);
    expect(out.depth).toBeCloseTo(2, 12);
  });

  it("rotates about z first (yaw)", () => {
    const out = projectPoint({ x: 1, y: 0, z: 0 }, { yaw: HALF_PI, pitch: 0 }, VIEW);
    expect(out.x).toBeCloseTo(100, 12);
    expect(out.y).toBeCloseTo(80, 12);
    expect(out.depth).toBeCloseTo(1, 12);
  });

  it("then tilts about the screen x axis (pitch)", () => {
    const out = projectPoint({ x: 0, y: 1, z: 0 }, { yaw: 0, pitch: HALF_PI }, VIEW);
    // y'' = y cos(psi) - z sin(psi) = 0, z'' = y sin(psi) + z cos(psi) = 1
    expect(out.x).toBeCloseTo(100, 12);
    expect(out.y).toBeCloseTo(80 - 50, 12);
    expect(out.depth).toBeCloseTo(0, 12);
  });

  it("matches the closed form for an arbitrary camera", () => {
    const p = { x: 0.3, y: -1.2, z: 2.5 };
    const yaw = 0.7;
    const pitch = -0.4;
    const x1 = p.x * Math.cos(yaw) - p.y * Math.sin(yaw);
    const y1 = p.x * Math.sin(yaw) + p.y * Math.cos(yaw);
    const y2 = y1 * Math.cos(pitch) - p.z * Math.sin(pitch);
    const z2 = y1 * Math.sin(pitch) + p.z * Math.cos(pitch);
    const out = projectPoint(p, { yaw, pitch }, VIEW);
    expect(out.x).toBeCloseTo(VIEW.cx + VIEW.scale * x1, 12);
    expect(out.y).toBeCloseTo(VIEW.cy - VIEW.scale * z2, 12);
    expect(out.depth).toBeCloseTo(y2, 12);
  });

  it("is a rigid rotation: the view-space norm never changes", () => {
    fc.assert(
      fc.property(
        fc.double({ min: -5, max: 5, noNaN: true }),
        fc.double({ min: -5, max: 5, noNaN: true }),
        fc.double({ min: -5, max: 5, noNaN: true }),
        fc.double({ min: -7, max: 7, noNaN: true }),
        fc.double({ min: -HALF_PI, max: HALF_PI, noNaN: true }),
        (x, y, z, yaw, pitch) => {
          const out = projectPoint({ x, y, z }, { yaw, pitch }, { cx: 0, cy: 0, scale: 1 });
          const viewNorm = Math.sqrt(out.x ** 2 + out.y ** 2 + out.depth ** 2);
          expect(Math.abs(viewNorm - Math.sqrt(x * x + y * y + z * z))).toBeLessThanOrEqual(1e-12);
        },
      ),
      { seed: 12, numRuns: 300 },
    );
  });

  it("scales and translates linearly with the view", () => {
    const p = { x: 1, y: 1, z: 1 };
    const a = projectPoint(p, { yaw: 0.2, pitch: 0.1 }, { cx: 0, cy: 0, scale: 1 });
    const b = projectPoint(p, { yaw: 0.2, pitch: 0.1 }, { cx: 10, cy: 20, scale: 4 });
    expect(b.x).toBeCloseTo(10 + 4 * a.x, 12);
    expect(b.y).toBeCloseTo(20 - 4 * -a.y, 12);
    expect(b.depth).toBeCloseTo(a.depth, 12);
  });
});

describe("camera controls", () => {
  it("clamps pitch to [-PI/2, PI/2]", () => {
    expect(clampPitch(0.3)).toBe(0.3);
    expect(clampPitch(10)).toBe(HALF_PI);
    expect(clampPitch(-10)).toBe(-HALF_PI);
    expect(clampPitch(HALF_PI)).toBe(HALF_PI);
  });

  it("maps arrow keys to yaw and pitch steps", () => {
    const start = { yaw: 0, pitch: 0 };
    const step = 0.1;
    expect(orbitCameraByKey(start, "ArrowLeft", step)).toEqual({ yaw: -0.1, pitch: 0 });
    expect(orbitCameraByKey(start, "ArrowRight", step)).toEqual({ yaw: 0.1, pitch: 0 });
    expect(orbitCameraByKey(start, "ArrowUp", step)).toEqual({ yaw: 0, pitch: 0.1 });
    expect(orbitCameraByKey(start, "ArrowDown", step)).toEqual({ yaw: 0, pitch: -0.1 });
  });

  it("defaults to a PI/36 step", () => {
    expect(orbitCameraByKey({ yaw: 0, pitch: 0 }, "ArrowRight").yaw).toBeCloseTo(Math.PI / 36, 14);
  });

  it("never lets pitch pass the poles, however long a key is held", () => {
    let camera = { yaw: 0, pitch: 0 };
    for (let i = 0; i < 500; i += 1) {
      camera = orbitCameraByKey(camera, "ArrowUp");
    }
    expect(camera.pitch).toBe(HALF_PI);
    for (let i = 0; i < 1000; i += 1) {
      camera = orbitCameraByKey(camera, "ArrowDown");
    }
    expect(camera.pitch).toBe(-HALF_PI);
  });

  it("returns an equal, fresh object for other keys", () => {
    const camera = { yaw: 0.4, pitch: -0.2 };
    const out = orbitCameraByKey(camera, "a");
    expect(out).toEqual(camera);
    expect(out).not.toBe(camera);
  });
});
