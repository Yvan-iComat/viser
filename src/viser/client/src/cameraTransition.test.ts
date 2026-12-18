import { describe, expect, it } from "vitest";
import * as THREE from "three";
import {
  computeOrbitTransition,
  easeInOutCubic,
  shortestAngleDelta,
  STANDARD_VIEWS,
  StandardView,
  standardViewDirection,
} from "./cameraTransition";

const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

/** Camera position (three.js world) for an orbit state around `up`. */
const positionOf = (
  up: THREE.Vector3,
  state: { target: number[]; spherical: number[] },
) => {
  const [radius, phi, theta] = state.spherical;
  const inverse = new THREE.Quaternion()
    .setFromUnitVectors(up.clone().normalize(), v(0, 1, 0))
    .invert();
  return new THREE.Vector3()
    .setFromSphericalCoords(radius, phi, theta)
    .applyQuaternion(inverse)
    .add(v(state.target[0], state.target[1], state.target[2]));
};

describe("easeInOutCubic", () => {
  it("is pinned at the ends and symmetric about the middle", () => {
    expect(easeInOutCubic(0)).toBe(0);
    expect(easeInOutCubic(1)).toBe(1);
    expect(easeInOutCubic(0.5)).toBeCloseTo(0.5);
    expect(easeInOutCubic(0.25) + easeInOutCubic(0.75)).toBeCloseTo(1);
  });

  it("clamps out-of-range progress", () => {
    expect(easeInOutCubic(-1)).toBe(0);
    expect(easeInOutCubic(2)).toBe(1);
  });
});

describe("shortestAngleDelta", () => {
  it("takes the shorter way around", () => {
    expect(shortestAngleDelta(0, 0.5)).toBeCloseTo(0.5);
    expect(shortestAngleDelta(0.1, -0.1)).toBeCloseTo(-0.2);
    // 350 deg -> 10 deg is +20 deg, not -340 deg.
    const deg = Math.PI / 180;
    expect(shortestAngleDelta(350 * deg, 10 * deg)).toBeCloseTo(20 * deg);
    // Many accumulated turns are unwound.
    expect(shortestAngleDelta(6 * Math.PI + 0.1, 0.2)).toBeCloseTo(0.1);
  });

  it("stays within (-PI, PI]", () => {
    for (const [a, b] of [
      [0, Math.PI],
      [0, -Math.PI],
      [Math.PI, -Math.PI],
      [-3, 3],
    ]) {
      const d = shortestAngleDelta(a, b);
      expect(d).toBeGreaterThan(-Math.PI - 1e-12);
      expect(d).toBeLessThanOrEqual(Math.PI + 1e-12);
    }
  });
});

describe("computeOrbitTransition", () => {
  // viser's default three.js world: Z-up scene mapped so +Y is up.
  const up = v(0, 1, 0);

  it("round-trips the start and end poses", () => {
    const { start, end } = computeOrbitTransition(
      up,
      v(3, 2, 1),
      v(0, 0.5, 0),
      v(-1, 4, -2),
      v(1, 1, 1),
    );
    expect(positionOf(up, start).distanceTo(v(3, 2, 1))).toBeLessThan(1e-9);
    expect(positionOf(up, end).distanceTo(v(-1, 4, -2))).toBeLessThan(1e-9);
    expect(start.target).toEqual([0, 0.5, 0]);
    expect(end.target).toEqual([1, 1, 1]);
  });

  it("unwraps the end azimuth onto the start's branch", () => {
    // Start just left of the -Z axis, end just right of it: theta jumps
    // across +-PI, but the move should be a small turn, not a full spin.
    const { start, end } = computeOrbitTransition(
      up,
      v(-0.1, 0, -1),
      v(0, 0, 0),
      v(0.1, 0, -1),
      v(0, 0, 0),
    );
    expect(Math.abs(end.spherical[2] - start.spherical[2])).toBeLessThan(0.3);
  });

  it("works around a non-default up axis", () => {
    const tilted = v(0, 0, 1);
    const { start, end } = computeOrbitTransition(
      tilted,
      v(2, 0, 0),
      v(0, 0, 0),
      v(0, 0, 5),
      v(0, 0, 0),
    );
    // Looking straight down the up axis: polar angle 0.
    expect(end.spherical[1]).toBeCloseTo(0);
    expect(start.spherical[1]).toBeCloseTo(Math.PI / 2);
    expect(positionOf(tilted, end).distanceTo(v(0, 0, 5))).toBeLessThan(1e-9);
  });
});

describe("standardViewDirection", () => {
  // view -> (screen right, screen up) in the viser world frame; same table as
  // EXPECTED_SCREEN_AXES in tests/test_camera_views.py.
  const expected: Record<string, [number[], number[]]> = {
    front: [
      [1, 0, 0],
      [0, 0, 1],
    ],
    back: [
      [-1, 0, 0],
      [0, 0, 1],
    ],
    right: [
      [0, 1, 0],
      [0, 0, 1],
    ],
    left: [
      [0, -1, 0],
      [0, 0, 1],
    ],
    top: [
      [1, 0, 0],
      [0, 1, 0],
    ],
    bottom: [
      [1, 0, 0],
      [0, -1, 0],
    ],
  };

  for (const [view, [right, up]] of Object.entries(expected)) {
    it(`orients the ${view} view like the server`, () => {
      // Orient like three.js' Object3D.lookAt with world +Z as camera.up --
      // what the orbit controls do.
      const z = standardViewDirection(view as StandardView);
      const x = new THREE.Vector3().crossVectors(v(0, 0, 1), z).normalize();
      const y = new THREE.Vector3().crossVectors(z, x);
      expect(x.distanceTo(v(right[0], right[1], right[2]))).toBeLessThan(1e-3);
      expect(y.distanceTo(v(up[0], up[1], up[2]))).toBeLessThan(1e-3);
    });
  }

  it("returns unit vectors for every view", () => {
    for (const view of Object.keys(STANDARD_VIEWS) as StandardView[]) {
      expect(standardViewDirection(view).length()).toBeCloseTo(1);
    }
  });
});
