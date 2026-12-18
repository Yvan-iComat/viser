import * as THREE from "three";

/** One endpoint of an animated camera move, in the form camera-controls'
 * `lerp()` accepts: the orbit target plus the camera's spherical offset from
 * it (`[radius, phi, theta]`) in the controls' y-up orbit space. */
export type OrbitState = {
  target: [number, number, number];
  spherical: [number, number, number];
};

export type StandardView =
  "front" | "back" | "left" | "right" | "top" | "bottom" | "iso";

const ISO = 1 / Math.sqrt(3);

/** Predefined views, in the viser world frame with +Z up (CAD convention):
 * direction from the look-at point to the camera, and the world direction
 * that should point up on screen. MUST match `_STANDARD_CAMERA_VIEWS` in
 * `_viser.py` (both sides are pinned by tests against the same expected
 * screen axes). */
export const STANDARD_VIEWS: {
  [K in StandardView]: {
    label: string;
    /** World plane the view looks at, shown as a hint in the toolbar menu. */
    plane: string;
    toCamera: [number, number, number];
    screenUp: [number, number, number];
  };
} = {
  front: {
    label: "Front",
    plane: "XZ",
    toCamera: [0, -1, 0],
    screenUp: [0, 0, 1],
  },
  back: {
    label: "Back",
    plane: "XZ",
    toCamera: [0, 1, 0],
    screenUp: [0, 0, 1],
  },
  left: {
    label: "Left",
    plane: "YZ",
    toCamera: [-1, 0, 0],
    screenUp: [0, 0, 1],
  },
  right: {
    label: "Right",
    plane: "YZ",
    toCamera: [1, 0, 0],
    screenUp: [0, 0, 1],
  },
  top: { label: "Top", plane: "XY", toCamera: [0, 0, 1], screenUp: [0, 1, 0] },
  bottom: {
    label: "Bottom",
    plane: "XY",
    toCamera: [0, 0, -1],
    screenUp: [0, -1, 0],
  },
  iso: {
    label: "Isometric",
    plane: "",
    toCamera: [ISO, -ISO, ISO],
    screenUp: [0, 0, 1],
  },
};

/** Top/bottom views look straight along the +Z orbit axis, where the orbit
 * controls can't tell which way is "up" on screen; pitch the camera this many
 * radians toward the requested screen-up so it's unambiguous. Same value as
 * `_POLE_NUDGE_RAD` in `_viser.py`. */
const POLE_NUDGE_RAD = 1e-4;

/** Unit direction (viser world frame) from the look-at point to the camera
 * for a predefined view, nudged off the +Z orbit axis for top/bottom. */
export function standardViewDirection(view: StandardView): THREE.Vector3 {
  const { toCamera, screenUp } = STANDARD_VIEWS[view];
  const forward = new THREE.Vector3(...toCamera).negate();
  const forwardDotUp = forward.z;
  if (Math.abs(forwardDotUp) > 1 - 1e-9) {
    // Pitch about the camera's right axis: forward' = f cos(e) + u sin(e),
    // signed so world +Z lands on the positive screen-up side.
    const e = -Math.sign(forwardDotUp) * POLE_NUDGE_RAD;
    forward
      .multiplyScalar(Math.cos(e))
      .addScaledVector(new THREE.Vector3(...screenUp), Math.sin(e));
  }
  return forward.negate().normalize();
}

/** Smooth ease-in-out (cubic) on [0, 1]; inputs outside are clamped. */
export function easeInOutCubic(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

/** Signed difference `to - from` wrapped to (-PI, PI]: the shorter way
 * around the circle. */
export function shortestAngleDelta(from: number, to: number): number {
  const twoPi = 2 * Math.PI;
  let delta = (to - from) % twoPi;
  if (delta > Math.PI) delta -= twoPi;
  if (delta <= -Math.PI) delta += twoPi;
  return delta;
}

/** Start and end orbit states for animating a camera from one
 * position/target to another while orbiting around `up`.
 *
 * Interpolating these with camera-controls' `lerp()` moves the camera along
 * the orbit sphere (azimuth, polar angle and distance change together)
 * instead of cutting straight through the target. The end azimuth is
 * unwrapped onto the start's branch so the camera always takes the shorter
 * way around, however many turns the user has orbited before.
 *
 * All vectors are in three.js world coordinates; `up` need not be
 * normalized. */
export function computeOrbitTransition(
  up: THREE.Vector3,
  startPosition: THREE.Vector3,
  startTarget: THREE.Vector3,
  endPosition: THREE.Vector3,
  endTarget: THREE.Vector3,
): { start: OrbitState; end: OrbitState } {
  // Same orbit space camera-controls uses (see its updateCameraUp()): the
  // rotation taking `up` onto +Y.
  const yAxisUpSpace = new THREE.Quaternion().setFromUnitVectors(
    up.clone().normalize(),
    new THREE.Vector3(0, 1, 0),
  );
  const toSpherical = (position: THREE.Vector3, target: THREE.Vector3) =>
    new THREE.Spherical().setFromVector3(
      position.clone().sub(target).applyQuaternion(yAxisUpSpace),
    );
  const s0 = toSpherical(startPosition, startTarget);
  const s1 = toSpherical(endPosition, endTarget);
  const endTheta = s0.theta + shortestAngleDelta(s0.theta, s1.theta);
  return {
    start: {
      target: [startTarget.x, startTarget.y, startTarget.z],
      spherical: [s0.radius, s0.phi, s0.theta],
    },
    end: {
      target: [endTarget.x, endTarget.y, endTarget.z],
      spherical: [s1.radius, s1.phi, endTheta],
    },
  };
}
