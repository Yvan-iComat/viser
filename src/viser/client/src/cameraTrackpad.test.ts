import { describe, expect, it } from "vitest";
import { classifyTrackpadWheel, wheelDeltaToPixels } from "./cameraTrackpad";

const wheel = (
  overrides: Partial<{
    deltaX: number;
    deltaY: number;
    deltaMode: number;
    ctrlKey: boolean;
    shiftKey: boolean;
  }> = {},
) => ({
  deltaX: 0,
  deltaY: 0,
  deltaMode: 0,
  ctrlKey: false,
  shiftKey: false,
  ...overrides,
});

describe("wheelDeltaToPixels", () => {
  it("keeps pixel deltas unchanged", () => {
    expect(wheelDeltaToPixels(wheel({ deltaX: 3, deltaY: -4 }), 500)).toEqual([
      3, -4,
    ]);
  });

  it("scales line deltas", () => {
    expect(wheelDeltaToPixels(wheel({ deltaY: 2, deltaMode: 1 }), 500)).toEqual(
      [0, 32],
    );
  });

  it("scales page deltas by the page height", () => {
    expect(wheelDeltaToPixels(wheel({ deltaX: 1, deltaMode: 2 }), 500)).toEqual(
      [500, 0],
    );
  });
});

describe("classifyTrackpadWheel", () => {
  it("passes pinch (ctrlKey) through to camera-controls", () => {
    expect(
      classifyTrackpadWheel(wheel({ deltaY: 5, ctrlKey: true }), 500),
    ).toEqual({ kind: "passthrough" });
  });

  it("orbits on plain two-finger scroll", () => {
    expect(classifyTrackpadWheel(wheel({ deltaX: 2, deltaY: 7 }), 500)).toEqual(
      { kind: "rotate", dx: 2, dy: 7 },
    );
  });

  it("pans on Shift + scroll", () => {
    expect(
      classifyTrackpadWheel(
        wheel({ deltaX: 2, deltaY: 7, shiftKey: true }),
        500,
      ),
    ).toEqual({ kind: "truck", dx: 2, dy: 7 });
  });

  it("treats Ctrl+Shift as pinch", () => {
    expect(
      classifyTrackpadWheel(
        wheel({ deltaY: 7, ctrlKey: true, shiftKey: true }),
        500,
      ),
    ).toEqual({ kind: "passthrough" });
  });
});
