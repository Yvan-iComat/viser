/** Wheel-event routing for the "trackpad" camera navigation mode.
 *
 * Browsers deliver touchpad gestures as `wheel` events: two-finger scroll
 * carries `deltaX`/`deltaY`, and pinch carries `ctrlKey = true` (Chrome, Edge,
 * Firefox). camera-controls maps every wheel event to a single action, so in
 * trackpad mode SynchronizedCameraControls intercepts the non-pinch events
 * and routes them here, while pinch falls through to camera-controls' native
 * dolly. */

export type TrackpadWheelAction =
  | { kind: "passthrough" }
  | { kind: "rotate" | "truck"; dx: number; dy: number };

type WheelLike = Pick<
  WheelEvent,
  "deltaX" | "deltaY" | "deltaMode" | "ctrlKey" | "shiftKey"
>;

// `WheelEvent.DOM_DELTA_*`, inlined so this module has no DOM dependency.
const DOM_DELTA_LINE = 1;
const DOM_DELTA_PAGE = 2;
// Pixels per line for `DOM_DELTA_LINE` events (Firefox with a mouse wheel).
const LINE_HEIGHT_PX = 16;

/** Normalize wheel deltas to pixels. */
export function wheelDeltaToPixels(
  event: WheelLike,
  pageHeight: number,
): [number, number] {
  const scale =
    event.deltaMode === DOM_DELTA_LINE
      ? LINE_HEIGHT_PX
      : event.deltaMode === DOM_DELTA_PAGE
        ? pageHeight
        : 1;
  return [event.deltaX * scale, event.deltaY * scale];
}

/** Decide what a wheel event does in trackpad mode.
 *
 * - pinch (`ctrlKey`): passthrough, so camera-controls dollies natively.
 * - Shift + scroll: truck (pan).
 * - scroll: rotate (orbit).
 */
export function classifyTrackpadWheel(
  event: WheelLike,
  pageHeight: number,
): TrackpadWheelAction {
  if (event.ctrlKey) return { kind: "passthrough" };
  const [dx, dy] = wheelDeltaToPixels(event, pageHeight);
  return { kind: event.shiftKey ? "truck" : "rotate", dx, dy };
}
