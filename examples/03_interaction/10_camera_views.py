"""Predefined camera views

Snap the camera to views aligned with the world frame's planes, with a short animation.

:meth:`viser.CameraHandle.set_view` moves a client's camera to a predefined view --
front, back, left, right, top, bottom, or isometric -- defined in the world frame
with +Z up. The client animates the move: the camera orbits to the new view with
ease-in-out timing, always the shorter way around. Mouse, wheel, or keyboard input
cancels the animation. For arbitrary poses, :meth:`viser.CameraHandle.animate_to`
plays the same animation.

The same views are built into the viewer: the cube button in the toolbar ("Orient
camera") opens a dropdown of them. Each pick is also reported to
:meth:`viser.ClientHandle.on_toolbar_action` as ``"view_<name>"``.

The object in this scene looks different from every direction, so each view is easy
to check:

* **Front** (looking along +Y at the XZ plane): an L shape -- tall tower on the left,
  red shaft sticking out to the right.
* **Back** (looking along -Y): the mirrored L, with the green dome in front.
* **Right** (looking along -X at the YZ plane): the red shaft end-on, as a disc.
* **Left** (looking along +X): the orange plate on the tower's face.
* **Top** (looking down -Z at the XY plane, +Y up on screen): the blue pin at the
  upper right, the shaft pointing right.
* **Bottom** (looking up +Z, -Y up on screen): the yellow L marker, only visible from
  below.

**Key features:**

* :meth:`viser.CameraHandle.set_view` for predefined, world-aligned views
* :meth:`viser.CameraHandle.animate_to` for animated moves to any pose
"""

from __future__ import annotations

import time

import numpy as np

import viser
import viser.transforms as tf

server = viser.ViserServer()
server.initial_camera.position = (4.5, -6.0, 4.0)
server.initial_camera.look_at = (0.0, 0.0, 0.5)

# World frame and its XY plane.
server.scene.add_frame("/world_axes", axes_length=1.5, axes_radius=0.02)
server.scene.add_grid("/grid", width=8.0, height=8.0, plane="xy")

# The test piece. It floats above the grid so its underside is visible.
GREY = (170, 170, 175)
server.scene.add_box(
    "/piece/body", color=GREY, dimensions=(2.0, 1.2, 0.6), position=(0.0, 0.0, 0.5)
)
# Tower on the -X end: an L shape seen from the front and back.
server.scene.add_box(
    "/piece/tower", color=GREY, dimensions=(0.6, 1.2, 1.2), position=(-0.7, 0.0, 1.4)
)
# Orange plate on the tower's -X face: identifies the left view.
server.scene.add_box(
    "/piece/left_plate",
    color=(255, 140, 0),
    dimensions=(0.02, 0.8, 1.2),
    position=(-1.01, 0.0, 1.1),
)
# Red shaft along +X, offset toward -Y: identifies the right view (end-on disc).
server.scene.add_cylinder(
    "/piece/shaft",
    radius=0.15,
    height=1.0,
    color=(220, 40, 40),
    wxyz=tf.SO3.from_y_radians(np.pi / 2.0).wxyz,
    position=(1.5, -0.3, 0.5),
)
# Green dome on the +Y face: identifies the back view.
server.scene.add_icosphere(
    "/piece/dome", radius=0.3, color=(40, 180, 60), position=(0.5, 0.6, 0.5)
)
# Blue pin on the top face, in the +X/+Y corner: identifies the top view.
server.scene.add_cylinder(
    "/piece/pin",
    radius=0.12,
    height=0.5,
    color=(40, 90, 230),
    position=(0.6, 0.3, 1.05),
)
# Yellow L marker on the underside: identifies the bottom view.
YELLOW = (240, 200, 0)
server.scene.add_box(
    "/piece/bottom_bar_x",
    color=YELLOW,
    dimensions=(1.4, 0.15, 0.02),
    position=(-0.1, -0.4, 0.19),
)
server.scene.add_box(
    "/piece/bottom_bar_y",
    color=YELLOW,
    dimensions=(0.15, 0.8, 0.02),
    position=(0.6, 0.0, 0.19),
)

# Center of the piece's bounding box, and a distance that frames it.
PIECE_CENTER = (0.0, 0.0, 1.0)
FRAMING_DISTANCE = 7.0

VIEWS = {
    "Front": "front",
    "Back": "back",
    "Left": "left",
    "Right": "right",
    "Top": "top",
    "Bottom": "bottom",
    "Iso": "iso",
}


@server.on_client_connect
def _(client: viser.ClientHandle) -> None:
    view_buttons = client.gui.add_button_group("View", options=list(VIEWS))
    duration = client.gui.add_slider(
        "Animation (s)", min=0.0, max=1.5, step=0.05, initial_value=0.35
    )
    recenter = client.gui.add_checkbox(
        "Recenter on piece",
        initial_value=True,
        hint="Look at the piece's center from a fixed distance. Off: keep the "
        "current look-at point and zoom.",
    )
    cycle = client.gui.add_button("Cycle all views")
    readout = client.gui.add_markdown("")

    def go_to(view: str) -> None:
        client.camera.set_view(
            view,  # type: ignore[arg-type]
            look_at=PIECE_CENTER if recenter.value else None,
            distance=FRAMING_DISTANCE if recenter.value else None,
            duration=duration.value,
        )

    @view_buttons.on_click
    def _(_) -> None:
        go_to(VIEWS[view_buttons.value])

    @cycle.on_click
    def _(_) -> None:
        cycle.disabled = True
        try:
            for view in VIEWS.values():
                go_to(view)
                time.sleep(duration.value + 0.8)
        finally:
            cycle.disabled = False

    @client.camera.on_update
    def _(camera: viser.CameraHandle) -> None:
        # Screen axes in the world frame: OpenCV camera convention, so +x is
        # right and -y is up on screen.
        R = tf.SO3(camera.wxyz).as_matrix()
        right, screen_up, forward = R[:, 0], -R[:, 1], R[:, 2]

        def fmt(v: np.ndarray) -> str:
            return "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"

        readout.content = (
            f"**Looking along** `{fmt(forward)}`  \n"
            f"**Screen right** `{fmt(right)}`  \n"
            f"**Screen up** `{fmt(screen_up)}`  \n"
            f"**Look-at** `{fmt(camera.look_at)}`"
        )


while True:
    time.sleep(10.0)
