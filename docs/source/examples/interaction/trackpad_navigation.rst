Trackpad navigation
===================

Navigate the camera with a laptop touchpad instead of a mouse.

By default, the scroll wheel zooms the camera. On a touchpad that makes two-finger scrolling zoom too, which leaves no easy way to orbit or pan. Trackpad mode changes what wheel events do:

* **Two-finger scroll** orbits around the look-at point.
* **Shift + two-finger scroll** pans.
* **Pinch** zooms (Ctrl + mouse wheel does the same).

Dragging and touch-screen gestures are the same in both modes.

**Key features:**

* :class:`viser.CameraNavigationMode` for choosing mouse or trackpad navigation
* :attr:`viser.ViserServer.camera_navigation_mode` for setting the mode for all clients
* :attr:`viser.CameraHandle.navigation_mode` for setting it for a single client
* :attr:`viser.CameraHandle.trackpad_orbit_speed` and :attr:`viser.CameraHandle.trackpad_pan_speed` for tuning gesture speed

The server starts every client in trackpad mode. Each client then gets its own GUI controls to switch modes and tune the speeds, without affecting other clients.

**Source:** ``examples/03_interaction/09_trackpad_navigation.py``

.. figure:: ../../_static/examples/03_interaction_09_trackpad_navigation.png
   :width: 100%
   :alt: Trackpad navigation

Code
----

.. code-block:: python
   :linenos:

   import time
   
   import numpy as np
   
   import viser
   
   server = viser.ViserServer()
   
   # Server-wide defaults: apply to every client, including ones that connect later.
   server.camera_navigation_mode = viser.CameraNavigationMode.TRACKPAD
   server.camera_trackpad_orbit_speed = 0.5
   server.camera_trackpad_pan_speed = 1.0
   
   server.initial_camera.position = (6.0, -6.0, 4.0)
   server.initial_camera.look_at = (0.0, 0.0, 0.5)
   
   # A scene with some depth, so orbiting and panning are easy to see.
   server.scene.add_grid("/grid", width=12.0, height=12.0, cell_size=1.0)
   rng = np.random.default_rng(0)
   for i in range(12):
       angle = 2.0 * np.pi * i / 12
       height = rng.uniform(0.5, 2.5)
       server.scene.add_box(
           f"/boxes/{i}",
           dimensions=(0.6, 0.6, height),
           position=(3.0 * np.cos(angle), 3.0 * np.sin(angle), height / 2.0),
           color=rng.integers(60, 230, size=3),
       )
   server.scene.add_frame("/origin", axes_length=1.0, axes_radius=0.03)
   
   
   @server.on_client_connect
   def _(client: viser.ClientHandle) -> None:
       """Per-client controls: each client can pick its own mode and speeds."""
       camera = client.camera
   
       client.gui.add_markdown(
           "**Trackpad mode**\n\n"
           "- Two-finger scroll: orbit\n"
           "- Shift + two-finger scroll: pan\n"
           "- Pinch (or Ctrl + wheel): zoom"
       )
       mode = client.gui.add_dropdown(
           "Navigation",
           options=tuple(m.value for m in viser.CameraNavigationMode),
           initial_value=camera.navigation_mode.value,
       )
       orbit_speed = client.gui.add_slider(
           "Orbit speed",
           min=0.05,
           max=2.0,
           step=0.05,
           initial_value=camera.trackpad_orbit_speed,
       )
       pan_speed = client.gui.add_slider(
           "Pan speed",
           min=0.05,
           max=2.0,
           step=0.05,
           initial_value=camera.trackpad_pan_speed,
       )
   
       @mode.on_update
       def _(_) -> None:
           camera.navigation_mode = viser.CameraNavigationMode(mode.value)
           # The speeds only matter in trackpad mode.
           orbit_speed.disabled = pan_speed.disabled = (
               camera.navigation_mode is viser.CameraNavigationMode.MOUSE
           )
   
       @orbit_speed.on_update
       def _(_) -> None:
           camera.trackpad_orbit_speed = orbit_speed.value
   
       @pan_speed.on_update
       def _(_) -> None:
           camera.trackpad_pan_speed = pan_speed.value
   
   
   while True:
       time.sleep(10.0)
