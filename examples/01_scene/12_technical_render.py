"""Technical render

Draw meshes like a technical drawing: white surfaces with crisp black edges.

This example demonstrates :meth:`viser.SceneApi.configure_technical_render`.
The lines are computed from the mesh geometry: creases and open borders are
always drawn, and curved surfaces get a silhouette where they turn away from
the camera. Surfaces can be drawn in plain unlit white, shaded only by the
ambient occlusion, which is drawn while the camera is at rest.
"""

import time

import numpy as np

import viser


def plate_with_hole(
    size: float = 1.0,
    thickness: float = 0.25,
    hole_center: tuple[float, float] = (0.22, -0.12),
    hole_radius: float = 0.16,
    segments: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """A square plate with a round through hole, as (vertices, faces)."""
    half = size / 2.0
    center = np.array(hole_center)
    # Rays from the hole center, including the ones through the plate corners.
    corners = np.array([[half, half], [-half, half], [-half, -half], [half, -half]])
    corner_angles = np.arctan2(*(corners - center).T[::-1])
    angles = np.sort(
        np.concatenate(
            [np.linspace(-np.pi, np.pi, segments, endpoint=False), corner_angles]
        )
    )
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    inner = center + hole_radius * directions
    # Where each ray leaves the square.
    with np.errstate(divide="ignore"):
        reach = np.min(
            np.where(
                directions > 0,
                (half - center) / directions,
                np.where(directions < 0, (-half - center) / directions, np.inf),
            ),
            axis=1,
        )
    outer = center + reach[:, None] * directions

    n = len(angles)

    def ring(points: np.ndarray, z: float) -> np.ndarray:
        return np.concatenate([points, np.full((n, 1), z)], axis=1)

    # Rings: inner top, outer top, inner bottom, outer bottom.
    vertices = np.concatenate(
        [
            ring(inner, thickness),
            ring(outer, thickness),
            ring(inner, 0.0),
            ring(outer, 0.0),
        ]
    )
    i = np.arange(n)
    j = (i + 1) % n

    def quads(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])

    faces = np.concatenate(
        [
            quads(i, i + n, j + n, j),  # Top.
            quads(i + 2 * n, j + 2 * n, j + 3 * n, i + 3 * n),  # Bottom.
            quads(i, j, j + 2 * n, i + 2 * n),  # Hole wall.
            quads(i + n, i + 3 * n, j + 3 * n, j + n),  # Outer walls.
        ]
    )
    return vertices.astype(np.float32), faces.astype(np.uint32)


def main() -> None:
    server = viser.ViserServer()
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(dark_mode=False)

    white = (255, 255, 255)
    vertices, faces = plate_with_hole()
    server.scene.add_mesh_simple(
        "/plate",
        vertices,
        faces,
        color=white,
        smooth_shading=True,
        crease_angle=np.deg2rad(30.0),
    )
    server.scene.add_cylinder(
        "/cylinder",
        radius=0.15,
        height=0.5,
        color=white,
        position=(-0.9, 0.0, 0.25),
        radial_segments=64,
    )
    server.scene.add_icosphere(
        "/sphere", radius=0.25, subdivisions=4, color=white, position=(0.0, 0.9, 0.25)
    )
    server.scene.add_box(
        "/box", dimensions=(0.3, 0.3, 0.3), color=white, position=(0.9, 0.9, 0.15)
    )

    with server.gui.add_folder("Technical render"):
        edges = server.gui.add_checkbox("Edges", True)
        silhouettes = server.gui.add_checkbox("Silhouettes", True)
        edge_width = server.gui.add_slider("Edge width", 0.5, 5.0, 0.25, 1.5)
        edge_color = server.gui.add_rgb("Edge color", (0, 0, 0))
        crease_angle = server.gui.add_slider("Crease angle (deg)", 1.0, 90.0, 1.0, 30.0)
        ground_shadow = server.gui.add_checkbox("Ground shadow", False)
        shadow_opacity = server.gui.add_slider("Shadow opacity", 0.0, 1.0, 0.05, 0.25)
        white_surfaces = server.gui.add_checkbox("White surfaces", True)
        ambient_occlusion = server.gui.add_checkbox("Ambient occlusion", True)
        ao_radius = server.gui.add_slider("AO radius", 0.02, 1.0, 0.02, 0.25)
        ao_intensity = server.gui.add_slider("AO intensity", 0.0, 2.0, 0.05, 1.0)

    def update(_: object = None) -> None:
        server.scene.configure_technical_render(
            edges=edges.value,
            silhouettes=silhouettes.value,
            edge_color=edge_color.value,
            edge_width=edge_width.value,
            crease_angle=float(np.deg2rad(crease_angle.value)),
            surface_color=(255, 255, 255) if white_surfaces.value else None,
            ground_shadow=ground_shadow.value,
            ground_shadow_opacity=shadow_opacity.value,
            ambient_occlusion=ambient_occlusion.value,
            ao_radius=ao_radius.value,
            ao_intensity=ao_intensity.value,
        )

    for handle in (
        edges,
        silhouettes,
        edge_width,
        edge_color,
        crease_angle,
        white_surfaces,
        ground_shadow,
        shadow_opacity,
        ambient_occlusion,
        ao_radius,
        ao_intensity,
    ):
        handle.on_update(update)
    update()

    while True:
        time.sleep(10.0)


if __name__ == "__main__":
    main()
