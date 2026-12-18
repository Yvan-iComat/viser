"""Animated camera moves: CameraHandle.animate_to() and set_view()."""

from __future__ import annotations

import numpy as np
import pytest

from viser import _messages
from viser._viser import _STANDARD_CAMERA_VIEWS, CameraHandle


class _RecordingConnection:
    def __init__(self) -> None:
        self.messages: list = []

    def queue_message(self, message) -> None:
        self.messages.append(message)


class _StubClient:
    def __init__(self) -> None:
        self._websock_connection = _RecordingConnection()
        self.camera = CameraHandle(self)  # type: ignore[arg-type]
        # As if the client had reported its camera once.
        state = self.camera._state
        state.position = np.array([3.0, -4.0, 2.0])
        state.look_at = np.array([1.0, 0.0, 2.0])
        state.up_direction = np.array([0.0, 0.0, 1.0])
        state.wxyz = np.array([1.0, 0.0, 0.0, 0.0])
        state.update_timestamp = 1.0


def _last_animate(client: _StubClient) -> _messages.AnimateCameraMessage:
    message = client._websock_connection.messages[-1]
    assert isinstance(message, _messages.AnimateCameraMessage)
    return message


def _screen_axes(
    position: np.ndarray, look_at: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(screen right, screen up) of a camera oriented like three.js'
    ``Object3D.lookAt`` -- what the client's orbit controls do."""
    z = position - look_at
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    return x, np.cross(z, x)


# view -> (screen right, screen up) in the world frame.
EXPECTED_SCREEN_AXES = {
    "front": ((1, 0, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 0, 1)),
    "right": ((0, 1, 0), (0, 0, 1)),
    "left": ((0, -1, 0), (0, 0, 1)),
    "top": ((1, 0, 0), (0, 1, 0)),
    "bottom": ((1, 0, 0), (0, -1, 0)),
}


def test_animate_to_defaults_to_current_pose() -> None:
    client = _StubClient()
    client.camera.animate_to(position=(0.0, 0.0, 10.0))
    message = _last_animate(client)
    assert message.position == (0.0, 0.0, 10.0)
    assert message.look_at == (1.0, 0.0, 2.0)
    assert message.up_direction == (0.0, 0.0, 1.0)
    assert message.duration == pytest.approx(0.35)


def test_animate_to_does_not_touch_server_state() -> None:
    # The server state follows the client's camera reports instead.
    client = _StubClient()
    client.camera.animate_to(position=(0.0, 0.0, 10.0), look_at=(0.0, 0.0, 0.0))
    np.testing.assert_allclose(client.camera.position, [3.0, -4.0, 2.0])
    np.testing.assert_allclose(client.camera.look_at, [1.0, 0.0, 2.0])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"position": (1.0, 0.0, 2.0)}, "zero look distance"),
        ({"up_direction": (0.0, 0.0, 0.0)}, "nonzero"),
        ({"position": (np.nan, 0.0, 0.0)}, "finite"),
        ({"look_at": (1.0, 2.0)}, "3 finite"),
        ({"duration": -0.1}, "duration"),
        ({"duration": float("inf")}, "duration"),
    ],
)
def test_animate_to_validates(kwargs: dict, match: str) -> None:
    client = _StubClient()
    with pytest.raises(ValueError, match=match):
        client.camera.animate_to(**kwargs)
    assert client._websock_connection.messages == []


def test_view_table_matches_expectations() -> None:
    assert set(_STANDARD_CAMERA_VIEWS) == set(EXPECTED_SCREEN_AXES) | {"iso"}


@pytest.mark.parametrize("view", sorted(EXPECTED_SCREEN_AXES))
def test_set_view_orientation(view: str) -> None:
    client = _StubClient()
    client.camera.set_view(view, duration=0.0)  # type: ignore[arg-type]
    message = _last_animate(client)
    position = np.array(message.position)
    look_at = np.array(message.look_at)
    up = np.array(message.up_direction)

    # Orbit axis is world +Z, look-at and distance are kept.
    np.testing.assert_allclose(up, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(look_at, [1.0, 0.0, 2.0])
    assert np.linalg.norm(position - look_at) == pytest.approx(np.sqrt(20.0))
    assert message.duration == 0.0

    # The resulting image is aligned with the world planes, including the
    # top/bottom views that look straight down the orbit axis.
    right, screen_up = _screen_axes(position, look_at, up)
    expected_right, expected_up = EXPECTED_SCREEN_AXES[view]
    np.testing.assert_allclose(right, expected_right, atol=1e-3)
    np.testing.assert_allclose(screen_up, expected_up, atol=1e-3)


def test_set_view_iso_and_overrides() -> None:
    client = _StubClient()
    client.camera.set_view("iso", look_at=(0.0, 0.0, 0.0), distance=3.0)
    message = _last_animate(client)
    np.testing.assert_allclose(message.look_at, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        message.position, 3.0 * np.array([1.0, -1.0, 1.0]) / np.sqrt(3.0)
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"view": "diagonal"}, "Unknown camera view"),
        ({"view": "top", "distance": 0.0}, "distance"),
        ({"view": "top", "distance": float("nan")}, "distance"),
    ],
)
def test_set_view_validates(kwargs: dict, match: str) -> None:
    client = _StubClient()
    with pytest.raises(ValueError, match=match):
        client.camera.set_view(**kwargs)
    assert client._websock_connection.messages == []


def test_animate_message_is_transient() -> None:
    # A view change is a one-off command for one client: never replayed to
    # late joiners or recorded into scene serializations.
    assert _messages.AnimateCameraMessage.include_in_scene_serialization is False
