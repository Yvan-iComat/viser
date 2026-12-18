"""Camera navigation mode and trackpad speeds: per-client and server-wide."""

from __future__ import annotations

import math

import pytest

import viser
from viser import _messages
from viser._viser import CameraHandle

CameraNavigationMode = viser.CameraNavigationMode

# (CameraHandle attribute, ViserServer attribute, message class)
SPEED_SETTINGS = [
    pytest.param(
        "trackpad_orbit_speed",
        "camera_trackpad_orbit_speed",
        _messages.SetCameraTrackpadOrbitSpeedMessage,
        id="orbit",
    ),
    pytest.param(
        "trackpad_pan_speed",
        "camera_trackpad_pan_speed",
        _messages.SetCameraTrackpadPanSpeedMessage,
        id="pan",
    ),
]


class _RecordingConnection:
    def __init__(self) -> None:
        self.messages: list = []

    def queue_message(self, message) -> None:
        self.messages.append(message)


class _StubClient:
    def __init__(self) -> None:
        self._websock_connection = _RecordingConnection()
        self.camera = CameraHandle(self)  # type: ignore[arg-type]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    """A server whose broadcasts are recorded and whose only "connected"
    client is a stub (``server.stub_client``)."""
    server = viser.ViserServer(port=0, verbose=False)
    server.broadcast = []  # type: ignore[attr-defined]
    monkeypatch.setattr(
        server._connection,
        "queue_message",
        server.broadcast.append,  # type: ignore[attr-defined]
    )
    server.stub_client = _StubClient()  # type: ignore[attr-defined]
    monkeypatch.setattr(
        server,
        "get_clients",
        lambda: {0: server.stub_client},  # type: ignore[attr-defined]
    )
    try:
        yield server
    finally:
        server.stop()


def test_navigation_mode_enum_values() -> None:
    # The enum values are the wire format of SetCameraNavigationModeMessage.
    assert CameraNavigationMode.MOUSE.value == "mouse"
    assert CameraNavigationMode.TRACKPAD.value == "trackpad"


def test_client_navigation_mode_setter() -> None:
    client = _StubClient()
    handle = client.camera
    assert handle.navigation_mode is CameraNavigationMode.MOUSE

    with pytest.raises(ValueError, match="navigation mode"):
        handle.navigation_mode = "touchpad"  # type: ignore[assignment]
    assert client._websock_connection.messages == []

    handle.navigation_mode = CameraNavigationMode.TRACKPAD
    assert handle.navigation_mode is CameraNavigationMode.TRACKPAD
    (message,) = client._websock_connection.messages
    assert isinstance(message, _messages.SetCameraNavigationModeMessage)
    # Sent as the plain string value, not the enum member.
    assert type(message.mode) is str
    assert message.mode == "trackpad"

    # Re-assigning the current value is a no-op.
    handle.navigation_mode = CameraNavigationMode.TRACKPAD
    assert len(client._websock_connection.messages) == 1


def test_server_navigation_mode_broadcasts_and_updates_clients(server) -> None:
    client = server.stub_client
    client.camera._state.navigation_mode = CameraNavigationMode.TRACKPAD

    assert server.camera_navigation_mode is CameraNavigationMode.MOUSE
    with pytest.raises(ValueError, match="navigation mode"):
        server.camera_navigation_mode = "pen"
    assert server.broadcast == []

    # Assigning the server-wide value always broadcasts, even when it equals
    # the previous one, so it overrides per-client values.
    server.camera_navigation_mode = CameraNavigationMode.MOUSE
    assert server.camera_navigation_mode is CameraNavigationMode.MOUSE
    assert client.camera.navigation_mode is CameraNavigationMode.MOUSE
    (message,) = server.broadcast
    assert isinstance(message, _messages.SetCameraNavigationModeMessage)
    assert type(message.mode) is str
    assert message.mode == "mouse"


@pytest.mark.parametrize("attr, _server_attr, message_cls", SPEED_SETTINGS)
def test_client_trackpad_speed_setter(attr, _server_attr, message_cls) -> None:
    client = _StubClient()
    handle = client.camera
    assert getattr(handle, attr) == 1.0

    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="speed"):
            setattr(handle, attr, bad)
    assert client._websock_connection.messages == []

    setattr(handle, attr, 0.5)
    assert getattr(handle, attr) == 0.5
    (message,) = client._websock_connection.messages
    assert isinstance(message, message_cls)
    assert message.speed == 0.5

    # Re-assigning the current value is a no-op.
    setattr(handle, attr, 0.5)
    assert len(client._websock_connection.messages) == 1


@pytest.mark.parametrize("attr, server_attr, message_cls", SPEED_SETTINGS)
def test_server_trackpad_speed_broadcasts_and_updates_clients(
    server, attr, server_attr, message_cls
) -> None:
    assert getattr(server, server_attr) == 1.0
    with pytest.raises(ValueError, match="speed"):
        setattr(server, server_attr, 0.0)
    assert server.broadcast == []

    setattr(server, server_attr, 2.0)
    assert getattr(server, server_attr) == 2.0
    assert getattr(server.stub_client.camera, attr) == 2.0
    (message,) = server.broadcast
    assert isinstance(message, message_cls)
    assert message.speed == 2.0
