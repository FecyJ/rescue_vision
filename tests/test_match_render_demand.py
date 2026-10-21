from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rescue_vision.app.cluster_breakup import RemotePerceptionTransport
from rescue_vision.app.match_runtime import _update_match_render_demand


@pytest.mark.parametrize("local_preview, remote_state, expected", [
    (False, None, False), (False, False, False), (False, True, True),
    (True, None, True), (True, False, True), (True, True, True),
])
def test_match_renders_only_for_main_preview_or_connected_remote(local_preview, remote_state, expected):
    renderer = MagicMock()
    remote = None if remote_state is None else SimpleNamespace(connected=remote_state)
    _update_match_render_demand(renderer, local_preview=local_preview, remote_transport=remote)
    renderer.set_render_enabled.assert_called_once_with(expected)


def test_remote_disconnect_or_publisher_failure_removes_render_demand_and_is_still_reported():
    transport = RemotePerceptionTransport.__new__(RemotePerceptionTransport)
    from threading import Lock
    transport._lock = Lock()
    transport._started = True
    transport._worker_error = None
    transport._publisher = MagicMock()
    transport._connection = MagicMock()
    transport._localization_publisher = None
    assert transport.connected
    transport._connection.check_health.side_effect = RuntimeError("remote disconnected")
    assert not transport.connected
    transport._publisher.check_health.side_effect = RuntimeError("remote disconnected")
    with pytest.raises(RuntimeError, match="remote disconnected"):
        transport.check_health()
    transport._connection.check_health.side_effect = None
    transport._publisher._raise_worker_error.side_effect = RuntimeError("JPEG encoder failed")
    assert not transport.connected
    transport._publisher = None
    assert not transport.connected
