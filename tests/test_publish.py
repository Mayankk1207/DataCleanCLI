import errno
from unittest.mock import Mock

import pytest

from dataclean import publish


@pytest.mark.parametrize("code", [errno.EINVAL, errno.EOPNOTSUPP, errno.EACCES])
def test_wsl_move(tmp_path, monkeypatch, code):
    src, dst = tmp_path / "stage", tmp_path / "run"
    monkeypatch.setattr(publish.sys, "platform", "linux")
    monkeypatch.setattr(publish.platform, "release", lambda: "microsoft-standard-WSL2")
    monkeypatch.setattr(publish.ctypes, "CDLL", Mock())
    monkeypatch.setattr(publish.ctypes, "get_errno", lambda: code)
    fallback = Mock()
    monkeypatch.setattr(publish, "move_windows_drive", fallback)
    if code == errno.EACCES:
        with pytest.raises(PermissionError):
            publish.move(src, dst)
        fallback.assert_not_called()
    else:
        publish.move(src, dst)
        fallback.assert_called_once_with(src, dst)
