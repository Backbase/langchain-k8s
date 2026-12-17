"""Unit tests for KubernetesSandbox with mocked SandboxClient."""

from __future__ import annotations

import re
import shlex
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from deepagents.backends.protocol import ExecuteResponse
from deepagents.backends.sandbox import BaseSandbox

from langchain_k8s import KubernetesSandbox, SandboxdBackend, create_kubernetes_sandbox
from tests.conftest import FakeExecutionResult, file_entry, make_mock_client, sandbox_request_error

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextmanager
def _sandboxd(**overrides: object) -> Iterator[tuple[SandboxdBackend, MagicMock]]:
    """Yield a ``SandboxdBackend`` whose client stays patched for the whole call."""
    mock_client = make_mock_client()
    defaults: dict[str, object] = {"warmpool_name": "sandboxd-pool", "namespace": "ns"}
    defaults.update(overrides)
    with patch("k8s_agent_sandbox.SandboxClient", return_value=mock_client):
        sb = SandboxdBackend(**defaults)  # type: ignore[arg-type]
        try:
            yield sb, mock_client._mock_sandbox_handle
        finally:
            if sb._started:
                sb.stop()


def _sample_tree(path: str, timeout: float = 60) -> list[object]:
    """A small tree used by the glob and grep tests."""
    del timeout
    tree: dict[str, list[object]] = {
        "": [
            file_entry("top.py", modified=datetime(2026, 1, 3, tzinfo=UTC)),
            file_entry("notes.txt", modified=datetime(2026, 1, 4, tzinfo=UTC)),
            file_entry("big.py", size=2_000_000, modified=datetime(2026, 1, 5, tzinfo=UTC)),
            file_entry("src", entry_type="directory"),
            file_entry(".hidden", entry_type="directory"),
        ],
        "src": [file_entry("app", entry_type="directory")],
        "src/app": [file_entry("main.py", modified=datetime(2026, 1, 1, tzinfo=UTC))],
        ".hidden": [file_entry("x.py", modified=datetime(2026, 1, 2, tzinfo=UTC))],
    }
    return tree[path]


def _sample_bytes(path: str, timeout: float = 60) -> bytes:
    """File bodies matching :func:`_sample_tree`."""
    del timeout
    bodies = {
        "top.py": b"hello\nhello\n",
        "notes.txt": b"hello\n",
        "big.py": b"hello\n",
        "src/app/main.py": b"no\n",
        ".hidden/x.py": b"\xff",
    }
    return bodies[path]


def _make_sandbox(**overrides: object) -> tuple[KubernetesSandbox, MagicMock, MagicMock]:
    """Create a KubernetesSandbox with a mocked SDK client.

    Returns (sandbox, client_mock, sandbox_handle_mock).
    """
    mock_client = make_mock_client()
    defaults = {
        "warmpool_name": "test-pool",
        "namespace": "test-ns",
    }
    defaults.update(overrides)  # type: ignore[arg-type]
    with patch("k8s_agent_sandbox.SandboxClient", return_value=mock_client):
        sb = KubernetesSandbox(**defaults)  # type: ignore[arg-type]
    return sb, mock_client, mock_client._mock_sandbox_handle


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_not_started_on_init(self) -> None:
        sb, _, _ = _make_sandbox()
        assert not sb._started
        assert sb._client is None
        assert sb._sandbox is None

    def test_stores_config(self) -> None:
        sb, _, _ = _make_sandbox(
            warmpool_name="my-tpl",
            namespace="my-ns",
            api_url="http://localhost:8080",
            server_port=9999,
            reuse_sandbox=False,
            max_output_size=512,
            command_timeout=30,
        )
        assert sb._warmpool_name == "my-tpl"
        assert sb._namespace == "my-ns"
        assert sb._api_url == "http://localhost:8080"
        assert sb._server_port == 9999
        assert sb._reuse_sandbox is False
        assert sb._max_output_size == 512
        assert sb._command_timeout == 30


# ---------------------------------------------------------------------------
# id property
# ---------------------------------------------------------------------------


class TestId:
    def test_id_before_start_returns_uuid(self) -> None:
        sb, _, _ = _make_sandbox()
        id_val = sb.id
        assert isinstance(id_val, str)
        assert len(id_val) > 0

    def test_id_after_start_returns_claim_name(self) -> None:
        mock = make_mock_client(claim_name="my-claim-123")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            assert sb.id == "my-claim-123"
            sb.stop()

    def test_id_stable_before_start(self) -> None:
        sb, _, _ = _make_sandbox()
        first = sb.id
        second = sb.id
        assert first == second  # same value both times


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_start_creates_client(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            assert sb._started
            assert sb._sandbox is not None
            mock.create_sandbox.assert_called_once()
            sb.stop()

    def test_start_is_idempotent(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            sb.start()  # second call should be no-op
            mock.create_sandbox.assert_called_once()
            sb.stop()

    def test_stop_destroys_sandbox(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            sb.stop()
            assert not sb._started
            assert sb._client is None
            mock.delete_sandbox.assert_called_once()

    def test_stop_is_idempotent(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            sb.stop()
            sb.stop()  # no error on second call
            mock.delete_sandbox.assert_called_once()

    def test_context_manager(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            with KubernetesSandbox(warmpool_name="t", namespace="n") as sb:
                assert sb._started
            assert not sb._started
            mock.create_sandbox.assert_called_once()
            mock.delete_sandbox.assert_called_once()

    def test_stop_tolerates_exit_errors(self) -> None:
        mock = make_mock_client()
        mock.delete_sandbox.side_effect = RuntimeError("cleanup boom")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            sb.stop()  # should not raise
            assert not sb._started


# ---------------------------------------------------------------------------
# execute()
# ---------------------------------------------------------------------------


class TestExecute:
    def test_basic_execute(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stdout="hello\n", exit_code=0))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            resp = sb.execute("echo hello")
            assert isinstance(resp, ExecuteResponse)
            assert resp.output == "hello\n"
            assert resp.exit_code == 0
            assert resp.truncated is False
            sb.stop()

    def test_execute_combines_stdout_stderr(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stdout="out", stderr="err", exit_code=1))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            resp = sb.execute("bad-cmd")
            assert "out" in resp.output
            assert "err" in resp.output
            assert resp.exit_code == 1
            sb.stop()

    def test_execute_only_stderr(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stdout="", stderr="error msg", exit_code=2))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            resp = sb.execute("fail")
            assert resp.output == "error msg"
            sb.stop()

    def test_execute_truncation(self) -> None:
        big_output = "x" * 2000
        mock = make_mock_client(run_result=FakeExecutionResult(stdout=big_output, exit_code=0))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", max_output_size=100)
            resp = sb.execute("big")
            assert resp.truncated is True
            assert len(resp.output) == 100
            sb.stop()

    def test_execute_no_truncation_when_under_limit(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stdout="short", exit_code=0))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", max_output_size=100)
            resp = sb.execute("short")
            assert resp.truncated is False
            sb.stop()

    def test_execute_lazy_starts_sandbox(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            assert not sb._started
            sb.execute("echo lazy")
            assert sb._started
            sb.stop()

    def test_execute_passes_timeout(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", command_timeout=42)
            sb.execute("echo hi")
            handle.commands.run.assert_called_once_with("sh -c 'echo hi'", timeout=42)
            sb.stop()


# ---------------------------------------------------------------------------
# Auto-reconnect (reuse_sandbox=True)
# ---------------------------------------------------------------------------


class TestAutoReconnect:
    def test_reconnects_on_connection_error(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        call_count = 0

        def flaky_run(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("sandbox died")
            return FakeExecutionResult(stdout="recovered", exit_code=0)

        handle.commands.run = flaky_run
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", reuse_sandbox=True)
            resp = sb.execute("cmd")
            assert resp.output == "recovered"
            sb.stop()

    def test_no_reconnect_when_reuse_false(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        handle.commands.run.side_effect = ConnectionError("sandbox died")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", reuse_sandbox=False)
            with pytest.raises(ConnectionError, match="sandbox died"):
                sb.execute("cmd")
            sb.stop()


# ---------------------------------------------------------------------------
# upload_files()
# ---------------------------------------------------------------------------


class TestUploadFiles:
    def test_upload_single_file(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("/tmp/hello.txt", b"world")])
            assert len(results) == 1
            assert results[0].path == "/tmp/hello.txt"
            assert results[0].error is None
            # Verify run() was called with a base64 command
            cmd = handle.commands.run.call_args[0][0]
            assert "base64 -d" in cmd
            assert "/tmp/hello.txt" in cmd
            sb.stop()

    def test_upload_multiple_files(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            files = [
                ("/a.txt", b"aaa"),
                ("/b.txt", b"bbb"),
                ("/c.txt", b"ccc"),
            ]
            results = sb.upload_files(files)
            assert len(results) == 3
            assert all(r.error is None for r in results)
            sb.stop()

    def test_upload_invalid_path(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("relative/path.txt", b"data")])
            assert results[0].error == "invalid_path"
            # run() should not have been called for the file (only for lazy init)
            sb.stop()

    def test_upload_empty_path(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("", b"data")])
            assert results[0].error == "invalid_path"
            sb.stop()

    def test_upload_permission_denied(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stderr="sh: Permission denied", exit_code=1))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("/root/secret.txt", b"data")])
            assert results[0].error == "permission_denied"
            sb.stop()

    def test_upload_is_directory(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stderr="Is a directory", exit_code=1))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("/tmp/", b"data")])
            assert results[0].error == "is_directory"
            sb.stop()

    def test_upload_partial_success(self) -> None:
        """First file succeeds, second fails."""
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        call_count = 0

        def run_effect(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                return FakeExecutionResult(stderr="Permission denied", exit_code=1)
            return FakeExecutionResult(exit_code=0)

        handle.commands.run = run_effect
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("/a.txt", b"ok"), ("/b.txt", b"fail")])
            assert results[0].error is None
            assert results[1].error == "permission_denied"
            sb.stop()

    def test_upload_small_file_is_single_command(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.upload_files([("/tmp/small.txt", b"x" * 1000)])
            cmds = [c[0][0] for c in handle.commands.run.call_args_list]
            assert len(cmds) == 1
            assert ".b64part" not in cmds[0]
            sb.stop()

    def test_upload_large_file_is_chunked_under_arg_limit(self) -> None:
        import base64 as b64

        content = bytes(range(256)) * 1200  # ~300 KB, ~410 KB of base64
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("/tmp/big.bin", content)])
            assert results[0].error is None
            cmds = [c[0][0] for c in handle.commands.run.call_args_list]
            assert len(cmds) > 3
            assert all(len(c.encode()) < 128 * 1024 for c in cmds)
            inner = [shlex.split(c)[2] for c in cmds]
            chunks = [m.group(1) for c in inner if (m := re.search(r"printf '%s' '([A-Za-z0-9+/=]+)' >>", c))]
            assert b64.b64decode("".join(chunks)) == content
            assert "base64 -d /tmp/big.bin.b64part > /tmp/big.bin" in inner[-1]
            sb.stop()

    def test_upload_large_file_cleans_up_on_failure(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        cmds: list[str] = []

        def run_effect(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            cmds.append(cmd)
            if ">>" in cmd and len(cmds) == 3:
                return FakeExecutionResult(stderr="No space left on device", exit_code=1)
            return FakeExecutionResult(exit_code=0)

        handle.commands.run = run_effect
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.upload_files([("/tmp/big.bin", b"y" * 300_000)])
            assert results[0].error is not None
            assert "rm -f /tmp/big.bin.b64part" in cmds[-1]
            assert not any("base64 -d" in c for c in cmds)
            sb.stop()


# ---------------------------------------------------------------------------
# download_files()
# ---------------------------------------------------------------------------


class TestDownloadFiles:
    def test_download_single_file(self) -> None:
        import base64 as b64

        encoded = b64.b64encode(b"file content here").decode("ascii")
        mock = make_mock_client(run_result=FakeExecutionResult(stdout=encoded + "\n", exit_code=0))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["/tmp/test.txt"])
            assert len(results) == 1
            assert results[0].path == "/tmp/test.txt"
            assert results[0].content == b"file content here"
            assert results[0].error is None
            sb.stop()

    def test_download_file_not_found(self) -> None:
        mock = make_mock_client(
            run_result=FakeExecutionResult(
                stderr="base64: /nonexistent.txt: No such file or directory",
                exit_code=1,
            )
        )
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["/nonexistent.txt"])
            assert results[0].content is None
            assert results[0].error == "file_not_found"
            sb.stop()

    def test_download_permission_denied(self) -> None:
        mock = make_mock_client(
            run_result=FakeExecutionResult(
                stderr="base64: /root/secret: Permission denied",
                exit_code=1,
            )
        )
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["/root/secret"])
            assert results[0].error == "permission_denied"
            sb.stop()

    def test_download_is_directory(self) -> None:
        mock = make_mock_client(
            run_result=FakeExecutionResult(
                stderr="base64: /tmp/: Is a directory",
                exit_code=1,
            )
        )
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["/tmp/"])
            assert results[0].error == "is_directory"
            sb.stop()

    def test_download_invalid_path(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["relative.txt"])
            assert results[0].error == "invalid_path"
            assert results[0].content is None
            sb.stop()

    def test_download_multiple_files(self) -> None:
        import base64 as b64

        call_count = 0

        def run_effect(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return FakeExecutionResult(stdout=b64.b64encode(b"aaa").decode() + "\n", exit_code=0)
            return FakeExecutionResult(stdout=b64.b64encode(b"bbb").decode() + "\n", exit_code=0)

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        handle.commands.run = run_effect
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["/a.txt", "/b.txt"])
            assert results[0].content == b"aaa"
            assert results[1].content == b"bbb"
            sb.stop()

    def test_download_partial_success(self) -> None:
        import base64 as b64

        call_count = 0

        def run_effect(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return FakeExecutionResult(stdout=b64.b64encode(b"ok").decode() + "\n", exit_code=0)
            return FakeExecutionResult(stderr="No such file or directory", exit_code=1)

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        handle.commands.run = run_effect
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            results = sb.download_files(["/a.txt", "/missing.txt"])
            assert results[0].error is None
            assert results[1].error == "file_not_found"
            sb.stop()


# ---------------------------------------------------------------------------
# reuse_sandbox strategies
# ---------------------------------------------------------------------------


class TestReuseSandbox:
    def test_reuse_true_keeps_same_client(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", reuse_sandbox=True)
            sb.execute("echo 1")
            client_after_first = sb._client
            sb.execute("echo 2")
            assert sb._client is client_after_first
            sb.stop()

    def test_reuse_false_can_restart(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", reuse_sandbox=False)
            sb.start()
            sb.stop()
            sb.start()  # should work fine after stop
            assert sb._started
            sb.stop()


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


class TestThreadSafety:
    def test_concurrent_execute_starts_once(self) -> None:
        mock = make_mock_client()
        enter_count = 0
        original_enter = mock.create_sandbox

        def counting_enter(*args: object, **kwargs: object) -> MagicMock:
            nonlocal enter_count
            enter_count += 1
            return original_enter(*args, **kwargs)

        mock.create_sandbox = counting_enter

        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            errors: list[Exception] = []

            def worker() -> None:
                try:
                    sb.execute("echo thread")
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=worker) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert not errors
            assert enter_count == 1
            sb.stop()

    def test_sequential_execute_reuses_sandbox(self) -> None:
        """Multiple sequential execute() calls reuse the same sandbox."""
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        call_count = 0

        def counting_run(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            nonlocal call_count
            call_count += 1
            return FakeExecutionResult(stdout=f"call-{call_count}", exit_code=0)

        handle.commands.run = counting_run

        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            r1 = sb.execute("echo 1")
            r2 = sb.execute("echo 2")
            r3 = sb.execute("echo 3")
            assert r1.output == "call-1"
            assert r2.output == "call-2"
            assert r3.output == "call-3"
            # __enter__ called only once
            mock.create_sandbox.assert_called_once()
            sb.stop()

    def test_concurrent_mixed_operations_start_once(self) -> None:
        """execute(), upload_files(), download_files() all lazy-init the same sandbox."""
        import base64 as b64

        mock = make_mock_client(
            run_result=FakeExecutionResult(stdout=b64.b64encode(b"data").decode() + "\n", exit_code=0)
        )
        enter_count = 0
        original_enter = mock.create_sandbox

        def counting_enter(*args: object, **kwargs: object) -> MagicMock:
            nonlocal enter_count
            enter_count += 1
            return original_enter(*args, **kwargs)

        mock.create_sandbox = counting_enter

        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            errors: list[Exception] = []

            def exec_worker() -> None:
                try:
                    sb.execute("echo mixed")
                except Exception as e:
                    errors.append(e)

            def upload_worker() -> None:
                try:
                    sb.upload_files([("/tmp/test.txt", b"content")])
                except Exception as e:
                    errors.append(e)

            def download_worker() -> None:
                try:
                    sb.download_files(["/tmp/test.txt"])
                except Exception as e:
                    errors.append(e)

            threads = [
                threading.Thread(target=exec_worker),
                threading.Thread(target=exec_worker),
                threading.Thread(target=upload_worker),
                threading.Thread(target=upload_worker),
                threading.Thread(target=download_worker),
                threading.Thread(target=download_worker),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert not errors
            assert enter_count == 1
            sb.stop()

    def test_concurrent_stop_is_safe(self) -> None:
        """Multiple threads calling stop() concurrently doesn't double-destroy."""
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            errors: list[Exception] = []

            def stop_worker() -> None:
                try:
                    sb.stop()
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=stop_worker) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert not errors
            assert not sb._started
            mock.delete_sandbox.assert_called_once()


# ---------------------------------------------------------------------------
# Client creation kwargs
# ---------------------------------------------------------------------------


class TestClientCreation:
    def test_passes_gateway_config(self) -> None:
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(
                warmpool_name="tpl",
                namespace="ns",
                gateway_name="my-gw",
                gateway_namespace="gw-ns",
            )
            sb.start()
            MockClient.assert_called_once()
            config = MockClient.call_args[1]["connection_config"]
            assert config.gateway_name == "my-gw"
            assert config.gateway_namespace == "gw-ns"
            sb.stop()

    def test_passes_api_url_config(self) -> None:
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(
                warmpool_name="tpl",
                namespace="ns",
                api_url="http://localhost:8080",
            )
            sb.start()
            config = MockClient.call_args[1]["connection_config"]
            assert config.api_url == "http://localhost:8080"
            assert not hasattr(config, "gateway_name")
            sb.stop()

    def test_passes_server_port(self) -> None:
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(
                warmpool_name="tpl",
                namespace="ns",
                server_port=9999,
            )
            sb.start()
            config = MockClient.call_args[1]["connection_config"]
            assert config.server_port == 9999
            sb.stop()


# ---------------------------------------------------------------------------
# allow_prefixes policy hook
# ---------------------------------------------------------------------------


class TestAllowPrefixes:
    def test_default_allow_prefixes_is_none(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._allow_prefixes is None

    def test_allow_prefixes_none_allows_all_writes(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.write("/etc/test.txt", "content")
            handle.commands.run.assert_called()
            sb.stop()

    def test_allow_prefixes_blocks_path_outside_list(self) -> None:
        sb, _, mock = _make_sandbox(allow_prefixes=["/workspace/"])
        result = sb.write("/etc/passwd", "malicious content")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()

    def test_allow_prefixes_allows_path_under_prefix(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", allow_prefixes=["/workspace/"])
            sb.write("/workspace/main.py", "print('hi')")
            handle.commands.run.assert_called()
            sb.stop()

    def test_allow_prefixes_multiple_prefixes(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", allow_prefixes=["/workspace/", "/tmp/"])
            sb.write("/workspace/main.py", "content")
            handle.commands.run.assert_called()
            handle.commands.run.reset_mock()
            sb.write("/tmp/data.txt", "content")
            handle.commands.run.assert_called()
            # But /etc/ should be blocked.
            result = sb.write("/etc/test.txt", "content")
            assert result.error is not None
            assert "not under any allowed prefix" in result.error
            sb.stop()

    def test_edit_denied_by_allow_prefixes(self) -> None:
        sb, _, mock = _make_sandbox(allow_prefixes=["/workspace/"])
        result = sb.edit("/etc/hosts", "old", "new")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()

    def test_edit_allowed_by_allow_prefixes(self) -> None:
        # BaseSandbox.edit() expects the execute output to be a number (replacement count).
        mock = make_mock_client(run_result=FakeExecutionResult(stdout="1", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", allow_prefixes=["/workspace/"])
            sb.edit("/workspace/test.txt", "old", "new")
            handle.commands.run.assert_called()
            sb.stop()

    def test_allow_prefix_normalization_adds_trailing_slash(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", allow_prefixes=["/workspace"])
            # "/workspace" should be normalized to "/workspace/".
            sb.write("/workspace/file.txt", "data")
            handle.commands.run.assert_called()
            sb.stop()

    def test_allow_prefixes_stored_as_tuple(self) -> None:
        sb, _, _ = _make_sandbox(allow_prefixes=["/a/", "/b"])
        assert isinstance(sb._allow_prefixes, tuple)
        assert sb._allow_prefixes == ("/a/", "/b/")


# ---------------------------------------------------------------------------
# virtual_mode + root_dir
# ---------------------------------------------------------------------------


class TestVirtualMode:
    # -- Defaults and construction --

    def test_virtual_mode_default_is_false(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._virtual_mode is False

    def test_root_dir_default_when_virtual_mode_true(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True)
        assert sb._root_dir == "/tmp"

    def test_root_dir_custom_when_virtual_mode_true(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/home/agent")
        assert sb._root_dir == "/home/agent"

    def test_root_dir_none_when_virtual_mode_false(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=False)
        assert sb._root_dir is None

    # -- Path resolution --

    def test_path_resolution_anchors_under_root_dir(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        resolved = sb._resolve_virtual_path("/src/main.py")
        assert resolved == "/workspace/src/main.py"

    def test_path_resolution_relative_path(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        resolved = sb._resolve_virtual_path("src/main.py")
        assert resolved == "/workspace/src/main.py"

    def test_path_traversal_blocked(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        with pytest.raises(ValueError, match="Path traversal not allowed"):
            sb._resolve_virtual_path("../../etc/passwd")

    def test_tilde_path_blocked(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        with pytest.raises(ValueError, match="Path traversal not allowed"):
            sb._resolve_virtual_path("~/.bashrc")

    def test_path_resolution_disabled_when_virtual_mode_false(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=False)
        resolved = sb._resolve_virtual_path("/etc/passwd")
        assert resolved == "/etc/passwd"

    # -- read() resolves paths --

    def test_read_resolves_path(self) -> None:
        import base64 as b64

        mock = make_mock_client(run_result=FakeExecutionResult(stdout="     1\tline1", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.read("/src/main.py")
            cmd = handle.commands.run.call_args[0][0]
            # BaseSandbox base64-encodes paths in shell commands
            encoded_path = b64.b64encode(b"/workspace/src/main.py").decode()
            assert encoded_path in cmd
            sb.stop()

    def test_read_returns_error_on_traversal(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = sb.read("../../etc/passwd")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error

    # -- write() resolves paths --

    def test_write_resolves_path(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.write("/src/main.py", "print('hi')")
            # write() resolves the path then delegates to upload_files via super().
            # The shell command should contain the resolved path exactly once.
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace/src/main.py" in cmd
            # Must NOT double-resolve (no /workspace/workspace/)
            assert "/workspace/workspace/" not in cmd
            sb.stop()

    def test_write_returns_error_on_traversal(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = sb.write("../../etc/passwd", "bad")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error

    # -- edit() resolves paths --

    def test_edit_resolves_path(self) -> None:
        import base64 as b64
        import json

        mock = make_mock_client(run_result=FakeExecutionResult(stdout="1", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.edit("/src/main.py", "old", "new")
            # edit() sends a base64-encoded JSON payload via stdin heredoc.
            cmd = handle.commands.run.call_args[0][0]
            payload_b64 = cmd.split("__DEEPAGENTS_EDIT_EOF__")[1].strip().strip("'\"")
            payload = json.loads(b64.b64decode(payload_b64).decode())
            assert payload["path"] == "/workspace/src/main.py"
            sb.stop()

    def test_edit_returns_error_on_traversal(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = sb.edit("../../etc/passwd", "old", "new")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error

    # -- ls() resolves paths --

    def test_ls_resolves_path(self) -> None:
        import base64 as b64

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.ls("/src")
            cmd = handle.commands.run.call_args[0][0]
            encoded_path = b64.b64encode(b"/workspace/src").decode()
            assert encoded_path in cmd
            sb.stop()

    def test_ls_returns_error_on_traversal(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = sb.ls("../../etc")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error

    # -- glob() resolves paths --

    def test_glob_resolves_path(self) -> None:
        import base64 as b64

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.glob("*.py", "/src")
            # glob uses base64-encoded path — verify the call was made with
            # the resolved path by checking the base64-encoded value in the command.
            assert handle.commands.run.called
            raw_cmd = handle.commands.run.call_args[0][0]
            # The resolved path "/workspace/src" is base64-encoded in the command.
            assert b64.b64encode(b"/workspace/src").decode() in raw_cmd
            sb.stop()

    def test_glob_returns_error_on_traversal(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = sb.glob("*.py", "../../etc")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error

    # -- grep() resolves paths --

    def test_grep_resolves_path(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.grep("TODO", "/src")
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace/src" in cmd
            sb.stop()

    def test_grep_defaults_to_root_dir_when_path_none(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.grep("TODO")
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace" in cmd
            sb.stop()

    def test_grep_returns_error_on_traversal(self) -> None:
        sb, _, _ = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        # grep with traversal path should return GrepResult with error.
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb2 = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            result = sb2.grep("TODO", "../../etc")
            assert result.error is not None
            assert "Path traversal not allowed" in result.error
            sb2.stop()

    def test_grep_forwards_max_count(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.grep("TODO", "/src", max_count=3)
            cmd = handle.commands.run.call_args[0][0]
            # deepagents stops one record past the cap so truncation is detectable.
            assert "head -n 4" in cmd
            sb.stop()

    def test_glob_none_path_uses_root_dir_in_virtual_mode(self) -> None:
        import base64 as b64

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.glob("*.py")
            raw_cmd = handle.commands.run.call_args[0][0]
            assert b64.b64encode(b"/workspace").decode() in raw_cmd
            sb.stop()

    def test_glob_none_path_searches_filesystem_root(self) -> None:
        import base64 as b64

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.glob("*.py")
            raw_cmd = handle.commands.run.call_args[0][0]
            assert b64.b64encode(b"/").decode() in raw_cmd
            sb.stop()

    # -- delete() applies the same policy as write/edit --

    def test_delete_denied_by_allow_prefixes(self) -> None:
        sb, _, mock = _make_sandbox(allow_prefixes=["/workspace/"])
        result = sb.delete("/etc/passwd")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()

    def test_delete_allowed_by_allow_prefixes(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", allow_prefixes=["/workspace/"])
            result = sb.delete("/workspace/main.py")
            assert result.error is None
            cmd = handle.commands.run.call_args[0][0]
            assert "rm -rf" in cmd
            assert "/workspace/main.py" in cmd
            sb.stop()

    def test_delete_resolves_path(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            sb.delete("/src/main.py")
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace/src/main.py" in cmd
            assert "/workspace/workspace/" not in cmd
            sb.stop()

    def test_delete_returns_error_on_traversal(self) -> None:
        sb, _, mock = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = sb.delete("../../etc/passwd")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error
        mock.commands.run.assert_not_called()

    # -- upload_files() resolves paths --

    def test_upload_resolves_path(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            results = sb.upload_files([("/src/test.txt", b"data")])
            assert results[0].error is None
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace/src/test.txt" in cmd
            sb.stop()

    def test_upload_blocks_traversal(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            results = sb.upload_files([("../../etc/passwd", b"bad")])
            assert results[0].error == "invalid_path"
            sb.stop()

    def test_upload_always_uses_shell_regardless_of_virtual_mode(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True)
            results = sb.upload_files([("/src/test.txt", b"data")])
            assert results[0].error is None
            # Upload should use run() (shell), not client.write().
            handle.commands.run.assert_called()
            cmd = handle.commands.run.call_args[0][0]
            assert "base64 -d" in cmd
            handle.files.write.assert_not_called()
            sb.stop()

    # -- download_files() --

    def test_shell_download_when_virtual_mode_false(self) -> None:
        import base64 as b64

        encoded = b64.b64encode(b"shell content").decode("ascii")
        mock = make_mock_client(run_result=FakeExecutionResult(stdout=encoded + "\n", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=False)
            results = sb.download_files(["/tmp/test.txt"])
            assert results[0].content == b"shell content"
            # Verify shell command was used (via run).
            cmd = handle.commands.run.call_args[0][0]
            assert "base64" in cmd
            sb.stop()

    def test_shell_download_when_virtual_mode_true(self) -> None:
        """download_files() always uses shell-based download, even in virtual mode.

        The k8s-agent-sandbox runtime restricts native /download to
        /app, making it incompatible with arbitrary absolute paths.
        """
        import base64 as b64

        encoded = b64.b64encode(b"shell content").decode("ascii")
        mock = make_mock_client(run_result=FakeExecutionResult(stdout=encoded + "\n", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            results = sb.download_files(["/src/test.txt"])
            assert results[0].content == b"shell content"
            assert results[0].error is None
            cmd = handle.commands.run.call_args[0][0]
            assert "base64" in cmd
            assert "/workspace/src/test.txt" in cmd
            handle.files.read.assert_not_called()
            sb.stop()

    def test_download_file_not_found_virtual_mode(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stderr="No such file or directory", exit_code=1))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True)
            results = sb.download_files(["/missing.txt"])
            assert results[0].content is None
            assert results[0].error == "file_not_found"
            sb.stop()

    def test_download_permission_denied_virtual_mode(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stderr="Permission denied", exit_code=1))
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True)
            results = sb.download_files(["/secret.txt"])
            assert results[0].content is None
            assert results[0].error == "permission_denied"
            sb.stop()

    def test_download_relative_path_resolved_in_virtual_mode(self) -> None:
        import base64 as b64

        encoded = b64.b64encode(b"resolved content").decode("ascii")
        mock = make_mock_client(run_result=FakeExecutionResult(stdout=encoded + "\n", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True)
            results = sb.download_files(["relative.txt"])
            # In virtual mode, relative paths get "/" prepended, resolving to
            # /tmp/relative.txt which is a valid absolute path.
            assert results[0].error is None
            assert results[0].content == b"resolved content"
            cmd = handle.commands.run.call_args[0][0]
            assert "/tmp/relative.txt" in cmd
            sb.stop()

    def test_download_blocks_traversal_virtual_mode(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            results = sb.download_files(["../../etc/passwd"])
            assert results[0].error == "invalid_path"
            assert results[0].content is None
            sb.stop()

    def test_download_multiple_files_virtual_mode(self) -> None:
        import base64 as b64

        call_count = 0

        def run_effect(cmd: str, timeout: int = 60) -> FakeExecutionResult:
            nonlocal call_count
            call_count += 1
            return FakeExecutionResult(
                stdout=b64.b64encode(f"content-{call_count}".encode()).decode() + "\n", exit_code=0
            )

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        handle.commands.run = run_effect
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True)
            results = sb.download_files(["/a.txt", "/b.txt"])
            assert results[0].content == b"content-1"
            assert results[1].content == b"content-2"
            sb.stop()

    # -- Combined: allow_prefixes + virtual_mode --

    def test_allow_prefixes_check_against_resolved_path(self) -> None:
        """allow_prefixes should check the resolved path, not the virtual path."""
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                virtual_mode=True,
                root_dir="/workspace",
                allow_prefixes=["/workspace/"],
            )
            # Virtual path "/src/main.py" resolves to "/workspace/src/main.py" — allowed.
            sb.write("/src/main.py", "print('hi')")
            handle.commands.run.assert_called()
            sb.stop()

    def test_allow_prefixes_blocks_resolved_path_outside_prefix(self) -> None:
        """allow_prefixes blocks writes where the resolved path is outside the prefix."""
        sb, _, mock = _make_sandbox(
            virtual_mode=True,
            root_dir="/home/agent",
            allow_prefixes=["/workspace/"],
        )
        # Virtual path "/file.txt" resolves to "/home/agent/file.txt" — blocked.
        result = sb.write("/file.txt", "data")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()


# ---------------------------------------------------------------------------
# Async file ops — must not bypass the sync policy overrides
# ---------------------------------------------------------------------------


class TestAsyncFileOps:
    """deepagents 0.7 runs these via ``aexecute`` unless the subclass overrides them."""

    async def test_aread_resolves_path(self) -> None:
        import base64 as b64

        mock = make_mock_client(run_result=FakeExecutionResult(stdout="     1\tline1", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            await sb.aread("/src/main.py")
            cmd = handle.commands.run.call_args[0][0]
            assert b64.b64encode(b"/workspace/src/main.py").decode() in cmd
            sb.stop()

    async def test_aread_traversal_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = await sb.aread("../../etc/passwd")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error
        mock.commands.run.assert_not_called()

    async def test_awrite_resolves_path(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            await sb.awrite("/src/main.py", "print('hi')")
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace/src/main.py" in cmd
            assert "/workspace/workspace/" not in cmd
            sb.stop()

    async def test_awrite_denied_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(allow_prefixes=["/workspace/"])
        result = await sb.awrite("/etc/passwd", "malicious")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()

    async def test_aedit_resolves_path(self) -> None:
        import base64 as b64
        import json

        mock = make_mock_client(run_result=FakeExecutionResult(stdout="1", exit_code=0))
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            await sb.aedit("/src/main.py", "old", "new")
            cmd = handle.commands.run.call_args[0][0]
            payload_b64 = cmd.split("__DEEPAGENTS_EDIT_EOF__")[1].strip().strip("'\"")
            payload = json.loads(b64.b64decode(payload_b64).decode())
            assert payload["path"] == "/workspace/src/main.py"
            sb.stop()

    async def test_aedit_denied_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(allow_prefixes=["/workspace/"])
        result = await sb.aedit("/etc/hosts", "old", "new")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()

    async def test_als_resolves_path(self) -> None:
        import base64 as b64

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            await sb.als("/src")
            cmd = handle.commands.run.call_args[0][0]
            assert b64.b64encode(b"/workspace/src").decode() in cmd
            sb.stop()

    async def test_als_traversal_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = await sb.als("../../etc")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error
        mock.commands.run.assert_not_called()

    async def test_aglob_resolves_path(self) -> None:
        import base64 as b64

        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            await sb.aglob("*.py", "/src")
            raw_cmd = handle.commands.run.call_args[0][0]
            assert b64.b64encode(b"/workspace/src").decode() in raw_cmd
            sb.stop()

    async def test_aglob_traversal_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = await sb.aglob("*.py", "../../etc")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error
        mock.commands.run.assert_not_called()

    async def test_agrep_resolves_path_and_forwards_max_count(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", virtual_mode=True, root_dir="/workspace")
            await sb.agrep("TODO", "/src", max_count=3)
            cmd = handle.commands.run.call_args[0][0]
            assert "/workspace/src" in cmd
            assert "head -n 4" in cmd
            sb.stop()

    async def test_agrep_traversal_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(virtual_mode=True, root_dir="/workspace")
        result = await sb.agrep("TODO", "../../etc")
        assert result.error is not None
        assert "Path traversal not allowed" in result.error
        mock.commands.run.assert_not_called()

    async def test_adelete_denied_never_executes(self) -> None:
        sb, _, mock = _make_sandbox(allow_prefixes=["/workspace/"])
        result = await sb.adelete("/etc/passwd")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        mock.commands.run.assert_not_called()


# ---------------------------------------------------------------------------
# skip_cleanup
# ---------------------------------------------------------------------------


class TestSkipCleanup:
    def test_skip_cleanup_default_is_false(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._skip_cleanup is False

    def test_skip_cleanup_usesclose_connection(self) -> None:
        """skip_cleanup=True calls close_connection() instead of delete_sandbox()."""
        mock = make_mock_client(claim_name="keep-alive")
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                skip_cleanup=True,
            )
            sb.start()
            sb.stop()

        # close_connection should be called (local cleanup only).
        handle.close_connection.assert_called_once()
        # delete_sandbox should NOT be called (preserve the SandboxClaim).
        mock.delete_sandbox.assert_not_called()

    def test_normal_stop_calls_delete_sandbox(self) -> None:
        """Normal stop (skip_cleanup=False) calls delete_sandbox()."""
        mock = make_mock_client(claim_name="delete-me")
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            sb.stop()

        # delete_sandbox should be called with claim_name and namespace.
        mock.delete_sandbox.assert_called_once_with("delete-me", "n")
        # close_connection should NOT be called.
        handle.close_connection.assert_not_called()

    def test_context_manager_respects_skip_cleanup(self) -> None:
        mock = make_mock_client(claim_name="ctx-mgr")
        handle = mock._mock_sandbox_handle
        with (
            patch("k8s_agent_sandbox.SandboxClient", return_value=mock),
            KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                skip_cleanup=True,
            ) as sb,
        ):
            assert sb._started

        handle.close_connection.assert_called_once()
        mock.delete_sandbox.assert_not_called()

    def test_skip_cleanup_toleratesclose_connection_errors(self) -> None:
        mock = make_mock_client(claim_name="error-case")
        handle = mock._mock_sandbox_handle
        handle.close_connection.side_effect = RuntimeError("cleanup boom")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                skip_cleanup=True,
            )
            sb.start()
            sb.stop()  # should not raise
            assert not sb._started


# ---------------------------------------------------------------------------
# claim_name property
# ---------------------------------------------------------------------------


class TestClaimName:
    def test_claim_name_is_none_before_start(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb.claim_name is None

    def test_claim_name_returns_handle_value_after_start(self) -> None:
        mock = make_mock_client(claim_name="sandbox-claim-abc123")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            assert sb.claim_name == "sandbox-claim-abc123"
            sb.stop()

    def test_claim_name_returns_constructor_value_before_start(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="pre-existing-claim",
            )
            assert sb.claim_name == "pre-existing-claim"

    def test_claim_name_prefers_live_handle(self) -> None:
        """After start, the live handle's claim_name takes precedence."""
        mock = make_mock_client(claim_name="live-claim")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="reconnect-claim",
            )
            sb.start()
            assert sb.claim_name == "live-claim"
            sb.stop()

    def test_claim_name_is_none_after_stop(self) -> None:
        mock = make_mock_client(claim_name="ephemeral-claim")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()
            sb.stop()
            # No live handle, no constructor claim_name → None.
            assert sb.claim_name is None


# ---------------------------------------------------------------------------
# Reconnect via claim_name
# ---------------------------------------------------------------------------


class TestReconnect:
    def test_reconnect_calls_get_sandbox(self) -> None:
        """When claim_name is set, start() calls get_sandbox instead of create_sandbox."""
        mock = make_mock_client(claim_name="existing-claim")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="existing-claim",
            )
            sb.start()

        mock.get_sandbox.assert_called_once_with(
            claim_name="existing-claim",
            namespace="n",
        )
        mock.create_sandbox.assert_not_called()
        sb.stop()

    def test_reconnect_execute_works(self) -> None:
        """After reconnect, execute() runs commands normally."""
        mock = make_mock_client(claim_name="reattach-claim")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="reattach-claim",
            )
            sb.start()
            resp = sb.execute("echo hi")
            assert resp.exit_code == 0
            sb.stop()

    def test_reconnect_with_skip_cleanup(self) -> None:
        """Reconnect + skip_cleanup: get_sandbox to connect, close_connection on stop."""
        mock = make_mock_client(claim_name="persistent-claim")
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="persistent-claim",
                skip_cleanup=True,
            )
            sb.start()
            sb.stop()

        mock.get_sandbox.assert_called_once()
        mock.create_sandbox.assert_not_called()
        handle.close_connection.assert_called_once()
        mock.delete_sandbox.assert_not_called()

    def test_reconnect_id_uses_claim_name(self) -> None:
        mock = make_mock_client(claim_name="my-claim-reconnect")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="my-claim-reconnect",
            )
            sb.start()
            # id should come from the live handle's claim_name
            assert sb.id == "my-claim-reconnect"
            sb.stop()

    def test_no_claim_name_creates_sandbox(self) -> None:
        """Without claim_name, start() calls create_sandbox (default path)."""
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()

        mock.create_sandbox.assert_called_once()
        mock.get_sandbox.assert_not_called()
        sb.stop()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestLabels:
    def test_labels_default_is_none(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._labels is None

    def test_labels_stored_on_construction(self) -> None:
        sb, _, _ = _make_sandbox(labels={"session": "abc", "env": "dev"})
        assert sb._labels == {"session": "abc", "env": "dev"}

    def test_labels_passed_to_create_sandbox(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                labels={"agent-id": "a1", "session": "s1"},
            )
            sb.start()

        mock.create_sandbox.assert_called_once_with(
            warmpool="t",
            namespace="n",
            labels={"agent-id": "a1", "session": "s1"},
        )
        sb.stop()

    def test_labels_none_passed_as_none(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n")
            sb.start()

        mock.create_sandbox.assert_called_once_with(
            warmpool="t",
            namespace="n",
            labels=None,
        )
        sb.stop()

    def test_labels_ignored_on_reconnect(self) -> None:
        """Labels are not passed to get_sandbox (only relevant at creation)."""
        mock = make_mock_client(claim_name="existing")
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                claim_name="existing",
                labels={"should": "be-ignored"},
            )
            sb.start()

        mock.get_sandbox.assert_called_once_with(
            claim_name="existing",
            namespace="n",
        )
        mock.create_sandbox.assert_not_called()
        sb.stop()


# ---------------------------------------------------------------------------
# Sandbox handle constructor (ecosystem-standard mode)
# ---------------------------------------------------------------------------


class TestSandboxHandleConstructor:
    def test_handle_sets_started_immediately(self) -> None:
        handle = make_mock_client(claim_name="handle-claim")._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        assert sb._started
        assert sb._sandbox is handle

    def test_handle_id_uses_claim_name(self) -> None:
        handle = make_mock_client(claim_name="my-handle-claim")._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        assert sb.id == "my-handle-claim"

    def test_handle_claim_name_property(self) -> None:
        handle = make_mock_client(claim_name="prop-claim")._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        assert sb.claim_name == "prop-claim"

    def test_handle_execute_works_without_start(self) -> None:
        mock = make_mock_client(run_result=FakeExecutionResult(stdout="from handle\n", exit_code=0))
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        resp = sb.execute("echo test")
        assert resp.output == "from handle\n"
        assert resp.exit_code == 0
        handle.commands.run.assert_called_once()

    def test_handle_stop_callsclose_connection(self) -> None:
        """Handle mode stop() closes local connection, does NOT delete."""
        mock = make_mock_client(claim_name="handle-stop")
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        sb.stop()
        handle.close_connection.assert_called_once()
        assert not sb._started

    def test_handle_stop_does_not_call_delete(self) -> None:
        mock = make_mock_client(claim_name="no-delete")
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        sb.stop()
        # No client exists in handle mode, so delete_sandbox cannot be called.
        assert sb._client is None

    def test_handle_context_manager(self) -> None:
        mock = make_mock_client(claim_name="ctx-handle")
        handle = mock._mock_sandbox_handle
        with KubernetesSandbox(sandbox=handle, namespace="n") as sb:
            assert sb._started
            resp = sb.execute("echo ctx")
            assert resp.exit_code == 0
        assert not sb._started
        handle.close_connection.assert_called_once()

    def test_handle_no_reconnect_on_error(self) -> None:
        """Handle mode does not attempt auto-reconnect."""
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        handle.commands.run.side_effect = ConnectionError("lost")
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        with pytest.raises(ConnectionError, match="lost"):
            sb.execute("cmd")

    def test_handle_owns_lifecycle_is_false(self) -> None:
        handle = make_mock_client()._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        assert sb._owns_lifecycle is False

    def test_handle_warmpool_name_not_required(self) -> None:
        handle = make_mock_client()._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        assert sb._warmpool_name is None

    def test_rejects_sandbox_with_claim_name(self) -> None:
        handle = make_mock_client()._mock_sandbox_handle
        with pytest.raises(ValueError, match="Cannot specify both"):
            KubernetesSandbox(sandbox=handle, claim_name="conflict")

    def test_rejects_no_sandbox_no_warmpool(self) -> None:
        with pytest.raises(ValueError, match="Either 'sandbox' or 'warmpool_name'"):
            KubernetesSandbox(namespace="n")

    def test_handle_with_enterprise_features(self) -> None:
        """Enterprise features (allow_prefixes) work with handle mode."""
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(
            sandbox=handle,
            namespace="n",
            allow_prefixes=["/workspace/"],
        )
        result = sb.write("/etc/passwd", "bad")
        assert result.error is not None
        assert "not under any allowed prefix" in result.error
        handle.commands.run.assert_not_called()

    def test_handle_upload_files(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        results = sb.upload_files([("/tmp/test.txt", b"data")])
        assert results[0].error is None
        handle.commands.run.assert_called()

    def test_handle_download_files(self) -> None:
        import base64 as b64

        encoded = b64.b64encode(b"content").decode("ascii")
        mock = make_mock_client(run_result=FakeExecutionResult(stdout=encoded + "\n", exit_code=0))
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n")
        results = sb.download_files(["/tmp/test.txt"])
        assert results[0].content == b"content"
        assert results[0].error is None


# ---------------------------------------------------------------------------
# execute() timeout parameter
# ---------------------------------------------------------------------------


class TestExecuteTimeout:
    def test_per_call_timeout_overrides_default(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n", command_timeout=300)
        sb.execute("echo hi", timeout=10)
        handle.commands.run.assert_called_once_with("sh -c 'echo hi'", timeout=10)

    def test_none_timeout_uses_default(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        sb = KubernetesSandbox(sandbox=handle, namespace="n", command_timeout=42)
        sb.execute("echo hi")
        handle.commands.run.assert_called_once_with("sh -c 'echo hi'", timeout=42)

    def test_timeout_with_config_based_constructor(self) -> None:
        mock = make_mock_client()
        handle = mock._mock_sandbox_handle
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", command_timeout=60)
            sb.execute("echo hi", timeout=5)
            handle.commands.run.assert_called_once_with("sh -c 'echo hi'", timeout=5)
            sb.stop()


# ---------------------------------------------------------------------------
# create_kubernetes_sandbox() factory
# ---------------------------------------------------------------------------


class TestCreateFactory:
    def test_reuses_existing_sandbox(self) -> None:
        """get_sandbox succeeds -> wraps existing handle."""
        mock = make_mock_client(claim_name="existing-claim")
        sb = create_kubernetes_sandbox(
            client=mock,
            claim_name="existing-claim",
            warmpool_name="tpl",
            namespace="ns",
        )
        mock.get_sandbox.assert_called_once_with(claim_name="existing-claim", namespace="ns")
        mock.create_sandbox.assert_not_called()
        assert sb._started
        assert sb.id == "existing-claim"

    def test_creates_when_not_found(self) -> None:
        """Claim GET returns None -> creates claim directly."""
        mock = make_mock_client(claim_name="new-claim")
        # Fast pre-flight GET finds nothing (claim doesn't exist)
        mock.k8s_helper.get_sandbox_claim.return_value = None
        # get_sandbox called once after creation
        mock.get_sandbox.return_value = mock._mock_sandbox_handle
        sb = create_kubernetes_sandbox(
            client=mock,
            claim_name="new-claim",
            warmpool_name="pool",
            namespace="ns",
            labels={"thread_id": "t1"},
        )
        # Should create claim with user-specified name (not auto-generated),
        # pointing at the warm pool.  Asserted by keyword so a rename of
        # positional slot 2 cannot pass silently.
        mock.k8s_helper.create_sandbox_claim.assert_called_once_with(
            "new-claim",
            "pool",
            "ns",
            labels={"thread_id": "t1"},
        )
        assert mock.k8s_helper.create_sandbox_claim.call_args.args[1] == "pool"
        # Single claim watch, seeded from the create response's resourceVersion
        mock.k8s_helper.wait_for_claim_ready.assert_called_once_with(
            "new-claim",
            "ns",
            timeout=180,
            resource_version="42",
        )
        # The old two-watch resolve-then-wait pair must not be used
        mock.k8s_helper.resolve_sandbox_name.assert_not_called()
        mock.k8s_helper.wait_for_sandbox_ready.assert_not_called()
        # get_sandbox called only once (post-create), not for initial lookup
        assert mock.get_sandbox.call_count == 1
        # create_sandbox (auto-name) should NOT be called
        mock.create_sandbox.assert_not_called()
        assert sb._started
        assert sb._owns_lifecycle is False

    def test_reuses_when_claim_get_returns_object(self) -> None:
        """A non-None claim GET skips creation entirely."""
        mock = make_mock_client(claim_name="existing-claim")
        create_kubernetes_sandbox(
            client=mock,
            claim_name="existing-claim",
            warmpool_name="pool",
            namespace="ns",
        )
        mock.k8s_helper.get_sandbox_claim.assert_called_once_with("existing-claim", "ns")
        mock.k8s_helper.create_sandbox_claim.assert_not_called()
        mock.k8s_helper.wait_for_claim_ready.assert_not_called()

    def test_claim_get_api_error_propagates(self) -> None:
        """A non-404 error from the pre-flight GET is not swallowed."""
        from kubernetes.client import ApiException

        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.side_effect = ApiException(status=403)
        with pytest.raises(ApiException):
            create_kubernetes_sandbox(
                client=mock,
                claim_name="claim",
                warmpool_name="pool",
                namespace="ns",
            )
        mock.k8s_helper.create_sandbox_claim.assert_not_called()

    def test_cleans_up_on_creation_failure(self) -> None:
        """If the claim never becomes ready, the claim is deleted."""
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        mock.k8s_helper.wait_for_claim_ready.side_effect = TimeoutError("timed out")
        with pytest.raises(TimeoutError, match="timed out"):
            create_kubernetes_sandbox(
                client=mock,
                claim_name="fail-claim",
                warmpool_name="pool",
                namespace="ns",
            )
        # Claim should be cleaned up on failure
        mock.k8s_helper.delete_sandbox_claim.assert_called_once_with("fail-claim", "ns")

    def test_rolls_back_on_missing_warmpool(self) -> None:
        """A missing SandboxWarmPool propagates after the claim is rolled back."""
        from k8s_agent_sandbox.exceptions import SandboxWarmPoolNotFoundError

        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        mock.k8s_helper.wait_for_claim_ready.side_effect = SandboxWarmPoolNotFoundError("no pool")
        with pytest.raises(SandboxWarmPoolNotFoundError):
            create_kubernetes_sandbox(
                client=mock,
                claim_name="no-pool-claim",
                warmpool_name="ghost-pool",
                namespace="ns",
            )
        mock.k8s_helper.delete_sandbox_claim.assert_called_once_with("no-pool-claim", "ns")

    def test_rolls_back_on_terminal_claim_failure(self) -> None:
        """A terminally failed claim propagates after rollback."""
        from k8s_agent_sandbox.exceptions import SandboxClaimFailedError

        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        mock.k8s_helper.wait_for_claim_ready.side_effect = SandboxClaimFailedError("InvalidMetadata")
        with pytest.raises(SandboxClaimFailedError):
            create_kubernetes_sandbox(
                client=mock,
                claim_name="bad-claim",
                warmpool_name="pool",
                namespace="ns",
            )
        mock.k8s_helper.delete_sandbox_claim.assert_called_once_with("bad-claim", "ns")

    def test_handles_concurrent_409_conflict(self) -> None:
        """409 Conflict on create_sandbox_claim falls back to get_sandbox."""
        from kubernetes.client import ApiException

        mock = make_mock_client(claim_name="race-claim")
        # Fast pre-flight GET finds nothing (claim doesn't exist yet)
        mock.k8s_helper.get_sandbox_claim.return_value = None
        # Another caller created the claim between our GET and POST
        mock.k8s_helper.create_sandbox_claim.side_effect = ApiException(status=409)
        sb = create_kubernetes_sandbox(
            client=mock,
            claim_name="race-claim",
            warmpool_name="pool",
            namespace="ns",
        )
        # Should NOT wait for readiness (we didn't create the claim)
        mock.k8s_helper.wait_for_claim_ready.assert_not_called()
        mock.k8s_helper.resolve_sandbox_name.assert_not_called()
        mock.k8s_helper.wait_for_sandbox_ready.assert_not_called()
        # Should NOT clean up the other caller's claim
        mock.k8s_helper.delete_sandbox_claim.assert_not_called()
        # Should fall back to get_sandbox to attach to the existing claim
        mock.get_sandbox.assert_called_once_with(claim_name="race-claim", namespace="ns")
        assert sb._started

    def test_forwards_pod_metadata(self) -> None:
        """pod_labels/pod_annotations become spec.additionalPodMetadata."""
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
            pod_labels={"team": "platform"},
            pod_annotations={"owner": "agents"},
        )
        call_kwargs = mock.k8s_helper.create_sandbox_claim.call_args.kwargs
        assert call_kwargs["pod_metadata"] == {
            "labels": {"team": "platform"},
            "annotations": {"owner": "agents"},
        }

    def test_pod_metadata_omitted_when_unset(self) -> None:
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
        )
        assert "pod_metadata" not in mock.k8s_helper.create_sandbox_claim.call_args.kwargs

    def test_forwards_env(self) -> None:
        """env reaches the claim and is omitted when unset."""
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
            env={"API_TOKEN": "secret"},
        )
        assert mock.k8s_helper.create_sandbox_claim.call_args.kwargs["env"] == {"API_TOKEN": "secret"}

    def test_env_omitted_when_unset(self) -> None:
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
        )
        assert "env" not in mock.k8s_helper.create_sandbox_claim.call_args.kwargs

    def test_forwards_volume_claim_templates(self) -> None:
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        vcts = [{"metadata": {"name": "workspace"}, "spec": {"resources": {"requests": {"storage": "1Gi"}}}}]
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
            volume_claim_templates=vcts,
        )
        call_kwargs = mock.k8s_helper.create_sandbox_claim.call_args.kwargs
        assert call_kwargs["volume_claim_templates"] == vcts

    def test_volume_claim_templates_omitted_when_unset(self) -> None:
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
        )
        assert "volume_claim_templates" not in mock.k8s_helper.create_sandbox_claim.call_args.kwargs

    def test_shutdown_after_seconds_becomes_lifecycle(self) -> None:
        """shutdown_after_seconds reaches the claim rather than being dropped."""
        mock = make_mock_client()
        mock.k8s_helper.get_sandbox_claim.return_value = None
        create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
            shutdown_after_seconds=600,
        )
        lifecycle = mock.k8s_helper.create_sandbox_claim.call_args.kwargs["lifecycle"]
        assert lifecycle["shutdownPolicy"] == "Delete"
        assert "shutdownTime" in lifecycle

    def test_forwards_kwargs(self) -> None:
        """Extra kwargs are forwarded to KubernetesSandbox."""
        mock = make_mock_client()
        sb = create_kubernetes_sandbox(
            client=mock,
            claim_name="claim",
            warmpool_name="pool",
            namespace="ns",
            allow_prefixes=["/workspace/"],
            virtual_mode=True,
        )
        assert sb._allow_prefixes == ("/workspace/",)
        assert sb._virtual_mode is True


# ---------------------------------------------------------------------------
# connection_config parameter
# ---------------------------------------------------------------------------


class TestConnectionConfig:
    def test_connection_config_used_directly(self) -> None:
        """When connection_config is passed, _create_client uses it as-is."""
        from k8s_agent_sandbox.models import SandboxInClusterConnectionConfig

        cfg = SandboxInClusterConnectionConfig()
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns", connection_config=cfg)
            sb.start()
            MockClient.assert_called_once()
            assert MockClient.call_args[1]["connection_config"] is cfg
            sb.stop()

    def test_in_cluster_config_has_no_use_pod_ip(self) -> None:
        """The use_pod_ip flag is gone; pod IP is preferred automatically.

        Pinned so that downgrading below k8s-agent-sandbox 0.5.2 — where the
        flag still existed and defaulted to off — fails loudly here.
        """
        from k8s_agent_sandbox.models import SandboxInClusterConnectionConfig

        cfg = SandboxInClusterConnectionConfig()
        assert not hasattr(cfg, "use_pod_ip")

    def test_connection_config_conflicts_with_api_url(self) -> None:
        from k8s_agent_sandbox.models import SandboxInClusterConnectionConfig

        cfg = SandboxInClusterConnectionConfig()
        with pytest.raises(ValueError, match="connection_config"):
            KubernetesSandbox(
                warmpool_name="tpl",
                namespace="ns",
                connection_config=cfg,
                api_url="http://localhost:8080",
            )

    def test_connection_config_conflicts_with_gateway(self) -> None:
        from k8s_agent_sandbox.models import SandboxInClusterConnectionConfig

        cfg = SandboxInClusterConnectionConfig()
        with pytest.raises(ValueError, match="connection_config"):
            KubernetesSandbox(
                warmpool_name="tpl",
                namespace="ns",
                connection_config=cfg,
                gateway_name="my-gw",
            )

    def test_no_connection_config_falls_back_to_tunnel(self) -> None:
        """Without connection_config or api_url/gateway, uses local tunnel."""
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns")
            sb.start()
            config = MockClient.call_args[1]["connection_config"]
            assert type(config).__name__ == "SandboxLocalTunnelConnectionConfig"
            sb.stop()

    def test_tunnel_router_namespace_default(self) -> None:
        """Tunnel mode port-forwards into agent-sandbox-system by default."""
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns")
            sb.start()
            config = MockClient.call_args[1]["connection_config"]
            assert config.router_namespace == "agent-sandbox-system"
            sb.stop()

    def test_tunnel_router_namespace_override(self) -> None:
        with patch("k8s_agent_sandbox.SandboxClient") as MockClient:
            MockClient.return_value = make_mock_client()
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns", router_namespace="custom-router-ns")
            sb.start()
            config = MockClient.call_args[1]["connection_config"]
            assert config.router_namespace == "custom-router-ns"
            sb.stop()

    def test_router_namespace_stored_on_init(self) -> None:
        sb, _, _ = _make_sandbox(router_namespace="other-ns")
        assert sb._router_namespace == "other-ns"


# ---------------------------------------------------------------------------
# shutdown_after_seconds parameter
# ---------------------------------------------------------------------------


class TestEnv:
    def test_forwarded_to_create_sandbox(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns", env={"LANG": "C"})
            sb.start()
            assert mock.create_sandbox.call_args[1]["env"] == {"LANG": "C"}
            sb.stop()

    def test_not_forwarded_when_none(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns")
            sb.start()
            assert "env" not in mock.create_sandbox.call_args[1]
            sb.stop()

    def test_stored_on_init(self) -> None:
        sb, _, _ = _make_sandbox(env={"A": "b"})
        assert sb._env == {"A": "b"}

    def test_default_is_none(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._env is None


class TestCaptureOffload:
    def test_default_is_off(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb.enable_capture_offload is False

    def test_off_runs_command_unwrapped(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", enable_capture_offload=False)
            result = sb.execute_with_offload("echo hi", "/large_tool_results/tc", max_inline_bytes=100)
            assert result.offloaded is False
            cmd = mock._mock_sandbox_handle.commands.run.call_args[0][0]
            assert "echo hi" in cmd
            assert "/large_tool_results/tc" not in cmd
            sb.stop()

    def test_on_wraps_command_with_capture_path(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="t", namespace="n", enable_capture_offload=True)
            sb.execute_with_offload("echo hi", "/large_tool_results/tc", max_inline_bytes=100)
            cmd = mock._mock_sandbox_handle.commands.run.call_args[0][0]
            assert "/large_tool_results/tc" in cmd
            assert "echo hi" in cmd
            sb.stop()

    def test_virtual_mode_resolves_capture_path(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                enable_capture_offload=True,
                virtual_mode=True,
                root_dir="/tmp",
            )
            sb.execute_with_offload("echo hi", "/large_tool_results/tc", max_inline_bytes=100)
            cmd = mock._mock_sandbox_handle.commands.run.call_args[0][0]
            assert "/tmp/large_tool_results/tc" in cmd
            assert "/tmp/tmp/" not in cmd
            sb.stop()

    def test_rejected_capture_path_falls_back_to_plain_execute(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                enable_capture_offload=True,
                virtual_mode=True,
                root_dir="/tmp",
            )
            result = sb.execute_with_offload("echo hi", "../../etc/passwd", max_inline_bytes=100)
            assert result.offloaded is False
            cmd = mock._mock_sandbox_handle.commands.run.call_args[0][0]
            assert "echo hi" in cmd
            assert "large_tool_results" not in cmd
            sb.stop()

    async def test_async_resolves_capture_path(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="t",
                namespace="n",
                enable_capture_offload=True,
                virtual_mode=True,
                root_dir="/tmp",
            )
            await sb.aexecute_with_offload("echo hi", "/large_tool_results/tc", max_inline_bytes=100)
            cmd = mock._mock_sandbox_handle.commands.run.call_args[0][0]
            assert "/tmp/large_tool_results/tc" in cmd
            sb.stop()


class TestShutdownAfterSeconds:
    def test_forwarded_to_create_sandbox(self) -> None:
        """shutdown_after_seconds is passed through to client.create_sandbox()."""
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns", shutdown_after_seconds=600)
            sb.start()
            mock.create_sandbox.assert_called_once()
            call_kwargs = mock.create_sandbox.call_args[1]
            assert call_kwargs["shutdown_after_seconds"] == 600
            sb.stop()

    def test_not_forwarded_when_none(self) -> None:
        """When shutdown_after_seconds is None, it is not included in kwargs."""
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="tpl", namespace="ns")
            sb.start()
            call_kwargs = mock.create_sandbox.call_args[1]
            assert "shutdown_after_seconds" not in call_kwargs
            sb.stop()

    def test_stored_on_init(self) -> None:
        sb, _, _ = _make_sandbox(shutdown_after_seconds=300)
        assert sb._shutdown_after_seconds == 300

    def test_default_is_none(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._shutdown_after_seconds is None


class TestWarmpoolName:
    def test_forwarded_to_create_sandbox(self) -> None:
        """warmpool_name becomes the SDK's create_sandbox(warmpool=...)."""
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="my-pool", namespace="ns")
            sb.start()
            mock.create_sandbox.assert_called_once()
            call_kwargs = mock.create_sandbox.call_args[1]
            assert call_kwargs["warmpool"] == "my-pool"
            # The pre-0.5.0 spelling must be gone, not merely unused
            assert "template" not in call_kwargs
            sb.stop()

    def test_stored_on_init(self) -> None:
        sb, _, _ = _make_sandbox(warmpool_name="fast-pool")
        assert sb._warmpool_name == "fast-pool"

    def test_always_forwarded(self) -> None:
        """Unlike the old optional warmpool param, this is never omitted."""
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="pool", namespace="ns")
            sb.start()
            assert "warmpool" in mock.create_sandbox.call_args[1]
            sb.stop()


class TestPodMetadata:
    def test_forwarded_to_create_sandbox(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="pool",
                namespace="ns",
                pod_labels={"team": "platform"},
                pod_annotations={"owner": "agents"},
            )
            sb.start()
            call_kwargs = mock.create_sandbox.call_args[1]
            assert call_kwargs["pod_labels"] == {"team": "platform"}
            assert call_kwargs["pod_annotations"] == {"owner": "agents"}
            sb.stop()

    def test_not_forwarded_when_none(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="pool", namespace="ns")
            sb.start()
            call_kwargs = mock.create_sandbox.call_args[1]
            assert "pod_labels" not in call_kwargs
            assert "pod_annotations" not in call_kwargs
            sb.stop()

    def test_stored_on_init(self) -> None:
        sb, _, _ = _make_sandbox(pod_labels={"a": "b"}, pod_annotations={"c": "d"})
        assert sb._pod_labels == {"a": "b"}
        assert sb._pod_annotations == {"c": "d"}

    def test_defaults_are_none(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._pod_labels is None
        assert sb._pod_annotations is None


class TestVolumeClaimTemplates:
    _VCTS = [{"metadata": {"name": "workspace"}, "spec": {"resources": {"requests": {"storage": "1Gi"}}}}]

    def test_forwarded_to_create_sandbox(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(
                warmpool_name="pool",
                namespace="ns",
                volume_claim_templates=self._VCTS,
            )
            sb.start()
            assert mock.create_sandbox.call_args[1]["volume_claim_templates"] == self._VCTS
            sb.stop()

    def test_not_forwarded_when_none(self) -> None:
        mock = make_mock_client()
        with patch("k8s_agent_sandbox.SandboxClient", return_value=mock):
            sb = KubernetesSandbox(warmpool_name="pool", namespace="ns")
            sb.start()
            assert "volume_claim_templates" not in mock.create_sandbox.call_args[1]
            sb.stop()

    def test_stored_on_init(self) -> None:
        sb, _, _ = _make_sandbox(volume_claim_templates=self._VCTS)
        assert sb._volume_claim_templates == self._VCTS

    def test_default_is_none(self) -> None:
        sb, _, _ = _make_sandbox()
        assert sb._volume_claim_templates is None


# ---------------------------------------------------------------------------
# SandboxdBackend — REST file tools
# ---------------------------------------------------------------------------


class TestSandboxdBackend:
    def test_default_connection_is_sandboxd_tunnel(self) -> None:
        from k8s_agent_sandbox.models import SandboxdPodTunnelConnectionConfig

        sb = SandboxdBackend(warmpool_name="sandboxd-pool", namespace="ns")
        assert isinstance(sb._connection_config, SandboxdPodTunnelConnectionConfig)
        assert sb._sandboxd_root == "/workspace"
        assert isinstance(sb, BaseSandbox)

    def test_init_does_not_contact_the_cluster(self) -> None:
        with patch("k8s_agent_sandbox.SandboxClient") as mocked:
            sb = SandboxdBackend(warmpool_name="sandboxd-pool", namespace="ns")
            mocked.assert_not_called()
            assert sb._started is False

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"api_url": "http://router"}, "api_url"),
            ({"gateway_name": "gw"}, "gateway_name"),
        ],
    )
    def test_rejects_router_connection_modes(self, kwargs: dict[str, str], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            SandboxdBackend(warmpool_name="p", namespace="n", **kwargs)

    def test_rejects_non_sandboxd_connection_config(self) -> None:
        from k8s_agent_sandbox.models import SandboxLocalTunnelConnectionConfig

        config = SandboxLocalTunnelConnectionConfig()
        with pytest.raises(ValueError, match="SandboxdPodTunnelConnectionConfig"):
            SandboxdBackend(warmpool_name="p", namespace="n", connection_config=config)

    def test_rejects_non_sandboxd_handle(self) -> None:
        handle = MagicMock()
        handle.claim_name = "claim"
        handle.connector.is_sandboxd.return_value = False
        with pytest.raises(ValueError, match="sandboxd runtime"):
            SandboxdBackend(sandbox=handle)

    def test_path_mapping(self) -> None:
        sb = SandboxdBackend(warmpool_name="p", namespace="n")
        mapped = sb._to_rest_path("/workspace/src/a.py", mutate=False)
        assert mapped.error is None
        assert mapped.relative == "src/a.py"
        assert mapped.absolute == "/workspace/src/a.py"

        outside = sb._to_rest_path("/etc/passwd", mutate=False)
        assert outside.code == "invalid_path"

        capture = sb._to_rest_path("/large_tool_results/tc", mutate=False)
        assert capture.relative == "large_tool_results/tc"
        assert capture.absolute == "/workspace/large_tool_results/tc"

    def test_virtual_mode_does_not_double_the_root(self) -> None:
        sb = SandboxdBackend(warmpool_name="p", namespace="n", virtual_mode=True, root_dir="/workspace")
        mapped = sb._to_rest_path("/src/a.py", mutate=False)
        assert mapped.absolute == "/workspace/src/a.py"
        assert mapped.relative == "src/a.py"

    def test_allow_prefixes_checked_on_resolved_path(self) -> None:
        sb = SandboxdBackend(warmpool_name="p", namespace="n", allow_prefixes=["/tmp"])
        denied = sb._to_rest_path("/workspace/a.txt", mutate=True)
        assert denied.code == "permission_denied"
        assert denied.error is not None
        assert "not under any allowed prefix" in denied.error
        allowed_read = sb._to_rest_path("/workspace/a.txt", mutate=False)
        assert allowed_read.error is None

    def test_write_read_edit_ls_delete_use_rest(self) -> None:
        with _sandboxd() as (sb, handle):
            written = sb.write("/workspace/a.txt", "hi")
            assert written.error is None
            assert written.path == "/workspace/a.txt"
            handle.files.write.assert_called_with("a.txt", b"hi", timeout=sb._command_timeout)
            handle.commands.run.assert_not_called()

            handle.files.read.return_value = b"one\ntwo\nthree\n"
            read = sb.read("/workspace/a.txt", offset=1, limit=1)
            assert read.error is None
            assert read.file_data is not None
            assert read.file_data["content"] == "two\n"
            assert read.start_line == 2

            handle.files.read.return_value = b"one one"
            ambiguous = sb.edit("/workspace/a.txt", "one", "two")
            assert ambiguous.error is not None
            assert "appears 2 times" in ambiguous.error

            replaced = sb.edit("/workspace/a.txt", "one", "two", replace_all=True)
            assert replaced.error is None
            assert replaced.occurrences == 2
            handle.files.write.assert_called_with("a.txt", b"two two", timeout=sb._command_timeout)

            handle.files.list.return_value = [
                file_entry("b.txt"),
                file_entry("a.txt"),
                file_entry("dir", entry_type="directory"),
            ]
            listed = sb.ls("/workspace")
            assert listed.error is None
            assert listed.entries is not None
            assert [entry["path"] for entry in listed.entries] == [
                "/workspace/a.txt",
                "/workspace/b.txt",
                "/workspace/dir",
            ]
            assert listed.entries[2]["is_dir"] is True

            handle.files.exists.return_value = False
            missing = sb.delete("/workspace/a.txt")
            assert missing.error == "file_not_found"
            handle.files.delete.assert_not_called()

            handle.files.exists.return_value = True
            removed = sb.delete("/workspace/a.txt")
            assert removed.error is None
            handle.files.delete.assert_called_once_with("a.txt", recursive=True, timeout=sb._command_timeout)

    def test_read_detects_a_directory_listing(self) -> None:
        with _sandboxd() as (sb, handle):
            handle.files.read.return_value = b'{"entries": []}'
            handle.files.list.return_value = [file_entry("sub", entry_type="directory")]
            listing = sb.read("/workspace/sub")
            assert listing.error == "is_directory"

            handle.files.list.return_value = [file_entry("sub", entry_type="file")]
            text = sb.read("/workspace/sub")
            assert text.error is None
            assert text.file_data is not None
            assert text.file_data["content"] == '{"entries": []}'

    def test_http_status_mapping(self) -> None:
        with _sandboxd() as (sb, handle):
            handle.files.read.side_effect = sandbox_request_error(404)
            assert sb.read("/workspace/missing.txt").error == "file_not_found"

            handle.files.write.side_effect = sandbox_request_error(403)
            denied = sb.write("/workspace/a.txt", "hi")
            assert denied.error is not None
            assert "PermissionError" in denied.error
            assert "permission_denied" in denied.error

            handle.files.exists.return_value = True
            handle.files.delete.side_effect = sandbox_request_error(409)
            assert sb.delete("/workspace/a.txt").error == "is_directory"

    def test_glob_semantics(self) -> None:
        with _sandboxd() as (sb, handle):
            handle.files.list.side_effect = _sample_tree
            found = sb.glob("*.py")
            assert found.error is None
            assert found.matches is not None
            assert [item["path"] for item in found.matches] == [
                "/workspace/big.py",
                "/workspace/top.py",
                "/workspace/.hidden/x.py",
                "/workspace/src/app/main.py",
            ]

            starstar = sb.glob("**/*.py")
            assert starstar.matches is not None
            assert "/workspace/.hidden/x.py" not in [item["path"] for item in starstar.matches]
            assert "/workspace/src/app/main.py" in [item["path"] for item in starstar.matches]

    def test_grep_caps_skips_and_filters(self) -> None:
        with _sandboxd() as (sb, handle):
            handle.files.list.side_effect = _sample_tree
            handle.files.read.side_effect = _sample_bytes

            capped = sb.grep("hello", max_count=1)
            assert capped.truncated is True
            assert capped.matches is not None
            assert len(capped.matches) == 1
            assert capped.matches[0]["path"] == "/workspace/top.py"
            assert capped.matches[0]["line"] == 1

            read_paths = [call.args[0] for call in handle.files.read.call_args_list]
            assert "big.py" not in read_paths

            handle.files.read.reset_mock()
            handle.files.read.side_effect = _sample_bytes
            filtered = sb.grep("hello", glob="*.txt")
            assert filtered.truncated is False
            assert filtered.matches is not None
            assert [item["path"] for item in filtered.matches] == ["/workspace/notes.txt"]

            binary = sb.grep("hello", path="/workspace/.hidden")
            assert binary.matches == []

    def test_upload_and_download(self) -> None:
        with _sandboxd() as (sb, handle):
            uploaded = sb.upload_files(
                [
                    ("/workspace/a.txt", b"aaa"),
                    ("/etc/passwd", b"nope"),
                ]
            )
            assert uploaded[0].error is None
            assert uploaded[1].error == "invalid_path"
            handle.files.write.assert_called_once_with("a.txt", b"aaa", timeout=sb._command_timeout)

            handle.files.read.return_value = b"aaa"
            downloaded = sb.download_files(["/workspace/a.txt", "/etc/passwd"])
            assert downloaded[0].error is None
            assert downloaded[0].content == b"aaa"
            assert downloaded[1].error == "invalid_path"

    async def test_aread_uses_the_sync_rest_read(self) -> None:
        with _sandboxd() as (sb, handle):
            handle.files.read.return_value = b"async\n"
            result = await sb.aread("/workspace/a.txt")
            assert result.file_data is not None
            assert "async" in result.file_data["content"]
            handle.files.read.assert_called_once()
            handle.commands.run.assert_not_called()

    def test_offload_reroots_the_capture_file(self) -> None:
        with _sandboxd(enable_capture_offload=True) as (sb, handle):
            handle.commands.run.return_value = FakeExecutionResult(
                stdout="__DEEPAGENTS_EXEC_META__ 0 0 0 0\nshort\n",
                exit_code=0,
            )
            sb.execute_with_offload("echo hi", "/large_tool_results/tc", max_inline_bytes=100)
            command = handle.commands.run.call_args[0][0]
            assert "/workspace/large_tool_results/tc" in command
