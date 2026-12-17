"""Kubernetes Agent Sandbox backend for LangChain Deep Agents."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import posixpath
import shlex
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from deepagents.backends.protocol import (
    DeleteResult,
    EditResult,
    ExecuteOffloadResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileInfo,
    FileOperationError,
    FileUploadResponse,
    GlobResult,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.backends.sandbox import BaseSandbox
from deepagents.backends.utils import (
    InvalidGlobPatternError,
    compile_grep_include_glob,
    create_file_data,
    perform_string_replacement,
    slice_read_response,
)

if TYPE_CHECKING:
    # The 1.0.x package ships py.typed but no ``__all__``, so pyright treats
    # this re-export as private. Importing from ``sandbox_client`` instead
    # would miss the ``patch("k8s_agent_sandbox.SandboxClient")`` the tests use.
    from k8s_agent_sandbox import SandboxClient  # pyright: ignore[reportPrivateImportUsage]
    from k8s_agent_sandbox.models import SandboxConnectionConfig
    from k8s_agent_sandbox.sandbox import Sandbox

logger = logging.getLogger(__name__)

_DEFAULT_MAX_OUTPUT_SIZE = 1_048_576  # 1 MB
_DEFAULT_COMMAND_TIMEOUT = 300  # 5 minutes
_DEFAULT_ROOT_DIR = "/tmp"
_UPLOAD_CHUNK_SIZE = 64 * 1024  # base64 chars per command; well under MAX_ARG_STRLEN (128 KiB)
_DEFAULT_ROUTER_NAMESPACE = "agent-sandbox-system"
_DEFAULT_SANDBOXD_ROOT = "/workspace"
_DEFAULT_GREP_MAX_FILE_BYTES = 1_048_576
_CAPTURE_PREFIX = "/large_tool_results"


def _validate_init_args(
    *,
    sandbox: Sandbox | None,
    warmpool_name: str | None,
    claim_name: str | None,
    connection_config: SandboxConnectionConfig | None,
    api_url: str | None,
    gateway_name: str | None,
) -> None:
    if sandbox is not None and claim_name is not None:
        msg = "Cannot specify both 'sandbox' and 'claim_name'"
        raise ValueError(msg)
    if sandbox is None and warmpool_name is None and claim_name is None:
        msg = "Either 'sandbox' or 'warmpool_name' must be provided"
        raise ValueError(msg)
    if connection_config is not None and (api_url is not None or gateway_name is not None):
        msg = "Cannot specify 'connection_config' together with 'api_url' or 'gateway_name'"
        raise ValueError(msg)


def _normalise_prefixes(allow_prefixes: list[str] | None) -> tuple[str, ...] | None:
    if allow_prefixes is None:
        return None
    return tuple(p if p.endswith("/") else p + "/" for p in allow_prefixes)


def _connection_mode_label(sandbox: Sandbox | None, gateway_name: str | None, api_url: str | None) -> str:
    if sandbox is not None:
        return "handle"
    if gateway_name:
        return "gateway"
    if api_url:
        return "api_url"
    return "tunnel"


def _disconnect(sandbox: Sandbox, reason: str) -> None:
    """Close the local connection, leaving the ``SandboxClaim`` in place."""
    saved_claim = sandbox.claim_name
    try:
        sandbox.close_connection()
    except Exception as exc:
        logger.warning("Error during sandbox disconnect: %s", exc)
    logger.info("Sandbox disconnected (%s, SandboxClaim %s preserved)", reason, saved_claim)


class KubernetesSandbox(BaseSandbox):
    """LangChain sandbox backend for kubernetes-sigs/agent-sandbox.

    Wraps the ``k8s-agent-sandbox`` Python SDK to implement the
    ``BaseSandbox`` contract.  All standard filesystem tools (``read``,
    ``write``, ``edit``, ``ls``, ``grep``, ``glob``) are provided by
    ``BaseSandbox`` via the ``execute()`` primitive.

    Two constructor modes are supported:

    Ecosystem-standard mode (recommended)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    Pass a pre-created ``k8s_agent_sandbox.Sandbox`` handle via the
    ``sandbox`` parameter.  This follows the standard LangChain Deep
    Agents sandbox backend pattern.  Lifecycle management (create /
    delete) stays with the caller::

        from k8s_agent_sandbox import SandboxClient
        from langchain_k8s import KubernetesSandbox

        client = SandboxClient(connection_config=...)
        handle = client.create_sandbox(warmpool="python-sandbox-pool")
        backend = KubernetesSandbox(sandbox=handle)

        result = backend.execute("echo hello")
        # ... use backend ...
        client.delete_sandbox(handle.claim_name)

    Config-based mode (convenience / backward-compatible)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    Pass ``warmpool_name`` and connection parameters.  The sandbox is
    created lazily on first use and destroyed on ``stop()``.  This mode
    supports ``start()``/``stop()`` lifecycle methods::

        backend = KubernetesSandbox(
            warmpool_name="python-sandbox-pool",
            namespace="agent-sandbox-system",
        )
        backend.start()
        result = backend.execute("echo hello")
        backend.stop()

    Path access policy
    ~~~~~~~~~~~~~~~~~~

    The ``allow_prefixes`` parameter enforces a tool-level write policy.
    When set, ``write()``, ``edit()`` and ``delete()`` operations are only
    permitted for paths that start with one of the given prefixes.  All
    other paths return an error result without executing a command.

    By default (``allow_prefixes=None``) no restrictions are applied.

    .. note::

       This is a **tool-level** policy only.  It does NOT block
       ``execute("echo bad > /etc/passwd")``.  Use the Kubernetes pod
       ``securityContext`` (e.g. ``readOnlyRootFilesystem``) for system-level
       protection.

    Virtual filesystem
    ~~~~~~~~~~~~~~~~~~

    When ``virtual_mode=True`` all file-operation paths are resolved under
    ``root_dir`` (default ``/tmp``).  Path traversal (``..``, ``~``)
    is rejected.  This provides containment semantics similar to
    ``FilesystemBackend(virtual_mode=True)``.

    Enterprise deployment — horizontally scaled services
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    When deploying a service that uses ``KubernetesSandbox`` behind a load
    balancer with multiple replicas, ensure requests from the same user or
    session are routed to the **same service instance**.  Standard approaches:

    * **Kubernetes Service** — set ``sessionAffinity: ClientIP``.
    * **Ingress / Gateway** — configure sticky sessions via annotations,
      for example ``nginx.ingress.kubernetes.io/affinity: "cookie"``.

    Thread-scoped graph factory (production)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    Use ``create_kubernetes_sandbox()`` with a graph factory for
    thread-scoped sandboxes::

        from k8s_agent_sandbox import SandboxClient
        from langchain_k8s import create_kubernetes_sandbox

        client = SandboxClient(connection_config=...)

        async def agent(config: RunnableConfig):
            thread_id = config["configurable"]["thread_id"]
            backend = create_kubernetes_sandbox(
                client=client,
                claim_name=f"sandbox-{thread_id}",
                warmpool_name="python-sandbox-pool",
                namespace="agent-sandbox-system",
                labels={"thread_id": thread_id},
            )
            return create_deep_agent(model=..., backend=backend)
    """

    def __init__(
        self,  # NOSONAR(python:S107) public keyword-only constructor; dropping parameters breaks callers
        *,
        sandbox: Sandbox | None = None,
        warmpool_name: str | None = None,
        namespace: str = "default",
        gateway_name: str | None = None,
        gateway_namespace: str = "default",
        api_url: str | None = None,
        server_port: int = 8888,
        reuse_sandbox: bool = True,
        max_output_size: int = _DEFAULT_MAX_OUTPUT_SIZE,
        command_timeout: int = _DEFAULT_COMMAND_TIMEOUT,
        enable_capture_offload: bool = False,
        allow_prefixes: list[str] | None = None,
        root_dir: str | None = None,
        virtual_mode: bool = False,
        skip_cleanup: bool = False,
        claim_name: str | None = None,
        labels: dict[str, str] | None = None,
        connection_config: SandboxConnectionConfig | None = None,
        shutdown_after_seconds: int | None = None,
        pod_labels: dict[str, str] | None = None,
        pod_annotations: dict[str, str] | None = None,
        volume_claim_templates: list[dict[str, Any]] | None = None,
        env: dict[str, str] | None = None,
        router_namespace: str = _DEFAULT_ROUTER_NAMESPACE,
    ) -> None:
        """Initialise the backend.

        Either ``sandbox`` (ecosystem-standard) or ``warmpool_name``
        (config-based) must be provided, but not both ``sandbox`` and
        ``claim_name`` simultaneously.

        Args:
            sandbox: Pre-created ``k8s_agent_sandbox.Sandbox`` handle.
                When provided, the backend wraps this handle directly
                and lifecycle management is the caller's responsibility.
                This is the standard pattern used by all LangChain Deep
                Agents sandbox backends.
            warmpool_name: Name of the ``SandboxWarmPool`` CRD to claim a
                sandbox from.  Required when ``sandbox`` is not provided.

                .. note::
                   Since agent-sandbox v0.5.0 (API ``v1beta1``) a
                   ``SandboxClaim`` references a ``SandboxWarmPool``, not a
                   ``SandboxTemplate`` — the pool is what points at the
                   template.  A pool with ``replicas: 0`` gives pure
                   on-demand (cold-start) sandboxes; ``replicas: 1`` or more
                   keeps pods pre-warmed to cut start-up latency.


            namespace: Kubernetes namespace for the sandbox resources.
            gateway_name: Gateway resource name (production mode).
            gateway_namespace: Kubernetes namespace of the Gateway resource.
            api_url: Direct URL to the sandbox router (advanced mode).
            server_port: Port the sandbox runtime listens on.
            reuse_sandbox: If ``True`` (default) one sandbox is reused across
                calls.  If ``False`` a new sandbox is created on each
                ``start()`` and destroyed on ``stop()``.
                Only used in config-based mode.
            max_output_size: Truncate ``execute()`` output beyond this many
                bytes.
            command_timeout: Default timeout in seconds for ``run()`` calls.
                Can be overridden per-call via the ``timeout`` parameter
                on ``execute()``.
            enable_capture_offload: When ``True``, large ``execute`` output
                is written to a file in the sandbox and the tool result
                carries a preview plus a ``read_file`` pointer.  ``False``
                (default) returns the full output inline, capped by
                ``max_output_size``.  Keep ``max_output_size`` above the
                middleware's inline budget, or the preview itself is
                truncated before it can be parsed.  The capture file is
                written by ``execute``, so ``allow_prefixes`` does not
                apply; the directory (``/large_tool_results``, or
                ``root_dir/large_tool_results`` when ``virtual_mode`` is
                on) must be writable inside the container.
            allow_prefixes: List of path prefixes where ``write()``,
                ``edit()`` and ``delete()`` operations are allowed.  ``None``
                (default) means no restrictions.  When set, only paths
                starting with one of these prefixes are writable; all others
                return an error.
                The check runs against the **resolved** path (after virtual
                mode resolution, if enabled).

                .. important::
                   This is a **tool-level policy** enforced by the sandbox
                   backend *before* the command reaches the container.  It
                   does **not** grant filesystem permissions inside the
                   container.  The target directories must also be writable
                   by the container's OS user (see ``root_dir`` note below).

            root_dir: Root directory for virtual filesystem mode.  Only
                meaningful when ``virtual_mode=True``.  Defaults to
                ``"/tmp"``, which is always writable inside the container.

                .. important::
                   ``root_dir`` must point to a directory that the
                   **container process can write to**.  ``/tmp`` (the
                   default) is always writable.  Other common options are
                   ``/home/<user>`` or a volume-mounted path.  Custom
                   directories like ``/workspace`` require an explicit
                   writable volume mount in the ``SandboxTemplate`` pod
                   spec.  When ``write()`` or ``edit()`` fails with
                   ``PermissionError`` despite ``allow_prefixes`` allowing
                   the path, the container's filesystem permissions are the
                   likely cause.

            virtual_mode: When ``True``, all file-operation paths are resolved
                under ``root_dir``.  Path traversal (``..``, ``~``) is
                blocked.
            skip_cleanup: When ``True``, ``stop()`` releases local resources
                (port-forward, tracing) but does **not** delete the Kubernetes
                ``SandboxClaim``.  The sandbox pod continues running and must
                be cleaned up externally.  Only used in config-based mode.
            claim_name: Kubernetes ``SandboxClaim`` name of an existing
                sandbox to reconnect to instead of creating a new one.
                When set, ``start()`` calls ``SandboxClient.get_sandbox()``
                to re-attach.  Cannot be combined with ``sandbox``.
            labels: Kubernetes labels applied to the ``SandboxClaim``
                object at creation time.  Ignored when ``claim_name`` is
                set (reconnecting to an existing sandbox).  Useful for
                identifying sandboxes by session, user, or environment.

                .. note::
                   The SDK always stamps
                   ``agents.x-k8s.io/created-by: python-client`` alongside
                   these, so a claim's label set is never exactly what was
                   passed here.

            connection_config: Pre-built SDK connection configuration
                object.  When provided this takes precedence over the
                individual ``api_url``, ``gateway_name`` and
                ``server_port`` parameters.  Accepts any
                ``SandboxConnectionConfig`` variant, including
                ``SandboxInClusterConnectionConfig`` for in-cluster
                agents that connect directly to sandbox pods.  That
                variant prefers the pod IP reported in the ``Sandbox``
                status and falls back to cluster DNS automatically —
                there is no flag to choose between them.

                Example::

                    from k8s_agent_sandbox.models import (
                        SandboxInClusterConnectionConfig,
                    )

                    backend = KubernetesSandbox(
                        warmpool_name="python-sandbox-pool",
                        connection_config=SandboxInClusterConnectionConfig(),
                    )

            shutdown_after_seconds: Automatic TTL-based cleanup.  When
                set, the Kubernetes controller deletes the
                ``SandboxClaim`` this many seconds after the sandbox pod
                finishes (succeeds or fails).  Maps to the upstream
                ``ttlSecondsAfterFinished`` lifecycle field.  Only
                effective in config-based mode when a new sandbox is
                created (ignored when ``sandbox`` or ``claim_name`` is
                provided).
            pod_labels: Labels stamped onto the running sandbox **Pod**
                via ``spec.additionalPodMetadata.labels``.  Unlike
                ``labels`` — which land on the ``SandboxClaim`` object —
                these are readable from inside the container through the
                Downward API.  Validated client-side for RFC 1123 syntax
                only; the controller may still reject reserved or
                restricted-domain keys.  Creation-time only.
            pod_annotations: Annotations stamped onto the running sandbox
                **Pod** via ``spec.additionalPodMetadata.annotations``.
                Creation-time only.
            volume_claim_templates: Raw ``PersistentVolumeClaim`` template
                fragments merged into ``spec.volumeClaimTemplates``, giving
                the sandbox durable storage instead of container-local
                scratch space.  Creation-time only.

                .. important::
                   A volume claim template only provides the *volume*.  The
                   ``SandboxTemplate`` pod spec must carry a matching
                   ``volumeMounts`` entry for the path to appear inside the
                   container, and the cluster needs a working
                   ``StorageClass``.

            env: Environment variables injected into the sandbox
                container via ``spec.env``.  Creation-time only.  Setting
                this forces a cold start from the warm-pool template
                instead of adopting a pre-warmed pod, which raises
                start-up latency.  Variable names are validated by the
                SDK when the sandbox is created, not at construction.
                Ignored when ``sandbox`` or ``claim_name`` is provided.
            router_namespace: Namespace of the ``sandbox-router-svc``
                Service that automatic ``kubectl port-forward``
                (development mode) tunnels into.  Only consulted when no
                ``connection_config``, ``api_url`` or ``gateway_name`` is
                given.  Must be a valid DNS label — this is enforced by
                the SDK at ``start()`` rather than at construction, since
                ``__init__`` never builds SDK objects.
        """
        _validate_init_args(
            sandbox=sandbox,
            warmpool_name=warmpool_name,
            claim_name=claim_name,
            connection_config=connection_config,
            api_url=api_url,
            gateway_name=gateway_name,
        )

        self._warmpool_name = warmpool_name
        self._namespace = namespace
        self._gateway_name = gateway_name
        self._gateway_namespace = gateway_namespace
        self._api_url = api_url
        self._server_port = server_port
        self._reuse_sandbox = reuse_sandbox
        self._max_output_size = max_output_size
        self._command_timeout = command_timeout
        self.enable_capture_offload = enable_capture_offload
        self._virtual_mode = virtual_mode
        self._skip_cleanup = skip_cleanup
        self._claim_name = claim_name
        self._labels = labels
        self._connection_config = connection_config
        self._shutdown_after_seconds = shutdown_after_seconds
        self._pod_labels = pod_labels
        self._pod_annotations = pod_annotations
        self._volume_claim_templates = volume_claim_templates
        self._env = env
        self._router_namespace = router_namespace
        self._owns_lifecycle = sandbox is None
        self._allow_prefixes = _normalise_prefixes(allow_prefixes)
        self._root_dir: str | None = _DEFAULT_ROOT_DIR if virtual_mode and root_dir is None else root_dir

        self._client: SandboxClient | None = None
        self._lock = threading.Lock()

        if sandbox is not None:
            self._sandbox: Sandbox | None = sandbox
            self._id: str = str(sandbox.claim_name) if sandbox.claim_name else str(uuid.uuid4())
            self._started = True
        else:
            self._sandbox = None
            self._id = str(uuid.uuid4())
            self._started = False

        logger.debug(
            "KubernetesSandbox created: id=%s warmpool=%s namespace=%s reuse=%s mode=%s"
            " allow_prefixes=%s root_dir=%s virtual_mode=%s skip_cleanup=%s"
            " claim_name=%s labels=%s pod_labels=%s owns_lifecycle=%s",
            self._id,
            self._warmpool_name,
            self._namespace,
            self._reuse_sandbox,
            _connection_mode_label(sandbox, gateway_name, api_url),
            self._allow_prefixes,
            self._root_dir,
            self._virtual_mode,
            self._skip_cleanup,
            self._claim_name,
            self._labels,
            self._pod_labels,
            self._owns_lifecycle,
        )

    # -- BaseSandbox abstract property -----------------------------------------

    @property
    def id(self) -> str:  # noqa: A003
        """Unique identifier for this sandbox backend instance.

        Returns the Kubernetes sandbox claim name if a sandbox is running,
        otherwise a stable UUID generated at construction time.

        Returns:
            A string identifier.  After ``start()`` this is the
            ``SandboxClaim`` name; before ``start()`` it is an
            auto-generated UUID.
        """
        if self._sandbox is not None and self._sandbox.claim_name is not None:
            return str(self._sandbox.claim_name)
        return self._id

    @property
    def claim_name(self) -> str | None:
        """Kubernetes ``SandboxClaim`` name of the running sandbox.

        Returns ``None`` before ``start()`` is called (unless a
        ``claim_name`` was passed to the constructor for reconnection).
        Persist this value to reconnect after a process restart.

        Returns:
            The claim name string, or ``None`` if no sandbox has been
            created yet and no ``claim_name`` was provided at
            construction time.
        """
        if self._sandbox is not None and self._sandbox.claim_name is not None:
            return str(self._sandbox.claim_name)
        return self._claim_name

    # -- Lifecycle -------------------------------------------------------------

    def start(self) -> None:
        """Eagerly create (or reconnect to) the sandbox pod.

        In config-based mode this creates the Kubernetes ``SandboxClaim``
        and waits for the sandbox pod to become ready.  When
        ``claim_name`` was provided, it reconnects to an existing pod
        instead.

        The call is idempotent: calling ``start()`` on an already-started
        backend is a no-op.

        Raises:
            k8s_agent_sandbox.exceptions.SandboxNotFoundError:
                If ``claim_name`` was specified but no matching
                ``SandboxClaim`` exists in the cluster.
            k8s_agent_sandbox.exceptions.SandboxWarmPoolNotFoundError:
                If ``warmpool_name`` does not name an existing
                ``SandboxWarmPool`` in ``namespace``.
            k8s_agent_sandbox.exceptions.SandboxTemplateNotFoundError:
                If the warm pool references a missing ``SandboxTemplate``.
            k8s_agent_sandbox.exceptions.SandboxClaimFailedError:
                If the claim reaches a terminal failure the controller will
                not recover from (e.g. rejected pod metadata, invalid
                volume claim templates).  These surface quickly rather
                than burning the full ready timeout.
            kubernetes.client.ApiException:
                On Kubernetes API errors (e.g. RBAC, namespace not found).
        """
        self._ensure_sandbox()

    def stop(self) -> None:
        """Destroy the current sandbox and release local resources.

        In config-based mode the Kubernetes ``SandboxClaim`` is deleted
        (unless ``skip_cleanup=True``).  In handle mode only the local
        connection is closed — the caller owns the Kubernetes resource
        lifecycle.

        The call is idempotent: calling ``stop()`` on an already-stopped
        backend is a no-op.
        """
        self._destroy_sandbox()

    def __enter__(self) -> KubernetesSandbox:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.stop()

    # -- BaseSandbox abstract methods ------------------------------------------

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Execute a shell command inside the sandbox.

        The command is wrapped in ``sh -c '...'`` so full POSIX shell
        semantics (pipes, redirects, ``&&``) work as expected.  The
        sandbox is created lazily on the first call.  In persistent mode
        (``reuse_sandbox=True``) a connection error triggers one automatic
        reconnect attempt before the exception propagates.

        Args:
            command: Full shell command string to execute.  May contain
                pipes, redirects, and chaining operators.
            timeout: Maximum time in seconds to wait for the command to
                complete.  If ``None``, uses the backend's default
                ``command_timeout``.

        Returns:
            An :class:`~deepagents.backends.protocol.ExecuteResponse`
            containing ``output`` (combined stdout + stderr),
            ``exit_code``, and a ``truncated`` flag indicating whether
            the output was clipped to ``max_output_size``.

        Raises:
            Exception: Propagated from the underlying SDK if the command
                cannot be dispatched (e.g. network error after retry
                exhaustion).
        """
        effective_timeout = timeout if timeout is not None else self._command_timeout
        logger.debug("execute: sandbox=%s command=%r timeout=%s", self.id, command, effective_timeout)
        self._ensure_sandbox()
        assert self._sandbox is not None  # ensured by _ensure_sandbox

        try:
            resp = self._run(command, timeout=effective_timeout)
        except Exception as exc:
            if self._reuse_sandbox and self._owns_lifecycle:
                logger.warning(
                    "execute: sandbox=%s connection lost (%s) — reconnecting",
                    self.id,
                    exc,
                )
                self._destroy_sandbox()
                self._ensure_sandbox()
                assert self._sandbox is not None
                resp = self._run(command, timeout=effective_timeout)
            else:
                logger.debug(
                    "execute: sandbox=%s command failed (not retrying): %s",
                    self.id,
                    exc,
                )
                raise

        logger.debug(
            "execute: sandbox=%s exit_code=%d output_len=%d truncated=%s",
            self.id,
            resp.exit_code,
            len(resp.output),
            resp.truncated,
        )
        return resp

    def execute_with_offload(
        self,
        command: str,
        capture_path: str,
        *,
        max_inline_bytes: int,
        max_capture_bytes: int | None = None,
        timeout: int | None = None,
    ) -> ExecuteOffloadResult:
        """Run *command*, leaving large output at a virtual-mode-resolved path.

        ``FilesystemMiddleware`` builds ``capture_path`` under
        ``/large_tool_results``.  With ``virtual_mode`` on, a later
        ``read_file`` of that pointer is resolved under ``root_dir``, so
        the file must be written at the resolved path or the pointer
        misses.  ``_resolve_virtual_path`` is idempotent, so the read
        lands on the same file.  A path that fails resolution falls back
        to a plain ``execute`` with ``offloaded=False``.

        ``allow_prefixes`` is not applied: the capture is written through
        ``execute``, which is outside that policy.

        Args:
            command: Shell command to run.
            capture_path: Where to leave output that exceeds the inline
                budget.  Resolved through virtual mode when enabled.
            max_inline_bytes: Output at or below this size is returned
                inline.
            max_capture_bytes: Hard cap on bytes written to
                *capture_path*.
            timeout: Per-command timeout in seconds.

        Returns:
            An :class:`~deepagents.backends.protocol.ExecuteOffloadResult`.
        """
        try:
            resolved = self._resolve_virtual_path(capture_path)
        except ValueError as exc:
            logger.debug(
                "execute_with_offload: capture path rejected path=%r reason=%s",
                capture_path,
                exc,
            )
            return ExecuteOffloadResult(offloaded=False, response=self.execute(command, timeout=timeout))
        return super().execute_with_offload(
            command,
            resolved,
            max_inline_bytes=max_inline_bytes,
            max_capture_bytes=max_capture_bytes,
            timeout=timeout,
        )

    async def aexecute_with_offload(
        self,
        command: str,
        capture_path: str,
        *,
        max_inline_bytes: int,
        max_capture_bytes: int | None = None,
        timeout: int | None = None,  # noqa: ASYNC109
    ) -> ExecuteOffloadResult:
        """Async ``execute_with_offload`` that keeps the virtual-mode path fix.

        The base implementation calls ``aexecute`` directly, which would
        write the capture file at the unresolved path.
        """
        return await asyncio.to_thread(
            self.execute_with_offload,
            command,
            capture_path,
            max_inline_bytes=max_inline_bytes,
            max_capture_bytes=max_capture_bytes,
            timeout=timeout,
        )

    # -- File operations with virtual-mode resolution & allow_prefixes ---------

    def write(self, file_path: str, content: str) -> WriteResult:
        """Create or overwrite a file inside the sandbox.

        The path is first resolved through virtual-mode (if enabled) and
        then checked against the ``allow_prefixes`` policy.  If either
        check fails, a :class:`~deepagents.backends.protocol.WriteResult`
        with a descriptive ``error`` string is returned — no command is
        sent to the container.

        Args:
            file_path: Absolute or virtual path of the file to write.
                Parent directories are created automatically.
            content: UTF-8 text content to write.

        Returns:
            A :class:`~deepagents.backends.protocol.WriteResult`.
            On success ``error`` is ``None``; on failure it contains a
            human-readable message (e.g. path policy violation,
            permission denied inside the container).
        """
        try:
            resolved = self._resolve_virtual_path(file_path)
        except ValueError as exc:
            logger.debug("write: path resolution failed path=%r reason=%s", file_path, exc)
            return WriteResult(error=str(exc))
        allow_error = self._check_allow_prefix(resolved)
        if allow_error is not None:
            logger.debug("write: denied path=%r reason=%s", file_path, allow_error)
            return WriteResult(error=allow_error)
        result = super().write(resolved, content)
        if result.error and "PermissionError" in result.error:
            logger.warning(
                "write: container permission denied for path=%r (resolved=%r). "
                "The sandbox policy (allow_prefixes) permits this path, but the "
                "container's OS user cannot write to it. Ensure the target "
                "directory is writable in the SandboxTemplate pod spec "
                "(e.g. use a writable volume mount or a directory like /tmp).",
                file_path,
                resolved,
            )
        return result

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Edit a file by replacing an exact string.

        The path is resolved through virtual-mode (if enabled) and
        checked against the ``allow_prefixes`` policy before the
        replacement is executed inside the container.

        Args:
            file_path: Absolute or virtual path of the file to edit.
            old_string: The exact substring to search for.
            new_string: The replacement text.
            replace_all: If ``True`` replace every occurrence of
                *old_string*; if ``False`` (default) replace only the
                first occurrence.

        Returns:
            An :class:`~deepagents.backends.protocol.EditResult`.
            On success ``error`` is ``None``; on failure it contains a
            human-readable message.
        """
        try:
            resolved = self._resolve_virtual_path(file_path)
        except ValueError as exc:
            logger.debug("edit: path resolution failed path=%r reason=%s", file_path, exc)
            return EditResult(error=str(exc))
        allow_error = self._check_allow_prefix(resolved)
        if allow_error is not None:
            logger.debug("edit: denied path=%r reason=%s", file_path, allow_error)
            return EditResult(error=allow_error)
        result = super().edit(resolved, old_string, new_string, replace_all)
        if result.error and "PermissionError" in result.error:
            logger.warning(
                "edit: container permission denied for path=%r (resolved=%r). "
                "The sandbox policy (allow_prefixes) permits this path, but the "
                "container's OS user cannot write to it. Ensure the target "
                "directory is writable in the SandboxTemplate pod spec "
                "(e.g. use a writable volume mount or a directory like /tmp).",
                file_path,
                resolved,
            )
        return result

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Read text content from a file inside the sandbox.

        Args:
            file_path: Absolute or virtual path of the file to read.
            offset: 0-based line offset to start reading from.
            limit: Maximum number of lines to return.

        Returns:
            A :class:`~deepagents.backends.protocol.ReadResult` with the
            file content.  On failure ``error`` describes the reason
            (e.g. ``"file_not_found"``).
        """
        try:
            resolved = self._resolve_virtual_path(file_path)
        except ValueError as exc:
            return ReadResult(error=str(exc))
        return super().read(resolved, offset, limit)

    def ls(self, path: str) -> LsResult:
        """List directory contents inside the sandbox.

        Args:
            path: Absolute or virtual directory path to list.

        Returns:
            An :class:`~deepagents.backends.protocol.LsResult` containing
            the directory entries.  On failure ``error`` describes the
            reason.
        """
        try:
            resolved = self._resolve_virtual_path(path)
        except ValueError as exc:
            return LsResult(error=str(exc))
        return super().ls(resolved)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Find files matching a glob pattern inside the sandbox.

        Args:
            pattern: Shell-style glob pattern (e.g. ``"*.py"``,
                ``"**/*.json"``).
            path: Base directory to search from.  ``None`` (default)
                searches ``/``, or ``root_dir`` when ``virtual_mode`` is
                enabled.  A supplied path is resolved through virtual mode.

        Returns:
            A :class:`~deepagents.backends.protocol.GlobResult` with
            matching file paths.  On failure ``error`` describes the
            reason.
        """
        if path is not None:
            try:
                path = self._resolve_virtual_path(path)
            except ValueError as exc:
                return GlobResult(error=str(exc))
        elif self._virtual_mode and self._root_dir is not None:
            path = self._root_dir
        return super().glob(pattern, path)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        """Search for a text pattern inside sandbox files.

        When ``virtual_mode`` is enabled and *path* is not specified, the
        search is automatically scoped to ``root_dir``.

        Args:
            pattern: Text or regex pattern to search for.
            path: Directory or file path to search within.  ``None``
                searches the entire filesystem (or ``root_dir`` in
                virtual mode).
            glob: Optional glob filter to restrict which files are
                searched (e.g. ``"*.py"``).
            max_count: Optional cap on the number of matches returned.
                ``None`` returns every match.  Forwarded so the base
                implementation can stop the search at the cap; the
                middleware detects support by inspecting this signature.

        Returns:
            A :class:`~deepagents.backends.protocol.GrepResult` with
            matching lines and file locations.  On failure ``error``
            describes the reason.
        """
        if path is not None:
            try:
                path = self._resolve_virtual_path(path)
            except ValueError as exc:
                return GrepResult(error=str(exc))
        elif self._virtual_mode and self._root_dir is not None:
            path = self._root_dir
        return super().grep(pattern, path, glob, max_count=max_count)

    def delete(self, file_path: str) -> DeleteResult:
        """Delete a file or directory inside the sandbox.

        The path is resolved through virtual mode (if enabled) and
        checked against the ``allow_prefixes`` policy before ``rm -rf``
        runs inside the container.  ``BaseSandbox.delete`` applies no
        path policy of its own.

        Args:
            file_path: Absolute or virtual path to delete.  Directories
                are removed recursively.

        Returns:
            A :class:`~deepagents.backends.protocol.DeleteResult`.
            On success ``error`` is ``None``; on failure it contains a
            human-readable message.
        """
        try:
            resolved = self._resolve_virtual_path(file_path)
        except ValueError as exc:
            logger.debug("delete: path resolution failed path=%r reason=%s", file_path, exc)
            return DeleteResult(error=str(exc))
        allow_error = self._check_allow_prefix(resolved)
        if allow_error is not None:
            logger.debug("delete: denied path=%r reason=%s", file_path, allow_error)
            return DeleteResult(error=allow_error)
        return super().delete(resolved)

    # deepagents 0.7 implements these by calling ``aexecute`` directly, which
    # skips the sync overrides above.  Routing back through them keeps
    # ``allow_prefixes`` and ``virtual_mode`` on the async (``ainvoke``) path.
    # ``aexecute``, ``adelete``, ``aupload_files`` and ``adownload_files``
    # already delegate to the sync methods via ``asyncio.to_thread``.

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Async ``read`` that applies virtual-mode path resolution."""
        return await asyncio.to_thread(self.read, file_path, offset, limit)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        """Async ``write`` that applies path policy before uploading."""
        return await asyncio.to_thread(self.write, file_path, content)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Async ``edit`` that applies path policy before editing."""
        return await asyncio.to_thread(self.edit, file_path, old_string, new_string, replace_all)

    async def als(self, path: str) -> LsResult:
        """Async ``ls`` that applies virtual-mode path resolution."""
        return await asyncio.to_thread(self.ls, path)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        """Async ``grep`` that applies virtual-mode path resolution."""
        return await asyncio.to_thread(self.grep, pattern, path, glob, max_count=max_count)

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Async ``glob`` that applies virtual-mode path resolution."""
        return await asyncio.to_thread(self.glob, pattern, path)

    # -- File transfer ---------------------------------------------------------

    def upload_files(
        self,
        files: list[tuple[str, bytes]],
    ) -> list[FileUploadResponse]:
        """Upload one or more files into the sandbox.

        Each file is transferred by encoding its content as base64 and
        piping it through the sandbox shell.  This approach is used
        instead of the native SDK ``write()`` endpoint, which only
        supports a fixed upload directory and ignores full paths.

        Parent directories are created automatically.  Virtual-mode path
        resolution is applied when enabled.

        Args:
            files: A list of ``(path, content)`` tuples where *path* is
                an absolute (or virtual) POSIX path inside the container
                and *content* is the raw file bytes.

        Returns:
            A list of :class:`~deepagents.backends.protocol.FileUploadResponse`
            objects, one per input file, in the same order.  Each
            response contains the ``path`` and an ``error`` that is
            ``None`` on success or a
            :data:`~deepagents.backends.protocol.FileOperationError`
            literal on failure.
        """
        logger.debug(
            "upload_files: sandbox=%s file_count=%d",
            self.id,
            len(files),
        )
        self._ensure_sandbox()
        assert self._sandbox is not None

        results: list[FileUploadResponse] = []
        for path, content in files:
            try:
                resolved = self._resolve_virtual_path(path)
            except ValueError:
                results.append(FileUploadResponse(path=path, error="invalid_path"))
                continue
            error = _validate_path(resolved)
            if error is not None:
                logger.debug("upload_files: invalid path %r", path)
                results.append(FileUploadResponse(path=path, error=error))
                continue
            try:
                resp = self._upload_one(resolved, content)
                if resp.exit_code != 0:
                    file_error = _classify_error(resp.output)
                    logger.debug(
                        "upload_files: sandbox=%s path=%s failed (%s)",
                        self.id,
                        path,
                        file_error,
                    )
                    results.append(FileUploadResponse(path=path, error=file_error))
                else:
                    logger.debug(
                        "upload_files: sandbox=%s path=%s size=%d OK",
                        self.id,
                        path,
                        len(content),
                    )
                    results.append(FileUploadResponse(path=path, error=None))
            except Exception as exc:
                logger.warning("upload_files: sandbox=%s path=%s exception: %s", self.id, path, exc)
                results.append(FileUploadResponse(path=path, error="invalid_path"))
        return results

    def _upload_one(self, resolved: str, content: bytes) -> ExecuteResponse:
        """Write *content* to *resolved*, splitting large payloads into chunks.

        The runtime passes the whole ``sh -c`` command to the kernel as a
        single argument, which Linux caps at ``MAX_ARG_STRLEN`` (128 KiB).
        Payloads above ``_UPLOAD_CHUNK_SIZE`` are therefore appended to a
        ``.b64part`` file chunk by chunk and decoded in place at the end.
        """
        b64 = base64.b64encode(content).decode("ascii")
        escaped_path = shlex.quote(resolved)
        if len(b64) <= _UPLOAD_CHUNK_SIZE:
            return self._run_raw(
                f"mkdir -p $(dirname {escaped_path}) && printf '%s' '{b64}' | base64 -d > {escaped_path}"
            )

        escaped_part = shlex.quote(f"{resolved}.b64part")
        resp = self._run_raw(f"mkdir -p $(dirname {escaped_path}) && : > {escaped_part}")
        for start in range(0, len(b64), _UPLOAD_CHUNK_SIZE):
            if resp.exit_code != 0:
                break
            chunk = b64[start : start + _UPLOAD_CHUNK_SIZE]
            resp = self._run_raw(f"printf '%s' '{chunk}' >> {escaped_part}")
        if resp.exit_code == 0:
            resp = self._run_raw(f"base64 -d {escaped_part} > {escaped_path} && rm -f {escaped_part}")
        if resp.exit_code != 0:
            self._run_raw(f"rm -f {escaped_part}")
        return resp

    def download_files(
        self,
        paths: list[str],
    ) -> list[FileDownloadResponse]:
        """Download one or more files from the sandbox.

        Files are read by running ``base64 <path>`` inside the container
        and decoding the output.  This shell-based approach is used
        because the ``k8s-agent-sandbox`` runtime restricts its native
        ``/download`` endpoint to the ``/app`` directory, making it
        incompatible with arbitrary absolute paths.

        Virtual-mode path resolution is applied when enabled.

        Args:
            paths: A list of absolute (or virtual) POSIX paths to
                download.

        Returns:
            A list of :class:`~deepagents.backends.protocol.FileDownloadResponse`
            objects, one per input path, in the same order.  Each
            response contains the ``path``, the raw ``content`` bytes
            (or ``None`` on failure), and an ``error`` that is ``None``
            on success.
        """
        return self._download_files_shell(paths)

    def _download_files_shell(
        self,
        paths: list[str],
    ) -> list[FileDownloadResponse]:
        """Download files via base64-encoded shell commands."""
        logger.debug(
            "download_files: sandbox=%s file_count=%d mode=shell",
            self.id,
            len(paths),
        )
        self._ensure_sandbox()
        assert self._sandbox is not None

        results: list[FileDownloadResponse] = []
        for path in paths:
            try:
                resolved = self._resolve_virtual_path(path)
            except ValueError:
                results.append(FileDownloadResponse(path=path, content=None, error="invalid_path"))
                continue
            error = _validate_path(resolved)
            if error is not None:
                logger.debug("download_files: invalid path %r", path)
                results.append(FileDownloadResponse(path=path, content=None, error=error))
                continue
            try:
                escaped_path = shlex.quote(resolved)
                resp = self._run_raw(f"base64 {escaped_path}")
                if resp.exit_code != 0:
                    file_error = _classify_error(resp.output)
                    logger.debug(
                        "download_files: sandbox=%s path=%s failed (%s)",
                        self.id,
                        path,
                        file_error,
                    )
                    results.append(FileDownloadResponse(path=path, content=None, error=file_error))
                else:
                    content = base64.b64decode(resp.output.strip())
                    logger.debug(
                        "download_files: sandbox=%s path=%s size=%d OK",
                        self.id,
                        path,
                        len(content),
                    )
                    results.append(FileDownloadResponse(path=path, content=content, error=None))
            except Exception as exc:
                logger.warning("download_files: sandbox=%s path=%s exception: %s", self.id, path, exc)
                results.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
        return results

    def _download_files_native(
        self,
        paths: list[str],
    ) -> list[FileDownloadResponse]:
        """Download files via the native SDK HTTP transfer."""
        logger.debug(
            "download_files: sandbox=%s file_count=%d mode=native",
            self.id,
            len(paths),
        )
        self._ensure_sandbox()
        sandbox = self._sandbox
        assert sandbox is not None

        results: list[FileDownloadResponse] = []
        for path in paths:
            try:
                resolved = self._resolve_virtual_path(path)
            except ValueError:
                results.append(FileDownloadResponse(path=path, content=None, error="invalid_path"))
                continue
            error = _validate_path(resolved)
            if error is not None:
                logger.debug("download_files: invalid path %r", path)
                results.append(FileDownloadResponse(path=path, content=None, error=error))
                continue
            try:
                content = sandbox.files.read(resolved)
                logger.debug(
                    "download_files: sandbox=%s path=%s size=%d OK (native)",
                    self.id,
                    path,
                    len(content),
                )
                results.append(FileDownloadResponse(path=path, content=content, error=None))
            except Exception as exc:
                logger.warning("download_files: sandbox=%s path=%s exception: %s", self.id, path, exc)
                error_str = str(exc).lower()
                if "permission" in error_str or "403" in error_str:
                    file_error: FileOperationError = "permission_denied"
                else:
                    file_error = "file_not_found"
                results.append(FileDownloadResponse(path=path, content=None, error=file_error))
        return results

    # -- Internals -------------------------------------------------------------

    def _check_allow_prefix(self, file_path: str) -> str | None:
        """Check whether *file_path* passes the ``allow_prefixes`` policy.

        Args:
            file_path: Resolved absolute path to check.

        Returns:
            ``None`` if the path is allowed (or no policy is configured);
            a human-readable error message string otherwise.
        """
        if self._allow_prefixes is None:
            return None
        for prefix in self._allow_prefixes:
            if file_path.startswith(prefix):
                return None
        return f"Path {file_path!r} is not under any allowed prefix: {self._allow_prefixes}"

    def _resolve_virtual_path(self, path: str) -> str:
        """Resolve a virtual path to an absolute path under ``root_dir``.

        When ``virtual_mode`` is disabled the path is returned unchanged.
        When enabled, path traversal (``..``, ``~``) is rejected and the
        path is anchored under ``root_dir``.

        The method is idempotent: if *path* already starts with ``root_dir``
        it is validated but not re-prefixed.  This avoids double-resolution
        when ``super().write()`` internally calls ``self.upload_files()``.
        """
        if not self._virtual_mode or self._root_dir is None:
            return path

        if ".." in path or path.startswith("~"):
            msg = f"Path traversal not allowed: {path!r}"
            raise ValueError(msg)

        root_normalized = posixpath.normpath(self._root_dir)

        # Already resolved — validate but don't re-prefix.
        if path.startswith(root_normalized + "/") or path == root_normalized:
            normalized = posixpath.normpath(path)
            if not normalized.startswith(root_normalized + "/") and normalized != root_normalized:
                msg = f"Path {path!r} resolves outside root directory {self._root_dir!r}"
                raise ValueError(msg)
            return normalized

        vpath = path if path.startswith("/") else "/" + path
        resolved = self._root_dir.rstrip("/") + vpath

        normalized = posixpath.normpath(resolved)
        if not normalized.startswith(root_normalized + "/") and normalized != root_normalized:
            msg = f"Path {path!r} resolves outside root directory {self._root_dir!r}"
            raise ValueError(msg)

        return normalized

    def _run(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Execute a user command wrapped in ``sh -c`` and return the response.

        The sandbox runtime's ``/execute`` endpoint runs commands without a
        shell, so pipes, redirects, and chaining operators would be
        interpreted literally.  Wrapping in ``sh -c`` ensures full POSIX
        shell semantics.

        Args:
            command: Shell command string.
            timeout: Per-command timeout in seconds.

        Returns:
            An :class:`~deepagents.backends.protocol.ExecuteResponse`.
        """
        resp = self._run_raw(command, timeout=timeout)
        return resp

    def _run_raw(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Low-level execute via SDK: wraps in ``sh -c`` and maps result."""
        assert self._sandbox is not None
        effective_timeout = timeout if timeout is not None else self._command_timeout
        shell_cmd = f"sh -c {shlex.quote(command)}"
        logger.debug("_run_raw: sandbox=%s shell_cmd=%r", self.id, shell_cmd)
        result = self._sandbox.commands.run(shell_cmd, timeout=effective_timeout)

        parts: list[str] = []
        if result.stdout:
            parts.append(result.stdout)
        if result.stderr:
            parts.append(result.stderr)
        output = "\n".join(parts)

        truncated = len(output) > self._max_output_size
        if truncated:
            logger.debug(
                "_run_raw: sandbox=%s output truncated from %d to %d bytes",
                self.id,
                len(output),
                self._max_output_size,
            )
            output = output[: self._max_output_size]

        return ExecuteResponse(
            output=output,
            exit_code=result.exit_code,
            truncated=truncated,
        )

    def _ensure_sandbox(self) -> None:
        """Create or reconnect the sandbox.  Thread-safe.

        When ``claim_name`` was provided at construction time the SDK
        ``get_sandbox()`` method is used to re-attach to an existing
        SandboxClaim instead of creating a new one.
        """
        if self._started:
            return
        with self._lock:
            if self._started:
                return
            self._client = self._create_client()
            if self._claim_name is not None:
                self._sandbox = self._client.get_sandbox(
                    claim_name=self._claim_name,
                    namespace=self._namespace,
                )
                logger.info("Sandbox reconnected: %s (claim=%s)", self.id, self._claim_name)
            else:
                assert self._warmpool_name is not None  # validated in __init__
                create_kwargs: dict[str, Any] = {
                    "warmpool": self._warmpool_name,
                    "namespace": self._namespace,
                    "labels": self._labels,
                }
                # Optional kwargs are forwarded only when set, so the call
                # site stays readable and each one is individually assertable.
                if self._shutdown_after_seconds is not None:
                    create_kwargs["shutdown_after_seconds"] = self._shutdown_after_seconds
                if self._volume_claim_templates is not None:
                    create_kwargs["volume_claim_templates"] = self._volume_claim_templates
                if self._pod_labels is not None:
                    create_kwargs["pod_labels"] = self._pod_labels
                if self._pod_annotations is not None:
                    create_kwargs["pod_annotations"] = self._pod_annotations
                if self._env is not None:
                    create_kwargs["env"] = self._env
                self._sandbox = self._client.create_sandbox(**create_kwargs)
                logger.info("Sandbox started: %s", self.id)
            self._started = True

    def _destroy_sandbox(self) -> None:
        """Destroy the current sandbox.  Thread-safe and idempotent.

        In handle mode (``sandbox`` was passed to the constructor) only the
        local connection is closed — the caller owns the Kubernetes
        resource lifecycle.

        In config-based mode, when ``skip_cleanup=True`` the Kubernetes
        ``SandboxClaim`` is preserved so the sandbox pod keeps running.
        Local resources (port-forward, tracing) are still released.
        """
        with self._lock:
            if not self._started:
                return

            sandbox = self._sandbox
            if sandbox is not None and not self._owns_lifecycle:
                _disconnect(sandbox, "handle mode")
                self._sandbox = None
            elif sandbox is not None and self._client is not None:
                if self._skip_cleanup:
                    _disconnect(sandbox, "skip_cleanup=True")
                else:
                    try:
                        self._client.delete_sandbox(sandbox.claim_name, self._namespace)
                    except Exception as exc:
                        logger.warning("Error during sandbox cleanup: %s", exc)
                    logger.info("Sandbox stopped")
                self._sandbox = None
                self._client = None
            self._started = False

    def _create_client(self) -> SandboxClient:
        """Build a new ``SandboxClient`` from stored configuration."""
        # See the TYPE_CHECKING import: keep the package re-export so tests
        # can patch ``k8s_agent_sandbox.SandboxClient``.
        from k8s_agent_sandbox import SandboxClient as _SandboxClient  # pyright: ignore[reportPrivateImportUsage]
        from k8s_agent_sandbox.models import (
            SandboxDirectConnectionConfig,
            SandboxGatewayConnectionConfig,
            SandboxLocalTunnelConnectionConfig,
        )

        if self._connection_config is not None:
            resolved_config = self._connection_config
        elif self._api_url is not None:
            resolved_config = SandboxDirectConnectionConfig(
                api_url=self._api_url,
                server_port=self._server_port,
            )
        elif self._gateway_name is not None:
            resolved_config = SandboxGatewayConnectionConfig(
                gateway_name=self._gateway_name,
                gateway_namespace=self._gateway_namespace,
                server_port=self._server_port,
            )
        else:
            resolved_config = SandboxLocalTunnelConnectionConfig(
                server_port=self._server_port,
                router_namespace=self._router_namespace,
            )

        logger.debug("_create_client: connection_config=%s", resolved_config)
        return _SandboxClient(connection_config=resolved_config)


@dataclass(frozen=True)
class _MappedPath:
    """Absolute sandbox path plus the sandboxd-relative path the REST API expects."""

    absolute: str
    relative: str
    error: str | None = None
    code: FileOperationError | None = None


class SandboxdBackend(KubernetesSandbox):
    """Sandbox backend whose file tools speak sandboxd's REST filesystem API.

    ``execute`` still runs over gRPC ``ProcessService``. ``read``, ``write``,
    ``edit``, ``ls``, ``grep``, ``glob``, ``delete``, ``upload_files`` and
    ``download_files`` use ``PUT``/``GET``/``HEAD``/``DELETE`` on
    ``/v1/files`` instead of the ``python3 -c`` scripts ``BaseSandbox``
    ships through the shell. The stock ``sandboxd`` image has no Python
    interpreter, so those scripts cannot run there.

    The class stays a :class:`~deepagents.backends.sandbox.BaseSandbox`.
    ``FilesystemMiddleware`` only offloads large ``execute`` output for that
    type; dropping the base class would silently disable capture offload.

    Paths are real absolute paths. The REST API only sees files under
    ``sandboxd_root`` (the daemon's ``--root-dir``, ``/workspace`` by
    default). ``/workspace/src/a.py`` is sent as ``src/a.py``. A path
    outside that root is an ``invalid_path`` error.

    ``FilesystemMiddleware`` writes oversized ``execute`` output to
    ``/large_tool_results/<id>``, which is outside ``/workspace``. That
    prefix is rerooted to ``<sandboxd_root>/large_tool_results`` on both
    the shell write and the later ``read``, so the pointer still resolves.
    ``allow_prefixes`` does not apply to that capture file.

    ``grep`` and ``glob`` walk the tree with one REST listing per directory
    and, for ``grep``, one read per file. Files larger than
    ``grep_max_file_bytes`` and files that are not UTF-8 are skipped.
    """

    def __init__(
        self,
        *,
        sandboxd_root: str = _DEFAULT_SANDBOXD_ROOT,
        grep_max_file_bytes: int = _DEFAULT_GREP_MAX_FILE_BYTES,
        connection_config: SandboxConnectionConfig | None = None,
        api_url: str | None = None,
        gateway_name: str | None = None,
        sandbox: Sandbox | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise a sandboxd backend.

        Args:
            sandboxd_root: Absolute directory the sandboxd daemon confines
                its filesystem API to. Matches ``--root-dir``.
            grep_max_file_bytes: Skip files larger than this during
                ``grep``. The file is not downloaded.
            connection_config: Must be a ``SandboxdPodTunnelConnectionConfig``
                when supplied. The default port-forwards REST ``8080`` and
                gRPC ``9090`` to the pod.
            api_url: Rejected. The sandbox router cannot proxy gRPC.
            gateway_name: Rejected. The sandbox router cannot proxy gRPC.
            sandbox: Pre-created handle from a sandboxd client. Lifecycle
                stays with the caller, as in :class:`KubernetesSandbox`.
            **kwargs: Forwarded to :class:`KubernetesSandbox`, including
                ``warmpool_name``, ``namespace``, ``env`` and
                ``enable_capture_offload``.

        Raises:
            ValueError: If ``api_url`` or ``gateway_name`` is set, if
                ``connection_config`` is not a sandboxd tunnel config, if
                ``sandboxd_root`` is not absolute, or if ``sandbox`` is a
                handle whose connector is not the sandboxd runtime.
        """
        if api_url is not None or gateway_name is not None:
            msg = "SandboxdBackend cannot use api_url or gateway_name; the sandbox router cannot proxy gRPC"
            raise ValueError(msg)
        if grep_max_file_bytes < 0:
            msg = "grep_max_file_bytes must be greater than or equal to zero"
            raise ValueError(msg)
        root = posixpath.normpath(sandboxd_root)
        if not root.startswith("/"):
            msg = f"sandboxd_root must be an absolute path, got {sandboxd_root!r}"
            raise ValueError(msg)

        # Imported here so constructing the config does not pull the SDK in
        # at module import, and so __init__ still never contacts the cluster.
        from k8s_agent_sandbox.models import SandboxdPodTunnelConnectionConfig

        if connection_config is None:
            connection_config = SandboxdPodTunnelConnectionConfig()
        elif not isinstance(connection_config, SandboxdPodTunnelConnectionConfig):
            msg = "SandboxdBackend requires a SandboxdPodTunnelConnectionConfig"
            raise ValueError(msg)

        if sandbox is not None:
            connector = getattr(sandbox, "connector", None)
            is_sandboxd = getattr(connector, "is_sandboxd", None)
            if callable(is_sandboxd) and is_sandboxd() is False:
                msg = "SandboxdBackend handle must use the sandboxd runtime"
                raise ValueError(msg)

        self._sandboxd_root = root
        self._grep_max_file_bytes = grep_max_file_bytes
        super().__init__(
            sandbox=sandbox,
            connection_config=connection_config,
            **kwargs,
        )

    def execute_with_offload(
        self,
        command: str,
        capture_path: str,
        *,
        max_inline_bytes: int,
        max_capture_bytes: int | None = None,
        timeout: int | None = None,
    ) -> ExecuteOffloadResult:
        """Write the capture file where a later REST read of the pointer looks.

        ``/large_tool_results/<id>`` is rerooted under ``sandboxd_root``
        before the shell wrapper runs. The pointer the middleware keeps is
        still the original path; :meth:`read` applies the same reroot.
        """
        try:
            resolved = self._resolve_virtual_path(capture_path)
            resolved = self._reroot_capture(resolved)
        except ValueError as exc:
            logger.debug(
                "execute_with_offload: capture path rejected path=%r reason=%s",
                capture_path,
                exc,
            )
            return ExecuteOffloadResult(offloaded=False, response=self.execute(command, timeout=timeout))
        return super().execute_with_offload(
            command,
            resolved,
            max_inline_bytes=max_inline_bytes,
            max_capture_bytes=max_capture_bytes,
            timeout=timeout,
        )

    def write(self, file_path: str, content: str) -> WriteResult:
        """Create or overwrite a file through sandboxd's REST ``PUT``."""
        mapped = self._to_rest_path(file_path, mutate=True)
        if mapped.error is not None:
            return WriteResult(error=mapped.error)
        if not mapped.relative:
            return WriteResult(error=f"Path {mapped.absolute!r} does not name a file")
        try:
            self._filesystem().write(mapped.relative, content.encode("utf-8"), timeout=self._command_timeout)
        except Exception as exc:
            return WriteResult(error=self._file_error_message(exc, file_path, op="write"))
        return WriteResult(path=mapped.absolute)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Read a file through sandboxd's REST ``GET`` and slice the requested lines."""
        mapped = self._to_rest_path(file_path, mutate=False)
        if mapped.error is not None:
            return ReadResult(error=mapped.error)
        if not mapped.relative:
            return ReadResult(error="is_directory")
        try:
            payload = self._filesystem().read(mapped.relative, timeout=self._command_timeout)
        except Exception as exc:
            return ReadResult(error=self._file_error_message(exc, file_path, op="read"))
        if self._is_directory_payload(mapped.relative, payload):
            return ReadResult(error="is_directory")
        try:
            text = payload.decode("utf-8")
            file_data = create_file_data(text)
        except UnicodeDecodeError:
            file_data = create_file_data(base64.b64encode(payload).decode("ascii"), encoding="base64")
        return slice_read_response(file_data, offset, limit)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Replace an exact string by reading and writing the file over REST."""
        mapped = self._to_rest_path(file_path, mutate=True)
        if mapped.error is not None:
            return EditResult(error=mapped.error)
        if not mapped.relative:
            return EditResult(error="is_directory")
        try:
            payload = self._filesystem().read(mapped.relative, timeout=self._command_timeout)
        except Exception as exc:
            return EditResult(error=self._file_error_message(exc, file_path, op="edit"))
        if self._is_directory_payload(mapped.relative, payload):
            return EditResult(error="is_directory")
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            return EditResult(error=f"File {mapped.absolute!r} is not valid UTF-8")
        replaced = perform_string_replacement(text, old_string, new_string, replace_all)
        if isinstance(replaced, str):
            return EditResult(error=replaced)
        new_content, occurrences = replaced
        try:
            self._filesystem().write(mapped.relative, new_content.encode("utf-8"), timeout=self._command_timeout)
        except Exception as exc:
            return EditResult(error=self._file_error_message(exc, file_path, op="edit"))
        return EditResult(path=mapped.absolute, occurrences=occurrences)

    def ls(self, path: str) -> LsResult:
        """List one directory through sandboxd's REST directory listing."""
        mapped = self._to_rest_path(path, mutate=False)
        if mapped.error is not None:
            return LsResult(error=mapped.error)
        try:
            entries = self._filesystem().list(mapped.relative, timeout=self._command_timeout)
        except Exception as exc:
            return LsResult(error=self._file_error_message(exc, path, op="ls"))
        infos = [self._file_info(_join_relative(mapped.relative, entry.name), entry) for entry in entries]
        infos.sort(key=lambda info: info["path"])
        return LsResult(entries=infos)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Find files by walking sandboxd listings and applying the shared glob contract."""
        try:
            matcher = compile_grep_include_glob(pattern)
        except InvalidGlobPatternError as exc:
            return GlobResult(error=str(exc))
        files, error = self._walk_matching(path, matcher)
        if error is not None:
            return GlobResult(error=error)
        matches = [self._file_info(relative, entry) for relative, entry in files]
        matches.sort(key=lambda info: info.get("modified_at", ""), reverse=True)
        return GlobResult(matches=matches)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        """Search file text by walking sandboxd and reading each candidate over REST."""
        if max_count is not None and max_count < 0:
            return GrepResult(error="max_count must be greater than or equal to zero")
        try:
            matcher = compile_grep_include_glob(glob) if glob is not None else None
        except InvalidGlobPatternError as exc:
            return GrepResult(error=str(exc))
        candidates, error = self._walk_matching(path, matcher)
        if error is not None:
            return GrepResult(error=error)
        matches: list[GrepMatch] = []
        for relative, entry in candidates:
            text = self._read_grep_candidate(relative, entry)
            if text is None:
                continue
            found = _grep_lines(text, pattern, self._absolute_from_relative(relative))
            if max_count is not None and len(matches) + len(found) > max_count:
                matches.extend(found[: max_count - len(matches)])
                return GrepResult(matches=matches, truncated=True)
            matches.extend(found)
        return GrepResult(matches=matches, truncated=False)

    def _walk_matching(
        self, path: str | None, matcher: Callable[[str], bool] | None
    ) -> tuple[list[tuple[str, Any]], str | None]:
        """Walk the search root and keep files whose path relative to it satisfies *matcher*."""
        start, error = self._search_root(path)
        if error is not None or start is None:
            return [], error
        files, walk_error = self._collect_files(start.relative)
        if walk_error is not None:
            return [], walk_error
        return [
            (relative, entry)
            for relative, entry in files
            if matcher is None or matcher(self._relative_to(relative, start.relative))
        ], None

    def _read_grep_candidate(self, relative: str, entry: Any) -> str | None:
        """Return the UTF-8 text of *relative*, or ``None`` if grep should skip it."""
        if entry.size > self._grep_max_file_bytes:
            logger.debug("grep: skipping oversized file path=%s size=%d", relative, entry.size)
            return None
        try:
            payload = self._filesystem().read(relative, timeout=self._command_timeout)
        except Exception as exc:
            logger.debug("grep: skipping unreadable file path=%s reason=%s", relative, exc)
            return None
        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError:
            logger.debug("grep: skipping non-utf8 file path=%s", relative)
            return None

    def delete(self, file_path: str) -> DeleteResult:
        """Delete a path recursively through sandboxd's REST ``DELETE``."""
        mapped = self._to_rest_path(file_path, mutate=True)
        if mapped.error is not None:
            return DeleteResult(error=mapped.error)
        if not mapped.relative:
            return DeleteResult(error=f"Path {mapped.absolute!r} is the sandboxd root and cannot be deleted")
        try:
            filesystem = self._filesystem()
            if not filesystem.exists(mapped.relative, timeout=self._command_timeout):
                return DeleteResult(error="file_not_found")
            filesystem.delete(mapped.relative, recursive=True, timeout=self._command_timeout)
        except Exception as exc:
            return DeleteResult(error=self._file_error_message(exc, file_path, op="delete"))
        return DeleteResult(path=mapped.absolute)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload files with one sandboxd REST ``PUT`` each."""
        results: list[FileUploadResponse] = []
        for path, content in files:
            mapped = self._to_rest_path(path, mutate=True)
            if mapped.error is not None:
                results.append(FileUploadResponse(path=path, error=mapped.code or "invalid_path"))
                continue
            if not mapped.relative:
                results.append(FileUploadResponse(path=path, error="invalid_path"))
                continue
            try:
                self._filesystem().write(mapped.relative, content, timeout=self._command_timeout)
            except Exception as exc:
                code, _message = self._classify_exception(exc)
                results.append(FileUploadResponse(path=path, error=code))
                continue
            results.append(FileUploadResponse(path=path, error=None))
        return results

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download files with one sandboxd REST ``GET`` each."""
        results: list[FileDownloadResponse] = []
        for path in paths:
            mapped = self._to_rest_path(path, mutate=False)
            if mapped.error is not None:
                results.append(FileDownloadResponse(path=path, content=None, error=mapped.code or "invalid_path"))
                continue
            if not mapped.relative:
                results.append(FileDownloadResponse(path=path, content=None, error="is_directory"))
                continue
            try:
                payload = self._filesystem().read(mapped.relative, timeout=self._command_timeout)
            except Exception as exc:
                code, _message = self._classify_exception(exc)
                results.append(FileDownloadResponse(path=path, content=None, error=code))
                continue
            if self._is_directory_payload(mapped.relative, payload):
                results.append(FileDownloadResponse(path=path, content=None, error="is_directory"))
                continue
            results.append(FileDownloadResponse(path=path, content=payload, error=None))
        return results

    def _to_rest_path(self, path: str, *, mutate: bool) -> _MappedPath:
        """Map an agent path to a sandboxd-relative REST path.

        Virtual-mode resolution runs first and stays idempotent. Mutating
        calls then apply ``allow_prefixes`` to that resolved path. The
        capture prefix is rerooted under ``sandboxd_root`` afterwards, and
        is exempt from ``allow_prefixes``. Anything still outside the root
        is ``invalid_path``.
        """
        try:
            resolved = self._resolve_virtual_path(path)
        except ValueError as exc:
            return _MappedPath(absolute="", relative="", error=str(exc), code="invalid_path")
        resolved = posixpath.normpath(resolved)
        rerooted = self._reroot_capture(resolved)
        if mutate and rerooted == resolved:
            allow_error = self._check_allow_prefix(resolved)
            if allow_error is not None:
                return _MappedPath(absolute=resolved, relative="", error=allow_error, code="permission_denied")
        if not self._is_under_root(rerooted):
            message = f"Path {rerooted!r} is outside sandboxd root {self._sandboxd_root!r}"
            return _MappedPath(absolute=rerooted, relative="", error=message, code="invalid_path")
        return _MappedPath(absolute=rerooted, relative=self._relative_to_root(rerooted))

    def _reroot_capture(self, resolved: str) -> str:
        """Move ``/large_tool_results`` under ``sandboxd_root`` when it is outside it."""
        if self._is_under_root(resolved):
            return resolved
        if resolved == _CAPTURE_PREFIX or resolved.startswith(_CAPTURE_PREFIX + "/"):
            return self._sandboxd_root.rstrip("/") + resolved
        return resolved

    def _is_under_root(self, path: str) -> bool:
        root = self._sandboxd_root
        if root == "/":
            return path.startswith("/")
        return path == root or path.startswith(root + "/")

    def _relative_to_root(self, absolute: str) -> str:
        root = self._sandboxd_root
        if absolute == root:
            return ""
        if root == "/":
            return absolute[1:]
        return absolute[len(root) + 1 :]

    def _absolute_from_relative(self, relative: str) -> str:
        if not relative:
            return self._sandboxd_root
        if self._sandboxd_root == "/":
            return "/" + relative
        return f"{self._sandboxd_root}/{relative}"

    def _relative_to(self, path: str, start: str) -> str:
        """Return *path* relative to the search root *start*."""
        if not start:
            return path
        prefix = start + "/"
        if path.startswith(prefix):
            return path[len(prefix) :]
        return path

    def _search_root(self, path: str | None) -> tuple[_MappedPath | None, str | None]:
        """Resolve the directory ``grep`` and ``glob`` start from."""
        if path is None:
            path = self._root_dir if self._virtual_mode and self._root_dir is not None else self._sandboxd_root
        mapped = self._to_rest_path(path, mutate=False)
        if mapped.error is not None:
            return None, mapped.error
        return mapped, None

    def _filesystem(self) -> Any:
        """Return the SDK filesystem client, starting the sandbox if needed."""
        self._ensure_sandbox()
        assert self._sandbox is not None
        files = self._sandbox.files
        if files is None:
            msg = "sandbox filesystem is closed"
            raise RuntimeError(msg)
        return files

    def _collect_files(self, start_relative: str) -> tuple[list[tuple[str, Any]], str | None]:
        """Walk *start_relative* and return ``(root-relative path, FileEntry)`` pairs."""
        kind, entry, error = self._path_kind(start_relative)
        if error is not None:
            return [], error
        if kind == "file":
            if entry is None:
                return [], "file_not_found"
            return [(start_relative, entry)], None
        found: list[tuple[str, Any]] = []
        queue = [start_relative]
        while queue:
            current = queue.pop(0)
            try:
                children = self._filesystem().list(current, timeout=self._command_timeout)
            except Exception as exc:
                return found, self._file_error_message(exc, self._absolute_from_relative(current), op="ls")
            for child in children:
                child_rel = _join_relative(current, child.name)
                if child.type == "directory":
                    queue.append(child_rel)
                elif child.type == "file":
                    found.append((child_rel, child))
        return found, None

    def _path_kind(self, relative: str) -> tuple[str, Any, str | None]:
        """Classify *relative* as ``dir``, ``file`` or an error."""
        if relative == "":
            return "dir", None, None
        parent = posixpath.dirname(relative)
        name = posixpath.basename(relative)
        try:
            entries = self._filesystem().list(parent, timeout=self._command_timeout)
        except Exception as exc:
            return "", None, self._file_error_message(exc, self._absolute_from_relative(relative), op="ls")
        for entry in entries:
            if entry.name == name:
                kind = "dir" if entry.type == "directory" else "file"
                return kind, entry, None
        return "", None, "file_not_found"

    def _is_directory_payload(self, relative: str, payload: bytes) -> bool:
        """Return whether *payload* is a directory listing for *relative*."""
        if relative == "":
            return True
        try:
            parsed = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(parsed, dict) or "entries" not in parsed:
            return False
        parent = posixpath.dirname(relative)
        name = posixpath.basename(relative)
        try:
            entries = self._filesystem().list(parent, timeout=self._command_timeout)
        except Exception:
            logger.debug("read: directory listing for %s could not be confirmed", relative)
            return True
        return any(entry.name == name and entry.type == "directory" for entry in entries)

    def _file_info(self, relative: str, entry: Any) -> FileInfo:
        """Build a :class:`FileInfo` with an absolute path."""
        return {
            "path": self._absolute_from_relative(relative),
            "is_dir": entry.type == "directory",
            "size": entry.size,
            "modified_at": entry.modified.isoformat(),
        }

    def _file_error_message(self, exc: Exception, path: str, *, op: str) -> str:
        """Map an SDK exception to a result error string and log permission failures."""
        code, message = self._classify_exception(exc)
        if code == "permission_denied":
            logger.warning(
                "%s: sandboxd permission denied for path=%r. The REST API rejected the path under sandboxd root %r.",
                op,
                path,
                self._sandboxd_root,
            )
        else:
            logger.debug("%s: sandboxd path=%r failed (%s)", op, path, message)
        return message

    def _classify_exception(self, exc: Exception) -> tuple[FileOperationError, str]:
        """Map an SDK exception to a file-operation code and a result message."""
        from k8s_agent_sandbox.exceptions import SandboxRequestError

        if isinstance(exc, SandboxRequestError):
            status = exc.status_code
            if status == 404:
                return "file_not_found", "file_not_found"
            if status == 403:
                return "permission_denied", "PermissionError: permission_denied"
            if status == 409:
                return "is_directory", "is_directory"
            return "file_not_found", f"file_not_found (HTTP {status})"
        if isinstance(exc, ValueError):
            return "invalid_path", str(exc)
        return "file_not_found", str(exc)


def create_kubernetes_sandbox(
    *,
    client: SandboxClient,
    claim_name: str,
    warmpool_name: str,
    namespace: str = "default",
    labels: dict[str, str] | None = None,
    pod_labels: dict[str, str] | None = None,
    pod_annotations: dict[str, str] | None = None,
    volume_claim_templates: list[dict[str, Any]] | None = None,
    shutdown_after_seconds: int | None = None,
    env: dict[str, str] | None = None,
    sandbox_ready_timeout: int = 180,
    **kwargs: Any,
) -> KubernetesSandbox:
    """Get-or-create a :class:`KubernetesSandbox` by ``claim_name``.

    Encapsulates the get-or-create pattern recommended by the LangChain
    Deep Agents production guide.  If a sandbox with the given
    ``claim_name`` already exists it is reused; otherwise a new one is
    claimed from ``warmpool_name``.

    The ``claim_name`` is used as the Kubernetes ``SandboxClaim`` resource
    name, making lookups deterministic.  This is necessary because the
    SDK's ``create_sandbox()`` auto-generates claim names, which would
    break the get-or-create pattern.

    The returned backend wraps the sandbox handle directly (ecosystem-
    standard mode).  Lifecycle management stays with the caller — call
    ``client.delete_sandbox(claim_name, namespace)`` when done.

    Usage in a thread-scoped graph factory::

        from k8s_agent_sandbox import SandboxClient
        from langchain_k8s import create_kubernetes_sandbox

        client = SandboxClient(connection_config=...)

        async def agent(config: RunnableConfig):
            thread_id = config["configurable"]["thread_id"]
            backend = create_kubernetes_sandbox(
                client=client,
                claim_name=f"sandbox-{thread_id}",
                warmpool_name="python-sandbox-pool",
                namespace="agent-sandbox-system",
                labels={"thread_id": thread_id},
            )
            return create_deep_agent(model=..., backend=backend)

    Args:
        client: A ``SandboxClient`` instance for managing Kubernetes
            sandbox resources.
        claim_name: Kubernetes ``SandboxClaim`` resource name to look up
            or create.  Must be a valid DNS subdomain name (lowercase
            letters, digits, and hyphens; max 63 characters).
        warmpool_name: ``SandboxWarmPool`` CRD name the new claim points
            at.  Ignored when reconnecting to an existing claim.
        namespace: Kubernetes namespace for the sandbox resources.
        labels: Labels applied to the ``SandboxClaim`` object at creation
            time.  Ignored when reconnecting to an existing sandbox.
        pod_labels: Labels stamped onto the sandbox **Pod** via
            ``spec.additionalPodMetadata``.  Ignored when reconnecting.
        pod_annotations: Annotations stamped onto the sandbox **Pod** via
            ``spec.additionalPodMetadata``.  Ignored when reconnecting.
        volume_claim_templates: ``PersistentVolumeClaim`` template
            fragments for durable sandbox storage.  Requires a matching
            ``volumeMounts`` entry in the ``SandboxTemplate``.  Ignored
            when reconnecting.
        shutdown_after_seconds: TTL in seconds after which the controller
            deletes the ``SandboxClaim``.  Ignored when reconnecting.
        env: Environment variables written to ``spec.env``.  Forces a
            cold start from the warm-pool template instead of adopting a
            pre-warmed pod.  Ignored when reconnecting.
        sandbox_ready_timeout: Maximum seconds to wait for a newly created
            sandbox to become ready.  Defaults to 180.
        **kwargs: Additional keyword arguments forwarded to the
            :class:`KubernetesSandbox` constructor (e.g.
            ``allow_prefixes``, ``virtual_mode``, ``root_dir``).

            .. important::
               Creation-time constructor arguments have no effect here.
               This factory always returns a backend in handle mode, so
               ``KubernetesSandbox`` never runs its own create path.  Every
               parameter that must reach the cluster is therefore declared
               explicitly above rather than left to ``**kwargs``.

    Returns:
        A :class:`KubernetesSandbox` wrapping the resolved or newly
        created sandbox handle.  The backend is in
        ecosystem-standard mode — lifecycle management stays with
        the caller.

    Raises:
        kubernetes.client.ApiException: On Kubernetes API errors
            (e.g. RBAC, namespace not found).
        k8s_agent_sandbox.exceptions.SandboxWarmPoolNotFoundError:
            If ``warmpool_name`` does not name an existing
            ``SandboxWarmPool`` in ``namespace``.
        k8s_agent_sandbox.exceptions.SandboxTemplateNotFoundError:
            If the warm pool references a missing ``SandboxTemplate``.
        k8s_agent_sandbox.exceptions.SandboxClaimFailedError:
            If the claim reaches a terminal failure the controller will
            not recover from.
        TimeoutError: If the newly created sandbox does not become
            ready within *sandbox_ready_timeout* seconds.

    In every failure case above, a claim this call created is deleted
    before the exception propagates, so a retry starts from a clean slate.
    """
    from k8s_agent_sandbox.exceptions import SandboxNotFoundError as _SandboxNotFoundError
    from kubernetes import client as _k8s_client

    # Fast check: does the SandboxClaim resource exist?  A plain GET
    # returns immediately (~20 ms) instead of the 30 s watch timeout
    # that client.get_sandbox() uses internally via resolve_sandbox_name.
    # get_sandbox_claim() returns None on 404 and re-raises anything else,
    # and owns the API group/version, so no CRD coordinates are hardcoded
    # here (they moved from v1alpha1 to v1beta1 in agent-sandbox v0.5.0).
    _claim_exists = client.k8s_helper.get_sandbox_claim(claim_name, namespace) is not None

    if _claim_exists:
        try:
            sandbox_handle = client.get_sandbox(claim_name=claim_name, namespace=namespace)
        except _SandboxNotFoundError:
            _claim_exists = False

    if not _claim_exists:
        # Create a SandboxClaim with the user-specified name so it can
        # be found by claim_name on subsequent calls.  The SDK's
        # create_sandbox() auto-generates claim names, so we create the
        # claim resource directly.
        #
        # Handle 409 Conflict for concurrent callers: if another process
        # created the claim between our GET and this POST, fall back to
        # attaching to the existing claim.
        created_claim: Any = None
        try:
            create_claim_kwargs = _claim_create_kwargs(
                labels=labels,
                pod_labels=pod_labels,
                pod_annotations=pod_annotations,
                volume_claim_templates=volume_claim_templates,
                shutdown_after_seconds=shutdown_after_seconds,
                env=env,
            )
            created_claim = client.k8s_helper.create_sandbox_claim(
                claim_name,
                warmpool_name,
                namespace,
                **create_claim_kwargs,
            )
        except _k8s_client.ApiException as _exc:
            if _exc.status != 409:
                raise

        if created_claim is not None:
            _wait_for_claim_or_rollback(client, created_claim, claim_name, namespace, sandbox_ready_timeout)

        sandbox_handle = client.get_sandbox(
            claim_name=claim_name,
            namespace=namespace,
        )
    return KubernetesSandbox(sandbox=sandbox_handle, namespace=namespace, **kwargs)


def _claim_create_kwargs(
    *,
    labels: dict[str, str] | None,
    pod_labels: dict[str, str] | None,
    pod_annotations: dict[str, str] | None,
    volume_claim_templates: list[dict[str, Any]] | None,
    shutdown_after_seconds: int | None,
    env: dict[str, str] | None,
) -> dict[str, Any]:
    """Build the optional ``create_sandbox_claim`` kwargs, omitting unset ones."""
    from k8s_agent_sandbox.pod_metadata import build_pod_metadata as _build_pod_metadata
    from k8s_agent_sandbox.utils import (
        construct_sandbox_claim_lifecycle_spec as _lifecycle_spec,
    )

    kwargs: dict[str, Any] = {}
    if labels is not None:
        kwargs["labels"] = labels
    if volume_claim_templates is not None:
        kwargs["volume_claim_templates"] = volume_claim_templates
    if shutdown_after_seconds is not None:
        kwargs["lifecycle"] = _lifecycle_spec(shutdown_after_seconds)
    if env is not None:
        kwargs["env"] = env
    # Reuse the SDK's own builder so both creation paths apply
    # identical client-side label validation.
    pod_metadata = _build_pod_metadata(pod_labels, pod_annotations)
    if pod_metadata is not None:
        kwargs["pod_metadata"] = pod_metadata
    return kwargs


def _wait_for_claim_or_rollback(
    client: SandboxClient,
    created_claim: Any,
    claim_name: str,
    namespace: str,
    timeout: int,
) -> None:
    """Wait for a claim this call created to become ready, deleting it on failure."""
    # A single watch on the claim: its status carries both the bound
    # sandbox name and the forwarded Ready condition, so there is no
    # need to watch the Sandbox resource separately.  Seeding the
    # watch with the create response's resourceVersion lets the
    # apiserver serve it from the watch cache.
    resource_version = None
    if isinstance(created_claim, dict):
        resource_version = (created_claim.get("metadata") or {}).get("resourceVersion")
    try:
        client.k8s_helper.wait_for_claim_ready(
            claim_name,
            namespace,
            timeout=timeout,
            resource_version=resource_version,
        )
    except Exception:
        logger.warning("SandboxClaim %s did not become ready — rolling it back", claim_name)
        client.k8s_helper.delete_sandbox_claim(claim_name, namespace)
        raise


def _validate_path(path: str) -> FileOperationError | None:
    """Return an error literal if *path* is syntactically invalid, else ``None``.

    Args:
        path: The file path to validate.  Must be a non-empty string
            starting with ``"/"``.

    Returns:
        ``"invalid_path"`` if the path is empty or does not start with
        ``"/"``; ``None`` otherwise.
    """
    if not path or not path.startswith("/"):
        return "invalid_path"
    return None


def _join_relative(parent: str, name: str) -> str:
    return f"{parent}/{name}" if parent else name


def _grep_lines(text: str, pattern: str, path: str) -> list[GrepMatch]:
    """Return every line of *text* containing the literal *pattern*."""
    return [
        GrepMatch(path=path, line=line_number, text=line)
        for line_number, line in enumerate(text.splitlines(), start=1)
        if pattern in line
    ]


def _classify_error(output: str) -> FileOperationError:
    """Map shell stderr text to a :data:`~deepagents.backends.protocol.FileOperationError`.

    Scans *output* (case-insensitively) for common POSIX error messages
    and returns the corresponding typed error literal.

    Args:
        output: Combined stdout/stderr from a failed shell command.

    Returns:
        One of ``"permission_denied"``, ``"is_directory"``, or
        ``"file_not_found"`` (the default fallback).
    """
    lower = output.lower()
    if "permission denied" in lower:
        return "permission_denied"
    if "is a directory" in lower:
        return "is_directory"
    if "no such file or directory" in lower:
        return "file_not_found"
    return "file_not_found"
