# AGENTS.md — Agent Guide for langchain-k8s

This file provides guidance for AI agents (e.g. Claude, Codex, Copilot) working on this repository.

`CLAUDE.md` is a symlink to this file — there is one canonical agent guide, not two.

> **Trust source over prose.** `README.md` and `openwiki/` describe intent; `src/langchain_k8s/sandbox.py` describes behaviour. Where they disagree, the source wins. See [Invariants and Gotchas](#invariants-and-gotchas).

## OpenWiki

This repository has documentation located in the /openwiki directory.

Start here:

- [OpenWiki quickstart](openwiki/quickstart.md)

OpenWiki includes repository overview, architecture notes, workflows, domain concepts, operations, integrations, testing guidance, and source maps.

When working in this repository, read the OpenWiki quickstart first, then follow its links to the relevant architecture, workflow, domain, operation, and testing notes.

`openwiki/` is generated, not hand-maintained (see `openwiki/.last-update.json`). Use it as a map of the territory; confirm any specific mechanism, attribute name, or default against `src/` before relying on it.

## Project Overview

`langchain-k8s` is a Python package that integrates Kubernetes-native execution sandboxes with LangChain Deep Agents. It exposes a `KubernetesSandbox` class that implements the `BaseSandbox` protocol from `deepagents`, allowing agents to run shell commands and perform file operations inside ephemeral or persistent Kubernetes pods.

**Key concepts:**

- `KubernetesSandbox` — the main class; wraps the `k8s_agent_sandbox.SandboxClient`
- `SandboxdBackend` — subclass whose file tools use sandboxd's REST filesystem API; `execute` stays gRPC
- `create_kubernetes_sandbox` — module-level get-or-create factory keyed on `claim_name`; the production entry point for thread-scoped sandboxes
- **Handle mode** (`sandbox=` passed) vs **config-based mode** (`warmpool_name=` passed) — decides who owns the Kubernetes resource lifecycle
- **Connection modes** — production (Gateway API), development (auto port-forward), advanced (direct `api_url`), in-cluster

Public API is exactly `__all__ = ["KubernetesSandbox", "SandboxdBackend", "create_kubernetes_sandbox", "__version__"]`.

## Repository Layout

```
src/langchain_k8s/
  __init__.py        # Public API: KubernetesSandbox, SandboxdBackend, create_kubernetes_sandbox, __version__
  sandbox.py         # KubernetesSandbox, SandboxdBackend, create_kubernetes_sandbox — all the logic
  _version.py        # Version constant — the single source of truth for the package version

tests/
  conftest.py        # Shared fixtures, make_mock_client(), FakeToolModel
  unit/              # Unit tests (no cluster required)
  integration/       # Integration tests (auto-skip without a Kind cluster)

k8s/                 # Kubernetes manifests for local development
scripts/             # kind-setup.sh / kind-teardown.sh

.github/workflows/
  publish.yml        # Publishes to PyPI on GitHub release, or tags + releases + publishes when run manually
  ci.yml             # Runs unit tests on pull requests (linting, type check, tests)
  integration.yml    # Manually triggered integration tests against Kind cluster
```

## Architecture

**This package is a backend adapter, not an agent.** There is no custom Runnable, no LangChain Tool, no agent loop, and no client/server split here. `deepagents.create_deep_agent(backend=...)` owns the tools and the loop; `KubernetesSandbox` (`sandbox.py:52`) only supplies `execute()`, `upload_files()`, `download_files()` and the `id` property.

`BaseSandbox` synthesises `read`/`write`/`edit`/`ls`/`grep`/`glob` on top of the single `execute()` primitive by shipping base64-encoded `python3 -c` scripts into the container. `KubernetesSandbox` overrides those six only to apply path policy, then delegates via `super()`. Everything in `src/` is **synchronous** — `pytest-asyncio` and `asyncio_mode = "auto"` exist only because the agent tests await LangGraph.

Primary code path:

```
execute()  →  _ensure_sandbox()      →  _run()  →  _run_raw()
              lazy, double-checked                 sh -c wrap,
              under self._lock                     stdout+stderr merge,
                                                   max_output_size truncation
```

### Two constructor modes

Selected by `self._owns_lifecycle = sandbox is None` (`sandbox.py:383`):

| | Handle mode | Config-based mode |
| --- | --- | --- |
| Trigger | `sandbox=<k8s_agent_sandbox.Sandbox>` | `warmpool_name=` and/or `claim_name=` |
| `_started` | `True` immediately | `False` until first use |
| `stop()` | closes the connection only | deletes the `SandboxClaim` (unless `skip_cleanup=True`) |
| Auto-reconnect | disabled | enabled when `reuse_sandbox=True` |

`create_kubernetes_sandbox()` returns a backend in handle mode.

### Connection-mode resolution

Strict precedence chain in `_create_client` (`sandbox.py:1319`):

`connection_config` → `api_url` (`SandboxDirectConnectionConfig`) → `gateway_name` (`SandboxGatewayConnectionConfig`) → default (`SandboxLocalTunnelConnectionConfig`, i.e. automatic `kubectl port-forward`).

Passing `connection_config` alongside `api_url` or `gateway_name` raises `ValueError` at construction. All configuration is constructor arguments — no env vars, no settings file.

### Kubernetes access

The library never writes YAML at runtime and never touches the Kubernetes API directly. `_ensure_sandbox` goes through `SandboxClient.create_sandbox()` / `get_sandbox()`; `create_kubernetes_sandbox` drops one level down to `client.k8s_helper`, but only to supported helpers — `get_sandbox_claim()`, `create_sandbox_claim()`, `wait_for_claim_ready()`, `delete_sandbox_claim()`. No CRD group/version/plural literal appears anywhere in `src/`, which is what keeps the v1alpha1 → v1beta1 graduation from being a code change.

Two reasons the helper layer is used at all, both still load-bearing:

- `create_sandbox()` auto-generates claim names, which would break get-or-create. Creating the claim ourselves is the only way to make `claim_name` deterministic.
- `get_sandbox()` resolves via a watch with a 30 s timeout. `get_sandbox_claim()` is a plain GET that returns `None` on 404 (~20 ms), so the "does this claim exist?" pre-flight is cheap.

Readiness is a **single** `wait_for_claim_ready()` watch, seeded with the create response's `metadata.resourceVersion` so the apiserver serves it from the watch cache. The claim's status carries both the bound sandbox name and the forwarded Ready condition, so the older `resolve_sandbox_name()` + `wait_for_sandbox_ready()` pair is redundant — `tests/unit/test_sandbox.py::TestCreateFactory` asserts both are *not* called. The watch also fails fast on terminal claim reasons rather than burning the full timeout. 409 Conflict from a concurrent caller falls through to attach, and any readiness failure rolls the claim back before propagating.

The unit of identity is the `SandboxClaim` name. Persist `claim_name`, pass it to a fresh `KubernetesSandbox`, and `_ensure_sandbox` re-attaches instead of creating — that plus `skip_cleanup=True` is what survives an agent-process restart.

## Invariants and Gotchas

**Invariants — breaking these breaks the package:**

1. **`__init__` must never contact the cluster.** Enforced by `tests/unit/test_sandbox.py::TestConstruction::test_not_started_on_init`. All cluster work goes through `_ensure_sandbox()` under `self._lock`.
2. **`_resolve_virtual_path` (`sandbox.py:1139`) must stay idempotent.** `BaseSandbox.write` internally calls `self.upload_files()`, and both layers resolve. Break the already-resolved short-circuit and you silently get `/tmp/tmp/src/main.py`.
3. **`allow_prefixes` is checked against the _resolved_ path**, after virtual-mode resolution — never the caller-supplied path.
4. **The `k8s_agent_sandbox` SDK is imported lazily inside function bodies**, plus `TYPE_CHECKING` at module scope. Keeps import cost down and keeps `test_imports.py` honest.

**Gotchas — surprising but intended:**

- **`reuse_sandbox=False` does not create ephemeral pods.** `self._reuse_sandbox` is read at exactly one place, `sandbox.py:557`, where it gates a single auto-reconnect-and-retry inside `execute()`. `start()`/`stop()` behave identically either way. Older prose in `README.md` and `openwiki/` claims per-invocation pod isolation — it does not exist.
- **`allow_prefixes` and `virtual_mode` are tool-level only.** `execute("echo bad > /etc/passwd")` bypasses both. Real containment needs the pod `securityContext`.
- **`allow_prefixes` normalisation appends a trailing slash**, so `["/tmp"]` permits `/tmp/x` but not the literal path `/tmp`.
- **Policy passing ≠ writable.** `write`/`edit` sniff for `PermissionError` and emit a specific warning. `/tmp` is the safe default; `/workspace` needs a volume in the `SandboxTemplate` — an `emptyDir` mount for scratch, or `volume_claim_templates` on the claim plus a matching `volumeMounts` entry in the template for durable storage. Either way the template must do the mounting; a claim template only supplies the volume.
- **Handle mode is one-shot.** After `stop()`, `_warmpool_name` and `_claim_name` are `None`, so a later `execute()` trips the `assert self._warmpool_name is not None` in `_ensure_sandbox`. The backend is not restartable.
- **`max_output_size` truncation applies to every `_run_raw` call**, including the internal JSON-emitting scripts that `BaseSandbox.read`/`ls`/`glob` depend on. A large listing truncated mid-JSON surfaces as a parse error, not a clean truncation.
- **`BaseSandbox.write` overwrites an existing file.** deepagents 0.7 creates missing parents (`os.makedirs`) and then uploads, so a second `write()` to the same path succeeds. A `PermissionError` from that preflight still surfaces in `WriteResult.error` (the traceback contains `PermissionError:`), which is what the warning sniff matches.
- **Async file methods must stay overridden.** deepagents 0.7 implements `aread`/`awrite`/`aedit`/`als`/`agrep`/`aglob` by calling `aexecute` directly, which skips the sync policy overrides. `KubernetesSandbox` routes each of them through `asyncio.to_thread(self.<sync>)`. `adelete`, `aupload_files`, `adownload_files` and `aexecute` already do that in the base class — dropping the override on any of the six re-opens `allow_prefixes` and `virtual_mode` for `ainvoke`.
- **`delete` is policy-checked here, not in `BaseSandbox`.** The base implementation runs `rm -rf` through `execute()` with no path check. `KubernetesSandbox.delete` resolves the path and applies `allow_prefixes` first; `adelete` inherits that because the base class threads it.
- **`id` returns a construction-time UUID until a handle exists**, even when `claim_name` was supplied. Use the `claim_name` property for persistence.
- **`upload_files`/`download_files` deliberately bypass the SDK's native endpoints** (native `write()` only supports a fixed upload dir; `/download` is restricted to `/app`). Hence base64-over-shell. `_download_files_native` (`sandbox.py:1075`) is currently unreachable — `download_files` always routes to `_download_files_shell`.
- **`labels` are creation-time only** and silently ignored on reconnect. They land on the `SandboxClaim` object; `pod_labels`/`pod_annotations` land on the Pod via `spec.additionalPodMetadata`. The SDK also always stamps `agents.x-k8s.io/created-by: python-client`, so a claim's label set is never exactly what was passed.
- **`shutdown_after_seconds`, `pod_labels`, `pod_annotations`, `volume_claim_templates` and `env` are creation-time only**, and forwarded to `create_sandbox()` only when not `None`. That is for call-site readability and to keep the `assert "x" not in call_kwargs` tests meaningful — *not* for old-SDK compatibility, since the floor is now `>=1.0.4`. Setting `env` also forces a cold start: the controller will not adopt a pre-warmed pod. The template must set `envVarsInjectionPolicy: Allowed`; the CRD default `Disallowed` rejects the claim with `EnvVarsInjectionRejected`.
- **Creation-time parameters are inert in handle mode.** `create_kubernetes_sandbox` always returns a handle-mode backend, so `_ensure_sandbox`'s create branch never runs and anything creation-related arriving via `**kwargs` is stored and silently ignored. This is why the factory declares `warmpool_name`, `labels`, `pod_labels`, `pod_annotations`, `volume_claim_templates`, `shutdown_after_seconds` and `env` explicitly and routes them to `create_sandbox_claim` itself. Add a new creation-time constructor argument and you must decide whether the factory needs a matching explicit parameter.
- **`enable_capture_offload` resolves the capture path.** `FilesystemMiddleware` writes large `execute` output to `/large_tool_results/<id>` and later `read_file`s that pointer. With `virtual_mode` on, the read is resolved under `root_dir`, so `execute_with_offload` resolves the capture path first. The override must stay: the base `aexecute_with_offload` calls `aexecute` directly and would write the unresolved path. `allow_prefixes` does not cover the capture file.
- **`SandboxdBackend` is the native sandboxd backend, and it must stay a `BaseSandbox`.** `KubernetesSandbox` file tools still ship `python3 -c` scripts, so they fail on the stock `sandboxd:latest-main` image. `SandboxdBackend` keeps claim lifecycle, `env`, labels, reconnect, `allow_prefixes`, `virtual_mode` and capture offload, and implements `read`/`write`/`edit`/`ls`/`grep`/`glob`/`delete`/`upload_files`/`download_files` through `handle.files` (REST `/v1/files`). `execute` stays gRPC via `commands.run`, which needs the `k8s-agent-sandbox[grpc]` extra (`pip install 'langchain-k8s[sandboxd]'`). `FilesystemMiddleware._resolve_capture` only offloads when `isinstance(backend, BaseSandbox)`; dropping that base class silently disables capture offload. `scripts/kind-setup.sh` applies `k8s/sandboxd-template.yaml` and `k8s/sandboxd-warmpool.yaml`. `tests/integration/test_sandboxd_kind.py` skips when that pool is absent.
- **`SandboxdBackend` confines file tools to `/workspace` and reroots capture files.** `sandboxd_root` defaults to `/workspace` (the daemon's `--root-dir`). `_to_rest_path` resolves virtual mode, checks `allow_prefixes` on mutating operations against the resolved path, then requires the path to sit under that root and strips it for the REST call (`/workspace/src/a.py` → `src/a.py`). Anything else is a structured `invalid_path`, not an exception. `FilesystemMiddleware` writes oversized `execute` output to `/large_tool_results/<id>`, which is outside `/workspace`. `execute_with_offload` and `_to_rest_path` both reroot that prefix to `<sandboxd_root>/large_tool_results/`, and that capture path is exempt from `allow_prefixes`. With `virtual_mode` on, `root_dir` should sit under `sandboxd_root` so the resolve step and the reroot agree. `grep` and `glob` are a REST walk (one `list` per directory, and `grep` reads each file); `**` still does not match dot-directories, but the walk descends into them so a basename pattern such as `*.py` can.
- **`router_namespace` is validated by the SDK, at `start()`.** It feeds a pydantic `field_validator` on `SandboxLocalTunnelConnectionConfig` inside `_create_client`, so a malformed namespace raises `ValidationError` on first use rather than `ValueError` at construction. That is a consequence of invariant 1, not an oversight.
- **`create_sandbox_claim` kept its positional arity across the 0.4.6 → 0.5.4 bump while parameter 2 changed meaning** from template name to warm pool name. A stale positional call therefore raises nothing — it writes a dangling `warmPoolRef` and fails at the controller after the full ready timeout. This is why `tests/conftest.py` autospecs `SandboxClient` and `K8sHelper`, and why the `create_sandbox_claim` assertion also checks `call_args.args[1]` explicitly.
- **`from k8s_agent_sandbox import SandboxClient` stays a package import.** 1.0.4 added `py.typed` without an `__all__`, so pyright reports `reportPrivateImportUsage` on that re-export. The import is ignored rather than retargeted at `k8s_agent_sandbox.sandbox_client`, because the unit tests patch `k8s_agent_sandbox.SandboxClient`.

## Quick Reference (Makefile)

Run `make` or `make help` to list all available targets. Common ones:

| Command                 | What it does                                       |
| ----------------------- | -------------------------------------------------- |
| `make install`          | Install all dependencies via `uv sync --all-groups` |
| `make check`            | Lint + format check + typecheck        |
| `make test-unit`        | Unit tests with coverage               |
| `make test-integration` | Integration tests (needs cluster)      |
| `make test`             | Both unit and integration tests        |
| `make cluster-up`       | Spin up local Kind cluster             |
| `make cluster-down`     | Tear down local Kind cluster           |
| `make build`            | Build distributable package            |
| `make clean`            | Remove build artefacts and caches      |

## Package Manager

This project uses **[uv](https://docs.astral.sh/uv/)** — not pip or poetry.

```bash
uv sync --all-groups     # Install all dependencies (including dev)
uv add <package>         # Add a runtime dependency
uv add --dev <package>   # Add a dev dependency
uv run <command>         # Run a command in the project venv
```

Dev dependencies live in a PEP 735 `[dependency-groups]` table, not `[project.optional-dependencies]` — hence `--all-groups`, which is what the Makefile and all three CI workflows use.

Do **not** use `pip install` or `pip freeze` directly.

## Running Tests

### Unit tests (no cluster needed)

```bash
uv run pytest tests/unit/ -v
```

### A single test

```bash
uv run pytest tests/unit/test_sandbox.py::TestExecute::test_execute_success -v   # one test
uv run pytest tests/unit/test_sandbox.py::TestExecute -v                         # one class
uv run pytest tests/unit/ -k "virtual_mode" -v                                   # by keyword
```

`testpaths = ["tests"]`, so a bare `uv run pytest` collects integration tests too. Scope to `tests/unit/` or pass `-m "not integration"`.

### Integration tests (requires Kind cluster)

First spin up a local Kind cluster:

```bash
./scripts/kind-setup.sh
```

Then run:

```bash
uv run pytest tests/integration/ -v -m integration
```

Tear down when done:

```bash
./scripts/kind-teardown.sh
```

`make test-integration` runs `REUSE_CLUSTER=1 ./scripts/kind-setup.sh` for you first, so it is safe to invoke repeatedly.

Integration tests are marked via `pytestmark = pytest.mark.integration` at module scope in each integration file — there are no per-test decorators. They are excluded from unit test runs via marker filtering, and `tests/integration/conftest.py` additionally **auto-skips** them (`pytest_collection_modifyitems` shells out to `kind get clusters`) when the expected cluster is absent. So running them without a cluster skips rather than fails.

`addopts = "--strict-markers"`: `integration` is the only registered marker, and any unregistered one is a hard error.

## Linting and Type Checking

```bash
uv run ruff check src/ tests/     # Lint
uv run ruff format src/ tests/    # Format
uv run pyright src/               # Type check
```

Ruff is configured with rules: E, F, I, UP, B, SIM. Line length is 120 characters, target Python 3.11. Docstrings follow the Google convention.

`pyright` runs in **basic** mode (`typeCheckingMode = "basic"` in `[tool.pyright]`), with `reportOptionalMemberAccess`, `reportOptionalCall`, `reportOptionalIterable`, `reportOptionalSubscript`, `reportOptionalOperand` and `reportArgumentType` downgraded to warnings. There is **no mypy** in this project — no dependency, no config, never invoked. Ignore the stale `.mypy_cache/`.

## Code Conventions

- **Python 3.11+** — use modern type hints (`X | Y`, `list[X]`, etc.); every module starts with `from __future__ import annotations`
- **Lazy initialization** — `KubernetesSandbox.__init__` must not contact the cluster; use `_ensure_sandbox()` with a `threading.Lock`
- **Base64 file I/O** — file upload/download uses base64-encoded shell commands to avoid SDK limitations
- **Shell wrapping** — commands are wrapped in `sh -c '...'` for full POSIX semantics (pipes, redirects, `&&`)
- **Auto-reconnect** — persistent mode retries once on connection error before propagating
- **Error classification** — `_classify_error(output)` maps stderr patterns to `FileOperationError` types

## Adding New Features

1. Implement in `sandbox.py`
2. Export new public symbols from `__init__.py` and add to `__all__`
3. Add unit tests in `tests/unit/test_sandbox.py` using the existing mock client fixtures
4. Add integration tests under `tests/integration/` if cluster interaction is involved — `test_kind.py` for the backend itself, `test_agent_kind.py` and `test_deepagent_kind.py` for agent-loop coverage. Do **not** decorate individual tests: each file sets `pytestmark = pytest.mark.integration` at module scope, and `tests/integration/conftest.py` auto-skips the whole directory when the Kind cluster is absent, so marker selection and skipping work per-directory regardless of how tests are split across files
5. Update `README.md` if behavior or configuration options change

## Upgrading the `k8s-agent-sandbox` Dependency

**Step 0 — diff the SDK before touching anything.** Both versions sit unpacked on disk: the installed one under `.venv/lib/python3.*/site-packages/k8s_agent_sandbox/`, and any version uv has fetched under `~/.cache/uv/archive-v0/*/k8s_agent_sandbox/`. Diff `sandbox_client.py`, `k8s_helper.py`, `models.py`, `constants.py` and `exceptions.py` directly. Release notes are not sufficient: the 0.4.6 → 0.5.4 bump renamed `create_sandbox_claim`'s second parameter from `template` to `warmpool` *without* changing its arity, which no test and no changelog line would have caught. Also read the release notes for **every** intervening version — release *assets* get renamed too (`manifest.yaml` → `sandbox.yaml` in v0.5.2), which breaks `kind-setup.sh` with a 404 rather than a diff.

Then update **all** of the following:

| File                           | What to update                                                                             |
| ------------------------------ | ------------------------------------------------------------------------------------------ |
| `pyproject.toml`               | `k8s-agent-sandbox>=X.Y.Z` version constraint                                              |
| `src/langchain_k8s/_version.py`| Package version — a breaking public-API change needs a minor bump                          |
| `src/langchain_k8s/sandbox.py` | Adapt to SDK API changes (renamed methods and parameters, new kwargs, new exceptions)      |
| `k8s/sandbox-template.yaml`    | `python-runtime-sandbox` image tag **and** the CRD `apiVersion`                             |
| `k8s/sandbox-warmpool.yaml`    | CRD `apiVersion`; check whether the warm-pool schema changed                                |
| `k8s/sandbox-router.yaml`      | Pinned staging image tag (no `registry.k8s.io` tag exists for the router)                   |
| `scripts/kind-setup.sh`        | `AGENT_SANDBOX_VERSION` default, release-asset filenames, and any controller `args` the bundle now sets itself |
| `tests/conftest.py`            | Mocks and the autospec'd surface; the version claim in the module docstring                 |
| `tests/unit/test_sandbox.py`   | Call-shape assertions, and new tests for adopted features                                   |
| `tests/unit/test_agent.py`     | Constructor arguments in the shared `_run_agent` helper                                     |
| `tests/integration/*.py`       | The `WARMPOOL` constant and the one direct `client.create_sandbox` call in `test_kind.py`    |
| `README.md`                    | New parameters and behaviour changes; add a breaking-change callout for API renames          |
| `AGENTS.md`                    | This table, the gotchas list, and the env-var table                                          |

After updating, run `uv sync --all-groups` then `make check && make test-unit`. Before touching a cluster, grep for stale identifiers — a half-done rename in an integration file otherwise surfaces twenty minutes into `make test-integration`:

```bash
grep -rn "template_name\|template=\|use_pod_ip\|v1alpha1\|manifest\.yaml" src/ tests/ k8s/ scripts/ README.md AGENTS.md
```

## Key Files to Read First

When investigating a bug or adding a feature, start here:

| File                           | Why                                                   |
| ------------------------------ | ----------------------------------------------------- |
| `src/langchain_k8s/sandbox.py` | Core logic — lifecycle, execution, file ops           |
| `tests/unit/test_sandbox.py`   | Existing unit test patterns and mock usage            |
| `tests/conftest.py`            | Shared fixtures, mock `SandboxClient` factory. Note it also mocks `client.k8s_helper`, because `create_kubernetes_sandbox` reaches through it |
| `specs/plans/foundation.md`    | Original architectural decisions and design rationale. **Historical** — the v0.1 plan, much of it superseded. Read it for *why*, never for *what* |

## Environment Variables (Integration Tests)

Integration tests rely on a `kubectl` context pointing to a local Kind cluster named **`langchain-k8s`** (`CLUSTER_NAME` in `scripts/kind-setup.sh`, matched by `CLUSTER_NAME` in `tests/integration/conftest.py`). The setup script handles this:

```bash
./scripts/kind-setup.sh   # Creates cluster + installs controller + deploys manifests
```

Script knobs, all with defaults:

| Variable                 | Default         | Effect                                  |
| ------------------------ | --------------- | --------------------------------------- |
| `CLUSTER_NAME`           | `langchain-k8s` | Kind cluster name                       |
| `AGENT_SANDBOX_VERSION`  | `v1.0.4`        | Controller / CRD release to install (needs >=v1.0.0; v1alpha1 `storedVersions` must be migrated on v0.5.x first) |
| `REUSE_CLUSTER=1`        | unset           | Reuse an existing cluster instead of recreating |
| `SKIP_CLUSTER=1`         | unset           | Skip cluster creation entirely          |

No secrets or credentials are required — not for unit tests, and not for integration tests either. The deep-agent tests use `FakeToolModel` rather than a real LLM, so no API keys are read anywhere in `src/` or `tests/`.

## CI Workflows

| Workflow          | Trigger                                            | What it does                                                                              |
| ----------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `ci.yml`          | PR to `main` or `support/**`, push to `support/**` | Lint + format check + pyright; unit tests on Python 3.11 and 3.12                          |
| `integration.yml` | Manual (`workflow_dispatch`), or PR to `main` / `support/**` touching code, tests, `k8s/`, `scripts/` or deps | On PRs an optional (not required) check that waits for a maintainer to approve the `integration` environment, Python 3.11; manual runs take a `python-version` choice input and need no approval. Installs Kind via `helm/kind-action` (`install_only: true`), runs `kind-setup.sh`, integration tests, teardown `if: always()` |
| `publish.yml`     | GitHub release published, or manual (`workflow_dispatch`) | Verifies the tag, `uv build`, then PyPI trusted publishing, then attaches `dist/*` to the release (manual runs can push a `bump` of `_version.py` first, and create the tag and release with generated notes after PyPI succeeds) |

CI does not invoke `make` — it duplicates the raw commands. Keep the Makefile and the workflows in step when changing either.

## Releasing

Releases are cut from `main` or from a `support/<major>.<minor>.x` branch. Support branches carry fixes for
older lines that stay compatible with an older `k8s-agent-sandbox` / agent-sandbox controller; cut them from the
last release tag of that line (e.g. `git switch -c support/0.5.x 0.5.2`).

The full maintainer process is in [RELEASING.md](RELEASING.md). In short:

1. Either run `publish.yml` manually on the branch (`gh workflow run publish.yml --ref <branch> -f bump=patch`),
   which waits for a maintainer to approve the `pypi` environment, pushes the `_version.py` bump with the
   `RELEASE_DEPLOY_KEY` deploy key (a `pypi` environment secret; deploy keys bypass the branch ruleset; `bump=none`
   skips it), publishes to PyPI and then creates the tag and release with generated notes;
2. or bump `src/langchain_k8s/_version.py` in a PR, then create a GitHub release whose tag equals that version (no
   `v` prefix) and whose target is the branch.
3. `publish.yml` fails unless the tag matches `_version.py` and the commit is on `main` or a `support/*` branch; a
   manual run also fails if the tag already exists. After publishing it moves the "Latest" badge back to the highest
   version, so a support release never replaces the newest line as "Latest".

## Do Not

- Do not call `pip install` — always use `uv`
- Do not add cluster-dependent code to unit tests — mock the `SandboxClient`
- Do not skip `pyright` — fix type errors properly
- Do not contact the Kubernetes API in `__init__` — initialization must remain lazy
- Do not lower the `kubernetes>=36.0.3` floor: 34.1.0–35.0.0 drop `NO_PROXY` ([kubernetes-client/python#2460](https://github.com/kubernetes-client/python/issues/2460)), which `tests/unit/test_k8s_no_proxy.py` guards
- Do not break the idempotency of `_resolve_virtual_path` — see [Invariants and Gotchas](#invariants-and-gotchas)
- Do not treat `README.md`, `openwiki/`, or `specs/plans/` as authoritative on mechanism — verify against `src/`
