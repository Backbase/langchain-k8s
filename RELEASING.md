# Releasing langchain-k8s

Every release goes to [PyPI](https://pypi.org/project/langchain-k8s/) through
[`.github/workflows/publish.yml`](.github/workflows/publish.yml). The workflow uses PyPI
[trusted publishing](https://docs.pypi.org/trusted-publishers/), so there is no API token to manage: PyPI trusts
`publish.yml` running in this repository's `pypi` environment, and nothing else.

You do not need a PyPI account.

## Who can release

Anyone with write access can start a release, but nothing is pushed or published until a maintainer approves it.
The `publish-pypi` job runs in the `pypi` environment, which requires a review from one of its **required
reviewers**: the `backend-leadership` team, `acacioas`, `fnxpt` and `cheshirsky`, i.e. the repository admins. A
maintainer can approve their own run.

When a run is waiting, a maintainer opens it and clicks **Review deployments → pypi → Approve and deploy**, or:

```bash
gh run view <run-id> --repo Backbase/langchain-k8s --web
```

To change who can approve, edit **Settings → Environments → pypi → Required reviewers** (at most six users or teams).
The environment also only accepts runs from protected branches, so a run from a feature branch can never publish.

## Versioning

- `src/langchain_k8s/_version.py` is the only place the version lives. `pyproject.toml` reads it from there.
- Tags and releases are the bare version, with no `v` prefix: `0.7.2`, not `v0.7.2`.
- Before 1.0, a breaking change to the public API needs a **minor** bump (`0.7.x` to `0.8.0`). Fixes and
  compatible additions get a patch bump. Put upgrade notes for breaking releases in the README's
  "Upgrading to …" sections.
- PyPI never accepts the same version twice, even after you delete it. If a release is broken, yank it on PyPI and
  release the next patch version.

## 1. Bump the version

Either let the release workflow do it (the `bump` input, below), or do it yourself in a pull request against the
branch you are releasing (`main`, or a `support/*` branch, see below) that changes `__version__` in
`src/langchain_k8s/_version.py`. Title it `chore: bump version to X.Y.Z`, or include the bump in the pull request
that carries the fix, and merge it once CI is green and it has an approval.

## 2. Publish

Pick one of two ways. Both run the same `publish.yml`, and both refuse to publish unless the tag matches
`_version.py` and the commit is on `main` or a `support/*` branch.

### Automatic (recommended)

Run the workflow by hand and it does everything else: optionally bumps the version, creates the tag, writes the
release notes, publishes to PyPI and creates the GitHub release.

From the GitHub UI: **Actions → Publish to PyPI → Run workflow**, pick the branch and the `bump`, then
**Run workflow**.

From the command line:

```bash
gh workflow run publish.yml --repo Backbase/langchain-k8s --ref main -f bump=patch
gh run watch --repo Backbase/langchain-k8s   # pick the "Publish to PyPI" run
```

The `bump` input:

| Value            | Effect on `_version.py` (from `0.7.2`)                                         |
| ---------------- | ------------------------------------------------------------------------------ |
| `none` (default) | Unchanged; releases `0.7.2`. Use it after a bump pull request.                 |
| `patch`          | `0.7.3`                                                                        |
| `minor`          | `0.8.0` (breaking changes before 1.0)                                          |
| `major`          | `1.0.0`                                                                        |

On a `support/*` branch use `patch` (or `none`); a `minor` bump there would collide with the newer line.

The workflow:

1. Applies the bump (if any) to the checkout, reads the version from `_version.py`, and fails if that tag already
   exists. This catches a forgotten bump. Then builds the sdist and wheel with `uv build`.
2. Waits for a maintainer to approve the `pypi` environment (see [who can release](#who-can-release)).
3. With a bump, commits `chore: bump version to X.Y.Z` (authored by whoever ran the workflow) and pushes it
   straight to the branch, bypassing the pull-request requirement (see [one-time setup](#one-time-setup)). If the
   branch moved since the run started, the push is rejected and nothing is published; run again.
4. Publishes the built files to PyPI.
5. Only after PyPI accepts the upload, creates the tag and the GitHub release on the release commit. The release
   notes are generated from the pull requests merged since the previous tag on that branch, and the built files are
   attached.
6. Records a deployment in the `pypi` environment and keeps the "Latest" badge on the highest version.

If the build or the PyPI step fails, no tag or release is created. Fix the problem and run the workflow again; if
the bump commit was already pushed, run it with `bump: none` so the version is not bumped twice.

#### One-time setup

Pushing the bump to a protected branch needs a token that is allowed to bypass branch protection. `GITHUB_TOKEN`
is not, and a GitHub App can only bypass the review requirement, not the required CI checks. The workflow therefore
uses a repository admin's token, stored as the `RELEASE_TOKEN` secret **of the `pypi` environment**:

1. A repository admin creates a [fine-grained personal access token](https://github.com/settings/personal-access-tokens/new)
   with resource owner **Backbase**, repository access **Only select repositories → langchain-k8s**, and repository
   permission **Contents: Read and write**. The organization may need to approve it.
2. Store it: `gh secret set RELEASE_TOKEN --env pypi --repo Backbase/langchain-k8s`, then paste the token.
3. Keep **Do not allow bypassing the above settings** off in the `main` and `support/*` branch protection rules;
   that is what lets an admin's push through.

Never store it as a repository secret: any workflow on any branch can read those, so anyone with write access could
take an admin token. As an environment secret it only reaches approved jobs running from protected branches.

The token is only used to push the bump commit. Runs with `bump: none` and manual releases work without it. When the
token expires, runs with a bump fail with a push error until it is replaced.

The generated notes are a list of pull requests. For a release that needs explanation, such as a breaking change or
a subtle fix, edit the release afterwards and add a summary above the list:

```bash
gh release edit X.Y.Z --repo Backbase/langchain-k8s --notes-file notes.md
```

### Manual

Use this when you want to write the release notes before anything is published. Create a GitHub release whose tag
is the new version and whose target is the branch. Publishing the release starts `publish.yml`, which builds, waits
for a maintainer's approval, uploads to PyPI and attaches the files to your release.

```bash
gh release create X.Y.Z --repo Backbase/langchain-k8s --target main --title X.Y.Z --notes-file notes.md
# or let GitHub write the notes:
gh release create X.Y.Z --repo Backbase/langchain-k8s --target main --title X.Y.Z --generate-notes
```

If the workflow then fails (for example because the tag does not match `_version.py`), the release and tag already
exist. Delete both with `gh release delete X.Y.Z --cleanup-tag`, fix the problem, and try again.

## 3. Check the result

- The workflow run is green: `gh run list --repo Backbase/langchain-k8s --workflow publish.yml --limit 1`.
- The version is on PyPI: <https://pypi.org/project/langchain-k8s/#history>.
- It installs: `uv pip install --no-cache "langchain-k8s==X.Y.Z"` in a scratch environment. The PyPI CDN can
  take a minute or two to serve a new version.
- The GitHub release has the `.whl` and `.tar.gz` attached, and the release for the newest line is marked "Latest".

## Support branches

A `support/<major>.<minor>.x` branch carries fixes for an older line, for users who cannot move to the newest
`k8s-agent-sandbox` or agent-sandbox controller yet. Create one from the last release of that line, then protect it
like `main`. Branch protection is what lets the `pypi` environment deploy from it.

```bash
git switch -c support/0.5.x 0.5.2
git push -u origin support/0.5.x
```

Release from it exactly as from `main`: run the workflow with that branch selected
(`--ref support/0.5.x -f bump=patch`), or bump in a pull request against the support branch and then run the
workflow with `bump: none` or create a release targeting it. The release notes start
from the last tag on the support branch, and the "Latest" badge stays on the newest line. If the fix also applies to
`main`, release it there too and link the two releases from each other's notes.

## Troubleshooting

| Error in the workflow                                     | Cause and fix                                                                                                                       |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `Tag 'X.Y.Z' already exists; run with a bump, …`          | The version was not bumped since the last release. Run again with a `bump`, or merge a bump pull request first.                      |
| `The pypi environment has no RELEASE_TOKEN secret`        | A run with a `bump` needs the admin token. Do the [one-time setup](#one-time-setup), or bump in a pull request and use `bump: none`. |
| The bump push is rejected (`protected branch hook declined`, `403`) | `RELEASE_TOKEN` expired, lost admin access, or branch protection now enforces rules for admins. Replace the token or re-check protection. |
| The bump push is rejected as non-fast-forward             | Someone merged to the branch after the run started. Nothing was published; run the workflow again.                                 |
| The `publish-pypi` job shows **Waiting**                  | It needs a maintainer's approval. See [who can release](#who-can-release).                                                         |
| `Release tag 'X' does not match _version.py 'Y'`          | Manual path only: the release tag differs from `_version.py` on the target commit. Delete the release and tag, then recreate them.  |
| `… is not on main or a support/* branch`                  | The workflow ran from, or the release targets, another branch. Merge to `main` or a `support/*` branch first.                       |
| The `pypi` job is rejected by the environment             | The `pypi` environment only deploys from protected branches. Protect the support branch, or run from `main`.                        |
| PyPI returns `400 File already exists`                    | That version was already uploaded. Bump to the next version; PyPI never reuses one.                                                  |
| PyPI returns `invalid-publisher`                          | The trusted publisher on PyPI no longer matches this repository, `publish.yml` or the `pypi` environment. A PyPI project owner must fix it. |
