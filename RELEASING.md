# Releasing langchain-k8s

Every release goes to [PyPI](https://pypi.org/project/langchain-k8s/) through
[`.github/workflows/publish.yml`](.github/workflows/publish.yml). The workflow uses PyPI
[trusted publishing](https://docs.pypi.org/trusted-publishers/), so there is no API token to manage: PyPI trusts
`publish.yml` running in this repository's `pypi` environment, and nothing else.

You need write access to this repository. You do not need a PyPI account.

## Versioning

- `src/langchain_k8s/_version.py` is the only place the version lives. `pyproject.toml` reads it from there.
- Tags and releases are the bare version, with no `v` prefix: `0.7.2`, not `v0.7.2`.
- Before 1.0, a breaking change to the public API needs a **minor** bump (`0.7.x` to `0.8.0`). Fixes and
  compatible additions get a patch bump. Put upgrade notes for breaking releases in the README's
  "Upgrading to …" sections.
- PyPI never accepts the same version twice, even after you delete it. If a release is broken, yank it on PyPI and
  release the next patch version.

## 1. Bump the version

Open a pull request against the branch you are releasing (`main`, or a `support/*` branch, see below) that
changes `__version__` in `src/langchain_k8s/_version.py`. Title it `chore: bump version to X.Y.Z`, or include the
bump in the pull request that carries the fix.

Merge it once CI is green and it has an approval. `main` and `support/*` are protected, so every release commit
has passed CI.

## 2. Publish

Pick one of two ways. Both run the same `publish.yml`, and both refuse to publish unless the tag matches
`_version.py` and the commit is on `main` or a `support/*` branch.

### Automatic (recommended)

Run the workflow by hand and it does everything else: creates the tag, writes the release notes, publishes to
PyPI and creates the GitHub release.

From the GitHub UI: **Actions → Publish to PyPI → Run workflow**, pick the branch, then **Run workflow**.

From the command line:

```bash
gh workflow run publish.yml --repo Backbase/langchain-k8s --ref main
gh run watch --repo Backbase/langchain-k8s   # pick the "Publish to PyPI" run
```

The workflow:

1. Reads the version from `_version.py` on the branch head and fails if that tag already exists. This catches a
   forgotten version bump.
2. Builds the sdist and wheel with `uv build`, then publishes them to PyPI.
3. Only after PyPI accepts the upload, creates the tag and the GitHub release on the same commit. The release notes
   are generated from the pull requests merged since the previous tag on that branch, and the built files are
   attached.
4. Records a deployment in the `pypi` environment and keeps the "Latest" badge on the highest version.

If the build or the PyPI step fails, no tag or release is created, so you can fix the problem and run the workflow
again.

The generated notes are a list of pull requests. For a release that needs explanation, such as a breaking change or
a subtle fix, edit the release afterwards and add a summary above the list:

```bash
gh release edit X.Y.Z --repo Backbase/langchain-k8s --notes-file notes.md
```

### Manual

Use this when you want to write the release notes before anything is published. Create a GitHub release whose tag
is the new version and whose target is the branch. Publishing the release starts `publish.yml`, which builds,
uploads to PyPI and attaches the files to your release.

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

Release from it exactly as from `main`: bump the version in a pull request against the support branch, then run the
workflow with that branch selected (`--ref support/0.5.x`) or create a release targeting it. The release notes start
from the last tag on the support branch, and the "Latest" badge stays on the newest line. If the fix also applies to
`main`, release it there too and link the two releases from each other's notes.

## Troubleshooting

| Error in the workflow                                     | Cause and fix                                                                                                                       |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `Tag 'X.Y.Z' already exists; bump … _version.py first`    | The version was not bumped since the last release. Merge the bump, then run again.                                                  |
| `Release tag 'X' does not match _version.py 'Y'`          | Manual path only: the release tag differs from `_version.py` on the target commit. Delete the release and tag, then recreate them.  |
| `… is not on main or a support/* branch`                  | The workflow ran from, or the release targets, another branch. Merge to `main` or a `support/*` branch first.                       |
| The `pypi` job waits or is rejected by the environment    | The `pypi` environment only deploys from protected branches. Protect the support branch, or run from `main`.                        |
| PyPI returns `400 File already exists`                    | That version was already uploaded. Bump to the next version; PyPI never reuses one.                                                  |
| PyPI returns `invalid-publisher`                          | The trusted publisher on PyPI no longer matches this repository, `publish.yml` or the `pypi` environment. A PyPI project owner must fix it. |
