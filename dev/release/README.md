<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# Release Process

This guide is for maintainers creating a release of Apache DataFusion Iceberg.

As part of the Apache governance model, official releases consist of signed source tarballs approved by the DataFusion PMC. The `iceberg-datafusion` crate is then published to crates.io from the approved source.

Each release is tracked in a GitHub issue, such as [#85](https://github.com/apache/datafusion-iceberg/issues/85) for 0.12.0. Copy the checklist below into it.

## Checklist

- [ ] Prepare `main`
  - [ ] Merge or close open Dependabot pull requests
  - [ ] Check that the crate can be published
- [ ] Cut the release branch
  - [ ] Create the release branch and its backport label
  - [ ] Protect the release branch in `.asf.yaml`
  - [ ] Bump the version on `main`
- [ ] Test the release branch downstream
  - [ ] DataFusion Ballista
  - [ ] DataFusion Distributed
  - [ ] Backport fixes to the release branch
- [ ] Create the release candidate
  - [ ] Generate the changelog and merge it to the release branch
  - [ ] Check that CI passed on the release branch
  - [ ] Tag the release candidate
  - [ ] Create, sign, and upload the tarball
  - [ ] Start the vote on `dev@datafusion.apache.org`
- [ ] Once the vote passes
  - [ ] Announce the vote result
  - [ ] Move the tarball to the release area in SVN
  - [ ] Push the release tag
  - [ ] Publish to crates.io
  - [ ] Create the GitHub release
  - [ ] Add the release to the DataFusion download page
  - [ ] Send the release announcement
- [ ] Post release
  - [ ] Bring the changelog to `main`
  - [ ] Add the release to Apache Reporter
  - [ ] Delete old RCs and releases from SVN
  - [ ] Write a blog post
  - [ ] Open the tracking issue for the next release

## Release Prerequisites

### Add git remote for `apache` repo

The instructions below assume the upstream git repo `git@github.com:apache/datafusion-iceberg.git` in remote `apache`.

```shell
git remote add apache git@github.com:apache/datafusion-iceberg.git
```

### Install tools

- `gpg` and `svn` to sign and upload release candidates.
- `java` and `python3` for the license check that `create-tarball.sh` runs.
- [`uv`](https://docs.astral.sh/uv/), or the `PyGithub` Python package, for the changelog script.
- [`gh`](https://cli.github.com/) to create the backport label and the GitHub release.

### Create GitHub Personal Access Token (PAT)

A personal access token (PAT) is needed for the changelog script. If you do not already have one, create a token with `repo` access by navigating to the [GitHub Developer Settings] page, and [follow these steps].

[github developer settings]: https://github.com/settings/developers
[follow these steps]: https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/creating-a-personal-access-token

### Add GPG Public Key to SVN `KEYS` file

DataFusion subprojects share one `KEYS` file. If you will be releasing the final tarball, your GPG public key must be present in:

- https://dist.apache.org/repos/dist/dev/datafusion/KEYS
- https://dist.apache.org/repos/dist/release/datafusion/KEYS

See https://infra.apache.org/release-signing.html#generate for instructions on generating keys.

Committers can add signing keys using the Subversion client and their ASF account:

```shell
$ svn co https://dist.apache.org/repos/dist/dev/datafusion
$ cd datafusion
$ editor KEYS # add your key here
$ svn ci KEYS # commit changes
```

Follow the instructions in the header of the KEYS file to append your key. Here is an example:

```shell
(gpg --list-sigs "John Doe" && gpg --armor --export "John Doe") >> KEYS
svn commit KEYS -m "Add key for John Doe"
```

## Release Process: Step by Step

The examples below release version `0.12.0` from the release branch `branch-0.12`.

### 1. Prepare `main`

Merge or close the open [Dependabot pull requests](https://github.com/apache/datafusion-iceberg/pulls/app%2Fdependabot), so the release branch starts with current dependencies.

crates.io rejects crates with git dependencies, so every dependency of `iceberg-datafusion` must come from crates.io. In particular, `iceberg` and `iceberg-catalog-rest` in the root `Cargo.toml` must point to a released iceberg-rust version, not a git revision. Check with:

```shell
cargo publish --dry-run -p iceberg-datafusion
```

### 2. Cut the release branch

A committer creates the release branch from `main`. This is the only direct push to the branch. Later changes, such as backports and the changelog, go through pull requests that target it.

```shell
git fetch apache
git checkout -b branch-0.12 apache/main
git push apache branch-0.12
```

Create the branch's backport label. Committers add it to pull requests on `main` that should also go into the release.

```shell
gh label create backport-0.12 --repo apache/datafusion-iceberg --description "Candidate for backporting to the 0.12 release branch"
```

#### Protect the release branch

Open a pull request against `main` that adds the branch to `protected_branches` in `.asf.yaml`. ASF reads `protected_branches` only from the `.asf.yaml` on the default branch.

```yaml
protected_branches:
  branch-0.12:
    required_status_checks:
      contexts:
        - "Format"
        - "Clippy"
        - "Test"
        - "RAT"
        - "asf-allowlist-check"
    required_pull_request_reviews:
      required_approving_review_count: 1
```

Keep older release branches in the list. Once the pull request merges, check that the protection took effect. This prints `true` once ASF has applied it:

```shell
gh api repos/apache/datafusion-iceberg/branches/branch-0.12 --jq .protected
```

#### Bump the version on `main`

The release branch keeps the release version. Open a pull request against `main` that sets `version` under `[workspace.package]` in the root `Cargo.toml` to the next minor version, such as `0.13.0`, and updates `Cargo.lock`:

```shell
cargo check --workspace
```

For a patch release from an existing branch, bump the version on the release branch instead. Either way, the version must be higher than the latest version of [`iceberg-datafusion` on crates.io](https://crates.io/crates/iceberg-datafusion), which includes releases made from apache/iceberg-rust up to 0.11.0.

### 3. Test the release branch downstream

[DataFusion Ballista](https://github.com/apache/datafusion-ballista) (`integrations/iceberg`) and [DataFusion Distributed](https://github.com/datafusion-contrib/datafusion-distributed) (`datafusion/distributed-iceberg`) depend on `iceberg-datafusion`. In each, point the `iceberg-datafusion` dependency at the head of the release branch, set DataFusion, Arrow, and every iceberg-rust crate to the versions or `rev` in this repository's root `Cargo.toml`, and run their tests. Report problems in the tracking issue.

Fix regressions with a pull request against `main`, add the `backport-0.12` label, and after it merges open a pull request that cherry-picks it onto the release branch.

### 4. Update the changelog

Each release has its own changelog file in `dev/changelog/`, such as `dev/changelog/0.12.0.md`, listing all changes since the previous release. Generate it once the backports are merged, and regenerate it if more changes land before the release candidate is tagged.

Generate it with `generate-changelog.py`. Pass the previous release tag, the commit to release, and the new version. Run the script from the repository root with the `GITHUB_TOKEN` environment variable set; without a token, GitHub's API rate limit causes `403` errors.

```shell
export GITHUB_TOKEN=<your-token-here>
uv run dev/release/generate-changelog.py 0.12.0 apache/branch-0.13 0.13.0 > dev/changelog/0.13.0.md
```

The repository's history before [#1](https://github.com/apache/datafusion-iceberg/pull/1) was ported from apache/iceberg-rust, so 0.12.0, the first release from this repository, starts from the commit that merged #1:

```shell
uv run dev/release/generate-changelog.py 3cc66ed apache/branch-0.12 0.12.0 > dev/changelog/0.12.0.md
```

Without `uv`, install `PyGithub` and run the script with `python3` instead.

The script groups PRs using their labels and [Conventional Commits](https://www.conventionalcommits.org/) title prefixes (`feat:`, `fix:`, `docs:`, `perf:`, and `!` for breaking changes).

Commit the changelog and create a pull request against the release branch.

### 5. Create the release candidate

You must be a committer to run these steps because they upload to the Apache SVN distribution servers.

#### Check CI on the release branch

Each pull request's CI run tested the branch as it stood when the run started. CI also runs on every push to a release branch, so check that the run for the commit you will tag passed:

```shell
git fetch apache
gh run list --repo apache/datafusion-iceberg --workflow ci.yml --commit "$(git rev-parse apache/branch-0.12)"
```

#### Pick a release candidate (RC) number

Pick numbers in sequential order, with `1` for `rc1`, `2` for `rc2`, etc.

#### Create a git tag for the release candidate

The official release artifacts are signed tarballs, but we also tag the commit they were created from. Release tags look like `0.12.0`, and release candidate tags look like `0.12.0-rc1`.

```shell
git fetch apache
git tag 0.12.0-rc1 apache/branch-0.12
git push apache 0.12.0-rc1
```

#### Create, sign, and upload artifacts

```shell
./dev/release/create-tarball.sh 0.12.0 1
```

The script:

1. Checks that the tag exists and that its `Cargo.toml` has the release version.
2. Prints an email template for the vote.
3. Creates the source tarball from the tag with `git archive` and runs the RAT license check on it.
4. Signs the tarball, writes SHA-256 and SHA-512 checksums, and uploads everything to https://dist.apache.org/repos/dist/dev/datafusion/.

### 6. Vote on the release candidate

Send the email printed by `create-tarball.sh` to `dev@datafusion.apache.org`.

To become official, the release needs at least three +1 votes from PMC members and no -1 votes. The vote must stay open for at least 72 hours so everyone has a chance to review the release candidate.

#### Verifying release candidates

`verify-release-candidate.sh` downloads a release candidate and checks its signature and checksums. It then builds and tests it in a sandbox, using the toolchain pinned in `rust-toolchain.toml`, and runs `cargo publish --dry-run`:

```shell
./dev/release/verify-release-candidate.sh 0.12.0 1
```

To check license headers as well, run `./dev/release/run-rat.sh` on the downloaded tarball.

#### If changes are requested

Fix the problems on `main` and backport them to the release branch as in step 3. Then regenerate the changelog and start again from step 5 with the next RC number. Delete the abandoned RC from SVN (see step 13).

#### If the vote passes: announce the result

Reply to the vote thread with the `[RESULT]` prefix added to the subject line. For example:

```
The vote has passed with <N> +1 votes (<M> binding) and no -1 votes.

Binding +1 votes:
- <name>

Non-binding +1 votes:
- <name>

Thank you to all who helped with the release verification.
```

### 7. Finalize the release

Only PMC members can do this step, after the release is approved.

Move the artifacts to the release location in SVN, e.g. https://dist.apache.org/repos/dist/release/datafusion/datafusion-iceberg-0.12.0/, using `release-tarball.sh`:

```shell
./dev/release/release-tarball.sh 0.12.0 1
```

Congratulations! The release is now official!

### 8. Create the release git tag

Tag the same commit as the approved release candidate:

```shell
git checkout 0.12.0-rc1
git tag 0.12.0
git push apache 0.12.0
```

### 9. Publish on crates.io

Only approved releases of the tarball may be published to crates.io, in order to conform to Apache Software Foundation governance standards.

Follow [these instructions](https://doc.rust-lang.org/cargo/reference/publishing.html) to create an account and log in to crates.io. Then ask an existing owner of `iceberg-datafusion` to add you; `cargo owner --list iceberg-datafusion` shows the current owners.

Download and unpack the official release tarball, check that its `Cargo.toml` has the release version, and publish from the unpacked directory:

```shell
cargo publish -p iceberg-datafusion
```

`iceberg-datafusion` is the only published crate. `iceberg-sqllogictest`, `iceberg-playground`, and `iceberg-datafusion-test-tools` set `publish = false`.

### 10. Create the GitHub release

Create a GitHub release for the release tag, with the changelog as its body:

```shell
gh release create 0.12.0 --repo apache/datafusion-iceberg --title "Apache DataFusion Iceberg 0.12.0" --notes-file dev/changelog/0.12.0.md --verify-tag
```

### 11. Announce the release

[ASF policy](https://www.apache.org/legal/release-policy.html#release-announcements) asks release managers to wait at least an hour after step 7 before announcing the release. The announcement must link the project download page.

#### Update the download page

Open a pull request against [apache/datafusion](https://github.com/apache/datafusion) that adds the release to `docs/source/download.md`, replacing the previous DataFusion Iceberg release. [ASF rules for download pages](https://infra.apache.org/release-download-pages.html) require the tarball link to use `closer.lua`, and the signature and checksum links to use `downloads.apache.org`. Do not link `dist.apache.org`.

- `https://www.apache.org/dyn/closer.lua/datafusion/datafusion-iceberg-0.12.0/apache-datafusion-iceberg-0.12.0.tar.gz?action=download`
- `https://downloads.apache.org/datafusion/datafusion-iceberg-0.12.0/apache-datafusion-iceberg-0.12.0.tar.gz.asc`
- `https://downloads.apache.org/datafusion/datafusion-iceberg-0.12.0/apache-datafusion-iceberg-0.12.0.tar.gz.sha512`

Wait for the pull request to merge and the site to deploy, then check that https://datafusion.apache.org/download shows the release and that its links work.

#### Send the announcement

Send a plain-text email from your `apache.org` address, which `announce@apache.org` requires, to `dev@datafusion.apache.org`, with `announce@apache.org` in CC. ASF policy asks for a 3-5 line description of the project, because most `announce@apache.org` subscribers don't know it. For example:

```
Subject: [ANNOUNCE] Apache DataFusion Iceberg 0.12.0 released

The Apache DataFusion PMC is pleased to announce the release of
Apache DataFusion Iceberg 0.12.0.

Apache DataFusion Iceberg is a Rust library that lets Apache DataFusion
query and append to Apache Iceberg tables. It provides catalog and table
providers that read Iceberg tables with filter pushdown, and an INSERT
path that writes Parquet data files and commits them as Iceberg snapshots.

Notable changes in this release include:
- <change>

Changelog:
https://github.com/apache/datafusion-iceberg/blob/0.12.0/dev/changelog/0.12.0.md

Download:
https://datafusion.apache.org/download

Thank you to everyone who contributed to and verified this release.
```

### 12. Post release

#### Bring the changelog to `main`

Open a pull request against `main` that adds the changelog file from the release branch. Do not bring the version back: `main` already carries the next version from step 2.

#### Add the release to Apache Reporter

Add the release to [Apache Reporter](https://reporter.apache.org/addrelease.html?datafusion). DataFusion subprojects share one release list there, so prefix the version with `ICEBERG-`, for example `ICEBERG-0.12.0`, as Comet and Ballista do with `COMET-` and `BALLISTA-`. The release information is used to generate a template for the DataFusion board report.

#### Write a blog post

Release blog posts are published on the DataFusion website. Open a pull request against [apache/datafusion-site](https://github.com/apache/datafusion-site) once the release is out.

#### Open the next tracking issue

Open the tracking issue for the next release, with the checklist from this guide.

### 13. Delete old RCs and releases

See the ASF documentation on [when to archive](https://www.apache.org/legal/release-policy.html#when-to-archive) for more information.

Release candidates should be deleted once the release is published.

To list DataFusion Iceberg release candidates:

```shell
svn ls https://dist.apache.org/repos/dist/dev/datafusion | grep datafusion-iceberg
```

To delete a release candidate:

```shell
svn delete -m "delete old DataFusion Iceberg RC" https://dist.apache.org/repos/dist/dev/datafusion/apache-datafusion-iceberg-0.12.0-rc1/
```

Only the latest release should be available from the `release` area. Delete old releases after publishing a new one.

To list DataFusion Iceberg releases:

```shell
svn ls https://dist.apache.org/repos/dist/release/datafusion | grep datafusion-iceberg
```

To delete a release:

```shell
svn delete -m "delete old DataFusion Iceberg release" https://dist.apache.org/repos/dist/release/datafusion/datafusion-iceberg-0.12.0
```

## Checking License Headers

CI runs the Apache Release Audit Tool (RAT) on every pull request. To run it locally, which requires `java` and `python3`:

```shell
./dev/release/run-rat.sh .
```

Files that cannot carry a license header are listed in `dev/release/rat_exclude_files.txt`.
