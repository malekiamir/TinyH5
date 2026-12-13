# Releasing TinyH5

A release is a version number in `pyproject.toml`, a `v<version>` tag, and one run of
`.github/workflows/release.yml`, which builds the four installers on the systems they are for,
smoke-tests each one, and uploads them as workflow artifacts with their reports, checksums and a
release report. Signing and notarization are optional and driven by repository secrets. The
workflow publishes nothing else: it has `contents: read`, so a GitHub Release is made by hand
(below). [First CI run](#first-ci-run) is the plan by which CI was brought up in December 2026,
including what it costs.

The release workflow's jobs:

| Job (as GitHub shows it) | Runner | What it does |
|---|---|---|
| `version` | `ubuntu-24.04` | reads the version from `pyproject.toml`, checks that it is canonical and, on a tag, that the tag is `v<version>` |
| `macos (arm64)`, `macos (x86_64)` | `macos-15`, `macos-15-intel` | builds `TinyH5.app` and the `.dmg`, signs (ad hoc or Developer ID), notarizes when configured, smoke-tests the mounted image offscreen and on cocoa, checks a LaunchServices launch with a document |
| `windows (x64)` | `windows-2025` | builds `TinyH5.exe` and the Inno Setup installer, signs when configured, installs it per user and for all users under a folder named `TinyH5 Prüfung`, self-tests, checks the registry, uninstalls and checks the clean-up |
| `linux (x86_64, manylinux_2_28)` | `ubuntu-24.04` with the `manylinux_2_28` container | builds the AppImage on glibc 2.28 and smoke-tests it extracted |
| `linux smoke (ubuntu-24.04)` | `ubuntu-24.04` | runs the AppImage on a plain desktop system: offscreen with an `ldd` check, then on xcb under Xvfb with the GNOME gtk3 theme |
| `checksums` | `ubuntu-24.04` | writes `SHA256SUMS.txt` and `release-report.md` (also the job summary) |

It runs on version tags `v*`, on manual runs (`workflow_dispatch`, with the input `sign`), and on
pull requests that change the packaging files **only while they carry the label `release`**.

Artifacts (kept 3 days, 30 days on tags; installers uploaded once with `compression-level: 0`):

| Artifact | Holds |
|---|---|
| `installer-macos-arm64`, `installer-macos-x86_64` | `TinyH5-<version>-macos-<arch>.dmg`, `bundle-<target>.json`, `selftest-<target>.json` (offscreen), `selftest-<target>-cocoa.json`, `selftest-<target>-copy.json` (the `Apps Ü` copy), their PNGs, `launchservices-<target>.txt` |
| `installer-windows-x64` | `TinyH5-<version>-windows-x64-setup.exe`, `bundle-windows-x64.json`, `selftest-windows-x64.json`, `selftest-windows-x64-windows.json`, `selftest-windows-x64-allusers.json`, their PNGs, `install.log`, `install-allusers.log` |
| `installer-linux-x86_64` | `TinyH5-<version>-linux-x86_64.AppImage`, `bundle-linux-x86_64.json`, `selftest-linux-x86_64.json` and its PNG (in the container) |
| `smoke-linux-ubuntu-24.04` | `selftest-linux-x86_64.json` (offscreen) and `selftest-linux-x86_64-xcb.json` on ubuntu-24.04, with their PNGs |
| `release-checksums` | `SHA256SUMS.txt` (one `sha256sum` line per installer) and `release-report.md` (sizes, largest components, pruned libraries, tool versions and every self-test's phases, per target; it reads the `installer-*` artifacts only) |

## Version

- The version lives only in `pyproject.toml` (`[project] version`, `0.1.0` now). Everything else
  derives from it: `tinyh5.__version__` (the installed metadata), the About dialog, `--version`,
  `Info.plist` (`CFBundleShortVersionString` and `CFBundleVersion` take the first three numbers,
  `CFBundleGetInfoString` the full version), the Windows version resource (four numbers, a
  suffix such as `rc1` dropped) and Inno's `AppVersion`, the AppImage's `VERSION` and every
  artifact name. `tests/test_version.py` fails when another version literal appears under
  `tinyh5/`, `scripts/` or `packaging/`.
- To change it: edit `pyproject.toml`, then run `uv lock` (the lock file records the project
  version; CI's `lint` job runs `uv lock --check`), then add the version's heading in
  `CHANGELOG.md`.
- Only canonical release versions are accepted (the `version` job fails otherwise): `1.2.3`,
  `1.2.3rc1`, `1.2.3.post1`, `1.2.3.dev1`; not `1.2.3-beta.1`.
- The tag is `v` followed by exactly that version. A tag run whose tag differs fails in `version`
  with `tag v0.1.1 does not match the version 0.1.0 in pyproject.toml (expected v0.1.0)`, and
  `build_release.py` makes the same check on tag runs.

## Cutting a release

1. **Prepare on a branch.** Change the version (above), run the three test groups of the README's
   [Testing](../README.md#testing) section, push the branch and open a pull request. To build the
   installers on the pull request, add the label `release` (create it once with
   `gh label create release`):

   ```sh
   gh pr edit <number> --add-label release
   gh pr edit <number> --remove-label release      # after a green run
   ```

   The label starts a run only when the pull request changes one of the files the workflow
   watches: `packaging/**`, `scripts/ship/**`, `scripts/build_release.py`,
   `scripts/smoke_release.py`, `scripts/check_bundle.py`, `scripts/make_app_icon.py`,
   `tinyh5/__main__.py`, `tinyh5/app.py`, `tinyh5/selftest.py`, `tinyh5/services/runtime.py`,
   `.github/workflows/release.yml`, `pyproject.toml` or `uv.lock` (a version change touches the
   last two). A newer push cancels the running build of the same pull request; pull-request runs
   never sign.
2. **Merge** the pull request into `main`.
3. **Tag `main` and push the tag.** If the release is to be signed, set the secrets first
   ([Secrets](#secrets)).

   ```sh
   git switch main
   git pull
   git tag v0.1.0
   git push origin v0.1.0
   ```

4. **Watch the run**: `gh run list --workflow release.yml`, then `gh run watch <run id>`. A tag run
   is a signing run: each platform whose secrets are set is signed (macOS also notarized), the
   others are built unsigned with a notice. A tag run that signs macOS without the notarization
   secrets fails on purpose.
5. **Download and check** the installers and the checksums (the artifacts of a tag run are kept
   30 days):

   ```sh
   gh run download <run id> -n installer-macos-arm64 -n installer-macos-x86_64 \
     -n installer-windows-x64 -n installer-linux-x86_64 -n release-checksums -D release-0.1.0
   ```

   Read `release-report.md` (or the `checksums` job's summary), and check each installer against
   `SHA256SUMS.txt` (`gh` puts each artifact into a folder of its own; on macOS use
   `shasum -a 256 -c` instead of `sha256sum -c`):

   ```sh
   for folder in release-0.1.0/installer-*; do
     (cd "$folder" && sha256sum -c --ignore-missing ../release-checksums/SHA256SUMS.txt)
   done
   ```

6. **Update the performance report** with CI's numbers. This rewrites the block at the top of
   `docs/PERFORMANCE.md` with a section per CI target (the CI table names each report's
   artifact); commit it with the release notes:

   ```sh
   MallocLargeCache=0 uv run python scripts/measure_m6.py --render-only \
     --results <saved results> --ci-reports release-0.1.0
   ```

7. **Publish** (optional, by hand): the workflow creates no GitHub Release. To publish one, upload
   the downloaded installers and `SHA256SUMS.txt`, for example
   `gh release create v0.1.0 --draft --title "TinyH5 0.1.0" --notes-file <notes> <files>`, and
   publish the draft after a last look.

A manual run builds from any branch the workflow exists on, once `release.yml` is on the default
branch (GitHub offers `workflow_dispatch` only then): `gh workflow run release.yml --ref main`
builds unsigned, and `gh workflow run release.yml --ref main -f sign=true` signs with the
repository's secrets.

## Secrets

**When signing happens.** Only a *signing run* signs: a `v*` tag push, or a manual run with
`sign: true`; never a pull request, even one from the same repository (which receives secrets).
In a signing run a group signs when its first secret is set; every other secret of the group is
then required, and the job fails when one is missing or a tool fails. When a group is not set, or
the run does not sign, one notice says why and the build continues unsigned (ad hoc on macOS).

| Secret | Holds | Group (the job's flag) |
|---|---|---|
| `MACOS_CERTIFICATE_P12_BASE64` | the Developer ID Application certificate with its private key (`.p12`), base64 | macOS signing (`HAS_MACOS_SIGNING`) |
| `MACOS_CERTIFICATE_PASSWORD` | the `.p12`'s password | macOS signing |
| `MACOS_SIGNING_IDENTITY` | the identity's name, `Developer ID Application: <name> (<TEAMID>)` | macOS signing |
| `MACOS_NOTARY_KEY_P8_BASE64` | an App Store Connect API key (`.p8`), base64 | macOS notarization (`HAS_MACOS_NOTARY`; needs the signing group) |
| `MACOS_NOTARY_KEY_ID` | that key's id | macOS notarization |
| `MACOS_NOTARY_ISSUER_ID` | the key's issuer id (a UUID) | macOS notarization |
| `WINDOWS_CERTIFICATE_PFX_BASE64` | a code-signing certificate with an exportable private key (`.pfx`), base64 | Windows signing (`HAS_WINDOWS_SIGNING`) |
| `WINDOWS_CERTIFICATE_PASSWORD` | the `.pfx`'s password (only the import step sees it) | Windows signing |
| `WINDOWS_TIMESTAMP_URL` | optional RFC 3161 timestamp server | default `http://timestamp.digicert.com` |

Each flag is the signing-run expression and the group's first secret, written inline in every job
that needs it (a job's `env` cannot read the workflow's `env`); the workflow-level `SIGNING_RUN`
holds the same signing-run expression for the notices:

```yaml
HAS_MACOS_SIGNING: ${{ (startsWith(github.ref, 'refs/tags/v') || (github.event_name == 'workflow_dispatch' && inputs.sign)) && secrets.MACOS_CERTIFICATE_P12_BASE64 != '' }}
```

Set them with GitHub's web page (Settings > Secrets and variables > Actions) or with `gh`, which
reads the value from standard input, so it never lands in the shell's history:

```sh
base64 -i DeveloperID.p12 | gh secret set MACOS_CERTIFICATE_P12_BASE64     # macOS base64
gh secret set MACOS_CERTIFICATE_PASSWORD                                    # prompts
gh secret set MACOS_SIGNING_IDENTITY                                        # prompts
base64 -i AuthKey_ABC123DEFG.p8 | gh secret set MACOS_NOTARY_KEY_P8_BASE64
gh secret set MACOS_NOTARY_KEY_ID
gh secret set MACOS_NOTARY_ISSUER_ID
base64 -w0 codesign.pfx | gh secret set WINDOWS_CERTIFICATE_PFX_BASE64      # GNU base64
gh secret set WINDOWS_CERTIFICATE_PASSWORD
```

**How the workflow handles them.** A secret reaches only the step that needs it, through that
step's `env:`; no `${{ secrets.* }}` appears inside a `run:` script. Files are decoded under
`$RUNNER_TEMP` with mode 600 and removed by the `if: always()` steps
"Remove the keychain and keys" and "Remove the certificate". No password reaches a command line:
the macOS passwords go to `security -i` on its standard input, and the Windows `.pfx` is imported
into `Cert:\CurrentUser\My` and selected by its thumbprint. The ship tools print `<redacted>` for
every argument that came from a secret. The build step sees these names: `MACOS_SIGNING_IDENTITY`,
`MACOS_NOTARY_KEY_PATH` (the decoded key, `$RUNNER_TEMP/tinyh5-notary/AuthKey.p8`),
`MACOS_NOTARY_KEY_ID`, `MACOS_NOTARY_ISSUER_ID`; on Windows `WINDOWS_CERT_SHA1` (the imported
certificate's thumbprint, not a secret) and `WINDOWS_TIMESTAMP_URL`.

The notices and the error (exact texts):

- `macOS signing skipped: the secret MACOS_CERTIFICATE_P12_BASE64 is not set; the app is signed ad hoc.`
- `macOS notarization skipped: the secret MACOS_NOTARY_KEY_P8_BASE64 is not set.`
- `Windows signing skipped: the secret WINDOWS_CERTIFICATE_PFX_BASE64 is not set; the installer is unsigned.`
- `macOS signing skipped: this run does not sign (only version tags and manual runs with sign=true do); the app is signed ad hoc.`
- `Windows signing skipped: this run does not sign (only version tags and manual runs with sign=true do); the installer is unsigned.`
- Error (a tag run that signs macOS without notarizing): `A signed macOS release must be notarized: set MACOS_NOTARY_KEY_P8_BASE64, MACOS_NOTARY_KEY_ID and MACOS_NOTARY_ISSUER_ID, or remove the signing secrets.`

## macOS signing and notarization

**What you need** (Apple Developer Program membership):

1. A **Developer ID Application** certificate (Xcode > Settings > Accounts > Manage Certificates,
   or the Certificates page of the developer account). Export it with its private key from
   Keychain Access as a `.p12` with a password. `security find-identity -v -p codesigning` shows
   the identity's exact name for `MACOS_SIGNING_IDENTITY`.
2. An **App Store Connect API key** (App Store Connect > Users and Access > Integrations > Team
   Keys, role Developer). The `.p8` downloads once; note its key id and the issuer id shown above
   the keys.

**What the `macos` job does** with the secrets set, step by step:

1. "Check the signing configuration": on a tag, signing without notarization fails with the
   error above.
2. "Import the signing certificate": a temporary keychain under `$RUNNER_TEMP`, the `.p12`
   imported for `codesign`, and a check that it holds a valid identity named as
   `MACOS_SIGNING_IDENTITY`.
3. "Write the notarization key": the `.p8` under `$RUNNER_TEMP/tinyh5-notary`, after checking
   that all three notarization secrets are set and the signing group too.
4. "Build the app and the disk image" runs
   `build_release.py --sign-identity "$MACOS_SIGNING_IDENTITY" --notarize`. It signs every
   Mach-O file under `Contents/Frameworks` deepest first, then `Contents/MacOS/TinyH5`, then the
   app, each with `codesign --force --options runtime --timestamp --sign <identity>` (the last
   two with `packaging/macos/entitlements.plist`, whose only entitlement is
   `com.apple.security.cs.disable-library-validation`: the app loads its own libraries and
   users' HDF5 plugins); verifies with `codesign --verify --strict --deep --verbose=2`; makes the
   `.dmg` (ULMO, the app and an Applications link, volume `TinyH5`); signs the `.dmg`; submits it
   with `xcrun notarytool submit … --wait --timeout 30m`; and, when the status is `Accepted`,
   runs `xcrun stapler staple` and `xcrun stapler validate`. Any other status fails the job after
   printing the `xcrun notarytool log <submission id> …` command that shows Apple's reasons.
5. "Smoke-test the disk image", "Smoke-test the disk image (cocoa)" and
   "Check the LaunchServices launch" test the signed image; "Upload the installer";
   "Remove the keychain and keys".

Without the secrets the same steps sign ad hoc (`--sign -`, `--timestamp=none`) with the hardened
runtime and the same entitlement; users then allow the first start (README, Install).

**Only the `.dmg` is notarized and stapled** (one submission per release): an app copied from it
to Applications and first opened offline needs Gatekeeper's online check at that first start.
Check a release on a Mac:

```sh
hdiutil attach -readonly -nobrowse TinyH5-0.1.0-macos-arm64.dmg
codesign --verify --strict --deep --verbose=2 /Volumes/TinyH5/TinyH5.app
codesign -dv --verbose=2 /Volumes/TinyH5/TinyH5.app     # Authority=Developer ID Application: ...
hdiutil detach /Volumes/TinyH5
xcrun stapler validate TinyH5-0.1.0-macos-arm64.dmg
spctl -a -t open --context context:primary-signature -v TinyH5-0.1.0-macos-arm64.dmg
```

The bundle identifier is `org.tinyh5.TinyH5`, a domain nobody in the project owns; if you own a
domain, change it before the first signed release (a later change resets the macOS privacy
permissions users granted). Change the values `ship.meta.BUNDLE_ID`, `associations.APP_ID` and
`runtime.LAUNCHSERVICES_PREFIX`, and the Linux files named after it, which the Linux build and
the desktop integration look up by the new name: rename
`packaging/linux/org.tinyh5.TinyH5.desktop` and `packaging/linux/org.tinyh5.TinyH5.xml` and
change the entry's `Icon=` line. Keep the Windows installer's `AppId`
(`ship.meta.WINDOWS_APP_ID`): with a new one Setup treats TinyH5 as another program, so an update
would not replace an earlier installation. Then run `tests/packaging` and `tests/services/test_desktop_integration.py`, which cross-check these
names. Replacing the Qt libraries in a signed app (the LGPL relinking of
`licenses/LGPL-RELINKING.txt`) breaks its signature; re-sign it ad hoc with
`codesign --force --deep --sign - TinyH5.app`.

## Windows signing

**What you need:** a code-signing certificate as a `.pfx` with its private key. **No publicly
trusted certificate of that kind can still be valid:** since 2023-06-01 the keys of publicly
trusted code-signing certificates must live in hardware modules and are no longer issued as
`.pfx` files, and certificates issued before then were valid for at most 39 months, so the last
of them expired by 2026-08-31 (since 2026-03-01 new ones last at most 460 days). The wired path
therefore signs only with a certificate from your organisation's own certificate authority, for
internal use; SmartScreen and Smart App Control do not trust such a certificate. Signing for
the public needs a cloud signing service (below), which the workflow does not wire yet: decide
on one before you buy a certificate. Until then the Windows installers are unsigned.

**What the `windows` job does** with the secrets set:

1. "Check Inno Setup": `ISCC.exe` 6.3 or later (6.7.1 is preinstalled on `windows-2025`; when it
   is missing the step installs 6.7.1 with Chocolatey); its version goes into the bundle report.
2. "Import the signing certificate" (PowerShell): decodes the `.pfx` under `$RUNNER_TEMP`,
   imports it into `Cert:\CurrentUser\My` with `Import-PfxCertificate` (the password as a secure
   string, never on a command line), deletes the file at once, checks that a code-signing
   certificate with its private key arrived, and passes its thumbprint on as `WINDOWS_CERT_SHA1`.
3. "Build the app and the installer": `build_release.py --sign-sha1 "$WINDOWS_CERT_SHA1"` signs
   `TinyH5.exe` and every `.dll` and `.pyd` under `_internal` that `signtool verify /pa` rejects,
   in batches of at most 64 (`signtool.exe` from `PATH` or the newest Windows Kits 10 `x64`
   folder), with

   ```bat
   signtool sign /sha1 <thumbprint> /s My /fd SHA256 /tr <url> /td SHA256 /d TinyH5 <files>
   ```

   then compiles the installer with `/DSign=1` and a `tinyh5sign` sign tool, so Inno Setup signs
   the setup and its uninstaller (`SignedUninstaller=yes`). The timestamp server is
   `WINDOWS_TIMESTAMP_URL`, by default `http://timestamp.digicert.com`.
4. "Smoke-test the installer (install, self-test, uninstall)" and
   "Smoke-test the all-users install", "Upload the installer", then "Remove the certificate"
   (`if: always()`), which deletes the store entry and any temporary file.

Check a signed installer with `signtool verify /pa /v TinyH5-0.1.0-windows-x64-setup.exe` or, in
PowerShell, `Get-AuthenticodeSignature .\TinyH5-0.1.0-windows-x64-setup.exe`. SmartScreen
reputation builds up per certificate over downloads; a new certificate may still show the
warning for a while.

**Cloud signing (not wired).** A certificate kept in a cloud signing service (Azure Artifact
Signing, DigiCert KeyLocker, SSL.com eSigner) is used through the provider's login and
`signtool sign /dlib <library> /dmdf <metadata.json>` instead of a `.pfx`. Adding one means
replacing "Import the signing certificate" with the provider's set-up, and the `/sha1 … /s My`
part of `ship.windows.sign_files` and of the `/Stinyh5sign=` definition with the provider's
options. Which provider, if any, is an open question.

## Linux

- **The AppImage is not signed** (appimagetool's GPG signature is not used); `SHA256SUMS.txt`
  is its check.
- **The glibc floor.** The AppImage is built inside `quay.io/pypa/manylinux_2_28_x86_64`
  (AlmaLinux 8, glibc 2.28), pinned by digest in `release.yml` with its dated tag in a comment.
  `ship.binfloor` reads every ELF file of the bundle and fails the build when one needs more than
  `GLIBC_2.31`, `GLIBCXX_3.4.28` or `CXXABI_1.3.12`.
- **Pinned tools.** appimagetool 1.9.1 and the type-2 runtime `20251108` are downloaded and
  checked against the SHA-256 in `scripts/ship/linux.py` (`APPIMAGETOOL`, `RUNTIME`). The
  container has no FUSE, so appimagetool and the smoke tests run with
  `APPIMAGE_EXTRACT_AND_RUN=1`. appimagetool adds `X-AppImage-Version=<version>` to the AppImage's
  top-level desktop entry; the smoke test accepts exactly that one line.
- **Libraries.** The AppImage takes glib, GTK, fontconfig, FreeType, HarfBuzz, libpng, graphite,
  the X11 and OpenGL stack and `libstdc++` from the host (`ship.rules.LINUX_SYSTEM_LIBS`); every
  other top-level library that only those needed is pruned. It bundles the xcb helper libraries,
  xkbcommon and D-Bus from the container. The bundle report lists the pruned and the kept
  top-level libraries for review. The licences of the libraries taken from the container are
  collected with `rpm -qf` and `rpm -qL` into `licenses/linux-system/`. A package whose
  `rpm -qL` lists no licence file fails the build until its text is committed as
  `packaging/licenses/linux-system/<package>/<file>` with its source in
  `packaging/licenses/SOURCES.md` (the build then ships that text for the package), or the
  library is no longer bundled.
- **Debug sections.** hdf5plugin's manylinux wheel ships its 12 filter libraries with their
  DWARF sections (171 MB of 194 MB in 7.1.0), which nothing reads at run time. The build removes
  them with `strip --strip-debug` from every bundled ELF file that has them
  (`ship.linux.strip_debug`), except a library whose FIPS `.hmac` covers its bytes, and prints
  each file with the bytes saved; code and symbol tables stay.
- **Smoke tests.** The `linux` job runs the extracted AppImage's self-test in the container. The
  `linux smoke (ubuntu-24.04)` job runs it on a plain system: offscreen with `--ldd` (a library
  that the host normally provides and the runner lacks is listed, not a failure; any other
  `not found` is), then on xcb under Xvfb with `XDG_CURRENT_DESKTOP=GNOME` and
  `QT_QPA_PLATFORMTHEME=gtk3`, where `libqxcb.so` and `libqgtk3.so` must load. Both install and
  remove the desktop integration into a temporary `XDG_DATA_HOME`.
- **Bumps.** A new appimagetool or runtime needs its URL and SHA-256 in `scripts/ship/linux.py`,
  `licenses.APPIMAGE_RUNTIME_VERSION` and `packaging/licenses/APPIMAGE-RUNTIME.txt` with its row
  in `SOURCES.md`; a new container needs its digest and tag in `release.yml`. A PySide6 or h5py
  bump that brings another ICU or libaec version fails the Linux licence collection until the
  matching text is committed (`ICU-LICENSE.txt` or `LIBAEC-LICENSE.txt`, with its row in
  `SOURCES.md`) and `ship.licenses.LINUX_NATIVES` records the new version (About's ICU and
  libaec notes name only the licence, so they change only if the licence does).

## First CI run

The plan for the first runs, as followed in December 2026: the repository was made public
(choice 1 below), and the fixes went in small batches on `milestone-6-ship`.

### CI budget

A private repository draws on the account's included amount: $12 of compute and 500 MB of
artifact storage a month on Free, $18 and 1 GB on Pro; Linux costs $0.006, Windows $0.010 and
macOS $0.062 a minute; storage accrues hourly and is shared with Packages; without a payment
method, jobs are **blocked** once the compute is used up. Standard runners are free in a public
repository. Estimates until the first run (the suite took 22 minutes of test time on an M1, as
three steps of 6.8, 12.0 and 3.6 minutes; runners are assumed no faster):

| Run | Jobs that run | Minutes (estimate) | Compute |
|---|---|---|---|
| `ci.yml`, pull-request push | `lint`, `test` on Linux, Windows and macOS arm64, `memory-cap` | Linux ≈ 50, Windows ≈ 40, macOS ≈ 35 | ≈ $2.9 |
| `ci.yml`, push to `main` | the above plus `test (macos-15-intel)` and `memory` (macOS, Windows) | plus macOS ≈ 75, Windows ≈ 15 | ≈ $7.7 |
| `release.yml` (labelled pull request, dispatch or tag) | `version`, `macos` × 2, `windows`, `linux`, `linux-smoke`, `checksums` | macOS ≈ 50, Windows ≈ 25, Linux ≈ 45 | ≈ $3.6 |

Storage: a release run uploads about 260 MB (two `.dmg` of about 41 and 45 MB, the Windows setup,
the AppImage, reports and PNGs; at most 360 MB at the size ceilings). Kept 3 days, one run uses
about 26 MB-months, so Free's 500 MB holds about 19 runs a month; a tag run keeps 30 days (about
260 MB-months, half of Free). `ci.yml`'s JUnit artifacts are a few MB.

So Free covers about four unlabelled pull-request pushes a month, or two labelled ones; a
bring-up of 10-20 pushes does not fit. **Choose before the first push:** (1) a **public**
repository (the code is MIT-licensed; every standard runner is free); (2) a **payment method with
a budget** (about $50 on top of Free's included $12 covers about 8 unlabelled pushes at $2.9 and
about 6 labelled ones at $6.5) and a spending limit; or (3) a **slow bring-up** within the
included amount (batch fixes, about four pushes a month). Whatever the choice: push `ci.yml`
fixes without the label; add the label `release` only when packaging must be tested and remove it
after a green run; rely on both workflows' `concurrency` to cancel superseded runs; download what
you need and delete a run's artifacts at once (storage accrues hourly):

```
gh api --paginate "repos/{owner}/{repo}/actions/artifacts?per_page=100" \
  -q '.artifacts[] | select(.expired == false) | .id' |
  while read -r id; do gh api -X DELETE "repos/{owner}/{repo}/actions/artifacts/$id"; done
```

(`gh` fills `{owner}/{repo}` from the current repository; add
`| select(.workflow_run.id != <run id>)` before `| .id` to keep one run's artifacts.)

### Bring-up

1. **Before the push** (locally): the whole suite green in its three groups; `uv lock --check`;
   both workflows parse with Ruby's YAML reader (as `tests/packaging/test_workflows.py` reads
   them); the local macOS acceptance numbers recorded; the budget choice above made. Milestone 6
   is committed on `milestone-6-ship` only after the user approves.

   ```sh
   ruby -ryaml -e 'ARGV.each { |path| YAML.load_file(path) }' .github/workflows/ci.yml .github/workflows/release.yml
   ```

2. **Repository** (the user): create a GitHub repository, private or public as chosen above,
   empty (no README, licence or `.gitignore`); install and sign in to GitHub's command-line tool
   (`brew install gh`, `gh auth login`). Then add the remote and, with the user's approval, push
   `main` and every milestone branch (`milestone-1-foundation` … `milestone-6-ship`), and open a
   draft pull request `milestone-6-ship → main`. The pull request triggers `ci.yml`;
   `release.yml` runs on it only after the label is added. Manual runs (`workflow_dispatch`)
   become available once `release.yml` is on `main`.

   ```sh
   gh pr create --draft --base main --head milestone-6-ship
   gh label create release
   gh pr edit <number> --add-label release
   ```
3. **Expected first failures and fixes** (in small commits on the branch; never weaken a test or a
   limit):
   - `ci.yml` on Linux and Windows for the first time: Qt warnings to add to `qt_log_ignore` in
     `pyproject.toml` from `tests/ui/test_canary.py`'s output; CI timing limits (relaxed by
     `tests/timing.py`'s CPU factor); Windows path and encoding issues in tests that only ran on
     macOS so far.
   - `linux (x86_64, manylinux_2_28)`: packages missing from "Install build packages" (PyInstaller
     warns "library not found" in "Build the app and the AppImage"; the `ldd` check of
     "Smoke-test the AppImage (ubuntu-24.04)" names the rest); `epel-release` availability; a
     `/tmp` without exec for extract-and-run (set `TMPDIR=$RUNNER_TEMP`); a bundled container
     library whose package lists no licence file (`rpm -qL`; commit its text as
     `packaging/licenses/linux-system/<package>/<file>`, see [Linux](#linux)).
   - `windows (x64)`: the `ISCC.exe` path ("Check Inno Setup"), quoting of `TinyH5 Prüfung` in
     `cmd` versus `bash`, the 64-bit registry view and the uninstaller's wait
     ("Smoke-test the installer (install, self-test, uninstall)",
     "Smoke-test the all-users install"); the PowerShell steps have never been parsed by a real
     PowerShell.
   - `macos (x86_64)`: wheel availability for `x86_64-apple-darwin` with
     `MACOSX_DEPLOYMENT_TARGET=12.0` ("Sync the build environment"); Intel runner queue time.
   - "Check the LaunchServices launch" ran with `continue-on-error: true` until it had passed
     once (it opens a real cocoa window for about 3 s); it passed on both Macs in release run 11
     and is now blocking.
   - Size ceilings: if a target exceeds its ceiling in `ship.rules.SIZE_LIMITS`, report it with
     the bundle report; the ceiling changes only with the user's approval.
   - Budget: a job that never starts, or an "Upload the installer" step failing with the artifact
     storage quota, means the included amount is used up: delete old artifacts with the command
     above and tell the user; never shorten a test to save minutes.
   - On the first signed run, check that ISCC's output does not show a custom
     `WINDOWS_TIMESTAMP_URL` unmasked (GitHub masks registered secrets).
4. **Reading logs**: `gh run list --branch milestone-6-ship`; `gh run view <id> --log-failed`;
   `gh run download <id> -n installer-<target>` (the installer, `bundle-<target>.json`,
   `selftest-<target>*.json` and their PNGs) and `-n smoke-linux-ubuntu-24.04` for the
   ubuntu-24.04 reports, which `release-report.md` does not include; the job summary of
   `checksums`; then delete the run's artifacts.
5. **Must be green for the milestone** (the `release.yml` jobs on a run with the label
   `release`): `ci.yml` `lint`, `test (ubuntu-24.04)`, `test (windows-latest)`,
   `test (macos-latest)`; `release.yml` `version`, `macos (arm64)`, `macos (x86_64)`,
   `windows (x64)`, `linux (x86_64, manylinux_2_28)`, `linux smoke (ubuntu-24.04)`, `checksums`.
   Allowed to stay non-blocking with a recorded reason: `test (macos-15-intel)` (experimental),
   `memory session (macos-latest)`, `memory session (windows-latest)` and
   `memory session under MemoryMax (Linux, no swap)` (until their first numbers), and the
   `perf-m4`, `perf-m5a` and `perf-m5b` measurement jobs (on request only).
6. **After green**: download the four installer artifacts; `measure_m6.py --render-only` with
   `--ci-reports <downloaded folder>` adds the CI targets to the report block (step 6 of
   [Cutting a release](#cutting-a-release)); update `CHANGELOG.md`'s known limitations (done
   after release run 11: removed "verified only once CI runs", added CI's sizes and self-test
   times); try the `.dmg` on a Mac by double-clicking it (the Gatekeeper path); then merge, and
   tag `v0.1.0` ([Cutting a release](#cutting-a-release)), whose run produces the release
   artifacts.

The release workflow's steps, in order, for reading its logs:

| Job | Steps |
|---|---|
| `version` | Check out; Read the version; Check the tag |
| `macos (arm64)`, `macos (x86_64)` | Check out; Set up uv; Install Python; Sync the build environment; Generate the zoo fixture; Check the signing configuration; Import the signing certificate; Note that signing is skipped; Write the notarization key; Build the app and the disk image; Smoke-test the disk image; Smoke-test the disk image (cocoa); Check the LaunchServices launch; Upload the installer; Remove the keychain and keys |
| `windows (x64)` | Check out; Set up uv; Install Python; Sync the build environment; Generate the zoo fixture; Check Inno Setup; Import the signing certificate; Note that signing is skipped; Build the app and the installer; Smoke-test the installer (install, self-test, uninstall); Smoke-test the all-users install; Upload the installer; Remove the certificate |
| `linux (x86_64, manylinux_2_28)` | Install build packages; Check out; Set up uv; Install Python; Sync the build environment; Generate the zoo fixture; Build the app and the AppImage; Smoke-test the AppImage (container, glibc 2.28); Upload the installer |
| `linux smoke (ubuntu-24.04)` | Check out; Install runtime libraries; Set up uv; Install Python; Sync the runtime environment; Generate the zoo fixture; Download the AppImage; Smoke-test the AppImage (ubuntu-24.04); Smoke-test the AppImage (xcb, GNOME theme); Upload the report |
| `checksums` | Check out; Download the installers; Write SHA256SUMS.txt; Summarize; Upload the checksums |
