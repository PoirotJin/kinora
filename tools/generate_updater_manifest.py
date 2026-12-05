"""Verify signed Tauri updater packages in a release directory and emit latest.json."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from prepare_release import GITHUB, verify_signature
from release_gate import GateError, inspect


def build_manifest(version, directory):
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
        raise GateError('expected a three-part desktop release version')

    specs = (
        ('mac', f'kinora-{version}-macos-universal.app.tar.gz', ('darwin-aarch64', 'darwin-x86_64'), True),
        ('deb', f'kinora_{version}_amd64.deb', ('linux-x86_64-deb',), True),
        ('image', f'kinora-{version}-linux-x86_64.AppImage', ('linux-x86_64', 'linux-x86_64-appimage'), False),
        ('exe', f'kinora_{version}_x64-setup.exe', ('windows-x86_64', 'windows-x86_64-nsis'), False),
    )

    base = f'{GITHUB}kinora-v{version}/'
    platforms = {}

    for _kind, filename, targets, required in specs:
        pkg = directory / filename
        sig = directory / f'{filename}.sig'
        has_pkg = pkg.is_file()
        has_sig = sig.is_file()

        if required and not (has_pkg and has_sig):
            raise GateError(f'missing required signed updater artifact or signature: {filename}')
        if has_pkg != has_sig:
            raise GateError(f'mismatched updater artifact and signature pair: {filename}')
        if not has_pkg:
            continue

        signature = verify_signature(pkg, version)
        url = base + filename
        for target in targets:
            platforms[target] = {'url': url, 'signature': signature}

    if not platforms:
        raise GateError('no signed updater platforms found')

    feed = directory / 'latest.json'
    feed.write_text(json.dumps({'version': version, 'platforms': platforms}, indent=2) + '\n')
    inspect(feed)
    return feed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version')
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    try:
        feed = build_manifest(args.version, args.directory)
    except GateError as error:
        raise SystemExit(f'Publication blocked: {error}') from None
    except (OSError, ValueError, subprocess.SubprocessError):
        raise SystemExit('Publication blocked: unable to generate updater manifest') from None
    print(f'Verified updater signatures and generated {feed}', flush=True)


if __name__ == '__main__':
    main()
