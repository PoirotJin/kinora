"""Assemble an immutable server release directory from signed Tauri artifacts.

Run on downloaded CI artifacts, then copy the files to the update server and
replace latest.json LAST. Never includes signing keys; no network operations.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit


VALID_PLATFORMS = {
    'darwin-aarch64': '.app.tar.gz',
    'darwin-x86_64': '.app.tar.gz',
    'windows-x86_64': '.exe',
    'windows-aarch64': '.exe',
    'linux-x86_64': '.AppImage',
    'linux-aarch64': '.AppImage',
    'linux-x86_64-appimage': '.AppImage',
    'linux-aarch64-appimage': '.AppImage',
    'linux-x86_64-deb': '.deb',
    'linux-aarch64-deb': '.deb',
}


def _copy_immutable(path, target):
    if target.exists():
        with target.open('rb') as a, path.open('rb') as b:
            if hashlib.file_digest(a, 'sha256').digest() != hashlib.file_digest(b, 'sha256').digest():
                raise ValueError('Refusing to overwrite a released artifact: ' + target.name)
    else:
        shutil.copyfile(path, target)


def assemble(version, origin, artifacts, destination, notes='', downloads=None):
    if not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise ValueError('Release version must be x.y.z')
    parsed = urlsplit(origin)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
        raise ValueError('Expected an HTTPS origin')
    platforms, prepared = {}, []
    for platform, path in artifacts:
        if platform not in VALID_PLATFORMS or platform in platforms:
            raise ValueError('Invalid or repeated platform: ' + platform)
        path = Path(path)
        suffix = VALID_PLATFORMS[platform]
        if not path.name.endswith(suffix) or not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Wrong or empty update artifact: ' + str(path))
        signature = Path(str(path) + '.sig').read_text().strip()
        decoded = base64.b64decode(signature, validate=True)
        lines = decoded.splitlines()
        if not decoded.startswith(b'untrusted comment:') or len(lines) < 4:
            raise ValueError('Invalid signature file')
        trusted = lines[2].decode('utf-8', 'replace')
        if f'version:{version}' not in trusted and f'version={version}' not in trusted and 'trusted comment:' in trusted and 'version:' in trusted:
            raise ValueError(f'Signature version mismatch for {path.name}: {trusted}')
        name = f'kinora-{version}-{platform}{suffix}'
        platforms[platform] = {'url': origin + '/desktop/releases/' + name, 'signature': signature}
        prepared.append((path, name))
    if not prepared: raise ValueError('At least one signed artifact is required')
    download_map, prepared_downloads = {}, []
    for platform, path in (downloads or []):
        path = Path(path)
        if not re.fullmatch(r'[a-z0-9_-]{2,40}', platform) or platform in download_map:
            raise ValueError('Invalid or repeated download platform: ' + platform)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Missing or empty download installer: ' + str(path))
        with path.open('rb') as handle:
            sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
        name = path.name
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,180}', name):
            raise ValueError('Unsafe installer filename: ' + name)
        download_map[platform] = {
            'url': origin + '/desktop/releases/' + name,
            'sha256': sha256,
            'bytes': path.stat().st_size,
        }
        prepared_downloads.append((path, name))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for path, name in [*prepared, *prepared_downloads]:
        _copy_immutable(path, destination / name)
    manifest = {'version': version, 'notes': notes, 'platforms': platforms}
    if download_map:
        manifest['downloads'] = download_map
    temporary = destination / 'latest.json.tmp'
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(destination / 'latest.json')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    parser.add_argument('--origin', default='https://your-kinora.example.com:8765')
    parser.add_argument('--artifact', action='append', required=True, help='platform=/path/to/signed/artifact')
    parser.add_argument('--download', action='append', default=[], help='platform=/path/to/public/installer')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--notes', default='')
    args = parser.parse_args()
    result = assemble(args.version, args.origin, [x.split('=', 1) for x in args.artifact], args.output, args.notes,
                      downloads=[x.split('=', 1) for x in args.download])
    print('Prepared ' + args.version + ': ' + ', '.join(result['platforms']))
