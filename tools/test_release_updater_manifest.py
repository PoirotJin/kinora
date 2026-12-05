import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import generate_updater_manifest
from release_gate import GateError


class UpdaterManifestTests(unittest.TestCase):
    def test_generates_latest_json_for_macos_and_ubuntu(self):
        version = '1.0.6'
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            for name in (
                f'kinora-{version}-macos-universal.app.tar.gz',
                f'kinora-{version}-macos-universal.app.tar.gz.sig',
                f'kinora_{version}_amd64.deb',
                f'kinora_{version}_amd64.deb.sig',
                f'kinora-{version}-linux-x86_64.AppImage',
                f'kinora-{version}-linux-x86_64.AppImage.sig',
            ):
                (dist / name).write_text(f'stub-{name}')

            with mock.patch.object(
                generate_updater_manifest,
                'verify_signature',
                side_effect=lambda path, ver: f'sig-{path.name}-{ver}',
            ) as mocked_verify, mock.patch.object(
                generate_updater_manifest,
                'inspect',
            ) as mocked_inspect:
                feed = generate_updater_manifest.build_manifest(version, dist)

            self.assertEqual(feed, dist / 'latest.json')
            self.assertEqual(mocked_verify.call_count, 3)
            mocked_inspect.assert_called_once_with(feed)

            data = json.loads(feed.read_text())
            self.assertEqual(data['version'], version)
            base = f'https://github.com/PoirotJin/kinora/releases/download/kinora-v{version}/'
            self.assertEqual(
                set(data['platforms'].keys()),
                {'darwin-aarch64', 'darwin-x86_64', 'linux-x86_64-deb', 'linux-x86_64', 'linux-x86_64-appimage'},
            )
            self.assertEqual(
                data['platforms']['darwin-aarch64'],
                {
                    'url': base + f'kinora-{version}-macos-universal.app.tar.gz',
                    'signature': f'sig-kinora-{version}-macos-universal.app.tar.gz-{version}',
                },
            )
            self.assertEqual(
                data['platforms']['darwin-x86_64'],
                data['platforms']['darwin-aarch64'],
            )
            self.assertEqual(
                data['platforms']['linux-x86_64-deb'],
                {
                    'url': base + f'kinora_{version}_amd64.deb',
                    'signature': f'sig-kinora_{version}_amd64.deb-{version}',
                },
            )
            self.assertEqual(
                data['platforms']['linux-x86_64-appimage'],
                {
                    'url': base + f'kinora-{version}-linux-x86_64.AppImage',
                    'signature': f'sig-kinora-{version}-linux-x86_64.AppImage-{version}',
                },
            )

    def test_allows_deb_without_optional_appimage(self):
        version = '1.0.6'
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            for name in (
                f'kinora-{version}-macos-universal.app.tar.gz',
                f'kinora-{version}-macos-universal.app.tar.gz.sig',
                f'kinora_{version}_amd64.deb',
                f'kinora_{version}_amd64.deb.sig',
            ):
                (dist / name).write_text(f'stub-{name}')

            with mock.patch.object(
                generate_updater_manifest,
                'verify_signature',
                side_effect=lambda path, ver: f'sig-{path.name}',
            ), mock.patch.object(generate_updater_manifest, 'inspect'):
                feed = generate_updater_manifest.build_manifest(version, dist)

            data = json.loads(feed.read_text())
            self.assertEqual(
                set(data['platforms'].keys()),
                {'darwin-aarch64', 'darwin-x86_64', 'linux-x86_64-deb'},
            )

    def test_rejects_missing_required_signature_or_mismatched_optional(self):
        version = '1.0.6'
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / f'kinora-{version}-macos-universal.app.tar.gz').write_text('stub')
            (dist / f'kinora_{version}_amd64.deb').write_text('stub')
            (dist / f'kinora_{version}_amd64.deb.sig').write_text('sig')
            with self.assertRaises(GateError):
                generate_updater_manifest.build_manifest(version, dist)

            # Add macOS sig, but add AppImage without its .sig
            (dist / f'kinora-{version}-macos-universal.app.tar.gz.sig').write_text('sig')
            (dist / f'kinora-{version}-linux-x86_64.AppImage').write_text('stub')
            with mock.patch.object(
                generate_updater_manifest,
                'verify_signature',
                return_value='sig',
            ), self.assertRaises(GateError):
                generate_updater_manifest.build_manifest(version, dist)

    def test_rejects_invalid_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(GateError):
                generate_updater_manifest.build_manifest('1.0.6-beta.1', Path(tmp))


if __name__ == '__main__':
    unittest.main()
