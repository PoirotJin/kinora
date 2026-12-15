# 安装与更新

从 [Latest Release](https://github.com/PoirotJin/kinora/releases/latest)（或 [全部版本](https://github.com/PoirotJin/kinora/releases)）下载对应安装包，先与**同一发行版**的 `SHA256SUMS.txt` 核对校验值。

## 最新安装包（Kinora 1.0.8 / Latest）

- **macOS**：从 [Latest Release](https://github.com/PoirotJin/kinora/releases/latest) 下载 Universal DMG（如 `kinora_1.0.8_universal.dmg`），先对照同一发行版的 `SHA256SUMS.txt` 校验 SHA-256，再打开 DMG 将 Kinora 拖入 `Applications`。支持 macOS 11+ 的 Apple silicon 与 Intel Mac。
  - 当前安装包为 ad-hoc 签名、尚未经过 Apple 公证（notarized）。从 **macOS 15 Sequoia** 起，Apple 已移除未公证应用通过「右键 / Control + 点击 → 打开」直接打开的路径。
  - 首次打开若**仅提示「无法验证开发者」**，请在确认来源且 `SHA256SUMS.txt` 校验一致后，按 [Apple 官方首次打开指引](https://support.apple.com/en-us/102445) 操作（尝试打开后关闭弹窗，前往「系统设置 → 隐私与安全性 → 安全性」，点击「仍要打开 / Open Anyway」并验证确认）。
  - **若系统提示应用已损坏或检测到恶意软件，请不要继续打开**，也不要关闭系统安全机制，请重新核对来源与 `SHA256SUMS.txt`。
- **Ubuntu**：从同一 Release 下载 DEB 安装包并核对 `SHA256SUMS.txt`，在下载目录执行 `sudo apt install ./kinora_1.0.8_amd64.deb`（Ubuntu 22.04+ x86_64）。

校验命令（以 `1.0.8` 为例）：

```bash
# macOS
shasum -a 256 kinora_1.0.8_universal.dmg
# Linux
sha256sum kinora_1.0.8_amd64.deb
```

预发布版独立于稳定版更新通道（`latest.json`）；如需升级测试版，请直接从对应 Release 下载新安装包覆盖安装。

## 历史安装包（0.7.0）

- **macOS**：先与同一 Release 的 `SHA256SUMS.txt` 校验，再打开 DMG 将 Kinora 拖入 `Applications`。当前为 ad-hoc 签名、尚未公证；首次打开若仅提示「无法验证开发者」，确认来源后按 [Apple 官方首次打开指引](https://support.apple.com/en-us/102445) 在「系统设置 → 隐私与安全性」中选择「仍要打开」（macOS 15 Sequoia 起不再支持通过右键「打开」绕过）。若提示损坏、恶意软件或完整性异常，不要继续打开，也不要关闭系统安全机制。
- **Windows**：运行 `kinora_0.7.0_x64-setup.exe` 安装向导。当前没有 Windows 代码签名，可能出现 SmartScreen；仅在确认来源及校验值后选择继续。
- **Linux**：在下载目录执行 `sudo apt install ./kinora_0.7.0_amd64.deb`，由包管理器安装依赖。

校验命令（稳定版 0.7.0）：

```bash
# macOS
shasum -a 256 kinora_0.7.0_universal.dmg
# Linux
sha256sum kinora_0.7.0_amd64.deb
```

```powershell
# Windows PowerShell
Get-FileHash .\kinora_0.7.0_x64-setup.exe -Algorithm SHA256
```

## 连接、账号与 Gadget 接入

安装后填入团队 Kinora 服务器地址，再用该实例的账号登录。客户端不附带服务器账号、模型或本地 GPU 推理环境。使用自托管服务器时，功能以该服务器实际配置为准。

- **账号入口**：点击“申请账号”或“找回密码”会自动打开系统默认浏览器访问服务端的 `/account` 页面。申请页提供提交申请与进度查询；管理员审批通过后，使用申请时设置的用户名和密码登录。
- **应用内更新**：稳定版可在“设置 → 检查更新”查看签名更新。其他自托管实例需由各自管理员配置更新服务。
- **Gadget 接入**：普通用户登录客户端并进入主导航「Gadget 接入」，即可下载随服务端提供的 Gadget 包、创建个人 API Key 并生成本机配置文件，无需登录管理员网页。密钥默认只读，按需勾选生成或重定向权限。
