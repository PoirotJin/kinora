<div align="center">

# Kinora

**Turn motion ideas into robot motions you can review, edit, and export.**

Motion generation · Motion library · Robot retargeting · Motion refinement · Agent tools

[Download](#downloads) · [Deploy a server](docs/SERVER.md) · [Use Gadget](docs/GADGET.md) · [All releases](https://github.com/PoirotJin/kinora/releases)

**English** · [简体中文](#简体中文)

</div>

---

Kinora brings motion generation, search, preview, retargeting, and refinement into one workspace. This repository distributes Kinora's **sanitized open-source self-hosted server** (including the web review interface and Gadget CLI/MCP tools) alongside **prebuilt macOS and Ubuntu desktop client installers**. The desktop client source code is maintained privately and is not part of this repository.

## Downloads

**Kinora `1.0.5` (macOS & Ubuntu):** After installation, connect to your Kinora server and sign in. The server handles generation and retargeting.

| Download | Version | Compatibility |
| --- | --- | --- |
| [macOS installer (DMG)](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora_1.0.5_universal.dmg) | 1.0.5 | Universal, Apple silicon and Intel (macOS 11+) |
| [Ubuntu installer (DEB)](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora_1.0.5_amd64.deb) | 1.0.5 | Ubuntu 22.04+ x86_64 |
| [Server source (ZIP, includes Gadget)](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora-server-1.0.5.zip) | 1.0.5 | Sanitized server and compute queue, with Gadget 0.9.2 |
| [Accelerated G1 Retargeting Wheel (macOS)](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora_retarget_accel-2.0.1-cp313-cp313-macosx_11_0_arm64.whl) | 2.0.1 | Optional prebuilt runtime, macOS arm64 Python 3.13 (Ubuntu x86_64 automatically uses the built-in standard offline kinematic solver; hardened `2.0.1` Linux wheel pending Ubuntu build) |

[Release checksums (SHA-256)](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/SHA256SUMS.txt) · [Installation and updates](docs/INSTALL.md) · [Versions and compatibility](docs/VERSIONS.md)

## Get started

### Use the desktop client

1. Download and install the prebuilt `.dmg` (macOS) or `.deb` (Ubuntu) package from [Releases](https://github.com/PoirotJin/kinora/releases/latest).
2. Enter your team's Kinora server address and sign in with your account.
3. Search and preview motions in the library, then generate, edit, splice, retarget, or refine motions using the features enabled on your server.

### Run your own server

Clone this repository (or download `kinora-server-1.0.5.zip`) and follow the [server quickstart](docs/SERVER.md) and [self-hosting guide](docs/SELF_HOSTING.md).

The `1.0.5` sanitized server includes built-in **Unitree G1 (23 DoF)** retargeting (with optional prebuilt accelerated runtime and automatic fallback to the standard offline kinematic solver), custom URDF/MJCF robot import, Kimodo generation for 1–120 second motions, local motion repair, two-clip splicing, scene and multi-actor composition, video-to-motion isolation, NPZ/BVH export, mesh-based editing, dynamics validation, and Gadget `0.9.2` (with batch retargeting, SSE/webhook events, leading T-pose trimming, and 600 req/min rate limiting).

### Connect an agent through Gadget

Configure your server URL and Kinora API key to run Gadget via CLI or as a local MCP subprocess:

```bash
export MOTIONFARM_URL="https://your-kinora.example.com"
export MOTIONFARM_API_KEY_FILE="$HOME/.config/kinora/api-key.txt"
python3 motionfarm-gadget/motionfarm.py info
```

See the [Gadget quickstart](docs/GADGET.md) for full setup instructions.

## License

Kinora's sanitized self-hosted server, web review interface, and Gadget code in this repository are licensed under the [Apache License 2.0](LICENSE). The desktop client is closed-source and distributed exclusively as prebuilt macOS and Ubuntu packages. Third-party components retain their own licenses, including Apache-2.0 for holosoma, MIT for three.js, and SIL OFL 1.1 for EB Garamond. See [NOTICE](NOTICE) for attribution. Separately downloaded models, robot assets, and external services are subject to their respective terms.

Validate motions with the intended robot, controller, and operating environment before hardware use. Automated geometry and dynamics checks do not certify hardware safety.

---

# 简体中文

**将动作创意转化为可审阅、可编辑、可导出的机器人动作。**

动作生成 · 动作库 · 机器人重定向 · 动作精修 · 智能体工具

[下载](#下载) · [部署服务端](docs/SERVER.md) · [使用 Gadget](docs/GADGET.md) · [全部版本](https://github.com/PoirotJin/kinora/releases) · [English](#kinora)

Kinora 将动作生成、检索、预览、重定向与精修整合在同一个工作台中。本仓库发布 Kinora 的**脱敏开源自托管服务端**（包含 Web 审核界面与 Gadget CLI/MCP 工具），并提供**预编译的 macOS 与 Ubuntu 桌面客户端安装包**。桌面客户端源代码为私有维护，不包含在本仓库中。

## 下载

**Kinora `1.0.5`（macOS 与 Ubuntu）：** 安装后连接到你的 Kinora 服务端并登录即可使用，生成与重定向均由服务端完成。

| 下载 | 版本 | 兼容性 |
| --- | --- | --- |
| [macOS 安装包（DMG）](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora_1.0.5_universal.dmg) | 1.0.5 | 通用版，支持 Apple 芯片与 Intel（macOS 11+） |
| [Ubuntu 安装包（DEB）](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora_1.0.5_amd64.deb) | 1.0.5 | Ubuntu 22.04+ x86_64 |
| [服务端源码（ZIP，含 Gadget）](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora-server-1.0.5.zip) | 1.0.5 | 脱敏服务端与计算队列，附带 Gadget 0.9.2 |
| [G1 加速重定向 Wheel（macOS）](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/kinora_retarget_accel-2.0.1-cp313-cp313-macosx_11_0_arm64.whl) | 2.0.1 | 可选预编译运行时，macOS arm64 Python 3.13（Ubuntu x86_64 会自动使用内置的标准离线运动学求解器；加固后的 `2.0.1` Linux wheel 待 Ubuntu 构建完成后发布） |

[发布校验值（SHA-256）](https://github.com/PoirotJin/kinora/releases/download/kinora-v1.0.5/SHA256SUMS.txt) · [安装与更新](docs/INSTALL.md) · [版本与兼容性](docs/VERSIONS.md)

## 快速开始

### 使用桌面客户端

1. 从 [Releases](https://github.com/PoirotJin/kinora/releases/latest) 下载并安装预编译的 `.dmg`（macOS）或 `.deb`（Ubuntu）安装包。
2. 填写团队的 Kinora 服务端地址，并使用你的账号登录。
3. 在动作库中检索和预览动作，然后根据服务端已开启的功能进行生成、编辑、拼接、重定向或精修。

### 部署自己的服务端

克隆本仓库（或下载 `kinora-server-1.0.5.zip`），然后按照[服务端快速上手](docs/SERVER.md)与[自托管指南](docs/SELF_HOSTING.md)进行部署。

`1.0.5` 脱敏服务端内置 **Unitree G1（23 自由度）** 重定向（可选预编译加速运行时，并可自动回退到标准离线运动学求解器），支持自定义 URDF/MJCF 机器人导入、1–120 秒的 Kimodo 动作生成、局部动作修复、双片段拼接、场景与多角色合成、视频转动作分离、NPZ/BVH 导出、基于网格的编辑、动力学校验，以及 Gadget `0.9.2`（支持批量重定向、SSE/Webhook 事件推送、前导 T-pose 裁切与 600 req/min 限流）。

### 通过 Gadget 接入智能体

配置服务端地址与 Kinora API Key 后，即可通过 CLI 运行 Gadget，或将其作为本地 MCP 子进程运行：

```bash
export MOTIONFARM_URL="https://your-kinora.example.com"
export MOTIONFARM_API_KEY_FILE="$HOME/.config/kinora/api-key.txt"
python3 motionfarm-gadget/motionfarm.py info
```

完整配置步骤请参阅 [Gadget 快速上手](docs/GADGET.md)。

## 许可证

本仓库中 Kinora 的脱敏自托管服务端、Web 审核界面与 Gadget 代码采用 [Apache License 2.0](LICENSE) 授权。桌面客户端为闭源软件，仅以预编译的 macOS 与 Ubuntu 安装包形式分发。第三方组件保留各自的许可证，包括 holosoma 的 Apache-2.0、three.js 的 MIT 以及 EB Garamond 的 SIL OFL 1.1，署名信息见 [NOTICE](NOTICE)。单独下载的模型、机器人资产与外部服务受其各自条款约束。

在用于实体硬件之前，请务必结合目标机器人、控制器与运行环境对动作进行验证。自动化的几何与动力学检查不构成硬件安全认证。
