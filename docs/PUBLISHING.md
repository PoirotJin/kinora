# 发布 Kinora

## 源码与仓库边界

- **所有完整源码（含桌面客户端源码与私有业务配置）统一在私有仓库 `PoirotJin/MotionFarm` 中管理。**
- 公开仓库 `PoirotJin/kinora` 仅保留**脱敏后的服务端源码**（含 `web/` 与 `gadget/`）、发布校验工具（`tools/`）与文档，不包含 `desktop/` 目录。
- 桌面客户端仅在私有仓库 `PoirotJin/MotionFarm` 中通过 `.github/workflows/build-kinora-public-desktop.yml` 编译生成 macOS Universal (`.dmg`) 与 Ubuntu x86_64 (`.deb`) 预编译安装包。

## 正式版发布流程（`publish-release.yml`）

1. 在私有仓库 `PoirotJin/MotionFarm` 的发布分支（如 `release/kinora-v1.0.3`）更新版本并运行 **Build public Kinora desktop packages (macOS & Ubuntu)**，下载产出的 `kinora_<version>_universal.dmg` 与 `kinora_<version>_amd64.deb`。
2. 在公开仓库 `PoirotJin/kinora` 创建一个私有草稿 Release（标签 `kinora-staging-<version>`），上传预编译的 `kinora_<version>_universal.dmg`、`kinora_<version>_amd64.deb` 以及可选的 `kinora_retarget_accel-*.whl`，记下草稿 Release ID。
3. 将脱敏后的服务端源码更新推送到 `PoirotJin/kinora` 的 `main` 分支（确保不含 `desktop/`），再运行 Actions 工作流 **Publish Kinora release (sanitized server + prebuilt macOS & Ubuntu desktop)**（`publish-release.yml`），填入 `staging_draft_id`。
4. 工作流会自动确认仓库与源码包中不含 `desktop/`，通过 `tools/package_server.py` 打包脱敏 `kinora-server-<version>.zip`，使用 `tools/release_gate.py` 扫描全部服务端源码与桌面安装包（检查受保护 IP、明文凭据及二进制内嵌资源），通过受保护环境 `kinora-release-signing` 签署 `KINORA-RELEASE-GATE.json` / `.sig`，复核附件 SHA-256 后公开不可变 Release。
5. 发布成功后删除临时私有草稿 `kinora-staging-<version>`，并同步更新 `README.md` 与 `gh-pages` 下载链接。

## macOS / Ubuntu / Server 单项 Beta

macOS、Ubuntu 与 Server 单平台测试版分别使用 `Publish macOS beta`、`Publish Ubuntu beta` 与 `Publish server beta`，从 `main` 运行，同样通过私有 staging 草稿和门禁签名发布，不暴露客户端源码。

## 历史三平台更新发布流程（`publish-desktop.yml`）

1. 在 MotionFarm 的 `codex/kinora-cubic-090` 分支更新桌面版本。Desktop installers 会构建三平台安装包，沿用现有 Tauri 更新密钥签名，并对 Windows 和 Linux 执行安装及升级验证。成功后下载 `kinora-public-candidate-<version>` 的原始 Actions ZIP，保留工作流摘要中的 SHA-256。
2. 在公开 Kinora 仓库的 Actions 中，从 `main` 运行 **Publish desktop release**。指定新版本、原始候选 ZIP 的 SHA-256，以及它的 HTTPS 下载地址。也可配置仅对私有 MotionFarm 有 Actions 读取权限的 `KINORA_BUILD_READ_TOKEN`，用摘要中的 Actions artifact ID 直接读取。填写新的服务端或 Gadget 源码 ZIP 地址，或从指定的公开版本沿用。
3. 工作流会解包检查源码及其中的嵌套压缩包（含 Zstandard）、各平台安装包、更新包和程序内压缩的界面资源。发现受保护 IP、Qwen/Gadget 明文凭据模式、无法读出的安装包或不匹配的更新签名会使任务失败。两个 IP 从当前已配置的 Actions Secret `KINORA_BLOCKED_IPS` 读取，缺少配置也会阻止发布。失败日志不会打印匹配项。勾选 `verify_only` 可以试跑同一套检查而不发布。
4. Ubuntu 24.04 会分别用当前公开稳定版的 `.deb` 与 AppImage 启动客户端，各填入一次本地测试服务器地址，再在 App 界面依次检查更新、下载签名候选包并重启安装。测试从仅在验收机可访问的 HTTPS 更新源取得正式候选的原始清单和文件，核对重启版本、已安装文件和原配置，并确认客户端主动连回原地址。两项任意失败都会阻止发布。若验收期间公开稳定版本发生变化，发布会停止并要求重新验收。
5. 检查通过后，发布任务会先上传到草稿，按 GitHub 返回的附件名称、大小和 SHA-256 复核整套文件，再公开 Release。仓库必须启用不可变发布。GitHub 提供同批签名文件和 `latest.json`。桌面客户端在首次使用时要求用户填写服务地址，已保存的地址继续使用。

在维护者的本机环境为 `KINORA_BLOCKED_IPS` 提供两个逗号分隔的地址后，通过 `python3 tools/package_server.py <prepared-source> <output.zip>` 调用同一个检查器。新源码 ZIP 也会在公开发布时独立复查。

## GitHub Releases 页面

正式发布从上述 Actions 入口执行。GitHub 的不可变发布会锁定今后公开的附件与标签。现有旧版不受此设置追溯保护，仓库所有者仍具备手动发布草稿的权限。修复已锁定附件时，用更高版本重新走发布流程。

### 公开后的自动核对

正式工作流会为通过门禁的附件生成签名记录，包含 Release ID、标签、目标提交和每个附件的大小及 SHA-256。记录私钥只在 `main` 的发布签名环境可用。此前核查过的七个版本使用仓库里的固定基线。

新 Release 公开或收到编辑事件时触发核对。正式发布工作流完成、巡检代码更新后也会触发。定时巡检每五分钟调度一次，覆盖单独上传附件或事件延迟的情况。检查还会清除含受保护 IP 或明文密钥的 Release 标题与说明，并通知维护者。旧版出现额外或被替换的附件时仅撤下异常附件。没有可信记录的 Release 会被撤下。不可变版无法单独撤下异常附件，因此会撤下整版。缺少已核准的附件时会提醒维护者。GitHub 可能延迟定时运行，这项核对在公开后执行。

发现异常时，流程通过 GitHub Issue 指派并通知仓库所有者。Issue 仅记录 Release ID、文件数量和执行记录链接。可在 Actions 中手动选择 `dry_run` 运行只读核对。
