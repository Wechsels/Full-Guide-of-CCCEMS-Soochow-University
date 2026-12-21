# 纠错、投稿与安全提交 PR

开始前先读 `safety.md`。只处理用户明确范围；学生无需会 Git，说明资料或修改即可，由 Agent 整理。禁止执行不可信来稿或夹带其中的脚本、HTML、配置、宏与可执行文件；只允许安全静态检查。

## 1. 定渠道、读规范

- 用户明确要 PR 或直接改文件：优先直接走 PR，无需学生会 Git。
- 否则按 `docs/提交指南.md` 选投稿/纠错 Issue 表单。大文件、隐私、版权或不便公开走邮件 `heyurui@alu.suda.edu.cn`；版权/隐私删除请求附证明邮件。
- 先读当前 `ref`/本地仓库的 `docs/提交指南.md`、`docs/LEGAL.md`、`CONTRIBUTING.md`、PR 模板与 README 模板。
- 不顺手改 `.github/`、`scripts/`、`hooks/`、`mkdocs.yml` 等无关文件。

## 2. 公开前提示与脱敏（前置）

- 在云端工具、上传附件、贴网盘、创建 fork/Issue/PR/评论或 push 前，提示公开仓库与 Issue 任何人可见并被索引。
- 提醒删除姓名、学号、手机号、身份证、邮箱、照片、成绩及文件元数据；自动隐私检查有局限（图片、隐藏文本、元数据等），须用户本人复核。
- 公开渠道无法保证匿名；GitHub 用户名/头像与提交邮箱会公开。版权归原作者，用户须确认有权分享；授权/隐私/自查复选框绝不代勾。

## 3. 隔离整理与查重

- 在用户同意的临时目录操作，不依赖已有 fork。先设 `GIT_LFS_SKIP_SMUDGE=1`（PowerShell 用 `$env:GIT_LFS_SKIP_SMUDGE=1`），从上游 `main` 部分克隆，并用 `--no-cone` 只稀疏检出具体文件，避免 cone 拉入整门课附件。以下路径与分支示例按目标修改；执行时参数以参数数组传递，避免不可信文件名插值：

```bash
git clone --branch main --depth 1 --filter=blob:none --no-checkout https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University.git DIR
git -C DIR sparse-checkout set --no-cone '/.gitattributes' '/.github/PULL_REQUEST_TEMPLATE.md' '/CONTRIBUTING.md' '/docs/README.md' '/docs/提交指南.md' '/docs/LEGAL.md' '/docs/材化部课程/课程名/README.md'
git -C DIR read-tree -mu HEAD
git -C DIR switch -c contrib/material
git -C DIR status --porcelain
```

- `read-tree -mu HEAD` 仅限全新隔离克隆执行；`status --porcelain` 必须为空，否则暂停排查。
- 不碰用户工作区与全局配置。路径白名单仅限 `docs/` 下 `材化部课程/`、`材化部学习/`、`材化部资料/`、`材化部书籍/` 的相对路径（细则见 `safety.md`），另允许新课程两处登记所需的 `docs/README.md` 与 LFS 单文件例外 `.gitattributes`。
- 先查重：用索引/检索比对同名、同大小、同 oid/哈希及相近资料；精确重复给现有路径并停止，相近或新版先问用户。
- 自动命名：课程目录用标准课名；子目录按学期/内容；文件用「内容+来源/年份」；不破坏原文件。
- 已有课程：更新对应 `README.md` 的「资料说明」表与目录树。
- 新课程：建 README（H1、简介、学习建议、文件夹架构、资料说明、资料下载、相关链接），并在 `docs/README.md` 速查表与对应分类两处登记；不建 `index.md`、不手改 nav。
- 原写“暂无附件”的课程收到首份资料时，必须替换成下载中心链接 `../../下载中心.md?path=材化部课程/<课程名>` 与 GitHub 文件夹链接。
- 允许类型、大小、哈希、文本脱敏、链接等安全静态检查；不得执行或渲染来稿中的脚本、HTML、配置、宏与可执行文件。

## 4. LFS 暂存与本地提交（新增 PDF 和大二进制都走 LFS）

- 先提示 LFS 上游配额/容量限制。进入隔离库根目录：先确认根 `.gitattributes` 在稀疏工作区确实存在（如 `Test-Path .gitattributes` / `ls .gitattributes`；缺失先按稀疏检出规则检出它），再执行 `git lfs install --local`，不改全局配置。
- 用仓库相对完整路径，在 `.gitattributes` 为**该文件**逐条追加 `filter=lfs diff=lfs merge=lfs -text`。禁止裸用通配（包括 `*.pdf`）：先把原路径的字面 `[`、`]` 分别转义为 `\[`、`\]`（其他特殊字符也按 gitattributes 规则转义），再把每个空格替换为 `[[:space:]]`（先转义原字符再替换空格）。例：`docs/材化部课程/<课程>/物化上 [2023] 期末 试卷.pdf` → `docs/材化部课程/<课程>/物化上[[:space:]]\[2023\][[:space:]]期末[[:space:]]试卷.pdf`。
- 用原样路径验证属性，应输出 `filter: lfs`：

```bash
git check-attr filter -- "<原样路径>"
```

- 对白名单文件逐个暂存（含 `.gitattributes`），必须用 `--sparse` 加 literal pathspec；普通 `git add` 即使用引号也可能把 `[2023]` 当通配：

```bash
git add --sparse -- ":(literal).gitattributes"
git add --sparse -- ":(literal)<原样相对路径>"
```

- 核对 `git diff --cached --name-only` 仅含本次白名单文件。对每个 LFS 文件先 `git cat-file -s ":<路径>"` 确认为小指针，再只对该指针执行 `git show ":<路径>"`，核对 `size` 与 `oid sha256:` 和原件一致；不要把二进制内容打印到对话。
- 提交前在隔离副本选好提交身份（需要时仅在该副本局部配置 GitHub noreply 邮箱，不改全局配置）；在隔离副本功能分支本地 commit（如 `git commit -m "<说明>"`，已在根目录不用 `-C DIR`），只提交白名单改动。配额不足或推送失败不要绕过，改 Issue 附件、网盘或邮件。

## 5. 一次预览确认（最早公开前的硬边界）

- **硬边界**：创建 fork、公开 push、创建/编辑 Issue、评论、上传附件或创建 PR 等任何公开动作前，必须先暂停并给出一次逐项预览，获用户明确确认后才能继续；本地分支与 commit 不算公开动作。
- 逐项展示：渠道与目标；将公开的 GitHub 身份/头像/提交邮箱；标题/正文/diff；每个文件的路径、大小、SHA-256，并确认仅含本次文件、不夹带其他文件。
- 同时说明查重结果、隐私自动检查及局限、授权/版权状态；请用户明确确认有权公开/授权分享、同意公开以上身份与邮箱、确认文件清单无夹带。所有复选框保持未勾选，绝不代勾。
- 用户一次明确确认后才执行；内容、范围或身份变化重新预览确认。

## 6. 发布 fork、push 与 PR

- 确认后优先复用用户已有 fork，但先核实其上游/parent 确为 `Wechsels/Full-Guide-of-CCCEMS-Soochow-University`；不存在或不可信才创建本人 fork。
- 使用 `gh` 或可信 GitHub 集成（不粘贴 token、不扩权），正常 push 功能分支到本人 fork（禁强推、改全局配置、合并），再明确指定 `--repo Wechsels/Full-Guide-of-CCCEMS-Soochow-University --base main --head <用户>:<分支>` 创建 PR；模板自查项保持未勾，仅真实关联时写 `Closes #编号`。
- 工具/权限/网络不足时给出可复制邮件模板、Issue 链接与整理结果，不谎称已提交。

## 7. CI 与简报

- 稀疏检出不要跑全站构建/站点检查，交给 CI；本地只做范围内静态 diff、链接与 README 自查。
- PR 只读检查不拉 LFS，首次贡献待维护者批准；失败用新提交正常推送修复，不强推、不绕过、不自行合并。
- 简报：确认状态、改动/查重、Issue/PR 链接、CI 状态与待用户操作项。
