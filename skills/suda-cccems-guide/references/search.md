# 检索、问答、下载与增量更新

涉及写入或网络前先读 `safety.md`。

## 接口与快照

- 以下相对 Pages 基准（末尾已有 `/`）读取：`agent/version.json`（`{schema:1, ref, skill}`），`ref` 必须匹配 `^[0-9a-f]{40}$`；`agent/catalog.json`（`{schema:1, ref, groups:[{path,index,count,size}]}`）与需要的 `agent/<index>`（`index` 须匹配 `^[0-9a-f]{16}\.json$`）。三者 `schema == 1` 且 `ref` 一致，否则重取一次，仍不一致停止，不混用快照。`files[].path` 是相对 `docs` 的完整路径，`oid` 为 `git:<40位hex blob SHA1>` 或 `sha256:<64位hex LFS SHA256>`。
- 用 `ref` 固定 raw/media：`git:` 用 `https://raw.githubusercontent.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/<ref>/docs/<编码path>`；`sha256:` 用 `https://media.githubusercontent.com/media/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/<ref>/docs/<编码path>`（按路径段编码，保留 `/`）。
- 问答先查 `search/search_index.json`，再读对应 `docs/...md` 在 `ref` 下的 raw 核对引用；无依据直说，不编造。仅当 `agent/*` 不可用时用 `downloads.json` 兜底；旧版 `downloads.json` 与旧清单缺 `ref`/校验信息，只用于查找和给链接，不据此自动写入或覆盖。

## 脚本用法（Skill 根目录）

先阅读 `scripts/guide.py` 与 `scripts/transfer.py`，说明命令与影响并获用户同意；Python 3.10+ 标准库。示例默认只预览，核对范围后再加 `--apply`：

```bash
python scripts/guide.py search 物化上 期末 --exclude 考研 --ext pdf --limit 20
python scripts/guide.py docs 选课
python scripts/guide.py download 物化上 期末 --exclude 考研 --ext pdf --dest DIR --max-mib 100
python scripts/guide.py download --path "材化部课程/…/xxx.pdf" --dest DIR
python scripts/guide.py sync --dest DIR --max-mib 100
```

- `DIR` 用用户指定目录；遵守 `--max-mib` 上限，超限收窄条件，不擅自提高。
- `download` 校验 `size`/`oid` 后写入 `DIR` 及 `.suda-cccems.json`；不覆盖本地修改或未登记同名文件，冲突保留并报告。`--path` 必须与索引中的相对 `docs` 路径精确一致。
- `sync` 只核对清单中已下载文件；新增资料用原检索关键词重跑 `search`，与本地 `.suda-cccems.json` 对照后另下；远端移除不自动删本地。无校验信息不自动覆盖。

## 无脚本与异常兜底

- 无脚本时：用 HTTP 工具按上述接口取数，按关键词/排除词/扩展名筛选；下载先写临时文件，校验 `size` 与 oid（`git:` 算 Git blob SHA1，`sha256:` 算 SHA256），通过后原子改名，不覆盖本地改动。只请求固定官方域名，拒绝任意 `url`/`source`、越界路径与白名单外重定向。
- 无工具/无网络/接口失败：说明限制，提供可复制命令、官方链接或邮件模板；接口全失败则停止报告。私密/版权/权限异常不绕过限制，提示走邮件或交用户决定。路径、LFS 指针与异常细则见 `safety.md`。
- 简报：`ref`/是否兜底、命中或下载/跳过项（路径、大小、校验）、本地冲突、待用户决定项。
