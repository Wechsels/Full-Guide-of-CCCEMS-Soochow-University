# 参与贡献

想投稿资料、纠错或提建议？欢迎！

- 投稿 / 纠错（非技术同学首选）：到 [Issues](https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/issues/new/choose) 选择对应表单填写。
- 邮件：[heyurui@alu.suda.edu.cn](mailto:heyurui@alu.suda.edu.cn)（大文件、隐私或版权相关请走邮件）。
- 用 AI 助手投稿（可选，免安装）：复制[投稿提示词](https://wechsels.github.io/Full-Guide-of-CCCEMS-Soochow-University/提交指南/#agent-contribute)给 AI 助手，并给出资料路径或选文件即可。
- 进阶（Pull Request）：先读[提交指南](https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/blob/main/docs/提交指南.md)，再按 PR 模板提交。

命名、授权、隐私与大文件等详细规范见[提交指南](https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/blob/main/docs/提交指南.md)。

## 维护者小节

> 以下供接手的维护者参考；学生投稿入口见上方。

- **自动分流 Issue**：Issue 打开、编辑或重开时，`issue-triage` 工作流会按表单打上「投稿」/「纠错」和「待补充」或「待审核」标签，并更新一条自动回复评论。标「待补充」时等作者直接编辑原帖即可；「待审核」只表示等待人工复核，不代表会自动收录。
- **审核与关闭**：收录前核对来源、授权与隐私（先脱敏，敏感材料走邮件）。带资料的 PR 可在描述中用 `Closes #编号` 关联投稿 Issue，合并后自动关闭。
- **PR 与 main 部署**：PR 触发 `pr-check.yml`（只读权限、不拉 LFS），跑测试、`mkdocs build` 和 `check_site.py`，上传保留 3 天的 `site-preview-<PR号>` artifact，不部署网页；合并到 `main` 后由 `mkdocs.yml` 构建并部署到 GitHub Pages。
- **预览 artifact 与下载源**：从 Actions 下载 `site-preview-*` 并解压，仅在信任来源时进入解压目录运行 `python -m http.server 8000` 测试。下载中心固定指向 `main`，PR 里的新附件在合并前不可用。
- **定期任务**：`link-health.yml` 每周一 03:17 UTC 巡检 Markdown 外部链接，失败时自动创建/复用跟踪 Issue、恢复后关闭（请勿手动关闭）；`dependabot.yml` 每月为 github-actions 与 pip 依赖开 PR。必要时到 Actions 页对 `link-health.yml`、`pr-check.yml`、`mkdocs.yml` 手动触发 `workflow_dispatch`。
- **Agent 索引与附件**：`agent/version.json`、`agent/catalog.json` 与各组索引由 `hooks/downloads.py` 生成，按 `HEAD` 固定；新增或替换附件需先本地 `commit` 再进行严格构建（无需先 push），仅资料变化不用改 Skill。
- **修改 Skill**：改动 `skills/suda-cccems-guide/SKILL.md` 的行为时，同步更新其 `metadata.version`，并检查脚本、提示词是否一致，注意安全复核。
- **课程单一数据源**：课程名称、分类与数量统一维护在 `data/courses.json`；修改后运行 `python scripts/sync_courses.py` 生成 `docs/README.md` 中课程卡片、分类列表、筛选标签和「共 N 门课程」提示（CI 会拒绝手工改首页导致的漂移）。
- **共享质量门禁**：`pr-check.yml`（job 名 `Check & Build`）与 `mkdocs.yml` 部署构建共用 `.github/actions/quality-gate`，两边都会跑 Python 测试、Node 测试、课程检查、严格构建与站点检查；`main` 部署完成后还会自动执行 `scripts/smoke_site.py` 线上冒烟检查。第三方 Actions 均按 SHA 固定，Python 小版本固定见 `.python-version`（3.13.x）。插件与下载方案评估记录见 `docs/开发与维护-插件与下载方案评估.md`。
- **本地检查**（仓库根目录，需 Git 检出，Python 建议 3.13）：

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/sync_courses.py --check
mkdocs build --strict        # 或 mkdocs serve 本地预览
python scripts/check_courses.py
python scripts/check_site.py --site site
node tests/issue-triage.test.js
node tests/download-center.test.js
```

- **合并门槛**：`main` 已开启分支保护：只能通过 PR 合并，`Check & Build` 检查必须通过（且必须由 GitHub Actions 产生），分支需先与 `main` 同步，禁止强推和删除 `main`，管理员同样受限。只有具备写权限的维护者能点合并，fork 提交者不能自行合并。首次贡献者的 PR 需要维护者在 Actions 页面点一次批准才会运行检查。紧急情况可在 Settings → Branches 临时关闭规则，事后请恢复。
- **权限提醒**：自动标签与自动回复不等于自动收录；是否收录仍由维护者人工判断。修改 `.github/`、`scripts/`、`hooks/`、`mkdocs.yml` 的 PR 要重点看，避免检查被削弱；这些检查在合并后部署前还会再跑一遍，失败则不会发布。
