---
hide:
  - navigation
  - toc
---

<img class="home-logo" src="lib/Picture/README/苏大材化官网logo.png" alt="苏州大学材化部官网logo">

# 苏州大学材料与化学化工学部完全指南 {: .home-title }

> 养天地正气，法古今完人。

## 快速开始

<div class="home-actions">
  <div class="home-search">
    <input class="course-search home-search__input" id="home-course-search" type="search" placeholder="找课：输入课程名，如「物理化学」…" aria-label="输入课程名查找课程" autocomplete="off">
    <div class="home-results" id="home-search-results" hidden aria-live="polite"></div>
  </div>
  <a class="home-cta home-cta--primary" href="下载中心.md">下载中心</a>
  <a class="home-cta" href="提交指南.md">提交指南</a>
</div>

<p class="home-hint" id="home-search-hint"><!-- COURSES:COUNT:start -->
共 63 门课程
<!-- COURSES:COUNT:end -->，输入课名即时筛选；也可以 <a href="#课程速查表">按类别看课程速查表</a>，或直接去 <a href="#苏大材化学习时光">学习时光</a> · <a href="#苏大材化资料">事务资料</a> · <a href="#苏大材化书籍推荐">书籍推荐</a>。</p>

!!! tip "Agent Skill（免安装）：让 AI 助手帮你找资料、下载、问答与投稿"
    复制给你的 AI 助手：[查资料与下载](下载中心.md#agent-download) · [投稿](提交指南.md#agent-contribute) · [安装与更新 Skill](提交指南.md#agent-install)

这是一篇苏州大学材化部的本科学习指南，也是对自己大学三年学习生涯的一个纪念。

本指南由苏大材化 22 级学长编写并维护，可以帮助学弟学妹快速了解材化部、高效完成材化部本科专业的学习。如有补充与建议，欢迎到 [GitHub Discussions](https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/discussions) 留言、按 [提交指南](提交指南.md) 投稿，或邮件 [heyurui@alu.suda.edu.cn](mailto:heyurui@alu.suda.edu.cn)。

---

## 目录

<div class="home-toc" markdown>

- [如何使用本指南](#如何使用本指南)
- [苏大材化课程](#苏大材化课程)
- [课程速查表](#课程速查表)
- [专业必修](#专业必修)
- [专业选修](#专业选修)
- [跨专业选修](#跨专业选修)
- [通识选修](#通识选修)
- [公共基础](#公共基础)
- [大类基础](#大类基础)
- [苏大材化资料](#苏大材化资料)
- [苏大材化书籍推荐](#苏大材化书籍推荐)
- [苏大材化学习时光](#苏大材化学习时光)
- [友情感谢](#友情感谢)
- [声明](#声明)

</div>

---

## 如何使用本指南

??? tip "展开：按你的情况快速定位（你是… → 建议先看）"
    | 你是… | 建议先看 |
    | :--- | :--- |
    | 刚入学的萌新 | [材化部基本常识](材化部学习/大一上学期/材化部基本常识.md) → [学习时光 · 大一上](#大一上学期) |
    | 想找某门课的资料 | [课程速查表](#课程速查表)（按类别筛选或输入课名） |
    | 想了解某门课怎么学 | 进入对应课程页面，授课老师评价、复习方法、参考书等学习建议都在里面 |
    | 想推免 / 转专业 / 选课 | [苏大材化资料](#苏大材化资料) |
    | 想找课外书 | [苏大材化书籍推荐](#苏大材化书籍推荐) |

!!! info "阅读约定"
    每门课程的学习建议（授课老师评价、复习方法、参考书等）统一写在**该课程页面**（仓库中对应课程文件夹下的 `README.md`）里，同时介绍资料构成与目录树。学位论文模板见 [毕业设计](材化部课程/毕业设计)。

---

## 最近更新

<!-- RECENTLY_UPDATED_DOCS -->

### 更新日志

- **2026-12-21　Agent Skill 与 AI 助手投稿**
    - 新增免安装 Agent Skill 提示词：复制给 AI 助手即可查资料、下载、问答和检查更新，确认后还可协助投稿。
    - 投稿与下载提示词已附隐私、Git 身份和文件安全提醒，可在[提交指南](提交指南.md#agent-install)选用 `gh skill` 安装与更新。

- **2026-12-21　下载中心、提交指南与自动化上线**
    - 新增[下载中心](下载中心.md)：可按分类或文件夹筛选、搜索、多选，并在浏览器本地打包成 ZIP（保留原始中文目录结构），不必再逐个文件下载或整库克隆。
    - 新增[提交指南](提交指南.md)：提供投稿表单、纠错表单、邮件、Pull Request 与 GitHub Discussions 入口，附命名规范、授权与隐私要求。
    - 统一全部课程 / 书籍 / 资料页 README 结构，课程页与资料页可直接进入下载中心对应目录；补齐校徽素材与推免通知文件的下载入口。
    - 站点改为苏大酒红主题，重做导航与首页：输入课程名即时显示匹配课程，课程页新增“下载本课资料 / 补充资料”快捷入口，适配手机与深浅色模式。
    - 修复多处站内链接失效与编辑按钮指向错误文件的问题；站点发布体积由约 870 MiB 降至约 12 MiB。
    - 新增 GitHub Actions 自动化：Issue 自动分流与缺项提醒、PR 检查与预览、合并后自动部署、外链巡检、Dependabot 依赖更新；`main` 分支已开启保护，检查通过才能合并。

- **2026-07-09　站点插件与全站排版优化**
    - 新增 `mkdocs-document-dates` 插件：自动在各页面标注文档创建/更新日期，并在本页"最近更新"区块按更新时间列出文档卡片。
    - 新增 `mkdocs-minify-plugin` 插件：构建时压缩 HTML 体积。
    - 修复 `<details>` 折叠块内表格不渲染的问题（首页书籍推荐表、毕业设计 LaTeX 平台对比表、推免去向年级统计表）。
    - 统一全站课程/书籍/资料页 README 排版：资料说明统一为表格、表头规范化、关键结论（水课/雷课/挂科/必背）加提示框、长段落拆分小标题。

---

## 苏大材化课程

本节含苏州大学材料与化学化工学部从大一到大四各类课程的学习资料，包括编者自己的试卷及复习笔记，以及材化部历代学长学姐流传下来的课程资料。课程按培养方案分为六大类。

### 课程速查表

> 下表汇总全部课程，可按**类别筛选**或**输入课名**快速定位（亦可 Ctrl+F）。各课程的详细资料与学习建议见对应文件夹。

<div class="course-filter" id="course-filter" hidden>
  <div class="course-filter__chips" role="group" aria-label="按课程类别筛选">
  <!-- COURSES:CHIPS:start -->
<button type="button" class="course-chip is-active" data-filter="all" aria-pressed="true">全部</button>
<button type="button" class="course-chip" data-filter="大类基础" aria-pressed="false">大类基础</button>
<button type="button" class="course-chip" data-filter="公共基础" aria-pressed="false">公共基础</button>
<button type="button" class="course-chip" data-filter="专业必修" aria-pressed="false">专业必修</button>
<button type="button" class="course-chip" data-filter="专业选修" aria-pressed="false">专业选修</button>
<button type="button" class="course-chip" data-filter="跨专业选修" aria-pressed="false">跨专业选修</button>
<button type="button" class="course-chip" data-filter="通识选修" aria-pressed="false">通识选修</button>
<!-- COURSES:CHIPS:end -->
  </div>
  <input class="course-search" type="search" placeholder="输入课程名，如「物理化学」…" aria-label="按课程名搜索">
  <span class="course-filter__count" aria-live="polite"></span>
</div>

<ul class="course-grid" id="course-list">
<!-- COURSES:CARDS:start -->
<!-- 大类基础 -->
<li class="course-card" data-category="大类基础" data-name="无机化学"><a class="course-card__link" href="材化部课程/无机化学"><span class="course-card__name">无机化学</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="无机化学（二）"><a class="course-card__link" href="材化部课程/无机化学（二）"><span class="course-card__name">无机化学（二）</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="无机化学实验"><a class="course-card__link" href="材化部课程/无机化学实验"><span class="course-card__name">无机化学实验</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="有机化学"><a class="course-card__link" href="材化部课程/有机化学"><span class="course-card__name">有机化学</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="有机化学（二）"><a class="course-card__link" href="材化部课程/有机化学（二）"><span class="course-card__name">有机化学（二）</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="有机化学实验"><a class="course-card__link" href="材化部课程/有机化学实验"><span class="course-card__name">有机化学实验</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="有机化学实验（二）"><a class="course-card__link" href="材化部课程/有机化学实验（二）"><span class="course-card__name">有机化学实验（二）</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="分析化学"><a class="course-card__link" href="材化部课程/分析化学"><span class="course-card__name">分析化学</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="分析化学实验"><a class="course-card__link" href="材化部课程/分析化学实验"><span class="course-card__name">分析化学实验</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="物理化学"><a class="course-card__link" href="材化部课程/物理化学"><span class="course-card__name">物理化学</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="工程力学"><a class="course-card__link" href="材化部课程/工程力学"><span class="course-card__name">工程力学</span><span class="course-card__cat">大类基础</span></a></li>
<li class="course-card" data-category="大类基础" data-name="物理化学实验"><a class="course-card__link" href="材化部课程/物理化学实验"><span class="course-card__name">物理化学实验</span><span class="course-card__cat">大类基础</span></a></li>

<!-- 公共基础 -->
<li class="course-card" data-category="公共基础" data-name="高等数学"><a class="course-card__link" href="材化部课程/高等数学"><span class="course-card__name">高等数学</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="普通物理"><a class="course-card__link" href="材化部课程/普通物理"><span class="course-card__name">普通物理</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="普通物理实验"><a class="course-card__link" href="材化部课程/普通物理实验"><span class="course-card__name">普通物理实验</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="大学英语"><a class="course-card__link" href="材化部课程/大学英语"><span class="course-card__name">大学英语</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="程序设计及应用（Python）"><a class="course-card__link" href="材化部课程/程序设计及应用（Python）"><span class="course-card__name">程序设计及应用（Python）</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="计算机信息技术（计算思维）"><a class="course-card__link" href="材化部课程/计算机信息技术（计算思维）"><span class="course-card__name">计算机信息技术（计算思维）</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="军事技能"><a class="course-card__link" href="材化部课程/军事技能"><span class="course-card__name">军事技能</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="军事理论"><a class="course-card__link" href="材化部课程/军事理论"><span class="course-card__name">军事理论</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="公共体育"><a class="course-card__link" href="材化部课程/公共体育"><span class="course-card__name">公共体育</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="健康标准测试"><a class="course-card__link" href="材化部课程/健康标准测试"><span class="course-card__name">健康标准测试</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="思想道德与法治"><a class="course-card__link" href="材化部课程/思想道德与法治"><span class="course-card__name">思想道德与法治</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="中国近现代史纲要"><a class="course-card__link" href="材化部课程/中国近现代史纲要"><span class="course-card__name">中国近现代史纲要</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="马克思主义基本原理"><a class="course-card__link" href="材化部课程/马克思主义基本原理"><span class="course-card__name">马克思主义基本原理</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="习近平新时代中国特色社会主义思想概论"><a class="course-card__link" href="材化部课程/习近平新时代中国特色社会主义思想概论"><span class="course-card__name">习近平新时代中国特色社会主义思想概论</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="改革开放史"><a class="course-card__link" href="材化部课程/改革开放史"><span class="course-card__name">改革开放史</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="形势与政策"><a class="course-card__link" href="材化部课程/形势与政策"><span class="course-card__name">形势与政策</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="思想政治理论课实践"><a class="course-card__link" href="材化部课程/思想政治理论课实践"><span class="course-card__name">思想政治理论课实践</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="大学生心理健康教育"><a class="course-card__link" href="材化部课程/大学生心理健康教育"><span class="course-card__name">大学生心理健康教育</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="英语高级视听"><a class="course-card__link" href="材化部课程/英语高级视听"><span class="course-card__name">英语高级视听</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="翻译与英语写作"><a class="course-card__link" href="材化部课程/翻译与英语写作"><span class="course-card__name">翻译与英语写作</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="英语报刊选读"><a class="course-card__link" href="材化部课程/英语报刊选读"><span class="course-card__name">英语报刊选读</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="英语高级口语"><a class="course-card__link" href="材化部课程/英语高级口语"><span class="course-card__name">英语高级口语</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="英语影视欣赏"><a class="course-card__link" href="材化部课程/英语影视欣赏"><span class="course-card__name">英语影视欣赏</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="中国特色文化英语教学"><a class="course-card__link" href="材化部课程/中国特色文化英语教学"><span class="course-card__name">中国特色文化英语教学</span><span class="course-card__cat">公共基础</span></a></li>
<li class="course-card" data-category="公共基础" data-name="跨文化交际"><a class="course-card__link" href="材化部课程/跨文化交际"><span class="course-card__name">跨文化交际</span><span class="course-card__cat">公共基础</span></a></li>

<!-- 专业必修 -->
<li class="course-card" data-category="专业必修" data-name="结构化学（一）"><a class="course-card__link" href="材化部课程/结构化学（一）"><span class="course-card__name">结构化学（一）</span><span class="course-card__cat">专业必修</span></a></li>
<li class="course-card" data-category="专业必修" data-name="化工基础"><a class="course-card__link" href="材化部课程/化工基础"><span class="course-card__name">化工基础</span><span class="course-card__cat">专业必修</span></a></li>
<li class="course-card" data-category="专业必修" data-name="高分子化学（一）（双语）"><a class="course-card__link" href="材化部课程/高分子化学（一）（双语）"><span class="course-card__name">高分子化学（一）（双语）</span><span class="course-card__cat">专业必修</span></a></li>
<li class="course-card" data-category="专业必修" data-name="毕业设计"><a class="course-card__link" href="材化部课程/毕业设计"><span class="course-card__name">毕业设计</span><span class="course-card__cat">专业必修</span></a></li>
<li class="course-card course-card--empty" data-category="专业必修" data-name="综合实验"><span class="course-card__link"><span class="course-card__name">综合实验</span><span class="course-card__cat">专业必修 · 暂无资料</span></span></li>
<li class="course-card" data-category="专业必修" data-name="习近平总书记关于教育的重要论述研究"><a class="course-card__link" href="材化部课程/习近平总书记关于教育的重要论述研究"><span class="course-card__name">习近平总书记关于教育的重要论述研究</span><span class="course-card__cat">专业必修 · 师范</span></a></li>
<li class="course-card" data-category="专业必修" data-name="教育学基础教程"><a class="course-card__link" href="材化部课程/教育学基础教程"><span class="course-card__name">教育学基础教程</span><span class="course-card__cat">专业必修 · 师范</span></a></li>
<li class="course-card" data-category="专业必修" data-name="教育技术与教育科研方法"><a class="course-card__link" href="材化部课程/教育技术与教育科研方法"><span class="course-card__name">教育技术与教育科研方法</span><span class="course-card__cat">专业必修 · 师范</span></a></li>
<li class="course-card" data-category="专业必修" data-name="学与教的心理学"><a class="course-card__link" href="材化部课程/学与教的心理学"><span class="course-card__name">学与教的心理学</span><span class="course-card__cat">专业必修 · 师范</span></a></li>

<!-- 专业选修 -->
<li class="course-card" data-category="专业选修" data-name="无机合成化学"><a class="course-card__link" href="材化部课程/无机合成化学"><span class="course-card__name">无机合成化学</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="中级无机化学"><a class="course-card__link" href="材化部课程/中级无机化学"><span class="course-card__name">中级无机化学</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="现代有机合成新技术"><a class="course-card__link" href="材化部课程/现代有机合成新技术"><span class="course-card__name">现代有机合成新技术</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="高等仪器分析"><a class="course-card__link" href="材化部课程/高等仪器分析"><span class="course-card__name">高等仪器分析</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="电化学及电分析"><a class="course-card__link" href="材化部课程/电化学及电分析"><span class="course-card__name">电化学及电分析</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="化学反应工程"><a class="course-card__link" href="材化部课程/化学反应工程"><span class="course-card__name">化学反应工程</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="材料化学"><a class="course-card__link" href="材化部课程/材料化学"><span class="course-card__name">材料化学</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="化学专业英语"><a class="course-card__link" href="材化部课程/化学专业英语"><span class="course-card__name">化学专业英语</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="现代化学与研究方法"><a class="course-card__link" href="材化部课程/现代化学与研究方法"><span class="course-card__name">现代化学与研究方法</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="量子化学基础"><a class="course-card__link" href="材化部课程/量子化学基础"><span class="course-card__name">量子化学基础</span><span class="course-card__cat">专业选修</span></a></li>
<li class="course-card" data-category="专业选修" data-name="绿色化学（英语强化）"><a class="course-card__link" href="材化部课程/绿色化学-英文"><span class="course-card__name">绿色化学（英语强化）</span><span class="course-card__cat">专业选修</span></a></li>

<!-- 跨专业选修 -->
<li class="course-card" data-category="跨专业选修" data-name="文献检索"><a class="course-card__link" href="材化部课程/文献检索"><span class="course-card__name">文献检索</span><span class="course-card__cat">跨专业选修</span></a></li>
<li class="course-card" data-category="跨专业选修" data-name="化学品安全与人类健康"><a class="course-card__link" href="材化部课程/化学品安全与人类健康"><span class="course-card__name">化学品安全与人类健康</span><span class="course-card__cat">跨专业选修</span></a></li>
<li class="course-card" data-category="跨专业选修" data-name="计算机在化学化工及材料中的应用"><a class="course-card__link" href="材化部课程/计算机在化学化工及材料中的应用"><span class="course-card__name">计算机在化学化工及材料中的应用</span><span class="course-card__cat">跨专业选修</span></a></li>

<!-- 通识选修 -->
<li class="course-card" data-category="通识选修" data-name="生物安全与人类健康"><a class="course-card__link" href="材化部课程/生物安全与人类健康"><span class="course-card__name">生物安全与人类健康</span><span class="course-card__cat">通识选修</span></a></li>
<li class="course-card" data-category="通识选修" data-name="生命与死亡的隧道"><a class="course-card__link" href="材化部课程/生命与死亡的隧道"><span class="course-card__name">生命与死亡的隧道</span><span class="course-card__cat">通识选修</span></a></li>
<li class="course-card" data-category="通识选修" data-name="化学物质中毒"><a class="course-card__link" href="材化部课程/化学物质中毒"><span class="course-card__name">化学物质中毒</span><span class="course-card__cat">通识选修</span></a></li>
<li class="course-card" data-category="通识选修" data-name="摄影艺术欣赏与创作"><a class="course-card__link" href="材化部课程/摄影艺术欣赏与创作"><span class="course-card__name">摄影艺术欣赏与创作</span><span class="course-card__cat">通识选修</span></a></li>
<!-- COURSES:CARDS:end -->
</ul>

<div class="course-empty" id="course-filter-empty" hidden>没有匹配的课程，换个关键词或类别试试。</div>

> 通识选修中 **文学与艺术类课程不少于 2 学分**。

---

### 专业必修

<!-- COURSES:LIST:专业必修:start -->
- [高分子化学（一）（双语）](材化部课程/高分子化学（一）（双语）)
- [结构化学（一）](材化部课程/结构化学（一）)
- [化工基础](材化部课程/化工基础)
- 综合实验（暂无资料）
- [毕业设计](材化部课程/毕业设计)（含学位论文模板）
- [习近平总书记关于教育的重要论述研究](材化部课程/习近平总书记关于教育的重要论述研究)（化学师范）
- [教育学基础教程](材化部课程/教育学基础教程)（化学师范）
- [教育技术与教育科研方法](材化部课程/教育技术与教育科研方法)（化学师范）
- [学与教的心理学](材化部课程/学与教的心理学)（化学师范）
<!-- COURSES:LIST:专业必修:end -->


### 专业选修

<!-- COURSES:LIST:专业选修:start -->
- [无机合成化学](材化部课程/无机合成化学)
- [高等仪器分析](材化部课程/高等仪器分析)
- [化学专业英语](材化部课程/化学专业英语)
- [电化学及电分析](材化部课程/电化学及电分析)
- [化学反应工程](材化部课程/化学反应工程)
- [材料化学](材化部课程/材料化学)
- [现代有机合成新技术](材化部课程/现代有机合成新技术)
- [中级无机化学](材化部课程/中级无机化学)
- [现代化学与研究方法](材化部课程/现代化学与研究方法)
- [量子化学基础](材化部课程/量子化学基础)
- [绿色化学（英语强化）](材化部课程/绿色化学-英文)
<!-- COURSES:LIST:专业选修:end -->


### 跨专业选修

<!-- COURSES:LIST:跨专业选修:start -->
- [文献检索](材化部课程/文献检索)
- [化学品安全与人类健康](材化部课程/化学品安全与人类健康)
- [计算机在化学化工及材料中的应用](材化部课程/计算机在化学化工及材料中的应用)
<!-- COURSES:LIST:跨专业选修:end -->


### 通识选修

> 文学与艺术类课程不少于 2 学分。

<!-- COURSES:LIST:通识选修:start -->
- [化学物质中毒](材化部课程/化学物质中毒)
- [生物安全与人类健康](材化部课程/生物安全与人类健康)
- [生命与死亡的隧道](材化部课程/生命与死亡的隧道)
- [摄影艺术欣赏与创作](材化部课程/摄影艺术欣赏与创作)
<!-- COURSES:LIST:通识选修:end -->


### 公共基础

<!-- COURSES:LIST:公共基础:start -->
- [改革开放史](材化部课程/改革开放史)
- [大学英语](材化部课程/大学英语)
- [英语高级视听](材化部课程/英语高级视听)
- [翻译与英语写作](材化部课程/翻译与英语写作)
- [军事技能](材化部课程/军事技能)
- [中国近现代史纲要](材化部课程/中国近现代史纲要)
- [形势与政策](材化部课程/形势与政策)
- [公共体育](材化部课程/公共体育)
- [高等数学](材化部课程/高等数学)
- [计算机信息技术（计算思维）](材化部课程/计算机信息技术（计算思维）)
- [大学生心理健康教育](材化部课程/大学生心理健康教育)
- [英语报刊选读](材化部课程/英语报刊选读)
- [思想道德与法治](材化部课程/思想道德与法治)
- [思想政治理论课实践](材化部课程/思想政治理论课实践)
- [普通物理](材化部课程/普通物理)
- [程序设计及应用（Python）](材化部课程/程序设计及应用（Python）)
- [英语高级口语](材化部课程/英语高级口语)
- [英语影视欣赏](材化部课程/英语影视欣赏)
- [普通物理实验](材化部课程/普通物理实验)
- [跨文化交际](材化部课程/跨文化交际)
- [中国特色文化英语教学](材化部课程/中国特色文化英语教学)
- [马克思主义基本原理](材化部课程/马克思主义基本原理)
- [军事理论](材化部课程/军事理论)
- [习近平新时代中国特色社会主义思想概论](材化部课程/习近平新时代中国特色社会主义思想概论)
- [健康标准测试](材化部课程/健康标准测试)
<!-- COURSES:LIST:公共基础:end -->


### 大类基础

<!-- COURSES:LIST:大类基础:start -->
- [无机化学实验](材化部课程/无机化学实验)
- [无机化学](材化部课程/无机化学)
- [无机化学（二）](材化部课程/无机化学（二）)
- [有机化学](材化部课程/有机化学)
- [有机化学（二）](材化部课程/有机化学（二）)
- [分析化学实验](材化部课程/分析化学实验)
- [有机化学实验](材化部课程/有机化学实验)
- [分析化学](材化部课程/分析化学)
- [有机化学实验（二）](材化部课程/有机化学实验（二）)
- [物理化学实验](材化部课程/物理化学实验)
- [物理化学](材化部课程/物理化学)
- [工程力学](材化部课程/工程力学)
<!-- COURSES:LIST:大类基础:end -->

---


## 苏大材化资料

本节以活动 / 事务为单位，涵盖在苏大材化求学可能遇到的各种事情，并附相关建议与文件。

- [材化部推荐免试研究生](材化部资料/材化部推荐免试研究生)
  - [苏大材化推免去向汇总及建议](材化部资料/材化部推荐免试研究生/苏大材化推免去向汇总及建议.md)
- [材化部推荐入党积极分子](材化部学习/大一上学期/材化部推荐入党积极分子.md)
- [材化部转专业](材化部资料/材化部转专业)
- [材化部选课](材化部资料/材化部选课)
- [学生上网指南](材化部资料/学生上网指南)
- [就业求职简历模板](材化部资料/就业求职简历模板)
- [课程PPT汇报模板](材化部资料/课程PPT汇报模板)
- [苏州大学实验报告 LaTeX 模板](材化部资料/实验报告LaTeX模板)
- [苏大标准LOGO](材化部资料/苏大标准LOGO)

---

## 苏大材化书籍推荐

本节涵盖材化学习时应读的好书，可加深对课内课外知识的理解。

- 自然科学类
  - [高数专业相关](材化部书籍/自然科学类/高数专业相关)
  - [化学专业相关](材化部书籍/自然科学类/化学专业相关)
  - [物理专业相关](材化部书籍/自然科学类/物理专业相关)

  下表为材化本科各专业方向的简略书籍推荐，可与上方分目录配合查阅：

  | 书籍分类 | 中文书籍推荐 | 英文书籍推荐 |
  | :--- | :--- | :--- |
  | 无机化学 | 宋天佑蓝皮无机（吉林大学） | Inorganic Chemistry (Shriver) |
  | 有机化学 | 邢其毅基础有机（北京大学） | Organic Chemistry (McMurry) |
  | 分析化学 | — | Quantitative Chemical Analysis (Daniel C. Harris) |
  | 量子化学 | 黄明宝量子化学（中国科学院大学） | — |
  | 物理化学 | 傅献彩物理化学（南京大学） | Atkins' Physical Chemistry (Peter Atkins) |

- 考级考证考研
  - [普通话考试](材化部书籍/考级考证考研/普通话考试)
  - [英语六级（CET-6）](材化部书籍/考级考证考研/英语六级（CET-6）)

---

## 苏大材化学习时光

以时间线形式，简要介绍各时间段可在材化部完成的事项。**新生推荐先看 [材化部基本常识][CCCEMSbasic]。**

### 大一上学期

- [材化部基本常识][CCCEMSbasic]
- [苏州大学基本常识](材化部学习/大一上学期/苏州大学基本常识.md)
- [班委竞选](材化部学习/大一上学期/班委竞选.md)
- [新生军训](材化部学习/大一上学期/新生军训.md)
- [社团及学生组织](材化部学习/大一上学期/社团及学生组织.md)
- [志愿活动换志愿时长](材化部学习/大一上学期/志愿活动换志愿时长.md)
- [教务系统选课](材化部学习/大一上学期/教务系统选课.md)
- [英语四六级考试](材化部学习/大一上学期/英语四六级考试.md)
- [材化部推荐入党积极分子](材化部学习/大一上学期/材化部推荐入党积极分子.md)

### 大一下学期

- [材化部转专业](材化部学习/大一下学期/材化部转专业.md)
- [联系老师进课题组](材化部学习/大一下学期/联系老师进课题组.md)
- [材化部换宿舍](材化部学习/大一下学期/材化部换宿舍.md)

### 大二上学期

- [评奖评优评先](材化部学习/大二上学期/评奖评优评先.md)
- [学科竞赛及三创竞赛](材化部学习/大二上学期/学科竞赛及三创竞赛.md)
- [实验室安全准入考试](材化部学习/大二上学期/实验室安全准入考试.md)

### 大二下学期

- [莙政基金](材化部学习/大二下学期/莙政基金.md)
- [暑期社会实践](材化部学习/大二下学期/暑期社会实践.md)

### 大三上学期

- [考公考编考研选调方向确定](材化部学习/大三上学期/考公考编考研选调方向确定.md)

### 大三下学期

- [教师资格证](材化部学习/大三下学期/教师资格证.md)
- [本科预毕业生图像采集](材化部学习/大三下学期/本科预毕业生图像采集.md)
- [推荐免试攻读研究生](材化部学习/大三下学期/推荐免试攻读研究生.md)

---

## 友情感谢

- 本项目部分课程资料来源于 [@SimonDiana](https://github.com/SimonDiana) 的项目 [CCCEMS-Test](https://github.com/SimonDiana/CCCEMS-Test.git)
- 本项目部分课程资料来源于 QQ群：化学应化资料分享群
- 本项目转专业部分的资料来源于高歌学长 [@Ge Gao](https://github.com/Snowflyt) 的项目 [苏州大学 计算机学院转专业指南](https://github.com/suda-major-change/SUDA-major-change-guide-CS) 和 [苏州大学 转专业通用指南](https://github.com/suda-major-change/SUDA-major-change-guide-universal)
- 感谢 [@Michael Qian (Qi Qian, 钱奇)](https://github.com/QiQian0517) 的项目 [SUDA_WiFi Linux 登陆组件](https://github.com/MichaelQian0517/SUDA_WiFi) 帮助我在 Linux 下登录 SUDA_WiFi
- 感谢 [ZXJ-learner](https://github.com/ZXJ-learner) 提供英语强化班的课程资料
- 感谢 [zrcpig](https://github.com/zrcpig) 提供的课程学习资料
- 感谢 2022级jbp 提供的化学反应工程学习资料

---

## 声明

- 本仓库整理来自公开网络的资料，本人非原创作者，不承担因使用这些资源产生的任何责任，侵权必删。
- 本仓库维护者原创编写的文档内容采用 [CC BY-NC-ND 4.0](https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/blob/main/LICENSE)（署名-非商业性使用-禁止演绎 4.0 国际）许可协议授权；第三方资料的版权归原始权利人所有，不适用该许可。
- 详细声明请参考 [LEGAL.md](LEGAL.md)。

---

## 广告

- **目前沙学长（20级化师） [@SimonDiana](https://github.com/SimonDiana) 在西湖大学理论化学课题组（不同于计算化学，主要是方法开发）学习，有意向了解可私聊。**

---

[***养天地正气 法古今完人***][Website_cccems]

<img class="home-logo home-logo--small" src="lib/Picture/README/苏州大学灰色小logo.png" alt="苏州大学灰色小logo">

[Website_cccems]: https://chemistry.suda.edu.cn
[CCCEMSbasic]: 材化部学习/大一上学期/材化部基本常识.md
