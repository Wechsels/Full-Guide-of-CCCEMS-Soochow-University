# 苏州大学实验报告 LaTeX 模板

> 手写报告可直接双面打印空白 PDF。用 LaTeX 写报告时，下载 ZIP 并用 XeLaTeX 编译。

## 使用方法

1. 解压 `苏州大学实验报告.zip`，打开 `main.tex`。也可以将 ZIP 作为新项目上传到 Overleaf，选择 XeLaTeX 编译器。
2. 在文件开头的「填写区」填写表头。例如，把 `\newcommand{\CourseName}{}` 改为 `\newcommand{\CourseName}{物理化学实验}`。留空的项目只显示横线。
3. 在文件末尾的「正文」处写报告。删除 `% \section{实验目的}` 行首的 `%` 即可启用该小节。
4. 在本地使用 TeX Live 时，在文件所在目录运行 `xelatex main.tex`，生成 `main.pdf`。

正文留空时会生成两页 A4 空白报告纸。填写正文后，奇数页带表头，偶数页留出更大的书写区域。打印前请核对课程的格式要求。

## 资料说明

| 文件 | 用途 |
| :--- | :--- |
| `苏州大学实验报告_空白.pdf` | 查看版式或直接双面打印 |
| `苏州大学实验报告.zip` | 内含 `main.tex`，可下载后解压或导入 Overleaf |
| `main.tex` | 在 GitHub 上直接查看和修改模板源码 |

## 资料下载

- [在下载中心选择 PDF 或 ZIP](../../下载中心.md?path=材化部资料/实验报告LaTeX模板)
- [在 GitHub 上浏览源码和全部文件](https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/tree/main/docs/材化部资料/实验报告LaTeX模板)

## 相关链接

- 返回[苏大材化资料总览](../..#苏大材化资料)
