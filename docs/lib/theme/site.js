/* 苏州大学材化部完全指南 · 全站小修
   1) 标记首页（首页隐藏重复的日期行与编辑按钮由 CSS 处理）；
   2) 目录页由 README.md 渲染，编辑链接指向 README.md；
   3) 顶部四个分类标签（课程 / 学习时光 / 资料 / 书籍）改为指向首页对应总览锚点，
      首页地址取自“首页”标签（相对当前页，天然兼容项目站路径前缀）；
   4) 课程页首段简介下增加一行轻量快捷入口：下载本课资料（仅当存在 ?path= 链接）与补充资料。 */
(function () {
  "use strict";

  function ready(fn) {
    if (document.readyState !== "loading") {
      fn();
    } else {
      document.addEventListener("DOMContentLoaded", fn);
    }
  }

  function decodeSafe(text) {
    try {
      return decodeURIComponent(text);
    } catch (error) {
      return text;
    }
  }

  /* 课程页快捷入口：复用页面已有链接，不改原内容；无 JS 时原链接照常可用 */
  function enhanceCoursePage() {
    var article = document.querySelector(".md-typeset");
    if (!article || article.querySelector(".page-quick")) {
      return;
    }
    var pathname = decodeSafe(window.location.pathname || "");
    if (pathname.indexOf("/材化部课程/") === -1) {
      return;
    }

    var download = article.querySelector('a[href*="?path="]');
    var submit = null;
    var links = article.querySelectorAll("a[href]");
    var i;
    for (i = 0; i < links.length; i += 1) {
      var text = (links[i].textContent || "").trim();
      if (decodeSafe(links[i].getAttribute("href") || "").indexOf("提交指南") !== -1) {
        submit = links[i];
        break;
      }
      if (text === "补充或纠正资料" || text === "补充资料") {
        submit = links[i];
        break;
      }
    }
    if (!download && !submit) {
      return;
    }

    var row = document.createElement("div");
    row.className = "page-quick";
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", "本页快捷操作");

    if (download) {
      var dl = document.createElement("a");
      dl.className = "page-quick__item page-quick__item--primary";
      dl.setAttribute("href", download.getAttribute("href"));
      dl.textContent = "下载本课资料";
      row.appendChild(dl);
    }
    if (submit) {
      var sup = document.createElement("a");
      sup.className = "page-quick__item";
      sup.setAttribute("href", submit.getAttribute("href"));
      sup.textContent = "补充资料";
      row.appendChild(sup);
    }

    var intro = article.querySelector("blockquote");
    if (intro && intro.parentNode === article) {
      intro.insertAdjacentElement("afterend", row);
    } else {
      var heading = article.querySelector("h1");
      var dates = article.querySelector(".document-dates-plugin-wrapper");
      var after = dates || heading;
      if (after && after.parentNode === article) {
        after.insertAdjacentElement("afterend", row);
      } else {
        return;
      }
    }
  }

  /* 5) 移动端 Material 抽屉侧栏无障碍：
     关闭时设 inert + aria-hidden（阻止 Tab 进入屏幕外链接），展开时恢复；
     汉堡 <label> 补 role=button / tabindex / aria-expanded 与键盘触发、Esc 关闭与焦点归还。 */
  function initDrawerA11y() {
    var drawer = document.getElementById("__drawer");
    if (!drawer || !window.matchMedia) return;
    function burgers() {
      return Array.prototype.slice.call(document.querySelectorAll('label[for="__drawer"]'));
    }
    function visibleBurger() {
      var list = burgers();
      for (var i = 0; i < list.length; i++) {
        if (list[i].getClientRects().length > 0) return list[i];
      }
      return list[0] || null;
    }
    var desktop = window.matchMedia("(min-width: 76.25em)");

    burgers().forEach(function (b) {
      b.setAttribute("tabindex", "0");
      b.setAttribute("role", "button");
      b.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          drawer.click();
        }
      });
    });

    function sync() {
      var sidebar = document.querySelector('.md-sidebar--primary[data-md-type="navigation"]');
      burgers().forEach(function (b) { b.setAttribute("aria-expanded", String(!!drawer.checked)); });
      if (!sidebar) return;

      if (desktop.matches || drawer.checked) {
        sidebar.inert = false;
        sidebar.removeAttribute("inert");
        sidebar.removeAttribute("aria-hidden");
        return;
      }
      if (sidebar.contains(document.activeElement)) {
        var vb = visibleBurger();
        if (vb) vb.focus({ preventScroll: true });
        else if (document.body) document.body.focus({ preventScroll: true });
      }
      sidebar.setAttribute("inert", "");
      sidebar.inert = true;
      sidebar.setAttribute("aria-hidden", "true");
    }

    drawer.addEventListener("change", sync);
    if (desktop.addEventListener) desktop.addEventListener("change", sync);
    else if (desktop.addListener) desktop.addListener(sync);

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !desktop.matches && drawer.checked) {
        e.preventDefault();
        drawer.click();
      }
    });
    sync();
  }

  ready(function () {
    /* 1) 首页标记 */
    if (document.querySelector(".md-typeset h1.home-title")) {
      document.body.classList.add("is-home");
    }

    /* 2) 编辑链接指向 README.md */
    var edit = document.querySelector('.md-content__button[href*="/edit/"]');
    if (edit) {
      var href = edit.getAttribute("href") || "";
      if (href.indexOf("/index.md") !== -1) {
        edit.setAttribute("href", href.replace(/\/index\.md(\?.*)?$/, "/README.md$1"));
      }
    }

    /* 3) 分类标签直达首页总览锚点 */
    var anchors = {
      "课程": "苏大材化课程",
      "学习时光": "苏大材化学习时光",
      "资料": "苏大材化资料",
      "书籍": "苏大材化书籍推荐"
    };
    var tabs = document.querySelectorAll(".md-tabs__link");
    if (tabs.length) {
      var homeHref = null;
      var i;
      for (i = 0; i < tabs.length; i += 1) {
        if ((tabs[i].textContent || "").trim() === "首页") {
          homeHref = tabs[i].getAttribute("href");
          break;
        }
      }
      if (!homeHref) {
        var logo = document.querySelector(".md-header a.md-logo");
        homeHref = logo ? logo.getAttribute("href") : null;
      }
      if (homeHref) {
        var homeBase = /\/$/.test(homeHref) ? homeHref : homeHref + "/";
        for (i = 0; i < tabs.length; i += 1) {
          var label = (tabs[i].textContent || "").trim();
          if (anchors[label]) {
            tabs[i].setAttribute("href", homeBase + "#" + anchors[label]);
          }
        }
      }
    }

    /* 4) 课程页快捷入口 */
    enhanceCoursePage();

    /* 5) 移动端抽屉侧栏键盘可达与 Tab 隔离 */
    initDrawerA11y();
  });
})();
