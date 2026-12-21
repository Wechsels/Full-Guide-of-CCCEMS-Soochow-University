/* 苏州大学材化部完全指南 · 首页课程速查表筛选
   渐进增强：脚本不可用时筛选条保持隐藏，全部课程照常展示。
   首屏找课输入框（#home-course-search）即时在下方给出前 8 条可点击课程结果，
   并与下方课程速查表的筛选/搜索框共享同一筛选状态。 */
(function () {
  "use strict";

  function ready(fn) {
    if (document.readyState !== "loading") {
      fn();
    } else {
      document.addEventListener("DOMContentLoaded", fn);
    }
  }

  ready(function () {
    var heroSearch = document.getElementById("home-course-search");
    var heroResults = document.getElementById("home-search-results");
    var filterEl = document.getElementById("course-filter");
    var listEl = document.getElementById("course-list");
    if (!filterEl || !listEl) {
      return;
    }

    var chips = Array.prototype.slice.call(filterEl.querySelectorAll(".course-chip"));
    var search = filterEl.querySelector(".course-search");
    var countEl = filterEl.querySelector(".course-filter__count");
    var emptyEl = document.getElementById("course-filter-empty");
    var items = Array.prototype.slice.call(listEl.querySelectorAll(".course-card"));

    var courses = items.map(function (item) {
      var link = item.querySelector("a.course-card__link");
      var catEl = item.querySelector(".course-card__cat");
      return {
        name: item.getAttribute("data-name") || "",
        category: catEl ? catEl.textContent.trim() : "",
        href: link ? link.getAttribute("href") : null
      };
    });

    var total = items.length;
    var activeCategory = "all";
    var query = "";
    var composing = false;

    function apply() {
      var visible = 0;
      items.forEach(function (item) {
        var cat = item.getAttribute("data-category") || "";
        var name = item.getAttribute("data-name") || "";
        var okCategory = activeCategory === "all" || cat === activeCategory;
        var okText = !query || name.toLowerCase().indexOf(query.toLowerCase()) !== -1;
        var show = okCategory && okText;
        item.hidden = !show;
        if (show) {
          visible += 1;
        }
      });

      if (countEl) {
        countEl.textContent = "共 " + total + " 门，当前显示 " + visible + " 门";
      }
      if (emptyEl) {
        emptyEl.hidden = visible !== 0;
      }
    }

    function setQuery(value, source) {
      query = value.trim();
      if (search && search !== source && search.value !== value) {
        search.value = value;
      }
      if (heroSearch && heroSearch !== source && heroSearch.value !== value) {
        heroSearch.value = value;
      }
      apply();
    }

    /* 首屏即时结果：精确 > 前缀 > 包含，最多 8 条可点击课程链接 */
    function renderHeroResults() {
      if (!heroResults) {
        return;
      }
      var q = query;
      if (!q) {
        heroResults.hidden = true;
        heroResults.textContent = "";
        return;
      }
      var ql = q.toLowerCase();
      var exact = [];
      var prefix = [];
      var contains = [];
      courses.forEach(function (c) {
        var nl = c.name.toLowerCase();
        if (nl.indexOf(ql) === -1) {
          return;
        }
        if (nl === ql) {
          exact.push(c);
        } else if (nl.indexOf(ql) === 0) {
          prefix.push(c);
        } else {
          contains.push(c);
        }
      });
      var all = exact.concat(prefix, contains);
      var frag = document.createDocumentFragment();

      if (!all.length) {
        var empty = document.createElement("div");
        empty.className = "home-results__empty";
        empty.appendChild(document.createTextNode("没有找到与「" + q + "」匹配的课程，换个关键词试试，或"));
        var browse = document.createElement("a");
        browse.className = "home-results__more";
        browse.href = "#课程速查表";
        browse.textContent = "按类别浏览全部课程";
        browse.addEventListener("click", onMoreClick);
        empty.appendChild(browse);
        frag.appendChild(empty);
        heroResults.textContent = "";
        heroResults.appendChild(frag);
        heroResults.hidden = false;
        return;
      }

      var list = document.createElement("ul");
      list.className = "home-results__list";
      all.slice(0, 8).forEach(function (c, index) {
        var li = document.createElement("li");
        var el;
        if (c.href) {
          el = document.createElement("a");
          el.className = "home-result" + (index === 0 ? " home-result--first" : "");
          el.setAttribute("href", c.href);
        } else {
          el = document.createElement("span");
          el.className = "home-result home-result--empty";
        }
        var name = document.createElement("span");
        name.className = "home-result__name";
        name.textContent = c.name;
        var cat = document.createElement("span");
        cat.className = "home-result__cat";
        cat.textContent = c.category;
        el.appendChild(name);
        el.appendChild(cat);
        li.appendChild(el);
        list.appendChild(li);
      });
      frag.appendChild(list);

      var meta = document.createElement("div");
      meta.className = "home-results__meta";
      var info = document.createElement("span");
      info.textContent =
        all.length > 8
          ? "共 " + all.length + " 门匹配，先显示前 8 门"
          : "共 " + all.length + " 门匹配";
      meta.appendChild(info);
      var more = document.createElement("a");
      more.className = "home-results__more";
      more.href = "#课程速查表";
      more.textContent = "在速查表查看全部 ↓";
      more.addEventListener("click", onMoreClick);
      meta.appendChild(more);
      frag.appendChild(meta);

      heroResults.textContent = "";
      heroResults.appendChild(frag);
      heroResults.hidden = false;
    }

    function onMoreClick(event) {
      event.preventDefault();
      if (heroResults) {
        heroResults.hidden = true;
      }
      var target = document.getElementById("课程速查表");
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      if (search) {
        search.focus({ preventScroll: true });
      }
    }

    chips.forEach(function (chip) {
      chip.addEventListener("click", function () {
        chips.forEach(function (c) {
          c.classList.remove("is-active");
          c.setAttribute("aria-pressed", "false");
        });
        chip.classList.add("is-active");
        chip.setAttribute("aria-pressed", "true");
        activeCategory = chip.getAttribute("data-filter") || "all";
        apply();
      });
    });

    if (search) {
      search.addEventListener("input", function () {
        setQuery(search.value, search);
      });
    }

    if (heroSearch) {
      heroSearch.addEventListener("compositionstart", function () {
        composing = true;
      });
      heroSearch.addEventListener("compositionend", function () {
        composing = false;
        setQuery(heroSearch.value, heroSearch);
        renderHeroResults();
      });
      heroSearch.addEventListener("input", function () {
        setQuery(heroSearch.value, heroSearch);
        if (!composing) {
          renderHeroResults();
        }
      });
      heroSearch.addEventListener("focus", function () {
        if (query) {
          renderHeroResults();
        }
      });
      heroSearch.addEventListener("keydown", function (event) {
        if (event.key !== "Enter") {
          return;
        }
        /* 输入法组合中（中文选词回车）不触发跳转 */
        if (composing || event.isComposing || event.keyCode === 229) {
          return;
        }
        event.preventDefault();
        if (!heroResults || heroResults.hidden) {
          renderHeroResults();
        }
        var first = heroResults ? heroResults.querySelector("a.home-result") : null;
        if (first) {
          window.location.href = first.getAttribute("href");
        }
      });
    }

    // 脚本可用，显示筛选条并初始化计数
    filterEl.hidden = false;
    apply();
  });
})();
