'use strict';

const MARKER = '<!-- issue-triage-bot:v1 -->';
const BOT = 'github-actions[bot]';
const AUTH = [
  '我有权分享这份资料（自己创作，或已获得原作者 / 老师的同意）',
  '资料中不含他人隐私信息（老师或同学的手机号、身份证号等）；如有，我会先打码',
];

// 固定对应 .github/ISSUE_TEMPLATE/ 下的两个表单；字段名变化时需同步修改。
const FORMS = [
  {
    file: 'feedback.yml', name: '纠错 / 反馈', category: '纠错',
    fields: [
      { label: '出错位置', required: true },
      { label: '问题描述', required: true },
      { label: '建议（选填）' },
    ],
  },
  {
    file: 'material-submission.yml', name: '投稿课程资料', category: '投稿',
    fields: [
      { label: '课程 / 资料名称', required: true },
      { label: '资料类别', required: true },
      { label: '资料来源', required: true },
      { label: '授权与隐私确认', checks: AUTH },
      { label: '资料文件', required: true, link: true },
      { label: '补充说明（选填）' },
    ],
  },
];

const LABELS = {
  待补充: ['d93f0b', '必填项未完成，等待作者编辑原帖补充'],
  待审核: ['1d76db', '表单完整，等待维护者人工审核'],
  投稿: ['0e8a16', '课程资料投稿'],
  纠错: ['fbca04', '纠错 / 反馈'],
};
const MANAGED = new Set(Object.keys(LABELS));
const norm = (value) => String(value ?? '').replace(/\s+/g, ' ').trim();

function parseSections(body) {
  const sections = new Map();
  let label = null;
  let lines = [];
  const flush = () => { if (label !== null && !sections.has(label)) sections.set(label, lines.join('\n').trim()); };
  for (const line of String(body || '').replace(/\r\n?/g, '\n').split('\n')) {
    const match = line.match(/^###[ \t]+(.+?)[ \t]*$/);
    if (match) { flush(); label = norm(match[1]); lines = []; }
    else if (label !== null) lines.push(line);
  }
  flush();
  return sections;
}

function detectForm(body) {
  const map = parseSections(body);
  let best = null;
  let tied = false;
  for (const form of FORMS) {
    const matched = form.fields.filter((field) => map.has(field.label)).length;
    const score = matched / form.fields.length;
    if (matched < 2 || score < 0.4) continue;
    if (!best || score > best.score) { best = { form, map, score }; tied = false; }
    else if (score === best.score && form !== best.form) tied = true;
  }
  return tied ? null : best;
}

function valueOf(raw) {
  if (typeof raw !== 'string') return '';
  const text = raw.replace(/<!--[\s\S]*?-->/g, '').trim();
  return /^[*_`~]*no response[*_`~]*$/i.test(text) || /^无(?:回应|响应)$/.test(text) ? '' : text;
}

const hasLink = (text) =>
  /(?:https?:\/\/|www\.)[^\s<>"'）)]+/i.test(text) || /\]\(\s*[^)\s]+\s*\)/.test(text);

function checkForm(form, map) {
  const missing = [];
  for (const field of form.fields) {
    const raw = map.get(field.label);
    if (field.checks) {
      const checked = [...String(raw || '').matchAll(/^\s*[-*]\s*\[[xX]\]\s*(.*?)\s*$/gm)].map((m) => norm(m[1]));
      for (const option of field.checks) {
        if (!checked.includes(norm(option))) missing.push([field.label, `未勾选「${option}」`]);
      }
    } else if (field.required) {
      const value = valueOf(raw);
      if (!value) missing.push([field.label, '未填写']);
      else if (field.link && !hasLink(value)) missing.push([field.label, '未提供文件上传或可访问链接']);
    }
  }
  return missing;
}

function buildComment(form, missing) {
  if (!missing.length) {
    return [MARKER, '### 自动检查通过，等待人工审核', '',
      `必填项已检查完整，分类为「${form.name}」，当前状态：**待审核**。`, '',
      '维护者会尽快人工复核（不会自动批准）；如需修改请直接编辑原帖，本评论会自动更新。'].join('\n');
  }
  const grouped = new Map();
  for (const [field, detail] of missing) grouped.set(field, [...(grouped.get(field) || []), detail]);
  const lines = [MARKER, '### 自动检查：必填项待补充', '', '感谢提交！以下必填项尚未完成：', ''];
  for (const [field, details] of grouped) lines.push(`- **${field}**：${details.join('；')}`);
  lines.push('', '请直接**编辑原帖**（点击原帖右上角 `Edit` / 编辑）补全并保存，无需另开新帖；保存后本评论会自动更新。');
  return lines.join('\n');
}

async function ensureLabels(github, owner, repo, names) {
  const { data } = await github.rest.issues.listLabelsForRepo({ owner, repo, per_page: 100 });
  const existing = new Set(data.map((label) => label.name));
  for (const name of names.filter((item) => !existing.has(item))) {
    const [color, description] = LABELS[name];
    try { await github.rest.issues.createLabel({ owner, repo, name, color, description }); }
    catch (error) { if (!error || (error.status !== 422 && error.status !== 409)) throw error; }
  }
}

async function upsertComment(github, owner, repo, issue_number, body) {
  const own = [];
  for (let page = 1; ; page++) {
    const { data } = await github.rest.issues.listComments({ owner, repo, issue_number, per_page: 100, page });
    for (const comment of data) if (comment.user?.login === BOT && comment.body?.includes(MARKER)) own.push(comment);
    if (data.length < 100) break;
  }
  if (!own.length) { await github.rest.issues.createComment({ owner, repo, issue_number, body }); return 'created'; }
  const [first, ...extra] = own;
  const changed = first.body !== body;
  if (changed) await github.rest.issues.updateComment({ owner, repo, comment_id: first.id, body });
  for (const comment of extra) {
    try { await github.rest.issues.deleteComment({ owner, repo, comment_id: comment.id }); }
    catch (error) { if (!error || error.status !== 404) throw error; }
  }
  return changed ? 'updated' : 'unchanged';
}

async function runTriage({ github, context, core = console } = {}) {
  const payload = context?.payload;
  if (!github || !payload || !['opened', 'edited', 'reopened'].includes(payload.action)) {
    return { acted: false };
  }
  const { issue: eventIssue, repository } = payload;
  if (!eventIssue || eventIssue.pull_request) return { acted: false };
  const owner = repository?.owner?.login;
  const repo = repository?.name;
  const number = eventIssue.number;
  if (!owner || !repo || !Number.isInteger(number)) return { acted: false };

  let issue;
  try { issue = (await github.rest.issues.get({ owner, repo, issue_number: number })).data; }
  catch (error) {
    if (error?.status === 404) return { acted: false };
    issue = eventIssue;
  }
  if (issue.pull_request) return { acted: false };
  const detected = detectForm(issue.body);
  if (!detected) { core.info('issue-triage: unrelated issue, skip'); return { acted: false, reason: 'unrelated' }; }
  const { form, map } = detected;
  const missing = checkForm(form, map);
  const status = missing.length ? '待补充' : '待审核';
  const desired = [status, form.category];
  const current = (issue.labels || []).map((label) => (typeof label === 'string' ? label : label.name));
  const toAdd = [...new Set(desired.filter((name) => !current.includes(name)))];
  const toRemove = [...new Set(current.filter((name) => MANAGED.has(name) && !desired.includes(name)))];
  if (toAdd.length) {
    await ensureLabels(github, owner, repo, toAdd);
    await github.rest.issues.addLabels({ owner, repo, issue_number: number, labels: toAdd });
  }
  for (const name of toRemove) {
    try { await github.rest.issues.removeLabel({ owner, repo, issue_number: number, name }); }
    catch (error) { if (!error || error.status !== 404) throw error; }
  }
  const comment = await upsertComment(github, owner, repo, number, buildComment(form, missing));
  core.info(`issue-triage: ${form.file} -> ${status} (${form.category}), missing=${missing.length}, labels+${toAdd.length}/-${toRemove.length}, comment=${comment}`);
  return {
    acted: true, form: form.file, statusLabel: status, categoryLabel: form.category,
    missing, addedLabels: toAdd, removedLabels: toRemove, comment,
  };
}

module.exports = { runTriage, _internals: { FORMS, AUTH, MARKER, parseSections, detectForm, checkForm } };
