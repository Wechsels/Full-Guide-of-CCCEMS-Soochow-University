'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { runTriage, _internals } = require('../.github/scripts/issue-triage.js');

const ROOT = path.resolve(__dirname, '..');
const AUTH = _internals.AUTH;

// 防字段漂移：JS 常量必须能在实际 ISSUE_TEMPLATE YAML 中找到对应字段/勾选项。
for (const form of _internals.FORMS) {
  const text = fs.readFileSync(path.join(ROOT, '.github/ISSUE_TEMPLATE', form.file), 'utf8');
  for (const field of form.fields) assert.ok(text.includes(`label: ${field.label}`), `${form.file} 缺少字段: ${field.label}`);
  for (const option of form.fields.find((field) => field.checks)?.checks || []) {
    assert.ok(text.includes(option), `${form.file} 缺少勾选项: ${option}`);
  }
}

function createFake(body, labels = ['bug']) {
  const state = {
    labels: new Set(['bug', 'enhancement', 'documentation']),
    issue: { number: 1, body, labels: [...labels], pull_request: null },
    comments: [],
    calls: { createdLabels: [], added: [], removed: [], createdComments: 0, updatedComments: 0 },
  };
  const issues = {
    get: async () => ({ data: { ...state.issue, labels: state.issue.labels.map((name) => ({ name })) } }),
    listLabelsForRepo: async () => ({ data: [...state.labels].map((name) => ({ name })) }),
    createLabel: async ({ name }) => { state.calls.createdLabels.push(name); state.labels.add(name); },
    addLabels: async ({ labels: names }) => { state.calls.added.push(...names); state.issue.labels = [...new Set([...state.issue.labels, ...names])]; },
    removeLabel: async ({ name }) => {
      state.calls.removed.push(name);
      const index = state.issue.labels.indexOf(name);
      if (index < 0) throw { status: 404 };
      state.issue.labels.splice(index, 1);
    },
    listComments: async () => ({ data: state.comments.map((comment) => ({ ...comment })) }),
    createComment: async ({ body: text }) => { state.calls.createdComments++; state.comments.push({ id: 1, body: text, user: { login: 'github-actions[bot]' } }); },
    updateComment: async ({ body: text }) => { state.calls.updatedComments++; state.comments[0].body = text; },
    deleteComment: async () => {},
  };
  return { state, github: { rest: { issues } } };
}
async function run(fake, action = 'opened') {
  return runTriage({ github: fake.github, core: { info() {} }, context: {
    payload: { action, repository: { name: 'repo', owner: { login: 'owner' } }, issue: { number: 1 } },
  } });
}
function submission({
  name = '无机化学', category = '课程资料（课件 / 笔记 / 试卷 / 习题）',
  source = '课堂笔记', auth1 = 'X', auth2 = 'X',
  files = 'https://pan.example.com/s/abc 提取码 1234', note = '_No response_',
} = {}) {
  return `### 课程 / 资料名称\n\n${name}\n\n### 资料类别\n\n${category}\n\n### 资料来源\n\n${source}\n\n` +
    `### 授权与隐私确认\n\n- [${auth1}] ${AUTH[0]}\n- [${auth2}] ${AUTH[1]}\n\n` +
    `### 资料文件\n\n${files}\n\n### 补充说明（选填）\n\n${note}\n`;
}

function feedback({ page = '无机化学页面', problem = '评价过时', suggestion = '_No response_' } = {}) {
  return `### 出错位置\n\n${page}\n\n### 问题描述\n\n${problem}\n\n### 建议（选填）\n\n${suggestion}\n`;
}

const tests = [];
const test = (name, fn) => tests.push([name, fn]);

test('完整投稿：按需创建标签、保留人工标签、简洁确认', async () => {
  const fake = createFake(submission({ source: 'SECRET_BODY' }), ['bug']);
  const result = await run(fake);
  assert.equal(result.statusLabel, '待审核');
  assert.equal(result.categoryLabel, '投稿');
  assert.deepEqual(result.missing, []);
  assert.deepEqual(fake.state.calls.createdLabels.sort(), ['投稿', '待审核'].sort());
  assert.deepEqual(fake.state.issue.labels.sort(), ['bug', '投稿', '待审核'].sort());
  assert.equal(fake.state.calls.createdComments, 1);
  const body = fake.state.comments[0].body;
  assert.ok(body.includes('待审核') && body.includes('编辑原帖') && !body.includes('SECRET_BODY'));
});

test('缺失投稿：标待补充并明确列出缺项', async () => {
  const fake = createFake(submission({
    name: '_No response_', category: '_No response_', source: '_No response_',
    auth1: ' ', auth2: ' ', files: '见网盘',
  }), ['enhancement']);
  const result = await run(fake);
  assert.equal(result.statusLabel, '待补充');
  const fields = [...new Set(result.missing.map(([field]) => field))];
  assert.deepEqual(fields, ['课程 / 资料名称', '资料类别', '资料来源', '授权与隐私确认', '资料文件']);
  assert.equal(result.missing.filter(([field]) => field === '授权与隐私确认').length, 2);
  assert.deepEqual(fake.state.issue.labels.sort(), ['enhancement', '投稿', '待补充'].sort());
  assert.ok(fake.state.comments[0].body.includes('编辑原帖') && fake.state.comments[0].body.includes('未勾选'));
});

test('补交、重复编辑、回退与重开：复用同一评论且幂等', async () => {
  const fake = createFake(submission({ auth1: ' ', auth2: ' ', files: '_No response_' }));
  await run(fake);
  const id = fake.state.comments[0].id;
  assert.ok(fake.state.issue.labels.includes('待补充'));

  fake.state.issue.body = submission();
  const fixed = await run(fake, 'edited');
  assert.equal(fixed.statusLabel, '待审核');
  assert.deepEqual(fixed.removedLabels, ['待补充']);
  assert.deepEqual(fixed.addedLabels, ['待审核']);
  assert.equal(fake.state.comments.length, 1);
  assert.equal(fake.state.comments[0].id, id);
  assert.equal(fake.state.calls.updatedComments, 1);

  const repeated = await run(fake, 'edited');
  assert.deepEqual(repeated.addedLabels, []);
  assert.deepEqual(repeated.removedLabels, []);
  assert.equal(repeated.comment, 'unchanged');
  assert.equal(fake.state.calls.updatedComments, 1);
  assert.equal(fake.state.calls.createdComments, 1);

  fake.state.issue.body = submission({ files: '没有链接' });
  const regressed = await run(fake, 'edited');
  assert.equal(regressed.statusLabel, '待补充');
  assert.ok(fake.state.issue.labels.includes('待补充') && !fake.state.issue.labels.includes('待审核'));
  assert.equal(fake.state.comments[0].id, id);

  fake.state.issue.body = submission();
  const reopened = await run(fake, 'reopened');
  assert.equal(reopened.statusLabel, '待审核');
  assert.equal(fake.state.comments.length, 1);
});

test('纠错表单：完整与缺失', async () => {
  const fake = createFake(feedback(), ['documentation']);
  const complete = await run(fake);
  assert.equal(complete.statusLabel, '待审核');
  assert.equal(complete.categoryLabel, '纠错');
  assert.ok(fake.state.comments[0].body.includes('纠错 / 反馈'));

  fake.state.issue.body = feedback({ page: '_No response_' });
  const missing = await run(fake, 'edited');
  assert.equal(missing.statusLabel, '待补充');
  assert.deepEqual(missing.missing, [['出错位置', '未填写']]);
  assert.equal(fake.state.comments.length, 1);
});

test('无关 Issue 与其他动作不执行写入', async () => {
  const fake = createFake('普通讨论\n\n### 问题描述\n\n不是表单', ['question']);
  const result = await run(fake);
  assert.equal(result.acted, false);
  assert.equal(result.reason, 'unrelated');
  assert.deepEqual(fake.state.issue.labels, ['question']);
  assert.equal(fake.state.comments.length, 0);
  assert.equal(fake.state.calls.createdLabels.length, 0);
  assert.equal((await run(fake, 'closed')).acted, false);
});

(async () => {
  for (const [name, fn] of tests) { await fn(); console.log(`PASS ${name}`); }
  console.log(`\n${tests.length} tests passed`);
})().catch((error) => { console.error(error); process.exitCode = 1; });
