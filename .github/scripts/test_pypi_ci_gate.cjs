const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const test = require('node:test');

const text = readFileSync(resolve(__dirname, '../workflows/publish-pypi.yml'), 'utf8');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
function scriptFor(stepName) {
  const step = text.indexOf('      - name: ' + stepName);
  assert.ok(step >= 0, 'required workflow step must be present');
  const match = text.slice(step).match(/^          script: \|\n((?:(?: {12}[^\n]*)?\n)+)/m);
  assert.ok(match, 'required workflow script must be present');
  return match[1].split('\n').map(line => line.slice(12)).join('\n');
}
const buildScript = scriptFor('Wait for exact main CI');
const publishScript = scriptFor('Recheck main, CI attempts');
const execute = new AsyncFunction('github', 'context', 'core', 'process', 'Date', 'setTimeout', buildScript);
const executePublish = new AsyncFunction('github', 'context', 'process', 'require', 'fetch', publishScript);

const sha = 'a'.repeat(40);
const repoName = 'GellmanSparrowS/fibernet';
const focus = 'CPU training contracts (Python 3.12)';
const names = {
  'ci.yml': ['ubuntu-latest', 'macos-latest', 'windows-latest'].flatMap(os =>
    ['3.9', '3.10', '3.11', '3.12'].map(py => `test (${os}, ${py})`)).concat(focus),
  'mcp.yml': ['linux-stdio']
};

function run(workflow, id, fields = {}) {
  return {
    id, head_sha: sha, head_branch: 'main', event: 'push',
    path: '.github/workflows/' + workflow, repository: { full_name: repoName },
    status: 'completed', conclusion: 'success', run_attempt: 2, ...fields
  };
}

function jobs(workflow) {
  return names[workflow].map((name, i) => ({
    id: i + 10, name, head_sha: sha, status: 'completed', conclusion: 'success',
    steps: [{
      name: name === focus ? 'Verify CPU runtime and run focused training contracts without skips'
        : name === 'linux-stdio' ? 'Run bounded complete adapter suite'
        : name.includes('windows-latest') ? 'Run tests (Windows)' : 'Run tests (Unix)',
      status: 'completed', conclusion: 'success'
    }]
  }));
}

function fixture({ filtered, recent = () => [], returnedJobs, ref = sha, advance = 30000 } = {}) {
  const ci = run('ci.yml', 90);
  const mcp = run('mcp.yml', 91);
  const reads = { recent: [], jobs: [], filtered: [], main: 0, info: [] };
  const outputs = {};
  let now = 0;
  const actions = {
    listJobsForWorkflowRun() {},
    async listWorkflowRuns(input) {
      reads.filtered.push(input);
      const values = filtered ? filtered(input.workflow_id, reads.main) : [input.workflow_id === 'ci.yml' ? ci : mcp];
      return { data: { workflow_runs: values, total_count: values.length } };
    },
    async listWorkflowRunsForRepo(input) {
      reads.recent.push(input);
      const values = recent(reads.main);
      return { data: { workflow_runs: values, total_count: 4000 } };
    }
  };
  const github = {
    rest: { actions, git: { async getRef() { reads.main++; return { data: { object: { sha: ref } } }; } } },
    async paginate(action, input) {
      assert.equal(action, actions.listJobsForWorkflowRun);
      assert.equal(input.filter, 'latest');
      reads.jobs.push(input.run_id);
      return returnedJobs ? returnedJobs(input.run_id) : jobs(input.run_id === 91 ? 'mcp.yml' : 'ci.yml');
    }
  };
  const context = { sha, eventName: 'push', repo: { owner: 'GellmanSparrowS', repo: 'fibernet' },
    payload: { repository: { full_name: repoName } } };
  const core = { setOutput: (k, v) => { outputs[k] = JSON.parse(v); }, info: v => reads.info.push(v) };
  const executeFixture = () =>
    execute(github, context, core, { env: {} }, { now: () => now }, callback => { now += advance; callback(); });
  return { outputs, reads, executeFixture, github, context };
}

test('filtered and repository views verify both CI suites', async () => {
  const f = fixture();
  await f.executeFixture();
  assert.equal(f.reads.recent.length, 1);
  assert.deepEqual(f.reads.jobs, [90, 91]);
  assert.equal(f.outputs.checks['ci.yml'].jobs.length, 13);
  assert.equal(f.outputs.checks['mcp.yml'].jobs.length, 1);
});

test('one bounded unfiltered snapshot recovers both exact push runs', async () => {
  const f = fixture({ filtered: () => [], recent: () => [
    run('ci.yml', 80), run('ci.yml', 99, { head_sha: 'b'.repeat(40) }),
    run('ci.yml', 90), run('mcp.yml', 91),
    run('ci.yml', 100, { event: 'pull_request' }),
    run('mcp.yml', 101, { repository: { full_name: 'someone-else/fibernet' } }),
    run('mcp.yml', 102, { head_branch: 'feature' }),
    run('other.yml', 103)
  ] });
  await f.executeFixture();
  assert.deepEqual(f.reads.recent, [{ owner: 'GellmanSparrowS', repo: 'fibernet', per_page: 100 }]);
  assert.deepEqual(f.reads.jobs, [90, 91]);
  assert.equal(f.outputs.checks['ci.yml'].id, 90);
});

test('newest exact failure is not replaced with an earlier passing run', async () => {
  const f = fixture({ filtered: () => [], recent: () => [
    run('ci.yml', 90), run('ci.yml', 92, { conclusion: 'failure' }), run('mcp.yml', 91)
  ] });
  await assert.rejects(f.executeFixture, /ci\.yml: failure/);
  assert.deepEqual(f.outputs, {});
  assert.deepEqual(f.reads.jobs, []);
});

test('wrong hash, branch, event, repository or path cannot stand in for CI', async () => {
  const f = fixture({ filtered: () => [], advance: 310000, recent: () => [
    run('ci.yml', 81, { head_sha: 'b'.repeat(40) }),
    run('ci.yml', 82, { head_branch: 'feature' }),
    run('ci.yml', 83, { event: 'pull_request' }),
    run('ci.yml', 84, { repository: { full_name: 'fork/fibernet' } }),
    run('mcp.yml', 91)
  ] });
  await assert.rejects(f.executeFixture, /Missing exact-SHA ci\.yml/);
  assert.deepEqual(f.reads.jobs, [91]);
  assert.deepEqual(f.outputs, {});
});

test('in-progress exact fallback waits and re-reads until both are complete', async () => {
  const f = fixture({ filtered: () => [], recent: pass => [
    run('ci.yml', 90, pass === 1 ? { status: 'in_progress', conclusion: null } : {}),
    run('mcp.yml', 91)
  ] });
  await f.executeFixture();
  assert.equal(f.reads.recent.length, 2);
  assert.deepEqual(f.reads.jobs, [91, 90, 91]);
  assert.equal(f.outputs.checks['ci.yml'].id, 90);
});

test('a matching run still needs exact test steps, not only a green status', async () => {
  const f = fixture({ filtered: () => [], recent: () => [run('ci.yml', 90), run('mcp.yml', 91)],
    returnedJobs: id => id === 90 ? jobs('ci.yml').map(job => job.name === focus ? { ...job, steps: [] } : job)
      : jobs('mcp.yml') });
  await assert.rejects(f.executeFixture, /Required test step did not succeed/);
  assert.deepEqual(f.outputs, {});
});

test('an older exact filtered success cannot hide a newer repository failure', async () => {
  const f = fixture({ recent: () => [
    run('ci.yml', 93, { conclusion: 'failure' }), run('mcp.yml', 91)
  ] });
  await assert.rejects(f.executeFixture, /ci\.yml: failure/);
  assert.deepEqual(f.reads.jobs, []);
  assert.deepEqual(f.outputs, {});
});

test('a new attempt for the same run must finish, even when the filtered view is green', async () => {
  const f = fixture({ recent: pass => [
    run('ci.yml', 90, { run_attempt: 3,
      ...(pass === 1 ? { status: 'in_progress', conclusion: null } : {}) }),
    run('mcp.yml', 91)
  ] });
  await f.executeFixture();
  assert.deepEqual(f.reads.jobs, [91, 90, 91]);
  assert.equal(f.outputs.checks['ci.yml'].attempt, 3);
});

test('disagreeing status views for the same attempt cannot prematurely authorize', async () => {
  const f = fixture({ recent: pass => [
    run('ci.yml', 90, pass === 1 ? { status: 'in_progress', conclusion: null } : {}),
    run('mcp.yml', 91)
  ] });
  await f.executeFixture();
  assert.deepEqual(f.reads.jobs, [91, 90, 91]);
  assert.equal(f.outputs.checks['ci.yml'].attempt, 2);
});

test('terminal failure in either view wins for the same exact attempt', async () => {
  const f = fixture({ recent: () => [run('ci.yml', 90, { conclusion: 'cancelled' })] });
  await assert.rejects(f.executeFixture, /ci\.yml: cancelled/);
  assert.deepEqual(f.reads.jobs, []);
  assert.deepEqual(f.outputs, {});
});

test('main moving prevents lookup and release', async () => {
  const f = fixture({ ref: 'b'.repeat(40) });
  await assert.rejects(f.executeFixture, /Main advanced; release is stale/);
  assert.deepEqual(f.reads.filtered, []);
  assert.deepEqual(f.outputs, {});
});

const crypto = require('node:crypto');
const expectedChecks = Object.fromEntries(Object.entries(names).map(([workflow], i) =>
  [workflow, { id: 90 + i, attempt: 2, jobs: jobs(workflow).map(job => job.id) }]
));
function publishFixture(options = {}, mutate = () => {}) {
  const f = fixture(options);
  const version = '4.70.0';
  const filenames = ['fibernet-' + version + '-py3-none-any.whl', 'fibernet-' + version + '.tar.gz'];
  const checks = structuredClone(expectedChecks);
  const contents = Object.fromEntries(filenames.map(name => [name, Buffer.from(name)]));
  const manifest = { version, sha, files: Object.fromEntries(
    filenames.map(name => [name, crypto.createHash('sha256').update(contents[name]).digest('hex')])
  ) };
  mutate({checks, contents, manifest});
  const fs = {
    readdirSync(path) { assert.equal(path, 'dist'); return filenames.slice(); },
    lstatSync(path) { return {isFile: () => Object.hasOwn(contents, path.slice(5))}; },
    readFileSync(path) { return contents[path.slice(5)]; }
  };
  const env = {
    PYPI_TOKEN_PRESENT: 'true', CHECKS: JSON.stringify(checks), MANIFEST: JSON.stringify(manifest),
    VERSION: version
  };
  let indexCalls = 0;
  const mockedIndex = async url => {
    assert.equal(url, 'https://pypi.org/pypi/fibernet/json');
    indexCalls++;
    return {ok: true, async json() { return {releases: {'4.69.0': []}}; }};
  };
  return {f, execute: () => executePublish(f.github, f.context, {env},
    name => { assert.ok(name === 'fs' || name === 'crypto'); return name === 'fs' ? fs : crypto; }, mockedIndex),
    indexCalls: () => indexCalls};
}

test('build and no-checkout preflight keep the same CI selection and evidence rules', () => {
  const shared = /\/\/ BEGIN identical release CI checks[\s\S]+?\/\/ END identical release CI checks/;
  assert.ok(shared.test(buildScript) && shared.test(publishScript));
  assert.equal(buildScript.match(shared)[0], publishScript.match(shared)[0]);
  const publishJob = text.split(/^  publish:\s*$/m)[1].split(/^  verify-published:\s*$/m)[0];
  assert.doesNotMatch(publishJob, /uses:\s*actions\/checkout@/);
});

test('publish preflight accepts the same audited jobs without the filtered index', async () => {
  const p = publishFixture({ filtered: () => [], recent: () => [run('ci.yml', 90), run('mcp.yml', 91)] });
  await p.execute();
  assert.deepEqual(p.f.reads.jobs, [90, 91]);
  assert.equal(p.f.reads.recent.length, 1);
  assert.equal(p.f.reads.main, 1);
  assert.equal(p.indexCalls(), 1);
});

test('publish preflight rejects a new active attempt after build', async () => {
  const p = publishFixture({ recent: () => [
    run('ci.yml', 90, {run_attempt: 3, status: 'in_progress', conclusion: null})
  ] });
  await assert.rejects(p.execute, /CI changed or is no longer successful/);
  assert.equal(p.indexCalls(), 0);
});

test('publish preflight rejects a newer exact green run, not from the accepted build', async () => {
  const p = publishFixture({ recent: () => [run('ci.yml', 94)] });
  await assert.rejects(p.execute, /CI changed or is no longer successful/);
  assert.deepEqual(p.f.reads.jobs, []);
  assert.equal(p.indexCalls(), 0);
});

test('publish preflight requires the exact set and order of named job IDs', async () => {
  const p = publishFixture({}, ({checks}) => { checks['ci.yml'].jobs.fill(checks['ci.yml'].jobs[0]); });
  await assert.rejects(p.execute, /Required jobs changed/);
  assert.equal(p.indexCalls(), 0);
});

test('publish preflight still rejects altered bytes before checking PyPI', async () => {
  const p = publishFixture({}, ({contents}) => {
    const name = Object.keys(contents)[0];
    contents[name] = Buffer.from('altered content');
  });
  await assert.rejects(p.execute, /Distribution changed/);
  assert.equal(p.indexCalls(), 0);
});

test('publish preflight still checks main after CI and artifact verification', async () => {
  const p = publishFixture({ref: 'b'.repeat(40)});
  await assert.rejects(p.execute, /Main advanced; release is stale/);
  assert.equal(p.indexCalls(), 1);
});
