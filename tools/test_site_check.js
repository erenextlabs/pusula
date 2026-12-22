'use strict';
// Shows that site_check.js really catches faults: node tools/test_site_check.js
// It checks a temporary copy of site/ with a deliberately broken English page and first page. The error list must match
// exactly, so the other pages and the healthy parts of the broken ones also show that there are no false alarms.
// An unbroken copy must pass.
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync, spawn } = require('child_process');

const SITE = path.resolve(__dirname, '..', 'site');
const FAULTS = [
  '<script src="../assets/test-throws.js"></script>',
  '<script>window.testInline=1</script>',
  '<link rel="stylesheet" href="../assets/test-wide.css">',
  '<link rel="stylesheet" href="../assets/test-missing.css">',
  '<a href="/en/">address without /pusula/</a>',
  '<a href="../test-no-such-page/">x</a>',
  '<a href="https://erenextlabs.github.io/pusula/test-no-such-own/">x</a>',
  '<a href="../tr/#test-no-such-anchor">x</a>',
  '<a href="../brand">x</a>',
  '<!-- <p id="test-comment"> --><a href="#test-comment">x</a>',
  '<img src="../assets/test-damaged.png" alt="">',
  '<img src="../assets/test-missing.png" alt="">',
  '<div class="test-too-wide"></div>',
].join('');
// Pattern and how many lines it must match: 2 for faults seen at both widths, 1 for faults of the files themselves.
const EXPECTED = [
  [/^ERROR git: assets\/test-untracked\.txt is not tracked by git/, 1],
  [/^ERROR browser: \/pusula\/en\/ at \d+ px: test script error/, 2],
  [/^ERROR browser: \/pusula\/en\/ at \d+ px: Executing inline script violates .*Content Security Policy/, 2],
  [/^ERROR outside: \/pusula\/en\/ at \d+ px: asks another host: https:\/\/example\.com\/test/, 2],
  [/^ERROR outside: \/pusula\/en\/ at \d+ px: opens a socket: wss:\/\/example\.com\/test/, 2],
  [/^ERROR address: \/pusula\/en\/ at \d+ px: \/pusula\/assets\/test-missing\.css answers 404/, 2],
  [/^ERROR address: \/pusula\/en\/ at \d+ px: \/pusula\/assets\/test-missing\.png answers 404/, 2],
  [/^ERROR image: \/pusula\/en\/: \/pusula\/assets\/test-damaged\.png is not a readable image/, 1],
  [/^ERROR image: \/pusula\/en\/ at \d+ px: \.\.\/assets\/test-damaged\.png does not show/, 2],
  [/^ERROR image: \/pusula\/en\/ at \d+ px: \.\.\/assets\/test-missing\.png does not show/, 2],
  [/^ERROR overflow: \/pusula\/en\/ at \d+ px: page is \d+ px wider than the screen, see div\.test-too-wide/, 2],
  [/^ERROR link: \/pusula\/en\/: link points to \/pusula\/assets\/test-missing\.css, which answers 404/, 1],
  [/^ERROR link: \/pusula\/en\/: img points to \/pusula\/assets\/test-missing\.png, which answers 404/, 1],
  [/^ERROR link: \/pusula\/en\/: a points to \/en\/, which answers 404/, 1],
  [/^ERROR link: \/pusula\/en\/: a points to \/pusula\/test-no-such-page\/, which answers 404/, 1],
  [/^ERROR link: \/pusula\/en\/: a points to \/pusula\/test-no-such-own\/, which answers 404/, 1],
  [/^ERROR link: \/pusula\/en\/: a points to \/pusula\/tr\/#test-no-such-anchor, but that anchor does not exist/, 1],
  [/^ERROR link: \/pusula\/en\/: a points to \/pusula\/brand, which answers 301/, 1],
  [/^ERROR link: \/pusula\/en\/: a points to \/pusula\/en\/#test-comment, but that anchor does not exist/, 1],
  [/^ERROR link: \/pusula\/assets\/test-wide\.css: url\(\) points to \/pusula\/assets\/test-missing-background\.png, which answers 404/, 1],
  [/^ERROR redirect: \/pusula\/: a browser in this language ends at \/pusula\/#results, not at \/pusula\/(tr|en)\/#results/, 3],
];

function breakSite(site) {
  const edit = (name, from, to) => {
    const file = path.join(site, name), text = fs.readFileSync(file, 'utf8');
    assert.strictEqual(text.split(from).length, 2, `${name} no longer has the one place this test breaks: ${from}`);
    fs.writeFileSync(file, text.replace(from, () => to));
  };
  edit('en/index.html', '</main>', FAULTS + '</main>');
  // Lets the page try another host, as a loosened policy would.
  edit('en/index.html', "img-src 'self'", "connect-src 'self' https://example.com wss://example.com; img-src 'self'");
  edit('index.html', ' data-root="1"', '');
  const asset = (name, text) => fs.writeFileSync(path.join(site, 'assets', name), text);
  asset('test-throws.js', 'fetch("https://example.com/test").catch(() => {});new WebSocket("wss://example.com/test");throw new Error("test script error");');
  asset('test-damaged.png', 'not an image');
  asset('test-wide.css', '/* url(test-comment.png) */@keyframes test-grow{to{width:1700px}}.test-too-wide{width:4px;height:4px;animation:test-grow 1ms 60s forwards}.test-unused{background:url("test-missing-background.png")}');
}

let child;
function run(site, out) {
  return new Promise(resolve => {
    child = spawn(process.execPath, [path.join(__dirname, 'site_check.js'), '--site', site, '--out', out]);
    let text = '';
    child.stdout.on('data', data => { text += data; });
    child.stderr.on('data', data => { text += data; });
    child.on('close', code => resolve({ code, text, lines: text.trim().split('\n') }));
  });
}

(async () => {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'site_check_'));
  const clean = () => fs.rmSync(temp, { recursive: true, force: true });
  // Stopped halfway: stop the check too and leave nothing behind.
  for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => { child?.once('close', () => { clean(); process.exit(1); }); child?.kill(); });
  try {
    const broken = path.join(temp, 'site');
    fs.cpSync(SITE, broken, { recursive: true });
    const good = await run(broken, path.join(temp, 'shots'));
    console.log(good.text);
    assert.strictEqual(good.code, 0, 'the unbroken copy must pass');
    assert.match(good.text, /^PASSED: 0 errors, 4 pages, 8 page views, /);
    breakSite(broken);
    execFileSync('git', ['init', '-q', broken]);
    execFileSync('git', ['-C', broken, 'add', '-A']);
    fs.writeFileSync(path.join(broken, 'assets/test-untracked.txt'), 'x');
    const bad = await run(broken, path.join(temp, 'shots'));
    console.log(bad.text);
    assert.strictEqual(bad.code, 1, 'the broken copy must fail');
    EXPECTED.forEach(([pattern, times]) => assert.strictEqual(bad.lines.filter(line => pattern.test(line)).length, times, `lines for ${pattern}`));
    const extra = bad.lines.filter(line => line.startsWith('ERROR') && !EXPECTED.some(([pattern]) => pattern.test(line)));
    assert.deepStrictEqual(extra, [], 'false alarms:\n' + extra.join('\n'));
    console.log(`OK: all ${EXPECTED.length} expected errors caught, no false alarm.`);
  } finally {
    clean();
  }
})().catch(error => { console.error(`FAILED: ${error.message}`); process.exitCode = 1; });
