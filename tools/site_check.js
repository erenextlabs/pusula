'use strict';
// Opens every page of site/ in a real browser before a change counts as done. One command: node tools/site_check.js
// It fails (exit code 1) on: a browser error, a broken internal link or anchor, an image that does not load, a page wider
// than the screen, a request to another host, a wrong language redirect, a file that git does not track (it would be missing
// after publishing), and any own address that does not answer 200.
// Options: --site <folder>  --out <screenshot folder>  --widths 390,1440
// Needs Playwright with Chromium: npm install playwright && npx playwright install chromium (or NODE_PATH to an existing copy).
// Files are served under /pusula/ as on GitHub Pages, so an address without that part shows up as broken.
// Requests to other hosts never leave this machine (they get an empty answer).
const fs = require('fs');
const http = require('http');
const path = require('path');
const { spawnSync } = require('child_process');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const OWN = 'https://erenextlabs.github.io';
const HOME = '/pusula/';
const SHOTS = path.join(ROOT, '.cache', 'site_check');
const PORTS = Array.from({ length: 40 }, (_, i) => 20240 + i);
const VIEWS_AT_ONCE = 4;
const TYPES = { html: 'text/html; charset=utf-8', css: 'text/css', js: 'text/javascript', json: 'application/json', xml: 'application/xml', txt: 'text/plain; charset=utf-8', svg: 'image/svg+xml', png: 'image/png', jpg: 'image/jpeg', webp: 'image/webp', avif: 'image/avif', ico: 'image/x-icon', woff2: 'font/woff2', mp4: 'video/mp4', webm: 'video/webm' };

function options(argv) {
  const known = { site: path.join(ROOT, 'site'), out: SHOTS, widths: '390,1440' };
  for (let i = 0; i < argv.length; i += 2) {
    const name = argv[i].replace(/^--/, '');
    if (!Object.hasOwn(known, name) || argv[i + 1] === undefined) throw new Error(`Unknown or empty option: ${argv[i]}`);
    known[name] = argv[i + 1];
  }
  const widths = known.widths.split(',').map(Number);
  if (!widths.every(w => Number.isInteger(w) && w >= 200)) throw new Error(`Bad widths: ${known.widths}`);
  return { site: path.resolve(known.site), out: path.resolve(known.out), widths };
}

// Answers like GitHub Pages: a folder without the last slash redirects, /name also finds name.html, the rest is 404.
function serve(site) {
  const server = http.createServer((request, response) => {
    const missing = () => response.writeHead(404).end();
    let address;
    try { address = decodeURIComponent(new URL(request.url, OWN).pathname); } catch { return missing(); }
    if (address + '/' === HOME) return response.writeHead(301, { Location: HOME }).end();
    if (!address.startsWith(HOME)) return missing();
    let file = path.resolve(site, './' + address.slice(HOME.length));
    if (file !== site && !file.startsWith(site + path.sep)) return missing();
    if (fs.existsSync(file) && fs.statSync(file).isDirectory()) {
      if (!address.endsWith('/')) return response.writeHead(301, { Location: address + '/' }).end();
      file = path.join(file, 'index.html');
    } else if (address.endsWith('/')) return missing();
    else if (!fs.existsSync(file) && fs.existsSync(file + '.html')) file += '.html';
    if (!fs.existsSync(file)) return missing();
    response.writeHead(200, { 'Content-Type': TYPES[path.extname(file).slice(1).toLowerCase()] || 'application/octet-stream' });
    response.end(fs.readFileSync(file));
  });
  return new Promise((resolve, reject) => {
    const ports = [...PORTS];
    server.on('error', error => (error.code === 'EADDRINUSE' && ports.length ? server.listen(ports.shift(), '127.0.0.1') : reject(error)));
    server.on('listening', () => resolve({ server, base: `http://127.0.0.1:${server.address().port}` }));
    server.listen(ports.shift(), '127.0.0.1');
  });
}

function pagesOf(site) {
  return fs.readdirSync(site, { recursive: true }).map(name => name.split(path.sep).join('/'))
    .filter(name => name.endsWith('.html') && !name.split('/').some(part => part.startsWith('.')))
    .map(name => HOME + name.replace(/(^|\/)index\.html$/, '$1')).sort();
}

// Pages publishes the committed files only. A copy outside git (for example a prepared release) has nothing to compare.
function untrackedErrors(site) {
  const git = spawnSync('git', ['-C', site, 'ls-files', '--others', '-z', '.'], { encoding: 'utf8' });
  return git.status !== 0 ? [] : git.stdout.split('\0').filter(Boolean).map(name => ({ kind: 'git', page: '', detail: `${name} is not tracked by git, so it would be missing after publishing` }));
}

// Runs inside the page: scrolls to the end like a visitor, so lazy images load and entry animations run, then measures.
async function inspect(width) {
  const pause = ms => new Promise(done => setTimeout(done, ms));
  const root = document.documentElement;
  for (let y = 0; y < root.scrollHeight; y += Math.round(innerHeight * 0.8)) { scrollTo({ top: y, behavior: 'instant' }); await pause(60); }
  const shown = Array.from(document.images).filter(img => img.getClientRects().length);
  // Under load the browser can start a lazy image late, so the rest is asked for now and gets time to arrive.
  shown.forEach(img => { img.loading = 'eager'; });
  const until = Date.now() + 20000;
  while (shown.some(img => !img.complete) && Date.now() < until) await pause(50);
  await pause(700);
  // Jump to the end state of animations that have one, so a late one cannot hide an overflow. Endless ones refuse this.
  document.getAnimations().forEach(animation => { try { animation.finish(); } catch {} });
  scrollTo({ top: 0, behavior: 'instant' });
  await pause(100);
  const label = node => node.tagName.toLowerCase() + (node.id ? '#' + node.id : '') + Array.from(node.classList).map(name => '.' + name).join('');
  const over = Math.max(root.scrollWidth, document.body.scrollWidth) - width;
  let widest = null;
  if (over > 0) {
    // The deepest element that reaches the far right edge is the one to fix.
    for (const node of document.body.querySelectorAll('*')) {
      const right = node.getBoundingClientRect().right;
      if (right > width + 0.5 && (!widest || right >= widest.right)) widest = { right, name: label(node) };
    }
  }
  const links = [];
  const add = (node, value) => { if (value) links.push({ from: label(node), value: value.trim() }); };
  document.querySelectorAll('[href]').forEach(node => add(node, node.getAttribute('href')));
  document.querySelectorAll('[src]').forEach(node => add(node, node.getAttribute('src')));
  document.querySelectorAll('[poster]').forEach(node => add(node, node.getAttribute('poster')));
  document.querySelectorAll('[srcset]').forEach(node => node.getAttribute('srcset').split(',').forEach(part => add(node, part.trim().split(/\s+/)[0])));
  document.querySelectorAll('meta[property="og:image"],meta[property="og:url"],meta[name="twitter:image"]').forEach(node => add(node, node.content));
  return {
    over, widest: widest && widest.name, links, anchors: Array.from(document.querySelectorAll('[id]'), node => node.id),
    images: shown.filter(img => !img.complete || !img.naturalWidth).map(img => `${img.getAttribute('src') || label(img)} ${img.complete ? 'does not show' : 'did not arrive in 20 s'}`),
  };
}

// A tab that reports every browser error, failed address and request to another host.
async function openTab(browser, base, settings, report) {
  const context = await browser.newContext({ serviceWorkers: 'block', ...settings });
  await context.routeWebSocket(/./, socket => report('outside', `opens a socket: ${socket.url()}`));
  await context.route(url => url.origin !== base, route => {
    report('outside', `asks another host: ${route.request().url()}`);
    return route.fulfill({ status: 200, contentType: 'text/javascript', body: '' });
  });
  const tab = await context.newPage();
  tab.on('pageerror', error => report('browser', error.message));
  // Failed loads are reported below with their address, so the console copy of the same event is left out. A bad answer and
  // a request to another host are reported once, not again as a load that failed.
  const known = new Set();
  tab.on('console', message => { if (message.type() === 'error' && !message.text().startsWith('Failed to load resource')) report('browser', message.text()); });
  tab.on('requestfailed', request => request.url().startsWith(base + '/') && !known.has(request.url()) && report('address', `${request.url().replace(base, '')} did not load: ${request.failure()?.errorText}`));
  tab.on('response', response => { if (response.status() !== 200) known.add(response.url()) && report('address', `${response.url().replace(base, '')} answers ${response.status()}`); });
  return { context, tab };
}

async function visit(browser, base, page, width, out) {
  const errors = [];
  const report = (kind, detail) => errors.push({ kind, page, width, detail: detail.length > 220 ? detail.slice(0, 220) + '…' : detail });
  const phone = width < 700;
  const { context, tab } = await openTab(browser, base, { viewport: { width, height: phone ? 844 : 900 }, isMobile: phone, hasTouch: phone }, report);
  let links = [], anchors = [];
  try {
    // The first page sends visitors on to their language at once; without its script the page itself can be measured.
    if (page === HOME) await context.route('**/assets/site.js', route => route.fulfill({ status: 200, contentType: 'text/javascript', body: '' }));
    await tab.goto(base + page, { waitUntil: 'load' });
    const seen = await tab.evaluate(inspect, width);
    ({ links, anchors } = seen);
    if (seen.over > 0) report('overflow', `page is ${seen.over} px wider than the screen, see ${seen.widest || 'the page body'}`);
    seen.images.forEach(text => report('image', text));
    const name = page.slice(HOME.length).replace(/\.html$/, '').replace(/\/$/, '').replace(/\//g, '_') || 'home';
    await tab.screenshot({ path: path.join(out, `${name}_${width}.png`), fullPage: true, animations: 'disabled' });
  } catch (error) {
    report('browser', `the page could not be checked: ${error.message.split('\n')[0]}`);
  } finally {
    await context.close();
  }
  return { page, errors, links, anchors };
}

// The first page must send Turkish browsers to tr/ and all others to en/, and keep the anchor.
async function redirectErrors(browser, base) {
  const errors = [];
  await Promise.all([['tr-TR', 'tr/#results'], ['en-US', 'en/#results'], ['de-DE', 'en/#results']].map(async ([locale, wanted]) => {
    // The redirect cancels loads that the first page had already started; that is not a fault.
    const report = (kind, detail) => detail.endsWith('net::ERR_ABORTED') || errors.push({ kind, page: HOME, detail: `${detail} (${locale})` });
    const { context, tab } = await openTab(browser, base, { locale }, report);
    try {
      await tab.goto(base + HOME + '#results', { waitUntil: 'load' });
      await tab.waitForURL(base + HOME + wanted, { timeout: 5000 }).catch(() => report('redirect', `a browser in this language ends at ${tab.url().replace(base, '')}, not at ${HOME}${wanted}`));
    } catch (error) {
      report('browser', `the redirect could not be checked: ${error.message.split('\n')[0]}`);
    } finally {
      await context.close();
    }
  }));
  return errors;
}

// Every own address named by a page or a stylesheet must answer 200 itself, an anchor must exist on its page,
// and an image must be readable even when no page shows it (share images, icons, dark mode logos, CSS backgrounds).
async function linkErrors(browser, site, base, visits) {
  const errors = [], wanted = new Map();
  const want = (page, from, value) => {
    let url;
    try { url = new URL(value, base + page); } catch { errors.push({ kind: 'link', page, detail: `${from} has a bad address: ${value}` }); return; }
    // The same host also carries other projects; only addresses under /pusula/ are ours.
    if (url.origin !== base && !(url.origin === OWN && (url.pathname + '/').startsWith(HOME))) return;
    const key = url.pathname + url.search + url.hash;
    if (!wanted.has(key)) wanted.set(key, { page, from, url });
  };
  visits.forEach(({ page, links }) => links.forEach(({ from, value }) => want(page, from, value)));
  for (const name of fs.readdirSync(site, { recursive: true }).map(String).filter(name => name.endsWith('.css'))) {
    for (const [, value] of fs.readFileSync(path.join(site, name), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/url\(\s*['"]?([^'")]+)['"]?\s*\)/g)) if (!value.startsWith('data:')) want(HOME + name.split(path.sep).join('/'), 'url()', value);
  }
  const anchorsOf = new Map(visits.map(({ page, anchors }) => [page, anchors]));
  const answers = new Map(), images = new Map();
  for (const { page, from, url } of wanted.values()) {
    const address = url.pathname + url.search;
    if (!answers.has(address)) {
      const answer = await fetch(base + address, { redirect: 'manual' });
      await answer.arrayBuffer();
      answers.set(address, answer.status);
      if (answer.status === 200 && (answer.headers.get('content-type') || '').startsWith('image/')) images.set(address, page);
    }
    const status = answers.get(address);
    const anchors = anchorsOf.get(url.pathname.replace(/\/index\.html$/, '/')) || anchorsOf.get(url.pathname + '.html');
    let anchor = url.hash.slice(1);
    try { anchor = decodeURIComponent(anchor); } catch { /* a bare % stays as it is */ }
    if (status !== 200) errors.push({ kind: 'link', page, detail: `${from} points to ${address}, which answers ${status}` });
    else if (anchor && anchor !== 'top' && anchors && !anchors.includes(anchor)) errors.push({ kind: 'link', page, detail: `${from} points to ${address}#${anchor}, but that anchor does not exist` });
  }
  const tab = await browser.newPage();
  const unreadable = await tab.evaluate(list => Promise.all(list.map(address => new Promise(done => {
    const image = new Image();
    image.onload = () => done(null);
    image.onerror = () => done(address);
    image.src = address;
  }))), [...images.keys()].map(address => base + address));
  await tab.close();
  unreadable.filter(Boolean).map(address => address.slice(base.length)).forEach(address => errors.push({ kind: 'image', page: images.get(address), detail: `${address} is not a readable image` }));
  return { errors, count: answers.size };
}

async function check({ site, out, widths }) {
  const started = Date.now();
  const pages = pagesOf(site);
  if (!pages.length) throw new Error(`No pages in ${site}`);
  fs.mkdirSync(out, { recursive: true });
  // Old shots of removed pages go away, but only in our own folder; a folder given with --out is never cleaned.
  if (out === SHOTS) fs.readdirSync(out).filter(name => /_\d+\.png$/.test(name)).forEach(name => fs.unlinkSync(path.join(out, name)));
  const errors = untrackedErrors(site);
  const { server, base } = await serve(site);
  let browser, addresses = 0;
  try {
    // Names of other hosts do not resolve at all, a second lock behind the routes above.
    browser = await chromium.launch({ args: ['--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1'] });
    const queue = pages.flatMap(page => widths.map(width => [page, width]));
    const visits = [];
    await Promise.all(Array.from({ length: VIEWS_AT_ONCE }, async () => {
      while (queue.length) visits.push(await visit(browser, base, ...queue.shift(), out));
    }));
    visits.forEach(result => errors.push(...result.errors));
    if (pages.includes(HOME)) errors.push(...await redirectErrors(browser, base));
    const links = await linkErrors(browser, site, base, visits);
    errors.push(...links.errors);
    addresses = links.count;
  } finally {
    await browser?.close();
    server.closeAllConnections();
    server.close();
  }
  return { errors, pages: pages.length, views: pages.length * widths.length, addresses, seconds: (Date.now() - started) / 1000 };
}

async function main() {
  const wanted = options(process.argv.slice(2));
  const { errors, pages, views, addresses, seconds } = await check(wanted);
  const lines = new Set(errors.map(({ kind, page, width, detail }) => `ERROR ${kind}: ${[page, width && `${width} px`].filter(Boolean).join(' at ')}${page ? ': ' : ''}${detail}`));
  lines.forEach(line => console.log(line));
  console.log(`${lines.size ? 'FAILED' : 'PASSED'}: ${lines.size} errors, ${pages} pages, ${views} page views, ${addresses} own addresses, ${seconds.toFixed(1)} s. Screenshots: ${wanted.out}`);
  process.exitCode = lines.size ? 1 : 0;
}

if (require.main === module) main().catch(error => { console.error(`FAILED: ${error.message}`); process.exitCode = 1; });
module.exports = { check };
