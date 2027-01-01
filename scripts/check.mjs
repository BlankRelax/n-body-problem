// Opens the web build in a headless browser and fails on anything a visitor's
// console would show.
//
//   node scripts/build.mjs && node scripts/check.mjs
//
// dist/ and dist-single/ are served over HTTP on a port of the machine's
// choosing (a module script and a WebAssembly fetch will not load from
// file://), and each page is opened in Playwright's Chromium:
//
//   dist/index.html                 the static site, module and bindings fetched
//   dist-single/n-body-problem.html the one-file build, the module inlined
//
// A page passes when the simulator is up, that is `start(container)` has
// resolved (the container then carries the class `nbody-host`), its canvas
// has a size and a screenshot shows the interface drawn on it; when the
// picture has changed after a second of running (space starts the run, so
// the keyboard reaches the canvas and the integration loop is live); and
// when nothing has been written to the console at the error or warning
// level, no exception has gone uncaught and no request has failed or been
// answered with a 4xx or 5xx. Warnings count too: the generated bindings
// print a deprecation notice as a warning when they are called the old way,
// and a page that is clean today should stay so. The one exception is a
// performance note from the GPU driver ("GPU stall due to ReadPixels"): a
// headless browser without a GPU reads the WebGL canvas back to the
// processor to composite it and says so, which tells nothing about the page.
//
// On the static site, whose module the page can import again, the check
// then calls the module's `stop()` and `start()` as a page that swaps its
// content in place does (the website embeds the build that way, and React
// in development mounts, unmounts and mounts again): `stop()` must take
// the canvas, the container's classes and eframe's keyboard relay down and
// leave the container empty, two `start`s made at once must leave exactly
// one simulator, and that one must run as the first did. The one-file page
// inlines its module and cannot be asked.
//
// WINDOW=<width>x<height> opens the pages at that size instead of the
// 1280×720 of Playwright's default window: `WINDOW=390x844` is a phone
// held upright, where the side panels start hidden and the top bar wraps
// onto several rows, and the same checks apply.
//
// Needs Playwright with its Chromium (`npm install playwright && npx
// playwright install chromium` where they are not installed already).

import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

// Loaded the CommonJS way, which finds a Playwright installed globally (or
// named in NODE_PATH) as well as one in a node_modules beside this script;
// an `import` from a bare specifier would look beside the script only.
const { chromium } = createRequire(import.meta.url)('playwright');

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const SITES = {
  '/': join(ROOT, 'dist'),
  '/single/': join(ROOT, 'dist-single'),
};
// `module` is the URL the page's own script imported the bindings from;
// importing it again gives the same instance, whose `stop` and `start`
// act on the simulator the page started.
const PAGES = [
  { url: '/index.html', label: 'dist/index.html', module: '/pkg/nbody_gui.js' },
  { url: '/single/n-body-problem.html', label: 'dist-single/n-body-problem.html' },
];
// The window the pages are opened in: WINDOW=<width>x<height>, or
// Playwright's default.
const WINDOW = (process.env.WINDOW ?? '1280x720').match(/^(\d+)x(\d+)$/);
if (!WINDOW) {
  console.error(`WINDOW must be <width>x<height>, such as 390x844, not ${JSON.stringify(process.env.WINDOW)}`);
  process.exit(2);
}
const VIEWPORT = { width: Number(WINDOW[1]), height: Number(WINDOW[2]) };
// How long the simulator may take to start on a cold, slow machine: the
// browser compiles the module on the way in.
const START_TIMEOUT_MS = 90_000;
// How long the simulation runs, for errors that come with the first steps
// and for the picture to change.
const RUN_MS = 1_500;
// Shares of the screenshot that must differ from a blank canvas, and must
// have changed over the run: the interface covers nearly half of it, and a
// second of the Solar System moves the inner planets and the clock.
const MIN_DRAWN = 0.01;
const MIN_MOVED = 0.0005;
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

for (const dir of Object.values(SITES)) {
  if (!existsSync(dir)) {
    console.error(`${dir} is missing: run \`node scripts/build.mjs\` first`);
    process.exit(2);
  }
}

// --- a static file server for the two build directories --------------------------
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  const prefix = Object.keys(SITES)
    .filter((p) => path.startsWith(p))
    .sort((a, b) => b.length - a.length)[0];
  const root = SITES[prefix];
  // Resolve inside the directory only: a `..` in the path must not leave it.
  const file = resolve(root, '.' + normalize('/' + path.slice(prefix.length)));
  if (!file.startsWith(root + sep) || !existsSync(file) || !statSync(file).isFile()) {
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end(`not found: ${path}`);
    return;
  }
  res.writeHead(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream', 'Cache-Control': 'no-store' });
  createReadStream(file).pipe(res);
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const origin = `http://127.0.0.1:${server.address().port}`;

// Compare two screenshots in the page (the browser decodes the PNGs): the
// share of the first that differs from its top-left pixel, and the share
// that differs between the two.
async function compare(page, before, after) {
  return page.evaluate(
    async ([a, b]) => {
      const pixels = async (data) => {
        const img = new Image();
        img.src = `data:image/png;base64,${data}`;
        await img.decode();
        const c = document.createElement('canvas');
        c.width = img.width;
        c.height = img.height;
        const ctx = c.getContext('2d');
        ctx.drawImage(img, 0, 0);
        return ctx.getImageData(0, 0, c.width, c.height).data;
      };
      const [pa, pb] = [await pixels(a), await pixels(b)];
      const differs = (p, i, r, g, bl) => Math.abs(p[i] - r) + Math.abs(p[i + 1] - g) + Math.abs(p[i + 2] - bl) > 24;
      let drawn = 0;
      let moved = 0;
      for (let i = 0; i < pa.length; i += 4) {
        drawn += differs(pa, i, pa[0], pa[1], pa[2]);
        moved += differs(pb, i, pa[i], pa[i + 1], pa[i + 2]);
      }
      return { drawn: drawn / (pa.length / 4), moved: moved / (pa.length / 4) };
    },
    [before, after],
  );
}

// --- the browser ------------------------------------------------------------------
const browser = await chromium.launch();
let failures = 0;
try {
  for (const { url, label, module } of PAGES) {
    const page = await browser.newPage({ viewport: VIEWPORT });
    const problems = [];
    const seen = [];
    page.on('console', (msg) => {
      seen.push(`${msg.type()}: ${msg.text()}`);
      const driverNote = /GL Driver Message \([^)]*Performance/.test(msg.text());
      if ((msg.type() === 'error' || msg.type() === 'warning') && !driverNote) {
        problems.push(`console.${msg.type()}: ${msg.text()}`);
      }
    });
    page.on('pageerror', (err) => problems.push(`uncaught: ${err.message}`));
    page.on('requestfailed', (req) => problems.push(`request failed: ${req.url()} (${req.failure()?.errorText})`));
    page.on('response', (resp) => {
      if (resp.status() >= 400) {
        problems.push(`HTTP ${resp.status()}: ${resp.url()}`);
      }
    });

    // Waits for the simulator to be up, lets its first frames draw, runs
    // it for a moment and measures the picture: how much of the screenshot
    // the interface covers, and how much of it the run changed.
    const exercise = async () => {
      // Up: `start()` has resolved and the first frame has sized the canvas.
      // Given up: the page's own fallback text stands where the canvas was.
      await page.waitForFunction(
        () => {
          const game = document.getElementById('game');
          const canvas = game?.querySelector(':scope > canvas.nbody-canvas');
          const up = game?.classList.contains('nbody-host') && canvas instanceof HTMLCanvasElement && canvas.width > 0 && canvas.height > 0;
          return up || (!canvas && (game?.textContent ?? '').trim() !== '');
        },
        null,
        { timeout: START_TIMEOUT_MS },
      );
      const canvas = page.locator('#game.nbody-host > canvas.nbody-canvas');
      if ((await canvas.count()) === 0) {
        throw new Error('the simulator did not start');
      }
      const upAt = Date.now();
      // Let the first frames draw, then run the simulation for a moment:
      // space toggles run and pause once the canvas has the keyboard.
      await page.waitForTimeout(RUN_MS / 3);
      const before = (await page.screenshot()).toString('base64');
      const box = await canvas.boundingBox();
      await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
      await page.keyboard.press('Space');
      await page.waitForTimeout(RUN_MS);
      const after = (await page.screenshot()).toString('base64');
      const size = await canvas.evaluate((c) => ({ width: c.width, height: c.height }));
      return { upAt, size, ...(await compare(page, before, after)) };
    };

    const started = Date.now();
    let summary = '';
    try {
      await page.goto(origin + url, { waitUntil: 'load' });
      const { upAt, size, drawn, moved } = await exercise();
      const startup = (upAt - started) / 1000;
      if (drawn < MIN_DRAWN) {
        problems.push(`the canvas shows one flat colour: ${(100 * drawn).toFixed(2)}% of the screenshot differs from its corner`);
      }
      if (moved < MIN_MOVED) {
        problems.push(`the picture did not change over ${RUN_MS} ms of running: ${(100 * moved).toFixed(3)}% of the pixels differ`);
      }
      summary = `window ${VIEWPORT.width}×${VIEWPORT.height}, canvas ${size.width}×${size.height}, up after ${startup.toFixed(
        1,
      )} s, ${(100 * drawn).toFixed(0)}% drawn, ${(100 * moved).toFixed(2)}% changed over ${RUN_MS} ms of running`;
      if (module) {
        // The embedding contract: `stop()` takes everything down and
        // leaves the container as it was, ready for the page's own text...
        const stopped = await page.evaluate(async (url) => {
          const { stop } = await import(url);
          stop();
          const game = document.getElementById('game');
          return {
            canvases: game.querySelectorAll('canvas').length,
            host: game.classList.contains('nbody-host'),
            fill: game.classList.contains('nbody-fill'),
            inputs: document.querySelectorAll('body > input').length,
            text: game.textContent.trim(),
          };
        }, module);
        if (stopped.canvases !== 0 || stopped.host || stopped.fill || stopped.inputs !== 0 || stopped.text !== '') {
          problems.push(`stop() left something behind: ${JSON.stringify(stopped)}`);
        }
        // ...and `start` brings the simulator back, one of it for two
        // calls made at once, as a page that mounts twice makes them.
        const restarted = await page.evaluate(async (url) => {
          const { start } = await import(url);
          const game = document.getElementById('game');
          await Promise.all([start(game), start(game)]);
          return { canvases: game.querySelectorAll('canvas').length, host: game.classList.contains('nbody-host') };
        }, module);
        if (restarted.canvases !== 1 || !restarted.host) {
          problems.push(`start() after stop() did not leave one simulator: ${JSON.stringify(restarted)}`);
        }
        const again = await exercise();
        if (again.moved < MIN_MOVED) {
          problems.push(
            `the picture did not change over ${RUN_MS} ms of running after stop() and start(): ${(100 * again.moved).toFixed(3)}% of the pixels differ`,
          );
        }
        summary += `, running again after stop() and start() (${(100 * again.moved).toFixed(2)}% changed)`;
      }
    } catch (err) {
      const text = await page.locator('#game').textContent().catch(() => '');
      problems.push(`${err.message.split('\n')[0]}${text?.trim() ? ` (the page says: ${text.trim()})` : ''}`);
    }
    await page.close();

    if (problems.length === 0) {
      console.log(`ok    ${label}: ${summary}, ${seen.length} console message${seen.length === 1 ? '' : 's'}`);
    } else {
      failures += 1;
      console.log(`FAIL  ${label}${summary ? `: ${summary}` : ''}`);
      for (const p of problems) {
        console.log(`      ${p}`);
      }
      for (const s of seen) {
        console.log(`      (console) ${s}`);
      }
    }
  }
} finally {
  await browser.close();
  server.close();
}
process.exit(failures === 0 ? 0 : 1);
