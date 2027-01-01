// A Streamlit session requires a WebSocket. A GET of the HTML shell cannot run jobs.
const {chromium} = require('playwright-core');
const app = 'https://sport-ai-pro13-d5fjlmjy7eaag7awi55kjs.streamlit.app';
async function check() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || '/usr/bin/chromium',
    proxy: process.env.HTTPS_PROXY ? {server: process.env.HTTPS_PROXY} : undefined,
  });
  try {
    const page = await browser.newPage();
    const until = Date.now() + 8 * 60_000;
    let last = '', nextNavigation = 0, woke = false;
    while (Date.now() < until) {
      if (Date.now() >= nextNavigation) {
        nextNavigation = Date.now() + 90_000;
        await page.goto(app + '/?sportai_job=schedule', {waitUntil:'domcontentloaded', timeout:30000}).catch(()=>{});
      }
      if (!woke && new URL(page.url()).origin === app) {
        const wake = page.getByRole('button', {name:/^Yes, get this app back up!?$/i});
        if (await wake.isVisible()) {
          await wake.click({timeout:5000});
          woke = true;
        }
      }
      for (const frame of page.frames()) {
        if (new URL(frame.url()).origin !== app) continue;
        const text = await frame.locator('body').innerText({timeout:2500}).catch(()=>'');
        const status = text.match(/SPORTAI_JOB scan=(ready|pending|failed|disabled) prices=(ready|pending|failed|disabled)/);
        if (!status) continue;
        nextNavigation = Date.now() + 90_000;
        if (last !== status[0]) console.log(last = status[0]);
        if (status.includes('failed') || status.includes('disabled')) throw Error('worker unavailable');
        if (status[1] === 'ready' && status[2] === 'ready') return;
      }
      await page.waitForTimeout(5000);
    }
    throw Error('timeout');
  } finally {
    await browser.close();
  }
}
check().catch(() => {
  console.error('Could not confirm both workers. Check Streamlit deployment, restore and provider status.');
  process.exitCode = 1;
});
