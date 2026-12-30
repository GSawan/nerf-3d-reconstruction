// Optional GPU integration test. Run against a local Studio with the pinned
// model. Puppeteer is a test dependency only. No photos leave loopback.
const puppeteer = require('puppeteer');
const assert = require('node:assert/strict');

async function main(){
  const origin=process.env.NEO3D_TEST_ORIGIN || 'http://127.0.0.1:3010';
  const args=['--disable-background-networking','--no-first-run'];
  if(process.env.NEO3D_TEST_DISCRETE==='1') args.push('--force-high-performance-gpu','--force_high_performance_gpu');
  const browser=await puppeteer.launch({executablePath:process.env.NEO3D_TEST_BROWSER,headless:true,args});
  try {
    const page=await browser.newPage();
    await page.setViewport({width:1366,height:850});
    const failures=[];
    page.on('pageerror',e=>failures.push(e.message));
    await page.goto(origin);
    const lab=await page.$eval('a[href*="try/index"]',a=>a.href);
    await page.setRequestInterception(true);
    page.on('request',r=>{
      const url=new URL(r.url());
      const allowed=['blob:','data:'].includes(url.protocol)||(['127.0.0.1','localhost'].includes(url.hostname)&&['GET','HEAD'].includes(r.method()));
      if(!allowed)failures.push(r.method()+' '+url.origin);
      if(allowed)r.continue();else r.abort();
    });
    await page.goto(lab);
    await page.waitForFunction(()=>document.querySelector('#storage').textContent.includes('available on this computer'));
    console.log(await page.$eval('#device',d=>d.textContent));
    await page.setViewport({width:375,height:760});
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    await page.setViewport({width:1366,height:850});
    const photos=await page.$('#photos');
    await photos.uploadFile('docs/try/loader-40.webp','docs/try/loader-40.webp');
    await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Duplicate'));
    assert.ok(await page.$('#run:disabled'));
    const inputs=process.argv.slice(2);
    if(inputs.length) await photos.uploadFile(...inputs);
    else await page.click('#sample');
    await page.waitForSelector('#run:enabled');
    await page.click('#run');
    await page.waitForSelector('#cancel:not([hidden])');
    await page.click('#cancel');
    await page.waitForSelector('#run:enabled');
    assert.match(await page.$eval('#status',n=>n.textContent),/cancelled/);
    await page.click('#run');
    await page.waitForSelector('#viewport iframe, #status.error',{timeout:900000});
    assert.equal(await page.$('#status.error'),null,await page.$eval('#status',n=>n.textContent));
    const summary=await page.$eval('#metrics',n=>n.textContent);
    console.log(summary);
    const frame=await (await page.$('#viewport iframe')).contentFrame();
    await frame.waitForFunction(()=>document.querySelector('#status')?.hidden===true);
    const bytes=await page.$eval('#save',async a=>(await(await fetch(a.href)).blob()).size);
    const count=await frame.$eval('#stats',n=>Number(n.textContent.replace(/[^0-9]/g,'')));
    assert.ok(count>0);
    assert.equal(bytes,count*32);
    const canvas=await frame.$('canvas');
    const before=await canvas.screenshot();
    await page.mouse.move(690,450);await page.mouse.down();await page.mouse.move(950,450,{steps:12});await page.mouse.up();
    await new Promise(r=>setTimeout(r,500));
    const after=await canvas.screenshot();
    assert.ok(before.length>10000 && !Buffer.from(before).equals(Buffer.from(after)));
    await page.click('#again');
    assert.equal(await page.$('#viewport iframe'),null);
    assert.deepEqual(failures,[]);
    console.log('PASS selection, cancellation, retry, local-only computation, viewer, orbit, SPLAT bytes, reset');
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
