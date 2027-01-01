"""Check displayed curves against the Python study and exercise the offline interactive report."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


_BROWSER = r"""
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
 args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1400,height:900}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  await page.goto(pathToFileURL(resolve(process.env.STUDY,'index.html')).href);
  assert.deepEqual(errors,[]);
  assert.equal(await page.locator('#score tbody tr').count(),3);
  assert.equal(await page.locator('#all tbody tr').count(),35);
  assert.equal(await page.locator('#grades tbody tr').count(),11);
  assert.equal(await page.locator('#sheets img').count(),3);
  await page.evaluate(()=>{
    const compare=(a,b,where)=>{
      if(!a||a.length!==b.length||a.some((v,i)=>!(Math.abs(v-b[i])<1e-8)))throw Error(where+' '+a+' vs '+b);
    };
    for(const [grade,v] of Object.entries(D.settings)){
      for(const [k,m] of Object.entries(D.models)){
        const tools=toneTools(D,grade,k), row=m.looks[grade],context=grade+' '+k;
        const physical=[v.input_low_midtones_ev,v.shadow_contrast];
        compare(tools.encode(...physical),row.start,context);
        compare(tools.decode(...row.start),physical,context);
        compare(tools.bounds(...row.start).flat(),row.bounds.flat(),context);
        compare(tools.decode(0,0),[0,0],context);
        for(const e of row.edits){
          const point=tools.encode(...e.pair);
          compare(tools.decode(...point),e.pair,context);
          if(e.control==='toe')compare([point[0]],[row.start[0]],context);
        }
        const plot=tools.curve(...physical), expected=D.probes[grade];
        compare(expected.input.map(x=>plot(x)[0]),expected.output,context);
        for(const ev of [-13,-9,-6,-2,1]){
          const [out,slope]=plot(ev);
          const {fl,gamma,white_response}=D.calibration;
          const native=e=>{
            const t=(fl*2**e)**.42/27.13;
            return 100*(t/(1+t)/white_response)**gamma;
          };
          const diff=(native(plot(ev+1e-6)[0])-native(plot(ev-1e-6)[0]))/(native(ev+1e-6)-native(ev-1e-6));
          if(!(slope>0&&Math.abs(diff-slope)<1e-5*(1+slope)))throw Error('Slope mismatch at '+context);
        }
      }
    }
  });
  await page.selectOption('#look','evm2-rgc-5219-evp2-rgc-2383fix');
  await page.locator('#steps button').last().click();
  assert.match(await page.locator('#blocked2').innerText(),/Outside/);
  assert(!await page.locator('#blocked1').innerText());
  await page.click('#neutral');
  assert(await page.evaluate(()=>states.every(s=>s.coords.every(n=>!n))));
  await page.click('#reset');
  await page.selectOption('#mode','slope');
  await page.selectOption('#mode','tone');
  await page.selectOption('#pick1','fixed-tangent-1.5');
  const before=await page.locator('#phys1').innerText();
  await page.locator('#s10').press('ArrowLeft');
  assert.notEqual(before,await page.locator('#phys1').innerText());
  await page.selectOption('#scene-look','evm2-rgc-5219-evp2-rgc-2383fix');
  assert.equal(await page.locator('#sheets img').count(),2);
  await page.selectOption('#frame','1');
  await page.selectOption('#edit','Toe -0.25');
  await page.waitForFunction(()=>document.querySelectorAll('#sheets img').length===3 &&
    [...document.querySelectorAll('#sheets img')].every(i=>i.complete&&i.naturalWidth>0));
  await page.setViewportSize({width:390,height:820});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=390));
  assert.deepEqual(errors,[]);
} finally {await browser.close()}
"""


class TestReport(unittest.TestCase):
    def test_frozen(self):
        root = Path(os.environ["STUDY"])
        data = json.loads((root / "report.json").read_bytes())
        self.assertEqual(len(data["models"]), 35)
        self.assertEqual(data["models"][data["fixed"]]["family"], "fixed")
        self.assertEqual(data["models"][data["coupled"]]["family"], "coupled")
        self.assertEqual(len(data["scenes"]["frames"]), 18)
        replay = data["check"]["replay"]
        for metric in ["holdout", "validation"]:
            scores = replay["totals"][metric]["balanced"]["double"]
            for k in data["comparison"]:
                self.assertAlmostEqual(scores[k], scores["current"], places=11)
        for key in data["comparison"]:
            self.assertGreater(data["comparison"][key]["common_steps"], 0)
            self.assertLess(replay["inverse64"][key]["maximum"], 2.e-8)
        self.assertEqual(len({d["scene_edits"] for d in data["comparison"].values()}), 1)
        self.assertNotIn("candidates", data["scenes"])

    def test_browser(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER], env=env, timeout=90, check=True)
