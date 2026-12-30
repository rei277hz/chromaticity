"""Check both coordinate maps and every reported adjustment in an offline browser."""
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
  assert.equal(await page.locator('#screen tbody tr').count(),105);
  assert.equal(await page.locator('#details tbody tr').count(),12);
  assert.equal(await page.locator('#pairs tbody tr').count(),5);
  const blocked=await page.evaluate(()=>{
    function near(actual, expected, context){
      if(!actual||actual.length!==expected.length||actual.some((n,i)=>!(Math.abs(n-expected[i])<1e-8)))
        throw Error(context+' '+actual+' vs '+expected);
    }
    let blocked;
    for(const [grade,v] of Object.entries(D.settings)){
      for(const [key,m] of Object.entries(D.models)){
        const tool=jointTools(D,grade,key),row=m.looks[grade],context=grade+' '+key;
        const physical=[v.input_low_midtones_ev,v.shadow_contrast,v.midtone_contrast];
        near(tool.encode(...physical),row.start,context);
        near(tool.decode(...row.start),physical,context);
        near(tool.decode(0,0,row.start[2]),[0,0,row.start[2]],context);
        const bounds=tool.bounds(...row.start);
        if(bounds.some(([a,b],i)=>!(a<=row.start[i]+1e-10&&b>=row.start[i]-1e-10)))throw Error('Bad range '+context);
        const plot=tool.curve(...physical),probe=D.probes[grade];
        near(probe.input.map(ev=>plot(ev)[0]),probe.output,context);
        for(const M of [-3,-2.25,-1,2,2.75,3]){
          const point=[...row.start.slice(0,2),M];
          near(tool.encode(...tool.decode(...point)),point,context+' taper');
        }
        for(const e of row.edits){
          const p=tool.matched(row.start,e.control,e.step);
          if(!p)throw Error('Unexpectedly blocked '+context+' '+e.control+' '+e.step);
          near(tool.decode(...p),e.physical,context+' '+e.control+' '+e.step);
        }
        for(const [control,step] of row.blocked){
          if(tool.matched(row.start,control,step))throw Error('Missed limit '+context);
          blocked={key,grade,control,step};
        }
      }
    }
    return blocked;
  });
  if(blocked){
    await page.selectOption('#control',blocked.control);
    await page.selectOption('#look',blocked.grade);
    await page.selectOption('#pick0',blocked.key);
    await page.locator('#steps button').nth([-.5,-.25,.25,.5].indexOf(blocked.step)).click();
    assert.match(await page.locator('#warn0').innerText(),/Unavailable/);
  }
  await page.selectOption('#control','brightness');
  await page.selectOption('#look','reset');
  await page.locator('#steps button').last().click();
  assert(await page.evaluate(()=>states.every(s=>s.coords[0]>0)));
  await page.click('#zero');
  assert(await page.evaluate(()=>states.every(s=>!s.coords[0]&&!s.coords[1])));
  await page.click('#restore');
  await page.selectOption('#mode','slope');
  await page.selectOption('#mode','tone');
  await page.selectOption('#pick0','bounded-0-0-free');
  for(const n of [0,1,2]){
    const before=await page.locator('#phys0').innerText();
    await page.locator('#s0'+n).press('ArrowRight');
    assert.notEqual(before,await page.locator('#phys0').innerText());
  }
  await page.setViewportSize({width:390,height:820});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=390));
  assert.deepEqual(errors,[]);
} finally {await browser.close()}
"""


class TestReport(unittest.TestCase):
    def test_frozen(self):
        root = Path(os.environ["STUDY"])
        data = json.loads((root / "report.json").read_bytes())
        self.assertEqual(len(data["models"]), 102)
        self.assertEqual(set(data["references"]), {"current", "crossing-6"})
        self.assertEqual(len(data["settings"]), 11)
        self.assertNotIn("candidates", data["scenes"])
        counts = data["tables"]["pairs"][1:]
        self.assertEqual([sum(col) for col in list(zip(*counts))[1:]], [792, 39, 14, 9])
        self.assertEqual([row[0] for row in counts if row[-1]], ["Brightness / Lighter"])
        for key, row in data["models"].items():
            self.assertEqual(sum(len(r["edits"]) for r in row["looks"].values()) + row["summary"]["blocked"], 88)
            if any(key in pair for pair in data["finalists"].values()):
                self.assertEqual(row["failures"], [])
        for split in ("holdout", "validation"):
            scores = data["check"]["replay"]["totals"][split]["balanced"]["double"]
            self.assertEqual(scores["weight"], 1.)
            for key in data["check"]["replay"]["inverse64"]:
                self.assertAlmostEqual(scores[key], scores["current"], places=9)

    def test_browser(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER], env=env, timeout=90, check=True)
