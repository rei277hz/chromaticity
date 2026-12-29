"""Check the offline B12 preview against the actual chart operation."""
from html import escape
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, b12_capacity, b12_model, b12_view, chart


_CHECK = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e));
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(Error('External request'))});
  await page.goto(process.argv[1]);
  await page.evaluate(([cases,fits,atlasBytes])=>{
    const $=id=>document.getElementById(id);
    for(const slider of document.querySelectorAll('input[type=range]')){
      if(!slider.labels.length) throw Error('Missing slider label for '+slider.id);
    }
    function set(id,n){$(id).value=n; $(id).dispatchEvent(new Event('input',{bubbles:true}))}
    const example=fits[0][0]===null;
    if($('fit').options.length!==(example?0:fits.length)||$('choice').hidden!==example||$('original').hidden||
       $('source').textContent.includes('EXAMPLE')!==example) throw Error('Wrong comparison mode');
    if(!$('cost').textContent.includes(atlasBytes.toLocaleString('en-US')+' B')) throw Error('Wrong atlas size');
    function checkControls(strength,density){
      for(const [id,expected] of Object.entries({strength,knee:.65,limit:1,transition:1,density}))
        if(+$(id).value!==expected) throw Error('Wrong '+id+' on example/reset');
    }
    checkControls(1,.25);
    const ranges=n=>{$('range').value=n; $('range').dispatchEvent(new Event('change'))};
    const samples=()=>[$('readout').textContent,$('original-values').textContent].join('/');
    const originalView=samples(), polyline=$('ap1-chart').getAttribute('points');
    ranges(5000);
    if(originalView!==samples()||polyline===$('ap1-chart').getAttribute('points'))
      throw Error('HDR view should rescale the plots and preserve both outputs');
    for(const [row,[values,expected]] of cases.entries()){
      for(const [id,n] of Object.entries(values)){
        set(id,n);
        if(+$(id).value!==n) throw Error('Sample clipped at '+id+' '+n);
      }
      const capacityText=$('readout').textContent;
      const actual=capacityText.match(/-?\d+\.\d+/g).map(Number);
      if(actual.length!==expected.length||actual.some((v,i)=>Math.abs(v-expected[i])>.0051))
        throw Error('Chart mismatch '+actual+' vs '+expected);
      for(const [i,[label,outputs]] of fits.entries()){
        if(!example){
          $('fit').selectedIndex=i;
          $('fit').dispatchEvent(new Event('change'));
          if($('fit').selectedOptions[0].text!==label) throw Error('Wrong look '+label);
        }
        if($('readout').textContent!==capacityText) throw Error('Look changed the capacity sample');
        const original=$('original-values').textContent.match(/-?\d+\.\d+/g).slice(-2).map(Number);
        if(original.length!==2||original.some((v,k)=>Math.abs(v-outputs[row][k])>.0051))
          throw Error('Archived output mismatch '+label+' '+original+' vs '+outputs[row]);
        const dot=id=>$(id).querySelector('circle').outerHTML;
        if(dot('chart')!==dot('original-chart')) throw Error('Input axes differ');
      }
      if([...document.querySelectorAll('svg')].some(node=>/NaN|Infinity|undefined/.test(node.innerHTML))) throw Error('Invalid plot');
    }
    const hdr=samples();
    ranges(250);
    if(samples()!==hdr) throw Error('Narrowing the view clipped the HDR sample');
    const curves=()=>['knee-curve','limit-curve'].map(id=>$(id).getAttribute('points'));
    const reference=$('original-values').textContent;
    set('transition',0);
    const straight=curves();
    set('transition',1);
    if(curves().some((p,i)=>p===straight[i])) throw Error('Both contours must move');
    set('knee',1.99);
    if(+$('limit').value!==2) throw Error('Knee exceeds limit');
    set('limit',.01);
    if(+$('knee').value!==0) throw Error('Invalid limit');
    $('reset').click();
    checkControls(0,0);
    $('example').click();
    checkControls(1,.25);
    if($('original-values').textContent!==reference) throw Error('Capacity edits changed the reference');
  },JSON.parse(process.argv[2]));
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


def check_offline(sample=None):
    """Check the candidate with a supplied kernel and archived fits with the historical model."""
    model = None
    if "B12_REPORT" in os.environ:
        model = json.loads(Path(os.environ["B12_REPORT"]).read_text())["models"]["B12-001"]
    design = b12_model.Design.read(model["design"]) if model else b12_view.example_design()
    cases, points, fits = [], [], []
    for h, j, c, strength, knee, limit, t, density in [
            (30, 120, 220, 1., .65, 1., .75, .25), (108, -40, 190, .7, .45, .95, 1., 1.),
            (359, 88, 300, .9, 1.2, 1.5, .4, -1.), (0, 0, 0, 1., 0., 1., 1., 1.),
            (210, 205, 100, 1., .65, 1., 1., 0.), (0, 100, 50, 1., .5, 1., 0., -.5),
            (359.9, 333.3, 721.2, .9, .4, .95, 1., -.6), (360, -876.5, 1000, 1., .3, .9, .5, .7),
            (125.7, 5000, 8200.7, 1., .65, 1., 1., .25)]:
        angle = np.deg2rad(h)
        point = np.array([j, c * np.cos(angle), c * np.sin(angle)])
        points.append(point)
        values = dict(hue=h, ja=j, chroma=c, strength=strength, limit=limit, knee=knee,
                      transition=t, density=density)
        if sample is None:
            settings = b12_model.CapacityOutputSettings(strength, knee, limit, t, density)
            result = settings.apply_chart(point, design)
            k, l = b12_capacity.thresholds(h, j, knee, limit, t)
            expected = [b12_capacity.capacity(h, j), k, l, np.hypot(*result[1:]), result[0]]
        else:
            expected = sample(h, j, c, strength, knee, limit, t, density)
        cases.append((values, list(map(float, expected))))
    if model:
        archived = []
        for grade, weights in sorted(model["settings"].items()):
            for weight in ("photo", "uniform"):
                params = weights[weight]["output"]
                if params is not None:
                    archived.append((f"{grade} · {weight}", b12_model.OutputSettings(**params)))
        if len(archived) != 14:
            raise AssertionError("Expected both weightings of the seven B12-001 display looks")
    else:
        archived = [(None, b12_model.OutputSettings(1., .65, .25))]
    rgb = ap1_guard.decode(chart.close(np.asarray(points)))
    for label, controls in archived:
        mapped = chart.enter(controls.apply(rgb, design))
        expected = np.column_stack((np.hypot(*mapped[:, 1:].T), mapped[:, 0]))
        fits.append((label, expected.tolist()))
    with TemporaryDirectory(dir="/tmp") as home:
        fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
        config = Path(home) / "fonts.conf"
        config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
        env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                   FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
        page = Path(env["B12_HTML"]).resolve().as_uri()
        values = json.dumps([cases, fits, b12_capacity._table().nbytes], allow_nan=False)
        subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, page, values],
                       env=env, timeout=120, check=True)
