"""Check the B09 three-way comparison with the browser disconnected from the network."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.sax.saxutils import escape


def _fixture(test):
    """Exercise the actual render path without depending on the B09 search."""
    import numpy as np

    from color_tools.perceptual_grade_lut_fit import b06_view, b08_model, b09_model, b09_view

    s3 = b08_model.Design()
    peak = b08_model.Design(ending="peak", odds=(False, True), saturation=(.12, .37, .56, .78, 1.))
    candidate = b09_model.Design(kappa=(.5, .75), source_floor=.00125, simplified=("fixed-knee",))
    failed = b09_model.Design(seed=1)
    grades = ["evm2-rgc-8547-evp2-rgc-2383fix", b06_view._GRADE, *(f"test-{i}" for i in range(7))]
    targets = {grade: dict(mode="aces" if i < 7 else "xyz", orders={}) for i, grade in enumerate(grades)}
    models = {}
    for d in (s3, peak, candidate, failed):
        broken = d is failed
        flags = 2 if d is candidate else 1
        models[d.key] = dict(effective_design=d.fields(), pressure=flags, near=flags, reset=not broken, passed_fits=18,
                             reasons=["Reset failed"] if broken else [], eligible=False,
                             label="Example </script><i>wrong</i>", penalty=.001 if d is candidate else 0.,
                             holdout=1., validation=-2., photo=-3., headroom=3., width=.1, curvature=15.)
        for i, row in enumerate(targets.values()):
            fits = row["orders"][d.key] = {}
            for weight in ("photo", "uniform"):
                z = d.origin.copy()
                flag = i == 0 and weight == "photo"
                z[d.regional_indices[1]] = 0. if flag else .3
                z[9] = .2 if weight == "photo" else .4
                cells = {}
                for j, k in enumerate(d.names()):
                    if d.mask(row["mode"])[j]:
                        hit = flag and k == "highlight_color"
                        blocked = i == 1 and weight == "uniform" and k == "input_shadows_nits" and d is candidate
                        cells[k] = dict(value=float(z[j]), unit=float(z[j]), near=hit or blocked, blocked=blocked,
                                        problematic=hit or blocked, scope="tone" if k == "input_shadows_nits" else "appearance",
                                        status="exact" if hit else "near" if blocked else "interior")
                        if blocked:
                            cells[k].update(chart_rows=4096, chart_travel=[0., 1.], stage_travel=[.2, .8])
                loss = {weight: dict(loss=i + .5)}
                fits[weight] = dict(unit=z.tolist(), passed=True, audit=dict(controls=cells), holdout=loss, validation=loss)
    data = dict(reference=s3.key, peak=peak.key, ranking=list(models), models=models, targets=targets,
                picks=dict(raw=None, penalized=None), budget=[2, 60])
    scene = np.linspace(.001, 2., 432 * 228)[:, None] * np.array([.9, .15, .12])
    with patch.object(b06_view, "_scene", return_value=(scene, ["one", "two"])):
        parts = [b09_view.previews(data, None, lane, 2) for lane in range(2)]
    test.assertRaises(ValueError, b09_view.render, data, parts[:1])
    test.assertRaises(ValueError, b09_view.render, data, parts + parts)
    html = b09_view.render(data, parts)
    models[candidate.key]["reset"] = False
    test.assertRaises(ValueError, b09_view.render, data, parts)
    return html


_CHECK = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1440,height:960}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e));
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(Error('External request'))});
  await page.goto(process.argv[1]);
  if(errors.length) throw errors[0];
  await page.evaluate(async paired=>{
    function check(ok,msg){if(!ok) throw Error(msg)}
    if(paired){
      const rows=[...document.querySelectorAll('details')];
      check(rows.length===18 && document.querySelectorAll('tbody tr').length===6,'Missing matched scores');
      check(document.images.length===28,'Expected seven display grades per model and weighting');
      for(const row of rows){
        row.open=true;
        const labels=[...row.querySelectorAll('h3')].map(node=>node.textContent);
        check(labels.join('/')==='A02_1000/B09-024','Mismatched models');
        const lines=[...row.querySelectorAll('polyline')];
        check(lines.length===8 && lines.every(l=>l.getTotalLength()>0),'Missing Tone or saturation curve');
        check([0,2].includes(row.querySelectorAll('img').length),'Missing paired image');
        check(!/NaN|Infinity|undefined/.test(row.textContent),'Invalid score');
      }
      await Promise.all([...document.images].map(img=>img.decode()));
      check([...document.images].every(img=>img.naturalWidth===432&&img.naturalHeight===256),'Bad crops');
      return;
    }
    function set(id,value){$(id).value=value;$(id).dispatchEvent(new Event('change'))}
    function figures(){
      for(const [id,count] of [['tone',1],['guides',3],['curvature',3]]){
        const panels=$(id).children;
        check(panels.length===3,'Incomplete comparison '+id);
        for(const [i,code] of chosen().entries()){
          const panel=panels[i],frame=current(code).frame;
          check(panel.textContent.includes(name(code)),'Wrong panel label');
          const lines=[...panel.querySelectorAll('polyline')];
          check(lines.length===(frame?count:0),'Unchecked or absent '+id);
          if(!frame) continue;
          check(lines.every(l=>l.getTotalLength()>0),'Empty '+id);
          check(!/NaN|Infinity|undefined/.test(panel.innerHTML),'Nonfinite '+id);
          if(id!=='tone'){
            const levels=frame.levels.filter(v=>!$('high').checked||v>=.75);
            check(panel.querySelectorAll('[data-knot]').length===levels.length,'Missing '+id+' landmark');
          }else check(panel.textContent.includes($('shadows').checked?'Input EV':'Input H–K'),'Wrong tone units');
        }
      }
    }
    function controls(){
      const rows=[...$('controls').querySelectorAll('[data-control]')];
      const keys=new Set(chosen().flatMap(c=>Object.keys(current(c).cells)));
      check(rows.length===keys.size,'Missing controls');
      for(const r of rows){
        const key=r.dataset.control;
        for(const [i,code] of chosen().entries()){
          const c=current(code).cells[key],button=r.cells[i+1].querySelector('button');
          check(!!c===!!button,'Unexpected inactive control');
          if(!c) continue;
          const count=models[code].rows.filter(row=>row.cells[key]?.problematic).length;
          check(button.textContent.includes('*')===c.problematic,'Wrong limit');
          check(button.firstChild.textContent.includes(position(c.unit)),'Stale position');
          check(button.lastChild.textContent===count+' flags','Wrong total');
          if(c.blocked&&c.chart_travel&&!c.chart_missing){
            button.click();
            const text=$('info').textContent;
            check(text.includes('movement blocked')&&text.includes('Chart response ('+c.chart_rows+' rows)'),
              'Blocked chart travel missing');
          }
        }
      }
      const first=$('controls').querySelector('button');
      first.click();
      check($('info').textContent.includes(first.title),'Wrong control inspector');
    }
    async function pictures(){
      const panels=$('photos').children;
      check(panels.length===3&&$('failure').hidden&&!$('workbench').hidden,'Comparison unavailable');
      for(const [i,code] of chosen().entries()){
        const row=current(code),panel=panels[i],image=panel.querySelector('img');
        check(panel.dataset.code===code&&panel.textContent.includes(penalty(models[code])),'Wrong design');
        check(panel.textContent.includes(fixed(row.holdout,4))&&panel.textContent.includes(fixed(row.validation,4)),
          'Wrong grade or weights');
        check(!!image===!!row.frame?.image&&!!image===(!!row.frame&&row.mode==='aces'),'Unchecked picture');
        if(!image) continue;
        await image.decode();
        check(image.src.endsWith(row.frame.image)&&image.naturalWidth===432&&image.naturalHeight===256,'Wrong frame');
      }
    }
    check(!document.querySelector('i'),'Unsafe label');
    check($('scores').rows.length===order.length&&$('model').length===order.length-2,'Missing designs');
    check($('grade').length===9&&$('weight').length===2,'Missing pairs');
    check($('selection').textContent.includes(picks.raw??'none')&&
          $('selection').textContent.includes(picks.penalized??'none'),'Incorrect winners');
    for(const row of $('scores').rows){
      const code=row.dataset.code,m=models[code];
      check(row.cells[2].textContent===pct(m.holdout)&&row.cells[4].textContent===pct(m.validation),'Wrong loss');
      check(row.cells[5].textContent===String(m.pressure),'Wrong flags');
      const button=row.querySelector('button');
      if(!button) continue;
      button.click();
      check($('model').value===code&&row.classList.contains('selected'),'Wrong selected design');
      for(const stock of ['5219','8547']){
        set('grade','evm2-rgc-'+stock+'-evp2-rgc-2383fix');
        await pictures();
        controls();
        figures();
      }
    }
    $('high').click();
    $('shadows').click();
    figures();
    set('model',candidates[0]);
    for(const row of models[reference].rows){
      set('inspectGrade',row.grade);
      set('inspectWeight',row.weight);
      check(current(reference)===row,'Disconnected selectors');
      await pictures();
      controls();
    }
    for(const option of $('scope').options){
      if(option.value==='all') continue;
      set('scope',option.value);
      for(const row of $('controls').querySelectorAll('[data-control]')){
        check(chosen().some(c=>current(c).cells[row.dataset.control]?.scope===option.value),'Wrong panel');
      }
    }
    set('scope','all');
    set('filter','flagged');
    for(const row of $('controls').querySelectorAll('[data-control]')){
      check(row.textContent.includes('*'),'Flag filter');
    }
    set('filter','all');
  },process.env.B09_A02==='1');
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B09BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            if "B09_HTML" in env:
                html = Path(env["B09_HTML"]).resolve()
            else:
                html = folder / "fixture.html"
                html.write_text(_fixture(self), encoding="utf-8")
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
