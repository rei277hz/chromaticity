"""Verify standalone B26 anchor plots against known knots or the complete study."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import b26_anchor_plot as plot


def fixture(contrast=False):
    inputs = [dict(grade=f"g{i}", mode="xyz" if i < 2 else "aces") for i in range(9)]

    def model(i, confirmed):
        dual = 18 <= i < 24
        white = i >= 24
        entry = dict(index=i, dual=dual, label=f"test {i} </script>", low_ev=-4.5 + .25 * (i % 3),
                     tone_nits=203. * 2.**(.5 + .5 * (i // 3)) if i < 12 else 1000.,
                     toning_nits=1000. if i // 3 in (5, 7, 9) else 203. * 2.**2.5)
        if dual:
            curve = dict(source=[0, 25, 50, 100, 125, 175], target=[0, 25, 50, 100, 110, 210],
                         slopes=[1., 1., 1., 1., .6, 2.], terminal_slope=2., independence=.53)
        else:
            curve = dict(source=[0, 25, 50, 100, 150], target=[0, 25, 50, 100, 160],
                         slopes=[1., 1., 1., 1., 1.2], terminal_slope=1.2, independence=None)
        travel = dict(input_highlights_ev=dict(value=.1, room=[.35, .45], status="interior"))
        if dual:
            travel["input_peak_ev"] = dict(value=.4, room=[.05, .24], status="near")
        if white:
            entry.update(white=True, label=f"White Contrast {i}")
            curve["slopes"][3] = 2.
            curve["independence"] = .77
            travel["white_contrast"] = dict(value=1., room=[2./3., 1./3.], status="interior")
        audit = dict(grade_near=1, output_endpoints=2, grades=[dict(**g, travel=travel) for g in inputs])
        grades = []
        for j, g in enumerate(inputs):
            loss = 1. + i + j
            high = {"203": dict(count=3 + j, mass=.13, mse=loss), "1000": dict(count=0, mass=0., mse=None)}
            row = dict(g, fit=loss, holdout=loss, uniform_holdout=loss + 1., highlights=high,
                       curve=dict(curve, peak_curvature=2. + j,
                                  rms_per_ev=[j + .1, j + 1.2] if dual or white else [j + .3]))
            if confirmed:
                row.update(validation=loss + 2., uniform_validation=loss + 3., validation_highlights=high)
            grades.append(row)
        return dict(entry=entry, inputs=inputs, index=i, label=entry["label"], grades=grades,
                    audit=audit, failures=[], budget=[4, 500] if confirmed else [2, 100])

    screen = dict(inputs=inputs, view="opendrt", stage="screen", models={str(i): model(i, False) for i in range(24)})
    study = dict(inputs=inputs, view="opendrt", stage="validation", selected="1", export_blocked=None,
                 models={str(i): model(i, True) for i in (0, 1, 2, 16, 22)})
    if contrast:
        study.update(best_white="28")
        study["models"].update({str(i): model(i, True) for i in (*range(12, 18), *range(24, 30))})
    return study, screen


_CHECK = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e));
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(Error('External request'))});
  await page.goto(process.argv[1]);
  if(errors.length)throw errors[0];
  await page.evaluate(real=>{
    const $=id=>document.getElementById(id);
    const first=id=>$(id).tBodies[0].rows[0].cells;
    const count=id=>$(id).tBodies[0].rows.length;
    const set=(id,x,event='change')=>{$(id).value=x;$(id).dispatchEvent(new Event(event))};
    function check(ok,msg){if(!ok)throw Error(msg)}
    const data=JSON.parse($('data').textContent);
    check($('model').value===(data.bestWhite??data.selected??'1'),'Wrong initial selection');
    check(count('grades')===9&&count('highlights')===4,'Incomplete validation');
    check(count('models')===Object.keys(data.confirm).length,'Wrong confirmation subset');
    if(data.bestWhite){
      check($('match').value===String(Number(data.bestWhite)-12),'Missing matched 1000-nit baseline');
      check($('zoom').value==='white'&&+first('readout')[1].textContent===100,'Initial White probe');
      check($('verdict').textContent.includes(data.blocked||data.confirm[data.selected].label),'Changed verdict');
      if(!real)check(+first('readout')[3].textContent===2&&first('readout')[6].textContent==='77.00%',
        'White slope or independence');
    }else if(data.selected==='1'){
      const peer=data.confirm[$('match').value];
      check(peer?.tone!==data.confirm['1'].tone&&peer?.low===data.confirm['1'].low,'No initial Tone comparison');
      if(peer.toning!==data.confirm['1'].toning)check($('status').textContent.includes('both Tone and Toning'),
        'Unmarked Toning change');
    }
    if(!real){
      set('model','22');
      check($('match').value==='16'&&count('travel')===4,'Missing matched single');
      check($('legend').textContent.includes('test 22 </script>'),'Unsafe label');
      check($('highlights').tBodies[0].rows[1].cells[4].textContent==='—','Missing data became zero');
      set('zoom','white');set('inspect',1125,'input');
      check(+first('readout')[1].textContent===105.83,'Rational interpolation');
      check(+first('readout')[3].textContent===.26667,'Analytic slope');
      set('zoom','full');set('inspect',2000,'input');
      check(+first('readout')[1].textContent===262.5&&+first('readout')[3].textContent===2,'Terminal tangent');
      $('grades').tBodies[0].rows[3].querySelector('button').click();
      check($('grade').value==='3'&&+first('readout')[5].textContent===5,'Stale grade');
      set('match','');
      check(count('readout')===2&&$('grades').tBodies[0].rows[3].cells[5].textContent==='+420.00%','Wrong baseline');
    }
    for(const stage of ['screen','confirm']){
      set('stage',stage);
      check(count('models')===(stage==='screen'?24:Object.keys(data.confirm).length),'Wrong fit budget');
      check(count('highlights')===(stage==='screen'?2:4),'Mixed screening and validation errors');
      for(const [key,model] of Object.entries(data[stage])){
        set('model',key);
        if(stage==='screen'&&key==='1')check($('match').value==='13','Missing matched 1000-nit Tone case');
        const j=Number(key)%9;
        set('grade',j);set('zoom','full');
        check(document.querySelectorAll('svg').length===2,'Missing charts');
        check(document.querySelectorAll('.tail').length===2*count('readout'),'Missing terminal extension');
        check(document.querySelectorAll('svg:first-of-type circle').length>=10,'Missing knots');
        const curve=model.grades[j].curve;
        check(+first('readout')[4].textContent===Number(curve.terminal_slope.toPrecision(5)),'Wrong curve');
        const travel=$('travel');
        const white=model.white||data[stage][$('match').value]?.white;
        const unit=white?'RMS J_A/stop':'RMS J_A/EV';
        check(travel.tHead.rows[0].cells[5].textContent===unit,'Missing RMS units');
        check($('contrast').hidden===!white,'Stale White Contrast help');
        curve.rms_per_ev.forEach((v,k)=>{
          check(+travel.tBodies[0].rows[k].cells[5].textContent===Number(v.toPrecision(5)),'Stale input RMS');
        });
        if(model.white){
          const cells=travel.tBodies[0].rows[1].cells;
          check($('match').value===String(Number(key)-12)&&count('readout')===3,'Missing matched case');
          check(cells[1].textContent==='White Contrast'&&cells[2].textContent==='203'&&cells[3].textContent==='203',
            'White must remain fixed');
          check(cells[4].textContent.includes('stop')&&+cells[6].textContent===Number(curve.slopes[3].toPrecision(5)),
            'White slope and units');
          check(document.querySelectorAll('figure:first-child circle').length===15,'Unexpected extra knot');
        }
        check($('travel').tBodies[0].rows[model.dual?1:0].cells[1].textContent===(model.dual?'Peak':'Highlights'),
          'Travel belongs to another layout');
      }
    }
    for(const zoom of ['white','low','high','extended']){
      set('zoom',zoom);
      check(!/NaN|Infinity|undefined/.test(document.body.innerText+$('plots').innerHTML),'Nonfinite data');
    }
    first('models')[0].querySelector('button').click();
    check($('model').value===Object.keys(data.confirm)[0],'Layout link');
  },!!process.env.REAL_HTML);
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))throw Error('Mobile overflow');
  if(errors.length)throw errors[0];
} finally {await browser.close()}
"""


class AnchorPlotTests(TestCase):
    def test_requires_matching_identity_and_measured_curves(self):
        study, screen = fixture()
        with patch.dict(study, view="other"), self.assertRaises(ValueError):
            plot.html(study, screen)
        row = screen["models"]["22"]
        with patch.dict(row, budget=[4, 500]), self.assertRaises(ValueError):
            plot.html(study, screen)
        with patch.dict(row["grades"][0]["curve"], terminal_slope=1.), self.assertRaises(ValueError):
            plot.html(study, screen)
        with patch.dict(row["grades"][0]["curve"], rms_per_ev=[1.]), self.assertRaisesRegex(ValueError, "RMS"):
            plot.html(study, screen)

    def test_white_contrast_requires_a_fixed_white_point_and_a_matched_single(self):
        study, screen = fixture(contrast=True)
        curve = study["models"]["24"]["grades"][0]["curve"]
        with patch.dict(curve, source=[0, 25, 50, 103, 150]), self.assertRaisesRegex(ValueError, "White point"):
            plot.html(study, screen)
        del study["models"]["12"]
        with self.assertRaisesRegex(ValueError, "matched single"):
            plot.html(study, screen)

    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = Path(home) / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            page = Path(home) / "comparison.html"
            pages = ([Path(env["REAL_HTML"]).read_text()] if "REAL_HTML" in env else
                     [plot.html(*fixture(contrast)) for contrast in (False, True)])
            for html in pages:
                page.write_text(html)
                subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, page.as_uri()],
                               env=env, timeout=120, check=True)
