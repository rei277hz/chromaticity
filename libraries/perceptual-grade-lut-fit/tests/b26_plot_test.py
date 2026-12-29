"""Exercise the standalone B26 viewer with a fixture or the complete study."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import b26_plot


def fixture():
    models = []
    for i, name in enumerate(("A02_1000", "B25", "Selected", "Excluded")):
        grades = {}
        for j, grade in enumerate(("ev0-rgc-5219", "ev0-rgc-8547")):
            scale = 1. + .1 * (i + j)
            curves = dict(q=[0., .3, .9], tone_x=[0., 50., 100.], tone_y=[0., 50. * scale, 100.])
            for light in (20, 50, 100):
                curves["gain" + str(light)] = [1., scale + light / 100., .5]
            protection = .525 if not i else .008 * (1.5 / .008)**.5
            grades[grade] = dict(fit=scale, holdout=scale, validation=2. * scale, unit=[.5] * 45,
                                 controls=dict(grade=dict(warp_neutral_protection=protection)),
                                 uniform_holdout=3. * scale, uniform_validation=4. * scale, curves=curves)
        models.append(dict(name=name, design={}, count=60 + i, eligible=i == 2, grades=grades,
                           failures=["Failed </script>"] if i == 3 else []))
    return dict(models=models, winner="Selected")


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
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(Error('External request'))});
  await page.goto(process.argv[1]);
  if(errors.length) throw errors[0];
  if(process.env.REAL_HTML){
    await page.evaluate(()=>{
      const $=s=>document.querySelector(s);
      const {models,winner}=JSON.parse($('#data').textContent);
      if(models.length!==$('#scores').rows.length) throw Error('Incomplete search table');
      if(winner!==null && models[+$('#model').value].name!==winner) throw Error('Wrong initial selection');
      for(const [i,m] of models.entries()){
        $('#model').value=String(i);
        $('#model').dispatchEvent(new Event('change'));
        for(const button of document.querySelectorAll('#grades button')){
          button.click();
          const g=m.grades[button.textContent], cell=$('#metrics').rows[i>1?2:i].cells[2];
          if(+cell.firstChild.textContent!==Number(g.holdout.toPrecision(6))) throw Error('Stale holdout');
          if(document.querySelectorAll('figure').length!==4) throw Error('Incomplete plots');
          if(/NaN|Infinity|undefined/.test($('#charts').innerHTML)) throw Error('Nonfinite plot');
        }
      }
    });
    if(errors.length) throw errors[0];
  } else {
  await page.evaluate(()=>{
    const $=s=>document.querySelector(s), count=s=>document.querySelectorAll(s).length;
    function check(ok,msg){if(!ok) throw Error(msg)}
    function set(s,v,event='change'){$(s).value=v;$(s).dispatchEvent(new Event(event))}
    check($('#model').value==='2'&&count('#scores tr')===4,'Initial selection');
    check($('#scores').rows[2].cells[4].textContent==='+20.00%','Wrong A02 reference');
    check(count('.series')===12,'Missing comparison');
    check($('#solver output').textContent==='0.3100'&&count('#warp circle')===2,'Warp half responses');
    $('#grades button:last-child').click();
    check($('#metrics').rows[2].cells[5].textContent==='5.2+18.18%','Stale validation score');
    set('#tone input','1','input');
    check($('#tone .values').lastChild.textContent==='65.0000','Wrong grade on Tone');
    for(const j of [20,50,100]){
      set('#level',String(j));
      set('#gain input','1','input');
      check($('#gain .values').lastChild.textContent===(1.3+j/100).toFixed(4),'Stale gain');
    }
    $('#legend input').click();
    check(count('.series')===8,'Series still visible');
    set('#model','0');
    check(count('.series')===8,'Duplicated reference');
    $('#scores').rows[3].querySelector('button').click();
    check($('#status').textContent.includes('Failed </script>'),'Missing failure reason');
    set('#format','raw');
    check($('#scores').rows[3].cells[6].textContent==='2.8','Wrong raw validation score');
    check(!/NaN|Infinity|undefined/.test(document.body.innerText+$('#charts').innerHTML),'Nonfinite plot');
  });
  }
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class PlotTests(TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = Path(home) / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            page = Path(home) / "b26.html"
            page.write_text(Path(os.environ["REAL_HTML"]).read_text() if "REAL_HTML" in env else b26_plot.html(fixture()))
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, page.as_uri()],
                           env=env, timeout=120, check=True)
