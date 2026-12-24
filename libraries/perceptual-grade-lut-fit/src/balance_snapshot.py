"""Capture the default comparison before embedding the interactive study data."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape


_CAPTURE = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  // Keep the preview's axis labels legible when the SVG scales down to a phone.
  const page=await browser.newPage({offline:true,viewport:{width:480,height:900}});
  const errors=[];
  page.on('pageerror',error=>errors.push(error));
  await page.goto(process.argv[1]);
  const content=await page.evaluate(async()=>{
    await document.fonts.ready;
    await new Promise(requestAnimationFrame);
    const get=id=>document.getElementById(id);
    for(const id of ['loading','toneError','warpError']){
      if(!get(id).hidden)throw Error(get(id).textContent);
    }
    if(get('explorer').hidden||get('picks').children.length!==4||get('toneKnots').rows.length!==5||
       !get('grade').options.length||get('grades').rows.length!==get('grade').options.length)
      throw Error('Incomplete default study comparison');

    const root=document.createElement('div');
    function add(parent,tag,text,cls){
      const node=document.createElement(tag);
      if(cls)node.className=cls;
      if(text)node.textContent=text;
      parent.append(node);
      return node;
    }
    function plot(parent,id,title){
      const live=get(id),lines=live.querySelectorAll('polyline');
      if(!live.clientWidth||!live.clientHeight||lines.length!==2||[...lines].some(line=>!(line.getTotalLength()>0)))
        throw Error('Missing chart lines in '+id);
      const svg=live.cloneNode(true);
      if(!svg.hasAttribute('viewBox'))svg.setAttribute('viewBox','0 0 '+live.clientWidth+' '+live.clientHeight);
      svg.removeAttribute('aria-labelledby');
      svg.setAttribute('aria-label',title);
      for(const cursor of svg.querySelectorAll('circle:not(.landmark),line[stroke-dasharray="2 3"]'))cursor.remove();
      parent.append(svg);
    }
    function table(parent,id){
      const copy=get(id).closest('table').cloneNode(true);
      for(const button of copy.querySelectorAll('button'))button.replaceWith(button.textContent);
      add(parent,'div',null,'scroll').append(copy);
    }
    const picks=add(root,'div',null,'previewPicks');
    for(const button of get('picks').children){
      const card=add(picks,'div');
      for(const item of button.children)add(card,item.localName,item.textContent);
    }
    const grid=add(root,'div',null,'previewGrid');
    const tone=add(grid,'section');
    add(tone,'h2','Fitted Tone');
    add(tone,'p',get('toneCaption').textContent);
    const selected=id=>get(id).selectedOptions[0].textContent;
    add(tone,'p','● Exact spline · '+selected('exactFit'),'spline');
    add(tone,'p','◆ Original integrated · '+selected('integratedFit'),'integrated');
    add(tone,'p','Dashed gray shows the identity mapping.');
    plot(tone,'tonePlot','Exact and original Tone curves');
    add(tone,'h3','Fitted landmarks · J_HK');
    table(tone,'toneKnots');
    const warp=add(grid,'section');
    add(warp,'h2','Fitted Warp · '+selected('curve'));
    add(warp,'p',get('note').textContent);
    add(warp,'p',get('curves').querySelector('figcaption p').textContent);
    plot(warp,'plot','Fitted Warp compared with F9-044');
    add(warp,'h3','Grade errors');
    add(warp,'p',get('partNote').textContent);
    table(warp,'grades');
    for(const node of root.querySelectorAll('[id]'))node.removeAttribute('id');
    return root.innerHTML;
  });
  if(errors.length)throw errors[0];
  process.stdout.write(content);
} finally {
  await browser.close();
}
"""


def render(source: str, *, node, npm, browser, libs, fonts) -> str:
    """Keep the first view independent of both script execution and the full download."""
    marker = "<!--initial-view-->"
    if source.count(marker) != 1:
        raise ValueError("Expected one initial study view")
    with TemporaryDirectory(dir="/tmp") as directory:
        folder = Path(directory)
        config = folder / "fonts.conf"
        config.write_text(f"<fontconfig><dir>{escape(str(Path(fonts).resolve()))}</dir>"
                          f"<cachedir>{folder}</cachedir></fontconfig>", encoding="utf-8")
        env = dict(os.environ, LD_LIBRARY_PATH=str(Path(libs).resolve()), FONTCONFIG_FILE=str(config),
                   BROWSER=str(browser), NPM=str(npm), TMPDIR=directory, TMP=directory, TEMP=directory, HOME=directory)
        page = folder / "index.html"
        page.write_text(source, encoding="utf-8")
        result = subprocess.run([node, "--input-type=module", "-e", _CAPTURE, page.as_uri()],
                                env=env, timeout=90, check=True, stdout=subprocess.PIPE, encoding="utf-8")
    return source.replace(marker, result.stdout)
