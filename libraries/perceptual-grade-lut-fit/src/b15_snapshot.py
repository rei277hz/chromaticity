"""Render the B15 overview and check the interactive plots in offline Chromium."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape


CAPTURE = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM, 'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({
  executablePath:resolve(process.env.BROWSER, 'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']
});
try {
  const page = await browser.newPage({offline:true,viewport:{width:1280,height:1000}});
  const errors = [];
  page.on('pageerror', error=>errors.push(error));
  await page.goto(process.argv[1]);
  await page.evaluate(async()=>{await document.fonts.ready;});
  const height = await page.evaluate(()=>document.documentElement.scrollHeight);
  await page.setViewportSize({width:1280,height});
  await page.evaluate(()=>new Promise(requestAnimationFrame));
  await page.evaluate(()=>{
    const get = id=>document.getElementById(id);
    function check(count){
      for(const id of ['low','full','delta']){
        const lines = [...get(id).querySelectorAll('polyline')];
        if(lines.length!==count || lines.some(p=>!p.getTotalLength())) throw Error('Missing '+id+' lines');
      }
      if(/NaN|Infinity|undefined/.test(document.body.innerText)) throw Error('Missing values');
    }
    check(5);
    get('matched').click();
    check(2);
    get('reset').click();
    for(const row of get('values').rows){
      if(Math.abs(Number(row.cells[2].innerText))>0.001) throw Error('Unexpected change at reset');
    }
    get('all').click();
    for(const option of get('example').options){
      get('example').value = option.value;
      get('example').dispatchEvent(new Event('change'));
      check(5);
    }
    get('best').click();
    check(2);
    get('worst').click();
    check(2);
  });
  if(errors.length) throw errors[0];
  await page.reload();
  await page.evaluate(()=>new Promise(requestAnimationFrame));
  await page.screenshot({path:process.argv[2]});
} finally {
  await browser.close();
}
"""


def main(capture=CAPTURE):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("page", "browser", "libs", "fonts", "node", "npm", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir="/tmp") as directory:
        config = Path(directory) / "fonts.conf"
        config.write_text(f"<fontconfig><dir>{escape(str(args.fonts.resolve()))}</dir>"
                          f"<cachedir>{directory}</cachedir></fontconfig>", encoding="utf-8")
        env = dict(os.environ, LD_LIBRARY_PATH=str(args.libs.resolve()), FONTCONFIG_FILE=str(config),
                   BROWSER=str(args.browser), NPM=str(args.npm), HOME=directory, TMPDIR=directory)
        subprocess.run([args.node, "--input-type=module", "-e", capture, args.page.resolve().as_uri(),
                        args.output_dir / "overview.png"], env=env, check=True, timeout=90)


if __name__ == "__main__":
    main()
