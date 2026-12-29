// B03 and B04. The saved fits stay immutable while a separate settings object drives the plots.
'use strict';
const $=id=>document.getElementById(id);
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
const last=a=>a[a.length-1];
const number=(n,places=3)=>Number.isFinite(n)?Number(n.toFixed(places)).toString():'—';
const inputs=['input_shadows_nits','input_midtones_nits','input_highlights_nits'];
const slopes=['shadow_contrast','midtone_contrast','white_contrast'];
const bands=['shadow_color','midtone_color','highlight_color'];
const globals=['saturation_contrast','saturation_stops'];
const labels={
  input_shadows_nits:'Shadows',input_midtones_nits:'Midtones',input_highlights_nits:'Highlights',
  shadow_contrast:'Shadow contrast',midtone_contrast:'Midtone contrast',white_contrast:'White contrast',
  tone_tangent_stops:'Global tangent',shadow_color:'Shadow saturation',midtone_color:'Midtone saturation',
  highlight_color:'Highlight saturation',saturation_contrast:'Saturation contrast',saturation_stops:'Saturation'
};
const toneNames={1:'Global tangent',3:'Two slopes',4:'Three slopes',5:'Integrated · two slopes',
                 9:'Weighted · two slopes',10:'Weighted · three slopes',
                 11:'Half-weighted slopes',12:'Weighted · geometric at White',
                 13:'Integrated · weighted slopes',14:'Integrated · unweighted slopes'};
const integrated=f=>[5,13,14].includes(f);
const knotNames=['Lower endpoint','Lower bend','Midtones','Upper bend','Upper endpoint'];

const k=(1+.5*203)**-4,fl=.2*k*101.5+.1*(1-k)**2*101.5**(1/3);
const gamma=.525*(1.48+Math.sqrt(.1)),white=fl**.42/(27.13+fl**.42);
function neutral(nits) {
  const r=(fl*nits/203)**.42;
  return 100*(r/(27.13+r)/white)**gamma;
}
function nits(j) {
  const p=white*(Math.max(0,j)/100)**(1/gamma);
  return 203/fl*(27.13*p/(1-p))**(1/.42);
}
function toneModel(d,s) {
  const f=d.family,loc=d.locations;
  const x=[0,neutral(s[inputs[0]]),neutral(s[inputs[1]]),100,neutral(s[inputs[2]])];
  const y=[0,loc[0],loc[1],100,loc[7]];
  const widths=x.slice(1).map((b,i)=>b-x[i]);
  const rates=widths.map((w,i)=>(y[i+1]-y[i])/w);
  const inner=rates.slice(1).map((b,i)=>{
    const a=rates[i],left=widths[i],right=widths[i+1];
    const weighted=3*(left+right)/((2*right+left)/a+(right+2*left)/b);
    const harmonic=2/(1/a+1/b);
    let rate=f>=9&&f!==14?weighted:harmonic;
    if (f===11) rate=.5*(weighted+harmonic);
    if (f===12&&i===2) rate=Math.sqrt(a*b);
    const stops=(s[slopes[i]]??0)+(f===1?s.tone_tangent_stops*Math.abs((a-b)/(a+b)):0);
    return rate*2**stops;
  });
  const m=[rates[0],...inner,last(rates)];
  function at(h) {
    if (h>=last(x)) return [last(y)+(h-last(x))*last(rates),last(rates)];
    const i=x.findIndex(v=>v>h)-1,L=m[i],R=m[i+1],r=rates[i],dx=widths[i],t=(h-x[i])/dx;
    if (!integrated(f)) {
      const cross=t*(1-t),den=r+(L+R-2*r)*cross;
      return [y[i]+r*dx*(r*t*t+L*cross)/den,r*r*(R*t*t+2*r*cross+L*(1-t)**2)/den**2];
    }
    const a=.5*r/(r+L),b=.5*r/(r+R),c=(r-.5*(a*L+b*R))/(1-.5*(a+b));
    const integral=z=>z<1?z+z**3*(.5*z-1):.5;
    const shoulder=z=>z<1?1-z*z*(3-2*z):0;
    return [y[i]+dx*(c*t+(L-c)*a*integral(t/a)+(R-c)*b*(.5-integral((1-t)/b))),
            c+(L-c)*shoulder(t/a)+(R-c)*shoulder((1-t)/b)];
  }
  return {x,y,at};
}
function globalSaturation(d,s,q) {
  // The common saturation-axis scale cancels in the ratio and final encoding.
  const raw=x=>x/Math.sqrt(1-x*x);
  const r=raw(q),p=raw(d.locations[10]),t=Math.min(r,p)/Math.max(r,p);
  const contrast=s.saturation_contrast*(1-t)+t;
  const u=r*(r<p?1/contrast:contrast)*2**(s.saturation_stops??0);
  return u/Math.hypot(1,u);
}
function bandResponse(u,skew=0) {
  return u*(1-u)/(1+Math.max(-skew,0)+skew*u);
}
function colorModel(d,s) {
  const knots=d.saturation,base=[.25,.5,.75].map(q=>globalSaturation(d,s,q));
  // Integral of the rising derivative, normalized to 1 at the bend.
  function shape(t) {
    if (d.geometry===8) return t**4*(5+t*(-6+2*t));
    if (d.geometry===9) return t**3*(10/3+t*(-5+t*(4-4*t/3)));
    return d.color>=7?t**3*(2-t):t*t;
  }
  function ramp(i,v) {
    const [a,b,c]=knots.slice(i,i+3);
    return v<b?(b-a)/(c-a)*shape(clamp((v-a)/(b-a))):1-(c-b)/(c-a)*shape(clamp((c-v)/(c-b)));
  }
  function weights(v) {
    const l=ramp(0,v),u=ramp(2,v);
    return [1-l,l-u,u];
  }
  const amount=v=>weights(v).reduce((sum,w,i)=>sum+w*(s[bands[i]]??0),0);
  const response=base.map(q=>bandResponse(q,d.skew));
  return {weights,base,response,guide:(i,v)=>base[i]+amount(v)*response[i]};
}
function position(h,peak) {
  const shoulder=t=>.5*(t+Math.hypot(t-1,.15)-Math.hypot(1,.15));
  const deriv=t=>.5*(1+(t-1)/Math.hypot(t-1,.15));
  const p=peak/100,t=h/100,m=(1-.8*p)/(shoulder(p)-p*shoulder(1)),left=.8-m*shoulder(1);
  const minimum=left+Math.min(m*deriv(0),m*deriv(p));
  return t/p+.99/Math.max(.99,1-p*minimum)*(left*t+m*shoulder(t)-t/p);
}

const study=JSON.parse($('study').textContent),models=study.models;
const candidates=study.candidates??study.ranking.filter(k=>models[k].design.saturation);
const fit=(code,grade=$('grade').value,w=$('weights').value)=>study.targets[grade][code][w];
const overlays=()=>[study.reference,$('compare').value];
function gradeName(name) {
  if (name==='ev0-2383fix') return 'Direct 2383';
  const stock=name.includes('5219')?'Kodak 5219':'Fuji 8547';
  const ev=name.split('-')[0].slice(2).replace('m','−');
  return name.endsWith('2383fix')?stock+' + 2383 · EV '+ev:stock+' · open XYZ';
}
const live='var(--live)',tints=['var(--a02)','var(--b01)'];
let design,original,settings,controls,tone,color,drag,limit,extraPlots;

function bounds(key) {
  if (key===inputs[0]) return [.01,Math.min(50,nits(neutral(settings[inputs[1]])-.1))];
  if (key===inputs[1]) return [Math.max(.1,nits(neutral(settings[inputs[0]])+.1)),202.4];
  if (key===inputs[2]) return [203.6,10000];
  if (key==='tone_tangent_stops') return [-4,4];
  if (key==='saturation_contrast') return [.1,4];
  if (key==='saturation_stops'||(key===slopes[0]&&design.family===1)) return [-2,2];
  const max=models[$('model').value].region_limit??.9;
  return bands.includes(key)?[-max,max]:[-3,3];
}
function reset(key) {
  if (inputs.includes(key)) return nits(design.locations[[0,1,7][inputs.indexOf(key)]]);
  return key==='saturation_contrast'?1:0;
}
function change(key,value) {
  settings[key]=clamp(value,...bounds(key));
  update();
}
function slider(key) {
  const row=document.createElement('div');
  row.className='control';
  row.innerHTML='<div><label></label><div><output></output><button>↺</button></div></div><input type="range" step="any">';
  const input=row.querySelector('input'),label=row.querySelector('label'),button=row.querySelector('button');
  label.htmlFor=input.id=key;
  label.textContent=labels[key];
  row.querySelector('output').setAttribute('for',key);
  button.setAttribute('aria-label','Reset '+labels[key]);
  button.onclick=()=>change(key,reset(key));
  input.oninput=()=>change(key,inputs.includes(key)?2**input.valueAsNumber:input.valueAsNumber);
  return row;
}
function loadFit() {
  drag=null;
  const code=$('model').value,row=models[code];
  design=row.design;
  original=fit(code).settings;
  settings={...original};
  const toneKeys=[...inputs,...slopes,'tone_tangent_stops'].filter(k=>k in original);
  const bandKeys=bands.filter(k=>k in original);
  const globalKeys=globals.filter(k=>k in original);
  controls=[...toneKeys,...bandKeys,...globalKeys];
  if (controls.length!==(row.panel_count??row.control_count+2)) throw Error('Incomplete fitted settings for '+code);
  $('toneNote').textContent='T'+design.family+' · '+toneNames[design.family]+
    (integrated(design.family)?' · Numerical inverse':' · Analytic inverse');
  $('colorNote').textContent='C'+design.color+(design.color<7?' · Quadratic':' · Continuous curvature')+
    (bandKeys.length===2?' · Fixed center':' · Adjustable center');
  $('toneControls').replaceChildren(...toneKeys.map(slider));
  const p=document.createElement('p');
  p.textContent='Global adjustments';
  $('colorControls').replaceChildren(...bandKeys.map(slider),p,...globalKeys.map(slider));
  $('excluded').hidden=row.eligible;
  $('excluded').textContent='This layout failed at least one check and cannot win. See the results by grade.';
  for (const button of document.querySelectorAll('#ranking button')) {
    button.closest('tr').classList.toggle('selected',button.dataset.model===code);
  }
  hint();
  tables();
  update();
}
function table(id,headers,rows) {
  const root=document.createElement('table');
  for (const [i,values] of [headers,...rows].entries()) {
    const row=root.insertRow();
    for (const value of values) {
      const cell=document.createElement(i?'td':'th');
      cell.textContent=value??'—';
      row.append(cell);
    }
  }
  $(id).replaceChildren(root);
}
function tables() {
  const code=$('model').value,keys=[code,...overlays()],levels=models[code].landmarks;
  const delta=(v,b)=>number(100*(v/b-1),3)+'%';
  const knots=Object.values(levels).filter(a=>'brightness' in a).sort((a,b)=>a.value-b.value);
  const minimum=100*(models[code].gap??.01);
  $('gapNote').textContent='Each gap must span at least '+number(minimum)+'% of the plot height.';
  table('bands',['Anchor','Plot height','Gap below','H–K brightness','Neutral nits','Fitted setting'],
    knots.map((a,i)=>{
      const gap=i?100*(a.value-knots[i-1].value):0;
      return [knotNames[i],number(100*a.value,3)+'%',i?number(gap,3)+'%'+(gap<=minimum+.0001?' · minimum':''):'—',
              number(a.brightness,4),number(a.nits,5),
              i%2?'—':number(original[bands[i/2]]??0,4)];
    }));
  table('positions',['Landmark',...keys,'Candidate H–K','Nits','EV'],Object.entries(levels).map(([k,a])=>
    [k.replaceAll('_',' '),...keys.map(c=>models[c].landmarks[k]?.value),a.brightness,a.nits,a.ev]));
  table('comparison',['Model','Training ΔE²','Holdout ΔE²','Validation ΔE²','At limit','Checks'],
    keys.map(c=>[c,...fit(c).errors.map(v=>number(v,6)),fit(c).hits.length,fit(c).passed?'Pass':'Fail']));
  const errors=['max_residual','max_slope_jump','max_curvature_jump','max_overshoot','pixel_error'];
  table('profiles',['Model','Shape','Max residual','Slope jump','Curvature jump','Overshoot','Pixel error','Tone spans 1–4'],
    keys.map(c=>{
      const p=fit(c).profile;
      return [c,models[c].design.saturation?(p.passed?'Pass':'Fail'):'Reference',
              ...errors.map(k=>p[k]?.toExponential(3)),p.tone_inflections?.join(' / ')];
    }));
  table('checks',['Model','Stage','Result','Failed samples','Max error','Tolerance'],
    keys.flatMap(c=>Object.entries(fit(c).screens).map(([k,a])=>
      [c,k.replaceAll('_',' '),a.passed?'Pass':'Fail',a.failures,a.max_error?.toExponential(4),
       a.tolerance?.toExponential(2)])));
  table('settings',['Control',...keys],Array.from(new Set(keys.flatMap(c=>Object.keys(fit(c).settings)))).map(k=>
    [labels[k]??k.replaceAll('_',' '),...keys.map(c=>fit(c).settings[k])]));
  table('grades',['Grade','Weights','Training ΔE²','Holdout ΔE²','Validation ΔE²','Holdout vs A02',
                  'Validation vs A02','Checks','At limit'],
    Object.keys(study.targets).flatMap(g=>['photo','uniform'].map(w=>{
      const a=fit(code,g,w),base=fit(study.reference,g,w);
      return [gradeName(g),w,...a.errors.map(v=>number(v,6)),...[1,2].map(i=>delta(a.errors[i],base.errors[i])),
              a.passed?'Pass':'Fail',a.hits.join(', ')||'—'];
    })));
}

function svgNode(parent,tag,attrs,text) {
  const element=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [key,value] of Object.entries(attrs)) element.setAttribute(key,value);
  if (text!==undefined) element.textContent=text;
  parent.append(element);
  return element;
}
const side=380,left=44,topEdge=22;
function plot(id,max,lo,hi,label,vertical,short=false) {
  const svg=$(id),height=short?144:side,bottom=topEdge+height;
  svg.setAttribute('viewBox','0 0 448 '+(bottom+47));
  svg.replaceChildren();
  const X=x=>left+side*x/max,Y=y=>bottom-height*(y-lo)/(hi-lo);
  const text=(x,y,value,anchor='middle')=>svgNode(svg,'text',{x,y,'text-anchor':anchor},value);
  for (let i=0;i<=4;i++) {
    const x=max*i/4,y=lo+(hi-lo)*i/4;
    svgNode(svg,'path',{d:'M'+X(x)+' '+topEdge+'V'+bottom+'M'+left+' '+Y(y)+'h'+side,stroke:'#2e3741'});
    text(X(x),bottom+17,number(x,2));
    text(left-6,Y(y)+4,number(y,2),'end');
  }
  text(left+side/2,bottom+38,label);
  text(left,topEdge-6,vertical,'start');
  const clip='clip-'+id;
  svgNode(svgNode(svg,'clipPath',{id:clip}),'rect',{x:left,y:topEdge,width:side,height});
  const layer=svgNode(svg,'g',{'clip-path':'url(#'+clip+')'});
  function line(xs,ys,stroke,extra={}) {
    const points=xs.map((x,i)=>X(x).toFixed(4)+','+Y(ys[i]).toFixed(4)).join(' ');
    if (/NaN|Infinity/.test(points)) throw Error('Nonfinite '+id+' series');
    return svgNode(layer,'polyline',{points,stroke,fill:'none','stroke-width':stroke===live?3:1.8,
                                    'stroke-linejoin':'round',...extra});
  }
  return {svg,X,Y,line};
}
function grid(edges) {
  const result=[edges[0]];
  for (const [i,b] of edges.slice(1).entries()) {
    if (edges[i]===b) continue;
    for (let j=1;j<80;j++) result.push(edges[i]+(b-edges[i])*(.5-.5*Math.cos(j*Math.PI/80)));
    result.push(b);
  }
  return result;
}
function plots() {
  const rows=[];
  for (const [i,c] of overlays().entries()) {
    if (!$(i?'overlay':'baseline').checked) continue;
    const row=fit(c);
    rows.push({...row.curves,tint:tints[i],center:globalSaturation(models[c].design,row.settings,.5)});
  }
  const z=$('zoom').value;
  if (!drag) {
    const end=z==='full'?neutral(10000):Math.max(last(tone.x),last(tone.y),...rows.flatMap(r=>[last(r.source),last(r.target)]));
    limit=Number(z)||25*Math.ceil(end/25);
  }
  const input=grid([...tone.x,Math.max(last(tone.x),limit)]),samples=input.map(tone.at);
  const v=grid([0,...design.saturation,1]);
  rows.push({input,output:samples.map(a=>a[0]),slope:samples.map(a=>a[1]),tint:live,
             guides:{v,x:color.base.map((_,i)=>v.map(h=>color.guide(i,h)))},center:color.base[1]});
  const t=plot('tone',limit,0,limit,'Input brightness','Output');
  const a=plot('appearance',1,0,1,'Saturation','Lightness');
  const dash={'stroke-dasharray':'4 4','stroke-width':1.1};
  t.line([0,limit],[0,limit],'#606875',dash);
  for (const [i,h] of design.saturation.entries()) {
    const line=a.line([0,1],[h,h],i===2?'#8cbfb4':'#4d6360',{...dash,'data-knot':i});
    svgNode(line,'title',{},knotNames[i]+' · '+number(h,5));
  }
  for (const q of color.base) a.line([q,q],[0,1],'#647280',dash);
  if ($('toneTicks').checked) {
    for (const [i,h] of tone.y.entries()) {
      const y=position(h,last(tone.y));
      const dot=svgNode(a.svg,'circle',{cx:a.X(1),cy:a.Y(y),r:4.8,fill:'#e5eef4','data-tone':i});
      svgNode(dot,'title',{},['Black','Shadows','Midtones','White','Highlights'][i]+' · '+number(y,5));
    }
  }
  for (const r of rows) {
    t.line(r.input,r.output,r.tint);
    if (r.tint!==live) {
      a.line(r.guides.x[1],r.guides.v,r.tint);
    } else {
      for (const i of [0,2,1]) {
        a.line(r.guides.x[i],v,live,i===1?{}:{opacity:.72,'stroke-width':2});
        a.line(r.guides.x[i],v,'transparent',{'stroke-width':15,'data-handle':'guide','data-guide':i,'data-axis':'x'});
      }
    }
  }
  for (const [j,i] of [1,2,4].entries()) {
    if (tone.x[i]>limit||tone.y[i]>limit) continue;
    const circle=svgNode(t.svg,'circle',{cx:t.X(tone.x[i]),cy:t.Y(tone.y[i]),r:7,fill:live,
                                          class:'handle','data-handle':inputs[j],'data-axis':'x'});
    svgNode(circle,'title',{},labels[inputs[j]]+' · '+number(settings[inputs[j]],4)+' nits');
  }
  for (const response of [false,true]) {
    const series=rows.map(r=>({x:response?r.guides.v:r.input,tint:r.tint,
      y:response?r.guides.x[1].map(u=>100*(u-r.center)):r.slope.map(Math.log2)}));
    const ys=series.flatMap(r=>r.y.filter((_,i)=>response||r.x[i]<=limit));
    const lo=Math.min(-1,Math.floor(Math.min(...ys))),hi=Math.max(1,Math.ceil(Math.max(...ys)));
    const max=response?1:limit;
    const chart=plot(response?'shift':'slope',max,lo,hi,response?'Plotted lightness':'Input brightness','',true);
    chart.line([0,max],[0,0],'#78828a',dash);
    for (const r of series) chart.line(r.x,r.y,r.tint);
  }
}
function update() {
  tone=toneModel(design,settings);
  color=colorModel(design,settings);
  for (const key of controls) {
    const slider=$(key),encode=inputs.includes(key)?Math.log2:v=>v;
    const [a,b]=bounds(key).map(encode);
    slider.min=a;slider.max=b;slider.value=encode(settings[key]);
    const text=number(settings[key],4);
    slider.parentElement.querySelector('output').textContent=text;
    slider.setAttribute('aria-valuetext',text+(inputs.includes(key)?' nits':''));
  }
  const edited=controls.some(k=>settings[k]!==original[k]);
  $('restore').disabled=!edited;
  $('state').classList.toggle('edited',edited);
  $('state').textContent=edited?'Edited · saved scores unchanged':'Fitted controls';
  plots();
  extraPlots?.();
}
function hint(key) {
  for (const name of bands) $(name)?.parentElement.classList.toggle('targeted',name===key);
  $('guideHint').textContent=key?'Drag right to increase '+labels[key].toLowerCase()+'.':
    'Drag a guide horizontally. Hover to see which band responds at that height.';
}
function pointer(e) {
  const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(e.currentTarget.getScreenCTM().inverse());
  const key=e.target.dataset.handle;
  if (key!=='guide') return {key,x:p.x,scale:limit/side};
  const w=color.weights(clamp(1-(p.y-topEdge)/side)).map((value,i)=>bands[i] in settings?value:0);
  const i=w.indexOf(Math.max(...w));
  const response=w[i]*color.response[Number(e.target.dataset.guide)];
  return {key:response>.005?bands[i]:null,x:p.x,scale:1/(side*response)};
}
function init(drawExtra) {
  extraPlots=drawExtra;
  for (const c of candidates) {
    const row=models[c];
    const type=row.design.color>=7?'C²':'Quadratic';
    $('model').add(new Option(c+' · '+type+' · '+(row.panel_count??row.control_count)+' controls',c));
  }
  for (const c of study.ranking) if (c!==study.reference) $('compare').add(new Option(c,c));
  $('model').value=study.best??candidates[0];
  $('compare').value=study.compare??'B02-T4-C4-early';
  for (const grade of Object.keys(study.targets)) $('grade').add(new Option(gradeName(grade),grade));
  for (const id of ['model','grade','weights']) $(id).onchange=loadFit;
  for (const id of ['zoom','baseline','overlay','toneTicks']) $(id).onchange=update;
  $('compare').onchange=()=>{$('overlay').checked=true;tables();update()};
  $('restore').onclick=loadFit;
  $('neutral').onclick=()=>{
    for (const key of controls) settings[key]=reset(key);
    update();
  };
  for (const button of document.querySelectorAll('[data-model]')) {
    button.onclick=()=>{$('model').value=button.dataset.model;loadFit();$('workbench').scrollIntoView()};
  }
  for (const svg of [$('tone'),$('appearance')]) {
    svg.onpointerdown=e=>{
      if (drag||e.button!==0) return;
      const hit=pointer(e);
      if (!hit.key) return;
      e.preventDefault();
      svg.setPointerCapture(e.pointerId);
      drag={...hit,id:e.pointerId,start:settings[hit.key]};
    };
    svg.onpointermove=e=>{
      if (!drag) {
        if (svg===$('appearance')) hint(pointer(e).key);
      } else if (e.pointerId===drag.id) {
        const key=drag.key,delta=(pointer(e).x-drag.x)*drag.scale;
        change(key,inputs.includes(key)?nits(neutral(drag.start)+delta):drag.start+delta);
      }
    };
    svg.onlostpointercapture=()=>{drag=null;hint();update()};
  }
  $('appearance').onpointerleave=()=>{if (!drag) hint()};
  loadFit();
  $('workbench').hidden=false;
}
window.addEventListener('error',e=>{
  $('workbench').hidden=true;
  $('failure').textContent='The preview could not be drawn. '+e.message;
  $('failure').hidden=false;
});
