// Signed curvature of x(v) on the editable center guide.
// Both halves share the same derivative at a bend and zero curvature there.
function guideCurvature(v) {
  const knots=design.saturation;
  if (v<=knots[0]||v>=last(knots)) return 0;
  const i=v<knots[2]?0:2,[a,b,c]=knots.slice(i,i+3);
  const width=v<b?b-a:b-c,t=(v-(v<b?a:c))/width;
  const rate=(color.guide(1,c)-color.guide(1,a))/(c-a);
  let first=2*t*t*(3-2*t),second=12*t*(1-t);
  if (design.geometry===8) {
    first=2*t**3*(10+t*(-15+6*t));
    second=60*t*t*(1-t)**2;
  } else if (design.geometry===9) {
    first=t*t*(10+t*(-20+t*(20-8*t)));
    second=2.5*(1-(2*t-1)**4);
  }
  return rate*second/(width*Math.hypot(1,rate*first)**3);
}

function drawDiagnostics() {
  const g=design.geometry,r=design.response;
  const geometry={5:'Fixed endpoints',6:'Centered bends',7:'Fixed endpoints and centered bends',
    8:'Integrated quintic smoothstep',9:'Flatter curvature peaks'};
  const response=['Symmetric response','Global saturation fixed at neutral','Midtone saturation fixed at neutral',
    'Extended regional range','Favors less saturated colors','Favors more saturated colors','Fitted response'];
  const layout=geometry[g]??'Free landmarks',gap=100*models[$('model').value].gap;
  $('geometry').textContent='G'+g+' · '+layout+' · '+number(gap)+'% minimum gap';
  $('law').textContent='R'+r+' · '+response[r]+' · Skew '+number(design.skew,5)+' · Range ±'+bounds('shadow_color')[1];

  const v=grid([0,...design.saturation,1]),k=v.map(guideCurvature);
  const peak=Math.max(1,Math.ceil(Math.max(...k.map(Math.abs))));
  const bend=plot('curvature',1,-peak,peak,'Plotted lightness','Curvature',true);
  const dash={'stroke-dasharray':'4 4','stroke-width':1.3};
  for (const h of design.saturation) bend.line([h,h],[-peak,peak],'#647280',dash);
  bend.line(v,k,live);

  const u=grid([0,1]),effect=plot('response',1,0,28,'Saturation after global controls','Percentage points',true);
  effect.line(u,u.map(q=>100*bandResponse(q,design.skew)),live);
  effect.line(u,u.map(q=>100*bandResponse(q)),'#ffbd70',dash);
  color.base.forEach((q,i)=>svgNode(effect.svg,'circle',{
    cx:effect.X(q),cy:effect.Y(100*color.response[i]),r:4,fill:live,class:'handle'
  }));
}

init(drawDiagnostics);
