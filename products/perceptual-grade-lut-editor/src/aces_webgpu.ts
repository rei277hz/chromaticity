// ACES 2.0 forward functions from the HDR Color Picker's WebGPU renderer.
// The fixed-function constants and OCIO tables come from gpu_parameter_blob.
export const ACES_SHADER = /* wgsl */ `
@group(0) @binding(4) var<storage, read> acesData: array<f32>;

const PROFILE_STRIDE: u32 = 56u;
const TABLES_OFFSET: u32 = 224u;
const TABLE_STRIDE: u32 = 1815u;

fn clamp3(v: vec3<f32>, lo: f32, hi: f32) -> vec3<f32> { return clamp(v, vec3<f32>(lo), vec3<f32>(hi)); }
fn matData(base: u32, v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    acesData[base] * v.x + acesData[base + 1u] * v.y + acesData[base + 2u] * v.z,
    acesData[base + 3u] * v.x + acesData[base + 4u] * v.y + acesData[base + 5u] * v.z,
    acesData[base + 6u] * v.x + acesData[base + 7u] * v.y + acesData[base + 8u] * v.z,
  );
}
fn signPow(v: f32, exponent: f32) -> f32 { return sign(v) * pow(abs(v), exponent); }
fn ap0ToLms(v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(.445181042*v.x + .34964928*v.y - .00112973212*v.z, .123734146*v.x + .613643706*v.y + .0563228019*v.z, .0117007261*v.x + .0280607939*v.y + .753939033*v.z);
}
fn acescgToAp0(v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(.6954522413574518*v.x + .14067869647029416*v.y + .16386906217225403*v.z, .04479456337203763*v.x + .8596711184564216*v.y + .09553431817154036*v.z, -.005525882558113544*v.x + .004025210305978659*v.y + 1.001500672252135*v.z);
}
fn p(base: u32, index: u32) -> f32 { return acesData[base + index]; }
fn tableBase(base: u32) -> u32 { return TABLES_OFFSET + u32(p(base, 55u)) * TABLE_STRIDE; }
fn reachSample(hue: f32, base: u32) -> f32 {
  let h = hue - floor(hue / 360.0) * 360.0;
  let i = u32(floor(h)) + 1u;
  let start = tableBase(base);
  let a = acesData[start + min(i, 362u)];
  let b = acesData[start + min(i + 1u, 362u)];
  return mix(a, b, fract(h));
}
fn cuspSample(hue: f32, base: u32) -> vec3<f32> {
  let h = hue - floor(hue / 360.0) * 360.0;
  let start = tableBase(base);
  let cusp = start + 363u;
  let hues = cusp + 1089u;
  var probe = i32(floor(h)) + 1;
  var lo = max(probe - 1, 0);
  var hi = min(probe + 2, 361);
  loop {
    if (lo + 1 >= hi) { break; }
    if (h > acesData[hues + u32(probe)]) { lo = probe; } else { hi = probe; }
    probe = (lo + hi) / 2;
  }
  let lower = u32(hi - 1);
  let upper = u32(hi);
  let t = clamp((h - acesData[hues + lower]) / (acesData[hues + upper] - acesData[hues + lower]), 0.0, 1.0);
  let a = vec3<f32>(acesData[cusp + lower*3u], acesData[cusp + lower*3u + 1u], acesData[cusp + lower*3u + 2u]);
  let b = vec3<f32>(acesData[cusp + upper*3u], acesData[cusp + upper*3u + 1u], acesData[cusp + upper*3u + 2u]);
  return mix(a, b, t);
}
fn rgbToJmh(rgb: vec3<f32>, lmsBase: u32, parameterized: bool) -> vec3<f32> {
  let lms = select(ap0ToLms(rgb), matData(lmsBase + 9u, rgb), parameterized);
  let q = vec3<f32>(signPow(lms.x,.42)/(27.1299992+pow(abs(lms.x),.42)), signPow(lms.y,.42)/(27.1299992+pow(abs(lms.y),.42)), signPow(lms.z,.42)/(27.1299992+pow(abs(lms.z),.42)));
  let a = 20.25881*q.x + 10.129405*q.y + .506470263*q.z;
  let b = 15480.0*q.x - 16887.2734*q.y + 1407.27271*q.z;
  let c = 1720.0*q.x + 1720.0*q.y - 3440.0*q.z;
  if (a <= 0.0) { return vec3<f32>(0.0); }
  var h = degrees(atan2(c, b));
  if (h < 0.0) { h += 360.0; }
  return vec3<f32>(100.0*pow(a,1.13705599), length(vec2<f32>(b,c)), h);
}
fn solveJ(j: f32, m: f32, focus: f32, gain: f32, jMax: f32) -> f32 {
  let ms = m / gain;
  let a = ms / focus;
  if (j < focus) { let b = 1.0-ms; let c = -j; let r = sqrt(max(b*b - 4.0*a*c, 0.0)); return -2.0*c/(b+r); }
  let b = -(1.0+ms+jMax*a); let c = jMax*ms+j; let r = sqrt(max(b*b-4.0*a*c,0.0)); return -2.0*c/(b-r);
}
fn focusGain(j: f32, cuspJ: f32, jMax: f32) -> f32 { let threshold=.7*cuspJ+.3*jMax; if (j > threshold) { let g=log((jMax-threshold)/max(.0001,jMax-j))/log(10.0); return g*g+1.0; } return 1.0; }
fn gamutBoundary(c: vec3<f32>, gammaTop: f32, gammaBottom: f32, jSource: f32, jCusp: f32, slope: f32, jMax: f32) -> f32 {
  let lower=jCusp*pow(jSource/jCusp,gammaBottom)/(c.x/c.y-slope); let upper=c.y*(jMax-jCusp)*pow((jMax-jSource)/(jMax-jCusp),gammaTop)/(slope*c.y+jMax-c.x); let s=.12*c.y; let h=max(s-abs(lower-upper),0.0)/s; return min(lower,upper)-h*h*h*s/6.0;
}
fn toneForward(j:f32,base:u32)->f32 { let a=.0323680267*pow(abs(j)*.00999999978,.879464149); let y=pow(27.1299992*a/(1.0-a),2.38095238); let f=p(base,44u)*pow(y/(y+p(base,43u)),1.14999998); let yts=max(f*f/(f+.0399999991),0.0); let fly=pow(.7937005721*yts,.42); return sign(j)*100.0*pow(fly/(27.1299992+fly)*30.8946857,1.13705599); }
fn toeForward(x:f32,limit:f32,k1In:f32,k2In:f32)->f32 { let k2=max(k2In,.001); let k1=sqrt(k1In*k1In+k2*k2); let k3=(limit+k1)/(limit+k2); if(x>limit){return x;} let value=k3*x-k1; return .5*(value+sqrt(value*value+4.0*k2*k3*x)); }
fn chromaForward(jmh:vec3<f32>,base:u32)->vec3<f32> { let j=jmh.x; let m=jmh.y; let h=jmh.z; let jts=toneForward(j,base); if(m==0.0||j==0.0){return vec3<f32>(jts,0.0,h);} let r=radians(h);let co=cos(r);let si=sin(r);let mn=co*p(base,45u)+(2.0*co*co-1.0)*p(base,46u)+(4.0*co*co*co-3.0*co)*p(base,47u)+si*p(base,48u)+(2.0*co*si)*p(base,49u)+(3.0*si-4.0*si*si*si)*p(base,50u)+p(base,51u);let nj=jts/p(base,36u);let snj=max(1.0-nj,0.0);let limit=pow(nj,.879464149)*reachSample(h,base)/mn;var mcp=m*pow(jts/j,.879464149)/mn;mcp=limit-toeForward(limit-mcp,limit-.001,snj*p(base,53u),sqrt(nj*nj+p(base,54u)));mcp=toeForward(mcp,limit,nj*p(base,52u),snj);return vec3<f32>(jts,mcp*mn,h); }
fn remapForward(m:f32,boundary:f32,reach:f32)->f32 {let ratio=boundary/reach;let proportion=max(ratio,.75);let threshold=proportion*boundary;if(proportion>=1.0||m<=threshold){return m;}let scale=(reach-threshold)/((reach-threshold)/(boundary-threshold)-1.0);let nd=(m-threshold)/scale;return threshold+scale*nd/(1.0+nd);}
fn gamutForward(jmh:vec3<f32>,jx:f32,reachValue:f32,base:u32)->vec3<f32>{let j=jmh.x;let m=jmh.y;let h=jmh.z;let jMax=p(base,36u);if(m<=0.0||j>jMax){return vec3<f32>(j,0.0,h);}let cusp=cuspSample(h,base);let fw=min(1.0,1.3-cusp.x/jMax);let focus=mix(cusp.x,p(base,39u),fw);let gain=p(base,40u)*focusGain(jx,cusp.x,jMax);let js=solveJ(j,m,focus,gain,jMax);let sb=select(jMax-js,js,js<focus);let slope=sb*(js-focus)/(focus*gain);let jc=solveJ(cusp.x,cusp.y,focus,gain,jMax);let boundary=gamutBoundary(cusp,cusp.z,p(base,41u),js,jc,slope,jMax);if(boundary<=0.0){return vec3<f32>(j,0.0,h);}let reach=jMax*pow(js/jMax,.879464149)/(jMax/reachValue-slope);let remapped=remapForward(m,boundary,reach);return vec3<f32>(js+remapped*slope,remapped,h);}
fn jmhToTarget(jmh:vec3<f32>,base:u32)->vec3<f32>{let r=radians(jmh.z);let a=pow(jmh.x*.00999999978,.879464149);let b=jmh.y*cos(r);let c=jmh.y*sin(r);let ra=vec3<f32>(.0323680267*a+2.07657631e-5*b+1.32606210e-5*c,.0323680267*a-4.10250432e-5*b-1.20174373e-5*c,.0323680267*a-1.01296409e-5*b-2.90076074e-4*c);let lim=min(abs(ra),vec3<f32>(.99000001));let lms=sign(ra)*pow(27.1299992*lim/(1.0-lim),vec3<f32>(2.38095236));return matData(base+27u,lms);}
fn profileBase(id: u32) -> u32 { if (id == 0u) { return 0u; } if (id == 1u) { return PROFILE_STRIDE; } if (id == 2u) { return 2u * PROFILE_STRIDE; } return 3u * PROFILE_STRIDE; }
fn forwardAcesAp0(ap0:vec3<f32>,base:u32)->vec3<f32>{let start=rgbToJmh(ap0,base,false);let chroma=chromaForward(start,base);let compressed=gamutForward(chroma,chroma.x,reachSample(start.z,base),base);return clamp3(jmhToTarget(compressed,base),0.0,p(base,37u));}
fn forwardAces(acescg:vec3<f32>,base:u32)->vec3<f32>{return forwardAcesAp0(acescgToAp0(acescg),base);}

fn acesDisplayXyz(ap1: vec3<f32>) -> vec3<f32> {
  let base = profileBase(1u);
  return matData(base + 18u, forwardAces(ap1, base));
}
`;
