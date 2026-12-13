<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WebGPU Real-Time Procedural Urban City</title>
<style>
  body, html { margin: 0; padding: 0; overflow: hidden; width: 100%; height: 100%; background: #010206; font-family: monospace; color: #00ffcc; }
  canvas { display: block; width: 100%; height: 100%; }
  #ui { position: absolute; top: 20px; left: 20px; background: rgba(2,4,12,0.9); border: 1px solid #00ffcc; padding: 15px; border-radius: 6px; pointer-events: none; box-shadow: 0 0 20px rgba(0,255,204,0.25); z-index: 10; }
</style>
</head>
<body>
<div id="ui">
  <h3 style="margin:0 0 8px 0; letter-spacing:1px;">METROPOLIS // WEBGPU</h3>
  <p style="margin:4px 0;">[Click] Capture Mouse Look</p>
  <p style="margin:4px 0;">[W, A, S, D] Horizontal Flight</p>
  <p style="margin:4px 0;">[Q / E] Down / Up Elevation</p>
  <p style="margin:4px 0;">[Shift] 3x Turbo Acceleration</p>
  <p style="margin:4px 0;">[M] Mute / Unmute Audio &nbsp;<span style="pointer-events:auto;">Music <input id="musicVol" type="range" min="0" max="100" value="100" style="vertical-align:middle;width:90px;accent-color:#00ffcc;"></span></p>
  <p style="margin:4px 0;">[T] Skip Time &nbsp; [R] Change Weather</p>
  <p id="hud" style="margin:8px 0 4px 0; color:#fff;">--:--</p>
  <p style="margin:4px 0; pointer-events:auto;">Quality: <select id="quality" style="background:#02040c;color:#00ffcc;border:1px solid #00ffcc;font-family:monospace;"><option value="auto">Auto</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option></select></p>
  <p style="margin:4px 0; opacity:0.7;">[Esc] frees the mouse for settings</p>
  <p style="margin:4px 0; opacity:0.7;">Sound starts on first click</p>
</div>
<canvas id="canvas"></canvas>

<script>
async function startApp() {
  if (!navigator.gpu) {
    alert("WebGPU not supported on this browser/environment.");
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  const device = await adapter.requestDevice();
  device.addEventListener('uncapturederror', e => console.error('GPU:', e.error.message));

  const canvas = document.getElementById('canvas');
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();

  let renderScale = 1, qSteps = 100;
  function resize() {
    canvas.width = Math.max(1, Math.floor(window.innerWidth * window.devicePixelRatio * renderScale));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * window.devicePixelRatio * renderScale));
    context.configure({ device, format, alphaMode: 'premultiplied' });
  }
  window.addEventListener('resize', resize);
  resize();

  // Uniform layout (floats):
  // [0..15] view matrix (unused), [16..31] projection matrix (unused)
  // [32] time, [33] resX, [34] resY, [35] camX
  // [36] camY, [37] camZ, [38] yaw, [39] pitch
  const uniformBufferSize = (16 + 16 + 16) * 4;
  const uniformBuffer = device.createBuffer({
    size: uniformBufferSize,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  const uniformArray = new Float32Array(uniformBufferSize / 4);

  const shaderCode = `
    struct Uniforms {
      viewMatrix : mat4x4<f32>,
      projMatrix : mat4x4<f32>,
      params : vec4<f32>,  // x: time, y: resX, z: resY, w: camX
      params2 : vec4<f32>, // x: camY, y: camZ, z: yaw, w: pitch
      params3 : vec4<f32>, // xyz: sun direction, w: lightning
      params4 : vec4<f32>  // x: rain, y: fog, z: overcast, w: march steps
    };
    @binding(0) @group(0) var<uniform> u : Uniforms;

    struct VertexOutput {
      @builtin(position) pos : vec4<f32>,
      @location(0) uv : vec2<f32>,
    };

    @vertex
    fn vs_main(@builtin(vertex_index) vi : u32) -> VertexOutput {
      var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0,  1.0)
      );
      var o: VertexOutput;
      let p = pos[vi];
      o.pos = vec4<f32>(p, 0.0, 1.0);
      o.uv = p;
      return o;
    }

    var<private> SUN: vec3<f32>;
    var<private> LDIR: vec3<f32>;
    var<private> DAY: f32;
    var<private> gSeed: f32;
    var<private> gLa: f32;

    fn hash(n: f32) -> f32 { return fract(sin(n) * 43758.5453123); }

    fn noise(x: vec2<f32>) -> f32 {
      let p = floor(x);
      let f = fract(x);
      let k = p.x + p.y * 57.0;
      return mix(mix(hash(k), hash(k + 1.0), f.x), mix(hash(k + 57.0), hash(k + 58.0), f.x), f.y);
    }

    fn fbm(x: vec2<f32>) -> f32 {
      var a = 0.5; var s = 0.0; var q = x;
      for (var i = 0; i < 4; i++) { s += a * noise(q); q = q * 2.03 + 11.7; a *= 0.5; }
      return s;
    }

    // Sky: day, sunset, night (moon + stars) and overcast
    fn skyCol(rd: vec3<f32>) -> vec3<f32> {
      let h = clamp(rd.y, 0.0, 1.0);
      let warm = 1.0 - smoothstep(0.0, 0.4, SUN.y);
      let oc = u.params4.z;
      let dayH = mix(vec3<f32>(0.70, 0.84, 0.97), vec3<f32>(1.0, 0.55, 0.30), warm);
      let dayZ = mix(vec3<f32>(0.10, 0.36, 0.78), vec3<f32>(0.22, 0.22, 0.50), warm);
      let nite = mix(vec3<f32>(0.03, 0.04, 0.09), vec3<f32>(0.005, 0.01, 0.035), pow(h, 0.45));
      var c = mix(nite, mix(dayH, dayZ, pow(h, 0.45)), DAY);
      c = mix(c, vec3<f32>(0.50, 0.54, 0.60) * (0.06 + 0.94 * DAY), oc * 0.7);
      let k = 1.0 - oc * 0.9;
      let s = max(dot(rd, SUN), 0.0);
      c += mix(vec3<f32>(1.0, 0.85, 0.6), vec3<f32>(1.0, 0.5, 0.25), warm) * (pow(s, 6.0) * 0.25 + pow(s, 64.0) * 0.5) * k;
      c += vec3<f32>(1.0, 0.95, 0.8) * smoothstep(0.9993, 0.9998, s) * 12.0 * k;
      let mo = max(dot(rd, -SUN), 0.0);
      c += vec3<f32>(0.75, 0.85, 1.0) * (smoothstep(0.9993, 0.9996, mo) * 3.0 + pow(mo, 50.0) * 0.08) * (1.0 - DAY) * k;
      let st = step(0.996, hash(floor(rd.x * 280.0) * 1.3 + floor(rd.y * 280.0) * 57.7 + floor(rd.z * 280.0) * 131.1));
      c += vec3<f32>(1.0) * st * (1.0 - DAY) * k * smoothstep(0.0, 0.2, rd.y);
      return c;
    }

    // Drifting volumetric-looking clouds on a high plane
    fn cloudLayer(ro: vec3<f32>, rd: vec3<f32>, base: vec3<f32>) -> vec3<f32> {
      if (rd.y < 0.02) { return base; }
      let tt = (260.0 - ro.y) / rd.y;
      let p = (ro.xz + rd.xz * tt) * 0.004 + vec2<f32>(u.params.x * 0.004, u.params.x * 0.0015);
      let d = smoothstep(0.48 - 0.3 * u.params4.z, 0.78 - 0.1 * u.params4.z, fbm(p));
      let d2 = smoothstep(0.48 - 0.3 * u.params4.z, 0.78 - 0.1 * u.params4.z, fbm(p + SUN.xz * 0.05));
      let light = 1.0 - clamp(d2 - d * 0.5, 0.0, 1.0) * 0.45;
      let s = max(dot(rd, SUN), 0.0);
      let cc = mix(vec3<f32>(0.62, 0.68, 0.78), vec3<f32>(1.0, 0.98, 0.95), light) + vec3<f32>(1.0, 0.9, 0.7) * pow(s, 8.0) * 0.3;
      let cc2 = cc * (0.06 + 0.94 * DAY) * (1.0 - 0.45 * u.params4.z);
      return mix(base, cc2, d * 0.9 * smoothstep(0.02, 0.25, rd.y));
    }

    fn bx(l: vec2<f32>, y: f32, hw: f32, hd: f32, h: f32) -> f32 {
      return max(max(abs(l.x) - hw, abs(l.y) - hd), y - h);
    }

    // Modern towers: slab, podium + tower, or stepped setbacks
    fn bld(p: vec3<f32>, id: vec2<f32>) -> f32 {
      let l = p.xz - (id + 0.5) * 45.0;
      let s = id.x * 127.1 + id.y * 311.7;
      let h = 25.0 + hash(s) * 85.0;
      let w = 10.0 + hash(s * 1.3) * 5.0;
      let dp = 10.0 + hash(s * 1.7) * 5.0;
      let ty = hash(s * 2.9);
      if (ty < 0.4) { return bx(l, p.y, w, dp, h); }
      if (ty < 0.75) { return min(bx(l, p.y, w, dp, 9.0), bx(l, p.y, w * 0.62, dp * 0.62, h)); }
      return min(bx(l, p.y, w, dp, h * 0.45), min(bx(l, p.y, w * 0.75, dp * 0.75, h * 0.75), bx(l, p.y, w * 0.5, dp * 0.5, h)));
    }

    // Check the 4 nearest cells so rays never clip neighbors
    fn bAll(p: vec3<f32>) -> f32 {
      let id = floor(p.xz / 45.0);
      let l = p.xz - (id + 0.5) * 45.0;
      let sx = select(-1.0, 1.0, l.x > 0.0);
      let sz = select(-1.0, 1.0, l.y > 0.0);
      return min(min(bld(p, id), bld(p, id + vec2<f32>(sx, 0.0))),
                 min(bld(p, id + vec2<f32>(0.0, sz)), bld(p, id + vec2<f32>(sx, sz))));
    }

    // kind 0: cars (boxes), kind 1: pedestrians (capsules)
    fn lane(lat: f32, y: f32, al: f32, sd: f32, sg: f32, kind: i32) -> f32 {
      let off = select(6.4, 2.8, kind == 0);
      let per = select(4.0, 14.0, kind == 0);
      let spd = select(1.4, 9.0, kind == 0);
      let tw = select(u.params.x, cyc(sd).y, kind == 0);
      let a = al - sg * spd * tw;
      let cid = floor(a / per);
      let la = a - (cid + 0.5) * per;
      let r = hash(cid * 7.13 + sd * 13.7 + sg * 3.1 + f32(kind) * 5.3);
      if (r < select(0.6, 0.8, kind == 0)) { return 1.5; }
      let q = vec3<f32>(lat - off * sg, y, la);
      var d: f32;
      if (kind == 0) {
        let b1 = length(max(abs(q - vec3<f32>(0.0, 0.7, 0.0)) - vec3<f32>(0.9, 0.5, 2.1), vec3<f32>(0.0)));
        let b2 = length(max(abs(q - vec3<f32>(0.0, 1.35, -0.2)) - vec3<f32>(0.75, 0.35, 1.1), vec3<f32>(0.0)));
        d = min(b1, b2);
      } else {
        d = length(vec3<f32>(q.x, q.y - clamp(q.y, 0.3, 1.45), q.z)) - 0.27;
      }
      if (d < 0.1) { gSeed = r; gLa = la * sg; }
      return d;
    }

    const CP = 22.0;
    const CD = 9.0;

    // Per-street stop cycle: x = phase, y = warped car time (frozen while phase < CD), z = cycle id
    fn cyc(sd: f32) -> vec3<f32> {
      let tt = u.params.x + hash(sd * 3.7) * CP;
      let c = floor(tt / CP);
      let ph = tt - c * CP;
      return vec3<f32>(ph, c * (CP - CD) + max(ph - CD, 0.0), c);
    }

    // Is a stopped car sitting on the crosswalk at cw?
    fn blocked(cw: f32, sd: f32, tw: f32) -> bool {
      for (var i = 0; i < 2; i++) {
        let sg = select(-1.0, 1.0, i == 0);
        let a = cw - sg * 9.0 * tw;
        let cid = floor(a / 14.0);
        let c = (cid + 0.5) * 14.0;
        if (abs(c - a) < 3.9 && hash(cid * 7.13 + sd * 13.7 + sg * 3.1) >= 0.8) { return true; }
      }
      return false;
    }

    // Pedestrians crossing at the crosswalk 8 units past each intersection
    fn crossing(lat: f32, y: f32, al: f32, sd: f32) -> f32 {
      let cw = 45.0 * round((al - 8.0) / 45.0) + 8.0;
      let dl = abs(al - cw);
      if (dl > 2.5) { return dl - 1.4; }
      let cy = cyc(sd);
      let r = hash(cw * 1.7 + sd * 5.1 + cy.z * 11.3);
      if (cy.x < 0.8 || cy.x > CD - 0.8 || r < 0.5 || blocked(cw, sd, cy.y)) { return 1.5; }
      let pr = (cy.x - 0.8) / (CD - 1.6) * 2.0 - 1.0;
      var d = 100.0;
      for (var i = 0; i < 2; i++) {
        let dir = select(-1.0, 1.0, i == 0);
        let q = vec3<f32>(lat - pr * 6.4 * dir, y, al - cw - dir * 0.9);
        let dd = length(vec3<f32>(q.x, q.y - clamp(q.y, 0.3, 1.45), q.z)) - 0.27;
        if (dd < 0.1) { gSeed = hash(r * 50.0 + f32(i)); }
        d = min(d, dd);
      }
      return d;
    }

    fn street(lat: f32, y: f32, al: f32, sd: f32, kind: i32) -> f32 {
      let bnd = length(max(vec2<f32>(abs(lat) - 7.2, y - 2.2), vec2<f32>(0.0)));
      if (bnd > 0.6) { return bnd; }
      var d = min(lane(lat, y, al, sd, 1.0, kind), lane(lat, y, al, sd, -1.0, kind));
      if (kind == 1) { d = min(d, crossing(lat, y, al, sd)); }
      return d;
    }

    // Streets run along every multiple of 45 on x and z
    fn mov(p: vec3<f32>, kind: i32) -> f32 {
      let k = round(p.x / 45.0);
      let m = round(p.z / 45.0);
      return min(street(p.x - k * 45.0, p.y, p.z, k, kind), street(p.z - m * 45.0, p.y, p.x, m + 100.0, kind));
    }

    // Flock of birds circling high above the towers
    fn birds(p: vec3<f32>) -> f32 {
      if (p.y < 105.0) { return 105.0 - p.y; }
      var d = 1000.0;
      for (var i = 0; i < 7; i++) {
        let fi = f32(i);
        let w = (0.2 + 0.05 * hash(fi * 5.7)) * select(-1.0, 1.0, i % 2 == 0);
        let a = w * u.params.x + fi * 0.9;
        let r = 55.0 + 14.0 * hash(fi * 3.1);
        let c = vec3<f32>(r * cos(a), 120.0 + 12.0 * sin(a * 2.0 + fi), r * sin(a) + 40.0);
        let dd = p - c;
        let bd = length(dd) - 3.0;
        if (bd > 0.6) { d = min(d, bd); continue; }
        let T = vec3<f32>(-sin(a), 0.0, cos(a)) * sign(w);
        let q = vec3<f32>(dd.x * T.z - dd.z * T.x, dd.y, dot(dd, T));
        let ax = abs(q.x);
        let fl = sin(u.params.x * 9.0 + fi * 2.0) * ax * 0.45;
        let body = (length(vec3<f32>(q.x * 1.6, q.y * 1.6, q.z * 0.7)) - 0.25) * 0.6;
        let wing = length(max(abs(vec3<f32>(ax - 1.2, q.y - fl, q.z + ax * 0.3)) - vec3<f32>(1.2, 0.03, 0.3), vec3<f32>(0.0)));
        d = min(d, min(body, wing));
      }
      return d;
    }

    // Airliners crossing the sky on straight tracks
    fn planes(p: vec3<f32>) -> f32 {
      if (p.y < 160.0) { return 160.0 - p.y; }
      var d = 1000.0;
      for (var i = 0; i < 3; i++) {
        let fi = f32(i);
        let ang = fi * 2.1 + 0.4;
        let dir = vec2<f32>(cos(ang), sin(ang));
        let sv = vec2<f32>(-dir.y, dir.x);
        let s = fract((u.params.x * 22.0 + fi * 270.0) / 800.0) * 800.0 - 400.0;
        let off = fi * 70.0 - 70.0;
        let c = vec3<f32>(dir.x * s + sv.x * off, 180.0 + 20.0 * fi, dir.y * s + sv.y * off);
        let dd = p - c;
        let q = vec3<f32>(dd.x * sv.x + dd.z * sv.y, dd.y, dd.x * dir.x + dd.z * dir.y);
        let bd = length(q) - 24.0;
        if (bd > 1.0) { d = min(d, bd); continue; }
        let fus = length(vec3<f32>(q.x, q.y, q.z - clamp(q.z, -12.0, 12.0))) - 1.4;
        let wing = length(max(abs(vec3<f32>(q.x, q.y, q.z + abs(q.x) * 0.45 - 1.0)) - vec3<f32>(11.0, 0.2, 1.8), vec3<f32>(0.0)));
        let fin = length(max(abs(q - vec3<f32>(0.0, 2.6, -11.0)) - vec3<f32>(0.15, 2.6, 1.6), vec3<f32>(0.0)));
        let tp = length(max(abs(q - vec3<f32>(0.0, 0.3, -11.0)) - vec3<f32>(4.5, 0.15, 1.2), vec3<f32>(0.0)));
        d = min(d, min(min(fus, wing), min(fin, tp)));
      }
      return d;
    }

    fn scene(p: vec3<f32>) -> f32 {
      return min(min(min(p.y, bAll(p)), min(mov(p, 0), mov(p, 1))), min(birds(p), planes(p)));
    }

    fn nrm(p: vec3<f32>) -> vec3<f32> {
      let e = vec2<f32>(0.02, -0.02);
      return normalize(e.xyy * scene(p + e.xyy) + e.yyx * scene(p + e.yyx) + e.yxy * scene(p + e.yxy) + e.xxx * scene(p + e.xxx));
    }

    fn shadow(p: vec3<f32>) -> f32 {
      var t = 0.3;
      var r = 1.0;
      for (var i = 0; i < 20; i++) {
        if (f32(i) > u.params4.w * 0.2) { break; }
        let d = bAll(p + LDIR * t);
        r = min(r, 6.0 * d / t);
        t += clamp(d, 0.5, 12.0);
        if (r < 0.01 || t > 250.0) { break; }
      }
      return clamp(r, 0.0, 1.0);
    }

    @fragment
    fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
      let res = u.params.yz;
      let uv = input.uv * vec2<f32>(res.x / res.y, 1.0);
      let ro = vec3<f32>(u.params.w, u.params2.x, u.params2.y);
      SUN = normalize(u.params3.xyz);
      DAY = smoothstep(-0.12, 0.15, SUN.y);
      LDIR = select(-SUN, SUN, SUN.y > 0.0);

      let cy = cos(u.params2.z);
      let sy = sin(u.params2.z);
      let cp = cos(u.params2.w);
      let sp = sin(u.params2.w);
      let fwd = vec3<f32>(sy * cp, sp, cy * cp);
      let right = vec3<f32>(cy, 0.0, -sy);
      let up = cross(fwd, right);
      let rd = normalize(right * uv.x + up * uv.y + fwd * 1.3);

      var t = 0.0;
      var hit = false;
      for (var i = 0; i < 100; i++) {
        if (f32(i) >= u.params4.w) { break; }
        let d = scene(ro + rd * t);
        if (d < 0.02 + t * 0.0004) { hit = true; break; }
        t += d * 0.8;
        if (t > 500.0) { break; }
      }

      var col = vec3<f32>(0.0);
      if (hit) {
        let p = ro + rd * t;
        let n = nrm(p);
        let dB = bAll(p);
        let dC = mov(p, 0);
        let cSeed = gSeed;
        let cLa = gLa;
        let dP = mov(p, 1);
        let pSeed = gSeed;
        let dG = p.y;
        let dK = birds(p);
        let dA = planes(p);
        let dm = min(min(min(dB, dC), min(dP, dG)), min(dK, dA));

        var alb = vec3<f32>(0.5);
        var emi = vec3<f32>(0.0);
        var refl = 0.0;

        if (dm == dC) {
          // Car
          let hue = hash(cSeed * 91.7);
          alb = 0.5 + 0.5 * cos(6.2831 * (hue + vec3<f32>(0.0, 0.33, 0.67)));
          alb = mix(alb * 0.8, vec3<f32>(0.85), step(0.7, fract(hue * 7.0)));
          refl = 0.2;
          if (p.y > 1.1 && n.y < 0.7) { alb = vec3<f32>(0.03, 0.05, 0.08); refl = 0.6; }
          if (p.y > 0.5 && p.y < 0.95) {
            if (cLa > 1.9) { emi = vec3<f32>(2.0, 1.9, 1.5); }
            if (cLa < -1.9) { emi = vec3<f32>(1.6, 0.1, 0.1); }
          }
        } else if (dm == dP) {
          // Pedestrian
          let h2 = hash(pSeed * 53.1);
          alb = 0.5 + 0.5 * cos(6.2831 * (h2 + vec3<f32>(0.0, 0.33, 0.67)));
          if (p.y > 1.5) { alb = vec3<f32>(0.8, 0.6, 0.5); }
          if (p.y < 0.85) { alb = vec3<f32>(0.12, 0.13, 0.18); }
        } else if (dm == dK) {
          alb = vec3<f32>(0.07, 0.07, 0.09);
        } else if (dm == dA) {
          alb = select(vec3<f32>(0.92, 0.94, 0.97), vec3<f32>(0.55, 0.58, 0.62), n.y < -0.3);
          refl = 0.15;
        } else if (dm == dB) {
          // Glass curtain-wall tower
          if (n.y > 0.7) {
            alb = vec3<f32>(0.35, 0.36, 0.38);
          } else {
            let hz = select(p.x, p.z, abs(n.x) > abs(n.z));
            let fu = fract(hz / 2.4);
            let fy = fract(p.y / 3.8);
            let glass = step(0.07, fu) * step(fu, 0.93) * step(0.13, fy) * step(fy, 0.9);
            let id = floor(p.xz / 45.0);
            let bs = id.x * 127.1 + id.y * 311.7;
            let tint = mix(vec3<f32>(0.20, 0.42, 0.55), vec3<f32>(0.25, 0.35, 0.60), hash(bs * 3.3));
            let lit = step(0.93 - 0.5 * (1.0 - DAY), hash(floor(hz / 2.4) * 7.7 + floor(p.y / 3.8) * 13.1 + bs));
            alb = mix(vec3<f32>(0.62, 0.64, 0.66) * (0.8 + 0.2 * hash(bs)), tint * 0.25, glass);
            refl = glass * 0.65;
            emi = vec3<f32>(1.0, 0.8, 0.5) * 0.35 * lit * glass;
            let neon = step(0.985, hash(floor(p.y / 3.8) * 3.1 + bs));
            emi += (0.5 + 0.5 * cos(6.2831 * (hash(bs * 5.1) + vec3<f32>(0.0, 0.33, 0.67)))) * 2.2 * (1.0 - DAY) * neon * (1.0 - glass);
          }
        } else {
          // Street and sidewalk
          let k = abs(p.x - 45.0 * round(p.x / 45.0));
          let m = abs(p.z - 45.0 * round(p.z / 45.0));
          let lat = min(k, m);
          let al = select(p.z, p.x, k > m);
          if (lat < 5.6) {
            alb = vec3<f32>(0.07, 0.075, 0.085);
            refl = 0.08 + 0.5 * u.params4.x;
            if (max(k, m) > 5.6) {
              let dash = step(fract(al / 6.0), 0.5) * step(lat, 0.12);
              alb = mix(alb, vec3<f32>(0.9, 0.8, 0.3), dash);
              alb = mix(alb, vec3<f32>(0.8), step(abs(lat - 5.2), 0.08));
              let cwl = abs(al - (45.0 * round((al - 8.0) / 45.0) + 8.0));
              alb = mix(alb, vec3<f32>(0.85), step(cwl, 1.4) * step(lat, 5.4) * step(fract(lat * 0.8), 0.5));
            }
          } else {
            alb = vec3<f32>(0.45, 0.45, 0.43) * (0.9 + 0.1 * step(0.04, fract(p.x * 0.5)) * step(0.04, fract(p.z * 0.5)));
            refl = 0.25 * u.params4.x;
          }
        }

        let ndl = max(dot(n, LDIR), 0.0);
        var sh = 0.0;
        if (ndl > 0.0) { sh = shadow(p + n * 0.2); }
        let sky = mix(vec3<f32>(0.30, 0.36, 0.42), vec3<f32>(0.45, 0.62, 0.85), n.y * 0.5 + 0.5) * mix(vec3<f32>(0.07, 0.09, 0.17), vec3<f32>(1.0), DAY) * (1.0 - 0.35 * u.params4.z);
        let lcol = select(vec3<f32>(0.5, 0.6, 1.0) * smoothstep(0.0, 0.2, -SUN.y) * 0.12, mix(vec3<f32>(1.0, 0.5, 0.25), vec3<f32>(1.0, 0.93, 0.8), smoothstep(0.0, 0.5, SUN.y)) * 2.6 * smoothstep(0.0, 0.2, SUN.y), SUN.y > 0.0) * (1.0 - 0.7 * u.params4.z);
        var c = alb * (lcol * ndl * sh + sky * 0.9);
        let fres = 0.35 + 0.65 * pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        c = mix(c, skyCol(reflect(rd, n)), clamp(refl * fres, 0.0, 1.0));
        c += emi * (1.0 + 2.0 * (1.0 - DAY));

        let fog = 1.0 - exp(-(0.0016 + 0.006 * u.params4.y + 0.002 * u.params4.x) * t);
        let haze = mix(skyCol(normalize(vec3<f32>(rd.x, 0.03, rd.z))), vec3<f32>(0.5, 0.55, 0.6) * (0.1 + 0.9 * DAY), clamp(u.params4.y + 0.5 * u.params4.z, 0.0, 1.0) * 0.7);
        col = mix(c, haze, fog);
      } else {
        col = cloudLayer(ro, rd, skyCol(rd));
      }

      let rain = u.params4.x;
      if (rain > 0.01) {
        let ax = input.uv.x * res.x / res.y * 70.0;
        let cx = floor(ax);
        let rr = hash(cx * 1.7);
        let yy = fract(input.uv.y * 1.5 + u.params.x * (1.6 + rr * 1.2) + rr * 9.0);
        let streak = step(0.55, hash(cx * 3.3)) * step(abs(fract(ax) - 0.5), 0.1) * smoothstep(0.0, 0.03, yy) * (1.0 - smoothstep(0.03, 0.14, yy));
        col += vec3<f32>(0.7, 0.8, 1.0) * streak * rain * 0.18;
      }
      col += vec3<f32>(0.7, 0.75, 1.0) * u.params3.w * 0.6;
      col = pow(1.0 - exp(-col * 1.1), vec3<f32>(1.0 / 2.2));
      return vec4<f32>(col, 1.0);
    }
  `;

  const shaderModule = device.createShaderModule({ code: shaderCode });
  const info = await shaderModule.getCompilationInfo();
  for (const m of info.messages) console.log(`${m.type} line ${m.lineNum}: ${m.message}`);

  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shaderModule, entryPoint: 'vs_main' },
    fragment: { module: shaderModule, entryPoint: 'fs_main', targets: [{ format }] },
    primitive: { topology: 'triangle-list' }
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uniformBuffer } }]
  });

  // Flight controls and state
  const camPos = { x: 2.0, y: 10.0, z: -60.0 };
  const camRot = { pitch: 0.0, yaw: 0.0 };

  let moveForward = false, moveBackward = false, moveLeft = false, moveRight = false;
  let moveUp = false, moveDown = false, turbo = false;

  let dragging = false;

  canvas.addEventListener('click', () => {
    const p = canvas.requestPointerLock();
    if (p && p.catch) p.catch(err => console.warn('Pointer lock rejected:', err));
  });
  document.addEventListener('pointerlockerror', () => {
    console.warn('Pointer lock failed (sandboxed iframe or blocked). Use click-and-drag to look.');
  });

  // Fallback: hold the mouse button and drag to look
  canvas.addEventListener('pointerdown', () => { dragging = true; });
  window.addEventListener('pointerup', () => { dragging = false; });
  window.addEventListener('blur', () => { dragging = false; });

  document.addEventListener('mousemove', (e) => {
    if (document.pointerLockElement === canvas || dragging) {
      camRot.yaw += e.movementX * 0.0025;
      camRot.pitch -= e.movementY * 0.0025;
      camRot.pitch = Math.max(-1.5, Math.min(1.5, camRot.pitch));
    }
  });

  document.addEventListener('keydown', (e) => {
    switch (e.code) {
      case 'KeyW': moveForward = true; break;
      case 'KeyS': moveBackward = true; break;
      case 'KeyA': moveLeft = true; break;
      case 'KeyD': moveRight = true; break;
      case 'KeyQ': moveDown = true; break;
      case 'KeyE': moveUp = true; break;
      case 'ShiftLeft':
      case 'ShiftRight': turbo = true; break;
    }
  });

  document.addEventListener('keyup', (e) => {
    switch (e.code) {
      case 'KeyW': moveForward = false; break;
      case 'KeyS': moveBackward = false; break;
      case 'KeyA': moveLeft = false; break;
      case 'KeyD': moveRight = false; break;
      case 'KeyQ': moveDown = false; break;
      case 'KeyE': moveUp = false; break;
      case 'ShiftLeft':
      case 'ShiftRight': turbo = false; break;
    }
  });

  // ---------- AUDIO: everything synthesized with Web Audio, no files ----------
  let ac = null, master, bus, rev, echoIn, lfoG, whiteBuf, brownBuf, trafficG, windG, windF, rainG;
  let muted = false, musicVol = 1;
  const mtof = m => 440 * Math.pow(2, (m - 69) / 12);

  function startAudio() {
    if (ac) { if (ac.state === 'suspended') ac.resume(); return; }
    ac = new (window.AudioContext || window.webkitAudioContext)();
    const sr = ac.sampleRate;

    const comp = ac.createDynamicsCompressor();
    master = ac.createGain(); master.gain.value = 0.8;
    master.connect(comp); comp.connect(ac.destination);

    // Noise buffers (white for percussion, brown for rumble and wind)
    whiteBuf = ac.createBuffer(1, sr * 2, sr);
    brownBuf = ac.createBuffer(1, sr * 2, sr);
    const wd = whiteBuf.getChannelData(0), bd = brownBuf.getChannelData(0);
    for (let i = 0, last = 0; i < wd.length; i++) {
      const w = Math.random() * 2 - 1;
      wd[i] = w;
      last = (last + 0.02 * w) / 1.02;
      bd[i] = last * 3.5;
    }

    // Big washy reverb from a decaying noise impulse
    const irLen = Math.floor(sr * 3.5);
    const ir = ac.createBuffer(2, irLen, sr);
    for (let c = 0; c < 2; c++) {
      const d = ir.getChannelData(c);
      for (let i = 0; i < irLen; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / irLen, 2.5);
    }
    rev = ac.createConvolver(); rev.buffer = ir;
    const revG = ac.createGain(); revG.gain.value = 0.6;
    rev.connect(revG); revG.connect(master);

    // Music bus with reverb send
    bus = ac.createGain(); bus.gain.value = 0.55 * musicVol;
    bus.connect(master);
    const send = ac.createGain(); send.gain.value = 0.5;
    bus.connect(send); send.connect(rev);

    // Dotted-eighth tape echo
    const dl = ac.createDelay(1); dl.delayTime.value = (60 / 78) * 0.75;
    const fb = ac.createGain(); fb.gain.value = 0.38;
    const dlp = ac.createBiquadFilter(); dlp.type = 'lowpass'; dlp.frequency.value = 2200;
    dl.connect(dlp); dlp.connect(fb); fb.connect(dl); dlp.connect(master); dlp.connect(rev);
    echoIn = ac.createGain(); echoIn.gain.value = 0.35; echoIn.connect(dl);

    // Slow pitch wobble, like a worn cassette
    const lfo = ac.createOscillator(); lfo.frequency.value = 0.6;
    lfoG = ac.createGain(); lfoG.gain.value = 14;
    lfo.connect(lfoG); lfo.start();

    // Instruments
    const pad = (freq, t, dur) => {
      const g = ac.createGain(), f = ac.createBiquadFilter();
      f.type = 'lowpass'; f.frequency.value = 1100; f.Q.value = 0.7;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.05, t + 1.4);
      g.gain.setTargetAtTime(0, t + dur, 0.9);
      for (const det of [-9, 9]) {
        const o = ac.createOscillator();
        o.type = 'sawtooth'; o.frequency.value = freq; o.detune.value = det;
        lfoG.connect(o.detune); o.connect(f);
        o.start(t); o.stop(t + dur + 5);
      }
      f.connect(g); g.connect(bus);
    };

    const keys = (freq, t, vel) => {
      const g = ac.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(vel, t + 0.005);
      g.gain.setTargetAtTime(0, t + 0.02, 0.35);
      const o = ac.createOscillator(); o.type = 'sine'; o.frequency.value = freq;
      lfoG.connect(o.detune);
      const m = ac.createOscillator(); m.frequency.value = freq * 3;
      const mg = ac.createGain();
      mg.gain.setValueAtTime(freq * 1.2, t);
      mg.gain.setTargetAtTime(0, t, 0.15);
      m.connect(mg); mg.connect(o.frequency);
      o.connect(g); g.connect(bus); g.connect(echoIn);
      o.start(t); m.start(t); o.stop(t + 2.5); m.stop(t + 2.5);
    };

    const bass = (freq, t, dur) => {
      const o = ac.createOscillator(); o.type = 'triangle'; o.frequency.value = freq;
      const f = ac.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 320;
      const g = ac.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.28, t + 0.03);
      g.gain.setTargetAtTime(0, t + dur, 0.12);
      o.connect(f); f.connect(g); g.connect(bus);
      o.start(t); o.stop(t + dur + 1);
    };

    const kick = t => {
      const o = ac.createOscillator(); o.type = 'sine';
      o.frequency.setValueAtTime(130, t);
      o.frequency.exponentialRampToValueAtTime(42, t + 0.12);
      const g = ac.createGain();
      g.gain.setValueAtTime(0.5, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.4);
      o.connect(g); g.connect(bus);
      o.start(t); o.stop(t + 0.45);
    };

    const noiseHit = (t, type, freq, peak, decay) => {
      const s = ac.createBufferSource(); s.buffer = whiteBuf;
      const f = ac.createBiquadFilter(); f.type = type; f.frequency.value = freq;
      const g = ac.createGain();
      g.gain.setValueAtTime(peak, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
      s.connect(f); f.connect(g); g.connect(bus);
      s.start(t, Math.random(), decay + 0.05);
    };

    // Sequencer: 78 BPM, 8 eighth-notes per bar, 2 bars per chord
    const eighth = 60 / 78 / 2;
    const chords = [[53, 57, 60, 64, 67], [52, 55, 59, 62, 66], [50, 53, 57, 60, 64], [48, 52, 55, 59, 62]];
    const roots = [41, 40, 38, 36];
    const arp = [0, 2, 4, 3, 1, 3, 2, 4];
    let step = 0, nextT = ac.currentTime + 0.3;

    setInterval(() => {
      while (nextT < ac.currentTime + 0.25) {
        const bar = step % 8, s16 = step % 16, ci = Math.floor(step / 16) % 4, ch = chords[ci];
        if (s16 === 0) for (const n of ch) pad(mtof(n), nextT, eighth * 16);
        if (s16 === 0) bass(mtof(roots[ci]), nextT, eighth * 7);
        if (s16 === 8) bass(mtof(roots[ci]), nextT, eighth * 4);
        if (s16 === 12) bass(mtof(roots[ci] + 7), nextT, eighth * 2);
        if (bar === 0 || bar === 5) kick(nextT);
        if (bar === 2 || bar === 6) noiseHit(nextT, 'bandpass', 1500, 0.25, 0.25);
        noiseHit(nextT, 'highpass', 7000, bar % 2 ? 0.05 : 0.03, 0.05);
        if (Math.random() < 0.65) keys(mtof(ch[arp[bar]] + 12), nextT, 0.05 + Math.random() * 0.04);
        step++;
        nextT += eighth;
      }
    }, 50);

    // City ambience: traffic hum and wind
    const traffic = ac.createBufferSource(); traffic.buffer = brownBuf; traffic.loop = true;
    const tl = ac.createBiquadFilter(); tl.type = 'lowpass'; tl.frequency.value = 380;
    trafficG = ac.createGain(); trafficG.gain.value = 0.25;
    traffic.connect(tl); tl.connect(trafficG); trafficG.connect(master); traffic.start();

    const wind = ac.createBufferSource(); wind.buffer = brownBuf; wind.loop = true; wind.loopStart = 0.5;
    windF = ac.createBiquadFilter(); windF.type = 'bandpass'; windF.frequency.value = 600; windF.Q.value = 0.6;
    windG = ac.createGain(); windG.gain.value = 0.02;
    wind.connect(windF); windF.connect(windG); windG.connect(master); wind.start();

    const rn = ac.createBufferSource(); rn.buffer = whiteBuf; rn.loop = true;
    const rf = ac.createBiquadFilter(); rf.type = 'bandpass'; rf.frequency.value = 4000; rf.Q.value = 0.5;
    rainG = ac.createGain(); rainG.gain.value = 0;
    rn.connect(rf); rf.connect(rainG); rainG.connect(master); rn.start();

    // Ambience follows altitude and flight speed
    setInterval(() => {
      const y = camPos.y, now = ac.currentTime;
      const moving = moveForward || moveBackward || moveLeft || moveRight || moveUp || moveDown;
      const sp = moving ? (turbo ? 1 : 0.45) : 0;
      trafficG.gain.setTargetAtTime(0.03 + 0.28 * Math.exp(-y / 45), now, 0.3);
      windG.gain.setTargetAtTime(0.012 + Math.min(y / 150, 1) * 0.09 + sp * 0.06, now, 0.3);
      windF.frequency.setTargetAtTime(350 + y * 4 + sp * 900, now, 0.4);
      rainG.gain.setTargetAtTime(0.16 * wx[0], now, 0.6);
    }, 100);

    // Random bird chirps
    const chirp = () => {
      const t = ac.currentTime, n = 2 + (Math.random() * 3 | 0), base = 2800 + Math.random() * 1800;
      const pan = ac.createStereoPanner(); pan.pan.value = Math.random() * 2 - 1; pan.connect(master);
      const vol = 0.025 * (0.5 + Math.min(camPos.y / 60, 1));
      for (let i = 0; i < n; i++) {
        const s = t + i * 0.11;
        const o = ac.createOscillator(); o.type = 'sine';
        o.frequency.setValueAtTime(base, s);
        o.frequency.exponentialRampToValueAtTime(base * 1.5, s + 0.06);
        o.frequency.exponentialRampToValueAtTime(base * 1.1, s + 0.09);
        const g = ac.createGain();
        g.gain.setValueAtTime(0.0001, s);
        g.gain.linearRampToValueAtTime(vol, s + 0.01);
        g.gain.exponentialRampToValueAtTime(0.0001, s + 0.1);
        o.connect(g); g.connect(pan); o.start(s); o.stop(s + 0.12);
      }
      setTimeout(chirp, 2500 + Math.random() * 7000);
    };
    setTimeout(chirp, 1500);

    // Occasional airplane flyover
    const flyover = () => {
      const t = ac.currentTime, d = 14;
      const s = ac.createBufferSource(); s.buffer = brownBuf; s.loop = true;
      const f = ac.createBiquadFilter(); f.type = 'lowpass';
      f.frequency.setValueAtTime(500, t); f.frequency.linearRampToValueAtTime(250, t + d);
      const g = ac.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.09, t + d / 2);
      g.gain.linearRampToValueAtTime(0.0001, t + d);
      const pan = ac.createStereoPanner();
      pan.pan.setValueAtTime(-1, t); pan.pan.linearRampToValueAtTime(1, t + d);
      s.connect(f); f.connect(g); g.connect(pan); pan.connect(master);
      s.start(t); s.stop(t + d + 1);
      setTimeout(flyover, 25000 + Math.random() * 30000);
    };
    setTimeout(flyover, 8000);
  }

  // Music volume slider (music only, not city ambience)
  const volSl = document.getElementById('musicVol');
  try { const v = localStorage.getItem('metroMusicVol'); if (v !== null) { volSl.value = v; musicVol = v / 100; } } catch (e) {}
  volSl.addEventListener('input', () => {
    musicVol = volSl.value / 100;
    if (bus) bus.gain.setTargetAtTime(0.55 * musicVol, ac.currentTime, 0.05);
  });
  volSl.addEventListener('change', () => {
    try { localStorage.setItem('metroMusicVol', volSl.value); } catch (e) {}
    volSl.blur();
  });

  // Browsers only allow sound after a user gesture
  document.addEventListener('pointerdown', startAudio);
  document.addEventListener('keydown', (e) => {
    startAudio();
    if (e.code === 'KeyM' && master) {
      muted = !muted;
      master.gain.setTargetAtTime(muted ? 0 : 0.8, ac.currentTime, 0.08);
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (!ac) return;
    if (document.hidden) ac.suspend(); else ac.resume();
  });

  // ---------- WORLD: day/night cycle, random weather, quality chooser ----------
  const DAY_LEN = 240; // seconds per full day
  let tod = 0.1, flash = 0, hudT = 0;
  const sunV = [0, 0, 0];
  const WX = { clear: [0, 0, 0], cloudy: [0, 0.1, 0.8], rain: [0.85, 0.25, 0.9], fog: [0, 0.9, 0.5], storm: [1, 0.3, 1] };
  const WX_NAMES = Object.keys(WX);
  let wxName = 'clear', wxNext = 20;
  const wx = [0, 0, 0]; // rain, fog, overcast (smoothed)
  const hud = document.getElementById('hud');

  function thunder() {
    if (!ac) return;
    setTimeout(() => {
      const t = ac.currentTime, s = ac.createBufferSource();
      s.buffer = brownBuf; s.loop = true;
      const f = ac.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 220;
      const g = ac.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.6, t + 0.15);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 3.5);
      s.connect(f); f.connect(g); g.connect(master);
      s.start(t); s.stop(t + 4);
    }, 400 + Math.random() * 2000);
  }

  function updateWorld(dt) {
    tod = (tod + dt / DAY_LEN) % 1;
    const a = tod * Math.PI * 2;
    const x = Math.cos(a) * 0.85, y = Math.sin(a), z = 0.55, l = Math.hypot(x, y, z);
    sunV[0] = x / l; sunV[1] = y / l; sunV[2] = z / l;

    wxNext -= dt;
    if (wxNext <= 0) {
      let n;
      do { n = WX_NAMES[Math.random() * WX_NAMES.length | 0]; } while (n === wxName);
      wxName = n;
      wxNext = 40 + Math.random() * 60;
    }
    const tg = WX[wxName], k = 1 - Math.exp(-dt * 0.4);
    for (let i = 0; i < 3; i++) wx[i] += (tg[i] - wx[i]) * k;
    if (wxName === 'storm' && wx[0] > 0.5 && Math.random() < dt * 0.2) { flash = 1; thunder(); }
    flash = Math.max(0, flash - dt * 3);

    hudT += dt;
    if (hudT > 0.5) {
      hudT = 0;
      const hr = (6 + tod * 24) % 24, h = Math.floor(hr), m = Math.floor((hr - h) * 60);
      hud.textContent = String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0') + ' \u00b7 ' + wxName;
    }
  }

  document.addEventListener('keydown', (e) => {
    if (e.code === 'KeyT') tod = (tod + 0.25) % 1;
    if (e.code === 'KeyR') wxNext = 0;
  });

  // Quality: [render scale, max raymarch steps]
  const QUAL = { low: [0.5, 60], medium: [0.75, 80], high: [1.0, 100] };
  const qSel = document.getElementById('quality');
  let qMode = 'auto', autoAcc = 0, autoN = 0, autoGood = 0;
  try { qMode = localStorage.getItem('metroQuality') || 'auto'; } catch (e) {}
  if (!QUAL[qMode]) qMode = 'auto';

  function applyQuality() {
    if (QUAL[qMode]) { renderScale = QUAL[qMode][0]; qSteps = QUAL[qMode][1]; }
    resize();
  }
  qSel.value = qMode;
  qSel.addEventListener('change', () => {
    qMode = qSel.value;
    try { localStorage.setItem('metroQuality', qMode); } catch (e) {}
    autoGood = 0;
    applyQuality();
    qSel.blur();
  });
  applyQuality();

  // Auto mode: lower resolution when slow, raise it again after a stable stretch
  function autoTune(dt) {
    if (qMode !== 'auto') return;
    autoAcc += dt; autoN++;
    if (autoAcc < 1.5) return;
    const avg = autoAcc / autoN;
    autoAcc = 0; autoN = 0;
    if (avg > 0.022 && renderScale > 0.4) {
      renderScale = Math.max(0.4, renderScale - 0.1); autoGood = -10; resize();
    } else if (avg < 0.0185 && ++autoGood > 6 && renderScale < 1) {
      renderScale = Math.min(1, renderScale + 0.1); autoGood = 0; resize();
    }
    qSteps = renderScale < 0.7 ? 70 : 100;
  }

  let timeVal = 0.0;
  let lastFrameTime = performance.now();

  function renderLoop(now) {
    const delta = Math.min(0.1, (now - lastFrameTime) / 1000.0);
    lastFrameTime = now;
    timeVal += delta;
    updateWorld(delta);
    autoTune(delta);

    const speed = (turbo ? 65.0 : 22.0) * delta;
    const forwardX = Math.sin(camRot.yaw);
    const forwardZ = Math.cos(camRot.yaw);
    const rightX = Math.cos(camRot.yaw);
    const rightZ = -Math.sin(camRot.yaw);

    if (moveForward)  { camPos.x += forwardX * speed; camPos.z += forwardZ * speed; }
    if (moveBackward) { camPos.x -= forwardX * speed; camPos.z -= forwardZ * speed; }
    if (moveLeft)     { camPos.x -= rightX * speed;   camPos.z -= rightZ * speed; }
    if (moveRight)    { camPos.x += rightX * speed;   camPos.z += rightZ * speed; }
    if (moveUp)   { camPos.y += speed; }
    if (moveDown) { camPos.y -= speed; }
    camPos.y = Math.max(2.5, camPos.y);

    uniformArray[32] = timeVal;
    uniformArray[33] = canvas.width;
    uniformArray[34] = canvas.height;
    uniformArray[35] = camPos.x;
    uniformArray[36] = camPos.y;
    uniformArray[37] = camPos.z;
    uniformArray[38] = camRot.yaw;
    uniformArray[39] = camRot.pitch;
    uniformArray[40] = sunV[0];
    uniformArray[41] = sunV[1];
    uniformArray[42] = sunV[2];
    uniformArray[43] = flash * (0.6 + 0.4 * Math.sin(timeVal * 70.0));
    uniformArray[44] = wx[0];
    uniformArray[45] = wx[1];
    uniformArray[46] = wx[2];
    uniformArray[47] = qSteps;

    device.queue.writeBuffer(uniformBuffer, 0, uniformArray);

    const commandEncoder = device.createCommandEncoder();
    const textureView = context.getCurrentTexture().createView();

    const passEncoder = commandEncoder.beginRenderPass({
      colorAttachments: [{
        view: textureView,
        clearValue: { r: 0.01, g: 0.02, b: 0.05, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store'
      }]
    });

    passEncoder.setPipeline(pipeline);
    passEncoder.setBindGroup(0, bindGroup);
    passEncoder.draw(6, 1, 0, 0);
    passEncoder.end();

    device.queue.submit([commandEncoder.finish()]);
    requestAnimationFrame(renderLoop);
  }

  requestAnimationFrame(renderLoop);
}

startApp().catch(console.error);
</script>
</body>
</html>
