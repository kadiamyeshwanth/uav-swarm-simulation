#!/usr/bin/env python3
"""Generates simulation/templates/simulation.html - fully standalone UAV Swarm SAR simulation."""
import os

OUT = os.path.join(os.path.dirname(__file__), 'templates', 'simulation.html')

CSS = '''
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#070c18;--bg2:#0d1527;--bg3:#111d35;--bg4:#0f1a2e;
  --border:rgba(0,212,255,.13);--glow:rgba(0,212,255,.35);
  --cyan:#00d4ff;--teal:#00ffcc;--green:#00e676;
  --red:#ff3d5a;--yellow:#ffd740;--orange:#ff9100;
  --tp:#e8f4ff;--ts:#7a9cc5;--tr:.25s cubic-bezier(.4,0,.2,1);
}
html,body{height:100%;background:var(--bg);color:var(--tp);font-family:Inter,sans-serif;font-size:13px;overflow:hidden}
::-webkit-scrollbar{width:4px}::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--glow);border-radius:2px}
header{display:flex;align-items:center;justify-content:space-between;padding:0 18px;height:52px;
  background:linear-gradient(90deg,#070c18,#0d1a30,#070c18);
  border-bottom:1px solid var(--border);position:sticky;top:0;z-index:100;
  box-shadow:0 2px 24px rgba(0,0,0,.6);gap:10px;flex-wrap:wrap}
.logo{display:flex;align-items:center;gap:10px;flex-shrink:0}
.logo-icon{width:30px;height:30px;animation:dspin 6s linear infinite}
@keyframes dspin{0%,100%{transform:rotate(0)}50%{transform:rotate(8deg)}}
.logo-text{font-family:Rajdhani,sans-serif;font-size:1.1rem;font-weight:700;letter-spacing:2px;color:var(--cyan)}
.logo-sub{font-family:'Share Tech Mono',monospace;font-size:.54rem;color:var(--ts);letter-spacing:1.5px}
.hstats{display:flex;gap:14px}
.hstat-val{font-family:'Share Tech Mono',monospace;font-size:.92rem;color:var(--teal);text-align:center}
.hstat-lbl{font-size:.5rem;text-transform:uppercase;letter-spacing:1px;color:var(--ts);text-align:center}
.hctrl{display:flex;gap:6px;align-items:center;flex-shrink:0}
.btn{padding:5px 12px;border:1px solid var(--glow);border-radius:6px;background:var(--bg3);color:var(--tp);
  font-family:Rajdhani,sans-serif;font-size:.76rem;font-weight:600;letter-spacing:1px;cursor:pointer;transition:var(--tr)}
.btn:hover{background:rgba(0,212,255,.1);border-color:var(--cyan);color:var(--cyan)}
.btn-go{background:rgba(0,230,118,.1);border-color:var(--green);color:var(--green)}.btn-go:hover{background:rgba(0,230,118,.2)}
.btn-stp{background:rgba(255,61,90,.1);border-color:var(--red);color:var(--red)}.btn-stp:hover{background:rgba(255,61,90,.2)}
.btn-rst{background:rgba(0,212,255,.08);border-color:var(--cyan);color:var(--cyan)}
select.spd{padding:4px 7px;background:var(--bg3);border:1px solid var(--border);border-radius:5px;color:var(--tp);font-family:'Share Tech Mono',monospace;font-size:.66rem}
.conn{display:flex;align-items:center;gap:6px;padding:3px 9px;border-radius:20px;border:1px solid var(--glow);font-family:'Share Tech Mono',monospace;font-size:.6rem;background:var(--bg3)}
.cdot{width:7px;height:7px;border-radius:50%;background:var(--green);animation:pdot 2s infinite}
@keyframes pdot{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(.8)}}
.layout{display:grid;grid-template-columns:272px 1fr 282px;height:calc(100vh - 52px);gap:8px;padding:8px;overflow:hidden}
.col-l,.col-r{overflow-y:auto;overflow-x:hidden;display:flex;flex-direction:column;gap:7px}
.col-c{display:flex;flex-direction:column;gap:7px;min-width:0;overflow:hidden}
.panel{background:var(--bg2);border:1px solid var(--border);border-radius:10px;overflow:hidden}
.phdr{padding:7px 12px;display:flex;align-items:center;gap:7px;
  background:linear-gradient(90deg,rgba(0,212,255,.08),transparent);border-bottom:1px solid var(--border)}
.phdr-ic{font-size:.8rem}
.phdr-t{font-family:Rajdhani,sans-serif;font-size:.72rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:var(--cyan)}
.pbody{padding:9px}
.dc{background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:9px 11px;
  position:relative;border-left:3px solid var(--cyan);margin-bottom:6px;transition:var(--tr)}
.dc.sp{border-left-color:var(--cyan)}
.dc.sa{border-left-color:var(--yellow);box-shadow:0 0 8px rgba(255,215,64,.2)}
.dc.sv{border-left-color:var(--red);animation:cpulse .6s infinite alternate}
.dc.sh{border-left-color:var(--ts)}
@keyframes cpulse{from{box-shadow:0 0 8px rgba(255,61,90,.3)}to{box-shadow:0 0 22px rgba(255,61,90,.7)}}
.dch{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.dcid{font-family:Rajdhani,sans-serif;font-weight:700;font-size:.86rem;letter-spacing:1.5px;color:var(--cyan)}
.badge{font-family:'Share Tech Mono',monospace;font-size:.53rem;padding:2px 6px;border-radius:3px;letter-spacing:.8px;text-transform:uppercase}
.bp{background:rgba(0,212,255,.1);color:var(--cyan);border:1px solid rgba(0,212,255,.25)}
.ba{background:rgba(255,215,64,.1);color:var(--yellow);border:1px solid rgba(255,215,64,.25)}
.bv{background:rgba(255,61,90,.12);color:var(--red);border:1px solid rgba(255,61,90,.3);animation:bfl .6s infinite}
.bh{background:rgba(122,156,197,.08);color:var(--ts);border:1px solid rgba(122,156,197,.2)}
.bc{background:rgba(0,230,118,.12);color:var(--green);border:1px solid rgba(0,230,118,.3)}
@keyframes bfl{0%,100%{opacity:1}50%{opacity:.3}}
.dcg{display:grid;grid-template-columns:1fr 1fr;gap:3px;margin-bottom:5px}
.dclbl{font-size:.51rem;text-transform:uppercase;letter-spacing:.7px;color:var(--ts)}
.dcval{font-family:'Share Tech Mono',monospace;font-size:.67rem;color:var(--tp)}
.btrack{height:3px;background:rgba(255,255,255,.06);border-radius:2px;overflow:hidden;margin-top:4px}
.bfill{height:100%;border-radius:2px;transition:width .5s ease,background .4s}
.astage{display:flex;align-items:center;gap:8px;padding:4px 0}
.aic{font-size:.85rem;min-width:19px;text-align:center}
.an{font-size:.51rem;text-transform:uppercase;letter-spacing:.9px;color:var(--ts)}
.av{font-family:'Share Tech Mono',monospace;font-size:.68rem;color:var(--tp)}
.str{height:4px;background:rgba(255,255,255,.06);border-radius:2px;overflow:hidden;margin-top:3px}
.sf{height:100%;background:linear-gradient(90deg,var(--teal),var(--cyan));border-radius:2px;transition:width .5s}
.vadrow{display:flex;align-items:center;gap:8px;padding:5px 9px;border-radius:6px;border:1px solid var(--border);background:var(--bg4);margin-top:5px}
.vd{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.vt{font-family:'Share Tech Mono',monospace;font-size:.64rem}
.vac{background:var(--green);box-shadow:0 0 8px var(--green);animation:pdot 1s infinite}
.vid{background:var(--ts)}
.dvd{height:1px;background:var(--border);margin:3px 0}
.sgrid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.sblock{background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:7px;text-align:center}
.sv2{font-family:'Share Tech Mono',monospace;font-size:1.1rem;color:var(--teal)}
.slbl{font-size:.51rem;text-transform:uppercase;letter-spacing:.7px;color:var(--ts);margin-top:2px}
.map-panel{background:var(--bg2);border:1px solid var(--border);border-radius:10px;display:flex;flex-direction:column;flex:1;min-height:0;overflow:hidden}
.mhdr{display:flex;justify-content:space-between;align-items:center;padding:7px 12px;border-bottom:1px solid var(--border);flex-shrink:0}
.mtit{font-family:Rajdhani,sans-serif;font-size:.72rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:var(--cyan)}
.mleg{display:flex;gap:9px;flex-wrap:wrap}
.li{display:flex;align-items:center;gap:4px;font-size:.54rem;color:var(--ts)}
.ld{width:6px;height:6px;border-radius:50%}
#sim-canvas{flex:1;width:100%;display:block;cursor:crosshair}
.cr{display:grid;grid-template-columns:1fr 1fr 1fr;gap:7px;flex-shrink:0;height:128px}
.cc{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:7px 10px;display:flex;flex-direction:column;overflow:hidden}
.ct{font-family:Rajdhani,sans-serif;font-size:.6rem;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:var(--ts);margin-bottom:4px;flex-shrink:0}
.cw{flex:1;position:relative;min-height:0}
.si{border-radius:7px;padding:7px 10px;border:1px solid var(--border);background:var(--bg4);margin-bottom:5px;transition:var(--tr)}
.si.a1{border-color:rgba(0,212,255,.5);background:rgba(0,212,255,.06);box-shadow:0 0 12px rgba(0,212,255,.15)}
.si.a2{border-color:rgba(255,215,64,.5);background:rgba(255,215,64,.06);box-shadow:0 0 12px rgba(255,215,64,.15)}
.si.a4{border-color:rgba(255,61,90,.5);background:rgba(255,61,90,.06);box-shadow:0 0 12px rgba(255,61,90,.2)}
.si.a5{border-color:rgba(0,230,118,.5);background:rgba(0,230,118,.06);box-shadow:0 0 15px rgba(0,230,118,.2)}
.sni{font-family:'Share Tech Mono',monospace;font-size:.56rem;color:var(--ts);margin-bottom:2px}
.snm{font-family:Rajdhani,sans-serif;font-weight:700;font-size:.78rem;letter-spacing:1px;color:var(--tp)}
.scd{font-size:.56rem;color:var(--ts);margin-top:2px;line-height:1.4}
.sar{text-align:center;color:var(--glow);font-size:.62rem;margin:0 0 2px}
.le{background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:7px 9px;margin-bottom:5px;transition:var(--tr)}
.le:hover{border-color:var(--glow)}.le.lr{border-color:rgba(0,230,118,.3);background:rgba(0,230,118,.04);animation:lfl 2s ease-out}
.le.la{border-color:rgba(255,215,64,.2);background:rgba(255,215,64,.03)}
@keyframes lfl{0%{box-shadow:0 0 20px rgba(0,230,118,.5)}100%{box-shadow:none}}
.lt{font-family:'Share Tech Mono',monospace;font-size:.51rem;color:var(--ts);margin-bottom:2px}
.ldr{font-family:Rajdhani,sans-serif;font-size:.68rem;font-weight:700;color:var(--cyan)}
.lm{font-size:.6rem;color:var(--tp);margin-top:2px;line-height:1.4}
.ltgs{display:flex;gap:5px;margin-top:3px;flex-wrap:wrap}
.ltag{font-family:'Share Tech Mono',monospace;font-size:.51rem;padding:1px 5px;border-radius:3px}
.tg{background:rgba(0,212,255,.1);color:var(--cyan)}.ty{background:rgba(0,230,118,.1);color:var(--green)}
.ts2{background:rgba(0,255,204,.1);color:var(--teal)}.td{background:rgba(255,215,64,.1);color:var(--yellow)}
#ao{position:fixed;top:64px;right:14px;z-index:999;display:flex;flex-direction:column;gap:8px;pointer-events:none}
.toast{background:linear-gradient(135deg,#0a2218,#0e2e20);border:1px solid var(--green);border-radius:10px;
  padding:12px 15px;min-width:250px;box-shadow:0 0 30px rgba(0,230,118,.3);animation:slin .4s cubic-bezier(.2,.8,.3,1) forwards}
@keyframes slin{from{transform:translateX(120%);opacity:0}to{transform:none;opacity:1}}
.tt{font-family:Rajdhani,sans-serif;font-weight:700;font-size:.9rem;color:var(--green)}
.tb{font-family:'Share Tech Mono',monospace;font-size:.58rem;color:var(--tp);margin-top:3px;line-height:1.6}
.nm{color:var(--ts);font-family:'Share Tech Mono',monospace;font-size:.61rem;text-align:center;padding:12px;letter-spacing:1px}
.wp{animation:wpp .8s infinite alternate}@keyframes wpp{from{opacity:.4}to{opacity:1}}
'''

BODY = '''<header>
  <div class="logo">
    <svg class="logo-icon" viewBox="0 0 32 32" fill="none">
      <circle cx="16" cy="16" r="4" fill="#00d4ff"/>
      <line x1="16" y1="12" x2="16" y2="4" stroke="#00d4ff" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="16" y1="20" x2="16" y2="28" stroke="#00d4ff" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="12" y1="16" x2="4" y2="16" stroke="#00d4ff" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="20" y1="16" x2="28" y2="16" stroke="#00d4ff" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="16" cy="4" r="3" fill="none" stroke="#00ffcc" stroke-width="1.5"/>
      <circle cx="16" cy="28" r="3" fill="none" stroke="#00ffcc" stroke-width="1.5"/>
      <circle cx="4" cy="16" r="3" fill="none" stroke="#00ffcc" stroke-width="1.5"/>
      <circle cx="28" cy="16" r="3" fill="none" stroke="#00ffcc" stroke-width="1.5"/>
    </svg>
    <div><div class="logo-text">UAV SWARM SAR</div>
    <div class="logo-sub">GNN-PPO &#xB7; AUDIO-VISUAL &#xB7; DISASTER RESCUE</div></div>
  </div>
  <div class="hstats">
    <div><div class="hstat-val" id="h-ep">1</div><div class="hstat-lbl">Episode</div></div>
    <div><div class="hstat-val" id="h-st">0/500</div><div class="hstat-lbl">Step</div></div>
    <div><div class="hstat-val" id="h-cov">0%</div><div class="hstat-lbl">Coverage</div></div>
    <div><div class="hstat-val" id="h-res">0</div><div class="hstat-lbl">Rescues</div></div>
  </div>
  <div class="hctrl">
    <button class="btn btn-go" id="btn-start" onclick="startSim()">&#9654; START</button>
    <button class="btn btn-stp" id="btn-pause" onclick="pauseSim()">&#9646;&#9646; PAUSE</button>
    <button class="btn btn-rst" onclick="resetSim()">&#8635; RESET</button>
    <select class="spd" id="spd" onchange="speedMult=+this.value">
      <option value="0.5">0.5&#xD7;</option>
      <option value="1" selected>1&#xD7;</option>
      <option value="2">2&#xD7;</option>
      <option value="5">5&#xD7;</option>
    </select>
    <div class="conn"><div class="cdot"></div><span id="conn-t">LIVE</span></div>
  </div>
</header>
<div class="layout">
  <!-- LEFT -->
  <div class="col-l">
    <div class="panel">
      <div class="phdr"><span class="phdr-ic">&#128760;</span><span class="phdr-t">Swarm Status</span></div>
      <div class="pbody" id="drone-cards"><div class="nm wp">Initialising swarm&#8230;</div></div>
    </div>
    <div class="panel">
      <div class="phdr"><span class="phdr-ic">&#127897;&#65039;</span><span class="phdr-t">Audio Pipeline</span></div>
      <div class="pbody">
        <div class="astage">
          <span class="aic">&#128263;</span>
          <div style="flex:1">
            <div class="an">GHDSS Noise Suppression</div>
            <div class="av" id="a-ghdss">&#8212; dB</div>
            <div class="str"><div class="sf" id="a-gbar" style="width:0%"></div></div>
          </div>
        </div>
        <div class="dvd"></div>
        <div class="astage">
          <span class="aic">&#128225;</span>
          <div style="flex:1">
            <div class="an">MUSIC DoA Estimation</div>
            <div class="av" id="a-doa">&#8212;&#176;</div>
            <div class="av" style="font-size:.62rem;color:var(--ts)" id="a-snr">SNR: &#8212; dB</div>
            <div class="str"><div class="sf" id="a-sbar" style="width:0%"></div></div>
          </div>
          <canvas id="compass" width="58" height="58" style="width:58px;height:58px;flex-shrink:0"></canvas>
        </div>
        <div class="dvd"></div>
        <div class="vadrow" id="vad-row">
          <div class="vd vid" id="vad-dot"></div>
          <span class="vt" id="vad-txt">VAD: INACTIVE</span>
          <span style="margin-left:auto;font-family:'Share Tech Mono',monospace;font-size:.6rem;color:var(--ts)" id="vad-c">0.000</span>
        </div>
      </div>
    </div>
    <div class="panel">
      <div class="phdr"><span class="phdr-ic">&#128202;</span><span class="phdr-t">Mission Stats</span></div>
      <div class="pbody">
        <div class="sgrid">
          <div class="sblock"><div class="sv2" id="s-res">0</div><div class="slbl">Rescues</div></div>
          <div class="sblock"><div class="sv2" id="s-yolo">&#8212;</div><div class="slbl">YOLO Conf</div></div>
          <div class="sblock"><div class="sv2" id="s-snr">&#8212;</div><div class="slbl">Avg SNR</div></div>
          <div class="sblock"><div class="sv2" id="s-cov2">0%</div><div class="slbl">Coverage</div></div>
        </div>
      </div>
    </div>
  </div>
  <!-- CENTER -->
  <div class="col-c">
    <div class="map-panel">
      <div class="mhdr">
        <span class="mtit">&#128506;&#65039; Tactical Swarm Map &#8212; 100&#xD7;100 m</span>
        <div class="mleg">
          <div class="li"><div class="ld" style="background:#00d4ff"></div>Patrol</div>
          <div class="li"><div class="ld" style="background:#ffd740"></div>Audio Lock</div>
          <div class="li"><div class="ld" style="background:#ff3d5a"></div>Visual Confirm</div>
          <div class="li"><div class="ld" style="background:#ff3d5a;box-shadow:0 0 5px #ff3d5a"></div>Survivor</div>
          <div class="li"><div class="ld" style="background:rgba(0,212,255,.3)"></div>GNN Link</div>
        </div>
      </div>
      <canvas id="sim-canvas"></canvas>
    </div>
    <div class="cr">
      <div class="cc"><div class="ct">&#128200; Episode Reward</div><div class="cw"><canvas id="ch-rew"></canvas></div></div>
      <div class="cc"><div class="ct">&#128507; Map Coverage %</div><div class="cw"><canvas id="ch-cov"></canvas></div></div>
      <div class="cc"><div class="ct">&#128680; Cumulative Rescues</div><div class="cw"><canvas id="ch-rsc"></canvas></div></div>
    </div>
  </div>
  <!-- RIGHT -->
  <div class="col-r">
    <div class="panel">
      <div class="phdr"><span class="phdr-ic">&#9881;&#65039;</span><span class="phdr-t">Mission Pipeline</span></div>
      <div class="pbody" id="stages">
        <div class="si a1" id="st1">
          <div class="sni">STAGE 1</div>
          <div class="snm">Energy-Efficient Patrol</div>
          <div class="scd">GNN-PPO navigation &#183; area coverage &#183; microphone array always active</div>
        </div>
        <div class="sar">&#9660;</div>
        <div class="si" id="st2">
          <div class="sni">STAGE 2</div>
          <div class="snm">Audio Event Trigger</div>
          <div class="scd">GHDSS noise suppression &#183; MUSIC DoA estimation &#183; VAD flag raised</div>
        </div>
        <div class="sar">&#9660;</div>
        <div class="si" id="st3">
          <div class="sni">STAGE 3</div>
          <div class="snm">Trajectory Re-Planning</div>
          <div class="scd">GNN reroutes drone toward DoA &#183; battery-aware delegation &#183; obstacle avoidance</div>
        </div>
        <div class="sar">&#9660;</div>
        <div class="si" id="st4">
          <div class="sni">STAGE 4</div>
          <div class="snm">Visual Verification</div>
          <div class="scd">YOLOv3 gimbal scan &#183; confidence target 93.3% &#183; audio+visual fusion</div>
        </div>
        <div class="sar">&#9660;</div>
        <div class="si" id="st5">
          <div class="sni">STAGE 5</div>
          <div class="snm">Authorised Alert</div>
          <div class="scd">GPS locked &#183; rescue package transmitted &#183; swarm notified via GNN</div>
        </div>
      </div>
    </div>
    <div class="panel" style="flex:1;display:flex;flex-direction:column;min-height:0">
      <div class="phdr"><span class="phdr-ic">&#128680;</span><span class="phdr-t">Mission Log</span></div>
      <div class="pbody" style="overflow-y:auto;flex:1;min-height:0" id="log">
        <div class="nm wp">Awaiting mission events&#8230;</div>
      </div>
    </div>
  </div>
</div>
<div id="ao"></div>'''

JS = r'''
// ===== SIMULATION ENGINE =====
const EPISODE_STEPS=500,AUDIO_RANGE=35,VISUAL_RANGE=10,CONFIRM_RANGE=4,COMM_RANGE=42,MAX_TRAIL=40;
const DCOL={PATROL:'#00d4ff',AUDIO_LOCK:'#ffd740',VISUAL_CONFIRM:'#ff3d5a',HOVERING:'#7a9cc5',CONFIRMED:'#00e676'};

let paused=true, speedMult=1, episode=1, step=0, totalRescues=0;
let coveragePct=0, avgYolo=0, avgSnrSum=0, snrCount=0;
let lastTime=null;

const survivor={x:0,y:0};
function newSurvivor(){survivor.x=(Math.random()-.5)*78;survivor.y=(Math.random()-.5)*78;}

class Drone{
  constructor(id,x,y){
    this.id=id;this.x=x;this.y=y;this.vx=0;this.vy=0;
    this.battery=100;this.state='PATROL';this.doaDeg=0;this.dist=999;
    this.trail=[];this.delegated=false;this.yoloConf=0;
    this.snrDb=-20;this.ghdssDb=12;this.vad=false;this.rescues=0;
    this.ptx=(Math.random()-.5)*78;this.pty=(Math.random()-.5)*78;this.ptTimer=0;
  }
  tick(dt){
    const dx=survivor.x-this.x,dy=survivor.y-this.y;
    this.dist=Math.hypot(dx,dy);
    this.doaDeg=Math.atan2(dy,dx)*180/Math.PI;
    const drain=this.delegated?0.006:0.022;
    this.battery=Math.max(0,this.battery-drain*dt*60);
    if(this.battery<18&&!this.delegated){this.delegated=true;this.state='HOVERING';}
    if(this.delegated){
      this.vx+=(-this.x*.015-this.vx)*.08;this.vy+=(-this.y*.015-this.vy)*.08;
    } else if(this.dist<CONFIRM_RANGE&&this.yoloConf>0.84&&this.vad){
      // STAGE 5: RESCUE
      this.rescues++;totalRescues++;
      avgYolo=(avgYolo*(totalRescues-1)+this.yoloConf)/totalRescues;
      addLog(this.id,'rescue',this.x,this.y,this.yoloConf,this.snrDb,this.doaDeg);
      showToast(this.id,this.x,this.y,this.yoloConf);
      addChartPoint();
      newSurvivor();this.state='PATROL';this.yoloConf=0;this.vad=false;
    } else if(this.dist<VISUAL_RANGE){
      // STAGE 4
      this.state='VISUAL_CONFIRM';
      this.yoloConf=Math.min(.933,this.yoloConf+.012*dt*60);
      this.snrDb=Math.min(25,this.snrDb+.5);this.ghdssDb=12+Math.random()*2;this.vad=true;
      const sp=Math.max(.1,this.dist);
      this.vx+=(dx/sp*4-this.vx)*.3;this.vy+=(dy/sp*4-this.vy)*.3;
    } else if(this.dist<AUDIO_RANGE){
      // STAGES 2-3
      this.state='AUDIO_LOCK';
      this.snrDb=Math.min(25,22-this.dist*.45+(Math.random()-.5)*2);
      this.ghdssDb=12+Math.random()*2.5;this.vad=this.dist<28&&Math.random()>.25;
      if(this.snrDb>0)snrCount++;avgSnrSum+=Math.max(0,this.snrDb);
      const sp=Math.max(.1,this.dist);
      this.vx+=(dx/sp*5-this.vx)*.22;this.vy+=(dy/sp*5-this.vy)*.22;
    } else {
      // STAGE 1: PATROL
      if(this.state!=='PATROL'){this.state='PATROL';this.yoloConf=0;this.vad=false;this.snrDb=-20+Math.random()*5;}
      this.ptTimer-=dt;
      const pdx=this.ptx-this.x,pdy=this.pty-this.y,pd=Math.hypot(pdx,pdy);
      if(pd<5||this.ptTimer<=0){
        this.ptx=(Math.random()-.5)*78;this.pty=(Math.random()-.5)*78;this.ptTimer=3+Math.random()*5;
      }
      if(pd>.1){this.vx+=(pdx/pd*5-this.vx)*.12;this.vy+=(pdy/pd*5-this.vy)*.12;}
      this.vx+=(Math.random()-.5)*.4;this.vy+=(Math.random()-.5)*.4;
    }
    const spd=Math.hypot(this.vx,this.vy);if(spd>8){this.vx=this.vx/spd*8;this.vy=this.vy/spd*8;}
    this.x=Math.max(-49,Math.min(49,this.x+this.vx*dt));
    this.y=Math.max(-49,Math.min(49,this.y+this.vy*dt));
    this.trail.push({x:this.x,y:this.y});
    if(this.trail.length>MAX_TRAIL)this.trail.shift();
  }
}

const SPAWN=[[-22,-22],[22,-22],[-22,22],[22,22],[0,28]];
let drones=SPAWN.map((p,i)=>new Drone(`Drone${i+1}`,p[0],p[1]));
newSurvivor();

// ===== CANVAS RENDERING =====
const canvas=document.getElementById('sim-canvas');
const ctx=canvas.getContext('2d');

function wc(wx,wy){
  return{x:(wx+50)/100*canvas.width,y:(50-wy)/100*canvas.height};
}

function drawFrame(){
  const cont=canvas.parentElement;
  if(canvas.width!==cont.clientWidth)canvas.width=cont.clientWidth;
  if(canvas.height!==cont.clientHeight)canvas.height=cont.clientHeight;
  const W=canvas.width,H=canvas.height;
  ctx.fillStyle='rgba(7,12,24,.97)';ctx.fillRect(0,0,W,H);
  // Grid
  ctx.strokeStyle='rgba(0,212,255,.05)';ctx.lineWidth=1;
  for(let i=-50;i<=50;i+=10){
    const a=wc(i,-50),b=wc(i,50),c=wc(-50,i),d=wc(50,i);
    ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
    ctx.beginPath();ctx.moveTo(c.x,c.y);ctx.lineTo(d.x,d.y);ctx.stroke();
  }
  // Coord labels
  ctx.fillStyle='rgba(0,212,255,.18)';ctx.font='8px Share Tech Mono';ctx.textAlign='center';
  for(let i=-40;i<=40;i+=20){
    const p=wc(i,-50);ctx.fillText(i,p.x,p.y+13);
    const q=wc(-50,i);ctx.textAlign='right';ctx.fillText(i,q.x-3,q.y+4);ctx.textAlign='center';
  }
  // GNN edges
  for(let i=0;i<drones.length;i++)for(let j=i+1;j<drones.length;j++){
    const d1=drones[i],d2=drones[j],dist=Math.hypot(d1.x-d2.x,d1.y-d2.y);
    if(dist<COMM_RANGE){
      const sig=1-dist/COMM_RANGE,p1=wc(d1.x,d1.y),p2=wc(d2.x,d2.y);
      const grad=ctx.createLinearGradient(p1.x,p1.y,p2.x,p2.y);
      grad.addColorStop(0,`rgba(0,212,255,${.12*sig})`);
      grad.addColorStop(.5,`rgba(0,255,204,${.32*sig})`);
      grad.addColorStop(1,`rgba(0,212,255,${.12*sig})`);
      ctx.setLineDash([4,4]);ctx.strokeStyle=grad;ctx.lineWidth=Math.max(.5,sig*2);
      ctx.beginPath();ctx.moveTo(p1.x,p1.y);ctx.lineTo(p2.x,p2.y);ctx.stroke();ctx.setLineDash([]);
    }
  }
  // Trails
  drones.forEach(d=>{
    if(d.trail.length<2)return;
    const col=DCOL[d.state]||DCOL.PATROL;
    ctx.setLineDash([2,3]);ctx.lineWidth=1;
    for(let k=1;k<d.trail.length;k++){
      const a=Math.floor(k/d.trail.length*50).toString(16).padStart(2,'0');
      ctx.strokeStyle=col+a;
      const p1=wc(d.trail[k-1].x,d.trail[k-1].y),p2=wc(d.trail[k].x,d.trail[k].y);
      ctx.beginPath();ctx.moveTo(p1.x,p1.y);ctx.lineTo(p2.x,p2.y);ctx.stroke();
    }
    ctx.setLineDash([]);
  });
  // DoA lines
  drones.forEach(d=>{
    if(d.state==='AUDIO_LOCK'&&!d.delegated){
      const dp=wc(d.x,d.y),ang=(d.doaDeg-90)*Math.PI/180,len=38;
      ctx.strokeStyle='rgba(255,215,64,.5)';ctx.lineWidth=1;ctx.setLineDash([3,4]);
      ctx.beginPath();ctx.moveTo(dp.x,dp.y);
      ctx.lineTo(dp.x+len*Math.cos(ang),dp.y+len*Math.sin(ang));ctx.stroke();ctx.setLineDash([]);
    }
  });
  // Survivor
  const sp=wc(survivor.x,survivor.y),pr=5+3*Math.sin(Date.now()/380);
  ctx.beginPath();ctx.arc(sp.x,sp.y,pr,0,Math.PI*2);
  ctx.strokeStyle='rgba(255,61,90,.4)';ctx.lineWidth=1.5;ctx.stroke();
  ctx.beginPath();ctx.arc(sp.x,sp.y,5,0,Math.PI*2);ctx.fillStyle='#ff3d5a';ctx.fill();
  ctx.font='9px Share Tech Mono';ctx.fillStyle='#ff3d5a';ctx.textAlign='left';
  ctx.fillText('SURVIVOR',sp.x+8,sp.y-6);
  // Drones
  drones.forEach((d)=>{
    const dp=wc(d.x,d.y),col=DCOL[d.state]||DCOL.PATROL;
    const glow=ctx.createRadialGradient(dp.x,dp.y,0,dp.x,dp.y,14);
    glow.addColorStop(0,col+'28');glow.addColorStop(1,'transparent');
    ctx.fillStyle=glow;ctx.beginPath();ctx.arc(dp.x,dp.y,14,0,Math.PI*2);ctx.fill();
    [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([ax,ay])=>{
      ctx.beginPath();ctx.moveTo(dp.x,dp.y);ctx.lineTo(dp.x+ax*8,dp.y+ay*8);
      ctx.strokeStyle=col;ctx.lineWidth=1.5;ctx.stroke();
      ctx.beginPath();ctx.arc(dp.x+ax*8,dp.y+ay*8,2.8,0,Math.PI*2);
      ctx.strokeStyle=col+'99';ctx.lineWidth=1;ctx.stroke();
    });
    ctx.beginPath();ctx.arc(dp.x,dp.y,4,0,Math.PI*2);ctx.fillStyle=col;ctx.fill();
    ctx.font='bold 8px Share Tech Mono';ctx.fillStyle=col+'cc';ctx.textAlign='left';
    ctx.fillText(d.id,dp.x+11,dp.y-5);
    const bc=d.battery>50?'#00e676':d.battery>20?'#ffd740':'#ff3d5a';
    ctx.fillStyle=bc;ctx.font='7px Share Tech Mono';
    ctx.fillText(d.battery.toFixed(0)+'%',dp.x+11,dp.y+6);
    if(d.state==='VISUAL_CONFIRM'){
      ctx.beginPath();ctx.arc(dp.x,dp.y,16,-Math.PI/2,-Math.PI/2+Math.PI*2*d.yoloConf);
      ctx.strokeStyle='#00e676';ctx.lineWidth=2;ctx.stroke();
    }
  });
  // Scale bar
  const sw=W*.1,sx2=12,sy2=H-13;
  ctx.beginPath();ctx.moveTo(sx2,sy2);ctx.lineTo(sx2+sw,sy2);
  ctx.strokeStyle='rgba(0,212,255,.4)';ctx.lineWidth=1.5;ctx.stroke();
  ctx.font='8px Share Tech Mono';ctx.fillStyle='rgba(0,212,255,.5)';ctx.textAlign='left';
  ctx.fillText('10 m',sx2+sw+4,sy2+3);
  // Stage HUD
  const sts=drones.filter(d=>!d.delegated).map(d=>d.state);
  const hv=sts.includes('VISUAL_CONFIRM'),ha=sts.includes('AUDIO_LOCK');
  const hud=hv?{n:'4',l:'VISUAL VERIFY',c:'#ff3d5a'}:ha?{n:'2-3',l:'AUDIO LOCK + REROUTE',c:'#ffd740'}:{n:'1',l:'PATROL',c:'#00d4ff'};
  ctx.font='bold 10px Share Tech Mono';ctx.fillStyle=hud.c+'cc';ctx.textAlign='left';
  ctx.fillText('STAGE '+hud.n+': '+hud.l,12,18);
}

// ===== UI UPDATES =====
function updateDroneCards(){
  const c=document.getElementById('drone-cards');c.innerHTML='';
  drones.forEach(d=>{
    const bc=d.battery>50?'#00e676':d.battery>20?'#ffd740':'#ff3d5a';
    const sl=d.delegated?'HOVERING':d.state.replace('_',' ');
    const sc=d.delegated?'bh':({PATROL:'bp',AUDIO_LOCK:'ba',VISUAL_CONFIRM:'bv',CONFIRMED:'bc'})[d.state]||'bp';
    const sc2=d.delegated?'sh':({PATROL:'sp',AUDIO_LOCK:'sa',VISUAL_CONFIRM:'sv'})[d.state]||'sp';
    const el=document.createElement('div');el.className=`dc ${sc2}`;
    el.innerHTML=`<div class="dch"><span class="dcid">&#9992; ${d.id}</span>
      <span class="badge ${sc}">${sl}</span></div>
      <div class="dcg">
        <div><div class="dclbl">Position</div><div class="dcval">(${d.x.toFixed(1)},${d.y.toFixed(1)})</div></div>
        <div><div class="dclbl">Dist&#8594;Surv</div><div class="dcval">${d.dist.toFixed(1)} m</div></div>
        <div><div class="dclbl">DoA Angle</div><div class="dcval">${d.doaDeg.toFixed(1)}&#176;</div></div>
        <div><div class="dclbl">Battery</div><div class="dcval" style="color:${bc}">${d.battery.toFixed(1)}%</div></div>
      </div>
      <div class="btrack"><div class="bfill" style="width:${Math.max(0,d.battery).toFixed(1)}%;background:${bc}"></div></div>
      ${d.state==='VISUAL_CONFIRM'?`<div style="margin-top:4px;font-family:'Share Tech Mono',monospace;font-size:.58rem;color:#00e676">YOLOv3: ${(d.yoloConf*100).toFixed(1)}%</div>`:''}`;
    c.appendChild(el);
  });
}

function updateAudio(){
  const act=drones.filter(d=>!d.delegated&&d.state!=='PATROL').sort((a,b)=>a.dist-b.dist)[0];
  if(!act){
    document.getElementById('a-ghdss').textContent='&#8212; dB';
    document.getElementById('a-gbar').style.width='0%';
    document.getElementById('a-doa').textContent='&#8212;&#176;';
    document.getElementById('a-snr').textContent='SNR: &#8212; dB';
    document.getElementById('a-sbar').style.width='0%';
    document.getElementById('vad-dot').className='vd vid';
    document.getElementById('vad-txt').textContent='VAD: INACTIVE';
    document.getElementById('vad-txt').style.color='var(--ts)';
    document.getElementById('vad-c').textContent='0.000';
    drawCompass(0,false);return;
  }
  const g=act.ghdssDb,doa=act.doaDeg,snr=act.snrDb,v=act.vad,conf=Math.max(0,Math.min(1,(snr+10)/30));
  document.getElementById('a-ghdss').textContent=`${g.toFixed(1)} dB suppression`;
  document.getElementById('a-gbar').style.width=`${Math.min(100,g/20*100).toFixed(0)}%`;
  document.getElementById('a-doa').textContent=`${doa.toFixed(1)}&#176; bearing`;
  document.getElementById('a-snr').textContent=`SNR: ${snr.toFixed(1)} dB`;
  document.getElementById('a-sbar').style.width=`${Math.min(100,Math.max(0,(snr+20)/40*100)).toFixed(0)}%`;
  const dot=document.getElementById('vad-dot'),txt=document.getElementById('vad-txt');
  dot.className='vd '+(v?'vac':'vid');
  txt.textContent=v?'VAD: VOICE DETECTED':'VAD: INACTIVE';
  txt.style.color=v?'var(--green)':'var(--ts)';
  document.getElementById('vad-c').textContent=conf.toFixed(3);
  drawCompass(doa,v);
}

function drawCompass(deg,active){
  const cv=document.getElementById('compass');if(!cv)return;
  const c2=cv.getContext('2d'),w=cv.width,h=cv.height,cx=w/2,cy=h/2,r=w/2-3;
  c2.clearRect(0,0,w,h);
  c2.beginPath();c2.arc(cx,cy,r,0,Math.PI*2);
  c2.strokeStyle=active?'rgba(0,212,255,.35)':'rgba(0,212,255,.12)';c2.lineWidth=1.5;c2.stroke();
  for(let i=0;i<8;i++){const a=i/8*Math.PI*2,in2=r-5;
    c2.beginPath();c2.moveTo(cx+in2*Math.cos(a),cy+in2*Math.sin(a));
    c2.lineTo(cx+r*Math.cos(a),cy+r*Math.sin(a));
    c2.strokeStyle='rgba(0,212,255,.15)';c2.lineWidth=1;c2.stroke();}
  c2.font='6px Share Tech Mono';c2.fillStyle='rgba(0,212,255,.3)';c2.textAlign='center';
  c2.fillText('N',cx,cy-r+9);
  const rad=(deg-90)*Math.PI/180,len=r-8;
  c2.beginPath();c2.moveTo(cx,cy);c2.lineTo(cx+len*Math.cos(rad),cy+len*Math.sin(rad));
  c2.strokeStyle=active?'#00ffcc':'#3a5a7a';c2.lineWidth=2;c2.lineCap='round';c2.stroke();
  c2.beginPath();c2.arc(cx,cy,3,0,Math.PI*2);c2.fillStyle='#00d4ff';c2.fill();
}

function updateStages(){
  const sts=drones.filter(d=>!d.delegated).map(d=>d.state);
  const ha=sts.includes('AUDIO_LOCK'),hv=sts.includes('VISUAL_CONFIRM');
  const he=hv&&drones.some(d=>d.yoloConf>0.8&&d.vad&&d.dist<CONFIRM_RANGE*2);
  document.getElementById('st1').className='si'+(!ha&&!hv?' a1':'');
  document.getElementById('st2').className='si'+(ha?' a2':'');
  document.getElementById('st3').className='si'+(ha?' a2':'');
  document.getElementById('st4').className='si'+(hv?' a4':'');
  document.getElementById('st5').className='si'+(he?' a5':'');
}

function updateHeader(){
  document.getElementById('h-ep').textContent=episode;
  document.getElementById('h-st').textContent=`${step}/${EPISODE_STEPS}`;
  coveragePct=Math.min(100,step/EPISODE_STEPS*100*0.85+(Math.random()-.5)*.2);
  document.getElementById('h-cov').textContent=coveragePct.toFixed(1)+'%';
  document.getElementById('h-res').textContent=totalRescues;
  document.getElementById('s-res').textContent=totalRescues;
  document.getElementById('s-yolo').textContent=totalRescues>0?(avgYolo*100).toFixed(1)+'%':'&#8212;';
  document.getElementById('s-snr').textContent=snrCount>0?(avgSnrSum/snrCount).toFixed(1)+' dB':'&#8212;';
  document.getElementById('s-cov2').textContent=coveragePct.toFixed(1)+'%';
}

// ===== MISSION LOG =====
const logEntries=[];
function addLog(id,type,x,y,yolo,snr,doa){
  const now=new Date().toLocaleTimeString();
  const e={id,type,x,y,yolo,snr,doa,time:now};
  logEntries.unshift(e);
  if(logEntries.length>25)logEntries.pop();
  renderLog();
}

function renderLog(){
  const c=document.getElementById('log');
  const ph=c.querySelector('.nm');if(ph)ph.remove();
  const first=logEntries[0];if(!first)return;
  const el=document.createElement('div');
  el.className=`le ${first.type==='rescue'?'lr':'la'}`;
  if(first.type==='rescue'){
    el.innerHTML=`<div class="lt">&#128336; ${first.time}</div>
      <div class="ldr">&#9989; ${first.id} &#8212; RESCUE CONFIRMED</div>
      <div class="lm">Survivor located &amp; visually confirmed. GPS locked. Package transmitted via GNN.</div>
      <div class="ltgs">
        <span class="ltag tg">&#128205; X=${first.x.toFixed(1)} Y=${first.y.toFixed(1)}</span>
        <span class="ltag ty">&#128065; YOLO ${(first.yolo*100).toFixed(1)}%</span>
        <span class="ltag ts2">&#127897;&#65039; SNR ${first.snr.toFixed(1)} dB</span>
        <span class="ltag td">&#128225; DoA ${first.doa.toFixed(1)}&#176;</span>
      </div>`;
  } else {
    el.innerHTML=`<div class="lt">&#128336; ${first.time}</div>
      <div class="ldr">&#127897;&#65039; ${first.id} &#8212; AUDIO LOCK</div>
      <div class="lm">MUSIC DoA estimated. GHDSS noise suppressed. VAD triggered &#8212; rerouting.</div>
      <div class="ltgs"><span class="ltag td">&#128225; DoA ${first.doa.toFixed(1)}&#176;</span>
        <span class="ltag ts2">SNR ${first.snr.toFixed(1)} dB</span></div>`;
  }
  c.prepend(el);
  while(c.children.length>15)c.removeChild(c.lastChild);
}

function showToast(id,x,y,yolo){
  const o=document.getElementById('ao');
  const t=document.createElement('div');t.className='toast';
  t.innerHTML=`<div class="tt">&#128680; SURVIVOR CONFIRMED</div>
    <div class="tb">Drone: ${id}<br>Location: X=${x.toFixed(1)}, Y=${y.toFixed(1)}<br>YOLO Conf: ${(yolo*100).toFixed(1)}%<br>Package transmitted to base station.</div>`;
  o.prepend(t);setTimeout(()=>t.remove(),7000);
}

// ===== CHARTS =====
function mkChart(id,lbl,col){
  return new Chart(document.getElementById(id),{
    type:'line',data:{labels:[],datasets:[{label:lbl,data:[],borderColor:col,
      backgroundColor:col+'15',borderWidth:1.5,pointRadius:0,tension:.4,fill:true}]},
    options:{responsive:true,maintainAspectRatio:false,animation:false,
      plugins:{legend:{display:false}},
      scales:{x:{display:false},y:{grid:{color:'rgba(255,255,255,.04)'},
        ticks:{color:'#7a9cc5',font:{family:'Share Tech Mono',size:8}}}}}
  });
}
const charts={rew:mkChart('ch-rew','Reward','#00d4ff'),cov:mkChart('ch-cov','Coverage','#00ffcc'),rsc:mkChart('ch-rsc','Rescues','#00e676')};
let episodeReward=0;
function addChartPoint(){
  const MAX=60;
  [charts.rew,charts.cov,charts.rsc].forEach(ch=>{if(ch.data.labels.length>MAX){ch.data.labels.shift();ch.data.datasets[0].data.shift();}});
  charts.rew.data.labels.push(episode);charts.rew.data.datasets[0].data.push(episodeReward.toFixed(2));
  charts.cov.data.labels.push(episode);charts.cov.data.datasets[0].data.push(coveragePct.toFixed(1));
  charts.rsc.data.labels.push(episode);charts.rsc.data.datasets[0].data.push(totalRescues);
  charts.rew.update('none');charts.cov.update('none');charts.rsc.update('none');
}

// ===== MAIN LOOP =====
function simLoop(ts){
  if(lastTime===null)lastTime=ts;
  let dt=(ts-lastTime)/1000;lastTime=ts;
  if(!paused){
    dt=Math.min(dt*.016*60,0.1)*speedMult;
    step++;episodeReward-=0.1;
    if(step>=EPISODE_STEPS){step=0;episode++;episodeReward=0;drones.forEach(d=>{d.battery=100;d.delegated=false;d.state='PATROL';d.ptx=(Math.random()-.5)*78;d.pty=(Math.random()-.5)*78;});}
    // Audio log trigger
    drones.forEach(d=>{
      if(!d.delegated&&d.state==='AUDIO_LOCK'&&Math.random()<.003*speedMult){
        addLog(d.id,'audio',d.x,d.y,0,d.snrDb,d.doaDeg);
      }
      d.tick(dt);
    });
    episodeReward+=drones.filter(d=>!d.delegated).length*.02;
    updateDroneCards();updateAudio();updateStages();updateHeader();
  }
  drawFrame();
  requestAnimationFrame(simLoop);
}

function startSim(){paused=false;document.getElementById('btn-start').textContent='&#9654; RUNNING';document.getElementById('conn-t').textContent='LIVE';}
function pauseSim(){paused=!paused;document.getElementById('btn-pause').textContent=paused?'&#9654; RESUME':'&#9646;&#9646; PAUSE';}
function resetSim(){
  paused=true;step=0;episode=1;totalRescues=0;episodeReward=0;avgYolo=0;avgSnrSum=0;snrCount=0;
  drones=SPAWN.map((p,i)=>new Drone(`Drone${i+1}`,p[0],p[1]));newSurvivor();
  document.getElementById('btn-start').textContent='&#9654; START';
  document.getElementById('btn-pause').textContent='&#9646;&#9646; PAUSE';
  document.getElementById('drone-cards').innerHTML='<div class="nm wp">Initialising swarm&#8230;</div>';
  document.getElementById('log').innerHTML='<div class="nm wp">Awaiting mission events&#8230;</div>';
  [charts.rew,charts.cov,charts.rsc].forEach(ch=>{ch.data.labels=[];ch.data.datasets[0].data=[];ch.update('none');});
  updateStages();updateHeader();
}
document.getElementById('spd').addEventListener('change',e=>speedMult=+e.target.value);
requestAnimationFrame(simLoop);
startSim();
'''

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>UAV Swarm SAR &#8212; 2D Mission Simulation</title>
<meta name="description" content="Energy-Efficient Cooperative Multi-UAV Swarm for Disaster Rescue &#8212; GNN-PPO Navigation, Audio-Visual Human Detection, SAR System">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>{CSS}</style>
</head>
<body>
{BODY}
<script>{JS}</script>
</body>
</html>"""

with open(OUT, 'w', encoding='utf-8') as f:
    f.write(HTML)
print(f"Written {len(HTML):,} chars to {OUT}")
