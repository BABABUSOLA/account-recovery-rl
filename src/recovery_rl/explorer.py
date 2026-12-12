"""An interactive view of one recovery request, shown in the notebook (Section 3).

simulator_explorer(cfg) returns an HTML widget that reads every number from `cfg`: the requester shares, the
context rates, the pass rates, which checks are offered, the friction costs, the rewards and the human reviewer.
It follows the same rules as env.RecoveryEnv: each check runs at most once, the SMS code needs a phone on file,
the trusted-device prompt needs a logged-in device, and disabled checks are never offered. Friction is charged
only to owners. Clicks run in the browser, so nothing is trained or evaluated.

The belief panel shows what an exact Bayesian planner would compute, treating checks as independent given the
type; PPO never sees it and has to learn from rewards alone.
"""
import json
import uuid

from .config import ATTACK, CHECKS, LEGIT, TYPES

TYPE_NAMES = {
    "owner_lost_phone": "Owner: lost phone", "owner_traveling": "Owner: traveling",
    "owner_lost_email": "Owner: lost email", "atk_breached_data": "Attacker: breached data",
    "atk_sim_swap": "Attacker: SIM swap", "atk_location_spoof": "Attacker: location spoof",
    "atk_deepfake": "Attacker: deepfake",
}
CHECK_NAMES = {
    "email_code": "Email code", "sms_code": "SMS code", "selfie_check": "Selfie",
    "knowledge_q": "Knowledge question", "trusted_device": "Trusted device", "waiting_period": "Waiting period",
}


def explorer_params(cfg):
    """The numbers the widget needs, all taken from `cfg`."""
    checks = [k for k in CHECKS if k not in cfg.get("disabled_checks", ())]
    prior = {t: (1 - cfg["p_attack"]) * cfg["legit_mix"][t] for t in LEGIT}
    prior.update({t: cfg["p_attack"] * cfg["attack_mix"][t] for t in ATTACK})
    return {
        "types": [{"name": TYPE_NAMES[t], "owner": t in LEGIT, "prior": prior[t],
                   "loc": cfg["p_location_match"][t], "known": cfg["p_known_device"][t],
                   "p": {k: cfg["p_pass"][k][t] for k in checks}} for t in TYPES],
        "checks": [{"id": k, "name": CHECK_NAMES[k], "cost": cfg["check_cost"][k]} for k in checks],
        "p_attack": cfg["p_attack"], "has_phone": cfg["p_has_phone"], "has_device": cfg["p_has_trusted_device"],
        "vpn": cfg.get("attacker_vpn_rate", 0.0),
        "reward": {"restore": cfg["r_restore"], "takeover": cfg["c_takeover"],
                   "lockout": cfg["c_lockout"], "escalate": cfg["c_escalate"]},
        "human": {"owner": cfg["p_human_grant_legit"], "attacker": cfg["p_human_grant_attack"]},
    }


ACTION_WORDS = {
    "email_code": "send the email code", "sms_code": "send the SMS code", "selfie_check": "ask for a selfie",
    "knowledge_q": "ask the knowledge question", "trusted_device": "send the trusted-device prompt",
    "waiting_period": "start the waiting period", "grant": "grant", "deny": "deny", "escalate": "escalate to a reviewer",
}


def situations(cfg):
    """Every situation an agent can face: the request's context and the results of the checks run so far.

    Each comes with its key in the widget, its observation and its action mask, built exactly as
    env.RecoveryEnv._obs() and action_masks() build them.
    """
    import itertools
    import numpy as np
    from .config import IDX, N_ACTIONS, N_CHECKS
    offered = [k for k in CHECKS if k not in cfg.get("disabled_checks", ())]
    keys, obs, masks = [], [], []
    for ctx in itertools.product((0, 1), repeat=4):          # usual location, known device, phone, logged-in device
        for res in itertools.product((-1, 0, 1), repeat=len(offered)):
            ran = dict(zip(offered, res))
            if (not ctx[2] and ran.get("sms_code", 0)) or (not ctx[3] and ran.get("trusted_device", 0)):
                continue                                        # a check the account cannot take was never run
            results = [ran.get(k, 0) for k in CHECKS]
            n_run = sum(1 for v in results if v != 0)
            mask = np.ones(N_ACTIONS, dtype=bool)
            mask[:N_CHECKS] = [v == 0 for v in results]
            if not ctx[2]:
                mask[IDX["sms_code"]] = False
            if not ctx[3]:
                mask[IDX["trusted_device"]] = False
            for k in cfg.get("disabled_checks", ()):
                mask[IDX[k]] = False
            keys.append("".join(map(str, ctx)) + "".join({-1: "-", 0: "0", 1: "+"}[v] for v in res))
            obs.append(list(ctx) + results + [n_run / N_CHECKS])
            masks.append(mask)
    return keys, np.array(obs, dtype=np.float32), np.array(masks)


def policy_votes(cfg, models):
    """Each model's greedy action in every situation, counted: {widget key: [[action, number of models], ...]}.

    A model is either an object with MaskablePPO's predict(obs, action_masks=...) or a function (obs, mask) -> action,
    as dqn_policy() and Triple-Q policies are.

    The list is sorted by votes, so its first entry is the majority choice (ties go to the earlier action).
    """
    from collections import Counter
    from .config import ACTIONS
    assert not cfg.get("observe_attack_share"), "the widget has no attacker-share input"
    keys, obs, masks = situations(cfg)
    chosen = []
    for model in models:
        if hasattr(model, "predict"):
            chosen.append(model.predict(obs, action_masks=masks, deterministic=True)[0])
        else:
            chosen.append([model(o, m) for o, m in zip(obs, masks)])
    votes = {}
    for j, key in enumerate(keys):
        counts = Counter(ACTIONS[int(acts[j])] for acts in chosen)
        votes[key] = sorted(([a, n] for a, n in counts.items()), key=lambda an: (-an[1], ACTIONS.index(an[0])))
    return votes


def explorer_html(cfg, model=None, label=None, policies=None):
    """The widget as an HTML string; each call gets its own element id, so several can share a page.

    model: one trained learner, or a list of them (one per seed). policies: {label: learner or list of learners}, to
    switch between several learners in a menu. The widget then shows which learner it is following, what that
    learner would do next, how many of its seeds agree, and can play a request by following the majority.
    """
    params = explorer_params(cfg)
    sets = dict(policies or {})
    if model is not None:
        models = list(model) if isinstance(model, (list, tuple)) else [model]
        sets[label or ("PPO" if len(models) == 1 else f"PPO ({len(models)} seeds)")] = models
    if sets:
        from .config import ACTIONS
        keys = situations(cfg)[0]
        params.update({"keys": keys, "actions": list(ACTIONS), "words": ACTION_WORDS, "policies": []})
        for lab, m in sets.items():
            models = list(m) if isinstance(m, (list, tuple)) else [m]
            votes = policy_votes(cfg, models)
            # compact: an action index where all models agree, else [[action index, number of models], ...]
            v = [ACTIONS.index(votes[k][0][0]) if len(votes[k]) == 1 else [[ACTIONS.index(a), n] for a, n in votes[k]] for k in keys]
            params["policies"].append({"label": lab, "n": len(models), "v": v})
    uid = "simx" + uuid.uuid4().hex[:8]
    return _TEMPLATE.replace("__UID__", uid).replace("__PARAMS__", json.dumps(params))


def simulator_explorer(cfg, model=None, label=None, policies=None):
    """An HTML widget to step through one request: draw it, run checks, watch the belief, decide.

    Pass a trained model or a list of them (for example ppo_models, one per seed) to see what they would do at each
    step and how many agree; or pass policies={label: models, ...} to choose between several learners in a menu.
    """
    from IPython.display import HTML
    return HTML(explorer_html(cfg, model, label, policies))


_TEMPLATE = r"""
<div id="__UID__" style="font-family:inherit;color:inherit;max-width:760px;line-height:1.5">
<style>
#__UID__ button{background:transparent;color:inherit;border:1px solid rgba(128,128,128,.55);border-radius:6px;padding:4px 10px;margin:0 6px 6px 0;cursor:pointer;font:inherit;font-size:13px}
#__UID__ button:disabled{opacity:.4;cursor:default}
#__UID__ select{font:inherit;font-size:13px;padding:3px 6px;border-radius:6px}
#__UID__ .lbl{font-size:13px;opacity:.75;margin:14px 0 6px}
#__UID__ .chip{display:inline-block;font-size:13px;padding:3px 10px;border-radius:6px;background:rgba(128,128,128,.15);margin:0 6px 6px 0}
#__UID__ .metric{display:inline-block;min-width:200px;padding:8px 14px;border-radius:8px;background:rgba(128,128,128,.12);margin:0 10px 8px 0}
#__UID__ .big{font-size:22px;font-weight:600}
#__UID__ .trow{display:grid;grid-template-columns:170px 1fr 56px;gap:8px;align-items:center;font-size:13px;margin:3px 0}
#__UID__ .track{background:rgba(128,128,128,.15);border-radius:4px;height:10px}
#__UID__ .fill{height:10px;border-radius:4px}
</style>
<div class="polhead" style="font-size:14px;margin:4px 0 6px"></div>
<div class="lbl" style="margin-top:4px">1. A request arrives. Its type is hidden from the agent.</div>
<button class="new">New request</button>
<select class="pick"><option value="random">Random, at the simulator's rates</option></select>
<select class="where"><option value="data">Attackers appear local as in the data</option><option value="0.5">Half of attackers appear local</option><option value="0">No attacker appears local (they stopped using VPNs)</option></select>
<div class="ctx" style="margin-top:6px"></div>
<div class="lbl">2. Run checks. Each passes or fails at the rate for the hidden type. The number in brackets is its friction: the inconvenience to a real owner, subtracted from the reward. Attackers pay none.</div>
<div class="checks"></div>
<div class="results" style="font-size:13px"></div>
<div class="lbl">3. What an exact planner would believe now<span class="assume"></span></div>
<div class="metric"><div style="font-size:13px;opacity:.75">Chance it's an attacker</div><div class="big patt"></div></div>
<div class="metric"><div style="font-size:13px;opacity:.75">Friction so far: inconvenience to a real owner</div><div class="big fric"></div></div>
<div class="types"></div>
<div class="pol" style="font-size:14px;margin:12px 0 6px"></div>
<button class="polplay">Let PPO play this request</button>
<div class="lbl">4. Decide</div>
<button class="grant">Grant</button><button class="deny">Deny</button><button class="esc">Escalate to a reviewer</button>
<div class="ev" style="font-size:13px;opacity:.75;margin-top:4px"></div>
<div class="out" style="margin-top:8px"></div>
</div>
<script>
(function(){
const P=__PARAMS__, root=document.getElementById("__UID__"), q=s=>root.querySelector(s);
const POL=P.policies||[];let pi=0;const cur=()=>POL[pi];
const KEYIDX={};(P.keys||[]).forEach((k,i)=>KEYIDX[k]=i);
const votes=k=>{const e=cur().v[KEYIDX[k]];if(e===undefined)return[];return typeof e==="number"?[[P.actions[e],cur().n]]:e.map(x=>[P.actions[x[0]],x[1]])};
const pick=q(".pick");
P.types.forEach((t,i)=>{const o=document.createElement("option");o.value=i;o.textContent=t.name;pick.appendChild(o)});
let S;
const locP=t=>t.owner?t.loc:P.vpn*0.95+(1-P.vpn)*t.loc;
function draw(){const v=pick.value;if(v!=="random")return +v;let r=Math.random(),a=0;
 for(let i=0;i<P.types.length;i++){a+=P.types[i].prior;if(r<a)return i}return P.types.length-1}
function belief(){const w=P.types.map(t=>{let l=t.prior*(S.loc?locP(t):1-locP(t))*(S.known?t.known:1-t.known);
 for(const [c,ok] of S.done){l*=ok?t.p[c]:1-t.p[c]}return l});const z=w.reduce((a,b)=>a+b,0)||1;return w.map(x=>x/z)}
const polKey=()=>[S.loc,S.known,S.phone,S.device].map(b=>b?1:0).join("")+P.checks.map(c=>{const d=S.done.find(x=>x[0]===c.id);return d?(d[1]?"+":"-"):"0"}).join("");
function offered(id){if(S.done.some(d=>d[0]===id))return false;if(id==="sms_code"&&!S.phone)return false;
 if(id==="trusted_device"&&!S.device)return false;return true}
function render(){
 const chip=(k,v)=>'<span class="chip">'+k+': '+(v?'yes':'no')+'</span>';
 q(".ctx").innerHTML=chip("Usual location",S.loc)+chip("Known device",S.known)+chip("Phone on file",S.phone)+chip("Logged-in device on file",S.device);
 const box=q(".checks");box.innerHTML="";
 P.checks.forEach(c=>{const b=document.createElement("button");b.textContent=c.name+" ("+c.cost+")";b.disabled=S.over||!offered(c.id);b.onclick=()=>run(c.id);box.appendChild(b)});
 q(".results").innerHTML=S.done.map(([c,ok])=>P.checks.find(x=>x.id===c).name+': '+(ok?'passed':'failed')).join(' &middot; ');
 const b=belief(),pa=P.types.reduce((a,t,i)=>a+(t.owner?0:b[i]),0);
 q(".patt").textContent=(100*pa).toFixed(1)+"%";
 q(".assume").textContent=q(".where").value==="data"?"":" (it still assumes attackers appear local as in the data, so it can be fooled too)";q(".fric").textContent=S.fr.toFixed(1);
 q(".types").innerHTML=P.types.map((t,i)=>'<div class="trow"><span>'+t.name+'</span><div class="track"><div class="fill" style="width:'+Math.max(.5,100*b[i]).toFixed(1)+'%;background:'+(t.owner?'#1D9E75':'#D85A30')+'"></div></div><span style="text-align:right">'+(100*b[i]).toFixed(1)+'%</span></div>').join("");
 const po=1-pa,R=P.reward;
 q(".ev").textContent=S.over?"":"Expected reward if you decided now: grant "+(po*R.restore-pa*R.takeover).toFixed(1)+", deny "+(-R.lockout*po).toFixed(1)+". Checks cost owners friction but sharpen the belief.";
 ["grant","deny","esc"].forEach(k=>q("."+k).disabled=S.over);
 if(POL.length){const v=votes(polKey()),n=v.reduce((a,x)=>a+x[1],0);let h="";
  if(!S.over&&v.length){h=cur().label+" would now: <b>"+(P.words[v[0][0]]||v[0][0])+"</b>";
   if(n>1){h+=v.length===1?" (all "+n+" seeds agree)":" ("+v[0][1]+" of "+n+" seeds agree; "+v.slice(1).map(x=>x[1]+" would "+(P.words[x[0]]||x[0])).join(", ")+")"}}
  q(".pol").innerHTML=h;q(".polplay").disabled=S.over}
}
function play(){let g=0;while(!S.over&&g++<20){const v=votes(polKey());if(!v.length)break;const a=v[0][0];if(a==="grant"||a==="deny")decide(a);else if(a==="escalate")decide("esc");else run(a)}}
function run(id){if(S.over||!offered(id))return;const t=P.types[S.type];const ok=Math.random()<t.p[id];
 S.done.push([id,ok]);if(t.owner)S.fr+=P.checks.find(c=>c.id===id).cost;render()}
function decide(kind){if(S.over)return;S.over=true;const t=P.types[S.type],R=P.reward;let r=0,how="";
 if(kind==="grant"){r=t.owner?R.restore:-R.takeover;how=t.owner?"the owner got the account back":"the attacker took over the account"}
 else if(kind==="deny"){r=t.owner?-R.lockout:0;how=t.owner?"the owner was locked out":"the attacker was stopped"}
 else{const ok=Math.random()<(t.owner?P.human.owner:P.human.attacker);r=-R.escalate+(t.owner?(ok?R.restore:-R.lockout):(ok?-R.takeover:0));
  how="the reviewer "+(t.owner?(ok?"restored the owner":"locked the owner out"):(ok?"was fooled and let the attacker in":"stopped the attacker"))+" (escalation costs "+R.escalate+")"}
 const total=r-S.fr;
 q(".out").innerHTML='It was <b>'+t.name+'</b>: '+how+'. Reward: <b>'+total.toFixed(1)+'</b>'+(t.owner?' (including friction '+S.fr.toFixed(1)+')':'')+'.';
 render()}
function fresh(){const i=draw(),t=P.types[i];const vpn=!t.owner&&Math.random()<P.vpn;
 const where=q(".where").value;
 S={type:i,loc:Math.random()<(t.owner||where==="data"?(vpn?0.95:t.loc):+where),known:Math.random()<t.known,phone:Math.random()<P.has_phone,device:Math.random()<P.has_device,done:[],fr:0,over:false};
 q(".out").textContent="";render()}
if(POL.length){const head=q(".polhead"),setPlay=()=>{q(".polplay").textContent="Let "+cur().label+" play this request"};
 head.append("Policy shown: ");
 if(POL.length>1){const sel=document.createElement("select");POL.forEach((x,i)=>{const o=document.createElement("option");o.value=i;o.textContent=x.label;sel.appendChild(o)});
  sel.onchange=()=>{pi=+sel.value;setPlay();render()};head.appendChild(sel)}
 else{const b=document.createElement("b");b.textContent=POL[0].label;head.appendChild(b)}
 setPlay();q(".polplay").onclick=play}
else{q(".polhead").style.display="none";q(".pol").style.display="none";q(".polplay").style.display="none"}
q(".new").onclick=fresh;pick.onchange=fresh;q(".where").onchange=fresh;
q(".grant").onclick=()=>decide("grant");q(".deny").onclick=()=>decide("deny");q(".esc").onclick=()=>decide("esc");
fresh();
})();
</script>
"""
