export default function(c) {
  const f=c.parentElement.querySelector("form");
  if(f.dataset.ready) return;
  f.dataset.ready="1";
  const row=document.createElement("div"), inputs=[];
  row.style.cssText="display:flex;gap:.35rem;flex-wrap:wrap;margin:.5rem 0";
  for(let i=0;i<6;i++){
    const box=document.createElement("input");
    box.type="password";box.inputMode="numeric";box.maxLength=6;
    box.autocomplete=i===0?"one-time-code":"off";
    box.setAttribute("aria-label","Code digit "+(i+1));
    box.style.cssText="width:2.15rem;height:2.7rem;text-align:center;font:inherit;border:1px solid #79736e;border-radius:.4rem";
    box.oninput=()=>{const digits=box.value.replace(/[^0-9]/g,"").slice(0,6-i);
      box.value="";Array.from(digits).forEach((n,j)=>inputs[i+j].value=n);
      if(digits) inputs[Math.min(5,i+digits.length)].focus();};
    box.onkeydown=e=>{if(e.key==="Backspace"&&!box.value&&i)inputs[i-1].focus();};
    row.append(box);inputs.push(box);
  }
  const verify=document.createElement("button"),resend=document.createElement("button");
  verify.textContent="Verify code";resend.type="button";
  for(const b of [verify,resend])b.style.cssText="padding:.65rem 1rem;margin:.3rem .4rem .3rem 0;border:1px solid #aaa;border-radius:2rem;font:inherit;cursor:pointer";
  f.append(row,verify,resend);
  f.onsubmit=e=>{e.preventDefault();const code=inputs.map(x=>x.value).join("");
    if(code.length===6){inputs.forEach(x=>x.value="");c.setTriggerValue("code",code);}else inputs.find(x=>!x.value)?.focus();};
  resend.onclick=()=>c.setTriggerValue("resend",true);
  function tick(){const s=Math.max(0,Math.ceil((c.data.resend-Date.now())/1000));resend.disabled=s>0;resend.textContent=s?"Resend in "+s+"s":"Request another code";}
  tick();const timer=setInterval(()=>{if(!f.isConnected)clearInterval(timer);else tick();},1000);
}
