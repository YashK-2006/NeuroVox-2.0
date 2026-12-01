export default function(component) {
  const root=component.parentElement.querySelector(".saved-media");
  const data=component.data;
  root.replaceChildren();
  if (data.file) {
    const a=document.createElement("a"); a.textContent="Download "+data.format;
    const bytes=Uint8Array.from(atob(data.file),x=>x.charCodeAt(0));
    const url=URL.createObjectURL(new Blob([bytes],{type:data.format==="PDF"?"application/pdf":"text/csv"}));
    a.href=url; a.download="NeuroVox-report."+data.format.toLowerCase();root.append(a);
    return ()=>URL.revokeObjectURL(url);
  }
  if (data.csv !== undefined) {
    const button=document.createElement("button");
    button.textContent="Download measurement CSV";
    button.onclick=()=>{
      const url=URL.createObjectURL(new Blob([data.csv],{type:"text/csv"}));
      const link=document.createElement("a");link.href=url;link.download="NeuroVox-measurements.csv";link.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    root.append(button);return;
  }
  const canvas=document.createElement("canvas");
  canvas.width=1000;canvas.height=150;canvas.className="waveform";
  canvas.setAttribute("role","img");canvas.setAttribute("aria-label","Recorded amplitude over "+data.duration.toFixed(2)+" seconds, with the saved window highlighted.");
  const tokens=getComputedStyle(root);
  const c=canvas.getContext("2d");c.fillStyle=tokens.getPropertyValue("--bg").trim();c.fillRect(0,0,1000,150);
  if(data.window){c.fillStyle=tokens.getPropertyValue("--chart-selection").trim();c.fillRect(1000*data.window[0],0,1000*(data.window[1]-data.window[0]),150);}
  c.strokeStyle=tokens.getPropertyValue("--chart-line").trim();c.beginPath();
  data.peaks.forEach(([lo,hi],i)=>{const x=i*1000/data.peaks.length;c.moveTo(x,75-70*hi);c.lineTo(x,76-70*lo);});
  c.stroke();root.append(canvas);
  for(const [key,label] of [["full","Full recording"],["segment",data.label]]) {
    if(!data[key]) continue;
    const caption=document.createElement("p");caption.textContent=label;
    const player=document.createElement("audio");player.preload="metadata";
    player.setAttribute("aria-label",label);player.src="data:audio/wav;base64,"+data[key];root.append(caption,player);attachPlayer(player,label);
    const speed=document.createElement("select");speed.setAttribute("aria-label",label+" playback speed");
    [0.75,1,1.25,1.5,2].forEach(n=>speed.add(new Option(n+"×",n,false,n===1)));
    speed.onchange=()=>player.playbackRate=Number(speed.value);root.append(speed);
  }
}
