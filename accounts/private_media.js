export default function(component) {
  const root=component.parentElement.querySelector(".saved-media");
  const data=component.data;
  root.replaceChildren();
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
  canvas.width=1000;canvas.height=150;canvas.style.width="100%";
  canvas.setAttribute("role","img");canvas.setAttribute("aria-label","Recorded amplitude over "+data.duration.toFixed(2)+" seconds, with the saved window highlighted.");
  const c=canvas.getContext("2d");c.fillStyle="#232323";c.fillRect(0,0,1000,150);
  if(data.window){c.fillStyle="#79591d";c.fillRect(1000*data.window[0],0,1000*(data.window[1]-data.window[0]),150);}
  c.strokeStyle="#ede6d9";c.beginPath();
  data.peaks.forEach(([lo,hi],i)=>{const x=i*1000/data.peaks.length;c.moveTo(x,75-70*hi);c.lineTo(x,76-70*lo);});
  c.stroke();root.append(canvas);
  for(const [key,label] of [["full","Full recording"],["segment",data.label]]) {
    if(!data[key]) continue;
    const caption=document.createElement("p");caption.textContent=label;
    const player=document.createElement("audio");player.controls=true;player.preload="metadata";
    player.setAttribute("aria-label",label);player.src="data:audio/wav;base64,"+data[key];root.append(caption,player);
  }
}
