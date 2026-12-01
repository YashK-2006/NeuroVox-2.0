"""Measure real frames during ordered hash-route transitions in an existing demo session."""

from itertools import permutations

SCRIPT = """async(root, route) => {
 const nav = root.querySelector('.top'), foot=root.querySelector('.foot');
 const height = nav.offsetHeight, paint = getComputedStyle(nav).backgroundColor;
 const shifts=[], tasks=[], gaps=[];
 const observer = new PerformanceObserver(list=>tasks.push(...list.getEntries().map(e=>e.duration)));
 observer.observe({type:'longtask'});
 const start=performance.now();
 let previous=start;
 location.hash=route;
 await new Promise(resolve=>{
   function sample(now){
     const rule=getComputedStyle(nav), bounds=nav.getBoundingClientRect();
     if(bounds.y!==0 || bounds.height!==height || rule.opacity!=='1' || rule.backgroundColor!==paint ||
        getComputedStyle(foot).backgroundColor!==paint) shifts.push(now-start);
     gaps.push(now-previous);previous=now;
     if(now-start<500) requestAnimationFrame(sample); else resolve();
   }
   requestAnimationFrame(sample);
 });
 observer.disconnect();
 return {frames:gaps.length,worstFrameMs:Math.max(...gaps),longTasksMs:tasks,
         unstableShellFrames:shifts.length,selected:root.dataset.page};
}"""


def transitions(page, routes):
    results = {}
    for origin, destination in permutations(routes, 2):
        page.evaluate("(route)=>location.hash=route", origin)
        page.locator("#" + origin + "Page").wait_for(state="visible")
        page.wait_for_timeout(430)
        results[origin + " → " + destination] = page.locator(".nv").evaluate(
            SCRIPT, destination
        )
    return results
