/* Shared ECG signal processing + inference. Used by the browser (window.ECGDSP) and Node (require). Mirrors train.py. */
(function(root,f){const m=f();if(typeof module==="object"&&module.exports)module.exports=m;else root.ECGDSP=m})(this,function(){
const FS=360,PRE=90,POST=126;
/* ---- signal processing (mirrors train.py) ---- */
function ma(x,w){const n=x.length,L=w>>1,R=w-1-L,p=new Float64Array(n+w-1);
 for(let i=0;i<p.length;i++)p[i]=x[Math.min(n-1,Math.max(0,i-L))];
 const c=new Float64Array(p.length+1);for(let i=0;i<p.length;i++)c[i+1]=c[i]+p[i];
 const o=new Float64Array(n);for(let i=0;i<n;i++)o[i]=(c[i+w]-c[i])/w;return o}
function detrend(x){const b=ma(ma(x,72),216),o=new Float64Array(x.length);for(let i=0;i<x.length;i++)o[i]=x[i]-b[i];return o}
function resample(x,fs){if(fs===FS)return Float64Array.from(x);const n=Math.floor((x.length-1)*FS/fs)+1,o=new Float64Array(n);
 for(let i=0;i<n;i++){const t=i*fs/FS,k=Math.floor(t),f=t-k;o[i]=x[k]*(1-f)+(x[Math.min(k+1,x.length-1)])*f}return o}
function rng(a){return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function gauss(r){return Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r())}
function addNoise(x,snr){if(!snr)return x;const r=rng(7),n=x.length;let m=0;for(const v of x)m+=v;m/=n;let v0=0;for(const v of x)v0+=(v-m)**2;v0/=n;
 const np_=v0/10**(snr/10),bw=new Float64Array(n),em=new Float64Array(n),ph=[],fr=[];for(let k=0;k<3;k++){fr.push(.1+.4*r());ph.push(6.28*r())}
 let prev=gauss(r);for(let i=0;i<n;i++){let s=0;for(let k=0;k<3;k++)s+=Math.sin(2*Math.PI*fr[k]*i/FS+ph[k]);bw[i]=s;const g=gauss(r);em[i]=g-prev;prev=g}
 const sc=a=>{let mm=0;for(const v of a)mm+=v;mm/=n;let vv=0;for(const v of a)vv+=(v-mm)**2;return Math.sqrt(np_/2/(vv/n))};
 const a=sc(bw),b=sc(em);return x.map((v,i)=>v+a*bw[i]+b*em[i])}

function detect(y){const n=y.length,g=new Float64Array(n);for(let i=1;i<n;i++)g[i]=(y[i]-y[i-1])**2;const G=ma(g,54);
 const B=FS*4,thr=new Float64Array(n);
 for(let b=0;b<n;b+=B){const e=Math.min(n,b+B);let mx=0;for(let i=b;i<e;i++)mx=Math.max(mx,G[i]);
  const pk=[];for(let i=Math.max(1,b);i<e-1;i++)if(G[i]>G[i-1]&&G[i]>=G[i+1]&&G[i]>.1*mx)pk.push(G[i]);
  pk.sort((a,b)=>a-b);const t=.4*(pk.length?pk[pk.length>>1]:mx);for(let i=b;i<e;i++)thr[i]=t}
 const out=[];
 for(let i=1;i<n-1;i++)if(G[i]>G[i-1]&&G[i]>=G[i+1]&&G[i]>thr[i]){
  let a=Math.max(0,i-40),b=Math.min(n-1,i+40),bi=a;for(let j=a;j<=b;j++)if(Math.abs(y[j]-y[i])>=0&&Math.abs(y[j])>Math.abs(y[bi]))bi=j;
  const l=out.length-1;if(l>=0&&bi-out[l]<72){if(Math.abs(y[bi])>Math.abs(y[out[l]]))out[l]=bi}else out.push(bi)}
 return out}

function feats(y,pk){const X=[],keep=[];
 for(let i=0;i<pk.length;i++){const p=pk[i];if(p-PRE<0||p+POST>y.length)continue;
  const w=Array.from(y.subarray(p-PRE,p+POST)),s=[...w].sort((a,b)=>a-b),h=s.length>>1,med=s.length%2?s[h]:(s[h-1]+s[h])/2;
  let mx=0;const v=w.map(a=>{a-=med;mx=Math.max(mx,Math.abs(a));return a}).map(a=>a/(mx+1e-6));
  const pre=i>0?(p-pk[i-1])/FS:.8,post=i<pk.length-1?(pk[i+1]-p)/FS:.8,seg=pk.slice(Math.max(0,i-5),i+6);
  let loc=.8;if(seg.length>1)loc=(seg[seg.length-1]-seg[0])/(seg.length-1)/FS;
  const f=[];for(let k=0;k<v.length;k+=2)f.push(v[k]);
  f.push(Math.min(pre,2),Math.min(post,2),Math.min(pre/loc,3),Math.min(post/loc,3));X.push(f);keep.push(i)}
 return{X,keep}}
function forward(model,x){let a=x;model.layers.forEach((L,li)=>{const o=new Array(L.b.length);for(let j=0;j<o.length;j++){let s=L.b[j];const w=L.W[j];for(let k=0;k<a.length;k++)s+=w[k]*a[k];o[j]=li<model.layers.length-1?Math.max(0,s):s}a=o});
 const m=Math.max(...a),e=a.map(v=>Math.exp(v-m)),z=e.reduce((p,c)=>p+c,0);return e.map(v=>v/z)}


function analyze(model,x,fs,thr){const CL=model.classes;thr=thr==null?model.threshold:thr;
 const r=resample(x,fs),y=detrend(r),pk=detect(y),{X,keep}=feats(y,pk);
 const beats=X.map((f,k)=>{const p=forward(model,f),c=p.indexOf(Math.max(...p));return{sample:pk[keep[k]],time:+(pk[keep[k]]/FS).toFixed(3),class:CL[c],confidence:+p[c].toFixed(4),probabilities:Object.fromEntries(CL.map((n,i)=>[n,+p[i].toFixed(4)])),needs_review:c!==0||p[c]<thr}});
 return{disclaimer:"Research demo only. Not a diagnostic tool or medical device.",sampling_rate:FS,duration_s:+(r.length/FS).toFixed(2),threshold:thr,beats_found:beats.length,needs_review:beats.filter(b=>b.needs_review).length,beats}}
return{FS,PRE,POST,ma,detrend,resample,addNoise,detect,feats,forward,analyze}});
