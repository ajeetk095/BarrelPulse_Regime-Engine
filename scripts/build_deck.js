const P=require('pptxgenjs');
const S='/home/claude/platform/shots/';
const p=new P(); p.layout='LAYOUT_16x9'; p.title='BarrelPulse';
const BG='0B1020',FG='E8ECF8',MUT='9AA6C4',C1='36D1DC',C2='A78BFA',AM='FBBF24',CARD='141B33';
const F='Calibri';
function base(title,sub){const s=p.addSlide();s.background={color:BG};
 s.addText(title,{x:.5,y:.3,w:9,h:.6,fontFace:F,fontSize:28,bold:true,color:FG});
 if(sub)s.addText(sub,{x:.5,y:.88,w:9,h:.35,fontFace:F,fontSize:13,color:MUT});
 s.addText('BarrelPulse · Ajeet Kumar · academic research, not investment advice',{x:.5,y:5.3,w:9,h:.25,fontFace:F,fontSize:9,color:MUT});return s;}
function bullets(s,arr,o){s.addText(arr.map(t=>({text:t,options:{bullet:true,breakLine:true}})),Object.assign({x:.5,y:1.4,w:9,h:3.6,fontFace:F,fontSize:16,color:FG,paraSpaceAfter:8,valign:'top'},o||{}));}
function shot(s,f,x,y,w){s.addImage({path:S+f,x:x,y:y,w:w,h:w*950/1500});}
function card(s,x,y,w,h,head,body,col){s.addShape('roundRect',{x,y,w,h,fill:{color:CARD},line:{color:col||C1,width:1},rectRadius:.08});
 s.addText(head,{x:x+.15,y:y+.08,w:w-.3,h:.35,fontFace:F,fontSize:14,bold:true,color:col||C1});
 s.addText(body,{x:x+.15,y:y+.45,w:w-.3,h:h-.55,fontFace:F,fontSize:12,color:FG,valign:'top'});}
// 1 title
let s=p.addSlide();s.background={color:BG};
s.addText('BarrelPulse',{x:.6,y:1.3,w:9,h:1,fontFace:F,fontSize:54,bold:true,color:C1});
s.addText('Read the regime. Feel the barrel.',{x:.6,y:2.3,w:9,h:.6,fontFace:F,fontSize:26,color:C2});
s.addText('Energy-sector risk intelligence — oil-market regimes (HMM), macro dependencies (Bayesian network) and risk analytics across hundreds of energy companies. Combines MScFE 660 GWP1 + GWP2 + GWP3.',{x:.6,y:3.1,w:8.6,h:.9,fontFace:F,fontSize:15,color:FG});
s.addText('Ajeet Kumar — Bridging code & capital.  |  github.com/ajeetk095  |  ajeetk095@gmail.com',{x:.6,y:4.6,w:9,h:.4,fontFace:F,fontSize:12,color:MUT});
// 2 problem
s=base('Why it matters','Energy equities live and die by the oil cycle — but exposure is rarely measured per regime');
bullets(s,['Oil-price regimes change risk: betas, correlations and tail behaviour are not constant.','Funds hold dozens to hundreds of energy names; diversification can collapse when correlation spikes.','Many academic models are shown without baselines — hard to trust.','BarrelPulse ties regime detection to company-level risk, and reports honestly when the model adds nothing.']);
// 3 architecture
s=base('Three research stages → one platform');
card(s,.5,1.4,2.9,3.3,'1 · Research foundation (GWP1)','15 macro/market series, data dictionary, 3×IQR winsorising, bad-data checks, stylised facts (fat tails, vol clustering), VaR/CVaR, causal skeleton, forecast baseline.',C1);
card(s,3.55,1.4,2.9,3.3,'2 · Regime engine (GWP2/3)','3-state Gaussian HMM (EM, 8 seeds, BIC). Bayesian network via hill climbing (BIC/K2/BDeu), exact inference. 80/10/10 chronological split; validation-only selection.',C2);
card(s,6.6,1.4,2.9,3.3,'3 · Energy industry layer (new)','Universe of up to 1,000 energy companies: oil/market betas, downside & tail betas, absorption ratio, portfolio VaR/ES, Euler risk contributions, shock surfaces.',AM);
// 4 GWP1 facts
s=base('GWP1 foundation — computed from the bundled data','Monthly WTI, 2010–2024, n = 179');
[['37.1%','Annualised volatility'],['13.4','Excess kurtosis (fat tails)'],['−13% / −22.9%','Monthly VaR95 / CVaR95'],['−85%','Max drawdown (WTI spot)']].forEach((k,i)=>card(s,.5+i*2.3,1.5,2.15,1.5,k[0],k[1],[C1,C2,AM,C1][i]));
bullets(s,['Reproduced by automated tests against the original GWP1 code path.','Used to inform cleaning and risk-measure conventions in the platform.'],{y:3.3,h:1.6,fontSize:14});
// 5 regime method
s=base('Regime engine — method');
bullets(s,['Features: 3-month rolling volatility of WTI log-returns (+ return) → Bear / Stagnant / Bull states.','Gaussian HMM fitted by EM with 8 random seeds; best seed chosen by BIC; Viterbi vs causal forward-filtered labels.','Bayesian network links regime to VIX level, USD trend, industrial production, energy CPI.','Structure learning: hill climbing; BIC/K2/BDeu compared on validation only; CPDs by MLE/Laplace; exact enumeration inference.','Test split used once. Baselines: majority class, persistence, random. Wilson CI, McNemar, KS, Mann-Whitney.'],{fontSize:15});
// 6 honest results
s=base('Honest results','Computed on the bundled monthly snapshot (latest data through Oct 2026)');
card(s,.5,1.5,2.9,1.4,'Test accuracy 72.0%','Majority baseline 72.0% (n = 25) — no edge over always predicting the common regime.',AM);
card(s,3.55,1.5,2.9,1.4,'Current regime: Stagnant','1 month to Oct 2026; HMM self-transition P(stay) ≈ 90%.',C1);
card(s,6.6,1.5,2.9,1.4,'Score chosen: BIC','Selected on validation data only.',C2);
bullets(s,['The regime network does not reliably beat the naive baseline — the app says so on every relevant page.','Recorded group-notebook numbers (val 47.8%, test 64.0%) are shown separately and labelled "recorded", never as app-computed.','Positioning: transparent risk-monitoring tool — not a trading signal.'],{y:3.1,h:2,fontSize:14});
// 7-11 screenshots
const sh=[['Command Center','Regime read-out, probabilities and live status in one view.','command.png'],
['Live Market','Live/fallback macro data with visible data origin.','live.png'],
['Simulation Lab','Change parameters; simulate regime paths; per-page reset.','simlab.png'],
['Energy Universe','Browse/filter the company universe (seed list, live screener or your CSV).','energy.png'],
['Portfolio Lab','Weights, VaR/ES, Euler risk contributions, diversification ratio.','portfolio.png'],
['Systemic Risk','Absorption ratio and average correlation by regime.','systemic.png']];
sh.forEach(a=>{s=base(a[0],a[1]);if(a[2]==='live.png')s.addText('Offline screenshot ('+'"unavailable") — live feeds were not reachable in the build sandbox',{x:3.2,y:.9,w:6.5,h:.3,fontFace:F,fontSize:10,bold:true,color:AM,align:'right'});shot(s,a[2],1.9,1.3,6.2);
 if(['energy.png','portfolio.png','systemic.png'].includes(a[2]))s.addText('Screenshot uses the SYNTHETIC demo panel',{x:5.5,y:.9,w:4.2,h:.3,fontFace:F,fontSize:11,bold:true,color:AM,align:'right'});});
// 12 live data & deployment
s=base('Live data and deployment');
card(s,.5,1.4,4.4,3.4,'Data providers','FRED (CSV or API key), EIA (API key), Yahoo Finance (yfinance; screener for 500–1,000 Energy-sector names). Ordered fallbacks → cache → bundled snapshot; origin always shown.',C1);
card(s,5.1,1.4,4.4,3.4,'Hosting','Streamlit Community Cloud runs the app (secrets in the platform, none in code). Netlify hosts the static landing page, which links/embeds the app URL. Netlify cannot run Streamlit.',C2);
// 13 validation
s=base('Validation & integrity');
bullets(s,['86 automated tests: leakage controls, statistics, GWP1 reproduction, 1,000-name scale, fallbacks, page interactions and resets.','Static security scan (bandit) and dependency audit (pip-audit); no secrets in code.','Recorded vs computed vs synthetic labelled separately; no test-set tuning.','Not performed here: live provider calls and Gmail sending (sandbox network blocked) — verified with mocks only.']);
// 14 limits & roadmap
s=base('Limitations & roadmap');
bullets(s,['Energy layer defaults to a synthetic demo; seed universe (88 names) is unverified.','A 500–1,000 universe needs the live screener, a CSV, or a licensed source.','Regime BN does not beat the majority baseline; small test set.','Roadmap: licensed constituent data, intraday monitoring, richer factor models, out-of-sample regime-conditional risk backtests.']);
// 15 developer
s=base('Developer');
s.addText('Ajeet Kumar — Bridging code & capital.',{x:.5,y:1.4,w:9,h:.5,fontFace:F,fontSize:22,bold:true,color:C1});
bullets(s,['M.Sc. Financial Engineering, B.Tech IT; Python, C++, SQL, ML.','1st place IIT Kanpur ML Hackathon · Felicitated by the President of India · AI systems at Algo8.ai and Amul.','GitHub: github.com/ajeetk095 · LinkedIn: linkedin.com/in/ajeek095 · ajeetk095@gmail.com'],{y:2.1});
// 16 appendix
s=base('Appendix — algorithms');
bullets(s,['HMM: Gaussian, EM (Baum-Welch), BIC across seeds; Viterbi / forward filtering.','BN: hill climbing; BIC, AIC, K2, BDeu; exact enumeration.','Risk: 2-factor OLS betas, downside beta, quantile-regression tail beta, absorption ratio (PCA), Ledoit-Wolf covariance, Euler contributions, historical/normal/Cornish-Fisher VaR/ES, bootstrap VaR.','Stats: Wilson CI, exact binomial, McNemar, KS, Mann-Whitney, Fisher.'],{fontSize:14});
p.writeFile({fileName:'BarrelPulse_Investor_Deck.pptx'}).then(()=>console.log('ok'));
