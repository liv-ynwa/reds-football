// All team, player and outcome examples in this gallery are fictional.
const fixtures = ['Lake City','Oak Park','Hill Town','Northbank','South Vale','Riverside'].map((opponent,i)=>({
  date:'2030-08-'+String(3+i*5).padStart(2,'0'), opponent, id:'demo-'+i,
  home:i%2===0, kind:i<3?'played':i===3?'next':'scheduled', competition:'Demo League'
}));
const past=fixtures.slice(0,3), next=fixtures[3], future=fixtures.slice(3);
const score=[[1,2],[0,1]];
const match={
  home:next.opponent,away:'Liverpool',homeCode:'NOR',awayCode:'LIV',league:'Demo League',
  leagueEn:'Demo League',location:'Northbank Park',date:'18 Aug',time:'15:00',zone:'UTC',posterDate:'18 AUG',
  status:'Example forecast',picks:[{label:'Primary',score:[2,1],scorers:['Player A']},{label:'Alternative',score:[1,0],scorers:[]}]
};
const games=[...['West Town','Lakewood','Highgate'].map((opponent,i)=>({
  date:'2030-07-'+(12+i*6),opponent,kind:'played'
})),...past];
const groups={};
for(const [target,label,unit,values] of [
  ['scores','Scoring','%',[28,19,null]],['assist','Assists','%',[14,18,5]],
  ['key_passes','Key passes','events',[1.6,2.3,1.2]],['tackles','Tackles','events',[1.2,2.3,0.7]],
  ['clearance_blocks','Clearances and blocks','events',[3,4,1.3]],['keeper_shot_value','Keeper shot value','goals',[0.24,-0.16]]
]){
  const items=values.map((prediction,j)=>({
    name:(unit==='goals'?'Keeper ':'Player ')+('ABC'[j]),id:'p'+j,prediction,
    ...(unit==='goals'?{low:prediction-1,high:prediction+1}:{}),
    history:games.map((f,i)=>({...f,estimate:prediction===null?null:prediction*[0.7,1.2,0.9][i%3],
      actual:['Reviewed','Unavailable','Within forecast range'][i%3]}))
  }));
  groups[target]={label,unit,items,model:'Primary',modelKey:'main',fixtureId:next.id,nextFixture:next,
    variants:[{modelKey:'second',model:'Alternative',items:items.map(p=>({...p,prediction:p.prediction===null?null:p.prediction*0.9}))}]};
}
const styles=['Higher shots, Lower cards','Lower shots, Higher possession','Higher shots, Higher bookings'];
const style={forecasts:future.map((f,i)=>({...f,label:styles[i],horizon:i+1,confidence:0.62-i/10})),
  reviews:past.map((f,i)=>({...f,horizon:1,label:styles[i],confidence:0.6,actual:i===2?null:styles[0],hit:[true,false,null][i]}))};
const discipline={fixture:'vs Northbank',expected:2.1,zero:9,red:5,
  history:past.map((f,i)=>({...f,expected:1.6+i/2,red:6,zero:12,band:i===1?'3–5':'0–2'}))};
const single={point:56,window:[50,62],confidence:0.55,fixtures:[next]};
const three={point:62,window:[56,68],confidence:0.61,fixtures:future};
const form={single,three,styles:style.forecasts,trend:past.map((f,i)=>({...f,value:45+i*6}))};
const reviews=(p,fs)=>fs.map((f,i)=>({...p,fixtures:p===three?past:[f],lockedLabel:'Demo',actual:[58,47,null][i],hit:[true,false,null][i]}));
const review={single:reviews(single,past),three:reviews(three,[past[0]])};
const archiveRows=rows=>rows.map(r=>({...r.fixtures[0],season:2030,state:r.actual,
  matches:r.fixtures,forecasts:[{...r,kind:'lock'}]}));
const archive={single:archiveRows(review.single),three:archiveRows(review.three)};
const calibration={single:{label:'Form',rows:review.single.map(r=>({...r,fixture:r.fixtures[0].opponent}))},
  style:{label:'Style',reviews:style.reviews},discipline:{label:'Cards',events:discipline.history}};
const matchday={leagueId:next.id,fixtures:[...past,{...next,score,style:style.forecasts[0]},...future.slice(1)],
  models:[{key:'main',name:'Primary'}],defaultModel:'main',groups,state:form,style,cards:discipline,archive};
const examples={match,matchday,players:{groups,target:'scores'},trajectory:{groups,target:'key_passes'},
  form,review,discipline,defense:{groups:{tackles:groups.tackles,clearance_blocks:groups.clearance_blocks},target:'tackles'},
  keeper:{groups:{keeper_shot_value:groups.keeper_shot_value}},style,calibration,archive};
const key=document.body.dataset.demo;
const widget=document.createElement('mp-'+key);
widget.data=examples[key];
document.getElementById('stage').append(widget);
document.querySelector('pre').textContent=JSON.stringify(examples[key],null,2);
