from pathlib import Path
import sys, json, os, math, time, subprocess as sp
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(R))
from agent3d.animate import render_bob_photo,render_bob_cinema,_build_pure_bob_script
fps=18
honey='#E89247'; cream='#FFE2A4'; coal='#211E32'; pink='#EC7986'; mint='#20C8B3'; scarlet='#EB504B'; lemon='#FFBF38'; silver='#B6CDCA'
def build(j):
 o={}; kids=[]; spins=[]; attached=True
 def put(n,sh,at,c,scale=None,rot=None):
  obj={'shape':sh,'at':list(at),'material':{'color':c,'roughness':.54}}
  if scale:obj['ops']=[{'op':'scale','xyz':list(scale)}]
  if rot:obj['rotate']=list(rot)
  o[n]=obj
  if attached:kids.append(n)
 def ball(n,at,sz,c,rot=None):put(n,['sphere',1],at,c,sz,rot)
 def box(n,at,sz,c,rot=None):put(n,['box',*sz],at,c,None,rot)
 def line(n,p,r,c):put(n,['tube',[list(v) for v in p],r],(0,0,0),c)
 def ring(n,at,r,th,c,rot=(90,0,0)):put(n,['torus',r,th],at,c,None,rot)
 def cyl(n,at,r,h,c,rot=None):put(n,['cylinder',r,h],at,c,None,rot)
 # Pocket enduro motorcycle. Wheel spoke geometry rotates inside its own local frame.
 for i,x in enumerate([-.61,.66]):
  n='wheel'+str(i)
  ring(n,(x,0,.39),.282,.103,coal);ring(n+'rim',(x,-.045,.39),.227,.030,cream)
  cyl(n+'hub',(x,-.028,.39),.083,.165,scarlet,(90,0,0))
  spokes=[]
  for k in range(5):
   a=math.tau*k/5; spokes.append(['tube',[[0,0,0],[.212*math.cos(a),0,.212*math.sin(a)]],.016])
  put(n+'spokes',['join',spokes],(x,-.075,.39),silver);spins.append(n+'spokes')
 line('frame',[(-.61,-.04,.39),(-.32,-.04,.80),(.23,-.04,.48),(-.61,-.04,.39)],.056,scarlet)
 line('downframe',[(.23,-.04,.48),(.47,-.04,.87),(-.32,-.04,.80)],.063,scarlet)
 line('fork',[(.66,-.105,.39),(.49,-.105,.92),(.42,-.105,1.10)],.043,silver)
 line('bars',[(.42,0,.89),(.45,0,1.14),(.40,-.28,1.14)],.041,coal)
 ball('tank',(.17,0,.88),(.30,.19,.16),scarlet,(0,-11,0));ball('saddle',(-.34,0,.88),(.28,.18,.07),coal)
 ball('engine',(.00,-.05,.60),(.22,.15,.13),silver)
 ball('headlight',(.53,0,.96),(.102,.121,.112),lemon)
 line('fender',[(.39,0,.66),(.58,0,.75),(.74,0,.745),(.89,0,.68)],.041,mint)
 line('tail',[(-.76,0,.72),(-.54,0,.77),(-.32,0,.73)],.05,mint)
 # Hero: round hamster, face 3/4 to lens, mint helmet with ear cutouts.
 ball('coat',(-.23,0,1.19),(.44,.35,.47),honey)
 ball('chest',(-.16,-.25,1.20),(.29,.145,.32),cream)
 ball('head',(-.10,-.04,1.68),(.48,.39,.45),honey)
 ball('helmet',(-.13,-.02,1.93),(.467,.39,.245),mint)
 ball('visor',(.055,-.19,1.900),(.44,.31,.063),'#157D85',(0,4,-10))
 for i,(x,y) in enumerate([(-.38,-.16),(.12,.12)]):
  ball('ear'+str(i),(x,y,2.035),(.149,.095,.173),honey)
  ball('earpad'+str(i),(x+.008,y-.078,2.052),(.087,.033,.107),pink)
 for i,(x,y,z) in enumerate([(-.127,-.386,1.77),(.255,-.268,1.77)]):
  ball('eye'+str(i),(x,y,z),(.070,.046,.078),coal)
  ball('shimmer'+str(i),(x+.014,y-.037,z+.022),(.018,.014,.017),'#FFF9D1')
 for i,(x,y) in enumerate([(-.026,-.355),(.224,-.305)]):
  ball('cheek'+str(i),(x,y,1.558),(.169,.117,.127),cream)
 ball('nose',(.134,-.429,1.63),(.069,.052,.045),'#B8535F')
 for i in range(2):
  line('whiskl'+str(i),[(-.075,-.436,1.573-i*.04),(-.30,-.46,1.60-i*.072)],.011,'#794B48')
  line('whiskr'+str(i),[(.258,-.36,1.58-i*.04),(.43,-.365,1.62-i*.074)],.011,'#794B48')
 ball('scarf',(-.17,-.017,1.393),(.34,.32,.108),scarlet)
 line('scarffly',[(-.37,.03,1.43),(-.62,.02,1.37),(-.79,.04,1.48)],.068,scarlet)
 ball('paw',(.16,-.26,1.15),(.26,.095,.099),honey,(0,10,0));ball('mitten',(.365,-.26,1.125),(.096,.077,.081),cream)
 ball('boot',(-.14,-.27,.77),(.18,.09,.102),'#643F40')
 attached=False
 # Full set, not a background image: ruled paper, a physical graphite pencil and scattered stationery.
 box('desk',(0,0,-.32),(85,70,.49),'#368980')
 box('cover',(0,0,-.085),(12.48,8.48,.105),'#E46453')
 box('paper',(0,0,-.036),(12.35,8.32,.072),'#FFF1C9')
 for i in range(13):
  y=-3.75+i*.61
  box('rule'+str(i),(0,y,.001),(12.30,.025,.0025),'#A0C6C9')
 box('margin',(-4.84,0,.003),(.031,8.28,.003),'#F48D8E')
 # Pencil along Y: graphite at near end, eraser at far end.
 cyl('lacquer',(0,0,.215),.214,4.0,lemon,(90,0,0))
 for i in range(3):
  a=.53+i*.78
  yy=-.0
  line('pstripe'+str(i),[(.213*math.cos(a),-1.98,.215+.213*math.sin(a)),(.213*math.cos(a),1.98,.215+.213*math.sin(a))],.012,'#FA913E')
 put('cedar',['cone',.214,.038,.49],(0,-2.245,.215),'#E7B47A',None,(90,0,0))
 put('graphite',['cone',.043,0,.12],(0,-2.55,.215),coal,None,(90,0,0))
 cyl('ferrule',(0,2.14,.215),.219,.28,silver,(90,0,0));cyl('eraser',(0,2.42,.215),.209,.29,pink,(90,0,0))
 for i in range(3):
  ring('ridge'+str(i),(0,2.043+i*.08,.215),.212,.017,'#76999D')
 for i in range(7):
  ring('binding'+str(i),(-6.12,-3.3+i*1.08,.12),.256,.036,'#29434C',(0,0,0))
 box('rubber',(3.7,2.62,.13),(1.60,.70,.25),pink,(0,0,-12))
 box('rubberband',(3.7,2.62,.14),(.74,.714,.27),cream,(0,0,-12))
 paths=[
 [(0,-2.7,0,0),(.38,-2.7,.015,-4),(.77,-2.69,0,0),(1.23,-2.64,.023,-5),(1.64,-2.62,0,0),(2.18,-2.45,.03,-5)],
 [(0,-3.9,0,0),(.52,-3.65,.018,-5),(1.07,-2.94,0,0),(1.61,-2.11,.018,-3),(2.16,-1.30,0,-4)],
 [(0,-1.35,0,-3),(.34,-1.00,.24,-15),(.84,-.49,.78,-21),(1.32,.12,1.00,-10),(1.77,.68,.84,3),(2.20,1.2,.43,10),(2.54,1.65,.06,4),(2.81,1.89,0,0),(3.10,2.00,.017,-2)],
 [(0,1.93,0,0),(.5,2.27,.012,-2),(.95,2.62,0,1),(1.34,2.76,.025,4),(1.75,2.70,0,0),(2.41,2.68,.016,-2),(3.42,2.68,0,0)]]
 p=paths[j]
 cams=[
 [(0,(.72,-3.57,2.35),(-2.50,-.03,1.36)),(2.18,(.12,-3.06,2.03),(-2.41,-.04,1.35))],
 [(0,(-1.6,-4.75,1.29),(-3.52,0,.97)),(1.05,(-1.21,-4.65,1.37),(-2.91,0,.98)),(2.16,(.35,-4.89,1.63),(-1.33,0,1.07))],
 [(0,(.07,-6.8,2.35),(-.82,0,1.12)),(1.33,(.72,-6.5,2.48),(.20,0,1.69)),(3.1,(1.81,-6.1,2.27),(1.53,0,1.03))],
 [(0,(3.2,-4.3,4.8),(1.30,-.05,.83)),(.96,(3.15,-3.68,8.1),(.98,.04,.48)),(2.1,(2.60,-3.0,13.2),(.98,.05,.22)),(3.42,(2.47,-2.9,13.45),(1.00,.03,.20))]]
 path=[{'t':t,'at':[x,0,z],'bank':b} for t,x,z,b in p]
 ops=[{'op':'keyframe','parent_empty':'bike'+str(i),'targets':kids[i:i+28],'path':path,'fps':fps,'frames':round(p[-1][0]*fps)} for i in range(0,len(kids),28)]
 ops[0]['spin']={'ids':spins,'axis':'y','deg_per_sec':(60,540,470,140)[j]}
 ck=[{'t':t,'at':list(a),'look':list(l),'fov':(39,44,41,43)[j]} for t,a,l in cams[j]]
 return {'mode':'solid','objects':o,'scene':{'ground':False,'world':{'top':'#96D9E1','horizon':'#FCDAB3','bottom':'#DCBFAB','strength':.90},'lights':[{'kind':'area','at':[-3,-5,7],'look':[0,0,.5],'color':'#FFE3BB','power':410,'size':6},{'kind':'area','at':[4,2,6],'look':[0,0,.8],'color':'#BEEEEE','power':260,'size':5}], 'camera_track':ck},'blender_ops':ops}
length=[40,40,56,62]
def call(j,job,size):
 d=build(j); (D/f'shot{j+1}.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
 t=time.time()
 if job=='proof':render_bob_photo(d,D/f'proof{j+1}.png',size=size,spp=2,frame=length[j]//2,fps=fps)
 elif job=='film':render_bob_cinema(d,D/f'shot{j+1}.mp4',size=size,spp=5,frames=length[j],fps=fps,timeout=1400)
 elif job in ['prev','prevstill']:
  script=_build_pure_bob_script(d,D,spp=2,frames=length[j] if job=='prev' else 1,fps=fps,t_override=None if job=='prev' else length[j]/fps/2)
  f=D/f'shot{j+1}.pipe'; f.write_text(script)
  cmd=[str(R/'.runtime/bob/dist/bob-linux-x86_64'),'eval','--strict','--preview','--frames',str(length[j] if job=='prev' else 1),'--fps',str(fps),'--size',size,'--render',str(D/(f'shot{j+1}.y4m' if job=='prev' else f'prev{j+1}.png')),str(f)]
  sp.run(cmd,check=True)
  if job=='prev':
   sp.run(['ffmpeg','-loglevel','error','-y','-i',str(D/f'shot{j+1}.y4m'),'-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p',str(D/f'shot{j+1}.mp4')],check=True)
 print(job,j+1,round(time.time()-t,2),flush=True)
if __name__=='__main__':
 for n in sys.argv[2].split(','):call(int(n)-1,sys.argv[1],sys.argv[3])

