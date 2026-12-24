from pathlib import Path
import subprocess as sp,json,hashlib,zipfile
from PIL import Image,ImageChops,ImageStat
D=Path(__file__).resolve().parent
f=D/'Хомяк-эндурист.mp4'
def capture(cmd):return sp.check_output(cmd,cwd=D)
def probe(f):return json.loads(capture(['ffprobe','-v','error','-count_frames','-show_entries','stream=codec_name,codec_type,width,height,pix_fmt,nb_read_frames,avg_frame_rate,duration:format=duration,size','-of','json',str(f)]))
info=probe(f)
s=info['streams'][0]
assert (s['codec_name'],s['width'],s['height'],s['avg_frame_rate'],s['nb_read_frames'])==('h264',720,1280,'18/1','198') and abs(float(s['duration'])-11)<.01,info
assert len(info['streams'])==1
def frames(p):
 raw=capture(['ffmpeg','-hide_banner','-v','error','-xerror','-i',str(p),'-vf','scale=72:128,format=gray','-pix_fmt','gray','-f','rawvideo','-'])
 unit=72*128;assert not len(raw)%unit
 return [Image.frombytes('L',(72,128),raw[i:i+unit]) for i in range(0,len(raw),unit)]
result={}
for i,n in enumerate((40,40,56,62)):
 fs=frames(D/f'shot{i+1}.mp4')
 assert len(fs)==n
 # Compare pictures spaced by six frames. This intentionally discounts individual Monte Carlo noise.
 diffs=[round(ImageStat.Stat(ImageChops.difference(fs[k],fs[k+6])).mean[0],2) for k in range(0,len(fs)-6,6)]
 result[f'shot{i+1}']={'frames':len(fs),'mean_luma_difference_6frames':diffs}
 assert max(diffs)>2,diffs
assert len(frames(f))==198
b=f.read_bytes();assert 0<b.find(b'moov')<b.find(b'mdat')
report={'result':info,'native_frame_motion':result,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'faststart':True,'audio':'silent by design'}
(D/'qa.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps(report,ensure_ascii=False))
(D/'README.md').write_text('''# Хомяк-эндурист
11-секундная вертикальная короткометражка. Хомяк уверен, что берёт бревно, но трасса лежит на тетрадном листе.

* Геометрия, материалы, предметная анимация и камеры: четыре самостоятельных документа Agent3D Studio, **shot1.json … shot4.json**. Bob path tracer, 720×1280 (нативно), 5 отсчётов, 18 кадров в секунду, 198 кадров. Blender и внешние модели не используются.
* make.py процедурно создаёт все модели и рендерит сцены. edit.py только монтирует готовые кадры, слегка подавляет шум и наносит авторские русские титры. Мультфильм рассчитан на просмотр без звука.
* Из корня Agent3D при текущей структуре:\n\n```sh\n.venv/bin/python renders/hamster_enduro_short/make.py film 1,2,3,4 720x1280\n.venv/bin/python renders/hamster_enduro_short/edit.py\n.venv/bin/python renders/hamster_enduro_short/qa.py\n```\n
Рядом с мастером есть QA-отчёт qa.json и контрольная раскадровка review.jpg.
''')
with zipfile.ZipFile(D/'Agent3D-Hamster-Enduro-source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ['README.md','make.py','edit.py','qa.py','overlay.ass','cut.ffconcat','qa.json']+[f'shot{i}.json' for i in range(1,5)]:
  z.write(D/name,arcname='hamster_enduro_short/'+name)

