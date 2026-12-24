from pathlib import Path
import subprocess as sp
D=Path(__file__).resolve().parent
ass=r'''[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Line,Noto Sans Black,62,&H00FCF5EA,&H00FCF5EA,&H002C2123,&H5022191B,-1,0,0,0,100,100,0,0,1,4,2,8,42,42,82,1
Style: Call,Noto Sans Black,90,&H0065E7FF,&H0065E7FF,&H002C2123,&H402C2123,-1,-1,0,0,100,100,1,0,1,5,3,8,38,38,88,1
Style: Tag,DejaVu Sans,26,&H00F3F4DC,&H00F3F4DC,&H002C2123,&H002C2123,-1,0,0,0,100,100,2,0,3,6,0,8,18,18,52,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:02.22,Tag,,0,0,0,,{\an8\pos(360,64)}ХОМЯК-ЭНДУРИСТ
Dialogue: 1,0:00:00.00,0:00:02.22,Line,,0,0,0,,{\pos(360,120)\fscx94\fscy94\t(0,130,\fscx100\fscy100)}Бревно?{\c&H65E7FF&}\NС ходу возьму.
Dialogue: 1,0:00:02.28,0:00:04.25,Call,,0,0,0,,{\pos(348,111)\frz-4\fscx84\fscy84\t(0,140,\fscx108\fscy108)\t(145,260,\fscx100\fscy100)}ГАЗЯВА!
Dialogue: 1,0:00:05.06,0:00:06.18,Call,,0,0,0,,{\pos(360,118)\frz5\fscx62\fscy62\t(0,140,\fscx110\fscy110)\t(150,250,\fscx100\fscy100)}ХОП!
Dialogue: 1,0:00:07.62,0:00:08.90,Line,,0,0,0,,{\pos(360,113)}Мам, я в эндуро!
Dialogue: 0,0:00:08.94,0:00:11.00,Tag,,0,0,0,,{\pos(360,62)}МАМА, ИЗ КУХНИ:
Dialogue: 1,0:00:08.94,0:00:11.00,Line,,0,0,0,,{\pos(360,118)\fscx94\fscy94\t(0,120,\fscx100\fscy100)}Положи {\c&H65E7FF&}карандаш{\c&HFCF5EA&}\Nна место.
'''
(D/'overlay.ass').write_text(ass)
(D/'cut.ffconcat').write_text('ffconcat version 1.0\n'+''.join(f"file shot{i}.mp4\n" for i in range(1,5)))
out=D/'Хомяк-эндурист.mp4'
def run(cmd):sp.run(cmd,check=True,cwd=D)
run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i','cut.ffconcat','-an','-vf','hqdn3d=1.6:1.5:2:2,setsar=1,ass=overlay.ass','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-r','18','-frames:v','198','-movflags','+faststart',str(out)])
run(['ffmpeg','-hide_banner','-loglevel','error','-xerror','-i',str(out),'-f','null','-'])
run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(out),'-vf',r"select='eq(n,7)+eq(n,37)+eq(n,52)+eq(n,76)+eq(n,90)+eq(n,105)+eq(n,142)+eq(n,176)+eq(n,196)',scale=180:320,tile=3x3",'-frames:v','1','review.jpg'])

