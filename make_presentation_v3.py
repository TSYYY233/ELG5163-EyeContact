from pathlib import Path
import json
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.enum.dml import MSO_THEME_COLOR
ROOT=Path(__file__).resolve().parent; O=ROOT/'results_v3'
load=lambda p:json.loads(p.read_text())
L=load(O/'summary.json'); C=load(O/'correction_summary.json'); A=load(O/'search_ablation.json'); E=load(O/'end_to_end.json')
V=load(ROOT/'results'/'v2_summary.json'); H=load(ROOT/'results_holdout'/'v2_summary.json')
r=Presentation();r.slide_width=Inches(13.333);r.slide_height=Inches(7.5)
NAVY=RGBColor(20,39,55);TEAL=RGBColor(0,114,125);GRAY=RGBColor(86,103,116);PALE=RGBColor(232,242,243);WHITE=RGBColor(255,255,255)
def txt(s,t,x,y,w,h,size=23,bold=False,color=NAVY):
    tf=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame
    tf.word_wrap=True;p=tf.paragraphs[0];p.text=t;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color
    return tf
def slide(title,section='ELG 5163  /  Machine Vision'):
    s=r.slides.add_slide(r.slide_layouts[6]);txt(s,section,.6,.3,12,.35,13,True,TEAL)
    txt(s,title,.6,.85,12.1,.85,32,True)
    ln=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(.6),Inches(1.8),Inches(12.1),Inches(.035));ln.fill.solid();ln.fill.fore_color.rgb=TEAL;ln.line.fill.background()
    txt(s,str(len(r.slides)).zfill(2),12.12,7.05,.6,.3,11,False,GRAY);return s
def body(s,items,x=.7,y=2.15,w=11.8,step=.93,size=23):
    for i,t in enumerate(items):txt(s,t,x,y+i*step,w,step-.06,size)
def pic(s,p,x,y,w,h=None):
    args={'width':Inches(w)}
    if h is not None:args['height']=Inches(h)
    s.shapes.add_picture(str(p),Inches(x),Inches(y),**args)
def foot(s,t):txt(s,t,.7,6.64,11.9,.4,14,False,GRAY)
def kpi(s,value,label,x,y,w=4.0):
    txt(s,value,x,y,w,.8,39,True,TEAL);txt(s,label,x,y+.86,w,.7,18,False,GRAY)
def table(s,headers,rows,x=.7,y=2.1,w=11.9,h=3.3):
    tb=s.shapes.add_table(len(rows)+1,len(headers),Inches(x),Inches(y),Inches(w),Inches(h)).table
    for j,head in enumerate(headers):
        c=tb.cell(0,j);c.text=head;c.fill.solid();c.fill.fore_color.rgb=NAVY
        for p in c.text_frame.paragraphs:p.font.name='Aptos';p.font.size=Pt(15);p.font.bold=True;p.font.color.rgb=WHITE
    for i,row in enumerate(rows,1):
        for j,val in enumerate(row):
            c=tb.cell(i,j);c.text=str(val);c.fill.solid();c.fill.fore_color.rgb=PALE if i%2 else WHITE
            for p in c.text_frame.paragraphs:p.font.name='Aptos';p.font.size=Pt(17);p.font.color.rgb=NAVY
    return tb
pct=lambda v:f'{100*v:.1f}%'
f=lambda v:f'{v:.4f}'
g=L['metrics']['original|Gradient'];q=L['metrics']['original|Fast gradient']
s=slide('Traditional Computer Vision for Eye-Contact Enhancement','ELG 5163  /  Research project')
txt(s,'Accuracy, speed and visual distortion',.7,2.25,11.8,1.0,36,True)
txt(s,'A single-camera, calibrated 2D approach',.7,3.45,11.8,.7,24,False,GRAY)
txt(s,'Course research team  |  Public edition',.7,5.35,12,.5,18)
txt(s,'University of Ottawa  •  Fall 2026',.7,6,12,.5,18,False,GRAY)
s=slide('Can a single RGB camera improve apparent eye contact?')
body(s,['Screen gaze and camera gaze differ when the webcam is above the display.','Prior gaze correction: stereo virtual-view synthesis [3] or RGB-depth 3D rendering [4].','Our scope: frontal face, small vertical offsets, no depth sensor or neural network.','Two questions: can localization be faster without losing much accuracy, and can correction preserve surrounding structures?'],step=1.03)
s=slide('A simple four-stage pipeline')
for i,t in enumerate(['1  Haar eye ROIs','2  Estimate eye centers','3  Calibrated vertical shift','4  Smooth local warp']):
    x=.7+(i%2)*6.1;y=2.25+(i//2)*1.7
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(5.8),Inches(1.2));sh.fill.solid();sh.fill.fore_color.rgb=PALE;sh.line.fill.background();txt(s,t,x+.15,y+.26,5.5,.8,23,True)
foot(s,'If two-eye detection fails, the original frame is returned. No hidden-pixel generation.')
s=slide('Five localizers, identical eye regions')
table(s,['Method','Core operation'],[['ROI center','Geometric midpoint'],['Dark centroid','Weighted mean of dark pixels'],['Projection [1]','Dark-pixel row and column sums'],['Gradient [2]','Radial gradient alignment + dark-center weight'],['Fast gradient','Same score; coarse-to-fine candidate search']],h=3.65)
foot(s,'Projection and gradient are simplified literature-inspired implementations, not exact reproductions.')
s=slide('Fast gradient: search fewer candidate locations')
# schematic grid: a schematic, not measured eye positions
for k,label in enumerate(['Exhaustive search','Coarse grid + local refinement']):
    x=.8+k*6.2;y=2.35
    txt(s,label,x,y,5.65,.6,23,True)
    for i in range(12):
        for j in range(8):
            if k==0 or (i%3==0 and j%3==0) or (4<=i<=8 and 2<=j<=6):
                d=s.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x+.25+i*.35),Inches(y+.78+j*.29),Inches(.085),Inches(.085));d.fill.solid();d.fill.fore_color.rgb=TEAL if k and 4<=i<=8 and 2<=j<=6 else GRAY;d.line.fill.background()
    txt(s,'Evaluate all grid points' if k==0 else 'Stride 3, then refine ±3 pixels',x,y+3.25,5.65,.6,20,False,GRAY)
foot(s,'Schematic only. Same scoring rule; float32 arithmetic is separately tested.')
s=slide('Experiment design: test both accuracy and coverage')
kpi(s,str(L['test_images']),'BioID test images',.75,2.15)
kpi(s,str(L['conditional_two_eye_images']),'two-eye detections',4.8,2.15)
kpi(s,pct(L['coverage']['original']),'original detection coverage',8.8,2.15)
body(s,['Worst-eye error = max(left error, right error) / annotated interocular distance.','Report both conditional success and all-input success; rejected images count as failures in the latter.','300 earlier images excluded from this test set; subject overlap may remain.'],y=4.25,step=.75,size=20)
s=slide('Gradient accuracy with much less computation')
pic(s,O/'cdf.png',.7,2.1,7.3)
kpi(s,f"{g['median_ms']/q['median_ms']:.1f}×",'faster localization median',8.4,2.2,4.2)
kpi(s,f"{(g['emax_005']-q['emax_005'])*100:.2f} pp",'conditional accuracy difference',8.4,4.15,4.2)
foot(s,f"Strict e≤0.05: exhaustive {pct(g['emax_005'])}; fast {pct(q['emax_005'])}. Identical 924 original two-eye detections.")
s=slide('Where does the speed gain come from?')
table(s,['Variant','Median ms/eye','Agreement within 1 px'],[[m,f"{z['median_ms']:.3f}",pct(z['agreement_1px'])] for m,z in A.items()],h=2.45)
body(s,['Float32 alone cuts arithmetic cost. Coarse-to-fine reduces candidate evaluations further.','The fast search is approximate; some difficult cases miss the global optimum.'],y=4.9,step=.8,size=20)
foot(s,'Ablation: 120 seeded test images, accepted eye regions, 3 timing repeats; 540 measurements per method.')
s=slide('Robustness: localization and detection are different')
pic(s,O/'robustness.png',.7,2.05,8.15)
body(s,[f"Original detection: {pct(L['coverage']['original'])}",f"Noise detection: {pct(L['coverage']['noise'])}",f"Blur detection: {pct(L['coverage']['blur'])}",'Gradient stays more accurate on the shared ROIs.'],9.0,2.35,3.65,.83,19)
foot(s,'Synthetic brightness, noise and blur. Localizers use fixed original ROIs; detector coverage is a separate test.')
s=slide('A simple detector improvement: denoise before detection')
D=load(O/'detector_preprocess.json')
table(s,['Noise input','Two-eye coverage','All-input strict success'],[[m,pct(D['noise|'+m]['coverage']),pct(D['noise|'+m]['all_input_success_005'])] for m in ['raw','Gaussian 3x3','Gaussian 5x5']],h=2.5)
body(s,['Blur only the detector input. Localize on the original noisy eye pixels.','Exploratory follow-up on the same 1,221 images, using a new noise seed.'],y=4.85,step=.78,size=21)
foot(s,'The primary comparison retains raw Haar detection. This is a follow-up, not fresh independent validation.')
s=slide('Published results provide context, not a ranking')
table(s,['Protocol','e≤0.05','e≤0.10','e≤0.25'],[['Timm & Barth [2]','82.5%','93.4%','98.0%'],['Our exhaustive, conditional',pct(g['emax_005']),pct(g['emax_010']),pct(g['emax_025'])],['Our fast, conditional',pct(q['emax_005']),pct(q['emax_010']),pct(q['emax_025'])]],h=2.6)
body(s,[f"Fast all-input e≤0.05 success: {pct(q['all_input_success_005'])}.",'Different ROI extraction, subsets and postprocessing prohibit a direct superiority claim.'],y=5.0,step=.7,size=20)
foot(s,'Timm & Barth (2011), Table 1 and Eq. 4. Our comparison uses a separate 1,221-image subset.')
s=slide('Correction: adapt the shift, constrain the deformation')
body(s,['Reference position − current position determines the requested vertical shift.','Fixed baseline: 9% of eye ROI height. V1: adaptive shift, broad smooth support.','Hard mask: same adaptive idea, abrupt boundary. V2: narrower smooth support and displacement cap.','Fast V2: identical V2 warp, faster current-frame localization.'],step=.96,size=22)
foot(s,'V2 avoids foldover in tested discrete maps; does not guarantee photorealistic eyes.')
s=slide('Real pairs: visual artifacts are part of the research')
body(s,['V1: broad deformation support may bend glasses frames.','V2: smaller smooth support and a capped displacement preserve surrounding pixels.','Original subject photographs are omitted from the public edition.'],y=2.15,step=.65,size=20)
txt(s,'V1 bends the eyeglass frame. V2 restricts deformation and visibly reduces frame bending, but moves the iris less.',.8,4.45,11.7,1.4,24,True)
foot(s,'Visual comparison omitted from public edition; reproduce locally using the original dataset.')
s=slide('Correction results: no single metric tells the whole story')
pic(s,O/'correction_proxies.png',.7,2.15,7.5)
body(s,['33 accepted pairs from 18 held-out subjects.','Both proxies decrease with correction.','Hard mask scores well numerically but visibly introduces seams.','Neither proxy is manual iris truth or a naturalness rating.'],8.45,2.35,4.15,.92,19)
foot(s,'Projection-based offset and local normalized cross-correlation use distinct image evidence; both are imperfect.')
s=slide('V2 preserves more surroundings; fast search reduces cost')
table(s,['Held-out method','Vertical proxy','Exterior change'],[['Input',f(H['modes']['none']['proxy']),f(H['modes']['none']['exterior_change'])],['V1',f(H['modes']['adaptive']['proxy']),f(H['modes']['adaptive']['exterior_change'])],['V2',f(H['modes']['conservative']['proxy']),f(H['modes']['conservative']['exterior_change'])]],h=2.25)
a=E['methods']['conservative'];b=E['methods']['fast_conservative']
kpi(s,f"{a['median_total_ms']:.1f} → {b['median_total_ms']:.1f} ms",'median still-frame pipeline time',.8,4.8,6.8)
kpi(s,str(b['successful_frames'])+'/'+str(E['input_frames']),'input frames with two eyes',8.0,4.8,4.3)
foot(s,'Timing includes detection and warp, excludes capture, disk and display. Exterior change partly follows mask size.')
s=slide('What we can and cannot conclude')
body(s,['Fast gradient maintains much of the exhaustive-search accuracy with less CPU work.','Adaptive correction improves the estimated offset in many pairs; conservative warping limits surrounding changes.','Major limits: failed eye/face detection, registration, glasses, occlusion, proxy labels and untested temporal stability.','Future work: independent manual iris annotation and actual webcam pairs; verify live performance.'],step=1.03,size=22)
s=slide('References and project contributions')
body(s,['[1] Zhou & Geng, Pattern Recognition 37(5), 1049-1056, 2004.', '[2] Timm & Barth, VISAPP, 125-130, 2011. DOI: 10.5220/0003326101250130', '[3] Criminisi et al., IEEE ICCV, 191-198, 2003.', '[4] Kuster et al., ACM TOG 31(6), Art. 174, 2012.', '[5] Smith et al., ACM UIST, 271-280, 2013 (Columbia Gaze).', '[6] BioID Face Database. [7] Viola & Jones, IJCV 57, 137-154, 2004.', 'Full DOI links and verification: REFERENCES_VERIFIED.md'],step=.65,size=17)
r.core_properties.author='Course research team'; r.core_properties.last_modified_by='Course research team'; r.save(ROOT/'ELG5163_Presentation.pptx');print('Saved',len(r.slides),'slides')
