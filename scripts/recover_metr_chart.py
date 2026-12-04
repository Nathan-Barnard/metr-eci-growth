"""Recover the 16 filled AECI frontier markers from METR's published chart."""
from pathlib import Path
from datetime import datetime,timedelta
import argparse,hashlib,json,subprocess
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
ROOT=Path(__file__).resolve().parents[1]
EPOCH=datetime(2025,1,1)
BREAK=(datetime(2025,10,7)-EPOCH).days
def components(mask, min_area=3, max_area=1000):
    labels,n=ndimage.label(mask,np.ones((3,3)))
    result=[]
    for i,sl in enumerate(ndimage.find_objects(labels),1):
        yy,xx=np.where(labels[sl]==i)
        if min_area <= len(xx) <= max_area:
            result.append({'x':float(xx.mean()+sl[1].start), 'y':float(yy.mean()+sl[0].start),
                           'area':len(xx), 'width':sl[1].stop-sl[1].start,
                           'height':sl[0].stop-sl[0].start})
    return result

def tick_centres(projection, start, threshold):
    labs,n=ndimage.label(projection>=threshold)
    return [float(np.arange(start,start+len(projection))[sl[0]].mean())
            for sl in ndimage.find_objects(labs)]

def pixel_to_values(points, x_ticks, y_ticks, y_values, source, row, col):
    x_2025,x_2026=x_ticks
    score_slope,score_intercept=np.polyfit(y_ticks,y_values,1)
    for p in points:
        p.update({'row':row,'column':col,'source':source,
                  'day':(p['x']-x_2025)*365/(x_2026-x_2025),
                  'score':float(score_intercept+score_slope*p['y'])})
        p['date']=(EPOCH+timedelta(days=p['day'])).date().isoformat()
    return sorted(points,key=lambda p:(p['day'],p['score']))

def slope_fit(points):
    t=np.array([p['day'] for p in points])/365.25
    y=np.array([p['score'] for p in points])
    design=np.column_stack([np.ones_like(t),t,np.maximum(t-BREAK/365.25,0)])
    coef=np.linalg.lstsq(design,y,rcond=None)[0]
    return {'pre_slope_per_year':float(coef[1]),'post_slope_per_year':float(coef[1]+coef[2]),
            'slope_ratio':float((coef[1]+coef[2])/coef[1])}

def high_resolution(filename, row, col):
    a=np.array(Image.open(SOURCES/filename).convert('RGB')).astype(int)
    gmask=(a.max(2)<235)&(np.ptp(a,axis=2)<16)
    xa=110+np.argmax(gmask[420:1200,110:125].sum(0))
    ya=1200+np.argmax(gmask[1200:1400,xa+5:1810].sum(1))
    yticks=tick_centres(gmask[350:ya-3,xa-10:xa-1].sum(1),350,3)
    xticks=tick_centres(gmask[ya+1:ya+10,xa+10:1810].sum(0),xa+10,3)
    main=filename=='metr-main.png'
    year_ticks=[xticks[3],xticks[7]] if main else [xticks[2],xticks[6]]
    yvalues=np.arange(190 if main else 180,110 if main else 120,-10)
    r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    masks={'Anthropic public':(g-r>25)&(g-b>12)&(r<180),
           'Anthropic internal':(r-g>40)&(g-b>15)&(r>150),
           'Other developer':(r>=115)&(r<=155)&(g-r>=2)&(g-r<=8)&(b-r>=-1)&(b-r<=6)}
    points=[]
    for kind,mask in masks.items():
        if main and kind=='Other developer':continue
        for p in components(mask,200 if main else 40,400):
            if not (xa+5<p['x']<1810 and 350<p['y']<ya-3):continue
            if p['width']>22 or p['height']>22:continue
            p['kind']=kind
            points.append(p)
    return pixel_to_values(points,year_ticks,yticks,yvalues,filename,row,col), {'x_ticks_2025_2026':year_ticks,'y_tick_pixels':yticks,'y_tick_values':yvalues.tolist()}

def main():
    global SOURCES
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path)
    args=parser.parse_args()
    record=json.loads((ROOT/'data/metr-chart-calibration.json').read_text())
    image=args.image or ROOT/'.cache/metr-source/metr-main.png'
    if not image.exists():
        image.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['curl','--fail','--location','--silent','--show-error',record['source_url'],'--output',str(image)],check=True)
    assert hashlib.sha256(image.read_bytes()).hexdigest()==record['source_sha256'], 'Source image changed; review its calibration.'
    SOURCES=image.parent
    points,cal=high_resolution(image.name,0,0)
    frame=pd.DataFrame(points)
    expected=pd.read_csv(ROOT/'data/metr-chart-points.csv')
    assert len(frame)==16
    assert frame.kind.value_counts().to_dict()=={'Anthropic public':9,'Anthropic internal':7}
    for name in ['day','score','x','y']:
        np.testing.assert_allclose(frame[name],expected[name],atol=1e-10)
    fits=slope_fit(points)
    assert abs(fits['slope_ratio']-record['reported_slope_ratio'])<.01
    result={'points':len(frame),'public':9,'internal':7,**fits,'source_sha256':record['source_sha256']}
    frame.to_csv(ROOT/'results/recovered-metr-points.csv',index=False)
    (ROOT/'results/metr-extraction-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
