"""Interactive local calibration. Click lane polygons on a video frame."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',required=True);parser.add_argument('--output',default='lanes.json')
    parser.add_argument('--frame',type=int,default=0)
    args=parser.parse_args();cap=cv2.VideoCapture(args.video);cap.set(cv2.CAP_PROP_POS_FRAMES,args.frame)
    ok,frame=cap.read();cap.release()
    if not ok:raise SystemExit('Could not read video/frame')
    h,w=frame.shape[:2];scale=min(1.,1100/w,750/h);frame=cv2.resize(frame,(round(w*scale),round(h*scale)))
    h,w=frame.shape[:2];result={};points=[];title='Calibration only: click vertices, Enter to finish, Backspace to undo'
    cv2.namedWindow(title)
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:points.append((x,y))
    cv2.setMouseCallback(title,click)
    count=int(input('Number of monitored lanes (e.g. 2): '))
    if not 1<=count<=32:raise SystemExit('Choose 1–32 lanes')
    for i in range(count):
        points.clear();print(f'Lane {i+1}: click vertices clockwise on camera road region. Enter when done.')
        while True:
            image=frame.copy()
            if len(points)>1:cv2.polylines(image,[np.array(points,np.int32)],False,(162,210,69),2)
            for p in points:cv2.circle(image,p,4,(46,178,238),-1)
            cv2.imshow(title,image);key=cv2.waitKey(30)&0xff
            if key==27:cv2.destroyAllWindows();raise SystemExit('Cancelled')
            if key in (8,127) and points:points.pop()
            if key in (10,13) and len(points)>=3:
                if cv2.contourArea(np.array(points,np.int32))>100:break
        direction=input('Direction (ascending/descending): ').strip().lower()
        if direction not in ('ascending','descending'):raise SystemExit('Invalid direction; no file saved')
        capacity=float(input('Estimated passenger-car equivalents at standstill [8]: ') or '8')
        jam=float(input('Estimated raw box occupancy at standstill, percent [45]: ') or '45')
        if capacity<=0 or not 0<jam<=100:raise SystemExit('Invalid capacity or occupancy')
        result[f'lane_{i+1}']={'polygon':[[round(x/max(1,w-1),5),round(y/max(1,h-1),5)] for x,y in points],
                             'direction':direction,'capacity':capacity,'jam_occupancy':jam}
    cv2.destroyAllWindows();path=Path(args.output);path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print('Saved',path.resolve())
if __name__=='__main__':main()
