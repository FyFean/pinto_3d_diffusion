import json
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
out=Path('prediction_analysis'); out.mkdir(exist_ok=True)
try:
 import cv2
 cap=cv2.VideoCapture('diffusion_3d_volume.mp4')
 n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
 print('VIDEO',n,fps,cap.get(3),cap.get(4))
 tiles=[]
 for i in np.linspace(0,n-1,12,dtype=int):
  cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,f=cap.read()
  if ok:
   im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); im.thumbnail((640,420))
   tile=Image.new('RGB',(640,450),'white'); tile.paste(im,(0,25)); ImageDraw.Draw(tile).text((10,5),f'Frame {i}, video {i/fps:.2f}s',fill='black'); tiles.append(tile)
 sheet=Image.new('RGB',(640*3,450*4),'white')
 for j,t in enumerate(tiles): sheet.paste(t,((j%3)*640,(j//3)*450))
 sheet.save(out/'sequence.jpg')
 cap.release()
except ImportError as e: print(e)
nb=json.loads(Path('eval_3d_notebook.ipynb').read_text(encoding='utf-8'))
for i,c in enumerate(nb['cells']):
 s=''.join(c.get('source',[]))
 if any(k in s for k in ['mp4','FuncAnimation']): print('CELL',i,s[:14000])
for p in Path('numpy_data').glob('*ADJUSTED_BC*'):
 a=np.load(p,mmap_mode='r'); print('ARRAY',p,a.shape,a.dtype,float(a.min()),float(a.max()))
base='numpy_data/32x32x32_dataset_t_do_06_60_timesteps_40_examples_ADJUSTED_BC_COORDS'
u=np.load(base+'.npy').reshape(60,32,32,32).astype(float)
g=np.load(base+'_gt_ic_sample_1.npy').reshape(32,32,32).astype(float)
dx=1/31; times=np.linspace(0,.6,60)
w=np.ones(32); w[[0,-1]]=.5
weights=w[:,None,None]*w[None,:,None]*w[None,None,:]*dx**3
mass=(u*weights).sum((1,2,3)); mg=(g*weights).sum()
print('GT',g.min(),g.max(),mg,'IC RMSE',np.sqrt(np.mean((u[0]-g)**2)),'relL2',np.linalg.norm(u[0]-g)/np.linalg.norm(g))
print('t,min,max,mass,mass/GT,negative_fraction,energy')
for i in [0,5,11,16,21,27,32,37,43,48,53,59]:
 print(i, times[i], u[i].min(),u[i].max(),mass[i],mass[i]/mg,np.mean(u[i]<0),(u[i]**2*weights).sum())
print('mass range',mass.min(),mass.max(),'max increases',np.sum(np.diff(u.max((1,2,3)))>0))
print('GT peak coord',np.unravel_index(g.argmax(),g.shape))
for i in [0,30,59]: print('peak coord',i,np.unravel_index(u[i].argmax(),g.shape))
np.savetxt(out/'metrics.csv',np.column_stack((times,u.min((1,2,3)),u.max((1,2,3)),mass,np.mean(u<0,axis=(1,2,3)))),delimiter=',',header='time,min,max,mass,negative_fraction')
# Continuum zero-Neumann reference using trapezoidal cosine expansion on this grid.
x=np.linspace(0,1,32); C=np.cos(np.pi*x[:,None]*np.arange(32)[None,:]); norms=np.ones(32)*2; norms[[0,-1]]=1
A=np.einsum('ia,jb,kc,ijk,i,j,k->abc',C,C,C,g,w,w,w,optimize=True)*(dx**3)*norms[:,None,None]*norms[None,:,None]*norms[None,None,:]
lam=np.arange(32)**2; rates=.1*np.pi**2*(lam[:,None,None]+lam[None,:,None]+lam[None,None,:])
for i in [0,10,30,59]:
 ref=np.einsum('ia,jb,kc,abc->ijk',C,C,C,A*np.exp(-rates*times[i]),optimize=True)
 print('REFERENCE',i,'range',ref.min(),ref.max(),'relL2',np.linalg.norm(u[i]-ref)/np.linalg.norm(ref),'RMSE',np.sqrt(np.mean((u[i]-ref)**2)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(3,4,figsize=(13,9),layout='constrained')
z=int(np.unravel_index(g.argmax(),g.shape)[2])
for j,i in enumerate([0,10,30,59]):
 ref=np.einsum('ia,jb,kc,abc->ijk',C,C,C,A*np.exp(-rates*times[i]),optimize=True)
 for r,arr in enumerate([u[i],ref,u[i]-ref]):
  im=axs[r,j].imshow(arr[:,:,z],origin='lower',vmin=-1 if r==2 else 0,vmax=1,cmap='coolwarm' if r==2 else 'viridis')
  axs[r,j].set_title(f'{["Prediction","Neumann reference","Prediction - reference"][r]}, t={times[i]:.3f}')
  fig.colorbar(im,ax=axs[r,j],shrink=.7)
fig.suptitle(f'Fixed-scale slice through initial peak (z index {z}); D=0.1')
fig.savefig(out/'comparison.png',dpi=130);plt.close(fig)
