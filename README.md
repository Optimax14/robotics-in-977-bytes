# Robotics in 977 bytes

**One 977-byte Python program that walks many different legged robots in MuJoCo.** No neural net. Claude Opus 5.6 wrote it by running it, looking at how it fell, and changing the code.

![Twelve robots walking with the same code](demo.gif)

*It was tuned on the first six robots only. The last six run the same file, unchanged.*

## The whole thing

```python
from numpy import*
from mujoco import*
G,K,O,R,U,k,j,y,z=exp(r_[*b'Jeua5(=1D']/7-9)
def f(M,d,v):
 t=d.time;c=d.subtree_com[1]*1;q=d.qvel;n=M.nv;e=q*0;H=eye(n);mj_fullM(M,d,H);m=H[0,0];H/=m;V=H[:3]@q;h=d.qfrc_bias/m;X=r_[v*tanh(t),0,0];Y=Z=[];B=d.xmat.reshape(-1,3,3);A=H[:0];o=d.xpos;D=d.contact
 if t==0:F=M.geom_bodyid[D.geom2];f.s=len({*F}),d.qpos*1,c,[(b,(p-o[b])@B[b],p-c)for b,p in zip(F,D.pos)]
 S,Q,C,P=f.s;mj_differentiatePos(M,e,1,d.qpos,Q);w=(C[2]/13)**.5
 for b,l,r in P:J=eye(3,n);p=o[b]+B[b]@l;mj_jac(M,d,J,J*0,p,b);u=-(t/w+arctan2(r[1],r[0])*S//6)%2;a=u<1<t+.5;J*=a or z*(any(abs(D.pos-p).max(1)<.04)+.3);g=c+r*[1,y*S,1]+w*(V*(u+1.5)-X);g[2]=U*C[2]*u;A=r_[A,J];Z=r_[Z,r_[2,2,1]*(j+99*a)];Y+=*a*(1-u)*O*(g-p)-R*J@q,
 W=k+1-A.any(0);W[:6]=r_[:6]//3;L=r_[H[:3],diag(W),A]
 for _ in X:x=linalg.lstsq(c_[r_[L,9*H[:6],A*0],r_[L@A.T*0,-9*A.T[:6],diag(Z)]],r_[9*(C+X*t-c)+G*(X-V),W*K*(e-.4*q),Y,-9*h[:6],Z*0])[0];Z[repeat(x[n+2::3]<0,3)]=99
 return(H@x[:n]+h-x[n:]@A)*m
```

## Run it

```sh
git clone https://github.com/Optimax14/robotics-in-977-bytes
cd robotics-in-977-bytes
pip install numpy mujoco
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
git -C mujoco_menagerie sparse-checkout set unitree_go2 unitree_g1 unitree_h1 boston_dynamics_spot anybotics_anymal_c
python run.py g1 --shove 0.5
```

**On a Mac**, use `mjpython run.py g1 --shove 0.5` instead. MuJoCo's viewer needs it there, and it comes with `pip install mujoco`.

The two `mujoco_menagerie` lines download only the five robots used here (about 200 MB instead of 2.6 GB).

Swap `g1` for `go2`, `spot`, `anymal` or `h1`. `--shove` is how hard it gets pushed, as a sudden change in speed (m/s).

## How it works

At every control step it asks one question: which joint accelerations and foot forces best keep the body balanced and moving? That is one small least-squares problem. MuJoCo gives it each robot's masses and leg geometry, which is why the same code fits different bodies. The ideas are textbook whole-body control, squeezed small.

The odd string on line 3 is nine numbers, tuned by an automatic search on six robots.

## Results

1,040 tests, picked before running any of them. **919 passed.**

| Ground | Passed |
| --- | --- |
| Flat, with shoves | 230 / 240 |
| Bumps | 195 / 200 |
| Bumps, with shoves | 192 / 200 |
| Sharp slabs | 156 / 200 |
| Sharp slabs, with shoves | 146 / 200 |

Most of the failures are the Unitree G1 on slabs (1 of 80).

**18 robots it was never tuned on: 10 walked.**

| | |
| --- | --- |
| Walked | A1, Go1, B2, A2, As2, H1-2, Booster T1, Berkeley Humanoid, Barkour v0, Barkour vB |
| Fell | ANYmal B, TALOS, OP3, Fourier N1, R1, H2, Adam Lite, Cassie |

## Limits

- Simulation only, with perfect state and a perfect model of the robot. No sensor noise or delay.
- Tested walking straight ahead only.
- `run.py` caps the torques at each robot's motor limits and covers five of the six tuned robots. The hexapod is not included.

Inspired by Jiayi Weng's [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/).
