"""Six reproducible Lorentz-force experiments in uniform prescribed fields."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.constants import elementary_charge as e, electron_mass as me, atomic_mass

B0 = 1e-3
V0 = 1e6
ARGON_MASS = 39.948 * atomic_mass - me


def save_csv(path, header, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def setup(root):
    root = Path(root)
    (root / 'figures').mkdir(parents=True, exist_ok=True)
    (root / 'results').mkdir(parents=True, exist_ok=True)
    return root


def rhs(state, q, m, E, B):
    v = state[3:]
    return np.concatenate((v, q/m * (E + np.cross(v, B))))


def solve(q, m, E, B, v0, duration, n=1001, max_step=np.inf):
    t = np.linspace(0, duration, n)
    s0 = np.r_[np.zeros(3), v0]
    out = solve_ivp(lambda t, s: rhs(s, q, m, E, B), (0, duration), s0,
                    t_eval=t, rtol=1e-9, atol=1e-12, max_step=max_step)
    if not out.success:
        raise RuntimeError(out.message)
    return t, out.y.T


def write_trajectory(root, name, t, s, exact):
    save_csv(root/'results'/f'{name}.csv',
             ['time_s','x_m','y_m','z_m','vx_m_per_s','vy_m_per_s','vz_m_per_s',
              'exact_x_m','exact_y_m','exact_z_m'], np.column_stack((t,s,exact)))


def save_plot(root, name, fig):
    fig.tight_layout()
    fig.savefig(root/'figures'/f'{name}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def magnetic_exact(t, q, m, v, B):
    # Signed orientation: electron curves toward +y for B along +z.
    w = abs(q)*B/m
    r = v/w
    return np.column_stack((r*np.sin(w*t), -np.sign(q)*r*(1-np.cos(w*t)), np.zeros_like(t)))


def plot_xy(root, name, title, s, exact, swapped=False):
    i,j = (1,0) if swapped else (0,1)
    labels = 'XYZ'
    fig, ax = plt.subplots(figsize=(8,4.6) if swapped else (6,5.5))
    ax.plot(s[:,i]*1e3,s[:,j]*1e3, lw=2.2, label='Numerical')
    ax.plot(exact[:,i]*1e3,exact[:,j]*1e3,'--',lw=1.2,label='Analytical')
    ax.scatter(0,0,c='red',s=25,label='Start',zorder=5)
    if swapped:
        ax.scatter(s[-1,i]*1e3,s[-1,j]*1e3,c='green',s=25,label='End',zorder=5)
    ax.set(xlabel=f'{labels[i]} position (mm)',ylabel=f'{labels[j]} position (mm)',title=title)
    ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.35)
    if swapped:
        ax.set_ylim(-20, 12)
        ax.legend(loc='upper center', ncol=4, fontsize=8)
    else:
        ax.legend(fontsize=8)
    save_plot(root,name,fig)


def case1(root):
    w=e*B0/me; T=2*np.pi/w; r=V0/w
    t,s=solve(-e,me,np.zeros(3),np.array([0,0,B0]),np.array([V0,0,0]),2*T,max_step=T/100)
    exact=magnetic_exact(t,-e,me,V0,B0)
    write_trajectory(root,'01_magnetic',t,s,exact)
    plot_xy(root,'01_magnetic','Electron in a uniform magnetic field',s,exact)
    rnum=np.ptp(s[:,1])/2
    err=abs(rnum-r)/r*100
    assert err<1e-4
    return [('magnetic','radius_mm',r*1e3,rnum*1e3),('magnetic','radius_error_pct',0,err),('magnetic','cyclotron_period_ns',T*1e9,'')]


def case2(root):
    E=np.array([1000.,0,0]); a=-e*E[0]/me
    t,s=solve(-e,me,E,np.zeros(3),np.array([0,V0,0]),20e-9,n=1000)
    exact=np.column_stack((.5*a*t**2,V0*t,np.zeros_like(t)))
    write_trajectory(root,'02_electric',t,s,exact)
    plot_xy(root,'02_electric','Electron in a uniform electric field',s,exact)
    assert np.max(np.abs(s[:,:3]-exact))<1e-9
    return [('electric','final_x_mm',exact[-1,0]*1e3,s[-1,0]*1e3),('electric','final_y_mm',exact[-1,1]*1e3,s[-1,1]*1e3),('electric','final_vx_m_per_s',a*t[-1],s[-1,3])]


def case3(root):
    w=e*B0/me; T=2*np.pi/w; r=V0/w; vz=5e5
    t,s=solve(-e,me,np.zeros(3),np.array([0,0,B0]),np.array([V0,0,vz]),3*T,n=1501,max_step=T/100)
    exact=magnetic_exact(t,-e,me,V0,B0); exact[:,2]=vz*t
    write_trajectory(root,'03_helical',t,s,exact)
    fig=plt.figure(figsize=(6.5,6.5)); ax=fig.add_subplot(111,projection='3d')
    ax.plot(*(s[:,:3].T*1e3),label='Numerical trajectory',lw=1.9)
    ax.scatter(0,0,0,c='red',s=30,label='Start')
    ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='3D helical electron motion')
    ax.set_box_aspect([1,1,2.2]); ax.view_init(elev=20,azim=-55); ax.legend(loc='upper left',fontsize=8)
    save_plot(root,'03_helical',fig)
    speed=np.linalg.norm(s[:,3:],axis=1); rnum=np.ptp(s[:,1])/2; pnum=s[-1,2]/3
    err=np.max(np.abs(speed-speed[0]))/speed[0]*100
    assert abs(pnum-vz*T)<1e-9 and err<1e-4
    return [('helical','radius_mm',r*1e3,rnum*1e3),('helical','pitch_mm',vz*T*1e3,pnum*1e3),('helical','final_z_mm',vz*3*T*1e3,s[-1,2]*1e3),('helical','max_speed_error_pct',0,err)]


def case4(root):
    E=np.array([1000.,0,0]); B=np.array([0,0,B0]); w=e*B0/me; T=2*np.pi/w; U=E[0]/B0
    t,s=solve(-e,me,E,B,np.zeros(3),3*T,n=1501,max_step=T/100)
    exact=np.column_stack((-U/w*(1-np.cos(w*t)), U/w*np.sin(w*t)-U*t,np.zeros_like(t)))
    write_trajectory(root,'04_exb',t,s,exact)
    plot_xy(root,'04_exb','Electron in crossed electric and magnetic fields',s,exact,swapped=True)
    vd=np.cross(E,B)/B0**2; vn=s[-1,:3]/t[-1]
    err=np.linalg.norm(vn-vd)/np.linalg.norm(vd)*100
    assert err<1e-4
    return [('exb','drift_y_m_per_s',vd[1],vn[1]),('exb','final_y_mm',exact[-1,1]*1e3,s[-1,1]*1e3),('exb','drift_vector_error_pct',0,err)]


def case5(root):
    K=3*e; B=np.array([0,0,B0]); E=np.array([1.,0,0]); out=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,(name,q,m,scale,unit) in zip(axes,[('electron',-e,me,1e3,'mm'),('argon_ion',e,ARGON_MASS,1,'m')]):
        v=np.sqrt(2*K/m); w=abs(q)*B0/m; T=2*np.pi/w; r=v/w
        t,s=solve(q,m,np.zeros(3),B,np.array([v,0,0]),2*T,max_step=T/100)
        exact=magnetic_exact(t,q,m,v,B0)
        write_trajectory(root,'05_'+name,t,s,exact)
        rnum=np.ptp(s[:,1])/2
        td,sd=solve(q,m,E,B,np.zeros(3),2*T,max_step=T/100)
        U=E[0]/B0
        xd=np.sign(q)*U/w*(1-np.cos(w*td)); yd=U/w*np.sin(w*td)-U*td
        ed=np.column_stack((xd,yd,np.zeros_like(td)))
        write_trajectory(root,'05_'+name+'_drift',td,sd,ed)
        vn=sd[-1,:3]/td[-1]; vd=np.cross(E,B)/B0**2
        ax.plot(s[:,0]*scale,s[:,1]*scale,lw=2)
        ax.scatter(0,0,c='red',s=25,label='Start')
        ax.set(title=name.replace('_',' ').capitalize(),xlabel=f'X ({unit})',ylabel=f'Y ({unit})')
        ax.set_aspect('equal',adjustable='box'); ax.grid(alpha=.35); ax.legend(fontsize=8)
        assert abs(rnum-r)/r<1e-6 and np.linalg.norm(vn-vd)/1000<1e-6
        out.extend([(name,'mass_kg',m,''),(name,'initial_speed_m_per_s',v,''),(name,'radius_m',r,rnum),(name,'period_s',T,''),(name,'radius_error_pct',0,abs(rnum-r)/r*100),(name,'drift_y_m_per_s',vd[1],vn[1])])
    fig.suptitle('Electron and argon ion at equal kinetic energy (3 eV)')
    save_plot(root,'05_species',fig)
    return out


def rk4(state, dt, q, m, E, B):
    f=lambda s: rhs(s,q,m,E,B)
    k1=f(state); k2=f(state+dt*k1/2); k3=f(state+dt*k2/2); k4=f(state+dt*k3)
    return state+dt*(k1+2*k2+2*k3+k4)/6


def case6(root):
    E=np.zeros(3); B=np.array([0,0,B0]); w=e*B0/me; T=2*np.pi/w; r=V0/w
    rows=[]
    for n in [10,20,40,80,160,320]:
        dt=T/n; t=np.arange(3*n+1)*dt; s=np.zeros((len(t),6)); s[0,3]=V0
        for i in range(len(t)-1): s[i+1]=rk4(s[i],dt,-e,me,E,B)
        exact=magnetic_exact(t,-e,me,V0,B0)
        pos=np.max(np.linalg.norm(s[:,:3]-exact,axis=1))/r
        ke=.5*me*np.sum(s[:,3:]**2,axis=1)
        en=np.max(np.abs(ke-ke[0]))/ke[0]
        rows.append([n,dt,pos,pos*100,en*100])
    a=np.array(rows); order=np.polyfit(np.log(a[:,1]),np.log(a[:,2]),1)[0]
    save_csv(root/'results'/'06_convergence.csv',['steps_per_period','dt_s','normalized_position_error','position_error_pct','energy_error_pct'],rows)
    fig,ax=plt.subplots(1,2,figsize=(10,4.1))
    ax[0].loglog(a[:,1]*1e9,a[:,2],'o-',label='RK4 error'); ax[0].loglog(a[:,1]*1e9,a[-1,2]*(a[:,1]/a[-1,1])**4,'--',label='Fourth-order reference')
    ax[0].set(xlabel='Time step (ns)',ylabel='Normalized position error',title='RK4 convergence'); ax[0].legend(fontsize=8)
    ax[1].loglog(a[:,1]*1e9,a[:,4],'o-'); ax[1].set(xlabel='Time step (ns)',ylabel='Maximum energy error (%)',title='Kinetic energy conservation')
    for p in ax: p.grid(True,which='both',alpha=.3)
    save_plot(root,'06_convergence',fig)
    assert 3.9<order<4.1 and a[-1,4]<a[0,4]
    return [('rk4','observed_position_order',4,order),('rk4','finest_position_error_pct',0,a[-1,3]),('rk4','finest_energy_error_pct',0,a[-1,4])]


def main(root):
    root=setup(root); rows=[]
    for fn in (case1,case2,case3,case4,case5,case6):
        data=fn(root); rows.extend(data)
        print(f'{fn.__name__}: validation passed')
    save_csv(root/'results'/'summary.csv',['case','metric','theoretical','simulated'],rows)
    print('All six cases completed; figures and results saved.')
    return rows


if __name__ == '__main__':
    main(Path(__file__).resolve().parent)
