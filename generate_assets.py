#!/usr/bin/env python3
"""Generate simple ASCII STL assets (units: millimetres)."""
from pathlib import Path
import math
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'models'; OUT.mkdir(exist_ok=True)

def normal(a,b,c):
    ux,uy,uz=[b[i]-a[i] for i in range(3)]
    vx,vy,vz=[c[i]-a[i] for i in range(3)]
    nx=uy*vz-uz*vy; ny=uz*vx-ux*vz; nz=ux*vy-uy*vx
    n=math.sqrt(nx*nx+ny*ny+nz*nz) or 1.0
    return nx/n,ny/n,nz/n

def write_stl(path, triangles, name):
    with path.open('w') as f:
        f.write(f'solid {name}\n')
        for tri in triangles:
            n=normal(*tri)
            f.write(' facet normal %.8g %.8g %.8g\n  outer loop\n' % n)
            for v in tri: f.write('   vertex %.8g %.8g %.8g\n' % tuple(v))
            f.write('  endloop\n endfacet\n')
        f.write(f'endsolid {name}\n')

def box_triangles(sx,sy,sz):
    x=sx/2; y=sy/2; z=sz/2
    v={
        'a':(-x,-y,-z),'b':(x,-y,-z),'c':(x,y,-z),'d':(-x,y,-z),
        'e':(-x,-y,z),'f':(x,-y,z),'g':(x,y,z),'h':(-x,y,z)}
    faces=[('a','d','c','b'),('e','f','g','h'),('a','b','f','e'),
           ('b','c','g','f'),('c','d','h','g'),('d','a','e','h')]
    tris=[]
    for p,q,r,s in faces:
        tris.extend([(v[p],v[q],v[r]),(v[p],v[r],v[s])])
    return tris

def cylinder_triangles(radius,height,segments=24):
    tris=[]; z0=-height/2; z1=height/2
    bottom=(0,0,z0); top=(0,0,z1)
    for i in range(segments):
        a=2*math.pi*i/segments; b=2*math.pi*(i+1)/segments
        p=(radius*math.cos(a),radius*math.sin(a),z0)
        q=(radius*math.cos(b),radius*math.sin(b),z0)
        P=(p[0],p[1],z1); Q=(q[0],q[1],z1)
        tris.extend([(bottom,q,p),(top,P,Q),(p,q,Q),(p,Q,P)])
    return tris

write_stl(OUT/'slabstone_panel.stl',box_triangles(500,500,50),'slabstone_panel')
write_stl(OUT/'wall.stl',box_triangles(1400,40,1300),'installation_wall')
write_stl(OUT/'suction_pad.stl',cylinder_triangles(35,20),'suction_pad')
write_stl(OUT/'spring_pad.stl',box_triangles(12,12,12),'spring_contact_marker')
print('Generated STL assets in',OUT)
