// Kinetic study. All rotations are analytical, so time can be sampled out of order.
mat2 rotate2(float a) {
    float c=cos(a), s=sin(a);
    return mat2(c,-s,s,c);
}

vec2 closer(vec2 a,vec2 b) { return a.x<b.x ? a:b; }
float ring(vec3 p,float rad,float band,float depth) {
    vec2 d=abs(vec2(length(p.xy)-rad,p.z))-vec2(band,depth);
    return length(max(d,0.))+min(max(d.x,d.y),0.)-.018;
}
vec2 scene(vec3 p) {
    vec2 hit=vec2(length(p)-.365,1.);
    vec3 q=p;
    q.xz=rotate2(.62+iTime*1.15)*q.xz;
    q.yz=rotate2(-.56)*q.yz;
    hit=closer(hit,vec2(ring(q,1.14,.045,.092),2.));
    hit=closer(hit,vec2(ring(q,1.19,.008,.011),4.));
    hit=closer(hit,vec2(length(vec3(q.x,abs(q.y)-1.14,q.z))-.106,3.));
    q.xy=rotate2(iTime*.42+.59)*q.xy;
    q.yz=rotate2(.92+iTime*1.1)*q.yz;
    hit=closer(hit,vec2(ring(q,.895,.035,.063),3.));
    q.xz=rotate2(iTime*1.79+.62)*q.xz;
    hit=closer(hit,vec2(ring(q,.656,.023,.045),2.));
    q.xy=rotate2(-iTime*1.62-.36)*q.xy;
    hit=closer(hit,vec2(length(q-vec3(.656,0,0))-.129,1.));
    return hit;
}
vec3 normalAt(vec3 p) {
    vec2 e=vec2(.001,0.);
    return normalize(vec3(scene(p+e.xyy).x-scene(p-e.xyy).x,
                          scene(p+e.yxy).x-scene(p-e.yxy).x,
                          scene(p+e.yyx).x-scene(p-e.yyx).x));
}
vec3 studio(vec3 r) {
    vec3 c=mix(vec3(.012,.021,.042),vec3(.25,.45,.62),smoothstep(-.45,.84,r.y));
    c+=vec3(5.,4.7,4.1)*smoothstep(.85,.93,dot(r,normalize(vec3(-.6,1.,.45))));
    c+=vec3(.5,2.7,4.)*smoothstep(.85,.96,dot(r,normalize(vec3(.9,.4,-.65))));
    c+=vec3(2.,1.35,.85)*(1.-smoothstep(.001,.03,abs(r.y-.09)));
    return c;
}
vec3 trace(vec3 ro,vec3 rd) {
    float t=2.65;
    vec2 h=vec2(1.);
    for(int j=0;j<100;j++) {
        h=scene(ro+rd*t);
        if(h.x<.0007 || t>5.7) break;
        t+=h.x*.92;
    }
    if(h.x>.0007) {
        vec3 bg=mix(vec3(.007,.014,.034),vec3(.105,.235,.31),
                    exp(-5.*abs(rd.y+.13)-2.*rd.x*rd.x));
        if(rd.y<-.06) {
            vec3 floorPos=ro-rd*(ro.y+1.48)/rd.y;
            float d=length(floorPos.xz);
            bg*=1.-.83*exp(-d*d*.73);
            bg+=vec3(.42,.088,.018)*exp(-1.7*d*d);
            bg+=vec3(.08,.145,.19)*exp(-85.*abs(d-1.72));
        }
        return bg;
    }
    vec3 p=ro+rd*t, n=normalAt(p);
    vec3 refl=reflect(rd,n);
    float fresnel=pow(max(0.,1.+dot(n,rd)),4.);
    float key=max(0.,dot(n,normalize(vec3(-.5,.85,.4))));
    vec3 c=vec3(.045,.117,.18);
    if(h.y==1.) c=vec3(1.,.124,.009);
    if(h.y==3.) c=vec3(.88,.40,.10);
    if(h.y==4.) return vec3(.36,3.,4.);
    float ao=clamp(scene(p+n*.12).x/.12,.17,1.);
    vec3 coat=studio(refl);
    vec3 col=c*(.09+key*.62)+mix(c,vec3(.9),.18+.57*fresnel)*coat*.83;
    col+=vec3(1.,.19,.026)*max(0.,dot(n,-normalize(p)))*.32/(.16+dot(p,p));
    if(h.y==1.) col+=vec3(.68,.07,.006);
    return col*(.32+.68*ao);
}
void mainImage(out vec4 fragColor,in vec2 fragCoord) {
    vec3 ro=vec3(0.,.61,4.04), f=normalize(-ro);
    vec3 up=cross(vec3(1,0,0),f);
    vec3 col=vec3(0);
    for(int a=0;a<2;a++) for(int b=0;b<2;b++) {
        vec2 uv=(fragCoord+vec2(a,b)*.5-.25-.5*iResolution.xy)/iResolution.y;
        vec3 rd=normalize(1.12*f+vec3(uv.x,0.,0.)+uv.y*up);
        col+=trace(ro,rd)*.25;
    }
    col=col/(col+vec3(.74));
    fragColor=vec4(pow(col,vec3(.454545)),1.);
}
