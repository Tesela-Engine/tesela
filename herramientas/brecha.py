"""Razones Tesela/rival por modelo y media geométrica, desde evidencia/modelos/velocidad.json (salida de modelos_velocidad.py)."""
import json,math,sys
d=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'evidencia/modelos/velocidad.json',encoding='utf-8'))
def gm(v): return math.exp(sum(map(math.log,v))/len(v)) if v else float('nan')
for h in ('1h','8h'):
    pares={'bf/ov':('motorbf_ms','ov_ms'),'f32/ov32':('motor_ms','ov32_ms'),'f32/ort':('motor_ms','ort_ms'),'bf/ort':('motorbf_ms','ort_ms')}
    for et,(a,b) in pares.items():
        r={m:d[m][h][a]/d[m][h][b] for m in d if h in d[m] and d[m][h].get(a) and d[m][h].get(b)}
        g=sum(1 for x in r.values() if x<1)
        top=sorted(r.items(),key=lambda t:-t[1])[:8]
        print(h,et,'n',len(r),'gana',g,'gm',round(gm(list(r.values())),3),' '.join(f'{m[:14]}={x:.2f}' for m,x in top))
    # variabilidad OV
    print(h,'OV spread>1.25:',' '.join(m[:14] for m in d if h in d[m] and d[m][h].get('ov_rondas') and max(d[m][h]['ov_rondas'])/min(d[m][h]['ov_rondas'])>1.25))
