"""Serializable inputs and conservative, auditable parameter correction."""
from copy import deepcopy
from dataclasses import dataclass, asdict
import math

@dataclass
class OperatingPoint:
    rpm: float = 210
    outlet_flow_m3_s: float = .00616069352112676
    rho: float = 10650
    mu: float = .0016
    gravity: float = 9.8
    cad_scale: float = 1000
    max_iterations: int = 600
    def validate(self):
        for k,v in asdict(self).items():
            if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or v<=0:
                raise ValueError(f'{k} must be finite and positive')
        if int(self.max_iterations)!=self.max_iterations or self.max_iterations%100:
            raise ValueError('max_iterations must be an integer multiple of 100')
        return self

@dataclass
class Rotor:
    blade_count: int = 6
    hub_radius_mm: float = 60.5
    hub_height_mm: float = 120
    lower_shape: str = 'hemisphere'
    upper_height_mm: float = 50
    shaft_length_mm: float = 230.5
    def validate(self):
        if type(self.blade_count) is not int or self.blade_count<1: raise ValueError('blade_count must be a positive integer')
        if self.lower_shape not in ('hemisphere','none'): raise ValueError('Unsupported lower fairing')
        for key in ('hub_radius_mm','hub_height_mm','upper_height_mm','shaft_length_mm'):
            v=getattr(self,key)
            if not math.isfinite(v) or v<=0: raise ValueError(key)
        if self.upper_height_mm>=self.hub_radius_mm: raise ValueError('Upper spherical cap must leave a nonzero shaft radius')
        return self

def validate_blade(document,correct=False):
    """Never modify source. Preserve endpoint values except restoring defined zero ends.

    Does not claim CAD validity: downstream solid/volume/intersection checks are required.
    """
    p=deepcopy(document); edits=[]; errors=[]
    def fix(container,key,value,path):
        if container[key]!=value:
            if correct:
                edits.append({'path':path,'before':container[key],'after':value}); container[key]=value
            else: errors.append(path)
    def finite(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    g=p.get('global_parameters',{}); layers=p.get('blade_layers',[])
    for key in ('hub_radius','shroud_radius','passage_height_H1','blade_height_H','Theta'):
        if not finite(g.get(key)) or g[key]<=0: errors.append('global_parameters.'+key)
    if not finite(g.get('z0')): errors.append('global_parameters.z0')
    if type(g.get('blade_count_N')) is not int or g['blade_count_N']<1: errors.append('blade_count_N')
    if errors: return p,edits,errors
    if g['hub_radius']>=g['shroud_radius']: errors.append('hub_radius must be below shroud_radius')
    if g['blade_height_H']>=g['passage_height_H1']: errors.append('blade_height_H must be below passage height')
    expected=2*math.pi/g['blade_count_N']
    if 'sector_angle_rad' not in g: g['sector_angle_rad']=expected
    else: fix(g,'sector_angle_rad',expected,'sector_angle_rad')
    if g['Theta']>expected: errors.append('Theta exceeds sector pitch')
    if len(layers)!=5: errors.append('Exactly five span layers required')
    for i,layer in enumerate(layers):
        prefix=f'blade_layers[{i}]'
        for key in ('theta0','h_max','t_max'):
            if not finite(layer.get(key)): errors.append(prefix+'.'+key)
        if errors: continue
        if layer['h_max']<0 or layer['t_max']<=0: errors.append(prefix+': h_max >= 0 and t_max > 0 required')
        c=layer.get('camber_ctrl',[]); knots=layer.get('thickness_knots',{}); x=knots.get('x',[]); t=knots.get('t',[])
        if len(c)!=4 or len(x)!=5 or len(t)!=5 or not all(finite(v) for v in c+x+t):
            errors.append(prefix+': expected finite 4 camber / 5 thickness controls'); continue
        for seq,name in ((c,'camber_ctrl'),(t,'thickness_knots.t')):
            for j in (0,len(seq)-1): fix(seq,j,0.,prefix+'.'+name+f'[{j}]')
        fix(x,0,0.,prefix+'.x[0]'); fix(x,4,1.,prefix+'.x[4]')
        # Keep control identities: project positions; never sort/reassign their heights.
        last=0.
        for j in range(1,4):
            v=min(max(x[j],last+.001),1-(4-j)*.001)
            fix(x,j,v,prefix+f'.x[{j}]'); last=v
        for j in range(1,4): fix(t,j,max(0.,t[j]),prefix+f'.t[{j}]')
    return p,edits,errors

def engineering_check(history,head_relative=.055,efficiency_relative=.068):
    """Estimate acceptance with explicit finite integral checks; not strict residual convergence."""
    if len(history)<3: return False,{'reason':'need three 100-step samples'}
    tail=history[-3:]
    for row in tail:
        for key in ('head_m','eta_h','mass_imbalance_rel','outlet_flow_error_rel'):
            if not isinstance(row.get(key),(int,float)) or not math.isfinite(row[key]): return False,{'reason':'missing/nonfinite integral'}
        if row['head_m']<=0 or not 0<row['eta_h']<=1: return False,{'reason':'nonphysical pump integral'}
    spread=lambda key:(max(r[key] for r in tail)-min(r[key] for r in tail))/max(abs(sum(r[key] for r in tail)/3),1e-12)
    checks={'head_range_relative':spread('head_m'),'efficiency_range_relative':spread('eta_h'),
            'mass_balance_ok':all(r['mass_imbalance_rel']<=.002 for r in tail),
            'flow_match_ok':all(r['outlet_flow_error_rel']<=.002 for r in tail),
            'acceptance_basis':'engineering_estimate'}
    return checks['head_range_relative']<=head_relative and checks['efficiency_range_relative']<=efficiency_relative and checks['mass_balance_ok'] and checks['flow_match_ok'],checks
