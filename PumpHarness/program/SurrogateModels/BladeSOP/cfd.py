"""Fluent 2020R2 adapter with bounded runs, configurable physics and automatic export."""
import hashlib,json,math,os,re,shutil,sys
from pathlib import Path
from dataclasses import asdict
from .config import OperatingPoint,engineering_check
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'fluent_pump_curves'))
from run_point import run_batch,write_json
from native_reports import parse_point

def settings_text(text,op):
    for name,value in [('density',op.rho),('viscosity',op.mu)]:
        text,n=re.subn(r'\('+name+r' \(constant \. [-+0-9.eE]+\)',f'({name} (constant . {value:.16g})',text,count=1)
        if n!=1: raise ValueError('Missing material '+name)
    return text

def reports():
    return ['/report/fluxes/mass-flow no inlet outlet () no',
        '/report/surface-integrals/flow-rate inlet outlet () total-pressure no',
        '/report/surface-integrals/flow-rate inlet outlet () z-coordinate no',
        '/report/surface-integrals/mass-weighted-avg inlet outlet () total-pressure no',
        '/report/surface-integrals/mass-weighted-avg inlet outlet () z-coordinate no',
        '/report/forces/wall-moments yes 0 0 0 0 0 1 no']

def finish(commands): return '\n'.join(commands+['(display "CODEX_BATCH_COMPLETE")','(newline)','/exit yes',''])

def run(case,op,smoke=False):
    op.validate(); case=Path(case).resolve(); out=case/'cfd'
    from .jobs import runtimes
    import run_point
    if runtimes().get('fluent_executable'): run_point.FLUENT=Path(runtimes()['fluent_executable'])
    audit=json.loads((case/'cad_audit.json').read_text(encoding='utf-8'))
    if not math.isclose(audit['scale'],op.cad_scale): raise ValueError('Operating CAD scale differs from actual geometry audit')
    if out.exists(): raise FileExistsError('CFD output exists; no implicit repeat or overwrite')
    out.mkdir(); write_json(out/'operating_input.json',asdict(op))
    work=Path(os.environ['TEMP'])/('blade_sop_'+hashlib.sha256(str(case).encode()).hexdigest()[:12])
    if work.exists(): raise FileExistsError('Existing native work directory')
    work.mkdir(); write_json(out/'status.json',{'state':'running','work':str(work),'smoke':smoke})
    try:
        shutil.copy2(case/'mesh/min_mixed_full_annulus.msh',work/'mesh.msh')
        template=(PROJECT/'fluent_pump_curves/SIMULATION_physical.set').read_text(encoding='utf-8')
        (work/'physical.set').write_text(settings_text(template,op),encoding='utf-8')
        setup=['/file/set-tui-version "20.2"','/file/read-case "mesh.msh"','/mesh/check','/mesh/quality',
            '/define/boundary-conditions/modify-zones/zone-name fluid annular_passage_solid',
            '/define/boundary-conditions/modify-zones/zone-name interior interior-annular_passage_solid',
            '/define/boundary-conditions/modify-zones/zone-type inlet pressure-inlet',
            '/define/boundary-conditions/modify-zones/zone-type outlet mass-flow-outlet',
            '/file/read-settings "physical.set"',
            f'/define/named-expressions/add rotor_omega definition "{-op.rpm*2*math.pi/60:.16g} [rad/s]" quit',
            f'/define/named-expressions/add outlet_volume_flow definition "{op.outlet_flow_m3_s:.16g} [m^3/s]" quit',
            '/define/boundary-conditions/set/fluid annular_passage_solid () mrf-motion? yes mrf-omega no "rotor_omega" mrf-x-origin no 0 mrf-y-origin no 0 mrf-z-origin no 0 quit',
            '/define/boundary-conditions/set/wall blade hub () relative? yes rotating? yes omega no 0 quit',
            '/define/boundary-conditions/set/wall shroud () relative? no rotating? yes omega no 0 quit',
            f'/define/boundary-conditions/set/mass-flow-outlet outlet () mass-flow no "outlet_volume_flow*{op.rho:.16g} [kg/m^3]" quit',
            '/define/operating-conditions/operating-density? yes 0',f'/define/operating-conditions/gravity yes 0 0 {-op.gravity:.16g}',
            '/solve/set/p-v-coupling 24',"(rpsetvar 'pseudo-transient-formulation? #t)",
            "(rpsetvar 'pseudo-auto-time-step-scale-factor 0.01)","(rpsetvar 'pressure-coupled/courant-number 5)","(rpsetvar 'mom/scheme 1)",
            '/solve/monitors/residual/check-convergence yes yes yes yes yes yes',
            '/solve/monitors/residual/convergence-criteria 0.001 0.001 0.001 0.001 0.001 0.001',
            '/solve/monitors/residual/check-convergence no no no no no no',
            '/file/write-case "setup.cas.h5"']
        text,log=run_batch(work,finish(setup),0,1)
        (out/'setup.log').write_text(text,encoding='utf-8')
        if 'non-positive volume detected' in text or 'left-handed faces detected' in text: raise ValueError('Invalid native mesh')
        # Read back persisted material rather than trusting the journal input.
        import h5py
        with h5py.File(work/'setup.cas.h5','r') as f:
            material=bytes(f['settings/Rampant Variables'][0]).decode('utf-8')
        verified={}
        for name,expected in [('density',op.rho),('viscosity',op.mu)]:
            match=re.search(r'\(lbe fluid.*?\('+name+r' \(constant \. ([-+0-9.eE]+)\)',material,re.S)
            if not match or not math.isclose(float(match[1]),expected,rel_tol=1e-10): raise ValueError('Native material mismatch: '+name)
            verified[name]=float(match[1])
        write_json(out/'material_readback.json',verified)
        history=[]; accepted=False; checks={}
        for i in range(1,2 if smoke else op.max_iterations//100+1):
            commands=['/file/set-tui-version "20.2"',f'/file/read-case "{"setup" if i==1 else "restart"}.cas.h5"']
            commands+=['/solve/initialize/hyb-initialization'] if i==1 else ['/file/read-data "restart.dat.h5"']
            commands += [f'/solve/iterate {2 if smoke else 100}']+reports()
            commands += ['/file/write-case "restart.cas.h5"'+(' yes' if i>1 else ''),'/file/write-data "restart.dat.h5"'+(' yes' if i>1 else '')]
            text,log=run_batch(work,finish(commands),i,1)
            point=parse_point(text,case=case.name,rpm=op.rpm,q_set=op.outlet_flow_m3_s,rho=op.rho,mu=op.mu,g=op.gravity,operating_density=0)
            history.append(point); accepted,checks=engineering_check(history)
            write_json(out/'result.json',{**point,'history':history,'engineering_accepted':accepted,'checks':checks,'smoke_test':smoke})
            if accepted or (out/'stop.flag').exists(): break
        commands=['/file/set-tui-version "20.2"','/file/read-case "restart.cas.h5"','/file/read-data "restart.dat.h5"',
            '/file/export/ascii "flow_field.csv" () yes absolute-pressure x-velocity y-velocity z-velocity () yes']
        run_batch(work,finish(commands),999,1)
        dataset=case/'dataset'; dataset.mkdir()
        import csv
        with (work/'flow_field.csv').open(encoding='ascii',newline='') as f:
            reader=csv.reader(f); header=[x.strip() for x in next(reader)]; count=0
            expected={'cellnumber','x-coordinate','y-coordinate','z-coordinate','absolute-pressure','x-velocity','y-velocity','z-velocity'}
            if set(header)!=expected: raise ValueError('Unexpected native field columns')
            for row in reader:
                if len(row)!=len(header) or not all(math.isfinite(float(x)) for x in row): raise ValueError('Invalid native field row')
                count+=1
        if count<1: raise ValueError('Empty field')
        for src,dst in [(work/'flow_field.csv',dataset/'flow_field.csv'),(case/'blade_params.json',dataset/'blade_params.json'),(out/'result.json',dataset/'fluent_performance.json')]: shutil.copy2(src,dst)
        write_json(dataset/'operating_conditions.json',{'rho_kg_m3':op.rho,'mu_pa_s':op.mu,'g_m_s2':op.gravity,'rated_rpm':op.rpm,
            'qv_m3_s':point['qv_m3_s'],'rated_qv_m3_s':op.outlet_flow_m3_s,'omega_rad_s':-op.rpm*2*math.pi/60,
            'rotation_origin_xyz_m':[0,0,0],'velocity_frame':'absolute','coordinates':'physical_m','pressure_kind':'absolute_static_pressure_pa',
            'operating_density_kg_m3':0,'engineering_accepted':accepted,'smoke_test':smoke,'training_eligible':accepted and not smoke,
            'source':'native_fluent','cell_count':count,'cad_scale':audit['scale'],
            'mesh_sha256':hashlib.sha256((case/'mesh/min_mixed_full_annulus.msh').read_bytes()).hexdigest(),
            'csv_sha256':hashlib.sha256((dataset/'flow_field.csv').read_bytes()).hexdigest(),
            'source_case':str(work/'restart.cas.h5'),'source_data':str(work/'restart.dat.h5')})
        from .check_dataset import verify
        verify(case)
        write_json(out/'status.json',{'state':'exported','work':str(work),'engineering_accepted':accepted,'smoke':smoke,'dataset_readback':True})
        return checks
    except Exception as e:
        write_json(out/'status.json',{'state':'failed','error':str(e),'work':str(work)}); raise
