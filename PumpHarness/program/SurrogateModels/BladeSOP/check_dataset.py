"""Read back via existing project postprocessor, never run a new simulation."""
import argparse,json
from pathlib import Path
from SurrogateDatasetPostprocess import postprocess_dataset_folder

def verify(case):
    case=Path(case); result=postprocess_dataset_folder(case/'dataset',grid_size=32)
    record=result.to_summary_record()
    (case/'dataset_readback.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    if not result.success: raise ValueError(record.get('errors'))
    print(json.dumps({'success':result.success,'source':record['source_kind']},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('case'); verify(p.parse_args().case)
