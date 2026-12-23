"""Hypotheses are independent workers; divide the holder's CPU threads."""
import os


def configure(args,project):
    count=getattr(args,'hypothesis_parallel',None) or project.s.get('hypothesis_parallel') or 3
    if not 1<=int(count)<=3:raise ValueError('hypothesis parallelism must be 1..3')
    count=int(count)
    project.s['hypothesis_parallel']=count;project.save()
    os.environ['DRAFT_PARALLEL']=str(count)
    os.environ['HYPOTHESIS_PARALLEL']=str(count)
    os.environ['REPAIR_PARALLEL']='2'
    os.environ['PARAM_PARALLEL']='6'
    os.environ['ABC_FRAME_PARALLEL']='3'
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['WORKFLOW_CPU_THREADS']=str(max(1,int(os.environ.get('SLURM_CPUS_PER_TASK','3'))//count))
    return count
