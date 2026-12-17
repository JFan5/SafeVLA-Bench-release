"""Scheduler allocation identity shared by evaluation controllers and workers."""

import os


def scheduler_allocation():
    if os.environ.get("SLURM_JOB_ID"):
        return {"scheduler": "slurm", "scheduler_job_id": os.environ["SLURM_JOB_ID"],
                "slurm_job_id": os.environ["SLURM_JOB_ID"]}
    job_id = os.environ.get("JOB_ID", "")
    if job_id.isdigit() and os.environ.get("ENVIRONMENT") == "BATCH" and os.environ.get("SGE_ROOT"):
        return {"scheduler": "sge", "scheduler_job_id": job_id, "sge_job_id": job_id,
                "sge_task_id": os.environ.get("SGE_TASK_ID", "undefined"),
                "queue": os.environ.get("QUEUE"), "slots": int(os.environ.get("NSLOTS", "1")),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    raise RuntimeError("GPU evaluation requires a Slurm or SGE compute allocation on a compute node; "
                       "GPU execution is forbidden on login nodes")
