import json
import statistics
import time
import resource
from masslab import fixture,evaluate,step

def main():
    row=fixture(128,96)
    runs=[]
    for _ in range(5):
        start=time.perf_counter_ns()
        result=evaluate(row)
        runs.append(time.perf_counter_ns()-start)
    model=dict(theta=0.,velocity=0.,iteration=0)
    batch=[fixture(12,9,k) for k in range(18,22)]
    one=step(model,batch,1)
    three=step(model,batch,3)
    assert one==three
    print(json.dumps(dict(shape=[128,96],times_ns=runs,median_ns=statistics.median(runs),
                         residual=result["residual"],converged=result["converged"],
                         rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         multiprocess_exact=one==three),indent=2))

if __name__ == "__main__":
    main()
