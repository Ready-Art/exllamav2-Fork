"""Microbench: padded all_gather+trim vs allgatherv (batched NCCL p2p) for the
exact uneven prefill geometry. 4 GPUs, NCCL. Decides if removing ag_pad padding
pays before touching the fork. Run: torchrun --nproc_per_node=4 agv_micro.py"""
import os, torch, torch.distributed as dist

def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank(); world = dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    widths = [1536, 2560, 2048, 2048]
    max_w = max(widths)
    offs = [0]
    for w in widths: offs.append(offs[-1] + w)
    total = offs[-1]

    def bench(fn, n=30, warm=10):
        for _ in range(warm): fn()
        torch.cuda.synchronize(); dist.barrier()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record()
        for _ in range(n): fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / n

    for rows in (110, 1280, 2048):
        local = torch.randn(rows, widths[rank], dtype=torch.half, device=dev)
        # 1) current: pad to max_w, all_gather, trim+cat
        padded = torch.zeros(rows, max_w, dtype=torch.half, device=dev)
        parts = [torch.empty_like(padded) for _ in range(world)]
        def cur():
            padded.zero_(); padded[:, :widths[rank]] = local
            dist.all_gather(parts, padded)
            return torch.cat([parts[d][:, :widths[d]] for d in range(world)], dim=1)
        t_cur = bench(cur)
        # 2) allgatherv via batch_isend_irecv into a (rows,total) output
        out = torch.empty(rows, total, dtype=torch.half, device=dev)
        rbuf = [torch.empty(rows, widths[p], dtype=torch.half, device=dev) for p in range(world)]
        lc = local.contiguous()
        def agv():
            out[:, offs[rank]:offs[rank]+widths[rank]] = local
            ops = []
            for p in range(world):
                if p == rank: continue
                ops.append(dist.P2POp(dist.isend, lc, p))
                ops.append(dist.P2POp(dist.irecv, rbuf[p], p))
            for req in dist.batch_isend_irecv(ops): req.wait()
            for p in range(world):
                if p != rank: out[:, offs[p]:offs[p]+widths[p]] = rbuf[p]
            return out
        t_agv = bench(agv)
        # correctness
        ref = cur(); got = agv()
        ok = torch.equal(ref, got)
        if rank == 0:
            print(f"rows={rows:5d} padded_ag={t_cur:7.3f}ms  allgatherv={t_agv:7.3f}ms  "
                  f"speedup={t_cur/t_agv:5.2f}x  equal={ok}", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()