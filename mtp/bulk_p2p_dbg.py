"""Minimal bulk-P2P localizer: raw p2p_memcpy visibility + ag_large tiny case."""
import os
import torch
import torch.distributed as dist


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    from exllamav2.p2p_comm import P2PComm
    from exllamav2.ext import exllamav2_ext as ext_c
    p2p = P2PComm(rank, world)
    dist.barrier()
    assert p2p.enabled

    # 1) raw memcpy: rank 0 writes a pattern into every peer's large arena.
    assert p2p._ensure_large(0, 1 << 20)
    base = p2p._large[0].data_ptr()
    peers = p2p._peer_large[0]
    pat = torch.full((1024,), float(rank + 1), dtype=torch.half, device=dev)
    for p in range(world):
        ext_c.p2p_memcpy(peers[p] + 4096, pat.data_ptr(), 2048)
    torch.cuda.synchronize(dev)
    dist.barrier()
    got = p2p._large[0][4096:4096 + 2048].view(torch.half)
    ok = bool((got == float(rank + 1)).all())
    print(f"[bulk-dbg] rank {rank} raw-memcpy self-read: {'OK' if ok else 'BAD ' + str(got[:8].tolist())}", flush=True)
    # each rank reads what rank 0 wrote at offset 8192
    if rank == 0:
        for p in range(world):
            ext_c.p2p_memcpy(peers[p] + 8192, pat.data_ptr(), 2048)
    torch.cuda.synchronize(dev)
    dist.barrier()
    got2 = p2p._large[0][8192:8192 + 2048].view(torch.half)
    ok2 = bool((got2 == 1.0).all())
    print(f"[bulk-dbg] rank {rank} rank0-write read: {'OK' if ok2 else 'BAD ' + str(got2[:8].tolist())}", flush=True)

    # 2) ag_large tiny: R=2, widths [4,4,4,4] (world4)
    uw = [4] * world
    R = 2
    sh = torch.full((R, 4), float((rank + 1) * 10), dtype=torch.half, device=dev)
    out = p2p.ag_large(sh, R, uw)
    exp = torch.cat([torch.full((R, 4), float((p + 1) * 10), dtype=torch.half, device=dev)
                     for p in range(world)], dim=1)
    ok3 = out is not None and torch.equal(out, exp)
    print(f"[bulk-dbg] rank {rank} ag_large tiny: {'OK' if ok3 else 'BAD got=' + str(out.tolist())}", flush=True)

    # 3) ag_large R=512 uneven (the failing shape)
    uw = [64 + 16 * (p % 3) for p in range(world)]
    R = 512
    sh = torch.full((R, uw[rank]), float((rank + 1) * 7), dtype=torch.half, device=dev)
    out = p2p.ag_large(sh, R, uw)
    offs = [0]
    for w in uw:
        offs.append(offs[-1] + w)
    exp = torch.empty((R, offs[-1]), dtype=torch.half, device=dev)
    for p in range(world):
        exp[:, offs[p]:offs[p + 1]].fill_(float((p + 1) * 7))
    if out is None or torch.equal(out, exp):
        print(f"[bulk-dbg] rank {rank} ag_large 512: OK", flush=True)
    else:
        ne = (out != exp)
        idx = ne.nonzero()[0].tolist()
        print(f"[bulk-dbg] rank {rank} ag_large 512: BAD n={int(ne.sum())} first={idx} "
              f"got={out[idx[0], idx[1]].item()} exp={exp[idx[0], idx[1]].item()} "
              f"row0blocks={[out[0, offs[p]].item() for p in range(world)]}", flush=True)
    # 4) fp32 ag_large (seqpar residual stream is fp32)
    sh32 = torch.full((R, uw[rank]), float((rank + 1) * 3), dtype=torch.float32, device=dev)
    out32 = p2p.ag_large(sh32, R, uw)
    exp32 = torch.empty((R, offs[-1]), dtype=torch.float32, device=dev)
    for p in range(world):
        exp32[:, offs[p]:offs[p + 1]].fill_(float((p + 1) * 3))
    ok4 = out32 is not None and torch.equal(out32, exp32)
    print(f"[bulk-dbg] rank {rank} ag_large fp32: {'OK' if ok4 else 'BAD'}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()